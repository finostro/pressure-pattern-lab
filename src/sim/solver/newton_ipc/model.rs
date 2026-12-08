//! Static Newton model: DOF map (welded seam vertices merged, base vertices fixed), element lists,
//! loads, total energy and gradient / PSD-projected block Hessian assembly.

use rayon::prelude::*;

use super::contact::{self, Pair, Prims};
use super::elements::{self, MemMat};
use super::linsolve::BlockPattern;
use crate::sim::mesher::WovenTriData;
use crate::sim::pneumatics::P_ATM_PA;

pub struct TriEl {
    pub t: u32,
    pub n: [u32; 3],
    pub v: [u32; 3],
    pub wt: WovenTriData,
    pub mat: u32,
}

pub struct EdgeEl {
    pub e: u32,
    pub n: [u32; 2],
    pub v: [u32; 2],
    pub rest: f64,
    pub k: f64,
}

pub struct HingeEl {
    pub n: [u32; 4],
    /// Original vertices `[e0, e1, o0, o1, e0_b, e1_b]`.
    pub v: [u32; 6],
    pub rest: f64,
    pub k: f64,
}

#[derive(Clone, Copy)]
struct Local {
    nodes: [u32; 4],
    k: usize,
    g: [f64; 12],
    blocks: [(u32, [[f64; 3]; 3]); 10],
    nb: usize,
}

pub struct ChamberEl {
    pub cid: i32,
    pub tris: Vec<[u32; 3]>,
    pub vtris: Vec<[u32; 3]>,
    pub sign: f64,
}

pub struct Model {
    pub n_nodes: usize,
    pub n_mesh_nodes: usize,
    pub vert_node: Vec<u32>,
    pub free: Vec<i32>,
    pub n_free: usize,
    pub plate: Option<u32>,
    pub tris: Vec<TriEl>,
    pub edges: Vec<EdgeEl>,
    pub hinges: Vec<HingeEl>,
    pub chambers: Vec<ChamberEl>,
    pub node_mass: Vec<f64>,
    pub node_wload: Vec<f64>,
    pub mats: Vec<MemMat>,
    pub prims: Option<Prims>,
    pub avg_edge: f64,
}

#[derive(Clone, Copy, Debug)]
pub enum ChLoad {
    /// Gauge pressure (Pa), already scaled by the load factor.
    Regulated(f64),
    /// Isothermal sealed gas: n·R·T (J).
    Sealed(f64),
}

#[derive(Clone, Debug)]
pub struct Loads {
    pub chamber: Vec<ChLoad>,
    pub centers: Vec<[f64; 3]>,
    pub gravity: f64,
    pub wload_scale: f64,
    pub kappa: f64,
    pub sh: f64,
    pub floor: Option<f64>,
    pub plate_load: f64,
    pub project_pressure: bool,
}

pub struct Assembly {
    pub e: f64,
    pub g: Vec<f64>,
    pub blocks: Vec<[[f64; 3]; 3]>,
    /// (w, u) rank-one terms in free-DOF space.
    pub rank1: Vec<(f64, Vec<f64>)>,
    pub volumes: Vec<f64>,
}

fn p3(x: &[f64], n: u32) -> [f64; 3] {
    let i = n as usize * 3;
    [x[i], x[i + 1], x[i + 2]]
}

impl Model {
    pub fn plane_nodes(&self) -> usize {
        self.n_mesh_nodes
    }

    pub fn chamber_volume(&self, ch: &ChamberEl, x: &[f64], c: [f64; 3]) -> f64 {
        ch.sign
            * ch.tris
                .iter()
                .map(|t| elements::tet_volume(c, &[p3(x, t[0]), p3(x, t[1]), p3(x, t[2])]).0)
                .sum::<f64>()
    }

    pub fn chamber_center(&self, ch: &ChamberEl, x: &[f64]) -> [f64; 3] {
        let mut c = [0.0; 3];
        let mut n = 0.0;
        for t in &ch.tris {
            for &v in t {
                let p = p3(x, v);
                for k in 0..3 {
                    c[k] += p[k];
                }
                n += 1.0;
            }
        }
        if n > 0.0 {
            for v in &mut c {
                *v /= n;
            }
        }
        c
    }

    fn chamber_energy(ld: &Loads, i: usize, vol: f64) -> f64 {
        match ld.chamber[i] {
            ChLoad::Regulated(p) => -p * vol,
            ChLoad::Sealed(nrt) => {
                if vol <= 0.0 {
                    f64::INFINITY
                } else {
                    -nrt * vol.ln() + P_ATM_PA * vol
                }
            }
        }
    }

    /// Gauge pressure acting on chamber `i` at volume `vol`.
    pub fn chamber_pressure(ld: &Loads, i: usize, vol: f64) -> f64 {
        match ld.chamber[i] {
            ChLoad::Regulated(p) => p,
            ChLoad::Sealed(nrt) => nrt / vol.max(1e-12) - P_ATM_PA,
        }
    }

    fn plane_energy(&self, x: &[f64], ld: &Loads) -> f64 {
        let mut e = 0.0;
        if let Some(f) = ld.floor {
            for n in 0..self.n_mesh_nodes {
                let d = x[n * 3 + 1] - f;
                if d <= 0.0 {
                    return f64::INFINITY;
                }
                e += ld.kappa * contact::barrier(d * d, ld.sh).0;
            }
        }
        if let Some(pn) = self.plate {
            let yp = x[pn as usize * 3 + 1];
            e += ld.plate_load * yp;
            for n in 0..self.n_mesh_nodes {
                let d = yp - x[n * 3 + 1];
                if d <= 0.0 {
                    return f64::INFINITY;
                }
                e += ld.kappa * contact::barrier(d * d, ld.sh).0;
            }
        }
        e
    }

    pub fn energy(&self, x: &[f64], ld: &Loads, pairs: &[Pair]) -> f64 {
        let mem: f64 = self
            .tris
            .par_iter()
            .map(|t| {
                let p = [p3(x, t.n[0]), p3(x, t.n[1]), p3(x, t.n[2])];
                elements::membrane(&p, &t.wt, &self.mats[t.mat as usize], false, false).0
            })
            .sum();
        let edg: f64 = self
            .edges
            .par_iter()
            .map(|el| {
                elements::edge_spring(p3(x, el.n[0]), p3(x, el.n[1]), el.rest, el.k, false, false).0
            })
            .sum();
        let bend: f64 = self
            .hinges
            .par_iter()
            .map(|h| {
                let p = [p3(x, h.n[0]), p3(x, h.n[1]), p3(x, h.n[2]), p3(x, h.n[3])];
                elements::hinge_energy(&p, h.rest, h.k)
            })
            .sum();
        let mut e = mem + edg + bend;
        for (i, ch) in self.chambers.iter().enumerate() {
            e += Self::chamber_energy(ld, i, self.chamber_volume(ch, x, ld.centers[i]));
        }
        for n in 0..self.n_mesh_nodes {
            e += (self.node_mass[n] * ld.gravity + self.node_wload[n] * ld.wload_scale)
                * x[n * 3 + 1];
        }
        e += self.plane_energy(x, ld);
        if let Some(prims) = &self.prims
            && ld.kappa > 0.0
        {
            e += ld.kappa
                * pairs
                    .par_iter()
                    .map(|&pr| contact::pair_energy(prims, x, pr, ld.sh))
                    .sum::<f64>();
        }
        e
    }

    /// Gradient and lower-triangle Hessian blocks of one element, with pattern slots resolved, so
    /// the hash lookups run in the parallel element loop and only the adds are serial.
    fn local<const N: usize>(
        &self,
        nodes: &[u32],
        g: &[f64; N],
        h: Option<&[[f64; N]; N]>,
        scale: f64,
        pat: &BlockPattern,
    ) -> Local {
        let k = nodes.len();
        let mut l = Local {
            nodes: [0; 4],
            k,
            g: [0.0; 12],
            blocks: [(0, [[0.0; 3]; 3]); 10],
            nb: 0,
        };
        l.nodes[..k].copy_from_slice(nodes);
        for (dst, &src) in l.g[..N].iter_mut().zip(g.iter()) {
            *dst = src * scale;
        }
        let Some(h) = h else { return l };
        for a in 0..k {
            let fa = self.free[nodes[a] as usize];
            if fa < 0 {
                continue;
            }
            for b in 0..k {
                let fb = self.free[nodes[b] as usize];
                if fb < 0 || fa < fb {
                    continue;
                }
                let (slot, _) = pat
                    .slot(fa as u32, fb as u32)
                    .expect("block missing from pattern");
                let mut m = [[0.0; 3]; 3];
                for r in 0..3 {
                    for c in 0..3 {
                        m[r][c] = h[a * 3 + r][b * 3 + c] * scale;
                    }
                }
                l.blocks[l.nb] = (slot as u32, m);
                l.nb += 1;
            }
        }
        l
    }

    fn apply(l: &Local, grad: &mut [f64], blocks: &mut [[[f64; 3]; 3]]) {
        for a in 0..l.k {
            let i = l.nodes[a] as usize * 3;
            for c in 0..3 {
                grad[i + c] += l.g[a * 3 + c];
            }
        }
        for (slot, m) in &l.blocks[..l.nb] {
            let blk = &mut blocks[*slot as usize];
            for r in 0..3 {
                for c in 0..3 {
                    blk[r][c] += m[r][c];
                }
            }
        }
    }

    /// Adds every block that elements and the given contact pairs touch.
    pub fn extend_pattern(&self, pat: &mut BlockPattern, pairs: &[Pair], plate_nodes: &[u32]) {
        let mut add = |nodes: &[u32]| {
            for &a in nodes {
                let fa = self.free[a as usize];
                if fa < 0 {
                    continue;
                }
                for &b in nodes {
                    let fb = self.free[b as usize];
                    if fb >= 0 {
                        pat.insert(fa as u32, fb as u32);
                    }
                }
            }
        };
        for t in &self.tris {
            add(&t.n);
        }
        for e in &self.edges {
            add(&e.n);
        }
        for h in &self.hinges {
            add(&h.n);
        }
        for ch in &self.chambers {
            for t in &ch.tris {
                add(t);
            }
        }
        if let Some(prims) = &self.prims {
            for &pr in pairs {
                add(&prims.pair_nodes(pr));
            }
        }
        if let Some(pn) = self.plate {
            for &n in plate_nodes {
                add(&[pn, n]);
            }
        }
    }

    /// Mesh nodes within `d̂` of the plate.
    pub fn plate_active(&self, x: &[f64], ld: &Loads) -> Vec<u32> {
        let Some(pn) = self.plate else {
            return Vec::new();
        };
        let yp = x[pn as usize * 3 + 1];
        (0..self.n_mesh_nodes as u32)
            .filter(|&n| {
                let d = yp - x[n as usize * 3 + 1];
                d * d < ld.sh
            })
            .collect()
    }

    pub fn assemble(
        &self,
        x: &[f64],
        ld: &Loads,
        pairs: &[Pair],
        pat: &BlockPattern,
        want_h: bool,
        project: bool,
    ) -> Assembly {
        let nn = self.n_nodes;
        let mut g = vec![0.0; nn * 3];
        let mut blocks = vec![[[0.0; 3]; 3]; if want_h { pat.blocks.len() } else { 0 }];
        let mut e = 0.0;

        let mem: Vec<(f64, Local)> = self
            .tris
            .par_iter()
            .map(|t| {
                let p = [p3(x, t.n[0]), p3(x, t.n[1]), p3(x, t.n[2])];
                let (ee, gg, hh) =
                    elements::membrane(&p, &t.wt, &self.mats[t.mat as usize], want_h, project);
                (ee, self.local(&t.n, &gg, want_h.then_some(&hh), 1.0, pat))
            })
            .chain(self.edges.par_iter().map(|el| {
                let (ee, gg, hh) = elements::edge_spring(
                    p3(x, el.n[0]),
                    p3(x, el.n[1]),
                    el.rest,
                    el.k,
                    want_h,
                    project,
                );
                (ee, self.local(&el.n, &gg, want_h.then_some(&hh), 1.0, pat))
            }))
            .chain(self.hinges.par_iter().map(|h| {
                let p = [p3(x, h.n[0]), p3(x, h.n[1]), p3(x, h.n[2]), p3(x, h.n[3])];
                let (ee, gg, hh) = elements::hinge(&p, h.rest, h.k, want_h);
                (ee, self.local(&h.n, &gg, want_h.then_some(&hh), 1.0, pat))
            }))
            .collect();
        for (ee, l) in &mem {
            e += ee;
            Self::apply(l, &mut g, &mut blocks);
        }
        drop(mem);

        let mut rank1 = Vec::new();
        let mut volumes = Vec::with_capacity(self.chambers.len());
        for (ci, ch) in self.chambers.iter().enumerate() {
            let c = ld.centers[ci];
            let vol = self.chamber_volume(ch, x, c);
            volumes.push(vol);
            e += Self::chamber_energy(ld, ci, vol);
            let p = Self::chamber_pressure(ld, ci, vol);
            let coef = -p * ch.sign;
            let mut u = match ld.chamber[ci] {
                ChLoad::Sealed(_) if want_h => Some(vec![0.0; self.n_free * 3]),
                _ => None,
            };
            let loc: Vec<_> = ch
                .tris
                .par_iter()
                .map(|t| {
                    let pts = [p3(x, t[0]), p3(x, t[1]), p3(x, t[2])];
                    let (_, gv) = elements::tet_volume(c, &pts);
                    let hv = (want_h && coef != 0.0).then(|| {
                        elements::tet_volume_hess(c, &pts, coef, project && ld.project_pressure)
                    });
                    let gs = gv.map(|v| v * coef);
                    (gv, self.local(t, &gs, hv.as_ref(), 1.0, pat))
                })
                .collect();
            for (t, (gv, l)) in ch.tris.iter().zip(&loc) {
                Self::apply(l, &mut g, &mut blocks);
                if let Some(u) = &mut u {
                    for a in 0..3 {
                        let f = self.free[t[a] as usize];
                        if f >= 0 {
                            for k in 0..3 {
                                u[f as usize * 3 + k] += ch.sign * gv[a * 3 + k];
                            }
                        }
                    }
                }
            }
            if let (Some(u), ChLoad::Sealed(nrt)) = (u, ld.chamber[ci])
                && vol > 0.0
            {
                rank1.push((nrt / (vol * vol), u));
            }
        }

        for n in 0..self.n_mesh_nodes {
            let f = self.node_mass[n] * ld.gravity + self.node_wload[n] * ld.wload_scale;
            e += f * x[n * 3 + 1];
            g[n * 3 + 1] += f;
        }

        let add_y = |a: u32, b: Option<u32>, h: f64, blocks: &mut [[[f64; 3]; 3]]| {
            if !want_h {
                return;
            }
            let fa = self.free[a as usize];
            if fa >= 0 {
                let (s, _) = pat.slot(fa as u32, fa as u32).unwrap();
                blocks[s][1][1] += h;
            }
            if let Some(b) = b {
                let fb = self.free[b as usize];
                if fb >= 0 {
                    let (s, _) = pat.slot(fb as u32, fb as u32).unwrap();
                    blocks[s][1][1] += h;
                    if fa >= 0 {
                        let (s, _) = pat.slot(fa as u32, fb as u32).unwrap();
                        blocks[s][1][1] -= h;
                    }
                }
            }
        };
        let plane_h = |d: f64| {
            let (b, b1, b2) = contact::barrier(d * d, ld.sh);
            let h = ld.kappa * (b2 * 4.0 * d * d + 2.0 * b1);
            (
                ld.kappa * b,
                ld.kappa * b1 * 2.0 * d,
                if project { h.max(0.0) } else { h },
            )
        };
        if let Some(f) = ld.floor {
            for n in 0..self.n_mesh_nodes {
                let d = x[n * 3 + 1] - f;
                if d <= 0.0 {
                    e = f64::INFINITY;
                } else if d * d < ld.sh {
                    let (b, gy, h) = plane_h(d);
                    e += b;
                    g[n * 3 + 1] += gy;
                    add_y(n as u32, None, h, &mut blocks);
                }
            }
        }
        if let Some(pn) = self.plate {
            let yp = x[pn as usize * 3 + 1];
            e += ld.plate_load * yp;
            g[pn as usize * 3 + 1] += ld.plate_load;
            for n in 0..self.n_mesh_nodes {
                let d = yp - x[n * 3 + 1];
                if d <= 0.0 {
                    e = f64::INFINITY;
                } else if d * d < ld.sh {
                    let (b, gy, h) = plane_h(d);
                    e += b;
                    g[pn as usize * 3 + 1] += gy;
                    g[n * 3 + 1] -= gy;
                    add_y(pn, Some(n as u32), h, &mut blocks);
                }
            }
        }

        if let Some(prims) = &self.prims
            && ld.kappa > 0.0
        {
            let loc: Vec<_> = pairs
                .par_iter()
                .filter_map(|&pr| {
                    contact::pair_eval(prims, x, pr, ld.sh, project).map(|(b, gb, hb)| {
                        (
                            b,
                            self.local(
                                &prims.pair_nodes(pr),
                                &gb,
                                want_h.then_some(&hb),
                                ld.kappa,
                                pat,
                            ),
                        )
                    })
                })
                .collect();
            for (b, l) in &loc {
                e += ld.kappa * b;
                Self::apply(l, &mut g, &mut blocks);
            }
        }

        Assembly {
            e,
            g,
            blocks,
            rank1,
            volumes,
        }
    }

    /// Largest step fraction keeping every node strictly above the floor and below the plate.
    pub fn plane_ccd(&self, x: &[f64], dx: &[f64], ld: &Loads) -> f64 {
        let mut a: f64 = 1.0;
        if let Some(f) = ld.floor {
            for n in 0..self.n_mesh_nodes {
                let dy = dx[n * 3 + 1];
                if dy < 0.0 {
                    a = a.min(0.9 * (x[n * 3 + 1] - f) / -dy);
                }
            }
        }
        if let Some(pn) = self.plate {
            let i = pn as usize * 3 + 1;
            for n in 0..self.n_mesh_nodes {
                let dr = dx[i] - dx[n * 3 + 1];
                if dr < 0.0 {
                    a = a.min(0.9 * (x[i] - x[n * 3 + 1]) / -dr);
                }
            }
        }
        a.max(0.0)
    }
}
