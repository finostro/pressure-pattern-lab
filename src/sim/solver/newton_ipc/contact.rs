//! IPC barrier contact: closed-form point–triangle / edge–edge distances (squared) with type
//! classification as in the IPC Toolkit, the log barrier, the edge–edge mollifier, additive CCD and
//! a swept spatial-hash broad phase.

use std::collections::{HashMap, HashSet};

use rayon::prelude::*;

use super::ad::{HD, Sc, lift, vcross, vdot, vsub};
use super::dense::{cross, dot, project_psd, sub};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DType {
    PP(u8, u8),
    PE(u8, u8, u8),
    PT,
    EE,
}

fn d2_pp<S: Sc>(a: [S; 3], b: [S; 3]) -> S {
    let d = vsub(a, b);
    vdot(d, d)
}

fn d2_pe<S: Sc>(p: [S; 3], e0: [S; 3], e1: [S; 3]) -> S {
    let c = vcross(vsub(e0, p), vsub(e1, p));
    let e = vsub(e1, e0);
    vdot(c, c) / vdot(e, e)
}

fn d2_pt<S: Sc>(p: [S; 3], t0: [S; 3], t1: [S; 3], t2: [S; 3]) -> S {
    let n = vcross(vsub(t1, t0), vsub(t2, t0));
    let d = vdot(vsub(p, t0), n);
    d * d / vdot(n, n)
}

fn d2_ee<S: Sc>(a0: [S; 3], a1: [S; 3], b0: [S; 3], b1: [S; 3]) -> S {
    let n = vcross(vsub(a1, a0), vsub(b1, b0));
    let d = vdot(vsub(a0, b0), n);
    d * d / vdot(n, n)
}

/// Squared distance of the given type over 4 points (PT: p,t0,t1,t2; EE: a0,a1,b0,b1).
pub fn d2_typed<S: Sc>(x: [[S; 3]; 4], ty: DType) -> S {
    match ty {
        DType::PP(i, j) => d2_pp(x[i as usize], x[j as usize]),
        DType::PE(p, i, j) => d2_pe(x[p as usize], x[i as usize], x[j as usize]),
        DType::PT => d2_pt(x[0], x[1], x[2], x[3]),
        DType::EE => d2_ee(x[0], x[1], x[2], x[3]),
    }
}

fn solve2(m: [[f64; 2]; 2], r: [f64; 2]) -> [f64; 2] {
    let det = m[0][0] * m[1][1] - m[0][1] * m[1][0];
    if det.abs() < 1e-300 {
        return [0.0, 0.0];
    }
    [
        (r[0] * m[1][1] - m[0][1] * r[1]) / det,
        (m[0][0] * r[1] - m[1][0] * r[0]) / det,
    ]
}

fn edge_param(p: [f64; 3], t0: [f64; 3], t1: [f64; 3], normal: [f64; 3]) -> [f64; 2] {
    let r0 = sub(t1, t0);
    let r1 = cross(r0, normal);
    let q = sub(p, t0);
    solve2(
        [[dot(r0, r0), dot(r0, r1)], [dot(r1, r0), dot(r1, r1)]],
        [dot(r0, q), dot(r1, q)],
    )
}

/// Point–triangle distance type (points numbered p=0, t0=1, t1=2, t2=3).
pub fn pt_type(p: [f64; 3], t0: [f64; 3], t1: [f64; 3], t2: [f64; 3]) -> DType {
    let normal = cross(sub(t1, t0), sub(t2, t0));
    let c0 = edge_param(p, t0, t1, normal);
    if c0[0] > 0.0 && c0[0] < 1.0 && c0[1] >= 0.0 {
        return DType::PE(0, 1, 2);
    }
    let c1 = edge_param(p, t1, t2, normal);
    if c1[0] > 0.0 && c1[0] < 1.0 && c1[1] >= 0.0 {
        return DType::PE(0, 2, 3);
    }
    let c2 = edge_param(p, t2, t0, normal);
    if c2[0] > 0.0 && c2[0] < 1.0 && c2[1] >= 0.0 {
        return DType::PE(0, 3, 1);
    }
    if c0[0] <= 0.0 && c2[0] >= 1.0 {
        DType::PP(0, 1)
    } else if c1[0] <= 0.0 && c0[0] >= 1.0 {
        DType::PP(0, 2)
    } else if c2[0] <= 0.0 && c1[0] >= 1.0 {
        DType::PP(0, 3)
    } else {
        DType::PT
    }
}

fn pe_type(p: u8, e0: u8, e1: u8, x: &[[f64; 3]; 4]) -> DType {
    let e = sub(x[e1 as usize], x[e0 as usize]);
    let t = dot(sub(x[p as usize], x[e0 as usize]), e) / dot(e, e).max(1e-300);
    if t <= 0.0 {
        DType::PP(p, e0)
    } else if t >= 1.0 {
        DType::PP(p, e1)
    } else {
        DType::PE(p, e0, e1)
    }
}

/// Edge–edge distance type (a0=0, a1=1, b0=2, b1=3).
pub fn ee_type(x: &[[f64; 3]; 4]) -> DType {
    let u = sub(x[1], x[0]);
    let v = sub(x[3], x[2]);
    let w = sub(x[0], x[2]);
    let a = dot(u, u);
    let b = dot(u, v);
    let c = dot(v, v);
    let d = dot(u, w);
    let e = dot(v, w);
    let den = a * c - b * b;
    let par_tol = 1e-20 * (a * c).max(1.0);
    let parallel = || {
        let cands = [
            pe_type(0, 2, 3, x),
            pe_type(1, 2, 3, x),
            pe_type(2, 0, 1, x),
            pe_type(3, 0, 1, x),
        ];
        let mut best = cands[0];
        let mut bd = f64::INFINITY;
        for ty in cands {
            let dd = d2_typed::<f64>(*x, ty);
            if dd < bd {
                bd = dd;
                best = ty;
            }
        }
        best
    };
    if den < par_tol {
        return parallel();
    }
    let mut ty = DType::EE;
    let s_n = b * e - c * d;
    let (t_n, t_d);
    if s_n <= 0.0 {
        t_n = e;
        t_d = c;
        ty = DType::PE(0, 2, 3);
    } else if s_n >= den {
        t_n = e + b;
        t_d = c;
        ty = DType::PE(1, 2, 3);
    } else {
        t_n = a * e - b * d;
        t_d = den;
        if t_n > 0.0 && t_n < t_d {
            let n = cross(u, v);
            if dot(n, n) < par_tol {
                return parallel();
            }
        }
    }
    if t_n <= 0.0 {
        let s_n = -d;
        let s_d = a;
        ty = if s_n <= 0.0 {
            DType::PP(0, 2)
        } else if s_n >= s_d {
            DType::PP(1, 2)
        } else {
            DType::PE(2, 0, 1)
        };
    } else if t_n >= t_d {
        let s_n = -d + b;
        let s_d = a;
        ty = if s_n <= 0.0 {
            DType::PP(0, 3)
        } else if s_n >= s_d {
            DType::PP(1, 3)
        } else {
            DType::PE(3, 0, 1)
        };
    }
    ty
}

pub fn pt_d2(x: &[[f64; 3]; 4]) -> f64 {
    d2_typed::<f64>(*x, pt_type(x[0], x[1], x[2], x[3]))
}

pub fn ee_d2(x: &[[f64; 3]; 4]) -> f64 {
    d2_typed::<f64>(*x, ee_type(x))
}

/// IPC log barrier on squared distance `s` with threshold `sh = d̂²`. Returns (b, b', b'').
pub fn barrier(s: f64, sh: f64) -> (f64, f64, f64) {
    if s >= sh {
        return (0.0, 0.0, 0.0);
    }
    if s <= 0.0 {
        return (f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY);
    }
    let d = s - sh;
    let l = (s / sh).ln();
    (
        -d * d * l,
        -2.0 * d * l - d * d / s,
        -2.0 * l - 4.0 * d / s + d * d / (s * s),
    )
}

fn barrier_hd<const N: usize>(s: HD<N>, sh: f64) -> HD<N> {
    let (b, b1, b2) = barrier(s.v, sh);
    s.chain(b, b1, b2)
}

fn mollifier<S: Sc>(x: [[S; 3]; 4], eps_x: f64) -> S {
    let c = vcross(vsub(x[1], x[0]), vsub(x[3], x[2]));
    let cc = vdot(c, c);
    if cc.val() >= eps_x {
        return S::c(1.0);
    }
    let r = cc / S::c(eps_x);
    (S::c(2.0) - r) * r
}

#[derive(Clone, Copy, Debug)]
pub enum Pair {
    /// Point node, triangle index.
    PT(u32, u32),
    /// Edge index pair (a < b).
    EE(u32, u32),
}

pub struct Prims {
    pub tris: Vec<[u32; 3]>,
    pub edges: Vec<[u32; 2]>,
    pub edge_rest_sq: Vec<f64>,
    pub surf_nodes: Vec<u32>,
    /// Pairs excluded because they start (nearly) touching.
    pub banned: HashSet<(u32, u32, bool)>,
}

pub fn pair_key(p: Pair) -> (u32, u32, bool) {
    match p {
        Pair::PT(a, b) => (a, b, true),
        Pair::EE(a, b) => (a, b, false),
    }
}

impl Prims {
    pub fn pt_excluded(&self, p: u32, t: u32) -> bool {
        self.tris[t as usize].contains(&p)
    }

    pub fn ee_excluded(&self, a: u32, b: u32) -> bool {
        let ea = self.edges[a as usize];
        let eb = self.edges[b as usize];
        ea.iter().any(|u| eb.contains(u))
    }

    pub fn pair_nodes(&self, pr: Pair) -> [u32; 4] {
        match pr {
            Pair::PT(p, t) => {
                let tr = self.tris[t as usize];
                [p, tr[0], tr[1], tr[2]]
            }
            Pair::EE(a, b) => {
                let ea = self.edges[a as usize];
                let eb = self.edges[b as usize];
                [ea[0], ea[1], eb[0], eb[1]]
            }
        }
    }

    pub fn eps_x(&self, pr: Pair) -> f64 {
        match pr {
            Pair::PT(..) => 0.0,
            Pair::EE(a, b) => 1e-3 * self.edge_rest_sq[a as usize] * self.edge_rest_sq[b as usize],
        }
    }
}

fn gather(x: &[f64], n: [u32; 4]) -> [[f64; 3]; 4] {
    let mut out = [[0.0; 3]; 4];
    for k in 0..4 {
        let i = n[k] as usize * 3;
        out[k] = [x[i], x[i + 1], x[i + 2]];
    }
    out
}

pub fn pair_d2(prims: &Prims, x: &[f64], pr: Pair) -> f64 {
    let p = gather(x, prims.pair_nodes(pr));
    match pr {
        Pair::PT(..) => pt_d2(&p),
        Pair::EE(..) => ee_d2(&p),
    }
}

/// Barrier energy of one pair (without κ).
pub fn pair_energy(prims: &Prims, x: &[f64], pr: Pair, sh: f64) -> f64 {
    let p = gather(x, prims.pair_nodes(pr));
    let (ty, m) = match pr {
        Pair::PT(..) => (pt_type(p[0], p[1], p[2], p[3]), 1.0),
        Pair::EE(..) => (ee_type(&p), mollifier::<f64>(p, prims.eps_x(pr))),
    };
    let s = d2_typed::<f64>(p, ty);
    if s >= sh {
        return 0.0;
    }
    m * barrier(s, sh).0
}

/// Barrier energy, gradient and PSD-projected Hessian of one pair (without κ).
#[inline(never)]
pub fn pair_eval(
    prims: &Prims,
    x: &[f64],
    pr: Pair,
    sh: f64,
    project: bool,
) -> Option<(f64, [f64; 12], [[f64; 12]; 12])> {
    let nodes = prims.pair_nodes(pr);
    let p = gather(x, nodes);
    let ty = match pr {
        Pair::PT(..) => pt_type(p[0], p[1], p[2], p[3]),
        Pair::EE(..) => ee_type(&p),
    };
    if d2_typed::<f64>(p, ty) >= sh {
        return None;
    }
    let v = lift::<12, 4>(p);
    let s = d2_typed::<HD<12>>(v, ty);
    let mut b = barrier_hd(s, sh);
    if let Pair::EE(..) = pr {
        let eps = prims.eps_x(pr);
        let m = mollifier::<HD<12>>(v, eps);
        if m.v < 1.0 {
            b = b * m;
        }
    }
    let mut h = b.h;
    if project {
        project_psd(&mut h);
    }
    Some((b.v, b.g, h))
}

/// Additive CCD (Li et al. 2021): conservative time of impact in `[0, 1]` of the linear motion `x + t·dx`.
/// Returns 1.0 when no impact happens before `t = 1`.
pub fn accd(x: [[f64; 3]; 4], dx: [[f64; 3]; 4], is_pt: bool) -> f64 {
    let s_frac = 0.1;
    let mut mean = [0.0; 3];
    for d in &dx {
        for c in 0..3 {
            mean[c] += 0.25 * d[c];
        }
    }
    let mut p = dx;
    for d in &mut p {
        for c in 0..3 {
            d[c] -= mean[c];
        }
    }
    let n = |v: [f64; 3]| dot(v, v).sqrt();
    let lp = if is_pt {
        n(p[0]) + n(p[1]).max(n(p[2])).max(n(p[3]))
    } else {
        n(p[0]).max(n(p[1])) + n(p[2]).max(n(p[3]))
    };
    if lp <= 0.0 {
        return 1.0;
    }
    let dist = |q: &[[f64; 3]; 4]| if is_pt { pt_d2(q) } else { ee_d2(q) }.sqrt();
    let mut q = x;
    let mut d = dist(&q);
    if d <= 0.0 {
        return 0.0;
    }
    let g = s_frac * d;
    let mut t = 0.0;
    let mut tl = (1.0 - s_frac) * d / lp;
    for it in 0..2000 {
        for k in 0..4 {
            for c in 0..3 {
                q[k][c] += tl * p[k][c];
            }
        }
        d = dist(&q);
        if it > 0 && d < g {
            break;
        }
        t += tl;
        if t > 1.0 {
            return 1.0;
        }
        tl = 0.9 * d / lp;
    }
    t
}

fn cell_of(p: [f64; 3], inv_h: f64) -> [i32; 3] {
    [
        (p[0] * inv_h).floor() as i32,
        (p[1] * inv_h).floor() as i32,
        (p[2] * inv_h).floor() as i32,
    ]
}

type Grid = HashMap<[i32; 3], Vec<u32>>;

fn aabb(pts: &[[f64; 3]], r: f64) -> ([f64; 3], [f64; 3]) {
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for p in pts {
        for c in 0..3 {
            lo[c] = lo[c].min(p[c] - r);
            hi[c] = hi[c].max(p[c] + r);
        }
    }
    (lo, hi)
}

fn overlap(a: &([f64; 3], [f64; 3]), b: &([f64; 3], [f64; 3])) -> bool {
    (0..3).all(|c| a.0[c] <= b.1[c] && b.0[c] <= a.1[c])
}

fn build_grid(boxes: &[([f64; 3], [f64; 3])], inv_h: f64) -> Grid {
    let mut grid: Grid = HashMap::new();
    for (i, b) in boxes.iter().enumerate() {
        let lo = cell_of(b.0, inv_h);
        let hi = cell_of(b.1, inv_h);
        for ix in lo[0]..=hi[0] {
            for iy in lo[1]..=hi[1] {
                for iz in lo[2]..=hi[2] {
                    grid.entry([ix, iy, iz]).or_default().push(i as u32);
                }
            }
        }
    }
    grid
}

fn query(grid: &Grid, b: &([f64; 3], [f64; 3]), inv_h: f64, out: &mut Vec<u32>) {
    out.clear();
    let lo = cell_of(b.0, inv_h);
    let hi = cell_of(b.1, inv_h);
    for ix in lo[0]..=hi[0] {
        for iy in lo[1]..=hi[1] {
            for iz in lo[2]..=hi[2] {
                if let Some(v) = grid.get(&[ix, iy, iz]) {
                    out.extend_from_slice(v);
                }
            }
        }
    }
    out.sort_unstable();
    out.dedup();
}

/// Candidate pairs whose swept, `r`-inflated bounding boxes overlap over `x → x + dx`.
pub fn broad_phase(prims: &Prims, x: &[f64], dx: Option<&[f64]>, r: f64, cell: f64) -> Vec<Pair> {
    let pt = |i: u32| -> [[f64; 3]; 2] {
        let k = i as usize * 3;
        let a = [x[k], x[k + 1], x[k + 2]];
        match dx {
            Some(d) => [a, [a[0] + d[k], a[1] + d[k + 1], a[2] + d[k + 2]]],
            None => [a, a],
        }
    };
    let tri_box: Vec<_> = prims
        .tris
        .par_iter()
        .map(|t| {
            let (a, b, c) = (pt(t[0]), pt(t[1]), pt(t[2]));
            aabb(&[a[0], a[1], b[0], b[1], c[0], c[1]], 0.0)
        })
        .collect();
    let edge_box: Vec<_> = prims
        .edges
        .par_iter()
        .map(|e| {
            let (a, b) = (pt(e[0]), pt(e[1]));
            aabb(&[a[0], a[1], b[0], b[1]], 0.0)
        })
        .collect();
    let inv_h = 1.0 / cell.max(1e-6);
    let tri_grid = build_grid(&tri_box, inv_h);
    let edge_grid = build_grid(&edge_box, inv_h);

    let mut pairs: Vec<Pair> = prims
        .surf_nodes
        .par_iter()
        .fold(
            || (Vec::new(), Vec::new()),
            |(mut acc, mut buf), &p| {
                let a = pt(p);
                let b = aabb(&a, r);
                query(&tri_grid, &b, inv_h, &mut buf);
                for &t in &buf {
                    if overlap(&b, &tri_box[t as usize])
                        && !prims.pt_excluded(p, t)
                        && !prims.banned.contains(&(p, t, true))
                    {
                        acc.push(Pair::PT(p, t));
                    }
                }
                (acc, buf)
            },
        )
        .map(|(a, _)| a)
        .reduce(Vec::new, |mut a, mut b| {
            a.append(&mut b);
            a
        });
    let ee: Vec<Pair> = (0..prims.edges.len() as u32)
        .into_par_iter()
        .fold(
            || (Vec::new(), Vec::new()),
            |(mut acc, mut buf), ea| {
                let mut b = edge_box[ea as usize];
                for c in 0..3 {
                    b.0[c] -= r;
                    b.1[c] += r;
                }
                query(&edge_grid, &b, inv_h, &mut buf);
                for &eb in &buf {
                    if eb > ea
                        && overlap(&b, &edge_box[eb as usize])
                        && !prims.ee_excluded(ea, eb)
                        && !prims.banned.contains(&(ea, eb, false))
                    {
                        acc.push(Pair::EE(ea, eb));
                    }
                }
                (acc, buf)
            },
        )
        .map(|(a, _)| a)
        .reduce(Vec::new, |mut a, mut b| {
            a.append(&mut b);
            a
        });
    pairs.extend(ee);
    pairs
}

/// Largest conservative step fraction in `[0, 1]` that keeps every candidate pair crossing-free.
pub fn ccd_step(prims: &Prims, x: &[f64], dx: &[f64], pairs: &[Pair]) -> f64 {
    pairs
        .par_iter()
        .map(|&pr| {
            let nodes = prims.pair_nodes(pr);
            let p = gather(x, nodes);
            let d = gather(dx, nodes);
            accd(p, d, matches!(pr, Pair::PT(..)))
        })
        .reduce(|| 1.0, f64::min)
}
