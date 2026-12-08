//! Option C: static Newton energy minimization with IPC barrier contact.
//! See `docs/solver_plans/PLAN_C_NEWTON_IPC.md`.
//!
//! Each call advances a Levenberg–Marquardt-damped projected Newton solve within a time budget.
//! Regulated pressure, gravity and loads are ramped by the load factor `s` (continuation) from the
//! flat/initial pattern; the LM damping `μ·d̄·I` plays the role of the inertia regularizer and
//! vanishes as the solve converges, so the converged state is a true equilibrium.

pub mod ad;
pub mod contact;
pub mod dense;
pub mod elements;
pub mod linsolve;
pub mod model;

use std::collections::{HashMap, HashSet};
use std::time::Instant;

use super::InflatableSolver;
use crate::sim::materials::contact_thickness_m;
use crate::sim::pneumatics::{R_AIR, T_AIR_K, air_mass_from_pv};
use contact::{Pair, Prims};
use elements::MemMat;
use linsolve::BlockPattern;
use model::{ChLoad, ChamberEl, EdgeEl, HingeEl, Loads, Model, TriEl};

pub const NEWTON_IPC_AVAILABLE: bool = true;

#[derive(Clone, Debug)]
pub struct NewtonOptions {
    /// Wall-clock budget per `step` call (GUI frame).
    pub budget_ms: f64,
    /// Converged when `‖∇E‖∞ < tol · f_ref`, `f_ref = p·avg_edge²` (or the largest nodal load).
    pub tol: f64,
    pub project_pressure: bool,
    /// Max nodal displacement per Newton iteration, in average edge lengths.
    pub max_step_edges: f64,
    /// Ramp loads from zero on a fresh start. Off by default: full load first, ramping only as a
    /// fallback when that stalls (ramping cost 1.6–3.6x more iterations on the benchmarks).
    pub continuation: bool,
    /// Iterations allowed at full load on a fresh start before falling back to ramping.
    pub direct_max_iters: usize,
}

impl Default for NewtonOptions {
    fn default() -> Self {
        Self {
            budget_ms: 50.0,
            tol: 1e-4,
            project_pressure: true,
            max_step_edges: 1.0,
            continuation: false,
            direct_max_iters: 400,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct NewtonIpcTelemetry {
    pub load_factor: f64,
    pub residual: f64,
    pub alpha: f64,
    pub active_barriers: usize,
    pub converged: bool,
    pub iterations: usize,
    pub damping: f64,
    pub min_distance_m: f64,
    pub dhat_m: f64,
    pub excluded_pairs: usize,
    pub status: String,
}

pub struct NewtonState {
    pub model: Model,
    pub x: Vec<f64>,
    pattern: BlockPattern,
    pub opts: NewtonOptions,
    pub s: f64,
    ds: f64,
    mu: f64,
    pub kappa: f64,
    pub dhat: f64,
    pub f_ref: f64,
    converged: bool,
    iters: usize,
    step_iters: usize,
    last_alpha: f64,
    residual: f64,
    active: usize,
    min_dist: f64,
    written: Vec<f64>,
    signature: Vec<u64>,
    status: String,
    last_loads: Option<Loads>,
    proj_cooldown: usize,
    /// Start point kept while a fresh solve runs directly at full load, for the ramping fallback.
    x_fresh: Option<Vec<f64>>,
}

enum Outcome {
    Converged,
    Progress,
    Stalled,
}

/// Splits the forces that k welded copies' own panels exert (`f`) over the stitches linking them
/// (`(a, b, stiffness)`), as the stiffness-weighted least-squares flow: t = c·(φ_a − φ_b), L·φ = f
/// with each connected component's net force (support reaction, contact) removed. A 2-way stitch
/// gets the full panel force; at k-way junctions each panel's load is shared, not counted k−1 times.
pub(crate) fn junction_split(f: &[[f64; 3]], links: &[(usize, usize, f64)]) -> Vec<[f64; 3]> {
    let k = f.len();
    let mut comp: Vec<usize> = (0..k).collect();
    fn root(c: &mut [usize], mut i: usize) -> usize {
        while c[i] != i {
            c[i] = c[c[i]];
            i = c[i];
        }
        i
    }
    let mut lap = vec![vec![0.0; k]; k];
    for &(a, b, c) in links {
        lap[a][a] += c;
        lap[b][b] += c;
        lap[a][b] -= c;
        lap[b][a] -= c;
        let (ra, rb) = (root(&mut comp, a), root(&mut comp, b));
        comp[ra] = rb;
    }
    let roots: Vec<usize> = (0..k).map(|i| root(&mut comp, i)).collect();
    let mut rhs = f.to_vec();
    for i in 0..k {
        let members: Vec<usize> = (0..k).filter(|&j| roots[j] == roots[i]).collect();
        for d in 0..3 {
            rhs[i][d] =
                f[i][d] - members.iter().map(|&j| f[j][d]).sum::<f64>() / members.len() as f64;
        }
    }
    let reg = 1e-9 * (0..k).map(|i| lap[i][i]).fold(0.0, f64::max).max(1e-12);
    for (i, row) in lap.iter_mut().enumerate() {
        row[i] += reg;
    }
    for c in 0..k {
        let (top, bot) = lap.split_at_mut(c + 1);
        let piv_row = &top[c];
        let rc = rhs[c];
        for (r_off, row) in bot.iter_mut().enumerate() {
            let r = c + 1 + r_off;
            let m = row[c] / piv_row[c];
            for (dst, &src) in row[c..k].iter_mut().zip(&piv_row[c..k]) {
                *dst -= m * src;
            }
            for (dst, &src) in rhs[r].iter_mut().zip(&rc) {
                *dst -= m * src;
            }
        }
    }
    let mut phi = vec![[0.0; 3]; k];
    for r in (0..k).rev() {
        for d in 0..3 {
            let s: f64 = (r + 1..k).map(|j| lap[r][j] * phi[j][d]).sum();
            phi[r][d] = (rhs[r][d] - s) / lap[r][r];
        }
    }
    links
        .iter()
        .map(|&(a, b, c)| dense::scale(dense::sub(phi[a], phi[b]), c))
        .collect()
}

fn max_abs(v: &[f64]) -> f64 {
    v.iter().fold(0.0_f64, |m, x| m.max(x.abs()))
}

impl NewtonState {
    fn free_vec(&self, full: &[f64]) -> Vec<f64> {
        let m = &self.model;
        let mut out = vec![0.0; m.n_free * 3];
        for (n, &f) in m.free.iter().enumerate() {
            if f >= 0 {
                out[f as usize * 3..f as usize * 3 + 3].copy_from_slice(&full[n * 3..n * 3 + 3]);
            }
        }
        out
    }

    fn cell(&self) -> f64 {
        (self.model.avg_edge * 1.5).max(self.dhat * 4.0)
    }

    fn static_pairs(&self, sh: f64) -> Vec<Pair> {
        let Some(prims) = &self.model.prims else {
            return Vec::new();
        };
        contact::broad_phase(prims, &self.x, None, self.dhat, self.cell())
            .into_iter()
            .filter(|&p| contact::pair_d2(prims, &self.x, p) < sh)
            .collect()
    }

    fn iterate(&mut self, ld: &mut Loads) -> Outcome {
        for (i, ch) in self.model.chambers.iter().enumerate() {
            ld.centers[i] = self.model.chamber_center(ch, &self.x);
        }
        let active = self.static_pairs(ld.sh);
        let plate_nodes = self.model.plate_active(&self.x, ld);
        self.model
            .extend_pattern_pairs(&mut self.pattern, &active, &plate_nodes);
        self.active = active.len() + plate_nodes.len() + self.floor_active(ld);
        self.min_dist = self.min_distance(&active, ld);

        let mut projected = self.proj_cooldown > 0;
        let mut asm = self
            .model
            .assemble(&self.x, ld, &active, &self.pattern, true, projected);
        let g = self.free_vec(&asm.g);
        self.residual = max_abs(&g) / self.f_ref;
        let tol = if self.s < 1.0 { 0.1 } else { self.opts.tol };
        if self.residual < tol {
            return Outcome::Converged;
        }

        let n = g.len();
        let mut dbar = 0.0;
        for (k, &(r, c)) in self.pattern.blocks.iter().enumerate() {
            if r == c {
                dbar += asm.blocks[k][0][0] + asm.blocks[k][1][1] + asm.blocks[k][2][2];
            }
        }
        dbar = (dbar / n.max(1) as f64).max(1e-12);
        let rhs: Vec<f64> = g.iter().map(|v| -v).collect();
        let dx = loop {
            let shift = vec![self.mu * dbar; n];
            match self.pattern.factorize(&asm.blocks, &shift) {
                Ok(f) => break f.solve(&rhs, &asm.rank1),
                Err(_) if !projected => {
                    // Indefinite (buckling/slack regions): fall back to the PSD-projected Hessian.
                    projected = true;
                    self.proj_cooldown = 4;
                    asm = self
                        .model
                        .assemble(&self.x, ld, &active, &self.pattern, true, true);
                }
                Err(_) => {
                    self.mu = (self.mu * 10.0).max(1e-8);
                    if self.mu > 1e10 {
                        self.status = "factorization failed".into();
                        return Outcome::Stalled;
                    }
                }
            }
        };
        let slope: f64 = g.iter().zip(&dx).map(|(a, b)| a * b).sum();
        if !slope.is_finite() || slope >= 0.0 {
            self.mu = (self.mu * 10.0).max(1e-6);
            return Outcome::Progress;
        }
        let mut d = vec![0.0; self.x.len()];
        for (nd, &f) in self.model.free.iter().enumerate() {
            if f >= 0 {
                d[nd * 3..nd * 3 + 3].copy_from_slice(&dx[f as usize * 3..f as usize * 3 + 3]);
            }
        }
        let maxd = d
            .as_chunks::<3>()
            .0
            .iter()
            .map(|v| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt())
            .fold(0.0, f64::max);
        let cap = self.opts.max_step_edges * self.model.avg_edge;
        let mut alpha: f64 = if maxd > cap { cap / maxd } else { 1.0 };
        let mut cands = Vec::new();
        if let Some(prims) = &self.model.prims {
            let scaled: Vec<f64> = d.iter().map(|v| v * alpha).collect();
            cands = contact::broad_phase(prims, &self.x, Some(&scaled), self.dhat, self.cell());
            alpha *= contact::ccd_step(prims, &self.x, &scaled, &cands);
        }
        alpha = alpha.min(self.model.plane_ccd(&self.x, &d, ld));

        let e0 = self.model.energy(&self.x, ld, &cands);
        let tol_e = 1e-12 * e0.abs().max(1e-300);
        // Quadratic model: ΔᵀHΔ = −gᵀΔ − μ·d̄·‖Δ‖² from the LM system.
        let dd: f64 = dx.iter().map(|v| v * v).sum();
        let curv = (-slope - self.mu * dbar * dd).max(0.0);
        let mut xt = self.x.clone();
        let mut ok = false;
        let mut rho = 0.0;
        for _ in 0..50 {
            for i in 0..xt.len() {
                xt[i] = self.x[i] + alpha * d[i];
            }
            let et = self.model.energy(&xt, ld, &cands);
            if et.is_finite() && et <= e0 + 1e-4 * alpha * slope + tol_e {
                let pred = alpha * slope + 0.5 * alpha * alpha * curv;
                rho = if pred < 0.0 { (et - e0) / pred } else { 1.0 };
                ok = true;
                break;
            }
            alpha *= 0.5;
        }
        self.iters += 1;
        self.step_iters += 1;
        self.proj_cooldown = self.proj_cooldown.saturating_sub(1);
        if !ok {
            self.last_alpha = 0.0;
            self.mu = (self.mu * 10.0).max(1e-6);
            if self.mu > 1e10 {
                self.status = "line search failed".into();
                return Outcome::Stalled;
            }
            return Outcome::Progress;
        }
        self.x = xt;
        self.last_alpha = alpha;
        if rho > 0.75 && alpha >= 0.99 {
            self.mu = (self.mu / 3.0).max(1e-8);
        } else if rho < 0.25 || alpha < 0.2 {
            self.mu = (self.mu * 4.0).min(1e10);
        }
        Outcome::Progress
    }

    fn floor_active(&self, ld: &Loads) -> usize {
        let Some(f) = ld.floor else { return 0 };
        (0..self.model.n_mesh_nodes)
            .filter(|&n| {
                let d = self.x[n * 3 + 1] - f;
                d * d < ld.sh
            })
            .count()
    }

    fn min_distance(&self, active: &[Pair], ld: &Loads) -> f64 {
        let mut m = f64::INFINITY;
        if let Some(prims) = &self.model.prims {
            for &p in active {
                m = m.min(contact::pair_d2(prims, &self.x, p).sqrt());
            }
        }
        if let Some(f) = ld.floor {
            for n in 0..self.model.n_mesh_nodes {
                m = m.min(self.x[n * 3 + 1] - f);
            }
        }
        if let Some(pn) = self.model.plate {
            let yp = self.x[pn as usize * 3 + 1];
            for n in 0..self.model.n_mesh_nodes {
                m = m.min(yp - self.x[n * 3 + 1]);
            }
        }
        m
    }
}

impl Model {
    pub fn extend_pattern_pairs(
        &self,
        pat: &mut BlockPattern,
        pairs: &[Pair],
        plate_nodes: &[u32],
    ) {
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
}

impl InflatableSolver {
    fn newton_signature(&self) -> Vec<u64> {
        let st = &self.settings;
        let mut sig = vec![
            st.gravity_enabled as u64,
            st.floor_enabled as u64,
            st.press_plate_enabled as u64,
            st.press_plate_load_n.to_bits(),
            st.stabilize_base as u64,
            st.contact_enabled as u64,
            self.material.thickness_mm.to_bits(),
        ];
        let mut cids: Vec<i32> = self.target_pressures_pa.keys().copied().collect();
        cids.sort_unstable();
        for cid in cids {
            sig.push(cid as u64);
            sig.push(self.target_pressures_pa[&cid].to_bits());
            sig.push(self.chamber_gas.get(&cid).is_some_and(|g| g.sealed) as u64);
        }
        for w in &self.bound_weights {
            sig.push(w.enabled as u64);
            sig.push(w.mass_kg.to_bits());
        }
        for m in &self.mat_table.mats {
            sig.extend(
                [
                    m.e_warp,
                    m.e_weft,
                    m.g_bias,
                    m.toe_ratio,
                    m.warp_crimp,
                    m.weft_crimp,
                    m.b_warp,
                    m.b_weft,
                ]
                .map(f64::to_bits),
            );
        }
        sig
    }

    fn build_newton_state(&self, fresh: bool, opts: NewtonOptions) -> NewtonState {
        let mesh = &self.mesh;
        let n_v = mesh.num_vertices;
        let n_groups = mesh.weld_group.iter().copied().max().map_or(0, |m| m + 1);
        let vert_node: Vec<u32> = mesh.weld_group.iter().map(|&g| g as u32).collect();
        let plate = self.settings.press_plate_enabled.then_some(n_groups as u32);
        let n_nodes = n_groups + plate.is_some() as usize;

        let mut x = vec![0.0; n_nodes * 3];
        let mut cnt = vec![0.0; n_nodes];
        for (v, &node) in vert_node.iter().enumerate().take(n_v) {
            let n = node as usize;
            for k in 0..3 {
                x[n * 3 + k] += self.positions[v * 3 + k];
            }
            cnt[n] += 1.0;
        }
        for n in 0..n_groups {
            if cnt[n] > 0.0 {
                for k in 0..3 {
                    x[n * 3 + k] /= cnt[n];
                }
            }
        }
        let mut fixed = vec![false; n_nodes];
        if self.settings.stabilize_base {
            for &v in &mesh.base_stabilize_vertices {
                let n = vert_node[v] as usize;
                fixed[n] = true;
                for k in 0..3 {
                    x[n * 3 + k] = self.base_target_positions[v * 3 + k];
                }
            }
        }
        if let Some(pn) = plate {
            x[pn as usize * 3 + 1] = self.press_plate_y;
        }
        let mut free = vec![-1i32; n_nodes];
        let mut n_free = 0;
        for n in 0..n_nodes {
            if !fixed[n] && (cnt[n] > 0.0 || Some(n as u32) == plate) {
                free[n] = n_free as i32;
                n_free += 1;
            }
        }

        let mats: Vec<MemMat> = self
            .mat_table
            .mats
            .iter()
            .map(MemMat::from_params)
            .collect();
        let nd = |v: usize| vert_node[v];
        let mut tris = Vec::new();
        let mut edges = Vec::new();
        if self.material.is_orthotropic() {
            for (t, wt) in mesh.woven_tris.iter().enumerate() {
                if wt.inv_area == 0.0 {
                    continue;
                }
                tris.push(TriEl {
                    t: t as u32,
                    n: [nd(wt.i0), nd(wt.i1), nd(wt.i2)],
                    v: [wt.i0 as u32, wt.i1 as u32, wt.i2 as u32],
                    wt: *wt,
                    mat: self.mat_table.tri_mat[t],
                });
            }
        } else {
            for (e, ed) in mesh.cloth_edges.iter().enumerate() {
                let (a, b) = (nd(ed.v0), nd(ed.v1));
                if a == b {
                    continue;
                }
                edges.push(EdgeEl {
                    e: e as u32,
                    n: [a, b],
                    v: [ed.v0 as u32, ed.v1 as u32],
                    rest: ed.rest_len_m,
                    k: self.edge_stiffness[e],
                });
            }
        }
        let b_ref = self.mat_table.mats[0].b_warp;
        let mut hinges = Vec::new();
        for (i, bp) in mesh.bending_pairs.iter().enumerate() {
            let k = b_ref * bp.geom_weight.max(0.5) * self.mat_table.hinge_scale[i];
            let n = [nd(bp.e0), nd(bp.e1), nd(bp.opp0), nd(bp.opp1)];
            let distinct = (0..4).all(|a| (0..a).all(|b| n[a] != n[b]));
            if k <= 0.0 || !distinct {
                continue;
            }
            hinges.push(HingeEl {
                n,
                v: [bp.e0, bp.e1, bp.opp0, bp.opp1, bp.e0_b, bp.e1_b].map(|v| v as u32),
                rest: bp.rest_angle,
                k,
            });
        }
        let mut chambers = Vec::new();
        for surf in &mesh.chamber_surfaces {
            if surf.triangles.is_empty() {
                continue;
            }
            let vtris: Vec<[u32; 3]> = surf
                .triangles
                .as_chunks::<3>()
                .0
                .iter()
                .map(|t| [t[0] as u32, t[1] as u32, t[2] as u32])
                .collect();
            let ntris = vtris
                .iter()
                .map(|t| t.map(|v| vert_node[v as usize]))
                .collect();
            chambers.push(ChamberEl {
                cid: surf.chamber_id,
                tris: ntris,
                vtris,
                sign: 1.0,
            });
        }
        let mut node_mass = vec![0.0; n_nodes];
        for v in 0..n_v {
            node_mass[vert_node[v] as usize] += self.true_mass[v];
        }
        let mut node_wload = vec![0.0; n_nodes];
        for bw in &self.bound_weights {
            if bw.enabled && bw.mass_kg > 0.0 {
                for &(v, w) in &bw.bindings {
                    node_wload[vert_node[v] as usize] += bw.mass_kg * 9.81 * w;
                }
            }
        }
        let avg_edge = mesh.avg_edge_length_m.max(1e-5);
        let dhat = contact_thickness_m(&self.material, avg_edge);

        let prims = if self.settings.contact_enabled {
            let mut ptris: Vec<[u32; 3]> = Vec::new();
            for t in mesh.triangles.as_chunks::<3>().0 {
                let n = [nd(t[0]), nd(t[1]), nd(t[2])];
                if n[0] != n[1] && n[1] != n[2] && n[0] != n[2] {
                    ptris.push(n);
                }
            }
            let mut eset = HashSet::new();
            for t in &ptris {
                for k in 0..3 {
                    let (a, b) = (t[k], t[(k + 1) % 3]);
                    eset.insert((a.min(b), a.max(b)));
                }
            }
            let mut edges: Vec<[u32; 2]> = eset.into_iter().map(|(a, b)| [a, b]).collect();
            edges.sort_unstable();
            let edge_rest_sq = edges
                .iter()
                .map(|e| {
                    let (a, b) = (e[0] as usize * 3, e[1] as usize * 3);
                    (0..3).map(|k| (x[a + k] - x[b + k]).powi(2)).sum::<f64>()
                })
                .collect();
            let mut surf: Vec<u32> = ptris.iter().flatten().copied().collect();
            surf.sort_unstable();
            surf.dedup();
            Some(Prims {
                tris: ptris,
                edges,
                edge_rest_sq,
                surf_nodes: surf,
                banned: HashSet::new(),
            })
        } else {
            None
        };

        let mut model = Model {
            n_nodes,
            n_mesh_nodes: n_groups,
            vert_node,
            free,
            n_free,
            plate,
            tris,
            edges,
            hinges,
            chambers,
            node_mass,
            node_wload,
            mats,
            prims,
            avg_edge,
        };
        for i in 0..model.chambers.len() {
            let c = model.chamber_center(&model.chambers[i], &x);
            if model.chamber_volume(&model.chambers[i], &x, c) < 0.0 {
                model.chambers[i].sign = -1.0;
            }
        }

        // Pairs that start (nearly) touching cannot be resolved by a barrier; exclude them.
        if let Some(prims) = &mut model.prims {
            let cell = (avg_edge * 1.5).max(dhat * 4.0);
            let lim = (0.02 * dhat).powi(2);
            for p in contact::broad_phase(prims, &x, None, dhat, cell) {
                if contact::pair_d2(prims, &x, p) <= lim {
                    prims.banned.insert(contact::pair_key(p));
                }
            }
        }

        let p_max = self
            .target_pressures_pa
            .values()
            .fold(0.0_f64, |m, p| m.max(p.abs()));
        let g_max = (0..n_groups)
            .map(|n| {
                model.node_mass[n]
                    * if self.settings.gravity_enabled {
                        9.81
                    } else {
                        0.0
                    }
                    + model.node_wload[n]
            })
            .fold(0.0_f64, f64::max);
        let plate_f = if plate.is_some() {
            self.settings.press_plate_load_n.abs() / n_groups.max(1) as f64
        } else {
            0.0
        };
        let f_ref = (p_max * avg_edge * avg_edge)
            .max(g_max)
            .max(plate_f)
            .max(1e-6 * self.mat_table.mats[0].e_warp * avg_edge);
        let kappa = f_ref / (4.33 * dhat * dhat * dhat);

        let mut pattern = BlockPattern::new(n_free);
        model.extend_pattern(&mut pattern, &[], &[]);
        let s = if fresh && opts.continuation { 0.0 } else { 1.0 };
        let x_fresh = (fresh && !opts.continuation).then(|| x.clone());
        NewtonState {
            model,
            x,
            pattern,
            opts,
            s,
            ds: 0.5,
            mu: 1.0,
            kappa,
            dhat,
            f_ref,
            converged: false,
            iters: 0,
            step_iters: 0,
            last_alpha: 0.0,
            residual: f64::NAN,
            active: 0,
            min_dist: f64::INFINITY,
            written: Vec::new(),
            signature: self.newton_signature(),
            status: String::new(),
            last_loads: None,
            proj_cooldown: 0,
            x_fresh,
        }
    }

    fn newton_loads(&self, st: &NewtonState) -> Loads {
        let m = &st.model;
        let chamber = m
            .chambers
            .iter()
            .map(|ch| {
                let tgt = self
                    .target_pressures_pa
                    .get(&ch.cid)
                    .copied()
                    .unwrap_or(0.0);
                match self.chamber_gas.get(&ch.cid) {
                    Some(g) if g.sealed && g.mass_initialized => {
                        let t = if g.temp_k > 100.0 { g.temp_k } else { T_AIR_K };
                        ChLoad::Sealed(g.air_mass_kg * R_AIR * t)
                    }
                    _ => ChLoad::Regulated(st.s * tgt),
                }
            })
            .collect();
        Loads {
            chamber,
            centers: vec![[0.0; 3]; m.chambers.len()],
            gravity: if self.settings.gravity_enabled {
                9.81 * st.s
            } else {
                0.0
            },
            wload_scale: st.s,
            kappa: if m.prims.is_some() || self.settings.floor_enabled || m.plate.is_some() {
                st.kappa
            } else {
                0.0
            },
            sh: st.dhat * st.dhat,
            floor: self.settings.floor_enabled.then_some(self.floor_y),
            plate_load: if m.plate.is_some() {
                self.settings.press_plate_load_n * st.s
            } else {
                0.0
            },
            project_pressure: st.opts.project_pressure,
        }
    }

    /// Seals chambers flagged sealed whose gas mass is not yet set, at the current volume and target pressure.
    fn newton_seal_pending(&mut self, st: &NewtonState) -> bool {
        let mut any = false;
        for ch in &st.model.chambers {
            let tgt = self
                .target_pressures_pa
                .get(&ch.cid)
                .copied()
                .unwrap_or(0.0);
            if let Some(g) = self.chamber_gas.get_mut(&ch.cid)
                && g.sealed
                && !g.mass_initialized
            {
                let c = st.model.chamber_center(ch, &st.x);
                let v = st.model.chamber_volume(ch, &st.x, c).max(1e-9);
                g.air_mass_kg = air_mass_from_pv(tgt, v);
                g.temp_k = T_AIR_K;
                g.last_volume_m3 = v;
                g.mass_initialized = true;
                any = true;
            }
        }
        any
    }

    fn newton_prepare(&mut self) {
        let opts = self
            .newton_state
            .as_ref()
            .map(|s| s.opts.clone())
            .unwrap_or_default();
        let sig = self.newton_signature();
        let rebuild = match &self.newton_state {
            None => true,
            Some(st) => st.written != self.positions || st.signature != sig,
        };
        if rebuild {
            let fresh = self.step_count == 0
                && self
                    .newton_state
                    .as_ref()
                    .is_none_or(|s| s.written != self.positions);
            self.newton_state = Some(self.build_newton_state(fresh, opts));
        }
    }

    /// Runs Newton iterations for up to `budget_s` seconds. Returns true once converged at full load.
    fn newton_run(&mut self, budget_s: f64) -> bool {
        let t0 = Instant::now();
        self.newton_prepare();
        let mut st = self.newton_state.take().unwrap();
        if !st.converged {
            let mut ld = self.newton_loads(&st);
            while t0.elapsed().as_secs_f64() < budget_s {
                match st.iterate(&mut ld) {
                    Outcome::Converged => {
                        if st.s < 1.0 {
                            st.ds = if st.step_iters <= 6 {
                                (st.ds * 2.0).min(1.0)
                            } else if st.step_iters > 25 {
                                (st.ds * 0.5).max(0.02)
                            } else {
                                st.ds
                            };
                            st.s = (st.s + st.ds).min(1.0);
                            st.step_iters = 0;
                            ld = self.newton_loads(&st);
                        } else if self.newton_seal_pending(&st) {
                            st.signature = self.newton_signature();
                            ld = self.newton_loads(&st);
                        } else {
                            st.converged = true;
                            st.x_fresh = None;
                            st.status = "converged".into();
                            break;
                        }
                    }
                    Outcome::Progress
                        if st.iters < st.opts.direct_max_iters || st.x_fresh.is_none() => {}
                    Outcome::Progress | Outcome::Stalled => {
                        let Some(x0) = st.x_fresh.take() else { break };
                        st.x = x0;
                        st.s = 0.0;
                        st.ds = 0.5;
                        st.mu = 1.0;
                        st.step_iters = 0;
                        st.proj_cooldown = 0;
                        st.status.clear();
                        ld = self.newton_loads(&st);
                    }
                }
            }
            for (i, ch) in st.model.chambers.iter().enumerate() {
                ld.centers[i] = st.model.chamber_center(ch, &st.x);
            }
            self.newton_write_back(&mut st, &ld);
            st.last_loads = Some(ld);
        }
        let conv = st.converged;
        self.newton_state = Some(st);
        conv
    }

    fn newton_write_back(&mut self, st: &mut NewtonState, ld: &Loads) {
        let m = &st.model;
        let n_v = self.mesh.num_vertices;
        for v in 0..n_v {
            let n = m.vert_node[v] as usize;
            self.positions[v * 3..v * 3 + 3].copy_from_slice(&st.x[n * 3..n * 3 + 3]);
        }
        self.prev_positions.copy_from_slice(&self.positions);
        self.contact_detect_positions
            .copy_from_slice(&self.positions);
        self.velocities.fill(0.0);

        for (i, ch) in m.chambers.iter().enumerate() {
            let vol = m.chamber_volume(ch, &st.x, ld.centers[i]);
            let p = Model::chamber_pressure(ld, i, vol);
            self.effective_pressures_pa.insert(ch.cid, p);
            if let Some(g) = self.chamber_gas.get_mut(&ch.cid) {
                g.last_volume_m3 = vol;
                g.last_flow_kg_s = 0.0;
            }
        }

        if let Some(pn) = m.plate {
            let yp = st.x[pn as usize * 3 + 1];
            self.press_plate_y = yp;
            self.press_plate_vel = 0.0;
            let mut f = 0.0;
            let mut area = 0.0;
            for v in 0..n_v {
                let d = yp - self.positions[v * 3 + 1];
                if d * d < ld.sh {
                    area += self.mesh.vert_area[v];
                }
            }
            for n in 0..m.n_mesh_nodes {
                let d = yp - st.x[n * 3 + 1];
                if d > 0.0 && d * d < ld.sh {
                    f -= ld.kappa * contact::barrier(d * d, ld.sh).1 * 2.0 * d;
                }
            }
            self.last_plate_force_n = f;
            self.last_plate_contact_area_m2 = area;
        }

        self.newton_write_stress(st, ld);
        self.compute_vertex_normals();
        if !self.mesh.chamber_surfaces.is_empty() {
            self.cached_overlap_liters = self.compute_chamber_overlap_liters();
        }
        self.last_health = self.evaluate_health(false);
        self.last_convergence_residual = st.residual;
        self.step_count += 1;
        st.written = self.positions.clone();
    }

    fn newton_write_stress(&mut self, st: &NewtonState, ld: &Loads) {
        let m = &st.model;
        let pos = &self.positions;
        let n_v = self.mesh.num_vertices;
        let p3 = |v: u32| {
            let i = v as usize * 3;
            [pos[i], pos[i + 1], pos[i + 2]]
        };
        let mut fv = vec![0.0; n_v * 3];
        let mut add_f = |v: u32, g: &[f64], s: f64| {
            for k in 0..3 {
                fv[v as usize * 3 + k] -= s * g[k];
            }
        };

        self.vert_strain.fill(0.0);
        self.vert_tension_n_per_cm.fill(0.0);
        self.vert_util.fill(0.0);
        for el in &m.tris {
            let x = [p3(el.v[0]), p3(el.v[1]), p3(el.v[2])];
            let mat = &m.mats[el.mat as usize];
            let (_, g, _) = elements::membrane(&x, &el.wt, mat, false, false);
            for a in 0..3 {
                add_f(el.v[a], &g[a * 3..a * 3 + 3], 1.0);
            }
            let s = elements::membrane_stress(&x, &el.wt, mat);
            let (nu, nv) = (s.n_u.max(0.0), s.n_v.max(0.0));
            let principal = (0.5 * (nu + nv) + (0.5 * (nu - nv)).hypot(s.n_s)) / 100.0;
            let t = el.t as usize;
            let util =
                self.mat_table.mats[el.mat as usize].utilization(nu / 100.0, nv / 100.0, principal);
            self.tri_tension_n_per_cm[t] = principal;
            self.tri_util[t] = util;
            let w = self.mesh.tri_rest_area[t] / 3.0;
            let f = principal_stretch_pct(&x, &self.mesh.tri_inv_dm[t * 4..t * 4 + 4]);
            for &v in &el.v {
                let v = v as usize;
                self.vert_tension_n_per_cm[v] += principal * w;
                self.vert_util[v] += util * w;
                self.vert_strain[v] = self.vert_strain[v].max(f);
            }
        }
        if !m.tris.is_empty() {
            for v in 0..n_v {
                let va = self.mesh.vert_area[v];
                if va > 1e-10 {
                    self.vert_tension_n_per_cm[v] /= va;
                    self.vert_util[v] /= va;
                }
            }
        }
        for el in &m.edges {
            let (_, g, _) =
                elements::edge_spring(p3(el.v[0]), p3(el.v[1]), el.rest, el.k, false, false);
            add_f(el.v[0], &g[0..3], 1.0);
            add_f(el.v[1], &g[3..6], 1.0);
            let e = el.e as usize;
            let ed = &self.mesh.cloth_edges[e];
            let len = dense::norm(dense::sub(p3(el.v[1]), p3(el.v[0])));
            let f_n = (el.k * (len - el.rest)).max(0.0);
            let tn = f_n / (ed.rest_len_m * 100.0).max(0.1);
            self.edge_tension_n_per_cm[e] = tn;
            let mp = &self.mat_table.mats[self.mat_table.edge_mat[e] as usize];
            let un = tn / mp.s_warp.min(mp.s_weft);
            for v in [ed.v0, ed.v1] {
                self.vert_tension_n_per_cm[v] = self.vert_tension_n_per_cm[v].max(tn);
                self.vert_util[v] = self.vert_util[v].max(un);
            }
        }
        for h in &m.hinges {
            let x = [p3(h.v[0]), p3(h.v[1]), p3(h.v[2]), p3(h.v[3])];
            let (_, g, _) = elements::hinge(&x, h.rest, h.k, false);
            for (a, (va, vb)) in [(h.v[0], h.v[4]), (h.v[1], h.v[5])].into_iter().enumerate() {
                if va == vb {
                    add_f(va, &g[a * 3..a * 3 + 3], 1.0);
                } else {
                    add_f(va, &g[a * 3..a * 3 + 3], 0.5);
                    add_f(vb, &g[a * 3..a * 3 + 3], 0.5);
                }
            }
            add_f(h.v[2], &g[6..9], 1.0);
            add_f(h.v[3], &g[9..12], 1.0);
        }
        for (i, ch) in m.chambers.iter().enumerate() {
            let vol = m.chamber_volume(ch, &st.x, ld.centers[i]);
            let p = Model::chamber_pressure(ld, i, vol) * ch.sign;
            for t in &ch.vtris {
                let (a, b, c) = (p3(t[0]), p3(t[1]), p3(t[2]));
                let n = dense::cross(dense::sub(b, a), dense::sub(c, a));
                let f = dense::scale(n, -p / 6.0);
                for &v in t {
                    add_f(v, &f, 1.0);
                }
            }
        }
        let mut groups: HashMap<usize, Vec<usize>> = HashMap::new();
        for (s, stc) in self.mesh.seam_stitches.iter().enumerate() {
            groups
                .entry(self.mesh.weld_group[stc.v_a])
                .or_default()
                .push(s);
        }
        for stitches in groups.values() {
            let mut copies: Vec<usize> = Vec::new();
            let mut links = Vec::with_capacity(stitches.len());
            for &s in stitches {
                let stc = &self.mesh.seam_stitches[s];
                let mut local = |v: usize| {
                    copies.iter().position(|&c| c == v).unwrap_or_else(|| {
                        copies.push(v);
                        copies.len() - 1
                    })
                };
                links.push((
                    local(stc.v_a),
                    local(stc.v_b),
                    stc.stiffness_scale.max(1e-6),
                ));
            }
            let f: Vec<[f64; 3]> = copies
                .iter()
                .map(|&v| [fv[v * 3], fv[v * 3 + 1], fv[v * 3 + 2]])
                .collect();
            for (&s, t) in stitches.iter().zip(junction_split(&f, &links)) {
                let stc = &self.mesh.seam_stitches[s];
                self.stitch_tension_n_per_cm[s] = dense::norm(t) / (stc.spacing_m * 100.0).max(0.1);
            }
        }
    }

    /// Advances one frame with Newton-IPC. Returns false when not implemented so `step` falls back to XPBD.
    pub(super) fn step_newton_ipc(
        &mut self,
        _frame_dt: f64,
        _substeps: usize,
        _iterations: usize,
    ) -> bool {
        if !NEWTON_IPC_AVAILABLE {
            return false;
        }
        let t0 = Instant::now();
        let budget = self
            .newton_state
            .as_ref()
            .map_or(NewtonOptions::default().budget_ms, |s| s.opts.budget_ms);
        self.newton_run(budget * 1e-3);
        self.last_step_ms = t0.elapsed().as_secs_f64() * 1000.0;
        true
    }

    /// Runs Newton-IPC until converged or `max_seconds` elapse. Returns whether it converged.
    pub fn newton_ipc_solve(&mut self, max_seconds: f64) -> bool {
        let t0 = Instant::now();
        loop {
            let left = max_seconds - t0.elapsed().as_secs_f64();
            if left <= 0.0 {
                return false;
            }
            if self.newton_run(left.min(5.0)) {
                return true;
            }
            if self
                .newton_state
                .as_ref()
                .is_some_and(|s| !s.status.is_empty() && !s.converged)
            {
                return false;
            }
        }
    }

    pub fn set_newton_ipc_options(&mut self, opts: NewtonOptions) {
        self.newton_prepare();
        if let Some(st) = &mut self.newton_state {
            st.opts = opts;
        }
    }

    pub fn newton_ipc_state(&self) -> Option<&NewtonState> {
        self.newton_state.as_ref()
    }

    /// Loads at the current load factor with chamber centers taken from the current iterate.
    pub fn newton_ipc_loads(&self) -> Option<Loads> {
        let st = self.newton_state.as_ref()?;
        let mut ld = self.newton_loads(st);
        for (i, ch) in st.model.chambers.iter().enumerate() {
            ld.centers[i] = st.model.chamber_center(ch, &st.x);
        }
        Some(ld)
    }

    pub fn newton_ipc_telemetry(&self) -> Option<NewtonIpcTelemetry> {
        let st = self.newton_state.as_ref()?;
        if self.method != crate::sim::SolverMethod::NewtonIpc {
            return None;
        }
        Some(NewtonIpcTelemetry {
            load_factor: st.s,
            residual: st.residual,
            alpha: st.last_alpha,
            active_barriers: st.active,
            converged: st.converged,
            iterations: st.iters,
            damping: st.mu,
            min_distance_m: st.min_dist,
            dhat_m: st.dhat,
            excluded_pairs: st.model.prims.as_ref().map_or(0, |p| p.banned.len()),
            status: st.status.clone(),
        })
    }
}

fn principal_stretch_pct(x: &[[f64; 3]; 3], inv_dm: &[f64]) -> f64 {
    let e1 = dense::sub(x[1], x[0]);
    let e2 = dense::sub(x[2], x[0]);
    let (m00, m01, m10, m11) = (inv_dm[0], inv_dm[1], inv_dm[2], inv_dm[3]);
    let f0 = dense::add(dense::scale(e1, m00), dense::scale(e2, m10));
    let f1 = dense::add(dense::scale(e1, m01), dense::scale(e2, m11));
    let c00 = dense::dot(f0, f0);
    let c01 = dense::dot(f0, f1);
    let c11 = dense::dot(f1, f1);
    let disc = ((c00 - c11) * (c00 - c11) + 4.0 * c01 * c01).sqrt();
    let lam = (0.5 * (c00 + c11 + disc)).max(0.0);
    ((lam.sqrt() - 1.0).max(0.0) * 100.0).min(100.0)
}
