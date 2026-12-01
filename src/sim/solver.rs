use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};
use std::time::Instant;

use rayon::prelude::*;

use crate::model::types::*;
use crate::sim::materials::{FailureAvgKernel, MaterialTable, contact_thickness_m};
use crate::sim::mesher::{DomainPartition, SimMesh, build_sim_mesh};
use crate::sim::solver_method::SolverMethod;
use crate::sim::pneumatics::{
    ChamberGasState, MIN_GAUGE_PA, P_ATM_PA, R_AIR, RT_AIR, ReservoirState, T_AIR_K, ValveAction,
    air_mass_from_pv, step_chamber_gas_substeps,
};

pub(crate) mod newton_ipc;
mod vbd;

pub use newton_ipc::{NEWTON_IPC_AVAILABLE, NewtonIpcTelemetry};
pub use vbd::VBD_AVAILABLE;

const HASH_BUCKETS: usize = 16_384;
const HASH_MASK: usize = HASH_BUCKETS - 1;

/// Raw mutable slice pointer wrapper for race-free spatial-domain parallel XPBD sweeps.
/// Every domain in `DomainPartition::domains` is vertex-disjoint, so parallel threads touch
/// strictly disjoint indices in `positions`, `velocities`, `forces`, and per-element lambdas.
#[derive(Clone, Copy)]
struct SyncMutPtr<T>(*mut T);
unsafe impl<T: Send> Send for SyncMutPtr<T> {}
unsafe impl<T: Send> Sync for SyncMutPtr<T> {}

impl<T: Copy> SyncMutPtr<T> {
    #[inline(always)]
    unsafe fn get(self, idx: usize) -> T {
        unsafe { *self.0.add(idx) }
    }
    #[inline(always)]
    unsafe fn set(self, idx: usize, val: T) {
        unsafe {
            *self.0.add(idx) = val;
        }
    }
}

#[inline]
fn run_sep<F: Fn(usize) + Sync>(buckets: &[Vec<usize>], reverse: bool, f: &F) {
    if buckets.is_empty() {
        return;
    }
    let total: usize = buckets.iter().map(Vec::len).sum();
    if buckets.len() >= 2 && total >= 400 {
        if reverse {
            buckets.par_iter().for_each(|b| {
                for &idx in b.iter().rev() {
                    f(idx);
                }
            });
        } else {
            buckets.par_iter().for_each(|b| {
                for &idx in b {
                    f(idx);
                }
            });
        }
    } else if reverse {
        for b in buckets.iter().rev() {
            for &idx in b.iter().rev() {
                f(idx);
            }
        }
    } else {
        for b in buckets {
            for &idx in b {
                f(idx);
            }
        }
    }
}

#[inline]
fn run_partition<F: Fn(usize) + Sync>(part: &DomainPartition, reverse: bool, f: F) {
    if part.domains.len() <= 1 {
        if let Some(dom) = part.domains.first() {
            if reverse {
                for &idx in dom.iter().rev() {
                    f(idx);
                }
            } else {
                for &idx in dom {
                    f(idx);
                }
            }
        }
        return;
    }
    if reverse {
        for &idx in part.sep_tail.iter().rev() {
            f(idx);
        }
        run_sep(&part.sep_odd, true, &f);
        run_sep(&part.sep_even, true, &f);
        part.domains.par_iter().for_each(|dom| {
            for &idx in dom.iter().rev() {
                f(idx);
            }
        });
    } else {
        part.domains.par_iter().for_each(|dom| {
            for &idx in dom {
                f(idx);
            }
        });
        run_sep(&part.sep_even, false, &f);
        run_sep(&part.sep_odd, false, &f);
        for &idx in &part.sep_tail {
            f(idx);
        }
    }
}

#[inline]
fn hash_cell(ix: i32, iy: i32, iz: i32) -> usize {
    let h = (ix.wrapping_mul(73_856_093))
        ^ (iy.wrapping_mul(19_349_663))
        ^ (iz.wrapping_mul(83_492_791));
    (h as usize) & HASH_MASK
}

/// Zero-allocation flat counting-sort spatial hash table for swept triangle & edge AABBs.
struct FlatSpatialHash {
    counts: Vec<u32>,
    starts: Vec<u32>,
    cursor: Vec<u32>,
    entries: Vec<u32>,
    item_cells: Vec<(i32, i32, i32, i32, i32, i32)>,
}

impl FlatSpatialHash {
    fn new(n_items: usize) -> Self {
        Self {
            counts: vec![0; HASH_BUCKETS],
            starts: vec![0; HASH_BUCKETS + 1],
            cursor: vec![0; HASH_BUCKETS],
            entries: Vec::with_capacity(n_items * 4),
            item_cells: vec![(0, 0, 0, 0, 0, 0); n_items],
        }
    }

    fn finish_build(&mut self, n_items: usize) {
        self.counts.fill(0);
        let mut total_entries = 0usize;
        for &(ix0, ix1, iy0, iy1, iz0, iz1) in &self.item_cells[..n_items] {
            if ix0 > ix1 {
                continue;
            }
            for ix in ix0..=ix1 {
                for iy in iy0..=iy1 {
                    for iz in iz0..=iz1 {
                        self.counts[hash_cell(ix, iy, iz)] += 1;
                        total_entries += 1;
                    }
                }
            }
        }

        let mut acc = 0u32;
        for b in 0..HASH_BUCKETS {
            self.starts[b] = acc;
            self.cursor[b] = acc;
            acc += self.counts[b];
        }
        self.starts[HASH_BUCKETS] = acc;
        self.entries.resize(total_entries, 0);

        for t in 0..n_items {
            let (ix0, ix1, iy0, iy1, iz0, iz1) = self.item_cells[t];
            if ix0 > ix1 {
                continue;
            }
            let tu = t as u32;
            for ix in ix0..=ix1 {
                for iy in iy0..=iy1 {
                    for iz in iz0..=iz1 {
                        let b = hash_cell(ix, iy, iz);
                        let pos_idx = self.cursor[b] as usize;
                        self.entries[pos_idx] = tu;
                        self.cursor[b] += 1;
                    }
                }
            }
        }
    }

    fn build_swept_tris(
        &mut self,
        prev_pos: &[f64],
        pos: &[f64],
        tris: &[usize],
        aabb: &mut [f64],
        cell_size: f64,
        pad: f64,
    ) {
        let n_t = tris.len() / 3;
        let inv_cell = 1.0 / cell_size;
        let compute_one = |t: usize, ab: &mut [f64], cell: &mut (i32, i32, i32, i32, i32, i32)| {
            let a3 = tris[t * 3] * 3;
            let b3 = tris[t * 3 + 1] * 3;
            let c3 = tris[t * 3 + 2] * 3;
            let min_x = pos[a3]
                .min(pos[b3])
                .min(pos[c3])
                .min(prev_pos[a3])
                .min(prev_pos[b3])
                .min(prev_pos[c3])
                - pad;
            let max_x = pos[a3]
                .max(pos[b3])
                .max(pos[c3])
                .max(prev_pos[a3])
                .max(prev_pos[b3])
                .max(prev_pos[c3])
                + pad;
            let min_y = pos[a3 + 1]
                .min(pos[b3 + 1])
                .min(pos[c3 + 1])
                .min(prev_pos[a3 + 1])
                .min(prev_pos[b3 + 1])
                .min(prev_pos[c3 + 1])
                - pad;
            let max_y = pos[a3 + 1]
                .max(pos[b3 + 1])
                .max(pos[c3 + 1])
                .max(prev_pos[a3 + 1])
                .max(prev_pos[b3 + 1])
                .max(prev_pos[c3 + 1])
                + pad;
            let min_z = pos[a3 + 2]
                .min(pos[b3 + 2])
                .min(pos[c3 + 2])
                .min(prev_pos[a3 + 2])
                .min(prev_pos[b3 + 2])
                .min(prev_pos[c3 + 2])
                - pad;
            let max_z = pos[a3 + 2]
                .max(pos[b3 + 2])
                .max(pos[c3 + 2])
                .max(prev_pos[a3 + 2])
                .max(prev_pos[b3 + 2])
                .max(prev_pos[c3 + 2])
                + pad;
            ab[0] = min_x;
            ab[1] = max_x;
            ab[2] = min_y;
            ab[3] = max_y;
            ab[4] = min_z;
            ab[5] = max_z;
            if !min_x.is_finite() || !min_y.is_finite() || !min_z.is_finite() {
                *cell = (1, 0, 1, 0, 1, 0);
            } else {
                let ix0 = (min_x * inv_cell).floor() as i32;
                let ix1 = ((max_x * inv_cell).floor() as i32).min(ix0 + 5);
                let iy0 = (min_y * inv_cell).floor() as i32;
                let iy1 = ((max_y * inv_cell).floor() as i32).min(iy0 + 5);
                let iz0 = (min_z * inv_cell).floor() as i32;
                let iz1 = ((max_z * inv_cell).floor() as i32).min(iz0 + 5);
                *cell = (ix0, ix1, iy0, iy1, iz0, iz1);
            }
        };

        if n_t >= 1536 {
            aabb.par_chunks_exact_mut(6)
                .zip(self.item_cells.par_iter_mut())
                .enumerate()
                .for_each(|(t, (ab, cell))| compute_one(t, ab, cell));
        } else {
            for t in 0..n_t {
                compute_one(t, &mut aabb[t * 6..(t + 1) * 6], &mut self.item_cells[t]);
            }
        }
        self.finish_build(n_t);
    }

    fn build_swept_edges(
        &mut self,
        prev_pos: &[f64],
        pos: &[f64],
        edges: &[crate::sim::mesher::ClothEdge],
        aabb: &mut [f64],
        cell_size: f64,
        pad: f64,
    ) {
        let n_e = edges.len();
        let inv_cell = 1.0 / cell_size;
        let compute_one = |e: usize, ab: &mut [f64], cell: &mut (i32, i32, i32, i32, i32, i32)| {
            let a3 = edges[e].v0 * 3;
            let b3 = edges[e].v1 * 3;
            let min_x = pos[a3].min(pos[b3]).min(prev_pos[a3]).min(prev_pos[b3]) - pad;
            let max_x = pos[a3].max(pos[b3]).max(prev_pos[a3]).max(prev_pos[b3]) + pad;
            let min_y = pos[a3 + 1]
                .min(pos[b3 + 1])
                .min(prev_pos[a3 + 1])
                .min(prev_pos[b3 + 1])
                - pad;
            let max_y = pos[a3 + 1]
                .max(pos[b3 + 1])
                .max(prev_pos[a3 + 1])
                .max(prev_pos[b3 + 1])
                + pad;
            let min_z = pos[a3 + 2]
                .min(pos[b3 + 2])
                .min(prev_pos[a3 + 2])
                .min(prev_pos[b3 + 2])
                - pad;
            let max_z = pos[a3 + 2]
                .max(pos[b3 + 2])
                .max(prev_pos[a3 + 2])
                .max(prev_pos[b3 + 2])
                + pad;
            ab[0] = min_x;
            ab[1] = max_x;
            ab[2] = min_y;
            ab[3] = max_y;
            ab[4] = min_z;
            ab[5] = max_z;
            if !min_x.is_finite() || !min_y.is_finite() || !min_z.is_finite() {
                *cell = (1, 0, 1, 0, 1, 0);
            } else {
                let ix0 = (min_x * inv_cell).floor() as i32;
                let ix1 = ((max_x * inv_cell).floor() as i32).min(ix0 + 5);
                let iy0 = (min_y * inv_cell).floor() as i32;
                let iy1 = ((max_y * inv_cell).floor() as i32).min(iy0 + 5);
                let iz0 = (min_z * inv_cell).floor() as i32;
                let iz1 = ((max_z * inv_cell).floor() as i32).min(iz0 + 5);
                *cell = (ix0, ix1, iy0, iy1, iz0, iz1);
            }
        };

        if n_e >= 1536 {
            aabb.par_chunks_exact_mut(6)
                .zip(self.item_cells.par_iter_mut())
                .enumerate()
                .for_each(|(e, (ab, cell))| compute_one(e, ab, cell));
        } else {
            for e in 0..n_e {
                compute_one(e, &mut aabb[e * 6..(e + 1) * 6], &mut self.item_cells[e]);
            }
        }
        self.finish_build(n_e);
    }

    #[inline]
    fn bucket(&self, ix: i32, iy: i32, iz: i32) -> &[u32] {
        let b = hash_cell(ix, iy, iz);
        let s = self.starts[b] as usize;
        let e = self.starts[b + 1] as usize;
        &self.entries[s..e]
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn closest_point_on_triangle(
    px: f64,
    py: f64,
    pz: f64,
    ax: f64,
    ay: f64,
    az: f64,
    bx: f64,
    by: f64,
    bz: f64,
    cx: f64,
    cy: f64,
    cz: f64,
) -> (f64, f64, f64, f64, f64, f64) {
    let abx = bx - ax;
    let aby = by - ay;
    let abz = bz - az;
    let acx = cx - ax;
    let acy = cy - ay;
    let acz = cz - az;
    let apx = px - ax;
    let apy = py - ay;
    let apz = pz - az;
    let d1 = abx * apx + aby * apy + abz * apz;
    let d2 = acx * apx + acy * apy + acz * apz;
    if d1 <= 0.0 && d2 <= 0.0 {
        return (ax, ay, az, 1.0, 0.0, 0.0);
    }

    let bpx = px - bx;
    let bpy = py - by;
    let bpz = pz - bz;
    let d3 = abx * bpx + aby * bpy + abz * bpz;
    let d4 = acx * bpx + acy * bpy + acz * bpz;
    if d3 >= 0.0 && d4 <= d3 {
        return (bx, by, bz, 0.0, 1.0, 0.0);
    }

    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return (ax + v * abx, ay + v * aby, az + v * abz, 1.0 - v, v, 0.0);
    }

    let cpx = px - cx;
    let cpy = py - cy;
    let cpz = pz - cz;
    let d5 = abx * cpx + aby * cpy + abz * cpz;
    let d6 = acx * cpx + acy * cpy + acz * cpz;
    if d6 >= 0.0 && d5 <= d6 {
        return (cx, cy, cz, 0.0, 0.0, 1.0);
    }

    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return (ax + w * acx, ay + w * acy, az + w * acz, 1.0 - w, 0.0, w);
    }

    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return (
            bx + w * (cx - bx),
            by + w * (cy - by),
            bz + w * (cz - bz),
            0.0,
            1.0 - w,
            w,
        );
    }

    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    let u = 1.0 - v - w;
    (
        ax + abx * v + acx * w,
        ay + aby * v + acy * w,
        az + abz * v + acz * w,
        u,
        v,
        w,
    )
}

#[inline]
fn v3_sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn v3_add(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
fn v3_scale(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
fn v3_dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn v3_cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn v3_lerp(a: [f64; 3], b: [f64; 3], t: f64) -> [f64; 3] {
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    ]
}

/// Exact closest points between two 3D line segments [p0, p1] and [q0, q1] (Ericson §5.1.9).
/// Returns (s, r, c_a, c_b) with s, r in [0, 1].
#[inline]
fn closest_points_segments(
    p0: [f64; 3],
    p1: [f64; 3],
    q0: [f64; 3],
    q1: [f64; 3],
) -> (f64, f64, [f64; 3], [f64; 3]) {
    let d1 = v3_sub(p1, p0);
    let d2 = v3_sub(q1, q0);
    let r_vec = v3_sub(p0, q0);
    let a = v3_dot(d1, d1);
    let e = v3_dot(d2, d2);
    let f = v3_dot(d2, r_vec);

    let (s, t);
    if a <= 1e-18 && e <= 1e-18 {
        s = 0.0;
        t = 0.0;
    } else if a <= 1e-18 {
        s = 0.0;
        t = (f / e).clamp(0.0, 1.0);
    } else {
        let c = v3_dot(d1, r_vec);
        if e <= 1e-18 {
            t = 0.0;
            s = (-c / a).clamp(0.0, 1.0);
        } else {
            let b = v3_dot(d1, d2);
            let denom = a * e - b * b;
            let mut s_tmp = if denom > 1e-18 {
                ((b * f - c * e) / denom).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let mut t_tmp = (b * s_tmp + f) / e;
            if t_tmp < 0.0 {
                t_tmp = 0.0;
                s_tmp = (-c / a).clamp(0.0, 1.0);
            } else if t_tmp > 1.0 {
                t_tmp = 1.0;
                s_tmp = ((b - c) / a).clamp(0.0, 1.0);
            }
            s = s_tmp;
            t = t_tmp;
        }
    }
    let ca = v3_add(p0, v3_scale(d1, s));
    let cb = v3_add(q0, v3_scale(d2, t));
    (s, t, ca, cb)
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn dist_sq_point_tri_2d(
    px: f64,
    py: f64,
    ax: f64,
    ay: f64,
    bx: f64,
    by: f64,
    cx: f64,
    cy: f64,
) -> f64 {
    let (qx, qy, _, _, _, _) =
        closest_point_on_triangle(px, py, 0.0, ax, ay, 0.0, bx, by, 0.0, cx, cy, 0.0);
    let dx = px - qx;
    let dy = py - qy;
    dx * dx + dy * dy
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn dist_sq_seg_seg_2d(
    p0x: f64,
    p0y: f64,
    p1x: f64,
    p1y: f64,
    q0x: f64,
    q0y: f64,
    q1x: f64,
    q1y: f64,
) -> f64 {
    let (_, _, ca, cb) = closest_points_segments(
        [p0x, p0y, 0.0],
        [p1x, p1y, 0.0],
        [q0x, q0y, 0.0],
        [q1x, q1y, 0.0],
    );
    let d = v3_sub(ca, cb);
    v3_dot(d, d)
}

#[inline]
fn eval_cubic(c0: f64, c1: f64, c2: f64, c3: f64, t: f64) -> f64 {
    ((c3 * t + c2) * t + c1) * t + c0
}

/// Derivative-bracketed real cubic root solver on [0, 1], returning up to 3 sorted roots.
#[inline]
fn cubic_roots_01(c0: f64, c1: f64, c2: f64, c3: f64) -> ([f64; 3], usize) {
    let scale = c0.abs().max(c1.abs()).max(c2.abs()).max(c3.abs());
    if scale < 1e-24 {
        return ([0.0; 3], 0);
    }
    let mut pts = [0.0_f64; 4];
    let mut n_pts = 1usize;
    pts[0] = 0.0;

    // Derivative f'(t) = 3*c3*t^2 + 2*c2*t + c1
    let a = 3.0 * c3;
    let b = 2.0 * c2;
    let c = c1;
    if a.abs() > 1e-8 * scale {
        let disc = b * b - 4.0 * a * c;
        if disc > 0.0 {
            let sd = disc.sqrt();
            let inv_2a = 0.5 / a;
            let mut r1 = (-b - sd) * inv_2a;
            let mut r2 = (-b + sd) * inv_2a;
            if r1 > r2 {
                std::mem::swap(&mut r1, &mut r2);
            }
            if r1 > 1e-6 && r1 < 1.0 - 1e-6 {
                pts[n_pts] = r1;
                n_pts += 1;
            }
            if r2 > 1e-6 && r2 < 1.0 - 1e-6 && (n_pts == 1 || r2 > pts[n_pts - 1] + 1e-6) {
                pts[n_pts] = r2;
                n_pts += 1;
            }
        }
    } else if b.abs() > 1e-8 * scale {
        let r = -c / b;
        if r > 1e-6 && r < 1.0 - 1e-6 {
            pts[n_pts] = r;
            n_pts += 1;
        }
    }
    pts[n_pts] = 1.0;
    n_pts += 1;

    let mut roots = [0.0_f64; 3];
    let mut n_roots = 0usize;
    for seg in 0..(n_pts - 1) {
        let mut lo = pts[seg];
        let mut hi = pts[seg + 1];
        let mut flo = eval_cubic(c0, c1, c2, c3, lo);
        let fhi = eval_cubic(c0, c1, c2, c3, hi);
        if flo.abs() <= 1e-18 * scale {
            if n_roots == 0 || (lo - roots[n_roots - 1]).abs() > 1e-5 {
                roots[n_roots] = lo;
                n_roots += 1;
            }
            continue;
        }
        if (flo > 0.0 && fhi > 0.0) || (flo < 0.0 && fhi < 0.0) {
            continue;
        }
        for _ in 0..16 {
            let mid = 0.5 * (lo + hi);
            let fmid = eval_cubic(c0, c1, c2, c3, mid);
            if (flo > 0.0 && fmid > 0.0) || (flo < 0.0 && fmid < 0.0) {
                lo = mid;
                flo = fmid;
            } else {
                hi = mid;
            }
        }
        let r = 0.5 * (lo + hi);
        if n_roots == 0 || (r - roots[n_roots - 1]).abs() > 1e-5 {
            roots[n_roots] = r;
            n_roots += 1;
        }
    }
    (roots, n_roots)
}

/// Exact Continuous Collision Detection for a moving vertex p0->p1 vs moving triangle (a0,b0,c0)->(a1,b1,c1).
/// Returns Some((u, vb, w, sn)) where `sn` points back toward the approach side of the crossing.
#[inline]
#[allow(clippy::too_many_arguments)]
fn vt_ccd_crossing(
    p0: [f64; 3],
    p1: [f64; 3],
    a0: [f64; 3],
    a1: [f64; 3],
    b0: [f64; 3],
    b1: [f64; 3],
    c0: [f64; 3],
    c1: [f64; 3],
    tol: f64,
) -> Option<(f64, f64, f64, [f64; 3])> {
    let vp = v3_sub(p1, p0);
    let va = v3_sub(a1, a0);
    let vb_vel = v3_sub(b1, b0);
    let vc = v3_sub(c1, c0);

    let x0 = v3_sub(p0, a0);
    let xv = v3_sub(vp, va);
    let e10 = v3_sub(b0, a0);
    let e1v = v3_sub(vb_vel, va);
    let e20 = v3_sub(c0, a0);
    let e2v = v3_sub(vc, va);

    let n0 = v3_cross(e10, e20);
    let n1 = v3_add(v3_cross(e10, e2v), v3_cross(e1v, e20));
    let n2 = v3_cross(e1v, e2v);

    let k0 = v3_dot(x0, n0);
    let k1 = v3_dot(x0, n1) + v3_dot(xv, n0);
    let k2 = v3_dot(x0, n2) + v3_dot(xv, n1);
    let k3 = v3_dot(xv, n2);

    let (roots, n_roots) = cubic_roots_01(k0, k1, k2, k3);
    let tol_sq = tol * tol;
    for &t in &roots[..n_roots] {
        let pt = v3_lerp(p0, p1, t);
        let at = v3_lerp(a0, a1, t);
        let bt = v3_lerp(b0, b1, t);
        let ct = v3_lerp(c0, c1, t);
        let (qx, qy, qz, u, vb, w) = closest_point_on_triangle(
            pt[0], pt[1], pt[2], at[0], at[1], at[2], bt[0], bt[1], bt[2], ct[0], ct[1], ct[2],
        );
        let dx = pt[0] - qx;
        let dy = pt[1] - qy;
        let dz = pt[2] - qz;
        if dx * dx + dy * dy + dz * dz <= tol_sq {
            let nt_raw = v3_cross(v3_sub(bt, at), v3_sub(ct, at));
            let nt_len = v3_dot(nt_raw, nt_raw).sqrt();
            if nt_len < 1e-12 {
                continue;
            }
            let nt = v3_scale(nt_raw, 1.0 / nt_len);
            let v_tri = [
                u * va[0] + vb * vb_vel[0] + w * vc[0],
                u * va[1] + vb * vb_vel[1] + w * vc[1],
                u * va[2] + vb * vb_vel[2] + w * vc[2],
            ];
            let v_rel = v3_sub(vp, v_tri);
            let v_dot = v3_dot(v_rel, nt);
            let side = if v_dot.abs() > 1e-10 {
                if v_dot < 0.0 { 1.0 } else { -1.0 }
            } else if k0.abs() > 1e-18 {
                if k0 > 0.0 { 1.0 } else { -1.0 }
            } else {
                continue;
            };
            let sn_t = v3_scale(nt, side);
            // Align current triangle normal with the impact approach side
            let n1_raw = v3_cross(v3_sub(b1, a1), v3_sub(c1, a1));
            let n1_len = v3_dot(n1_raw, n1_raw).sqrt();
            let sn = if n1_len > 1e-12 {
                let n1_u = v3_scale(n1_raw, 1.0 / n1_len);
                if v3_dot(n1_u, sn_t) >= 0.0 {
                    n1_u
                } else {
                    v3_scale(n1_u, -1.0)
                }
            } else {
                sn_t
            };
            return Some((u, vb, w, sn));
        }
    }
    None
}

/// Exact Continuous Collision Detection for two moving edges (p0,p1) and (q0,q1).
/// Returns Some((s, r, sn)) where `sn` points from edge Q toward edge P on the approach side.
#[inline]
#[allow(clippy::too_many_arguments)]
fn ee_ccd_crossing(
    p0_0: [f64; 3],
    p0_1: [f64; 3],
    p1_0: [f64; 3],
    p1_1: [f64; 3],
    q0_0: [f64; 3],
    q0_1: [f64; 3],
    q1_0: [f64; 3],
    q1_1: [f64; 3],
    tol: f64,
) -> Option<(f64, f64, [f64; 3])> {
    let vp0 = v3_sub(p0_1, p0_0);
    let vp1 = v3_sub(p1_1, p1_0);
    let vq0 = v3_sub(q0_1, q0_0);
    let vq1 = v3_sub(q1_1, q1_0);

    let x0 = v3_sub(p0_0, q0_0);
    let xv = v3_sub(vp0, vq0);
    let e10 = v3_sub(p1_0, p0_0);
    let e1v = v3_sub(vp1, vp0);
    let e20 = v3_sub(q1_0, q0_0);
    let e2v = v3_sub(vq1, vq0);

    let n0 = v3_cross(e10, e20);
    let n1 = v3_add(v3_cross(e10, e2v), v3_cross(e1v, e20));
    let n2 = v3_cross(e1v, e2v);

    let k0 = v3_dot(x0, n0);
    let k1 = v3_dot(x0, n1) + v3_dot(xv, n0);
    let k2 = v3_dot(x0, n2) + v3_dot(xv, n1);
    let k3 = v3_dot(xv, n2);

    let (roots, n_roots) = cubic_roots_01(k0, k1, k2, k3);
    let tol_sq = tol * tol;
    for &t in &roots[..n_roots] {
        let pa = v3_lerp(p0_0, p0_1, t);
        let pb = v3_lerp(p1_0, p1_1, t);
        let qa = v3_lerp(q0_0, q0_1, t);
        let qb = v3_lerp(q1_0, q1_1, t);
        let (s, r, ca, cb) = closest_points_segments(pa, pb, qa, qb);
        let diff = v3_sub(ca, cb);
        if v3_dot(diff, diff) <= tol_sq {
            let v_a = [
                (1.0 - s) * vp0[0] + s * vp1[0],
                (1.0 - s) * vp0[1] + s * vp1[1],
                (1.0 - s) * vp0[2] + s * vp1[2],
            ];
            let v_b = [
                (1.0 - r) * vq0[0] + r * vq1[0],
                (1.0 - r) * vq0[1] + r * vq1[1],
                (1.0 - r) * vq0[2] + r * vq1[2],
            ];
            let v_rel = v3_sub(v_a, v_b);
            let nt_raw = v3_cross(v3_sub(pb, pa), v3_sub(qb, qa));
            let nt_len = v3_dot(nt_raw, nt_raw).sqrt();
            let sn = if nt_len > 1e-10 {
                let nt = v3_scale(nt_raw, 1.0 / nt_len);
                let v_dot = v3_dot(v_rel, nt);
                let side = if v_dot.abs() > 1e-10 {
                    if v_dot < 0.0 { 1.0 } else { -1.0 }
                } else if k0.abs() > 1e-18 {
                    if k0 > 0.0 { 1.0 } else { -1.0 }
                } else {
                    continue;
                };
                v3_scale(nt, side)
            } else {
                let vr_len = v3_dot(v_rel, v_rel).sqrt();
                if vr_len > 1e-10 {
                    v3_scale(v_rel, -1.0 / vr_len)
                } else {
                    continue;
                }
            };
            return Some((s, r, sn));
        }
    }
    None
}

/// Unified 4-vertex linear contact constraint for both Vertex-Triangle (VT) and Edge-Edge (EE):
///   sep = dot(w0*pos[v0] + w1*pos[v1] + w2*pos[v2] + w3*pos[v3], sn) >= d_target
///   VT: v=(v, ia, ib, ic), w=(+1, -u, -vb, -w)
///   EE: v=(a0, a1, b0, b1), w=(+(1-s), +s, -(1-r), -r)
#[derive(Clone, Copy)]
struct ContactHit {
    v0: usize,
    v1: usize,
    v2: usize,
    v3: usize,
    w0: f64,
    w1: f64,
    w2: f64,
    w3: f64,
    snx: f64,
    sny: f64,
    snz: f64,
    d_target: f64,
}

#[derive(Debug, Clone)]
pub struct ChamberVolumeInfo {
    pub chamber_id: i32,
    pub volume_liters: f64,
    pub pressure_kpa: f64,
    pub air_mass_g: f64,
    pub flow_rate_g_per_s: f64,
    pub sealed: bool,
}

#[derive(Debug, Clone)]
pub struct BoundWeight {
    pub id: String,
    pub name: String,
    pub mass_kg: f64,
    pub radius_m: f64,
    pub enabled: bool,
    /// (vertex_idx, normalized_weight) with sum(weights) == 1.0
    pub bindings: Vec<(usize, f64)>,
    /// Initial 3D weighted centroid (meters) for live ΔY lift/sag telemetry
    pub init_pos_m: [f64; 3],
}

#[derive(Debug, Clone)]
pub struct WeightTelemetry {
    pub id: String,
    pub name: String,
    pub mass_kg: f64,
    pub force_n: f64,
    pub enabled: bool,
    pub pos_m: [f64; 3],
    pub lift_cm: f64,
}

#[derive(Debug, Clone)]
pub struct SimTelemetry {
    pub step_count: usize,
    pub sim_time_s: f64,
    pub last_step_ms: f64,
    pub vertex_count: usize,
    pub triangle_count: usize,
    pub bend_angle_deg: f64,
    pub max_cloth_strain_pct: f64,
    /// Characteristic-length (~1.5 cm) area-averaged design cloth tension (N/cm).
    pub max_cloth_tension_n_per_cm: f64,
    /// Characteristic-length (~1.5 cm) length-averaged design seam tension (N/cm).
    pub max_seam_tension_n_per_cm: f64,
    /// Raw single-node peak cloth tension (N/cm) before characteristic-length averaging.
    pub peak_nodal_cloth_tension_n_per_cm: f64,
    /// Raw single-stitch peak seam tension (N/cm) before characteristic-length averaging.
    pub peak_nodal_seam_tension_n_per_cm: f64,
    /// Raw unaveraged single-node safety factor (compare with `overall_safety_factor` for convergence spread).
    pub peak_nodal_safety_factor: f64,
    pub cloth_safety_factor: f64,
    pub seam_safety_factor: f64,
    pub overall_safety_factor: f64,
    pub will_break: bool,
    pub failure_mode: String,
    pub volumes: Vec<ChamberVolumeInfo>,
    pub weights: Vec<WeightTelemetry>,
    pub overlap_liters: f64,
    pub contact_count: usize,
    pub floor_y: f64,
    pub press_plate_y: f64,
    pub effective_resolution_cm: f64,
    pub was_resolution_clamped: bool,
    pub backtrack_count: usize,
    pub last_step_backtracked: bool,
    pub intersection_count: usize,
    /// Bitmask of `STAB_*` flags: stabilizers that altered the physics during the last frame.
    pub stabilization_flags: u32,
    /// Max position correction in the final constraint iteration of the frame, relative to the
    /// average edge length. NaN when not measured (GPU).
    pub convergence_residual: f64,
    /// Effective inertial fabric mass / real fabric mass (mass scaling, floor and pressure scaling).
    pub effective_mass_ratio: f64,
    /// Newton-IPC solve progress; `None` for other solver methods.
    pub newton_ipc: Option<NewtonIpcTelemetry>,
}

pub const STAB_STARTUP: u32 = 1;
pub const STAB_BACKTRACK: u32 = 2;
pub const STAB_COOLDOWN: u32 = 4;
pub const STAB_DISP_CLAMP: u32 = 8;
pub const STAB_SPEED_CLAMP: u32 = 16;

impl SimTelemetry {
    pub fn stabilization_reasons(&self) -> Vec<&'static str> {
        [
            (STAB_STARTUP, "startup damping ramp"),
            (STAB_BACKTRACK, "backtrack retry"),
            (STAB_COOLDOWN, "recovery cooldown"),
            (STAB_DISP_CLAMP, "displacement clamp"),
            (STAB_SPEED_CLAMP, "speed clamp"),
        ]
        .into_iter()
        .filter(|(f, _)| self.stabilization_flags & f != 0)
        .map(|(_, r)| r)
        .collect()
    }
}

#[derive(Debug, Clone, Copy)]
struct StepStabilizationOverrides {
    pressure_ramp_scale: f64,
    damping_cap: f64,
    rayleigh_extra: f64,
    bend_boost: f64,
    disp_scale: f64,
    seam_gap_scale: f64,
}

impl Default for StepStabilizationOverrides {
    fn default() -> Self {
        Self {
            pressure_ramp_scale: 1.0,
            damping_cap: 1.0,
            rayleigh_extra: 0.0,
            bend_boost: 1.0,
            disp_scale: 1.0,
            seam_gap_scale: 1.0,
        }
    }
}

#[derive(Debug, Clone)]
struct StepHealthMetrics {
    is_finite: bool,
    max_strain_pct: f64,
    intersection_count: usize,
    /// (chamber_id, volume_liters, effective_pressure_pa)
    chamber_vols: Vec<(i32, f64, f64)>,
}

impl StepHealthMetrics {
    fn crumple_score(&self) -> f64 {
        if !self.is_finite {
            return 1e9;
        }
        (self.intersection_count as f64) * 1.0 + (self.max_strain_pct - 25.0).max(0.0) * 0.05
    }
}

#[derive(Clone)]
struct SolverCheckpoint {
    positions: Vec<f64>,
    prev_positions: Vec<f64>,
    contact_prev_positions: Vec<f64>,
    velocities: Vec<f64>,
    tri_tension_n_per_cm: Vec<f64>,
    tri_util: Vec<f64>,
    stitch_tension_n_per_cm: Vec<f64>,
    edge_tension_n_per_cm: Vec<f64>,
    effective_pressures_pa: Vec<(i32, f64)>,
    chamber_gas: Vec<(i32, ChamberGasState)>,
    reservoir: ReservoirState,
    press_plate_y: f64,
    press_plate_vel: f64,
    step_count: usize,
    sim_time_s: f64,
    had_contacts_last_step: bool,
}

pub struct InflatableSolver {
    method: SolverMethod,
    pub mesh: SimMesh,
    pub material: FabricMaterial,
    mat_table: MaterialTable,
    vert_util: Vec<f64>,
    tri_util: Vec<f64>,
    pub settings: SimSettings,
    pub positions: Vec<f64>,
    pub prev_positions: Vec<f64>,
    pressure_positions: Vec<f64>,
    multi_weld_groups: Vec<Vec<usize>>,
    pub velocities: Vec<f64>,
    pub forces: Vec<f64>,
    pub vert_normals: Vec<f64>,
    pub true_mass: Vec<f64>,
    base_inv_mass: Vec<f64>,
    pub inv_mass: Vec<f64>,
    pub bound_weights: Vec<BoundWeight>,
    pub base_target_positions: Vec<f64>,
    pub target_pressures_pa: HashMap<i32, f64>,
    pub effective_pressures_pa: HashMap<i32, f64>,
    pub chamber_gas: HashMap<i32, ChamberGasState>,
    pub reservoir: ReservoirState,
    last_setpoint_pa: HashMap<i32, f64>,

    // Isotropic fallback edge XPBD buffers
    edge_stiffness: Vec<f64>,
    edge_lambda: Vec<f64>,
    edge_comp_lambda: Vec<f64>,
    pub edge_tension_n_per_cm: Vec<f64>,

    // Woven orthotropic per-triangle XPBD buffers packed per triangle:
    // [lambda_u, comp_u, lambda_v, comp_v, lambda_s, lock_s]
    pub(crate) tri_lambdas: Vec<[f64; 6]>,
    pub tri_tension_n_per_cm: Vec<f64>,

    // Seam stitch XPBD buffers
    stitch_lambda: Vec<f64>,
    pub stitch_tension_n_per_cm: Vec<f64>,

    // Strain & visualization buffers
    pub vert_strain: Vec<f64>,
    pub vert_tension_n_per_cm: Vec<f64>,

    // Spatial hash & contacts
    contact_prev_positions: Vec<f64>,
    contact_deltas: Vec<[f64; 4]>,
    tri_aabb: Vec<f64>,
    spatial_hash: FlatSpatialHash,
    edge_aabb: Vec<f64>,
    edge_spatial_hash: FlatSpatialHash,
    contacts: Vec<ContactHit>,
    had_contacts_last_step: bool,

    // Floor & press plate
    pub floor_y: f64,
    pub press_plate_y: f64,
    press_plate_vel: f64,
    pub last_plate_force_n: f64,
    pub last_plate_contact_area_m2: f64,

    // Reference bend axis
    init_upper_axis: [f64; 3],
    init_lower_axis: [f64; 3],

    pub step_count: usize,
    seam_close_steps: usize,
    init_max_seam_gap: f64,
    has_holes: bool,
    pub sim_time_s: f64,
    pub last_step_ms: f64,
    cached_overlap_liters: f64,

    // Startup over-damping / smooth ramp stabilization (Option A)
    pub startup_stabilization_enabled: bool,
    // Crumple detection & adaptive checkpoint backtracking (Option B)
    pub adaptive_backtracking_enabled: bool,
    // Include live spatial-hash mesh self/inter-piece intersection detection in backtracking
    pub intersection_backtracking_enabled: bool,
    pub backtrack_count: usize,
    pub last_step_backtracked: bool,
    recovery_cooldown_steps: usize,
    stab_flags: u32,
    attempt_clamp_flags: u32,
    residual_scratch: Vec<f64>,
    last_convergence_residual: f64,
    last_inv_mass_scale: f64,
    last_health: StepHealthMetrics,
    chamber_ids_scratch: Vec<i32>,
    plate_touched_scratch: Vec<bool>,
    stitch_mw_nodes: Vec<(usize, usize)>,
    num_multiway_nodes: usize,
    failure_kernel: FailureAvgKernel,
    last_sub_tri_hash_valid: bool,
    checkpoint_scratch: SolverCheckpoint,
    newton_state: Option<newton_ipc::NewtonState>,
}

impl InflatableSolver {
    pub fn new(project: &InflatableProject) -> Self {
        let mesh = build_sim_mesh(project);
        let n_v = mesh.num_vertices;
        let n_t = mesh.num_triangles;
        let n_e = mesh.cloth_edges.len();
        let n_s = mesh.seam_stitches.len();

        let positions = mesh.init_positions.clone();
        let prev_positions = positions.clone();
        let contact_prev_positions = positions.clone();
        let base_target_positions = positions.clone();
        let velocities = vec![0.0; n_v * 3];
        let forces = vec![0.0; n_v * 3];
        let vert_normals = vec![0.0; n_v * 3];

        // Scale-invariant effective nodal mass:
        // - Quasi-static CAD mode (default): 120× inertial scaling for fast, stable static convergence
        // - True-Time Dynamics mode (toggleable): 30× inertial scaling (4× lighter -> 2× wave speed,
        //   paired with 2× substeps to preserve exact XPBD convergence N_sub * sqrt(m) = const)
        let mat_table = MaterialTable::build(project, &mesh);
        let scale_ref = (mesh.avg_edge_length_m / 0.03).clamp(0.01, 1.0);
        let (mass_mult, min_eff_mass) = if project.sim_settings.true_time_dynamics {
            (30.0, (0.0085 * scale_ref).max(0.0012))
        } else {
            (120.0, (0.035 * scale_ref).max(0.005))
        };
        let true_mass = mat_table.vert_true_mass.clone();
        let inv_mass: Vec<f64> = true_mass
            .iter()
            .map(|&tm| 1.0 / (tm * mass_mult).max(min_eff_mass))
            .collect();

        let edge_stiffness = isotropic_edge_stiffness(&mesh, &project.material, &mat_table);

        // Detect large initially open dart/cutout seams (> 3 cm) so stitches zip closed for a few
        // zero-pressure steps before pressure ramps up (prevents open-hole thrust jets & frame-1 shock).
        let mut init_max_seam_gap = 0.0_f64;
        for st in &mesh.seam_stitches {
            let (a, b) = (st.v_a * 3, st.v_b * 3);
            let d = ((positions[b] - positions[a]).powi(2)
                + (positions[b + 1] - positions[a + 1]).powi(2)
                + (positions[b + 2] - positions[a + 2]).powi(2))
            .sqrt();
            init_max_seam_gap = init_max_seam_gap.max(d);
        }
        let has_holes = project
            .pieces
            .iter()
            .any(|p| p.holes.as_ref().is_some_and(|h| !h.is_empty()));
        let startup_stabilization_enabled = true;
        let adaptive_backtracking_enabled = true;
        let step_close_m = (mesh.avg_edge_length_m * 0.9).clamp(0.008, 0.022);
        let seam_close_steps: usize = if (has_holes && init_max_seam_gap > 0.03)
            || init_max_seam_gap > 0.05
        {
            ((init_max_seam_gap / step_close_m).ceil() as usize).clamp(6, 24)
        } else {
            0
        };

        let mut target_pressures_pa = HashMap::new();
        let mut effective_pressures_pa = HashMap::new();
        let mut chamber_gas = HashMap::new();
        let mut last_setpoint_pa = HashMap::new();
        let reservoir = ReservoirState::from_settings(
            project.sim_settings.reservoir_pressure_kpa * 1000.0,
            project.sim_settings.reservoir_volume_l,
            project.sim_settings.compressor_flow_lpm,
        );
        let valve_tau_s = project
            .sim_settings
            .valve_response_ms
            .unwrap_or(0.0)
            .max(0.0)
            * 1e-3;
        let reg_flow_lim = project.sim_settings.regulated_flow_limited;
        for ch in &project.chambers {
            let pa = ch.pressure_kpa.clamp(-95.0, 2000.0) * 1000.0;
            target_pressures_pa.insert(ch.id, pa);
            last_setpoint_pa.insert(ch.id, pa);
            let init_p = if seam_close_steps > 0 || (reg_flow_lim && !ch.sealed) {
                0.0
            } else if startup_stabilization_enabled {
                pa * 0.08
            } else {
                pa * 0.25
            };
            effective_pressures_pa.insert(ch.id, init_p);
            let mut gas = ChamberGasState::from_chamber(
                ch.sealed,
                ch.valve_orifice_mm,
                ch.hose_inner_diam_mm,
                ch.hose_length_m,
            );
            gas.leak_diam_m = mat_table.chamber_leak_diam_m(project, &mesh, ch.id);
            gas.surface_area_m2 = MaterialTable::chamber_surface_area_m2(&mesh, ch.id);
            gas.valve_tau_s = valve_tau_s;
            gas.regulated_flow_limited = reg_flow_lim;
            gas.reg_setpoint_pa = pa;
            chamber_gas.insert(ch.id, gas);
        }

        let mut min_y = f64::INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        for i in 0..n_v {
            let y = positions[i * 3 + 1];
            min_y = min_y.min(y);
            max_y = max_y.max(y);
        }
        let floor_y = if min_y.is_finite() {
            min_y - 0.004
        } else {
            -0.1
        };
        let press_plate_y = if max_y.is_finite() {
            max_y + 0.012
        } else {
            0.2
        };

        let init_upper_axis = compute_role_axis(&mesh, &positions, BendRole::Upper);
        let init_lower_axis = compute_role_axis(&mesh, &positions, BendRole::Lower);

        // Precompute multi-vertex seam weld groups (2+ stitched vertices) so Step 1 can evaluate
        // watertight pressure normals without any sub-mm XPBD seam-slit force leak.
        let mut group_map: HashMap<usize, Vec<usize>> = HashMap::new();
        for (vi, &gid) in mesh.weld_group.iter().enumerate() {
            group_map.entry(gid).or_default().push(vi);
        }
        let mut multi_weld_groups: Vec<Vec<usize>> =
            group_map.into_values().filter(|g| g.len() >= 2).collect();
        multi_weld_groups.sort_unstable_by_key(|g| g[0]);
        let pressure_positions = positions.clone();

        let checkpoint_scratch = SolverCheckpoint {
            positions: positions.clone(),
            prev_positions: prev_positions.clone(),
            contact_prev_positions: contact_prev_positions.clone(),
            velocities: velocities.clone(),
            tri_tension_n_per_cm: vec![0.0; n_t],
            tri_util: vec![0.0; n_t],
            stitch_tension_n_per_cm: vec![0.0; n_s],
            edge_tension_n_per_cm: vec![0.0; n_e],
            effective_pressures_pa: effective_pressures_pa.iter().map(|(&k, &v)| (k, v)).collect(),
            chamber_gas: chamber_gas.iter().map(|(&k, &v)| (k, v)).collect(),
            reservoir,
            press_plate_y,
            press_plate_vel: 0.0,
            step_count: 0,
            sim_time_s: 0.0,
            had_contacts_last_step: false,
        };
        let last_health = StepHealthMetrics {
            is_finite: true,
            max_strain_pct: 0.0,
            intersection_count: 0,
            chamber_vols: Vec::with_capacity(mesh.chamber_surfaces.len()),
        };
        let mut chamber_ids_scratch: Vec<i32> = target_pressures_pa.keys().copied().collect();
        chamber_ids_scratch.sort_unstable();

        // Map each multi-way (3+ piece) stitch endpoint to a per-(seam_idx, vertex) force node
        // so resultant seam force sums only sibling stitches within the SAME seam (never double-
        // counting lens tips where two distinct 3-way seams share a corner vertex).
        let mut mw_map: HashMap<(usize, usize), usize> = HashMap::new();
        let mut stitch_mw_nodes: Vec<(usize, usize)> = Vec::with_capacity(n_s);
        for st in &mesh.seam_stitches {
            if st.stiffness_scale < 0.99 {
                let next_a = mw_map.len();
                let na = *mw_map.entry((st.seam_idx, st.v_a)).or_insert(next_a);
                let next_b = mw_map.len();
                let nb = *mw_map.entry((st.seam_idx, st.v_b)).or_insert(next_b);
                stitch_mw_nodes.push((na, nb));
            } else {
                stitch_mw_nodes.push((0, 0));
            }
        }
        let num_multiway_nodes = mw_map.len();
        let failure_kernel = FailureAvgKernel::build(&mesh);

        let mut solver = Self {
            mesh,
            material: project.material.clone(),
            mat_table,
            vert_util: vec![0.0; n_v],
            tri_util: vec![0.0; n_t],
            settings: project.sim_settings.clone(),
            positions,
            prev_positions,
            pressure_positions,
            multi_weld_groups,
            velocities,
            forces,
            vert_normals,
            true_mass,
            base_inv_mass: inv_mass.clone(),
            inv_mass,
            bound_weights: Vec::new(),
            base_target_positions,
            target_pressures_pa,
            effective_pressures_pa,
            chamber_gas,
            reservoir,
            last_setpoint_pa,
            edge_stiffness,
            edge_lambda: vec![0.0; n_e],
            edge_comp_lambda: vec![0.0; n_e],
            edge_tension_n_per_cm: vec![0.0; n_e],
            tri_lambdas: vec![[0.0; 6]; n_t],
            tri_tension_n_per_cm: vec![0.0; n_t],
            stitch_lambda: vec![0.0; n_s],
            stitch_tension_n_per_cm: vec![0.0; n_s],
            vert_strain: vec![0.0; n_v],
            vert_tension_n_per_cm: vec![0.0; n_v],
            tri_aabb: vec![0.0; n_t * 6],
            contact_prev_positions,
            contact_deltas: vec![[0.0; 4]; n_v],
            spatial_hash: FlatSpatialHash::new(n_t),
            edge_aabb: vec![0.0; n_e * 6],
            edge_spatial_hash: FlatSpatialHash::new(n_e),
            contacts: Vec::with_capacity(n_v),
            had_contacts_last_step: false,
            floor_y,
            press_plate_y,
            press_plate_vel: 0.0,
            last_plate_force_n: 0.0,
            last_plate_contact_area_m2: 0.0,
            init_upper_axis,
            init_lower_axis,
            step_count: 0,
            seam_close_steps,
            init_max_seam_gap,
            has_holes,
            sim_time_s: 0.0,
            last_step_ms: 0.0,
            cached_overlap_liters: 0.0,
            startup_stabilization_enabled,
            adaptive_backtracking_enabled,
            intersection_backtracking_enabled: true,
            backtrack_count: 0,
            last_step_backtracked: false,
            recovery_cooldown_steps: 0,
            stab_flags: 0,
            attempt_clamp_flags: 0,
            residual_scratch: vec![0.0; n_v * 3],
            last_convergence_residual: 0.0,
            last_inv_mass_scale: 1.0,
            method: SolverMethod::Xpbd,
            last_health,
            chamber_ids_scratch,
            plate_touched_scratch: vec![false; n_v],
            stitch_mw_nodes,
            num_multiway_nodes,
            failure_kernel,
            last_sub_tri_hash_valid: false,
            checkpoint_scratch,
            newton_state: None,
        };
        solver.rebuild_bound_weights(&project.weights);
        solver.compute_vertex_normals();
        solver.cached_overlap_liters = solver.compute_chamber_overlap_liters();
        solver.last_health = solver.evaluate_health(false);
        solver
    }

    pub fn rebuild_bound_weights(&mut self, weights: &[MountedWeight]) {
        self.bound_weights.clear();
        for w in weights {
            let Some(range) = self
                .mesh
                .piece_ranges
                .iter()
                .find(|r| r.piece_id == w.piece_id)
            else {
                continue;
            };
            if range.vert_start >= range.vert_end {
                continue;
            }
            let u_t = w.x * 0.01;
            let v_t = w.y * 0.01;
            let r_m = w.radius_cm.clamp(0.2, 30.0) * 0.01;
            let r_sq = r_m * r_m;

            let mut bindings: Vec<(usize, f64)> = Vec::new();
            let mut best_v = range.vert_start;
            let mut best_d2 = f64::INFINITY;
            for vi in range.vert_start..range.vert_end {
                let du = self.mesh.rest_uv[vi * 2] - u_t;
                let dv = self.mesh.rest_uv[vi * 2 + 1] - v_t;
                let d2 = du * du + dv * dv;
                if d2 < best_d2 {
                    best_d2 = d2;
                    best_v = vi;
                }
                if d2 <= r_sq {
                    let wt = 0.25 + 0.75 * (1.0 - d2 / r_sq);
                    bindings.push((vi, wt));
                }
            }
            if bindings.is_empty() {
                bindings.push((best_v, 1.0));
            } else {
                let sum: f64 = bindings.iter().map(|&(_, wt)| wt).sum();
                if sum > 1e-12 {
                    for (_, wt) in &mut bindings {
                        *wt /= sum;
                    }
                }
            }

            let mut init_pos_m = [0.0; 3];
            for &(vi, wt) in &bindings {
                init_pos_m[0] += self.mesh.init_positions[vi * 3] * wt;
                init_pos_m[1] += self.mesh.init_positions[vi * 3 + 1] * wt;
                init_pos_m[2] += self.mesh.init_positions[vi * 3 + 2] * wt;
            }
            self.bound_weights.push(BoundWeight {
                id: w.id.clone(),
                name: w.name.clone(),
                mass_kg: w.mass_kg.max(0.0),
                radius_m: r_m,
                enabled: w.enabled,
                bindings,
                init_pos_m,
            });
        }

        // Recompute effective inverse masses including mounted payload inertia
        let n_v = self.mesh.num_vertices;
        let mut extra_mass = vec![0.0_f64; n_v];
        for bw in &self.bound_weights {
            if !bw.enabled || bw.mass_kg <= 0.0 {
                continue;
            }
            for &(vi, wt) in &bw.bindings {
                extra_mass[vi] += bw.mass_kg * wt;
            }
        }
        for (i, &em) in extra_mass.iter().enumerate().take(n_v) {
            let base_im = self.base_inv_mass[i];
            if base_im <= 0.0 {
                self.inv_mass[i] = 0.0;
            } else {
                let base_m = 1.0 / base_im;
                self.inv_mass[i] = 1.0 / (base_m + em);
            }
        }
    }

    pub fn weight_centroid_3d(&self, bw: &BoundWeight) -> [f64; 3] {
        let mut c = [0.0; 3];
        for &(vi, wt) in &bw.bindings {
            c[0] += self.positions[vi * 3] * wt;
            c[1] += self.positions[vi * 3 + 1] * wt;
            c[2] += self.positions[vi * 3 + 2] * wt;
        }
        c
    }

    pub fn compute_chamber_volume_m3(&self, cid: i32) -> f64 {
        let pos = &self.positions;
        for surf in &self.mesh.chamber_surfaces {
            if surf.chamber_id != cid {
                continue;
            }
            let mut vol_m3 = 0.0;
            for tri in surf.triangles.as_chunks::<3>().0 {
                let (a, b, c) = (tri[0] * 3, tri[1] * 3, tri[2] * 3);
                let (ax, ay, az) = (pos[a], pos[a + 1], pos[a + 2]);
                let (bx, by, bz) = (pos[b], pos[b + 1], pos[b + 2]);
                let (cx, cy, cz) = (pos[c], pos[c + 1], pos[c + 2]);
                vol_m3 += (ax * (by * cz - bz * cy)
                    + ay * (bz * cx - bx * cz)
                    + az * (bx * cy - by * cx))
                    / 6.0;
            }
            return vol_m3.abs();
        }
        0.0
    }

    pub fn set_chamber_sealed(&mut self, cid: i32, sealed: bool) {
        let vol_m3 = self.compute_chamber_volume_m3(cid);
        let eff_pa = self
            .effective_pressures_pa
            .get(&cid)
            .copied()
            .unwrap_or(0.0);
        let gas = self
            .chamber_gas
            .entry(cid)
            .or_insert_with(|| ChamberGasState::from_chamber(sealed, 2.0, 4.0, 1.0));
        if sealed && (!gas.sealed || !gas.mass_initialized) && vol_m3 > 1e-6 {
            gas.air_mass_kg = air_mass_from_pv(eff_pa, vol_m3);
            gas.temp_k = T_AIR_K;
            gas.last_volume_m3 = vol_m3;
            gas.mass_initialized = true;
        }
        gas.sealed = sealed;
        if !sealed {
            gas.valve = ValveAction::Closed;
            gas.last_flow_kg_s = 0.0;
        }
    }

    pub fn set_chamber_valve(&mut self, cid: i32, action: ValveAction) {
        let vol_m3 = self.compute_chamber_volume_m3(cid);
        let eff_pa = self
            .effective_pressures_pa
            .get(&cid)
            .copied()
            .unwrap_or(0.0);
        let gas = self
            .chamber_gas
            .entry(cid)
            .or_insert_with(|| ChamberGasState::from_chamber(false, 2.0, 4.0, 1.0));
        if action != ValveAction::Closed {
            if (!gas.sealed || !gas.mass_initialized) && vol_m3 > 1e-6 {
                gas.air_mass_kg = air_mass_from_pv(eff_pa, vol_m3);
                gas.temp_k = T_AIR_K;
                gas.last_volume_m3 = vol_m3;
                gas.mass_initialized = true;
            }
            gas.sealed = true;
        }
        gas.valve = action;
    }

    fn recompute_base_masses(&mut self) {
        let n_v = self.mesh.num_vertices;
        let scale_ref = (self.mesh.avg_edge_length_m / 0.03).clamp(0.01, 1.0);
        let (mass_mult, min_eff_mass) = if self.settings.true_time_dynamics {
            (30.0, (0.0085 * scale_ref).max(0.0012))
        } else {
            (120.0, (0.035 * scale_ref).max(0.005))
        };
        for i in 0..n_v {
            let tm = self.mat_table.vert_true_mass[i];
            self.true_mass[i] = tm;
            let eff_m = (tm * mass_mult).max(min_eff_mass);
            self.base_inv_mass[i] = 1.0 / eff_m;
        }
    }

    pub fn update_live_parameters(&mut self, project: &InflatableProject) {
        let new_table = MaterialTable::build(project, &self.mesh);
        let dyn_changed = self.settings.true_time_dynamics != project.sim_settings.true_time_dynamics
            || new_table
                .vert_true_mass
                .iter()
                .zip(&self.mat_table.vert_true_mass)
                .any(|(a, b)| (a - b).abs() > 1e-12);
        self.mat_table = new_table;
        self.material = project.material.clone();
        self.settings = project.sim_settings.clone();
        self.reservoir.sync_settings(
            project.sim_settings.reservoir_pressure_kpa * 1000.0,
            project.sim_settings.reservoir_volume_l,
            project.sim_settings.compressor_flow_lpm,
        );
        let valve_tau_s = project
            .sim_settings
            .valve_response_ms
            .unwrap_or(0.0)
            .max(0.0)
            * 1e-3;
        let reg_flow_lim = project.sim_settings.regulated_flow_limited;
        if dyn_changed {
            self.recompute_base_masses();
        }
        for ch in &project.chambers {
            let pa = ch.pressure_kpa.clamp(-95.0, 2000.0) * 1000.0;
            let vol_m3 = self.compute_chamber_volume_m3(ch.id);
            let cur_eff = self
                .effective_pressures_pa
                .get(&ch.id)
                .copied()
                .unwrap_or(0.0);
            let leak_diam_m = self
                .mat_table
                .chamber_leak_diam_m(project, &self.mesh, ch.id);
            let surf_area_m2 = MaterialTable::chamber_surface_area_m2(&self.mesh, ch.id);
            let gas = self.chamber_gas.entry(ch.id).or_insert_with(|| {
                ChamberGasState::from_chamber(
                    ch.sealed,
                    ch.valve_orifice_mm,
                    ch.hose_inner_diam_mm,
                    ch.hose_length_m,
                )
            });
            gas.orifice_diam_m = (ch.valve_orifice_mm * 1e-3).clamp(1e-4, 0.05);
            gas.hose_diam_m = (ch.hose_inner_diam_mm * 1e-3).clamp(2e-4, 0.10);
            gas.hose_len_m = ch.hose_length_m.clamp(0.01, 50.0);
            gas.leak_diam_m = leak_diam_m;
            gas.surface_area_m2 = surf_area_m2;
            gas.valve_tau_s = valve_tau_s;
            gas.regulated_flow_limited = reg_flow_lim;
            gas.reg_setpoint_pa = pa;
            let prev_sp = self
                .last_setpoint_pa
                .insert(ch.id, pa)
                .unwrap_or(pa);
            if ch.sealed && !gas.sealed {
                if vol_m3 > 1e-6 {
                    gas.air_mass_kg = air_mass_from_pv(cur_eff, vol_m3);
                    gas.temp_k = T_AIR_K;
                    gas.last_volume_m3 = vol_m3;
                    gas.mass_initialized = true;
                }
                gas.sealed = true;
            } else if !ch.sealed && gas.sealed {
                gas.sealed = false;
                gas.valve = ValveAction::Closed;
                gas.last_flow_kg_s = 0.0;
                self.target_pressures_pa.insert(ch.id, pa);
            } else if ch.sealed {
                // Only adjust trapped air mass when the user explicitly changes the setpoint
                // (not when live sealed pressure drifts from compression or valve hold).
                if gas.valve == ValveAction::Closed
                    && (pa - prev_sp).abs() > 1.0
                    && vol_m3 > 1e-6
                {
                    gas.air_mass_kg = air_mass_from_pv(pa, vol_m3);
                    gas.temp_k = T_AIR_K;
                    gas.last_volume_m3 = vol_m3;
                    gas.mass_initialized = true;
                    self.effective_pressures_pa.insert(ch.id, pa);
                    self.target_pressures_pa.insert(ch.id, pa);
                }
            } else {
                self.target_pressures_pa.insert(ch.id, pa);
            }
            self.effective_pressures_pa.entry(ch.id).or_insert(0.0);
        }
        self.edge_stiffness = isotropic_edge_stiffness(&self.mesh, &self.material, &self.mat_table);
        self.chamber_ids_scratch.clear();
        self.chamber_ids_scratch
            .extend(self.target_pressures_pa.keys().copied());
        self.chamber_ids_scratch.sort_unstable();
        self.rebuild_bound_weights(&project.weights);
    }

    pub fn method(&self) -> SolverMethod {
        self.method
    }

    pub fn set_method(&mut self, method: SolverMethod) {
        self.method = method;
    }

    pub fn set_stabilization_modes(
        &mut self,
        startup_stabilization: bool,
        adaptive_backtracking: bool,
    ) {
        self.startup_stabilization_enabled = startup_stabilization;
        self.adaptive_backtracking_enabled = adaptive_backtracking;
        let step_close_m = (self.mesh.avg_edge_length_m * 0.9).clamp(0.008, 0.022);
        self.seam_close_steps = if (self.has_holes && self.init_max_seam_gap > 0.03)
            || self.init_max_seam_gap > 0.05
        {
            ((self.init_max_seam_gap / step_close_m).ceil() as usize).clamp(6, 24)
        } else {
            0
        };
        if self.step_count == 0 {
            for (&cid, &tgt) in &self.target_pressures_pa {
                let init_p = if self.seam_close_steps > 0 {
                    0.0
                } else if self.startup_stabilization_enabled {
                    tgt * 0.08
                } else {
                    tgt * 0.25
                };
                self.effective_pressures_pa.insert(cid, init_p);
            }
            self.last_health = self.evaluate_health(false);
        }
    }

    fn save_checkpoint(&mut self) {
        self.checkpoint_scratch
            .positions
            .copy_from_slice(&self.positions);
        self.checkpoint_scratch
            .prev_positions
            .copy_from_slice(&self.prev_positions);
        self.checkpoint_scratch
            .contact_prev_positions
            .copy_from_slice(&self.contact_prev_positions);
        self.checkpoint_scratch
            .velocities
            .copy_from_slice(&self.velocities);
        self.checkpoint_scratch
            .tri_tension_n_per_cm
            .copy_from_slice(&self.tri_tension_n_per_cm);
        self.checkpoint_scratch
            .tri_util
            .copy_from_slice(&self.tri_util);
        self.checkpoint_scratch
            .stitch_tension_n_per_cm
            .copy_from_slice(&self.stitch_tension_n_per_cm);
        self.checkpoint_scratch
            .edge_tension_n_per_cm
            .copy_from_slice(&self.edge_tension_n_per_cm);
        self.checkpoint_scratch.effective_pressures_pa.clear();
        self.checkpoint_scratch
            .effective_pressures_pa
            .extend(self.effective_pressures_pa.iter().map(|(&k, &v)| (k, v)));
        self.checkpoint_scratch.chamber_gas.clear();
        self.checkpoint_scratch
            .chamber_gas
            .extend(self.chamber_gas.iter().map(|(&k, &v)| (k, v)));
        self.checkpoint_scratch.reservoir = self.reservoir;
        self.checkpoint_scratch.press_plate_y = self.press_plate_y;
        self.checkpoint_scratch.press_plate_vel = self.press_plate_vel;
        self.checkpoint_scratch.step_count = self.step_count;
        self.checkpoint_scratch.sim_time_s = self.sim_time_s;
        self.checkpoint_scratch.had_contacts_last_step = self.had_contacts_last_step;
    }

    fn restore_checkpoint(&mut self) {
        self.positions
            .copy_from_slice(&self.checkpoint_scratch.positions);
        self.prev_positions
            .copy_from_slice(&self.checkpoint_scratch.prev_positions);
        self.contact_prev_positions
            .copy_from_slice(&self.checkpoint_scratch.contact_prev_positions);
        self.velocities
            .copy_from_slice(&self.checkpoint_scratch.velocities);
        self.tri_tension_n_per_cm
            .copy_from_slice(&self.checkpoint_scratch.tri_tension_n_per_cm);
        self.tri_util
            .copy_from_slice(&self.checkpoint_scratch.tri_util);
        self.stitch_tension_n_per_cm
            .copy_from_slice(&self.checkpoint_scratch.stitch_tension_n_per_cm);
        self.edge_tension_n_per_cm
            .copy_from_slice(&self.checkpoint_scratch.edge_tension_n_per_cm);
        self.effective_pressures_pa.clear();
        for &(k, v) in &self.checkpoint_scratch.effective_pressures_pa {
            self.effective_pressures_pa.insert(k, v);
        }
        self.chamber_gas.clear();
        for &(k, v) in &self.checkpoint_scratch.chamber_gas {
            self.chamber_gas.insert(k, v);
        }
        self.reservoir = self.checkpoint_scratch.reservoir;
        self.press_plate_y = self.checkpoint_scratch.press_plate_y;
        self.press_plate_vel = self.checkpoint_scratch.press_plate_vel;
        self.step_count = self.checkpoint_scratch.step_count;
        self.sim_time_s = self.checkpoint_scratch.sim_time_s;
        self.had_contacts_last_step = self.checkpoint_scratch.had_contacts_last_step;
    }

    /// Fast O(E) spatial-hash edge-pierces-triangle intersection counter (skips shared/seam weld groups).
    pub fn count_mesh_intersections_fast(&mut self) -> usize {
        self.count_mesh_intersections_internal(false)
    }

    pub(crate) fn count_mesh_intersections_for_mesh(mesh: &SimMesh, pos: &[f64]) -> usize {
        let n_t = mesh.num_triangles;
        let n_e = mesh.cloth_edges.len();
        if n_t == 0 || n_e == 0 {
            return 0;
        }
        let avg_edge = mesh.avg_edge_length_m.max(1e-5);
        let d_contact = (avg_edge * 0.15).clamp(1e-5, 0.0035);
        let cell = (avg_edge * 1.5).max(d_contact * 4.0);
        let mut sh = FlatSpatialHash::new(n_t);
        let mut tri_aabb = vec![0.0_f64; n_t * 6];
        sh.build_swept_tris(pos, pos, &mesh.triangles, &mut tri_aabb, cell, 1e-4);
        Self::count_mesh_intersections_with_hash(mesh, pos, &tri_aabb, &sh, cell)
    }

    fn count_mesh_intersections_internal(&mut self, reuse_existing_tri_hash: bool) -> usize {
        let n_t = self.mesh.num_triangles;
        let n_e = self.mesh.cloth_edges.len();
        if n_t == 0 || n_e == 0 {
            return 0;
        }
        let avg_edge = self.mesh.avg_edge_length_m.max(1e-5);
        let d_contact = (avg_edge * 0.15).clamp(1e-5, 0.0035);
        let cell = (avg_edge * 1.5).max(d_contact * 4.0);
        if !reuse_existing_tri_hash {
            self.spatial_hash.build_swept_tris(
                &self.positions,
                &self.positions,
                &self.mesh.triangles,
                &mut self.tri_aabb,
                cell,
                1e-4,
            );
        }
        Self::count_mesh_intersections_with_hash(
            &self.mesh,
            &self.positions,
            &self.tri_aabb,
            &self.spatial_hash,
            cell,
        )
    }

    fn count_mesh_intersections_with_hash(
        mesh: &SimMesh,
        pos: &[f64],
        tri_aabb: &[f64],
        spatial_hash: &FlatSpatialHash,
        cell: f64,
    ) -> usize {
        let n_e = mesh.cloth_edges.len();
        let inv_cell = 1.0 / cell;
        let tris = &mesh.triangles;
        let wg = &mesh.weld_group;
        let starts = &spatial_hash.starts;
        let entries = &spatial_hash.entries;
        let edges = &mesh.cloth_edges;

        let check_edge = |ed: &crate::sim::mesher::ClothEdge| -> usize {
            let v0 = ed.v0;
            let v1 = ed.v1;
            let wg0 = wg[v0];
            let wg1 = wg[v1];
            let p0x = pos[v0 * 3];
            let p0y = pos[v0 * 3 + 1];
            let p0z = pos[v0 * 3 + 2];
            let p1x = pos[v1 * 3];
            let p1y = pos[v1 * 3 + 1];
            let p1z = pos[v1 * 3 + 2];
            let dx = p1x - p0x;
            let dy = p1y - p0y;
            let dz = p1z - p0z;

            let emin_x = p0x.min(p1x);
            let emax_x = p0x.max(p1x);
            let emin_y = p0y.min(p1y);
            let emax_y = p0y.max(p1y);
            let emin_z = p0z.min(p1z);
            let emax_z = p0z.max(p1z);

            let ix0 = (emin_x * inv_cell).floor() as i32;
            let ix1 = ((emax_x * inv_cell).floor() as i32).min(ix0 + 4);
            let iy0 = (emin_y * inv_cell).floor() as i32;
            let iy1 = ((emax_y * inv_cell).floor() as i32).min(iy0 + 4);
            let iz0 = (emin_z * inv_cell).floor() as i32;
            let iz1 = ((emax_z * inv_cell).floor() as i32).min(iz0 + 4);
            let multi_cell = ix0 != ix1 || iy0 != iy1 || iz0 != iz1;

            let mut seen = [u32::MAX; 32];
            let mut n_seen = 0usize;
            let mut hits = 0usize;

            for ix in ix0..=ix1 {
                for iy in iy0..=iy1 {
                    for iz in iz0..=iz1 {
                        let b = hash_cell(ix, iy, iz);
                        let s = starts[b] as usize;
                        let e = starts[b + 1] as usize;
                        for &tu in &entries[s..e] {
                            let t = tu as usize;
                            let tb = t * 6;
                            // tri_aabb layout: [min_x, max_x, min_y, max_y, min_z, max_z]
                            if emax_x < tri_aabb[tb]
                                || emin_x > tri_aabb[tb + 1]
                                || emax_y < tri_aabb[tb + 2]
                                || emin_y > tri_aabb[tb + 3]
                                || emax_z < tri_aabb[tb + 4]
                                || emin_z > tri_aabb[tb + 5]
                            {
                                continue;
                            }
                            let i0 = tris[t * 3];
                            let i1 = tris[t * 3 + 1];
                            let i2 = tris[t * 3 + 2];
                            let wga = wg[i0];
                            let wgb = wg[i1];
                            let wgc = wg[i2];
                            if wg0 == wga
                                || wg0 == wgb
                                || wg0 == wgc
                                || wg1 == wga
                                || wg1 == wgb
                                || wg1 == wgc
                            {
                                continue;
                            }
                            if multi_cell {
                                let mut dup = false;
                                for &prev_t in &seen[..n_seen] {
                                    if prev_t == tu {
                                        dup = true;
                                        break;
                                    }
                                }
                                if dup {
                                    continue;
                                }
                                if n_seen < 32 {
                                    seen[n_seen] = tu;
                                    n_seen += 1;
                                }
                            }

                            // Strict interior Möller-Trumbore segment-vs-triangle pierce test
                            let (a3, b3, c3) = (i0 * 3, i1 * 3, i2 * 3);
                            let ax = pos[a3];
                            let ay = pos[a3 + 1];
                            let az = pos[a3 + 2];
                            let e1x = pos[b3] - ax;
                            let e1y = pos[b3 + 1] - ay;
                            let e1z = pos[b3 + 2] - az;
                            let e2x = pos[c3] - ax;
                            let e2y = pos[c3 + 1] - ay;
                            let e2z = pos[c3 + 2] - az;

                            let hx = dy * e2z - dz * e2y;
                            let hy = dz * e2x - dx * e2z;
                            let hz = dx * e2y - dy * e2x;
                            let det = e1x * hx + e1y * hy + e1z * hz;
                            if det.abs() < 1e-10 {
                                continue;
                            }
                            let inv_det = 1.0 / det;
                            let sx = p0x - ax;
                            let sy = p0y - ay;
                            let sz = p0z - az;
                            let u = (sx * hx + sy * hy + sz * hz) * inv_det;
                            if u <= 1e-4 || u >= 1.0 - 1e-4 {
                                continue;
                            }
                            let qx = sy * e1z - sz * e1y;
                            let qy = sz * e1x - sx * e1z;
                            let qz = sx * e1y - sy * e1x;
                            let v = (dx * qx + dy * qy + dz * qz) * inv_det;
                            if v <= 1e-4 || u + v >= 1.0 - 1e-4 {
                                continue;
                            }
                            let seg_t = (e2x * qx + e2y * qy + e2z * qz) * inv_det;
                            if seg_t > 1e-4 && seg_t < 1.0 - 1e-4 {
                                hits += 1;
                            }
                        }
                    }
                }
            }
            hits
        };

        if n_e >= 1536 {
            edges.par_iter().map(check_edge).sum()
        } else {
            edges.iter().map(check_edge).sum()
        }
    }

    fn evaluate_health(&mut self, reuse_existing_tri_hash: bool) -> StepHealthMetrics {
        let mut is_finite = true;
        for &v in &self.positions {
            if !v.is_finite() {
                is_finite = false;
                break;
            }
        }
        if !is_finite {
            return StepHealthMetrics {
                is_finite: false,
                max_strain_pct: 999.0,
                intersection_count: usize::MAX / 2,
                chamber_vols: Vec::new(),
            };
        }

        // `vert_strain` is already stored in percent (0..100).
        let max_strain_pct = self.vert_strain.iter().copied().fold(0.0_f64, f64::max);

        let mut chamber_vols = Vec::with_capacity(self.mesh.chamber_surfaces.len());
        for surf in &self.mesh.chamber_surfaces {
            let cid = surf.chamber_id;
            let vol_l = self.compute_chamber_volume_m3(cid) * 1000.0;
            let eff_p = self.effective_pressures_pa.get(&cid).copied().unwrap_or(0.0);
            chamber_vols.push((cid, vol_l, eff_p));
        }

        let intersection_count = self.count_mesh_intersections_internal(reuse_existing_tri_hash);

        StepHealthMetrics {
            is_finite: true,
            max_strain_pct,
            intersection_count,
            chamber_vols,
        }
    }

    fn detect_crumple_reason(
        before: &StepHealthMetrics,
        after: &StepHealthMetrics,
        use_intersections: bool,
    ) -> Option<&'static str> {
        if !after.is_finite {
            return Some("non_finite");
        }
        // 1. Sudden severe elastic strain explosion (dynamic blow-up; ignore normal 1-sliver corner stretch)
        if after.max_strain_pct > 85.0
            && after.max_strain_pct > before.max_strain_pct * 2.0 + 30.0
        {
            return Some("strain_spike");
        }
        // 2. Sudden newly created mesh-to-mesh / self intersections (tunneling / wall punch-through):
        //    - First breach out of a clean state (< 4 -> >= 4) catches gradual 0->2->4 creep;
        //    - Once grazing exists (>= 4), require a >= +50% surge (min +3) so +/-3 seam jitter
        //      never thrashes backtracking.
        let isect_delta_req = (before.intersection_count / 2).max(3);
        let first_breach = (before.intersection_count < 4 && after.intersection_count >= 4)
            || (before.intersection_count == 0 && after.intersection_count >= 3);
        let major_surge = after.intersection_count
            >= before.intersection_count.saturating_add(isect_delta_req)
            && after.intersection_count >= 4;
        if use_intersections && (first_breach || major_surge) {
            return Some("mesh_intersection");
        }
        // 3. Sudden volume collapse (>12% drop in one frame) in an already-inflated pressurized chamber
        for &(cid, v_after, p_after) in &after.chamber_vols {
            if p_after < 2000.0 {
                continue;
            }
            if let Some(&(_, v_before, p_before)) =
                before.chamber_vols.iter().find(|&&(id, _, _)| id == cid)
            {
                if v_before > 0.10
                    && p_after >= p_before * 0.90
                    && v_after < v_before * 0.88
                {
                    return Some("volume_collapse");
                }
            }
        }
        None
    }

    fn is_crumple_or_instability(
        before: &StepHealthMetrics,
        after: &StepHealthMetrics,
        use_intersections: bool,
    ) -> bool {
        Self::detect_crumple_reason(before, after, use_intersections).is_some()
    }

    pub fn reset(&mut self) {
        self.positions.copy_from_slice(&self.mesh.init_positions);
        self.prev_positions
            .copy_from_slice(&self.mesh.init_positions);
        self.contact_prev_positions
            .copy_from_slice(&self.mesh.init_positions);
        self.velocities.fill(0.0);
        self.forces.fill(0.0);
        self.vert_strain.fill(0.0);
        self.vert_tension_n_per_cm.fill(0.0);
        self.edge_tension_n_per_cm.fill(0.0);
        self.tri_tension_n_per_cm.fill(0.0);
        self.tri_util.fill(0.0);
        self.stitch_tension_n_per_cm.fill(0.0);
        for (&cid, &tgt) in &self.target_pressures_pa {
            let init_p = if self.seam_close_steps > 0 {
                0.0
            } else if self.startup_stabilization_enabled {
                tgt * 0.08
            } else {
                tgt * 0.25
            };
            self.effective_pressures_pa.insert(cid, init_p);
        }
        for gas in self.chamber_gas.values_mut() {
            gas.air_mass_kg = 0.0;
            gas.temp_k = T_AIR_K;
            gas.last_volume_m3 = 0.0;
            gas.mass_initialized = false;
            gas.spool_pos = 0.0;
            gas.last_res_draw_kg = 0.0;
            gas.valve = ValveAction::Closed;
            gas.last_flow_kg_s = 0.0;
        }
        self.reservoir = ReservoirState::from_settings(
            self.settings.reservoir_pressure_kpa * 1000.0,
            self.settings.reservoir_volume_l,
            self.settings.compressor_flow_lpm,
        );
        self.step_count = 0;
        self.had_contacts_last_step = false;
        self.sim_time_s = 0.0;
        self.press_plate_vel = 0.0;
        self.last_plate_force_n = 0.0;
        self.last_plate_contact_area_m2 = 0.0;
        self.backtrack_count = 0;
        self.last_step_backtracked = false;
        self.recovery_cooldown_steps = 0;
        self.stab_flags = 0;
        self.last_convergence_residual = 0.0;
        let mut max_y = f64::NEG_INFINITY;
        for i in 0..self.mesh.num_vertices {
            max_y = max_y.max(self.positions[i * 3 + 1]);
        }
        if max_y.is_finite() {
            self.press_plate_y = max_y + 0.012;
        }
        self.compute_vertex_normals();
        self.cached_overlap_liters = self.compute_chamber_overlap_liters();
        self.last_sub_tri_hash_valid = false;
        self.last_health = self.evaluate_health(false);
    }

    pub fn step(&mut self, frame_dt: f64, substeps: usize, iterations: usize) {
        let handled = match self.method {
            SolverMethod::Xpbd => false,
            SolverMethod::Vbd => self.step_vbd(frame_dt, substeps, iterations),
            SolverMethod::NewtonIpc => self.step_newton_ipc(frame_dt, substeps, iterations),
        };
        if handled {
            return;
        }
        let t0 = Instant::now();
        self.last_step_backtracked = false;
        self.stab_flags = 0;

        // In True-Time Dynamics mode (30× effective mass = 4× lighter than quasi-static 120×),
        // elastic waves travel 2× faster -> automatically double substeps for XPBD convergence & CCD capture.
        let base_substeps = if self.settings.true_time_dynamics {
            (substeps.max(1) * 2).min(96)
        } else {
            substeps.max(1)
        };
        let base_damp_ref = if self.settings.true_time_dynamics {
            0.985
        } else {
            0.85
        };

        // Compute base stabilization overrides from Option A (startup envelope) + cooldown
        let mut base_ov = StepStabilizationOverrides::default();
        if self.startup_stabilization_enabled && self.step_count < 24 {
            self.stab_flags |= STAB_STARTUP;
            let u = 1.0 - (self.step_count as f64) / 24.0;
            let w = u * u;
            // Viscous startup damping + Rayleigh anti-wrinkle damping + temporary bending guard
            // without starving initial inflation pressure
            base_ov.damping_cap = base_ov.damping_cap.min(base_damp_ref - 0.33 * w);
            base_ov.rayleigh_extra = base_ov.rayleigh_extra.max(0.28 * w);
            base_ov.bend_boost = base_ov.bend_boost.max(1.0 + 3.0 * w);
            base_ov.disp_scale = base_ov.disp_scale.min(1.0 - 0.30 * w);
        }
        let mut sub_eff = base_substeps;
        let in_cooldown = self.recovery_cooldown_steps > 0;
        if self.recovery_cooldown_steps > 0 {
            self.stab_flags |= STAB_COOLDOWN;
            let cw = (self.recovery_cooldown_steps as f64) / 6.0;
            base_ov.damping_cap = base_ov.damping_cap.min(base_damp_ref - 0.22 * cw);
            base_ov.rayleigh_extra = base_ov.rayleigh_extra.max(0.20 * cw);
            base_ov.bend_boost = base_ov.bend_boost.max(1.0 + 2.0 * cw);
            sub_eff = ((sub_eff as f64) * 1.5).round() as usize;
            self.recovery_cooldown_steps -= 1;
        }

        if !self.adaptive_backtracking_enabled {
            self.execute_step_attempt(frame_dt, sub_eff, iterations.max(1), base_ov);
            self.stab_flags |= self.attempt_clamp_flags;
            let reuse = self.last_sub_tri_hash_valid;
            self.last_health = self.evaluate_health(reuse);
            self.last_step_ms = t0.elapsed().as_secs_f64() * 1000.0;
            return;
        }

        // Option B: Save clean pre-frame checkpoint, run step, detect instability/intersections,
        // and backtrack with 2x / 4x finer substeps + recovery damping if triggered.
        self.save_checkpoint();
        let h_before = self.last_health.clone();

        self.execute_step_attempt(frame_dt, sub_eff, iterations.max(1), base_ov);
        let reuse0 = self.last_sub_tri_hash_valid;
        let h0 = self.evaluate_health(reuse0);

        let contact_allowed_now = self.settings.contact_enabled
            && (!self.settings.settle_before_contact
                || self.step_count >= self.settings.settle_steps);
        let use_isect = self.intersection_backtracking_enabled && contact_allowed_now;
        // Rate-limit minor grazing retries during cooldown, but NEVER ignore a severe
        // intersection surge, volume collapse, strain explosion, or non-finite state.
        let severe_isect_surge = use_isect
            && h0.intersection_count >= h_before.intersection_count.saturating_add(16);
        let triggered = if !h0.is_finite {
            true
        } else if in_cooldown && self.recovery_cooldown_steps > 3 {
            severe_isect_surge || Self::is_crumple_or_instability(&h_before, &h0, false)
        } else {
            Self::is_crumple_or_instability(&h_before, &h0, use_isect)
        };
        if !triggered {
            self.stab_flags |= self.attempt_clamp_flags;
            self.last_health = h0;
            self.last_step_ms = t0.elapsed().as_secs_f64() * 1000.0;
            return;
        }

        // Backtrack & retry with finer timestep + stronger damping + anti-wrinkle guard
        let mut best_score = h0.crumple_score();
        let mut best_health = h0;
        let mut best_pos = self.positions.clone();
        let mut best_prev = self.prev_positions.clone();
        let mut best_cprev = self.contact_prev_positions.clone();
        let mut best_vel = self.velocities.clone();
        let mut best_tri_t = self.tri_tension_n_per_cm.clone();
        let mut best_tri_u = self.tri_util.clone();
        let mut best_stitch_t = self.stitch_tension_n_per_cm.clone();
        let mut best_edge_t = self.edge_tension_n_per_cm.clone();
        let mut best_eff_p = self.effective_pressures_pa.clone();
        let mut best_gas = self.chamber_gas.clone();
        let mut best_plate_y = self.press_plate_y;
        let mut best_plate_v = self.press_plate_vel;
        let mut best_had_contacts = self.had_contacts_last_step;

        let retry_configs = [
            (
                (base_substeps * 2).min(144),
                iterations.max(1) + 1,
                StepStabilizationOverrides {
                    pressure_ramp_scale: 0.65,
                    damping_cap: base_ov.damping_cap.min(0.55),
                    rayleigh_extra: base_ov.rayleigh_extra.max(0.28),
                    bend_boost: base_ov.bend_boost.max(3.5),
                    disp_scale: base_ov.disp_scale.min(0.60),
                    seam_gap_scale: 0.35,
                },
            ),
            (
                (base_substeps * 4).min(240),
                iterations.max(1) + 2,
                StepStabilizationOverrides {
                    pressure_ramp_scale: 0.40,
                    damping_cap: base_ov.damping_cap.min(0.42),
                    rayleigh_extra: base_ov.rayleigh_extra.max(0.38),
                    bend_boost: base_ov.bend_boost.max(6.0),
                    disp_scale: base_ov.disp_scale.min(0.45),
                    seam_gap_scale: 0.15,
                },
            ),
            (
                (base_substeps * 6).min(300),
                iterations.max(1) + 2,
                StepStabilizationOverrides {
                    pressure_ramp_scale: 0.20,
                    damping_cap: base_ov.damping_cap.min(0.35),
                    rayleigh_extra: base_ov.rayleigh_extra.max(0.45),
                    bend_boost: base_ov.bend_boost.max(8.0),
                    disp_scale: base_ov.disp_scale.min(0.30),
                    seam_gap_scale: 0.05,
                },
            ),
        ];

        let mut recovered_cleanly = false;
        for (r_sub, r_iter, r_ov) in retry_configs {
            self.restore_checkpoint();
            self.execute_step_attempt(frame_dt, r_sub, r_iter, r_ov);
            let reuse_try = self.last_sub_tri_hash_valid;
            let h_try = self.evaluate_health(reuse_try);
            let s_try = h_try.crumple_score();
            if !Self::is_crumple_or_instability(&h_before, &h_try, use_isect) {
                self.last_health = h_try;
                recovered_cleanly = true;
                break;
            }
            if s_try < best_score {
                best_score = s_try;
                best_health = h_try;
                best_pos.copy_from_slice(&self.positions);
                best_prev.copy_from_slice(&self.prev_positions);
                best_cprev.copy_from_slice(&self.contact_prev_positions);
                best_vel.copy_from_slice(&self.velocities);
                best_tri_t.copy_from_slice(&self.tri_tension_n_per_cm);
                best_tri_u.copy_from_slice(&self.tri_util);
                best_stitch_t.copy_from_slice(&self.stitch_tension_n_per_cm);
                best_edge_t.copy_from_slice(&self.edge_tension_n_per_cm);
                best_eff_p = self.effective_pressures_pa.clone();
                best_gas = self.chamber_gas.clone();
                best_plate_y = self.press_plate_y;
                best_plate_v = self.press_plate_vel;
                best_had_contacts = self.had_contacts_last_step;
            }
        }

        if !recovered_cleanly {
            // Keep the lowest-crumple attempt so backtracking never worsens the state
            self.positions.copy_from_slice(&best_pos);
            self.prev_positions.copy_from_slice(&best_prev);
            self.contact_prev_positions.copy_from_slice(&best_cprev);
            self.velocities.copy_from_slice(&best_vel);
            self.tri_tension_n_per_cm.copy_from_slice(&best_tri_t);
            self.tri_util.copy_from_slice(&best_tri_u);
            self.stitch_tension_n_per_cm.copy_from_slice(&best_stitch_t);
            self.edge_tension_n_per_cm.copy_from_slice(&best_edge_t);
            self.effective_pressures_pa = best_eff_p;
            self.chamber_gas = best_gas;
            self.press_plate_y = best_plate_y;
            self.press_plate_vel = best_plate_v;
            self.had_contacts_last_step = best_had_contacts;
            self.compute_vertex_normals();
            self.last_health = best_health;
        }
        self.backtrack_count += 1;
        self.last_step_backtracked = true;
        self.stab_flags |= STAB_BACKTRACK | self.attempt_clamp_flags;
        self.recovery_cooldown_steps = 6;
        self.last_step_ms = t0.elapsed().as_secs_f64() * 1000.0;
    }

    fn execute_step_attempt(
        &mut self,
        frame_dt: f64,
        substeps: usize,
        iterations: usize,
        ov: StepStabilizationOverrides,
    ) {
        let substeps = substeps.max(1);
        let iterations = iterations.max(1);
        let dt = frame_dt / (substeps as f64);
        let dt_sq = dt * dt;

        // Smooth chamber pressure ramp for regulated chambers (waits `seam_close_steps` for large open
        // seams to zip shut) + prepare per-substep polytropic gas coupling for sealed/valve chambers.
        let mut live_res_pa = self.reservoir.pressure_pa;
        let res_cap_ref_pa = self
            .settings
            .reservoir_pressure_kpa
            .clamp(-95.0, 2000.0)
            * 1000.0;
        let mut has_sealed_chambers = false;
        // Dynamically sized chamber pressure table (supports any chamber ID >= 0 with no 32-chamber cap)
        let max_cid = self
            .effective_pressures_pa
            .keys()
            .chain(self.target_pressures_pa.keys())
            .chain(self.chamber_ids_scratch.iter())
            .copied()
            .filter(|&cid| cid >= 0)
            .max()
            .unwrap_or(0) as usize;
        let p_table_len = (max_cid + 1).max(32);
        let mut sealed_flow_accum = vec![0.0_f64; p_table_len];
        if self.step_count >= self.seam_close_steps {
            let s_step = self.step_count.saturating_sub(self.seam_close_steps);
            for idx_c in 0..self.chamber_ids_scratch.len() {
                let cid = self.chamber_ids_scratch[idx_c];
                let vol_m3 = self.compute_chamber_volume_m3(cid);
                let tgt = self.target_pressures_pa.get(&cid).copied().unwrap_or(0.0);
                let cur_eff = self
                    .effective_pressures_pa
                    .get(&cid)
                    .copied()
                    .unwrap_or(0.0);
                let has_surface = self
                    .mesh
                    .chamber_surfaces
                    .iter()
                    .any(|s| s.chamber_id == cid && !s.triangles.is_empty());
                let v_eff = vol_m3.max(1e-6);
                let gas = self
                    .chamber_gas
                    .entry(cid)
                    .or_insert_with(|| ChamberGasState::from_chamber(false, 2.0, 4.0, 1.0));
                let sealed_startup_ramp = gas.sealed
                    && gas.valve == ValveAction::Closed
                    && self.startup_stabilization_enabled
                    && s_step < 20;
                let use_gas_physics =
                    (gas.sealed || gas.valve != ValveAction::Closed || gas.regulated_flow_limited)
                        && !sealed_startup_ramp;
                if use_gas_physics {
                    gas.reg_setpoint_pa = tgt;
                    if !gas.mass_initialized && has_surface {
                        let init_p = if gas.regulated_flow_limited && !gas.sealed {
                            cur_eff
                        } else if cur_eff.abs() > 1.0 {
                            cur_eff
                        } else {
                            tgt
                        };
                        gas.air_mass_kg = air_mass_from_pv(init_p, v_eff);
                        gas.temp_k = T_AIR_K;
                        gas.last_volume_m3 = v_eff;
                        gas.mass_initialized = true;
                    }
                    if gas.mass_initialized && has_surface {
                        has_sealed_chambers = true;
                    }
                } else {
                    let mut next_p = if self.startup_stabilization_enabled && s_step < 20 {
                        let t_r = ((s_step + 1) as f64 / 20.0).clamp(0.0, 1.0);
                        let smooth = 0.08 + 0.92 * t_r * t_r * (3.0 - 2.0 * t_r);
                        let desired = tgt * smooth;
                        cur_eff + (desired - cur_eff) * (0.45 * ov.pressure_ramp_scale)
                    } else {
                        cur_eff + (tgt - cur_eff) * (0.16 * ov.pressure_ramp_scale)
                    };
                    if (tgt - next_p).abs() < 2.0
                        && (!self.startup_stabilization_enabled || s_step >= 20)
                    {
                        next_p = tgt;
                    }
                    self.effective_pressures_pa.insert(cid, next_p);
                    if has_surface {
                        gas.air_mass_kg = air_mass_from_pv(next_p, v_eff);
                        gas.temp_k = T_AIR_K;
                        gas.last_volume_m3 = v_eff;
                        gas.mass_initialized = true;
                    }
                    gas.last_flow_kg_s = 0.0;
                }
            }
        }

        let mut max_p = 20_000.0_f64;
        for &p in self.effective_pressures_pa.values() {
            max_p = max_p.max(p.abs());
        }
        let avg_edge = self.mesh.avg_edge_length_m.max(1e-5);
        let cfl_base = if self.settings.true_time_dynamics {
            48.0
        } else {
            24.0
        };
        let fine_inertia_restore = if (substeps as f64) > cfl_base
            && avg_edge < 0.025
            && ov.seam_gap_scale >= 0.99
        {
            let linear_headroom = (substeps as f64) / cfl_base;
            (0.025 / avg_edge).min(2.5).min(linear_headroom)
        } else {
            1.0
        };
        let inv_mass_scale = fine_inertia_restore / (max_p / 20_000.0).max(1.0);

        let contact_allowed = self.settings.contact_enabled
            && (!self.settings.settle_before_contact
                || self.step_count >= self.settings.settle_steps);

        let avg_edge = self.mesh.avg_edge_length_m.max(1e-5);
        let d_contact = contact_thickness_m(&self.material, avg_edge);
        let contact_cell = (avg_edge * 1.5).max(d_contact * 4.0);
        let max_step_disp = ((avg_edge * 0.24).min(0.01)) * ov.disp_scale;
        let zip_cap = (max_step_disp * 0.5).max(d_contact * 0.75);
        let post_zip_cap = if !self.settings.contact_enabled || self.settings.true_time_dynamics {
            (avg_edge * 0.8).max(0.012)
        } else if avg_edge < 0.013 {
            // On fine meshes (<= 1.2 cm), `zip_cap = max_step_disp * 0.5` shrinks below 1.5 mm
            // and cannot hold pressurized seams watertight once initial gaps finish closing.
            zip_cap.max(0.003)
        } else {
            zip_cap
        };
        let max_seam_gap = if self.init_max_seam_gap > 0.03 {
            let zip_hold = self.seam_close_steps
                + ((6.0 * (24.0 / (substeps as f64)).max(1.0)).ceil() as usize);
            if self.step_count < zip_hold {
                zip_cap * ov.seam_gap_scale
            } else if ov.seam_gap_scale < 0.99 {
                // Once seams have zipped closed under pressure, never crush max_seam_gap to 5%
                // (~0.06-0.13 mm) during Tier-2/3 backtrack retries or pressurized walls rip open.
                zip_cap
            } else {
                let t = ((self.step_count - zip_hold) as f64 / 16.0).clamp(0.0, 1.0);
                zip_cap + (post_zip_cap - zip_cap) * t
            }
        } else if ov.seam_gap_scale < 0.99 {
            zip_cap.max(((avg_edge * 0.8).max(0.012)) * ov.seam_gap_scale)
        } else {
            (avg_edge * 0.8).max(0.012)
        };
        let max_speed = (avg_edge * 40.0).max(2.5);
        let max_speed_sq = max_speed * max_speed;
        let disp_clamped = AtomicBool::new(false);
        let speed_clamped = AtomicBool::new(false);

        // When mounted payload weights are present on a pressurized inflatable, smoothly ramp
        // downward loads during initial chamber inflation so payloads act on a pressurized shell
        // instead of crushing an unpressurized start.
        let has_pressurized = self.target_pressures_pa.values().any(|&p| p.abs() > 50.0);
        let has_weights = self
            .bound_weights
            .iter()
            .any(|w| w.enabled && w.mass_kg > 0.0);
        let ext_load_scale = if has_pressurized && has_weights {
            if self.step_count < self.seam_close_steps {
                0.0
            } else {
                let s_step = self.step_count - self.seam_close_steps;
                if s_step < 24 {
                    let t = ((s_step as f64) / 20.0).clamp(0.0, 1.0);
                    t * t * (3.0 - 2.0 * t)
                } else {
                    1.0
                }
            }
        } else {
            1.0
        };

        let seam_inv_dt_sq = 1.0 / dt_sq;
        let bend_stride = (substeps / 6).max(1);
        let dt_bend = dt * (bend_stride as f64);
        // Physically calibrated Kirchhoff-Love shell flexural rigidity B = E*t^3 / (12*(1-nu^2))
        // scaled by woven yarn mobility (`bending_factor`, N·m).
        let use_ortho = self.material.is_orthotropic();
        let e_warp = (self.material.tensile_stiffness_n_per_mm * 1000.0).max(15_000.0);
        let t_m = (self.material.thickness_mm * 1e-3).clamp(3e-5, 5e-3);
        let b_phys = (e_warp * t_m * t_m / 11.0 * 0.20 * self.material.bending_factor)
            .max(2.0e-6 * self.material.bending_factor);
        let bend_k = (b_phys * ov.bend_boost).max(0.0);
        let bend_alpha = if bend_k > 1e-12 {
            1.0 / (bend_k * dt_bend * dt_bend)
        } else {
            1e30
        };
        let friction_mu = self.material.friction_mu();
        let base_frame_damp = if self.settings.true_time_dynamics {
            0.985_f64
        } else {
            0.85_f64
        };
        let frame_damp = base_frame_damp.min(ov.damping_cap).clamp(0.25, 0.995);
        let damping = frame_damp.powf(1.0 / (substeps as f64));
        let damp_stride = (substeps / 6).max(1);
        let rayleigh_beta =
            ((0.16 + ov.rayleigh_extra) * (damp_stride as f64) / (substeps as f64)).min(0.55);
        let plate_mass_eff = 1.5;

        // Woven orthotropic continuum compliances per material
        let mat_solve: Vec<MatSolve> = self
            .mat_table
            .mats
            .iter()
            .map(|m| MatSolve::new(m, dt_sq))
            .collect();

        let n_v = self.mesh.num_vertices;
        let _n_t = self.mesh.num_triangles;

        // Pre-index chamber pressures & temperatures into dense Vecs (eliminates HashMap lookups
        // in triangle loop while supporting arbitrary chamber IDs with no hardcoded 32-chamber limit)
        let mut p_table = vec![0.0_f64; p_table_len];
        let mut t_table = vec![T_AIR_K; p_table_len];
        for (&cid, &pa) in &self.effective_pressures_pa {
            if cid >= 0 && (cid as usize) < p_table.len() {
                p_table[cid as usize] = pa;
            }
        }
        for (&cid, gas) in &self.chamber_gas {
            if cid >= 0 && (cid as usize) < t_table.len() && gas.temp_k > 100.0 {
                t_table[cid as usize] = gas.temp_k;
            }
        }

        // Maintain >= 18 swept-CCD checks/frame (1080 Hz), scaling up on fine meshes
        // and during backtrack retries so CCD actually tightens on recovery.
        let res_contact_boost = (0.025 / avg_edge).clamp(1.0, 2.0);
        let bt_contact_boost = if ov.seam_gap_scale < 0.99 { 2.0 } else { 1.0 };
        let target_contacts = (18.0 * res_contact_boost * bt_contact_boost).round() as usize;
        let active_contact_stride = (substeps / target_contacts.max(18)).max(1);
        let mut contact_stride = if self.had_contacts_last_step || self.step_count < 24 {
            active_contact_stride
        } else {
            (substeps / 6).max(1)
        };
        let mut frame_had_contacts = false;
        let mut last_sub_tri_hash_valid = false;
        let weld_tol_sq = (avg_edge * 0.5).powi(2);
        let max_step_disp_sq = max_step_disp * max_step_disp;
        let mut plate_impulse_sum = 0.0;
        if self.plate_touched_scratch.len() != n_v {
            self.plate_touched_scratch.resize(n_v, false);
        } else if self.settings.press_plate_enabled {
            self.plate_touched_scratch.fill(false);
        }

        for sub in 0..substeps {
            // 0. Per-substep polytropic sealed/flow-limited gas + finite reservoir coupling
            if has_sealed_chambers && self.step_count >= self.seam_close_steps {
                let p_cap = res_cap_ref_pa.max(350_000.0);
                let mut sub_res_draw = 0.0_f64;
                for idx_c in 0..self.chamber_ids_scratch.len() {
                    let cid = self.chamber_ids_scratch[idx_c];
                    let is_active_gas = self.chamber_gas.get(&cid).is_some_and(|g| {
                        (g.sealed || g.valve != ValveAction::Closed || g.regulated_flow_limited)
                            && g.mass_initialized
                    });
                    if !is_active_gas {
                        continue;
                    }
                    let has_surface = self
                        .mesh
                        .chamber_surfaces
                        .iter()
                        .any(|s| s.chamber_id == cid && !s.triangles.is_empty());
                    let vol_m3 = self.compute_chamber_volume_m3(cid).max(1e-6);
                    if has_surface
                        && let Some(gas) = self.chamber_gas.get_mut(&cid)
                    {
                        let (new_p, flow_sub) =
                            step_chamber_gas_substeps(gas, vol_m3, live_res_pa, dt, 1);
                        sub_res_draw += gas.last_res_draw_kg;
                        let p_clamped = new_p.clamp(MIN_GAUGE_PA, p_cap);
                        if cid >= 0 && (cid as usize) < p_table.len() {
                            p_table[cid as usize] = p_clamped;
                            t_table[cid as usize] = gas.temp_k.max(100.0);
                            sealed_flow_accum[cid as usize] += flow_sub;
                        }
                    }
                }
                live_res_pa = self.reservoir.step(sub_res_draw, dt);
            }

            // 1. Pressure, normal-aligned aerodynamic drag, & optional gravity forces
            // Evaluate pressure on seam-welded positions for closed stitch groups so sub-mm XPBD
            // stitch compliance never leaks phantom net thrust across a closed chamber's seams.
            if n_v >= 1536 {
                let pos = &self.positions;
                self.pressure_positions
                    .par_chunks_mut(1024)
                    .zip(self.forces.par_chunks_mut(1024))
                    .enumerate()
                    .for_each(|(ci, (pp, ff))| {
                        let base = ci * 1024;
                        pp.copy_from_slice(&pos[base..base + pp.len()]);
                        ff.fill(0.0);
                    });
            } else {
                self.pressure_positions.copy_from_slice(&self.positions);
                self.forces.fill(0.0);
            }
            for grp in &self.multi_weld_groups {
                let inv_k = 1.0 / (grp.len() as f64);
                let (mut mx, mut my, mut mz) = (0.0, 0.0, 0.0);
                for &vi in grp {
                    let i3 = vi * 3;
                    mx += self.positions[i3];
                    my += self.positions[i3 + 1];
                    mz += self.positions[i3 + 2];
                }
                mx *= inv_k;
                my *= inv_k;
                mz *= inv_k;
                let mut closed = true;
                for &vi in grp {
                    let i3 = vi * 3;
                    let dx = self.positions[i3] - mx;
                    let dy = self.positions[i3 + 1] - my;
                    let dz = self.positions[i3 + 2] - mz;
                    if dx * dx + dy * dy + dz * dz > weld_tol_sq {
                        closed = false;
                        break;
                    }
                }
                if closed {
                    for &vi in grp {
                        let i3 = vi * 3;
                        self.pressure_positions[i3] = mx;
                        self.pressure_positions[i3 + 1] = my;
                        self.pressure_positions[i3 + 2] = mz;
                    }
                }
            }
            {
                let p_pos = &self.pressure_positions;
                let vels = &self.velocities;
                let inv_m = &self.inv_mass;
                let tris = &self.mesh.triangles;
                let t_cin = &self.mesh.tri_chamber_in;
                let t_cout = &self.mesh.tri_chamber_out;
                let f_ptr = SyncMutPtr(self.forces.as_mut_ptr());
                // Quadratic normal aerodynamic pressure drag: 0.5 * rho_air (1.204) * Cd (1.28) = 0.77056
                let aero_n_coeff = 0.77056;
                let aero_t_coeff = 0.012;
                let grav_hydro = self.settings.gravity_enabled && ext_load_scale > 0.0;
                let g_hydro = 9.81 * ext_load_scale;
                let floor_y_ref = self.floor_y;
                const RHO_ATM: f64 = P_ATM_PA / RT_AIR;
                let accum_tri = |t: usize| {
                    let c_in = t_cin[t];
                    let c_out = t_cout[t];
                    let p_in = if c_in >= 0 && (c_in as usize) < p_table.len() {
                        p_table[c_in as usize]
                    } else {
                        0.0
                    };
                    let p_out = if c_out >= 0 && (c_out as usize) < p_table.len() {
                        p_table[c_out as usize]
                    } else {
                        0.0
                    };
                    let mut net_p = p_in - p_out;
                    let v0 = tris[t * 3];
                    let v1 = tris[t * 3 + 1];
                    let v2 = tris[t * 3 + 2];
                    let (i0, i1, i2) = (v0 * 3, v1 * 3, v2 * 3);
                    // Hydrostatic internal gas weight & ambient air displacement buoyancy under gravity:
                    // By divergence theorem, integral(-(rho_in - rho_out)*g*y * n dA) = -(rho_in - rho_out)*g*V y_hat.
                    if grav_hydro {
                        let rho_in = if c_in >= 0 && (c_in as usize) < p_table.len() {
                            (p_in + P_ATM_PA).max(P_ATM_PA * 0.05) / (R_AIR * t_table[c_in as usize])
                        } else {
                            RHO_ATM
                        };
                        let rho_out = if c_out >= 0 && (c_out as usize) < p_table.len() {
                            (p_out + P_ATM_PA).max(P_ATM_PA * 0.05) / (R_AIR * t_table[c_out as usize])
                        } else {
                            RHO_ATM
                        };
                        let y_tri =
                            (p_pos[i0 + 1] + p_pos[i1 + 1] + p_pos[i2 + 1]) / 3.0 - floor_y_ref;
                        net_p -= (rho_in - rho_out) * g_hydro * y_tri;
                    }
                    let e1x = p_pos[i1] - p_pos[i0];
                    let e1y = p_pos[i1 + 1] - p_pos[i0 + 1];
                    let e1z = p_pos[i1 + 2] - p_pos[i0 + 2];
                    let e2x = p_pos[i2] - p_pos[i0];
                    let e2y = p_pos[i2 + 1] - p_pos[i0 + 1];
                    let e2z = p_pos[i2 + 2] - p_pos[i0 + 2];

                    let cx = e1y * e2z - e1z * e2y;
                    let cy = e1z * e2x - e1x * e2z;
                    let cz = e1x * e2y - e1y * e2x;

                    let factor = net_p / 6.0;
                    let mut fx = cx * factor;
                    let mut fy = cy * factor;
                    let mut fz = cz * factor;

                    // Fused normal-aligned aerodynamic drag + light tangential skin friction
                    let twice_area_sq = cx * cx + cy * cy + cz * cz;
                    if twice_area_sq > 1e-18 {
                        let vcx = (vels[i0] + vels[i1] + vels[i2]) * (1.0 / 3.0);
                        let vcy = (vels[i0 + 1] + vels[i1 + 1] + vels[i2 + 1]) * (1.0 / 3.0);
                        let vcz = (vels[i0 + 2] + vels[i1 + 2] + vels[i2 + 2]) * (1.0 / 3.0);
                        let spd_sq = vcx * vcx + vcy * vcy + vcz * vcz;
                        if spd_sq > 1e-10 {
                            let twice_area = twice_area_sq.sqrt();
                            let inv_2a = 1.0 / twice_area;
                            let nx = cx * inv_2a;
                            let ny = cy * inv_2a;
                            let nz = cz * inv_2a;
                            let area = 0.5 * twice_area;
                            let vn = vcx * nx + vcy * ny + vcz * nz;
                            let vtx = vcx - vn * nx;
                            let vty = vcy - vn * ny;
                            let vtz = vcz - vn * nz;
                            let vt_len = (vtx * vtx + vty * vty + vtz * vtz).sqrt();

                            // Clamp per-vertex drag impulse so explicit Euler never reverses velocity
                            let im_avg =
                                ((inv_m[v0] + inv_m[v1] + inv_m[v2]) * (1.0 / 3.0)) * inv_mass_scale;
                            let max_dv_over_dt = if im_avg > 1e-12 {
                                0.35 / (im_avg * dt)
                            } else {
                                0.0
                            };
                            let raw_fn_v = (aero_n_coeff * area * vn.abs() * vn) * (1.0 / 3.0);
                            let fn_lim = max_dv_over_dt * vn.abs();
                            let fn_v = raw_fn_v.clamp(-fn_lim, fn_lim);

                            let raw_ft_scale = (aero_t_coeff * area * vt_len) * (1.0 / 3.0);
                            let ft_scale = raw_ft_scale.min(max_dv_over_dt * 0.25);

                            fx -= fn_v * nx + ft_scale * vtx;
                            fy -= fn_v * ny + ft_scale * vty;
                            fz -= fn_v * nz + ft_scale * vtz;
                        }
                    }

                    // SAFETY: triangles in each color bucket are vertex-disjoint.
                    unsafe {
                        f_ptr.set(i0, f_ptr.get(i0) + fx);
                        f_ptr.set(i0 + 1, f_ptr.get(i0 + 1) + fy);
                        f_ptr.set(i0 + 2, f_ptr.get(i0 + 2) + fz);
                        f_ptr.set(i1, f_ptr.get(i1) + fx);
                        f_ptr.set(i1 + 1, f_ptr.get(i1 + 1) + fy);
                        f_ptr.set(i1 + 2, f_ptr.get(i1 + 2) + fz);
                        f_ptr.set(i2, f_ptr.get(i2) + fx);
                        f_ptr.set(i2 + 1, f_ptr.get(i2 + 1) + fy);
                        f_ptr.set(i2 + 2, f_ptr.get(i2 + 2) + fz);
                    }
                };
                run_partition(&self.mesh.tri_partition, false, accum_tri);
            }

            if self.settings.gravity_enabled && ext_load_scale > 0.0 {
                let g_eff = 9.81 * ext_load_scale;
                for i in 0..n_v {
                    self.forces[i * 3 + 1] -= self.true_mass[i] * g_eff;
                }
            }

            // Mounted payload weights (smoothly ramped during initial inflation, exact mass_kg * 9.81 N thereafter)
            if ext_load_scale > 0.0 {
                for bw in &self.bound_weights {
                    if !bw.enabled || bw.mass_kg <= 0.0 {
                        continue;
                    }
                    let f_total = bw.mass_kg * 9.81 * ext_load_scale;
                    for &(vi, wt) in &bw.bindings {
                        self.forces[vi * 3 + 1] -= f_total * wt;
                    }
                }
            }

            // 2. Symplectic Euler prediction (parallel for large meshes)
            if n_v >= 1536 {
                let inv_m = &self.inv_mass;
                let vels = &self.velocities;
                let forces = &self.forces;
                self.positions
                    .par_chunks_exact_mut(3)
                    .zip(self.prev_positions.par_chunks_exact_mut(3))
                    .enumerate()
                    .with_min_len(256)
                    .for_each(|(i, (p, prev))| {
                        let i3 = i * 3;
                        let im = inv_m[i] * inv_mass_scale;
                        prev[0] = p[0];
                        prev[1] = p[1];
                        prev[2] = p[2];
                        let mut dx = (vels[i3] + forces[i3] * im * dt) * dt;
                        let mut dy = (vels[i3 + 1] + forces[i3 + 1] * im * dt) * dt;
                        let mut dz = (vels[i3 + 2] + forces[i3 + 2] * im * dt) * dt;
                        let len_sq = dx * dx + dy * dy + dz * dz;
                        if len_sq > max_step_disp_sq {
                            let s = max_step_disp / len_sq.sqrt();
                            dx *= s;
                            dy *= s;
                            dz *= s;
                            disp_clamped.store(true, AtomicOrdering::Relaxed);
                        }
                        p[0] += dx;
                        p[1] += dy;
                        p[2] += dz;
                    });
            } else {
                for i in 0..n_v {
                    let i3 = i * 3;
                    let im = self.inv_mass[i] * inv_mass_scale;
                    self.prev_positions[i3] = self.positions[i3];
                    self.prev_positions[i3 + 1] = self.positions[i3 + 1];
                    self.prev_positions[i3 + 2] = self.positions[i3 + 2];

                    let mut dx = (self.velocities[i3] + self.forces[i3] * im * dt) * dt;
                    let mut dy = (self.velocities[i3 + 1] + self.forces[i3 + 1] * im * dt) * dt;
                    let mut dz = (self.velocities[i3 + 2] + self.forces[i3 + 2] * im * dt) * dt;
                    let len_sq = dx * dx + dy * dy + dz * dz;
                    if len_sq > max_step_disp_sq {
                        let s = max_step_disp / len_sq.sqrt();
                        dx *= s;
                        dy *= s;
                        dz *= s;
                        disp_clamped.store(true, AtomicOrdering::Relaxed);
                    }
                    self.positions[i3] += dx;
                    self.positions[i3 + 1] += dy;
                    self.positions[i3 + 2] += dz;
                }
            }

            let prev_plate_y = self.press_plate_y;
            if self.settings.press_plate_enabled {
                let acc = -self.settings.press_plate_load_n / plate_mass_eff;
                let dp =
                    ((self.press_plate_vel + acc * dt) * dt).clamp(-max_step_disp, max_step_disp);
                self.press_plate_y += dp;
                let min_clearance = d_contact.max(0.001);
                if self.settings.floor_enabled && self.press_plate_y < self.floor_y + min_clearance
                {
                    self.press_plate_y = self.floor_y + min_clearance;
                }
            }

            self.stitch_lambda.fill(0.0);
            if !use_ortho {
                self.edge_lambda.fill(0.0);
                self.edge_comp_lambda.fill(0.0);
            }
            self.contacts.clear();

            // 3. Symmetric Gauss-Seidel XPBD Constraint Projection
            for it in 0..iterations {
                let measure_residual = sub + 1 == substeps && it + 1 == iterations;
                if measure_residual {
                    self.residual_scratch.copy_from_slice(&self.positions);
                }
                let rev = ((sub + it) & 1) == 1;
                self.project_stitches(rev, inv_mass_scale, seam_inv_dt_sq, max_seam_gap);

                if use_ortho {
                    self.project_woven_triangles(rev, it == 0, inv_mass_scale, &mat_solve);
                } else {
                    self.project_cloth_edges(rev, inv_mass_scale, dt_sq);
                }

                // Light isometric bending resistance (strided to ~6/frame & graph-colored parallel)
                if it == 0 && (sub % bend_stride == 0) {
                    self.project_bending_pairs(inv_mass_scale, bend_alpha);
                }

                // Stabilize base (remains active even when Weighted Press Plate or Floor Plane is enabled!)
                if self.settings.stabilize_base {
                    for &vi in &self.mesh.base_stabilize_vertices {
                        let i3 = vi * 3;
                        self.positions[i3] +=
                            (self.base_target_positions[i3] - self.positions[i3]) * 0.75;
                        self.positions[i3 + 1] +=
                            (self.base_target_positions[i3 + 1] - self.positions[i3 + 1]) * 0.95;
                        self.positions[i3 + 2] +=
                            (self.base_target_positions[i3 + 2] - self.positions[i3 + 2]) * 0.75;
                    }
                }

                // Floor plane with physical Coulomb tangential friction applied ONCE per substep (it == 0)
                if self.settings.floor_enabled {
                    let fy = self.floor_y;
                    let apply_fric = it == 0 && friction_mu > 1e-4;
                    for i in 0..n_v {
                        let i3 = i * 3;
                        if self.positions[i3 + 1] < fy {
                            let pen = fy - self.positions[i3 + 1];
                            self.positions[i3 + 1] = fy;
                            if apply_fric {
                                let dtx = self.positions[i3] - self.prev_positions[i3];
                                let dtz = self.positions[i3 + 2] - self.prev_positions[i3 + 2];
                                let dt_len = (dtx * dtx + dtz * dtz).sqrt();
                                let max_fric = friction_mu * pen;
                                if dt_len <= max_fric {
                                    self.positions[i3] = self.prev_positions[i3];
                                    self.positions[i3 + 2] = self.prev_positions[i3 + 2];
                                } else if dt_len > 1e-12 {
                                    let s = (dt_len - max_fric) / dt_len;
                                    self.positions[i3] = self.prev_positions[i3] + dtx * s;
                                    self.positions[i3 + 2] = self.prev_positions[i3 + 2] + dtz * s;
                                }
                            }
                        }
                    }
                }

                // Weighted press plate with physical Coulomb tangential friction applied ONCE per substep (it == 0)
                if self.settings.press_plate_enabled {
                    let w_plate = 1.0 / plate_mass_eff;
                    let mut py = self.press_plate_y;
                    let apply_fric = it == 0 && friction_mu > 1e-4;
                    for (i, touched) in self.plate_touched_scratch.iter_mut().enumerate().take(n_v) {
                        let i3 = i * 3;
                        if self.positions[i3 + 1] > py {
                            let pen = self.positions[i3 + 1] - py;
                            let wv = self.inv_mass[i] * inv_mass_scale;
                            let denom = wv + w_plate;
                            if denom > 1e-12 {
                                let corr = pen / denom;
                                let dp_n = corr * wv;
                                self.positions[i3 + 1] -= dp_n;
                                py += corr * w_plate;
                                plate_impulse_sum += corr;
                                if apply_fric {
                                    let dtx = self.positions[i3] - self.prev_positions[i3];
                                    let dtz = self.positions[i3 + 2] - self.prev_positions[i3 + 2];
                                    let dt_len = (dtx * dtx + dtz * dtz).sqrt();
                                    let max_fric = friction_mu * dp_n;
                                    if dt_len <= max_fric {
                                        self.positions[i3] = self.prev_positions[i3];
                                        self.positions[i3 + 2] = self.prev_positions[i3 + 2];
                                    } else if dt_len > 1e-12 {
                                        let s = (dt_len - max_fric) / dt_len;
                                        self.positions[i3] = self.prev_positions[i3] + dtx * s;
                                        self.positions[i3 + 2] =
                                            self.prev_positions[i3 + 2] + dtz * s;
                                    }
                                }
                                if sub + 1 == substeps {
                                    *touched = true;
                                }
                            }
                        }
                    }
                    self.press_plate_y = py;
                }

                if measure_residual {
                    let max_sq = self
                        .positions
                        .as_chunks::<3>()
                        .0
                        .iter()
                        .zip(self.residual_scratch.as_chunks::<3>().0)
                        .map(|(p, q)| {
                            let (dx, dy, dz) = (p[0] - q[0], p[1] - q[1], p[2] - q[2]);
                            dx * dx + dy * dy + dz * dz
                        })
                        .fold(0.0_f64, f64::max);
                    self.last_convergence_residual = max_sq.sqrt() / avg_edge;
                }
            }

            // 3g. Parallel swept-hash VT + EE proximity & CCD self/chamber contact solver
            if !contact_allowed {
                self.contact_prev_positions.copy_from_slice(&self.positions);
            } else if sub % contact_stride == 0 || sub + 1 == substeps {
                self.compute_vertex_normals();
                let hits = self.detect_and_project_contacts(
                    d_contact,
                    contact_cell,
                    inv_mass_scale,
                    seam_inv_dt_sq,
                    max_seam_gap,
                    friction_mu,
                );
                if hits > 0 {
                    frame_had_contacts = true;
                    contact_stride = active_contact_stride;
                } else if sub + 1 == substeps {
                    // When the last substep ran contacts with 0 hits, positions did not move
                    // after `self.spatial_hash` was built -> reuse it directly for intersection check!
                    last_sub_tri_hash_valid = true;
                }
            }

            // 4. Velocity update (parallel for large meshes)
            let inv_dt = 1.0 / dt;
            let inv_dt_damp = inv_dt * damping;
            if n_v >= 1536 {
                let pos = &self.positions;
                let prev = &self.prev_positions;
                self.velocities
                    .par_chunks_exact_mut(3)
                    .enumerate()
                    .with_min_len(256)
                    .for_each(|(i, v)| {
                        let i3 = i * 3;
                        let mut vx = (pos[i3] - prev[i3]) * inv_dt_damp;
                        let mut vy = (pos[i3 + 1] - prev[i3 + 1]) * inv_dt_damp;
                        let mut vz = (pos[i3 + 2] - prev[i3 + 2]) * inv_dt_damp;
                        let spd_sq = vx * vx + vy * vy + vz * vz;
                        if spd_sq > max_speed_sq {
                            let s = max_speed / spd_sq.sqrt();
                            vx *= s;
                            vy *= s;
                            vz *= s;
                            speed_clamped.store(true, AtomicOrdering::Relaxed);
                        }
                        v[0] = vx;
                        v[1] = vy;
                        v[2] = vz;
                    });
            } else {
                for i in 0..n_v {
                    let i3 = i * 3;
                    let mut vx = (self.positions[i3] - self.prev_positions[i3]) * inv_dt_damp;
                    let mut vy =
                        (self.positions[i3 + 1] - self.prev_positions[i3 + 1]) * inv_dt_damp;
                    let mut vz =
                        (self.positions[i3 + 2] - self.prev_positions[i3 + 2]) * inv_dt_damp;
                    let spd_sq = vx * vx + vy * vy + vz * vz;
                    if spd_sq > max_speed_sq {
                        let s = max_speed / spd_sq.sqrt();
                        vx *= s;
                        vy *= s;
                        vz *= s;
                        speed_clamped.store(true, AtomicOrdering::Relaxed);
                    }
                    self.velocities[i3] = vx;
                    self.velocities[i3 + 1] = vy;
                    self.velocities[i3 + 2] = vz;
                }
            }
            if self.settings.press_plate_enabled {
                self.press_plate_vel = ((self.press_plate_y - prev_plate_y) * inv_dt_damp)
                    .clamp(-max_speed, max_speed);
            }

            // 4a. Galilean-invariant pairwise contact damping + Coulomb tangential friction (unified VT + EE)
            for c in &self.contacts {
                let (i0, i1, i2, i3) = (c.v0 * 3, c.v1 * 3, c.v2 * 3, c.v3 * 3);
                let rvx = c.w0 * self.velocities[i0]
                    + c.w1 * self.velocities[i1]
                    + c.w2 * self.velocities[i2]
                    + c.w3 * self.velocities[i3];
                let rvy = c.w0 * self.velocities[i0 + 1]
                    + c.w1 * self.velocities[i1 + 1]
                    + c.w2 * self.velocities[i2 + 1]
                    + c.w3 * self.velocities[i3 + 1];
                let rvz = c.w0 * self.velocities[i0 + 2]
                    + c.w1 * self.velocities[i1 + 2]
                    + c.w2 * self.velocities[i2 + 2]
                    + c.w3 * self.velocities[i3 + 2];
                let rel_vn = rvx * c.snx + rvy * c.sny + rvz * c.snz;
                // Damp approaching normal velocity (inelastic cloth contact without sticky pull-back)
                if rel_vn >= -1e-9 {
                    continue;
                }
                let im0 = self.inv_mass[c.v0];
                let im1 = self.inv_mass[c.v1];
                let im2 = self.inv_mass[c.v2];
                let im3 = self.inv_mass[c.v3];
                let denom =
                    c.w0 * c.w0 * im0 + c.w1 * c.w1 * im1 + c.w2 * c.w2 * im2 + c.w3 * c.w3 * im3;
                if denom < 1e-12 {
                    continue;
                }
                let j_n = (rel_vn * 0.75) / denom; // negative (opposes approaching rel_vn < 0)
                let mut ix = c.snx * j_n;
                let mut iy = c.sny * j_n;
                let mut iz = c.snz * j_n;
                // Coulomb tangential velocity friction capped at mu * |j_n|
                if friction_mu > 1e-4 {
                    let vtx = rvx - rel_vn * c.snx;
                    let vty = rvy - rel_vn * c.sny;
                    let vtz = rvz - rel_vn * c.snz;
                    let vt_len = (vtx * vtx + vty * vty + vtz * vtz).sqrt();
                    if vt_len > 1e-9 {
                        let j_t = (vt_len / denom).min(friction_mu * j_n.abs());
                        let s_t = j_t / vt_len;
                        ix += vtx * s_t;
                        iy += vty * s_t;
                        iz += vtz * s_t;
                    }
                }
                let (k0, k1, k2, k3) = (c.w0 * im0, c.w1 * im1, c.w2 * im2, c.w3 * im3);
                self.velocities[i0] -= ix * k0;
                self.velocities[i0 + 1] -= iy * k0;
                self.velocities[i0 + 2] -= iz * k0;
                self.velocities[i1] -= ix * k1;
                self.velocities[i1 + 1] -= iy * k1;
                self.velocities[i1 + 2] -= iz * k1;
                self.velocities[i2] -= ix * k2;
                self.velocities[i2 + 1] -= iy * k2;
                self.velocities[i2 + 2] -= iz * k2;
                self.velocities[i3] -= ix * k3;
                self.velocities[i3 + 1] -= iy * k3;
                self.velocities[i3 + 2] -= iz * k3;
            }

            // 4b. Internal Rayleigh edge damping (strided to ~6/frame & graph-colored parallel)
            if sub % damp_stride == 0 || sub + 1 == substeps {
                self.apply_rayleigh_damping(rayleigh_beta);
            }
        }
        // Sync final per-substep sealed/flow-limited pressures & frame-averaged valve flow back to chamber maps
        if has_sealed_chambers && self.step_count >= self.seam_close_steps {
            let inv_subs = 1.0 / (substeps as f64);
            for idx_c in 0..self.chamber_ids_scratch.len() {
                let cid = self.chamber_ids_scratch[idx_c];
                if let Some(gas) = self.chamber_gas.get_mut(&cid)
                    && (gas.sealed || gas.valve != ValveAction::Closed || gas.regulated_flow_limited)
                    && gas.mass_initialized
                    && cid >= 0
                    && (cid as usize) < p_table.len()
                {
                    let p_final = p_table[cid as usize];
                    self.effective_pressures_pa.insert(cid, p_final);
                    if gas.sealed || gas.valve != ValveAction::Closed {
                        self.target_pressures_pa.insert(cid, p_final);
                    }
                    gas.last_flow_kg_s = sealed_flow_accum[cid as usize] * inv_subs;
                }
            }
        } else {
            // Still allow compressor to recharge a finite reservoir when no chambers are active
            self.reservoir.step(0.0, frame_dt);
        }
        self.had_contacts_last_step = frame_had_contacts;
        self.last_sub_tri_hash_valid = last_sub_tri_hash_valid;
        self.last_inv_mass_scale = inv_mass_scale;
        self.attempt_clamp_flags = 0;
        if disp_clamped.load(AtomicOrdering::Relaxed) {
            self.attempt_clamp_flags |= STAB_DISP_CLAMP;
        }
        if speed_clamped.load(AtomicOrdering::Relaxed) {
            self.attempt_clamp_flags |= STAB_SPEED_CLAMP;
        }

        // Update physical seam stitch tension readouts (N/cm) & press plate equilibrium metrics
        let inv_dt_sq = 1.0 / dt_sq;
        if self.settings.press_plate_enabled {
            let f_plate = (plate_impulse_sum / (substeps as f64)) * inv_dt_sq;
            self.last_plate_force_n = self.last_plate_force_n * 0.75 + f_plate * 0.25;
            let mut area = 0.0;
            for (&touched, &va) in self
                .plate_touched_scratch
                .iter()
                .zip(&self.mesh.vert_area)
            {
                if touched {
                    area += va;
                }
            }
            self.last_plate_contact_area_m2 = area;
        } else {
            self.last_plate_force_n = 0.0;
            self.last_plate_contact_area_m2 = 0.0;
        }
        // For multi-way (3+ piece) T-junction seams, accumulate resultant vector stitch force per
        // (seam_idx, vertex) node so baffle seam forces split across sibling stitches are never
        // under-reported, while distinct seams sharing a corner vertex never double-count.
        let mut node_multiway_f: Vec<[f64; 3]> = if self.num_multiway_nodes > 0 {
            vec![[0.0; 3]; self.num_multiway_nodes]
        } else {
            Vec::new()
        };
        if self.num_multiway_nodes > 0 {
            for (s, st) in self.mesh.seam_stitches.iter().enumerate() {
                if st.stiffness_scale >= 0.99 {
                    continue;
                }
                let a3 = st.v_a * 3;
                let b3 = st.v_b * 3;
                let dx = self.positions[b3] - self.positions[a3];
                let dy = self.positions[b3 + 1] - self.positions[a3 + 1];
                let dz = self.positions[b3 + 2] - self.positions[a3 + 2];
                let dist = (dx * dx + dy * dy + dz * dz).sqrt();
                if dist < 1e-10 {
                    continue;
                }
                let scale = (-self.stitch_lambda[s] * inv_dt_sq) / dist;
                let fx = dx * scale;
                let fy = dy * scale;
                let fz = dz * scale;
                let (na, nb) = self.stitch_mw_nodes[s];
                node_multiway_f[na][0] += fx;
                node_multiway_f[na][1] += fy;
                node_multiway_f[na][2] += fz;
                node_multiway_f[nb][0] -= fx;
                node_multiway_f[nb][1] -= fy;
                node_multiway_f[nb][2] -= fz;
            }
        }
        for (s, st) in self.mesh.seam_stitches.iter().enumerate() {
            let f_n = if st.stiffness_scale < 0.99 {
                let (na, nb) = self.stitch_mw_nodes[s];
                let fa = node_multiway_f[na];
                let fb = node_multiway_f[nb];
                let ma = (fa[0] * fa[0] + fa[1] * fa[1] + fa[2] * fa[2]).sqrt();
                let mb = (fb[0] * fb[0] + fb[1] * fb[1] + fb[2] * fb[2]).sqrt();
                ma.max(mb)
            } else {
                self.stitch_lambda[s].abs() * inv_dt_sq
            };
            let n_per_cm = f_n / (st.spacing_m * 100.0).max(0.1);
            self.stitch_tension_n_per_cm[s] =
                self.stitch_tension_n_per_cm[s] * 0.75 + n_per_cm * 0.25;
        }
        if !use_ortho {
            for (e, ed) in self.mesh.cloth_edges.iter().enumerate() {
                let f_n = (-self.edge_lambda[e]).max(0.0) * inv_dt_sq;
                let n_per_cm = f_n / (ed.rest_len_m * 100.0).max(0.1);
                self.edge_tension_n_per_cm[e] =
                    self.edge_tension_n_per_cm[e] * 0.75 + n_per_cm * 0.25;
            }
        }

        self.step_count += 1;
        self.sim_time_s += frame_dt;
        self.compute_vertex_normals();
        self.compute_cloth_strain_and_tension(use_ortho, inv_dt_sq);
        if !self.mesh.chamber_surfaces.is_empty()
            && (self.step_count == 1 || self.step_count.is_multiple_of(15))
        {
            self.cached_overlap_liters = self.compute_chamber_overlap_liters();
        }
    }

    fn project_stitches(
        &mut self,
        reverse: bool,
        inv_mass_scale: f64,
        inv_dt_sq: f64,
        max_gap: f64,
    ) {
        const INV_SLIP_RATIO: f64 = 1.0 / 0.15;
        let n_s = self.mesh.seam_stitches.len();
        for idx in 0..n_s {
            let s = if reverse { n_s - 1 - idx } else { idx };
            let st = &self.mesh.seam_stitches[s];
            let a3 = st.v_a * 3;
            let b3 = st.v_b * 3;
            let dx = self.positions[b3] - self.positions[a3];
            let dy = self.positions[b3 + 1] - self.positions[a3 + 1];
            let dz = self.positions[b3 + 2] - self.positions[a3 + 2];
            let dist = (dx * dx + dy * dy + dz * dz).sqrt();
            if dist < 1e-10 {
                continue;
            }
            let wa = self.inv_mass[st.v_a] * inv_mass_scale;
            let wb = self.inv_mass[st.v_b] * inv_mass_scale;
            let eff_dist = dist.min(max_gap);
            let k_st = self.mat_table.stitch_k[s].max(1.0);
            let alpha_lin = inv_dt_sq / k_st;
            let d_slip = self.mat_table.stitch_slip_gap[s];
            let (c_eff, eff_alpha) = if d_slip > 0.0 && eff_dist > d_slip {
                (
                    eff_dist + (INV_SLIP_RATIO - 1.0) * d_slip,
                    alpha_lin * INV_SLIP_RATIO,
                )
            } else {
                (eff_dist, alpha_lin)
            };
            let dl = (-c_eff - eff_alpha * self.stitch_lambda[s]) / (wa + wb + eff_alpha);
            self.stitch_lambda[s] += dl;
            let corr = -dl / dist;
            let cx = dx * corr;
            let cy = dy * corr;
            let cz = dz * corr;
            self.positions[a3] += cx * wa;
            self.positions[a3 + 1] += cy * wa;
            self.positions[a3 + 2] += cz * wa;
            self.positions[b3] -= cx * wb;
            self.positions[b3 + 1] -= cy * wb;
            self.positions[b3 + 2] -= cz * wb;
        }
    }

    /// True 4-vertex XPBD discrete-shell signed dihedral bending (Bridson 2003 / Grinspun 2003).
    /// Uses `theta = atan2((n2 × n1)·e_hat, n1·n2)` so flat cloth (`theta = 0`) has zero `acos`
    /// singularity, exact translational/rotational invariance, and physically calibrated flexural rigidity.
    fn project_bending_pairs(&mut self, inv_mass_scale: f64, bend_alpha_base: f64) {
        if bend_alpha_base >= 1e29 {
            return;
        }
        let pairs = &self.mesh.bending_pairs;
        let hinge_scale = &self.mat_table.hinge_scale;
        let inv_m = &self.inv_mass;
        let pos_ptr = SyncMutPtr(self.positions.as_mut_ptr());
        let solve_bp = |b_idx: usize| {
            let bp = &pairs[b_idx];
            let (ie0, ie1, io0, io1) = (bp.e0 * 3, bp.e1 * 3, bp.opp0 * 3, bp.opp1 * 3);
            let seam_e0 = bp.e0_b != bp.e0;
            let seam_e1 = bp.e1_b != bp.e1;
            let ie0_b = bp.e0_b * 3;
            let ie1_b = bp.e1_b * 3;
            // SAFETY: bending hinges (including welded seam partners e0_b, e1_b) in each
            // domain/separator bucket are vertex-disjoint.
            unsafe {
                let pa0 = [pos_ptr.get(ie0), pos_ptr.get(ie0 + 1), pos_ptr.get(ie0 + 2)];
                let pa1 = [pos_ptr.get(ie1), pos_ptr.get(ie1 + 1), pos_ptr.get(ie1 + 2)];
                let pb0 = if seam_e0 {
                    [
                        pos_ptr.get(ie0_b),
                        pos_ptr.get(ie0_b + 1),
                        pos_ptr.get(ie0_b + 2),
                    ]
                } else {
                    pa0
                };
                let pb1 = if seam_e1 {
                    [
                        pos_ptr.get(ie1_b),
                        pos_ptr.get(ie1_b + 1),
                        pos_ptr.get(ie1_b + 2),
                    ]
                } else {
                    pa1
                };
                let pe0 = if seam_e0 {
                    v3_scale(v3_add(pa0, pb0), 0.5)
                } else {
                    pa0
                };
                let pe1 = if seam_e1 {
                    v3_scale(v3_add(pa1, pb1), 0.5)
                } else {
                    pa1
                };
                let po0 = [pos_ptr.get(io0), pos_ptr.get(io0 + 1), pos_ptr.get(io0 + 2)];
                let po1 = [pos_ptr.get(io1), pos_ptr.get(io1 + 1), pos_ptr.get(io1 + 2)];

                let e = v3_sub(pe1, pe0);
                let e_len_sq = v3_dot(e, e);
                if e_len_sq < 1e-14 {
                    return;
                }
                let e_len = e_len_sq.sqrt();
                let inv_e_len = 1.0 / e_len;
                let e_hat = v3_scale(e, inv_e_len);

                let n1_raw = v3_cross(e, v3_sub(po0, pe0));
                let n2_raw = v3_cross(v3_sub(po1, pe0), e);
                let a1_sq = v3_dot(n1_raw, n1_raw);
                let a2_sq = v3_dot(n2_raw, n2_raw);
                if a1_sq < 1e-16 || a2_sq < 1e-16 {
                    return;
                }
                let a1 = a1_sq.sqrt();
                let a2 = a2_sq.sqrt();
                let n1 = v3_scale(n1_raw, 1.0 / a1);
                let n2 = v3_scale(n2_raw, 1.0 / a2);

                let cos_th = v3_dot(n1, n2).clamp(-1.0, 1.0);
                let sin_th = v3_dot(v3_cross(n2, n1), e_hat);
                let theta = sin_th.atan2(cos_th);
                let c = (theta - bp.rest_angle).clamp(-0.6, 0.6);
                if c.abs() < 1e-6 {
                    return;
                }

                // Exact 4-vertex gradients of signed dihedral angle `theta`
                let inv_e_sq = 1.0 / e_len_sq;
                let s1 = e_len / a1;
                let s2 = e_len / a2;
                let qo0 = v3_scale(n1, s1);
                let qo1 = v3_scale(n2, s2);

                let c01 = v3_dot(v3_sub(po0, pe1), e) * inv_e_sq;
                let c00 = v3_dot(v3_sub(pe0, po0), e) * inv_e_sq;
                let c11 = v3_dot(v3_sub(po1, pe1), e) * inv_e_sq;
                let c10 = v3_dot(v3_sub(pe0, po1), e) * inv_e_sq;

                let qe0 = v3_add(v3_scale(qo0, c01), v3_scale(qo1, c11));
                let qe1 = v3_add(v3_scale(qo0, c00), v3_scale(qo1, c10));

                let wa0 = inv_m[bp.e0] * inv_mass_scale;
                let we0 = if seam_e0 {
                    let wb0 = inv_m[bp.e0_b] * inv_mass_scale;
                    let s = wa0 + wb0;
                    if s > 0.0 {
                        (wa0 * wb0) / s
                    } else {
                        0.0
                    }
                } else {
                    wa0
                };
                let wa1 = inv_m[bp.e1] * inv_mass_scale;
                let we1 = if seam_e1 {
                    let wb1 = inv_m[bp.e1_b] * inv_mass_scale;
                    let s = wa1 + wb1;
                    if s > 0.0 {
                        (wa1 * wb1) / s
                    } else {
                        0.0
                    }
                } else {
                    wa1
                };
                let wo0 = inv_m[bp.opp0] * inv_mass_scale;
                let wo1 = inv_m[bp.opp1] * inv_mass_scale;

                let denom = we0 * v3_dot(qe0, qe0)
                    + we1 * v3_dot(qe1, qe1)
                    + wo0 * v3_dot(qo0, qo0)
                    + wo1 * v3_dot(qo1, qo1);
                let alpha =
                    bend_alpha_base / (bp.geom_weight.max(0.5) * hinge_scale[b_idx]).max(1e-6);
                if denom + alpha < 1e-18 {
                    return;
                }
                let lam = -c / (denom + alpha);

                let (ke0, ke1, ko0, ko1) = (lam * we0, lam * we1, lam * wo0, lam * wo1);
                let dx0 = [qe0[0] * ke0, qe0[1] * ke0, qe0[2] * ke0];
                let dx1 = [qe1[0] * ke1, qe1[1] * ke1, qe1[2] * ke1];
                pos_ptr.set(ie0, pa0[0] + dx0[0]);
                pos_ptr.set(ie0 + 1, pa0[1] + dx0[1]);
                pos_ptr.set(ie0 + 2, pa0[2] + dx0[2]);
                if seam_e0 {
                    pos_ptr.set(ie0_b, pb0[0] + dx0[0]);
                    pos_ptr.set(ie0_b + 1, pb0[1] + dx0[1]);
                    pos_ptr.set(ie0_b + 2, pb0[2] + dx0[2]);
                }
                pos_ptr.set(ie1, pa1[0] + dx1[0]);
                pos_ptr.set(ie1 + 1, pa1[1] + dx1[1]);
                pos_ptr.set(ie1 + 2, pa1[2] + dx1[2]);
                if seam_e1 {
                    pos_ptr.set(ie1_b, pb1[0] + dx1[0]);
                    pos_ptr.set(ie1_b + 1, pb1[1] + dx1[1]);
                    pos_ptr.set(ie1_b + 2, pb1[2] + dx1[2]);
                }
                pos_ptr.set(io0, po0[0] + qo0[0] * ko0);
                pos_ptr.set(io0 + 1, po0[1] + qo0[1] * ko0);
                pos_ptr.set(io0 + 2, po0[2] + qo0[2] * ko0);
                pos_ptr.set(io1, po1[0] + qo1[0] * ko1);
                pos_ptr.set(io1 + 1, po1[1] + qo1[1] * ko1);
                pos_ptr.set(io1 + 2, po1[2] + qo1[2] * ko1);
            }
        };
        run_partition(&self.mesh.bend_partition, false, solve_bp);
    }

    fn apply_rayleigh_damping(&mut self, rayleigh_beta: f64) {
        let edges = &self.mesh.cloth_edges;
        let pos = &self.positions;
        let inv_m = &self.inv_mass;
        let vel_ptr = SyncMutPtr(self.velocities.as_mut_ptr());
        let damp_edge = |e: usize| {
            let ed = &edges[e];
            let a3 = ed.v0 * 3;
            let b3 = ed.v1 * 3;
            let dx = pos[b3] - pos[a3];
            let dy = pos[b3 + 1] - pos[a3 + 1];
            let dz = pos[b3 + 2] - pos[a3 + 2];
            let d_sq = dx * dx + dy * dy + dz * dz;
            if d_sq < 1e-12 {
                return;
            }
            let wa = inv_m[ed.v0];
            let wb = inv_m[ed.v1];
            let w_sum = wa + wb;
            if w_sum < 1e-12 {
                return;
            }
            // SAFETY: cloth edges in each color bucket are vertex-disjoint.
            unsafe {
                let (vax, vay, vaz) = (vel_ptr.get(a3), vel_ptr.get(a3 + 1), vel_ptr.get(a3 + 2));
                let (vbx, vby, vbz) = (vel_ptr.get(b3), vel_ptr.get(b3 + 1), vel_ptr.get(b3 + 2));
                let proj = ((vbx - vax) * dx + (vby - vay) * dy + (vbz - vaz) * dz) / d_sq;
                let k = (proj * rayleigh_beta) / w_sum;
                let jx = dx * k;
                let jy = dy * k;
                let jz = dz * k;
                vel_ptr.set(a3, vax + jx * wa);
                vel_ptr.set(a3 + 1, vay + jy * wa);
                vel_ptr.set(a3 + 2, vaz + jz * wa);
                vel_ptr.set(b3, vbx - jx * wb);
                vel_ptr.set(b3 + 1, vby - jy * wb);
                vel_ptr.set(b3 + 2, vbz - jz * wb);
            }
        };
        run_partition(&self.mesh.edge_partition, false, damp_edge);
    }

    fn project_cloth_edges(&mut self, reverse: bool, inv_mass_scale: f64, dt_sq: f64) {
        let edges = &self.mesh.cloth_edges;
        let inv_m = &self.inv_mass;
        let stiffness = &self.edge_stiffness;
        let pos_ptr = SyncMutPtr(self.positions.as_mut_ptr());
        let lam_ptr = SyncMutPtr(self.edge_lambda.as_mut_ptr());
        let clam_ptr = SyncMutPtr(self.edge_comp_lambda.as_mut_ptr());

        let solve_edge = |e: usize| {
            let ed = &edges[e];
            let a3 = ed.v0 * 3;
            let b3 = ed.v1 * 3;
            // SAFETY: cloth edges in each color bucket are vertex-disjoint and have unique indices `e`.
            unsafe {
                let (ax, ay, az) = (pos_ptr.get(a3), pos_ptr.get(a3 + 1), pos_ptr.get(a3 + 2));
                let (bx, by, bz) = (pos_ptr.get(b3), pos_ptr.get(b3 + 1), pos_ptr.get(b3 + 2));
                let dx = bx - ax;
                let dy = by - ay;
                let dz = bz - az;
                let dist = (dx * dx + dy * dy + dz * dz).sqrt();
                if dist < 1e-10 {
                    return;
                }
                let c = dist - ed.rest_len_m;
                let wa = inv_m[ed.v0] * inv_mass_scale;
                let wb = inv_m[ed.v1] * inv_mass_scale;
                let mut dl = 0.0;
                let el = lam_ptr.get(e);
                let ecl = clam_ptr.get(e);
                if c > 0.0 || el < 0.0 {
                    let alpha = 1.0 / (stiffness[e] * dt_sq);
                    let raw = (-c - alpha * el) / (wa + wb + alpha);
                    let nxt = (el + raw).min(0.0);
                    dl = nxt - el;
                    lam_ptr.set(e, nxt);
                } else if c < 0.0 || ecl > 0.0 {
                    let alpha = 1.0 / (stiffness[e] * 0.015 * dt_sq);
                    let raw = (-c - alpha * ecl) / (wa + wb + alpha);
                    let nxt = (ecl + raw).max(0.0);
                    dl = nxt - ecl;
                    clam_ptr.set(e, nxt);
                }
                if dl.abs() < 1e-14 {
                    return;
                }
                let corr = -dl / dist;
                let cx = dx * corr;
                let cy = dy * corr;
                let cz = dz * corr;
                pos_ptr.set(a3, ax + cx * wa);
                pos_ptr.set(a3 + 1, ay + cy * wa);
                pos_ptr.set(a3 + 2, az + cz * wa);
                pos_ptr.set(b3, bx - cx * wb);
                pos_ptr.set(b3 + 1, by - cy * wb);
                pos_ptr.set(b3 + 2, bz - cz * wb);
            }
        };

        run_partition(&self.mesh.edge_partition, reverse, solve_edge);
    }

    #[allow(clippy::too_many_arguments)]
    fn project_woven_triangles(
        &mut self,
        reverse: bool,
        reset_lambdas: bool,
        inv_mass_scale: f64,
        mat_solve: &[MatSolve],
    ) {
        let woven_tris = &self.mesh.woven_tris;
        let tri_mat = &self.mat_table.tri_mat;
        let inv_m = &self.inv_mass;

        let pos_ptr = SyncMutPtr(self.positions.as_mut_ptr());
        let lam_ptr = SyncMutPtr(self.tri_lambdas.as_mut_ptr());

        let solve_tri = |t: usize| {
            let wt = woven_tris[t];
            let inv_area = wt.inv_area;
            if inv_area == 0.0 {
                if reset_lambdas {
                    unsafe {
                        lam_ptr.set(t, [0.0; 6]);
                    }
                }
                return;
            }

            let i0 = wt.i0;
            let i1 = wt.i1;
            let i2 = wt.i2;
            let p0 = i0 * 3;
            let p1 = i1 * 3;
            let p2 = i2 * 3;
            let ms = &mat_solve[tri_mat[t] as usize];

            // SAFETY: every domain in `tri_partition` is vertex-disjoint and has unique `t`.
            unsafe {
                let mut lam = if reset_lambdas {
                    [0.0; 6]
                } else {
                    lam_ptr.get(t)
                };
                let (mut x0, mut y0, mut z0) =
                    (pos_ptr.get(p0), pos_ptr.get(p0 + 1), pos_ptr.get(p0 + 2));
                let (mut x1, mut y1, mut z1) =
                    (pos_ptr.get(p1), pos_ptr.get(p1 + 1), pos_ptr.get(p1 + 2));
                let (mut x2, mut y2, mut z2) =
                    (pos_ptr.get(p2), pos_ptr.get(p2 + 1), pos_ptr.get(p2 + 2));

                let w0 = inv_m[i0] * inv_mass_scale;
                let w1 = inv_m[i1] * inv_mass_scale;
                let w2 = inv_m[i2] * inv_mass_scale;

                let (a0, a1, a2) = (wt.a0, wt.a1, wt.a2);
                let (b0, b1, b2) = (wt.b0, wt.b1, wt.b2);

                let (wa0, wa1, wa2) = (w0 * a0, w1 * a1, w2 * a2);
                let (wb0, wb1, wb2) = (w0 * b0, w1 * b1, w2 * b2);

                // 1. Weft yarn stretch: C_u = ||w_u|| - 1
                {
                    let wux = a0 * x0 + a1 * x1 + a2 * x2;
                    let wuy = a0 * y0 + a1 * y1 + a2 * y2;
                    let wuz = a0 * z0 + a1 * z1 + a2 * z2;
                    let len_u = (wux * wux + wuy * wuy + wuz * wuz).sqrt();
                    if len_u > 1e-9 {
                        let cu = len_u - 1.0;
                        let denom_u = wa0 * a0 + wa1 * a1 + wa2 * a2;
                        let mut dl = 0.0;
                        if cu > 0.0 || lam[0] < 0.0 {
                            let (c, inv_e) = ms.weft_branch(cu);
                            let alpha = inv_e * inv_area;
                            let raw = (-c - alpha * lam[0]) / (denom_u + alpha);
                            let nxt = (lam[0] + raw).min(0.0);
                            dl = nxt - lam[0];
                            lam[0] = nxt;
                        } else if cu < 0.0 || lam[1] > 0.0 {
                            let alpha = ms.inv_e_weft_comp * inv_area;
                            let raw = (-cu - alpha * lam[1]) / (denom_u + alpha);
                            let nxt = (lam[1] + raw).max(0.0);
                            dl = nxt - lam[1];
                            lam[1] = nxt;
                        }
                        if dl != 0.0 {
                            let s = dl / len_u;
                            let (ux, uy, uz) = (wux * s, wuy * s, wuz * s);
                            x0 += ux * wa0;
                            y0 += uy * wa0;
                            z0 += uz * wa0;
                            x1 += ux * wa1;
                            y1 += uy * wa1;
                            z1 += uz * wa1;
                            x2 += ux * wa2;
                            y2 += uy * wa2;
                            z2 += uz * wa2;
                        }
                    }
                }

                // 2. Warp yarn stretch: C_v = ||w_v|| - 1
                {
                    let wvx = b0 * x0 + b1 * x1 + b2 * x2;
                    let wvy = b0 * y0 + b1 * y1 + b2 * y2;
                    let wvz = b0 * z0 + b1 * z1 + b2 * z2;
                    let len_v = (wvx * wvx + wvy * wvy + wvz * wvz).sqrt();
                    if len_v > 1e-9 {
                        let cv = len_v - 1.0;
                        let denom_v = wb0 * b0 + wb1 * b1 + wb2 * b2;
                        let mut dl = 0.0;
                        if cv > 0.0 || lam[2] < 0.0 {
                            let (c, inv_e) = ms.warp_branch(cv);
                            let alpha = inv_e * inv_area;
                            let raw = (-c - alpha * lam[2]) / (denom_v + alpha);
                            let nxt = (lam[2] + raw).min(0.0);
                            dl = nxt - lam[2];
                            lam[2] = nxt;
                        } else if cv < 0.0 || lam[3] > 0.0 {
                            let alpha = ms.inv_e_warp_comp * inv_area;
                            let raw = (-cv - alpha * lam[3]) / (denom_v + alpha);
                            let nxt = (lam[3] + raw).max(0.0);
                            dl = nxt - lam[3];
                            lam[3] = nxt;
                        }
                        if dl != 0.0 {
                            let s = dl / len_v;
                            let (vx, vy, vz) = (wvx * s, wvy * s, wvz * s);
                            x0 += vx * wb0;
                            y0 += vy * wb0;
                            z0 += vz * wb0;
                            x1 += vx * wb1;
                            y1 += vy * wb1;
                            z1 += vz * wb1;
                            x2 += vx * wb2;
                            y2 += vy * wb2;
                            z2 += vz * wb2;
                        }
                    }
                }

                // 3. Diagonal Bias / Trellis Shear + Weave Shear-Locking: C_s = w_u · w_v
                {
                    let wux = a0 * x0 + a1 * x1 + a2 * x2;
                    let wuy = a0 * y0 + a1 * y1 + a2 * y2;
                    let wuz = a0 * z0 + a1 * z1 + a2 * z2;
                    let wvx = b0 * x0 + b1 * x1 + b2 * x2;
                    let wvy = b0 * y0 + b1 * y1 + b2 * y2;
                    let wvz = b0 * z0 + b1 * z1 + b2 * z2;

                    let cs = wux * wvx + wuy * wvy + wuz * wvz;
                    let g0x = a0 * wvx + b0 * wux;
                    let g0y = a0 * wvy + b0 * wuy;
                    let g0z = a0 * wvz + b0 * wuz;
                    let g1x = a1 * wvx + b1 * wux;
                    let g1y = a1 * wvy + b1 * wuy;
                    let g1z = a1 * wvz + b1 * wuz;
                    let g2x = a2 * wvx + b2 * wux;
                    let g2y = a2 * wvy + b2 * wuy;
                    let g2z = a2 * wvz + b2 * wuz;

                    let denom_s = w0 * (g0x * g0x + g0y * g0y + g0z * g0z)
                        + w1 * (g1x * g1x + g1y * g1y + g1z * g1z)
                        + w2 * (g2x * g2x + g2y * g2y + g2z * g2z);

                    if denom_s > 1e-12 {
                        let alpha_s = ms.inv_g_bias * inv_area;
                        let sin_lock = ms.sin_lock;
                        let d_ls = (-cs - alpha_s * lam[4]) / (denom_s + alpha_s);
                        lam[4] += d_ls;

                        let mut d_lock = 0.0;
                        if cs > sin_lock || lam[5] < 0.0 {
                            let alpha_l = ms.inv_g_lock * inv_area;
                            let raw = (-(cs - sin_lock) - alpha_l * lam[5]) / (denom_s + alpha_l);
                            let nxt = (lam[5] + raw).min(0.0);
                            d_lock = nxt - lam[5];
                            lam[5] = nxt;
                        } else if cs < -sin_lock || lam[5] > 0.0 {
                            let alpha_l = ms.inv_g_lock * inv_area;
                            let raw = (-(cs + sin_lock) - alpha_l * lam[5]) / (denom_s + alpha_l);
                            let nxt = (lam[5] + raw).max(0.0);
                            d_lock = nxt - lam[5];
                            lam[5] = nxt;
                        }

                        let d_tot = d_ls + d_lock;
                        if d_tot != 0.0 {
                            let (k0, k1, k2) = (w0 * d_tot, w1 * d_tot, w2 * d_tot);
                            x0 += g0x * k0;
                            y0 += g0y * k0;
                            z0 += g0z * k0;
                            x1 += g1x * k1;
                            y1 += g1y * k1;
                            z1 += g1z * k1;
                            x2 += g2x * k2;
                            y2 += g2y * k2;
                            z2 += g2z * k2;
                        }
                    }
                }

                lam_ptr.set(t, lam);
                pos_ptr.set(p0, x0);
                pos_ptr.set(p0 + 1, y0);
                pos_ptr.set(p0 + 2, z0);
                pos_ptr.set(p1, x1);
                pos_ptr.set(p1 + 1, y1);
                pos_ptr.set(p1 + 2, z1);
                pos_ptr.set(p2, x2);
                pos_ptr.set(p2 + 1, y2);
                pos_ptr.set(p2 + 2, z2);
            }
        };

        run_partition(&self.mesh.tri_partition, reverse, solve_tri);
    }

    fn project_floor_and_base(&mut self) {
        if self.settings.stabilize_base {
            for &vi in &self.mesh.base_stabilize_vertices {
                let i3 = vi * 3;
                self.positions[i3] += (self.base_target_positions[i3] - self.positions[i3]) * 0.75;
                self.positions[i3 + 1] +=
                    (self.base_target_positions[i3 + 1] - self.positions[i3 + 1]) * 0.95;
                self.positions[i3 + 2] +=
                    (self.base_target_positions[i3 + 2] - self.positions[i3 + 2]) * 0.75;
            }
        }
        if self.settings.floor_enabled {
            let fy = self.floor_y;
            let n_v = self.mesh.num_vertices;
            for i in 0..n_v {
                let i3 = i * 3;
                if self.positions[i3 + 1] < fy {
                    self.positions[i3 + 1] = fy;
                }
            }
        }
    }

    /// Weighted Jacobi contact projection with position-level Coulomb tangential friction
    /// (1-to-1 parity with GPU `contact_project_accum` / `contact_apply_pos`): conflicting
    /// contacts at 3-way seams cancel cleanly without Gauss-Seidel ping-pong instability.
    fn project_contact_list(&mut self, inv_mass_scale: f64, relax: f64, friction_mu: f64) {
        let mut touched: Vec<usize> =
            Vec::with_capacity(self.contacts.len().min(self.mesh.num_vertices) * 2);
        for c in &self.contacts {
            let (i0, i1, i2, i3) = (c.v0 * 3, c.v1 * 3, c.v2 * 3, c.v3 * 3);
            let rx = c.w0 * self.positions[i0]
                + c.w1 * self.positions[i1]
                + c.w2 * self.positions[i2]
                + c.w3 * self.positions[i3];
            let ry = c.w0 * self.positions[i0 + 1]
                + c.w1 * self.positions[i1 + 1]
                + c.w2 * self.positions[i2 + 1]
                + c.w3 * self.positions[i3 + 1];
            let rz = c.w0 * self.positions[i0 + 2]
                + c.w1 * self.positions[i1 + 2]
                + c.w2 * self.positions[i2 + 2]
                + c.w3 * self.positions[i3 + 2];
            let sep = rx * c.snx + ry * c.sny + rz * c.snz;
            if sep >= c.d_target {
                continue;
            }
            let pen = (c.d_target - sep).min(0.015);
            let eff_relax = if sep < 0.0 { 1.0_f64.max(relax) } else { relax };
            let im0 = self.inv_mass[c.v0] * inv_mass_scale;
            let im1 = self.inv_mass[c.v1] * inv_mass_scale;
            let im2 = self.inv_mass[c.v2] * inv_mass_scale;
            let im3 = self.inv_mass[c.v3] * inv_mass_scale;
            let denom =
                c.w0 * c.w0 * im0 + c.w1 * c.w1 * im1 + c.w2 * c.w2 * im2 + c.w3 * c.w3 * im3;
            if denom < 1e-12 {
                continue;
            }
            let d_n = pen * eff_relax;
            let mut imp_x = c.snx * (d_n / denom);
            let mut imp_y = c.sny * (d_n / denom);
            let mut imp_z = c.snz * (d_n / denom);

            // Position-level Coulomb tangential friction: arrest relative tangential slip up to mu * d_n
            if friction_mu > 1e-4 {
                let dpx = c.w0 * (self.positions[i0] - self.prev_positions[i0])
                    + c.w1 * (self.positions[i1] - self.prev_positions[i1])
                    + c.w2 * (self.positions[i2] - self.prev_positions[i2])
                    + c.w3 * (self.positions[i3] - self.prev_positions[i3]);
                let dpy = c.w0 * (self.positions[i0 + 1] - self.prev_positions[i0 + 1])
                    + c.w1 * (self.positions[i1 + 1] - self.prev_positions[i1 + 1])
                    + c.w2 * (self.positions[i2 + 1] - self.prev_positions[i2 + 1])
                    + c.w3 * (self.positions[i3 + 1] - self.prev_positions[i3 + 1]);
                let dpz = c.w0 * (self.positions[i0 + 2] - self.prev_positions[i0 + 2])
                    + c.w1 * (self.positions[i1 + 2] - self.prev_positions[i1 + 2])
                    + c.w2 * (self.positions[i2 + 2] - self.prev_positions[i2 + 2])
                    + c.w3 * (self.positions[i3 + 2] - self.prev_positions[i3 + 2]);
                let dp_n = dpx * c.snx + dpy * c.sny + dpz * c.snz;
                let tx = dpx - dp_n * c.snx;
                let ty = dpy - dp_n * c.sny;
                let tz = dpz - dp_n * c.snz;
                let t_len = (tx * tx + ty * ty + tz * tz).sqrt();
                if t_len > 1e-10 {
                    // Static lock when t_len <= mu * d_n, kinetic slide clamped to mu * d_n
                    let corr_t = t_len.min(friction_mu * d_n) / (t_len * denom);
                    imp_x -= tx * corr_t;
                    imp_y -= ty * corr_t;
                    imp_z -= tz * corr_t;
                }
            }

            for (v, w, im) in [
                (c.v0, c.w0, im0),
                (c.v1, c.w1, im1),
                (c.v2, c.w2, im2),
                (c.v3, c.w3, im3),
            ] {
                let s = w * im;
                let wt = w.abs().max(1e-3);
                let d = &mut self.contact_deltas[v];
                if d[3] == 0.0 {
                    touched.push(v);
                }
                d[0] += imp_x * s;
                d[1] += imp_y * s;
                d[2] += imp_z * s;
                d[3] += wt;
            }
        }
        for v in touched {
            let d = self.contact_deltas[v];
            let inv_w = 1.0 / d[3].max(1.0);
            let v3 = v * 3;
            self.positions[v3] += d[0] * inv_w;
            self.positions[v3 + 1] += d[1] * inv_w;
            self.positions[v3 + 2] += d[2] * inv_w;
            self.contact_deltas[v] = [0.0; 4];
        }
    }

    /// Multithreaded swept-AABB VT + EE proximity and continuous collision detection (CCD).
    /// Maintains an intersection-free invariant across both single-chamber self-folds and
    /// multi-chamber internal wall pinches without relying on normal-angle heuristics.
    fn detect_vt_and_ee_contacts(&mut self, d_contact: f64, cell_size: f64) -> usize {
        let pad = d_contact.max(cell_size * 0.25);
        self.spatial_hash.build_swept_tris(
            &self.contact_prev_positions,
            &self.positions,
            &self.mesh.triangles,
            &mut self.tri_aabb,
            cell_size,
            pad,
        );
        self.edge_spatial_hash.build_swept_edges(
            &self.contact_prev_positions,
            &self.positions,
            &self.mesh.cloth_edges,
            &mut self.edge_aabb,
            cell_size,
            d_contact,
        );

        let inv_cell = 1.0 / cell_size;
        let pos = &self.positions;
        let prev = &self.contact_prev_positions;
        let vn = &self.vert_normals;
        let rest_uv = &self.mesh.rest_uv;
        let tris = &self.mesh.triangles;
        let aabb = &self.tri_aabb;
        let weld = &self.mesh.weld_group;
        let excl_off = &self.mesh.contact_excl_offsets;
        let excl_grp = &self.mesh.contact_excl_groups;
        let v_cin = &self.mesh.vert_chamber_in;
        let v_cout = &self.mesh.vert_chamber_out;
        let t_cin = &self.mesh.tri_chamber_in;
        let t_cout = &self.mesh.tri_chamber_out;
        let v_piece = &self.mesh.vert_piece_idx;
        let t_piece = &self.mesh.tri_piece_idx;
        let tri_hash = &self.spatial_hash;
        let capture_sq = 0.028 * 0.028;

        // 1. Vertex-Triangle (VT) proximity + CCD
        let vt_hits: Vec<ContactHit> = (0..self.mesh.num_vertices)
            .into_par_iter()
            .with_min_len(128)
            .fold(Vec::new, |mut local, v| {
                let v3 = v * 3;
                let p1 = [pos[v3], pos[v3 + 1], pos[v3 + 2]];
                let p0 = [prev[v3], prev[v3 + 1], prev[v3 + 2]];
                let (vnx, vny, vnz) = (vn[v3], vn[v3 + 1], vn[v3 + 2]);
                let dp = v3_sub(p1, p0);
                let disp_v = v3_dot(dp, dp).sqrt();

                let vmin_x = p0[0].min(p1[0]);
                let vmax_x = p0[0].max(p1[0]);
                let vmin_y = p0[1].min(p1[1]);
                let vmax_y = p0[1].max(p1[1]);
                let vmin_z = p0[2].min(p1[2]);
                let vmax_z = p0[2].max(p1[2]);

                let ix0 = (vmin_x * inv_cell).floor() as i32;
                let ix1 = ((vmax_x * inv_cell).floor() as i32).min(ix0 + 2);
                let iy0 = (vmin_y * inv_cell).floor() as i32;
                let iy1 = ((vmax_y * inv_cell).floor() as i32).min(iy0 + 2);
                let iz0 = (vmin_z * inv_cell).floor() as i32;
                let iz1 = ((vmax_z * inv_cell).floor() as i32).min(iz0 + 2);
                let multi_cell = ix0 != ix1 || iy0 != iy1 || iz0 != iz1;

                let vg = weld[v];
                let excl = &excl_grp[excl_off[v]..excl_off[v + 1]];
                let vin = v_cin[v];
                let vout = v_cout[v];
                let vp = v_piece[v];
                let v_is_internal = vin >= 0 && vout >= 0;
                let vu = rest_uv[v * 2];
                let vv = rest_uv[v * 2 + 1];

                let mut seen = [0u32; 64];
                let mut n_seen = 0usize;
                for ix in ix0..=ix1 {
                    for iy in iy0..=iy1 {
                        for iz in iz0..=iz1 {
                            let bucket = tri_hash.bucket(ix, iy, iz);
                            for &tu in bucket {
                                let t = tu as usize;
                                let t6 = t * 6;
                                if vmax_x < aabb[t6]
                                    || vmin_x > aabb[t6 + 1]
                                    || vmax_y < aabb[t6 + 2]
                                    || vmin_y > aabb[t6 + 3]
                                    || vmax_z < aabb[t6 + 4]
                                    || vmin_z > aabb[t6 + 5]
                                {
                                    continue;
                                }
                                let ia = tris[t * 3];
                                let ib = tris[t * 3 + 1];
                                let ic = tris[t * 3 + 2];
                                let tin = t_cin[t];
                                let tout = t_cout[t];
                                let t_is_internal = tin >= 0 && tout >= 0;
                                let tp = t_piece[t];

                                // True 1-ring weld exclusion for same-piece folds, outer-to-outer
                                // rim creases, and opposing internal walls; 2-ring exclusion ONLY
                                // for mixed internal/outer 3-way seam hinges (e.g. lens-to-tube).
                                if vp != tp && (v_is_internal != t_is_internal) {
                                    if excl.binary_search(&weld[ia]).is_ok()
                                        || excl.binary_search(&weld[ib]).is_ok()
                                        || excl.binary_search(&weld[ic]).is_ok()
                                    {
                                        continue;
                                    }
                                } else if weld[ia] == vg || weld[ib] == vg || weld[ic] == vg {
                                    continue;
                                }
                                if multi_cell {
                                    let mut dup = false;
                                    for &prev_t in &seen[..n_seen] {
                                        if prev_t == tu {
                                            dup = true;
                                            break;
                                        }
                                    }
                                    if dup {
                                        continue;
                                    }
                                    if n_seen < 64 {
                                        seen[n_seen] = tu;
                                        n_seen += 1;
                                    }
                                }

                                let (a3, b3, c3) = (ia * 3, ib * 3, ic * 3);
                                let a1 = [pos[a3], pos[a3 + 1], pos[a3 + 2]];
                                let b1 = [pos[b3], pos[b3 + 1], pos[b3 + 2]];
                                let c1 = [pos[c3], pos[c3 + 1], pos[c3 + 2]];

                                let (cx1, cy1, cz1, u, vb, w) = closest_point_on_triangle(
                                    p1[0], p1[1], p1[2], a1[0], a1[1], a1[2], b1[0], b1[1], b1[2],
                                    c1[0], c1[1], c1[2],
                                );
                                let r1 = [p1[0] - cx1, p1[1] - cy1, p1[2] - cz1];
                                let dist1_sq = v3_dot(r1, r1);

                                // Multi-chamber internal pocket walls retain exact topological side
                                // recovery ONLY when `p1` projects onto (or within d_contact of)
                                // the opposing facing triangle (no phantom hits across curvature).
                                if vp != tp && v_is_internal && t_is_internal {
                                    if dist1_sq <= capture_sq {
                                        let n_raw = v3_cross(v3_sub(b1, a1), v3_sub(c1, a1));
                                        let n_len = v3_dot(n_raw, n_raw).sqrt();
                                        if n_len >= 1e-10 {
                                            let n1 = v3_scale(n_raw, 1.0 / n_len);
                                            let n_dot = vnx * n1[0] + vny * n1[1] + vnz * n1[2];
                                            let dir_sign = if vin >= 0 && vin == tin {
                                                -1.0
                                            } else if vout >= 0 && vout == tout {
                                                1.0
                                            } else {
                                                0.0
                                            };
                                            if dir_sign != 0.0 && n_dot < -0.15 {
                                                let sn = v3_scale(n1, dir_sign);
                                                let signed_dist = v3_dot(r1, sn);
                                                let tan_sq =
                                                    (dist1_sq - signed_dist * signed_dist).max(0.0);
                                                let tan_lim = (d_contact * 1.5).max(-signed_dist);
                                                let valid_prox = signed_dist >= 0.0
                                                    && dist1_sq < d_contact * d_contact;
                                                let valid_recov = signed_dist < 0.0
                                                    && signed_dist >= -0.025
                                                    && tan_sq <= tan_lim * tan_lim;
                                                if valid_prox || valid_recov {
                                                    local.push(ContactHit {
                                                        v0: v,
                                                        v1: ia,
                                                        v2: ib,
                                                        v3: ic,
                                                        w0: 1.0,
                                                        w1: -u,
                                                        w2: -vb,
                                                        w3: -w,
                                                        snx: sn[0],
                                                        sny: sn[1],
                                                        snz: sn[2],
                                                        d_target: d_contact,
                                                    });
                                                }
                                            }
                                        }
                                    }
                                    continue;
                                }

                                let a0 = [prev[a3], prev[a3 + 1], prev[a3 + 2]];
                                let b0 = [prev[b3], prev[b3 + 1], prev[b3 + 2]];
                                let c0 = [prev[c3], prev[c3 + 1], prev[c3 + 2]];

                                // Exact triangle-inequality bound: skip pair immediately if
                                // neither proximity nor CCD crossing on [0, 1] is possible.
                                let da = v3_sub(a1, a0);
                                let db = v3_sub(b1, b0);
                                let dc = v3_sub(c1, c0);
                                let disp_t = v3_dot(da, da)
                                    .max(v3_dot(db, db))
                                    .max(v3_dot(dc, dc))
                                    .sqrt();
                                let ccd_bound = disp_v + disp_t + d_contact;
                                if dist1_sq >= ccd_bound * ccd_bound {
                                    continue;
                                }

                                // Rest-UV sliver guard on same piece (prevents false repulsion at rest)
                                let mut eff_d = d_contact;
                                if vp == tp {
                                    let rd2 = dist_sq_point_tri_2d(
                                        vu,
                                        vv,
                                        rest_uv[ia * 2],
                                        rest_uv[ia * 2 + 1],
                                        rest_uv[ib * 2],
                                        rest_uv[ib * 2 + 1],
                                        rest_uv[ic * 2],
                                        rest_uv[ic * 2 + 1],
                                    );
                                    if rd2 < 1e-10 {
                                        continue;
                                    }
                                    let thresh = d_contact * 1.5;
                                    if rd2 < thresh * thresh {
                                        eff_d = (rd2.sqrt() * 0.5).max(1e-5);
                                    }
                                }

                                // 1a. Exact cubic VT CCD: only invoke when crossing is kinematically possible
                                let ccd_tol = (eff_d * 0.25).clamp(1e-5, 2e-4);
                                let ccd_reach = disp_v + disp_t + ccd_tol;
                                if dist1_sq <= ccd_reach * ccd_reach
                                    && let Some((cu, cvb, cw, sn)) =
                                        vt_ccd_crossing(p0, p1, a0, a1, b0, b1, c0, c1, ccd_tol)
                                {
                                    local.push(ContactHit {
                                        v0: v,
                                        v1: ia,
                                        v2: ib,
                                        v3: ic,
                                        w0: 1.0,
                                        w1: -cu,
                                        w2: -cvb,
                                        w3: -cw,
                                        snx: sn[0],
                                        sny: sn[1],
                                        snz: sn[2],
                                        d_target: eff_d,
                                    });
                                    continue;
                                }

                                // 1b. Pre-step-anchored VT proximity (handles all approach angles:
                                // outer-to-outer creases, inner-to-inner collapses, oblique folds)
                                if dist1_sq >= eff_d * eff_d {
                                    continue;
                                }

                                let (cx0, cy0, cz0, _, _, _) = closest_point_on_triangle(
                                    p0[0], p0[1], p0[2], a0[0], a0[1], a0[2], b0[0], b0[1], b0[2],
                                    c0[0], c0[1], c0[2],
                                );
                                let r0 = [p0[0] - cx0, p0[1] - cy0, p0[2] - cz0];
                                let dist0_sq = v3_dot(r0, r0);

                                let sn = if dist1_sq > 1e-16 {
                                    let u1 = v3_scale(r1, 1.0 / dist1_sq.sqrt());
                                    if dist0_sq > 1e-16 && v3_dot(u1, r0) < 0.0 {
                                        // Guard against grazing sign-flip: anchor to pre-step side
                                        v3_scale(r0, 1.0 / dist0_sq.sqrt())
                                    } else {
                                        u1
                                    }
                                } else if dist0_sq > 1e-16 {
                                    v3_scale(r0, 1.0 / dist0_sq.sqrt())
                                } else {
                                    let n_raw = v3_cross(v3_sub(b1, a1), v3_sub(c1, a1));
                                    let n_len = v3_dot(n_raw, n_raw).sqrt();
                                    if n_len < 1e-10 {
                                        continue;
                                    }
                                    let n1 = v3_scale(n_raw, 1.0 / n_len);
                                    let s0 = v3_dot(v3_sub(p0, a0), n1);
                                    v3_scale(n1, if s0 >= 0.0 { 1.0 } else { -1.0 })
                                };

                                local.push(ContactHit {
                                    v0: v,
                                    v1: ia,
                                    v2: ib,
                                    v3: ic,
                                    w0: 1.0,
                                    w1: -u,
                                    w2: -vb,
                                    w3: -w,
                                    snx: sn[0],
                                    sny: sn[1],
                                    snz: sn[2],
                                    d_target: eff_d,
                                });
                            }
                        }
                    }
                }
                local
            })
            .reduce(Vec::new, |mut a, b| {
                a.extend_from_slice(&b);
                a
            });

        // 2. Edge-Edge (EE) proximity + CCD (stops sharp creases & rolling folds from scissoring)
        let edges = &self.mesh.cloth_edges;
        let e_aabb = &self.edge_aabb;
        let edge_hash = &self.edge_spatial_hash;
        let ee_hits: Vec<ContactHit> = (0..edges.len())
            .into_par_iter()
            .with_min_len(128)
            .fold(Vec::new, |mut local, ea| {
                let ed_a = &edges[ea];
                let (a0i, a1i) = (ed_a.v0, ed_a.v1);
                let (wga0, wga1) = (weld[a0i], weld[a1i]);
                let ea6 = ea * 6;
                let (amin_x, amax_x) = (e_aabb[ea6], e_aabb[ea6 + 1]);
                let (amin_y, amax_y) = (e_aabb[ea6 + 2], e_aabb[ea6 + 3]);
                let (amin_z, amax_z) = (e_aabb[ea6 + 4], e_aabb[ea6 + 5]);
                let (ix0, ix1, iy0, iy1, iz0, iz1) = edge_hash.item_cells[ea];
                if ix0 > ix1 {
                    return local;
                }
                let multi_cell = ix0 != ix1 || iy0 != iy1 || iz0 != iz1;

                let (a0_3, a1_3) = (a0i * 3, a1i * 3);
                let p0_0 = [prev[a0_3], prev[a0_3 + 1], prev[a0_3 + 2]];
                let p0_1 = [pos[a0_3], pos[a0_3 + 1], pos[a0_3 + 2]];
                let p1_0 = [prev[a1_3], prev[a1_3 + 1], prev[a1_3 + 2]];
                let p1_1 = [pos[a1_3], pos[a1_3 + 1], pos[a1_3 + 2]];
                let da0 = v3_sub(p0_1, p0_0);
                let da1 = v3_sub(p1_1, p1_0);
                let disp_a = v3_dot(da0, da0).max(v3_dot(da1, da1)).sqrt();
                let pa_idx = ed_a.piece_idx;
                let ea_is_internal =
                    (v_cin[a0i] >= 0 && v_cout[a0i] >= 0) && (v_cin[a1i] >= 0 && v_cout[a1i] >= 0);

                let mut seen = [0u32; 64];
                let mut n_seen = 0usize;
                for ix in ix0..=ix1 {
                    for iy in iy0..=iy1 {
                        for iz in iz0..=iz1 {
                            let bucket = edge_hash.bucket(ix, iy, iz);
                            for &ebu in bucket {
                                let eb = ebu as usize;
                                if eb <= ea {
                                    continue;
                                }
                                let eb6 = eb * 6;
                                if amax_x < e_aabb[eb6]
                                    || amin_x > e_aabb[eb6 + 1]
                                    || amax_y < e_aabb[eb6 + 2]
                                    || amin_y > e_aabb[eb6 + 3]
                                    || amax_z < e_aabb[eb6 + 4]
                                    || amin_z > e_aabb[eb6 + 5]
                                {
                                    continue;
                                }
                                let ed_b = &edges[eb];
                                let (b0i, b1i) = (ed_b.v0, ed_b.v1);
                                let (wgb0, wgb1) = (weld[b0i], weld[b1i]);
                                if wga0 == wgb0 || wga0 == wgb1 || wga1 == wgb0 || wga1 == wgb1 {
                                    continue;
                                }
                                if multi_cell {
                                    let mut dup = false;
                                    for &prev_e in &seen[..n_seen] {
                                        if prev_e == ebu {
                                            dup = true;
                                            break;
                                        }
                                    }
                                    if dup {
                                        continue;
                                    }
                                    if n_seen < 64 {
                                        seen[n_seen] = ebu;
                                        n_seen += 1;
                                    }
                                }
                                if pa_idx != ed_b.piece_idx {
                                    let eb_is_internal = (v_cin[b0i] >= 0 && v_cout[b0i] >= 0)
                                        && (v_cin[b1i] >= 0 && v_cout[b1i] >= 0);
                                    // Opposing internal chamber walls are handled by VT topological recovery.
                                    if ea_is_internal && eb_is_internal {
                                        continue;
                                    }
                                    // Mixed internal/outer 3-way seam hinges use 2-ring exclusion to avoid snagging.
                                    if ea_is_internal != eb_is_internal {
                                        let ex0 = &excl_grp[excl_off[a0i]..excl_off[a0i + 1]];
                                        let ex1 = &excl_grp[excl_off[a1i]..excl_off[a1i + 1]];
                                        if ex0.binary_search(&wgb0).is_ok()
                                            || ex0.binary_search(&wgb1).is_ok()
                                            || ex1.binary_search(&wgb0).is_ok()
                                            || ex1.binary_search(&wgb1).is_ok()
                                        {
                                            continue;
                                        }
                                    }
                                }

                                let (b0_3, b1_3) = (b0i * 3, b1i * 3);
                                let q0_0 = [prev[b0_3], prev[b0_3 + 1], prev[b0_3 + 2]];
                                let q0_1 = [pos[b0_3], pos[b0_3 + 1], pos[b0_3 + 2]];
                                let q1_0 = [prev[b1_3], prev[b1_3 + 1], prev[b1_3 + 2]];
                                let q1_1 = [pos[b1_3], pos[b1_3 + 1], pos[b1_3 + 2]];

                                let (s, r, ca1, cb1) =
                                    closest_points_segments(p0_1, p1_1, q0_1, q1_1);
                                let diff1 = v3_sub(ca1, cb1);
                                let dist1_sq = v3_dot(diff1, diff1);

                                let db0 = v3_sub(q0_1, q0_0);
                                let db1 = v3_sub(q1_1, q1_0);
                                let disp_b = v3_dot(db0, db0).max(v3_dot(db1, db1)).sqrt();
                                let ccd_bound = disp_a + disp_b + d_contact;
                                if dist1_sq >= ccd_bound * ccd_bound {
                                    continue;
                                }

                                let mut eff_d = d_contact;
                                if pa_idx == ed_b.piece_idx {
                                    let rd2 = dist_sq_seg_seg_2d(
                                        rest_uv[a0i * 2],
                                        rest_uv[a0i * 2 + 1],
                                        rest_uv[a1i * 2],
                                        rest_uv[a1i * 2 + 1],
                                        rest_uv[b0i * 2],
                                        rest_uv[b0i * 2 + 1],
                                        rest_uv[b1i * 2],
                                        rest_uv[b1i * 2 + 1],
                                    );
                                    if rd2 < 1e-10 {
                                        continue;
                                    }
                                    let thresh = d_contact * 1.5;
                                    if rd2 < thresh * thresh {
                                        eff_d = (rd2.sqrt() * 0.5).max(1e-5);
                                    }
                                }

                                // 2a. Exact cubic EE CCD (only when crossing is kinematically possible)
                                let ccd_tol = (eff_d * 0.25).clamp(1e-5, 2e-4);
                                let ccd_reach = disp_a + disp_b + ccd_tol;
                                if dist1_sq <= ccd_reach * ccd_reach
                                    && let Some((cs, cr, sn)) = ee_ccd_crossing(
                                        p0_0, p0_1, p1_0, p1_1, q0_0, q0_1, q1_0, q1_1, ccd_tol,
                                    )
                                {
                                    local.push(ContactHit {
                                        v0: a0i,
                                        v1: a1i,
                                        v2: b0i,
                                        v3: b1i,
                                        w0: 1.0 - cs,
                                        w1: cs,
                                        w2: -(1.0 - cr),
                                        w3: -cr,
                                        snx: sn[0],
                                        sny: sn[1],
                                        snz: sn[2],
                                        d_target: eff_d,
                                    });
                                    continue;
                                }

                                // 2b. Pre-step-anchored EE proximity (interior segment pairs only so
                                // vertex-edge/vertex-vertex pairs aren't double-counted with VT)
                                if s <= 0.01 || s >= 0.99 || r <= 0.01 || r >= 0.99 {
                                    continue;
                                }
                                if dist1_sq >= eff_d * eff_d {
                                    continue;
                                }

                                let (_, _, ca0, cb0) =
                                    closest_points_segments(p0_0, p1_0, q0_0, q1_0);
                                let r0 = v3_sub(ca0, cb0);
                                let dist0_sq = v3_dot(r0, r0);
                                let sn = if dist1_sq > 1e-16 {
                                    let u1 = v3_scale(diff1, 1.0 / dist1_sq.sqrt());
                                    if dist0_sq > 1e-16 && v3_dot(u1, r0) < 0.0 {
                                        v3_scale(r0, 1.0 / dist0_sq.sqrt())
                                    } else {
                                        u1
                                    }
                                } else if dist0_sq > 1e-16 {
                                    v3_scale(r0, 1.0 / dist0_sq.sqrt())
                                } else {
                                    continue;
                                };

                                local.push(ContactHit {
                                    v0: a0i,
                                    v1: a1i,
                                    v2: b0i,
                                    v3: b1i,
                                    w0: 1.0 - s,
                                    w1: s,
                                    w2: -(1.0 - r),
                                    w3: -r,
                                    snx: sn[0],
                                    sny: sn[1],
                                    snz: sn[2],
                                    d_target: eff_d,
                                });
                            }
                        }
                    }
                }
                local
            })
            .reduce(Vec::new, |mut a, b| {
                a.extend_from_slice(&b);
                a
            });

        self.contacts.clear();
        self.contacts.extend_from_slice(&vt_hits);
        self.contacts.extend_from_slice(&ee_hits);
        self.contacts.len()
    }

    fn detect_and_project_contacts(
        &mut self,
        d_contact: f64,
        cell_size: f64,
        inv_mass_scale: f64,
        inv_dt_sq: f64,
        max_seam_gap: f64,
        friction_mu: f64,
    ) -> usize {
        let hits = self.detect_vt_and_ee_contacts(d_contact, cell_size);
        if hits > 0 {
            for _ in 0..4 {
                self.project_contact_list(inv_mass_scale, 0.85, friction_mu);
            }
            self.project_stitches(false, inv_mass_scale, inv_dt_sq, max_seam_gap);
            self.project_floor_and_base();
            for _ in 0..4 {
                self.project_contact_list(inv_mass_scale, 0.85, friction_mu);
            }
            self.project_floor_and_base();
        }
        self.contact_prev_positions.copy_from_slice(&self.positions);
        hits
    }

    pub fn compute_vertex_normals(&mut self) {
        self.vert_normals.fill(0.0);
        let pos = &self.positions;
        let tris = &self.mesh.triangles;
        let vn_ptr = SyncMutPtr(self.vert_normals.as_mut_ptr());
        let accum_norm = |t: usize| {
            let a3 = tris[t * 3] * 3;
            let b3 = tris[t * 3 + 1] * 3;
            let c3 = tris[t * 3 + 2] * 3;
            let e1x = pos[b3] - pos[a3];
            let e1y = pos[b3 + 1] - pos[a3 + 1];
            let e1z = pos[b3 + 2] - pos[a3 + 2];
            let e2x = pos[c3] - pos[a3];
            let e2y = pos[c3 + 1] - pos[a3 + 1];
            let e2z = pos[c3 + 2] - pos[a3 + 2];
            let nx = e1y * e2z - e1z * e2y;
            let ny = e1z * e2x - e1x * e2z;
            let nz = e1x * e2y - e1y * e2x;
            // SAFETY: triangles in each color bucket are vertex-disjoint.
            unsafe {
                vn_ptr.set(a3, vn_ptr.get(a3) + nx);
                vn_ptr.set(a3 + 1, vn_ptr.get(a3 + 1) + ny);
                vn_ptr.set(a3 + 2, vn_ptr.get(a3 + 2) + nz);
                vn_ptr.set(b3, vn_ptr.get(b3) + nx);
                vn_ptr.set(b3 + 1, vn_ptr.get(b3 + 1) + ny);
                vn_ptr.set(b3 + 2, vn_ptr.get(b3 + 2) + nz);
                vn_ptr.set(c3, vn_ptr.get(c3) + nx);
                vn_ptr.set(c3 + 1, vn_ptr.get(c3 + 1) + ny);
                vn_ptr.set(c3 + 2, vn_ptr.get(c3 + 2) + nz);
            }
        };
        run_partition(&self.mesh.tri_partition, false, accum_norm);
        if self.mesh.num_vertices >= 1536 {
            self.vert_normals
                .par_chunks_exact_mut(3)
                .with_min_len(256)
                .for_each(|n| {
                    let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
                    if l > 1e-12 {
                        let inv_l = 1.0 / l;
                        n[0] *= inv_l;
                        n[1] *= inv_l;
                        n[2] *= inv_l;
                    } else {
                        n[1] = 1.0;
                    }
                });
        } else {
            for i in 0..self.mesh.num_vertices {
                let i3 = i * 3;
                let l = (self.vert_normals[i3].powi(2)
                    + self.vert_normals[i3 + 1].powi(2)
                    + self.vert_normals[i3 + 2].powi(2))
                .sqrt();
                if l > 1e-12 {
                    let inv_l = 1.0 / l;
                    self.vert_normals[i3] *= inv_l;
                    self.vert_normals[i3 + 1] *= inv_l;
                    self.vert_normals[i3 + 2] *= inv_l;
                } else {
                    self.vert_normals[i3 + 1] = 1.0;
                }
            }
        }
    }

    fn compute_cloth_strain_and_tension(&mut self, use_ortho: bool, inv_dt_sq: f64) {
        self.vert_strain.fill(0.0);
        self.vert_tension_n_per_cm.fill(0.0);
        let pos = &self.positions;
        let tris = &self.mesh.triangles;
        let inv_dm = &self.mesh.tri_inv_dm;
        let tri_area = &self.mesh.tri_rest_area;
        let tri_lambdas = &self.tri_lambdas;

        self.vert_util.fill(0.0);
        let mats = &self.mat_table.mats;
        let tri_mat = &self.mat_table.tri_mat;
        let vs_ptr = SyncMutPtr(self.vert_strain.as_mut_ptr());
        let vt_ptr = SyncMutPtr(self.vert_tension_n_per_cm.as_mut_ptr());
        let tt_ptr = SyncMutPtr(self.tri_tension_n_per_cm.as_mut_ptr());
        let vu_ptr = SyncMutPtr(self.vert_util.as_mut_ptr());
        let tu_ptr = SyncMutPtr(self.tri_util.as_mut_ptr());

        let eval_tri = |t: usize| {
            let i0 = tris[t * 3];
            let i1 = tris[t * 3 + 1];
            let i2 = tris[t * 3 + 2];
            let (p0, p1, p2) = (i0 * 3, i1 * 3, i2 * 3);
            let e1x = pos[p1] - pos[p0];
            let e1y = pos[p1 + 1] - pos[p0 + 1];
            let e1z = pos[p1 + 2] - pos[p0 + 2];
            let e2x = pos[p2] - pos[p0];
            let e2y = pos[p2 + 1] - pos[p0 + 1];
            let e2z = pos[p2 + 2] - pos[p0 + 2];

            let t4 = t * 4;
            let (m00, m01, m10, m11) = (inv_dm[t4], inv_dm[t4 + 1], inv_dm[t4 + 2], inv_dm[t4 + 3]);
            let f0x = e1x * m00 + e2x * m10;
            let f0y = e1y * m00 + e2y * m10;
            let f0z = e1z * m00 + e2z * m10;
            let f1x = e1x * m01 + e2x * m11;
            let f1y = e1y * m01 + e2y * m11;
            let f1z = e1z * m01 + e2z * m11;

            let c00 = f0x * f0x + f0y * f0y + f0z * f0z;
            let c01 = f0x * f1x + f0y * f1y + f0z * f1z;
            let c11 = f1x * f1x + f1y * f1y + f1z * f1z;
            let trace = c00 + c11;
            let disc = ((c00 - c11) * (c00 - c11) + 4.0 * c01 * c01).sqrt();
            let lam_max = (0.5 * (trace + disc)).max(0.0);
            let strain_pct = ((lam_max.sqrt() - 1.0).max(0.0) * 100.0).min(100.0);

            // SAFETY: domains in `tri_partition` are vertex-disjoint and have unique `t`.
            unsafe {
                vs_ptr.set(i0, vs_ptr.get(i0).max(strain_pct));
                vs_ptr.set(i1, vs_ptr.get(i1).max(strain_pct));
                vs_ptr.set(i2, vs_ptr.get(i2).max(strain_pct));

                if use_ortho {
                    // Exact force-equilibrium principal membrane tension via XPBD Lagrange
                    // multipliers + Mohr's circle (N/cm): matches constitutive E*eps at
                    // convergence AND remains resolution-independent (matches seam lambda
                    // equilibrium) on fine meshes without artificial strain blow-up.
                    let area = tri_area[t].max(1e-10);
                    let inv_a = inv_dt_sq / area;
                    let lam = tri_lambdas[t];
                    let n_u = (-lam[0]).max(0.0) * inv_a;
                    let n_v = (-lam[2]).max(0.0) * inv_a;
                    let n_s = -(lam[4] + lam[5]) * inv_a;
                    let n_principal_n_per_cm =
                        (0.5 * (n_u + n_v) + (0.5 * (n_u - n_v)).hypot(n_s)) / 100.0;
                    let tn = tt_ptr.get(t) * 0.75 + n_principal_n_per_cm * 0.25;
                    tt_ptr.set(t, tn);
                    let util = mats[tri_mat[t] as usize].utilization(
                        n_u / 100.0,
                        n_v / 100.0,
                        n_principal_n_per_cm,
                    );
                    let tu = tu_ptr.get(t) * 0.75 + util * 0.25;
                    tu_ptr.set(t, tu);
                    // Area-weighted FEM nodal stress recovery (smooths 1-triangle corner slivers
                    // while preserving exact uniform fields and real multi-triangle tear zones).
                    let w_tri = area / 3.0;
                    let tw = tn * w_tri;
                    vt_ptr.set(i0, vt_ptr.get(i0) + tw);
                    vt_ptr.set(i1, vt_ptr.get(i1) + tw);
                    vt_ptr.set(i2, vt_ptr.get(i2) + tw);
                    let uw = tu * w_tri;
                    vu_ptr.set(i0, vu_ptr.get(i0) + uw);
                    vu_ptr.set(i1, vu_ptr.get(i1) + uw);
                    vu_ptr.set(i2, vu_ptr.get(i2) + uw);
                }
            }
        };

        run_partition(&self.mesh.tri_partition, false, eval_tri);

        if use_ortho {
            for i in 0..self.mesh.num_vertices {
                let va = self.mesh.vert_area[i];
                if va > 1e-10 {
                    self.vert_tension_n_per_cm[i] /= va;
                    self.vert_util[i] /= va;
                }
            }
        } else {
            for (e, ed) in self.mesh.cloth_edges.iter().enumerate() {
                let tn = self.edge_tension_n_per_cm[e];
                let m = &self.mat_table.mats[self.mat_table.edge_mat[e] as usize];
                let un = tn / m.s_warp.min(m.s_weft);
                self.vert_tension_n_per_cm[ed.v0] = self.vert_tension_n_per_cm[ed.v0].max(tn);
                self.vert_tension_n_per_cm[ed.v1] = self.vert_tension_n_per_cm[ed.v1].max(tn);
                self.vert_util[ed.v0] = self.vert_util[ed.v0].max(un);
                self.vert_util[ed.v1] = self.vert_util[ed.v1].max(un);
            }
        }
    }

    pub fn get_telemetry(&self) -> SimTelemetry {
        let pos = &self.positions;
        let mut volumes = Vec::with_capacity(self.mesh.chamber_surfaces.len());
        for surf in &self.mesh.chamber_surfaces {
            let mut vol_m3 = 0.0;
            for tri in surf.triangles.as_chunks::<3>().0 {
                let (a, b, c) = (tri[0] * 3, tri[1] * 3, tri[2] * 3);
                let (ax, ay, az) = (pos[a], pos[a + 1], pos[a + 2]);
                let (bx, by, bz) = (pos[b], pos[b + 1], pos[b + 2]);
                let (cx, cy, cz) = (pos[c], pos[c + 1], pos[c + 2]);
                vol_m3 += (ax * (by * cz - bz * cy)
                    + ay * (bz * cx - bx * cz)
                    + az * (bx * cy - by * cx))
                    / 6.0;
            }
            let eff_kpa = self
                .effective_pressures_pa
                .get(&surf.chamber_id)
                .copied()
                .unwrap_or(0.0)
                * 1e-3;
            let (air_mass_g, flow_rate_g_per_s, sealed) = self
                .chamber_gas
                .get(&surf.chamber_id)
                .map(|g| (g.air_mass_kg * 1000.0, g.last_flow_kg_s * 1000.0, g.sealed))
                .unwrap_or((0.0, 0.0, false));
            volumes.push(ChamberVolumeInfo {
                chamber_id: surf.chamber_id,
                volume_liters: vol_m3.abs() * 1000.0,
                pressure_kpa: eff_kpa,
                air_mass_g,
                flow_rate_g_per_s,
                sealed,
            });
        }

        // Exact bend angle between upper & lower bendRole axes relative to initial rest angle
        let cur_u = compute_role_axis(&self.mesh, pos, BendRole::Upper);
        let cur_l = compute_role_axis(&self.mesh, pos, BendRole::Lower);
        let dot_cur =
            (cur_u[0] * cur_l[0] + cur_u[1] * cur_l[1] + cur_u[2] * cur_l[2]).clamp(-1.0, 1.0);
        let dot_init = (self.init_upper_axis[0] * self.init_lower_axis[0]
            + self.init_upper_axis[1] * self.init_lower_axis[1]
            + self.init_upper_axis[2] * self.init_lower_axis[2])
            .clamp(-1.0, 1.0);
        let bend_angle_deg = (dot_cur.acos().to_degrees() - dot_init.acos().to_degrees()).abs();

        let max_cloth_strain_pct = self.vert_strain.iter().copied().fold(0.0_f64, f64::max);
        let peak_nodal_cloth_tension = if self.material.is_orthotropic() {
            self.vert_tension_n_per_cm
                .iter()
                .copied()
                .fold(0.0_f64, f64::max)
        } else {
            self.edge_tension_n_per_cm
                .iter()
                .copied()
                .fold(0.0_f64, f64::max)
        };
        let peak_nodal_seam_tension = self
            .stitch_tension_n_per_cm
            .iter()
            .copied()
            .fold(0.0_f64, f64::max);
        let peak_nodal_cloth_util = self.vert_util.iter().copied().fold(0.0_f64, f64::max);

        // Characteristic-length (~1.5 cm) area/length-averaged failure metrics for mesh-independent SF
        let (max_cloth_tension, max_cloth_util) = self
            .failure_kernel
            .max_cloth_averaged(&self.vert_tension_n_per_cm, &self.vert_util);
        let max_seam_tension = self
            .failure_kernel
            .max_seam_averaged(&self.stitch_tension_n_per_cm);

        let cloth_sf = if max_cloth_util > 1e-6 {
            (1.0 / max_cloth_util).min(99.9)
        } else {
            99.9
        };
        let seam_sf = if max_seam_tension > 1e-4 {
            (self.material.seam_break_strength_n_per_cm / max_seam_tension).min(99.9)
        } else {
            99.9
        };
        let overall_sf = cloth_sf.min(seam_sf);
        let peak_cloth_sf = if peak_nodal_cloth_util > 1e-6 {
            (1.0 / peak_nodal_cloth_util).min(99.9)
        } else {
            99.9
        };
        let peak_seam_sf = if peak_nodal_seam_tension > 1e-4 {
            (self.material.seam_break_strength_n_per_cm / peak_nodal_seam_tension).min(99.9)
        } else {
            99.9
        };
        let peak_nodal_sf = peak_cloth_sf.min(peak_seam_sf);
        let will_break = overall_sf < 1.0;
        let failure_mode = if will_break {
            if seam_sf <= cloth_sf {
                "Seam Rip".into()
            } else {
                "Cloth Tear".into()
            }
        } else if overall_sf < 1.5 {
            "Marginal".into()
        } else {
            "Safe".into()
        };

        let weights = self
            .bound_weights
            .iter()
            .map(|bw| {
                let pos_m = self.weight_centroid_3d(bw);
                let lift_cm = (pos_m[1] - bw.init_pos_m[1]) * 100.0;
                WeightTelemetry {
                    id: bw.id.clone(),
                    name: bw.name.clone(),
                    mass_kg: bw.mass_kg,
                    force_n: if bw.enabled { bw.mass_kg * 9.81 } else { 0.0 },
                    enabled: bw.enabled,
                    pos_m,
                    lift_cm,
                }
            })
            .collect();

        SimTelemetry {
            step_count: self.step_count,
            sim_time_s: self.sim_time_s,
            last_step_ms: self.last_step_ms,
            vertex_count: self.mesh.num_vertices,
            triangle_count: self.mesh.num_triangles,
            bend_angle_deg,
            max_cloth_strain_pct,
            max_cloth_tension_n_per_cm: max_cloth_tension,
            max_seam_tension_n_per_cm: max_seam_tension,
            peak_nodal_cloth_tension_n_per_cm: peak_nodal_cloth_tension,
            peak_nodal_seam_tension_n_per_cm: peak_nodal_seam_tension,
            peak_nodal_safety_factor: peak_nodal_sf,
            cloth_safety_factor: cloth_sf,
            seam_safety_factor: seam_sf,
            overall_safety_factor: overall_sf,
            will_break,
            failure_mode,
            volumes,
            weights,
            overlap_liters: self.cached_overlap_liters,
            contact_count: self.contacts.len(),
            floor_y: self.floor_y,
            press_plate_y: self.press_plate_y,
            effective_resolution_cm: self.mesh.effective_resolution_cm,
            was_resolution_clamped: self.mesh.was_resolution_clamped,
            backtrack_count: self.backtrack_count,
            last_step_backtracked: self.last_step_backtracked,
            intersection_count: self.last_health.intersection_count,
            stabilization_flags: self.stab_flags,
            convergence_residual: self.last_convergence_residual,
            effective_mass_ratio: self.effective_mass_ratio(),
            newton_ipc: self.newton_ipc_telemetry(),
        }
    }

    fn effective_mass_ratio(&self) -> f64 {
        let s = self.last_inv_mass_scale.max(1e-9);
        let (eff, real) = self
            .base_inv_mass
            .iter()
            .zip(&self.true_mass)
            .filter(|(im, _)| **im > 0.0)
            .fold((0.0, 0.0), |(e, r), (im, tm)| (e + 1.0 / (im * s), r + tm));
        if real > 0.0 { eff / real } else { 1.0 }
    }

    /// Measure both single-chamber self-overlap/inversion (via signed winding number W >= 2 or W < 0)
    /// and pairwise inter-chamber overlap (R3 / K3) in liters using analytical Z-ray intervals.
    pub fn compute_chamber_overlap_liters(&self) -> f64 {
        compute_chamber_overlap_liters_for_positions(&self.mesh, &self.positions)
    }
}

pub fn compute_chamber_overlap_liters_for_positions(mesh: &SimMesh, pos: &[f64]) -> f64 {
    let n_ch = mesh.chamber_surfaces.len();
    if n_ch == 0 {
        return 0.0;
    }

    struct TriProj {
        ax: f64,
        ay: f64,
        az: f64,
        bx: f64,
        by: f64,
        bz: f64,
        cx: f64,
        cy: f64,
        cz: f64,
        min_x: f64,
        max_x: f64,
        min_y: f64,
        max_y: f64,
    }
    let mut chamber_tris: Vec<Vec<TriProj>> = Vec::with_capacity(n_ch);
    let mut chamber_aabb: Vec<[f64; 6]> = Vec::with_capacity(n_ch);
    let mut chamber_sign: Vec<i32> = Vec::with_capacity(n_ch);

    for surf in &mesh.chamber_surfaces {
        let mut aabb = [
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ];
        let mut vol_m3 = 0.0;
        let mut tlist = Vec::with_capacity(surf.triangles.len() / 3);
        for tri in surf.triangles.as_chunks::<3>().0 {
            let (a, b, c) = (tri[0] * 3, tri[1] * 3, tri[2] * 3);
            let (ax, ay, az) = (pos[a], pos[a + 1], pos[a + 2]);
            let (bx, by, bz) = (pos[b], pos[b + 1], pos[b + 2]);
            let (cx, cy, cz) = (pos[c], pos[c + 1], pos[c + 2]);
            vol_m3 +=
                (ax * (by * cz - bz * cy) + ay * (bz * cx - bx * cz) + az * (bx * cy - by * cx))
                    / 6.0;
            let min_x = ax.min(bx).min(cx);
            let max_x = ax.max(bx).max(cx);
            let min_y = ay.min(by).min(cy);
            let max_y = ay.max(by).max(cy);
            let min_z = az.min(bz).min(cz);
            let max_z = az.max(bz).max(cz);
            aabb[0] = aabb[0].min(min_x);
            aabb[1] = aabb[1].max(max_x);
            aabb[2] = aabb[2].min(min_y);
            aabb[3] = aabb[3].max(max_y);
            aabb[4] = aabb[4].min(min_z);
            aabb[5] = aabb[5].max(max_z);
            tlist.push(TriProj {
                ax,
                ay,
                az,
                bx,
                by,
                bz,
                cx,
                cy,
                cz,
                min_x,
                max_x,
                min_y,
                max_y,
            });
        }
        chamber_tris.push(tlist);
        chamber_aabb.push(aabb);
        chamber_sign.push(if vol_m3 >= 0.0 { 1 } else { -1 });
    }

    let ray_z_signed_hits =
        |tris: &[TriProj], orient: i32, rx: f64, ry: f64, out: &mut Vec<(f64, i32)>| {
            out.clear();
            for t in tris {
                if rx < t.min_x || rx > t.max_x || ry < t.min_y || ry > t.max_y {
                    continue;
                }
                let e1x = t.bx - t.ax;
                let e1y = t.by - t.ay;
                let e2x = t.cx - t.ax;
                let e2y = t.cy - t.ay;
                let det = e1x * e2y - e1y * e2x;
                if det.abs() < 1e-14 {
                    continue;
                }
                let dx = rx - t.ax;
                let dy = ry - t.ay;
                let inv_det = 1.0 / det;
                let u = (dx * e2y - dy * e2x) * inv_det;
                if u < 0.0 || u > 1.0 {
                    continue;
                }
                let v = (e1x * dy - e1y * dx) * inv_det;
                if v < 0.0 || u + v > 1.0 {
                    continue;
                }
                let z = t.az + u * (t.bz - t.az) + v * (t.cz - t.az);
                // Outward-oriented chamber: entering in +z hits a face with nz < 0 (+1), exiting hits nz > 0 (-1).
                let delta = if det < 0.0 { orient } else { -orient };
                out.push((z, delta));
            }
            out.sort_by(|a, b| a.0.total_cmp(&b.0));
        };

    let mut total_m3 = 0.0;
    let grid_n = 14usize;
    let mut hits_a: Vec<(f64, i32)> = Vec::with_capacity(16);
    let mut hits_b: Vec<(f64, i32)> = Vec::with_capacity(16);

    // 1. Single-chamber signed-winding self-overlap (W >= 2) and local inversion (W < 0)
    for i in 0..n_ch {
        if chamber_tris[i].is_empty() {
            continue;
        }
        let a = chamber_aabb[i];
        let (min_x, max_x) = (a[0], a[1]);
        let (min_y, max_y) = (a[2], a[3]);
        let (min_z, max_z) = (a[4], a[5]);
        if max_x - min_x < 1e-5 || max_y - min_y < 1e-5 || max_z - min_z < 1e-5 {
            continue;
        }
        let dx = (max_x - min_x) / (grid_n as f64);
        let dy = (max_y - min_y) / (grid_n as f64);
        let cell_area = dx * dy;
        for ix in 0..grid_n {
            let rx = min_x + ((ix as f64) + 0.371) * dx;
            for iy in 0..grid_n {
                let ry = min_y + ((iy as f64) + 0.613) * dy;
                ray_z_signed_hits(&chamber_tris[i], chamber_sign[i], rx, ry, &mut hits_a);
                if hits_a.len() < 2 {
                    continue;
                }
                let final_w: i32 = hits_a.iter().map(|&(_, d)| d).sum();
                if final_w != 0 {
                    // Ray clipped an open seam slit — ignore to avoid false positives
                    continue;
                }
                let mut w = 0i32;
                let mut z_self = 0.0;
                for k in 0..(hits_a.len() - 1) {
                    w += hits_a[k].1;
                    let dz = hits_a[k + 1].0 - hits_a[k].0;
                    if dz > 0.0 {
                        if w >= 2 {
                            z_self += ((w - 1) as f64) * dz;
                        } else if w < 0 {
                            z_self += ((-w) as f64) * dz;
                        }
                    }
                }
                total_m3 += z_self * cell_area;
            }
        }
    }

    // 2. Pairwise inter-chamber overlap (R3 / K3)
    for i in 0..n_ch {
        if chamber_tris[i].is_empty() {
            continue;
        }
        for j in (i + 1)..n_ch {
            if chamber_tris[j].is_empty() {
                continue;
            }
            let a = chamber_aabb[i];
            let b = chamber_aabb[j];
            let min_x = a[0].max(b[0]);
            let max_x = a[1].min(b[1]);
            let min_y = a[2].max(b[2]);
            let max_y = a[3].min(b[3]);
            let min_z = a[4].max(b[4]);
            let max_z = a[5].min(b[5]);
            if max_x - min_x < 1e-5 || max_y - min_y < 1e-5 || max_z - min_z < 1e-5 {
                continue;
            }
            let dx = (max_x - min_x) / (grid_n as f64);
            let dy = (max_y - min_y) / (grid_n as f64);
            let cell_area = dx * dy;
            for ix in 0..grid_n {
                let rx = min_x + ((ix as f64) + 0.371) * dx;
                for iy in 0..grid_n {
                    let ry = min_y + ((iy as f64) + 0.613) * dy;
                    ray_z_signed_hits(&chamber_tris[i], chamber_sign[i], rx, ry, &mut hits_a);
                    if hits_a.len() < 2 {
                        continue;
                    }
                    ray_z_signed_hits(&chamber_tris[j], chamber_sign[j], rx, ry, &mut hits_b);
                    if hits_b.len() < 2 {
                        continue;
                    }
                    let mut z_overlap = 0.0;
                    for ia in (0..hits_a.len() - 1).step_by(2) {
                        let a0 = hits_a[ia].0;
                        let a1 = hits_a[ia + 1].0;
                        for ib in (0..hits_b.len() - 1).step_by(2) {
                            let lo = a0.max(hits_b[ib].0);
                            let hi = a1.min(hits_b[ib + 1].0);
                            if hi > lo {
                                z_overlap += hi - lo;
                            }
                        }
                    }
                    total_m3 += z_overlap * cell_area;
                }
            }
        }
    }
    total_m3 * 1000.0
}

fn compute_role_axis(mesh: &SimMesh, pos: &[f64], role: BendRole) -> [f64; 3] {
    let mut top_sum = [0.0; 3];
    let mut bot_sum = [0.0; 3];
    let mut top_cnt = 0usize;
    let mut bot_cnt = 0usize;
    for r in &mesh.piece_ranges {
        if r.bend_role != Some(role) {
            continue;
        }
        let mut min_v = f64::INFINITY;
        let mut max_v = f64::NEG_INFINITY;
        for i in r.vert_start..r.vert_end {
            let v = mesh.rest_uv[i * 2 + 1];
            min_v = min_v.min(v);
            max_v = max_v.max(v);
        }
        let span = (max_v - min_v).max(1e-5);
        for i in r.vert_start..r.vert_end {
            let v = mesh.rest_uv[i * 2 + 1];
            if v >= max_v - span * 0.25 {
                top_sum[0] += pos[i * 3];
                top_sum[1] += pos[i * 3 + 1];
                top_sum[2] += pos[i * 3 + 2];
                top_cnt += 1;
            } else if v <= min_v + span * 0.25 {
                bot_sum[0] += pos[i * 3];
                bot_sum[1] += pos[i * 3 + 1];
                bot_sum[2] += pos[i * 3 + 2];
                bot_cnt += 1;
            }
        }
    }
    if top_cnt == 0 || bot_cnt == 0 {
        return [0.0, 1.0, 0.0];
    }
    let dx = top_sum[0] / (top_cnt as f64) - bot_sum[0] / (bot_cnt as f64);
    let dy = top_sum[1] / (top_cnt as f64) - bot_sum[1] / (bot_cnt as f64);
    let dz = top_sum[2] / (top_cnt as f64) - bot_sum[2] / (bot_cnt as f64);
    let l = (dx * dx + dy * dy + dz * dz).sqrt();
    if l > 1e-9 {
        [dx / l, dy / l, dz / l]
    } else {
        [0.0, 1.0, 0.0]
    }
}

/// Isotropic-mode edge stiffness: project modulus × per-piece material ratio × length factor.
pub(crate) fn isotropic_edge_stiffness(
    mesh: &SimMesh,
    material: &FabricMaterial,
    table: &MaterialTable,
) -> Vec<f64> {
    let e_iso = crate::sim::materials::e_warp_of(material);
    mesh.cloth_edges
        .iter()
        .zip(&table.edge_scale)
        .map(|(ed, &sc)| {
            let area_factor = (mesh.avg_edge_length_m * 0.85) / ed.rest_len_m.max(1e-5);
            e_iso * sc * area_factor.clamp(0.35, 3.0)
        })
        .collect()
}

/// Per-material XPBD compliances (already divided by dt²) for one substep size.
pub(crate) struct MatSolve {
    inv_e_warp: f64,
    inv_e_weft: f64,
    inv_e_warp_comp: f64,
    inv_e_weft_comp: f64,
    inv_g_bias: f64,
    inv_g_lock: f64,
    sin_lock: f64,
    warp_crimp: f64,
    weft_crimp: f64,
    toe: f64,
}

impl MatSolve {
    fn new(m: &crate::sim::materials::MatParams, dt_sq: f64) -> Self {
        Self {
            inv_e_warp: 1.0 / (m.e_warp * dt_sq),
            inv_e_weft: 1.0 / (m.e_weft * dt_sq),
            inv_e_warp_comp: 1.0 / (m.e_warp * 0.015 * dt_sq),
            inv_e_weft_comp: 1.0 / (m.e_weft * 0.015 * dt_sq),
            inv_g_bias: 1.0 / (m.g_bias * dt_sq),
            inv_g_lock: 1.0 / (m.g_lock * dt_sq),
            sin_lock: m.sin_lock,
            warp_crimp: m.warp_crimp,
            weft_crimp: m.weft_crimp,
            toe: m.toe_ratio,
        }
    }

    /// Bilinear J-curve: toe modulus `toe·E` up to the crimp strain, then `E` with a rest offset
    /// so the force (λ) is continuous at the knee. Returns `(constraint, compliance)`.
    #[inline]
    fn branch(eps: f64, crimp: f64, toe: f64, inv_e: f64) -> (f64, f64) {
        if toe < 1.0 && eps < crimp {
            (eps, inv_e / toe)
        } else {
            (eps - crimp * (1.0 - toe), inv_e)
        }
    }

    #[inline]
    fn warp_branch(&self, eps: f64) -> (f64, f64) {
        Self::branch(eps, self.warp_crimp, self.toe, self.inv_e_warp)
    }

    #[inline]
    fn weft_branch(&self, eps: f64) -> (f64, f64) {
        Self::branch(eps, self.weft_crimp, self.toe, self.inv_e_weft)
    }
}
