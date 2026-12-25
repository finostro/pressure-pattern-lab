use std::collections::VecDeque;

use rayon::prelude::*;

use crate::model::types::FabricMaterial;
use crate::sim::materials::contact_thickness_m;
use crate::sim::mesher::{ClothEdge, SimMesh};

pub const HASH_BUCKETS: usize = 16_384;
pub const HASH_MASK: usize = HASH_BUCKETS - 1;
pub const OGC_GAMMA: f64 = 0.4;
/// Largest substep for OGC displacement clamping (>= 9 substeps at 60 Hz). Coarser substeps jitter
/// by more than the bounds, and truncating that jitter acts as a non-conservative force (drift).
pub const OGC_MAX_SUBSTEP_DT: f64 = 1.0 / 500.0;
pub const CONTACT_COMPLIANCE: f64 = 0.0;

#[inline]
pub fn hash_cell(ix: i32, iy: i32, iz: i32) -> usize {
    let h = (ix.wrapping_mul(73_856_093))
        ^ (iy.wrapping_mul(19_349_663))
        ^ (iz.wrapping_mul(83_492_791));
    (h as usize) & HASH_MASK
}

#[inline]
pub fn v3_sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
pub fn v3_add(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
pub fn v3_scale(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
pub fn v3_dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
pub fn v3_cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
pub fn v3_lerp(a: [f64; 3], b: [f64; 3], t: f64) -> [f64; 3] {
    [
        a[0] + (b[0] - a[0]) * t,
        a[1] + (b[1] - a[1]) * t,
        a[2] + (b[2] - a[2]) * t,
    ]
}

/// Enforcement separation `d` between two fabric mid-surfaces (`4·t` = `2·t` two-ply thickness +
/// `2·t` discrete facet-chord/weave-loft margin, clamped to `[0.5, 3.5] mm` and `0.35·avg_edge`).
#[inline]
pub fn enforcement_thickness_m(material: &FabricMaterial, avg_edge_m: f64) -> f64 {
    contact_thickness_m(material, avg_edge_m)
}

/// Broad/narrow contact capture radius `r_q = d + 2·max_expected_substep_disp` (distinct from `d`).
#[inline]
pub fn capture_radius_m(d_contact: f64, avg_edge_m: f64) -> f64 {
    let max_sub_disp = (avg_edge_m * 0.25).clamp(0.0018, 0.01);
    d_contact + 2.0 * max_sub_disp
}

#[inline]
pub fn contact_cell_size_m(d_contact: f64, r_query: f64, avg_edge_m: f64) -> f64 {
    (avg_edge_m * 1.6).max(r_query * 1.8).max(d_contact * 4.0)
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub fn closest_point_on_triangle(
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
pub fn closest_points_segments(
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
pub fn dist_sq_point_tri_2d(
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
pub fn dist_sq_seg_seg_2d(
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

/// Evaluates signed distance of vertex `p` against triangle `(a, b, c)` given persistent `side_sign` (`±1`).
/// Returns `(euclidean_dist, signed_sep, bary [u, vb, w], outward_normal_sn)`.
#[inline]
pub fn vt_signed_distance(
    p: [f64; 3],
    a: [f64; 3],
    b: [f64; 3],
    c: [f64; 3],
    side_sign: f64,
    d_target: f64,
) -> Option<(f64, f64, [f64; 3], [f64; 3])> {
    let n_raw = v3_cross(v3_sub(b, a), v3_sub(c, a));
    let n_len = v3_dot(n_raw, n_raw).sqrt();
    if n_len < 1e-12 {
        return None;
    }
    let n_s = v3_scale(n_raw, side_sign / n_len);
    let (qx, qy, qz, u, vb, w) = closest_point_on_triangle(
        p[0], p[1], p[2], a[0], a[1], a[2], b[0], b[1], b[2], c[0], c[1], c[2],
    );
    let r = [p[0] - qx, p[1] - qy, p[2] - qz];
    let dist_sq = v3_dot(r, r);
    let dist = dist_sq.sqrt();
    let plane_sep = v3_dot(r, n_s);

    if plane_sep >= 0.0 {
        let sn = if dist > 1e-12 {
            v3_scale(r, 1.0 / dist)
        } else {
            n_s
        };
        Some((dist, dist, [u, vb, w], sn))
    } else {
        let tan_sq = (dist_sq - plane_sep * plane_sep).max(0.0);
        let tan_lim = d_target * 1.5;
        if tan_sq <= tan_lim * tan_lim {
            Some((dist, plane_sep, [u, vb, w], n_s))
        } else {
            None
        }
    }
}

/// Evaluates signed distance between interior segments `[p0, p1]` and `[q0, q1]` anchored to `prev_sn`.
/// Returns `(euclidean_dist, signed_sep, s, r, outward_normal_sn)`.
#[inline]
pub fn ee_signed_distance(
    p0: [f64; 3],
    p1: [f64; 3],
    q0: [f64; 3],
    q1: [f64; 3],
    prev_sn: [f64; 3],
) -> Option<(f64, f64, f64, f64, [f64; 3])> {
    let (s, r, ca, cb) = closest_points_segments(p0, p1, q0, q1);
    if s <= 0.01 || s >= 0.99 || r <= 0.01 || r >= 0.99 {
        return None;
    }
    let diff = v3_sub(ca, cb);
    let dist_sq = v3_dot(diff, diff);
    let dist = dist_sq.sqrt();
    let has_prev = v3_dot(prev_sn, prev_sn) > 0.25;

    if dist > 1e-12 {
        let u_dir = v3_scale(diff, 1.0 / dist);
        if !has_prev || v3_dot(u_dir, prev_sn) >= 0.0 {
            Some((dist, dist, s, r, u_dir))
        } else {
            let m = v3_cross(v3_sub(p1, p0), v3_sub(q1, q0));
            let m_len = v3_dot(m, m).sqrt();
            let sn = if m_len > 1e-10 {
                let mh = v3_scale(m, 1.0 / m_len);
                if v3_dot(mh, prev_sn) >= 0.0 {
                    mh
                } else {
                    v3_scale(mh, -1.0)
                }
            } else {
                prev_sn
            };
            Some((dist, v3_dot(diff, sn), s, r, sn))
        }
    } else if has_prev {
        Some((0.0, 0.0, s, r, prev_sn))
    } else {
        None
    }
}

pub struct FlatSpatialHash {
    pub counts: Vec<u32>,
    pub starts: Vec<u32>,
    pub cursor: Vec<u32>,
    pub entries: Vec<u32>,
    pub item_cells: Vec<(i32, i32, i32, i32, i32, i32)>,
    pub touched_buckets: Vec<u16>,
}

impl FlatSpatialHash {
    pub fn new(n_items: usize) -> Self {
        Self {
            counts: vec![0; HASH_BUCKETS],
            starts: vec![0; HASH_BUCKETS],
            cursor: vec![0; HASH_BUCKETS],
            entries: Vec::with_capacity(n_items * 4),
            item_cells: vec![(0, 0, 0, 0, 0, 0); n_items],
            touched_buckets: Vec::with_capacity(2048),
        }
    }

    pub fn finish_build(&mut self, n_items: usize) {
        for &b in &self.touched_buckets {
            self.counts[b as usize] = 0;
        }
        self.touched_buckets.clear();

        let mut total_entries = 0usize;
        for &(ix0, ix1, iy0, iy1, iz0, iz1) in &self.item_cells[..n_items] {
            if ix0 > ix1 {
                continue;
            }
            for ix in ix0..=ix1 {
                for iy in iy0..=iy1 {
                    for iz in iz0..=iz1 {
                        let b = hash_cell(ix, iy, iz);
                        if self.counts[b] == 0 {
                            self.touched_buckets.push(b as u16);
                        }
                        self.counts[b] += 1;
                        total_entries += 1;
                    }
                }
            }
        }

        let mut acc = 0u32;
        for &bu in &self.touched_buckets {
            let b = bu as usize;
            self.starts[b] = acc;
            self.cursor[b] = acc;
            acc += self.counts[b];
        }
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

    pub fn build_swept_tris(
        &mut self,
        prev_pos: &[f64],
        pos: &[f64],
        tris: &[usize],
        aabb: &mut [f64],
        cell_size: f64,
        pad: f64,
    ) {
        let n_t = tris.len() / 3;
        if self.item_cells.len() < n_t {
            self.item_cells.resize(n_t, (0, 0, 0, 0, 0, 0));
        }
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

    pub fn build_tris(
        &mut self,
        pos: &[f64],
        tris: &[usize],
        aabb: &mut [f64],
        cell_size: f64,
        pad: f64,
    ) {
        self.build_swept_tris(pos, pos, tris, aabb, cell_size, pad);
    }

    pub fn build_swept_edges(
        &mut self,
        prev_pos: &[f64],
        pos: &[f64],
        edges: &[ClothEdge],
        aabb: &mut [f64],
        cell_size: f64,
        pad: f64,
    ) {
        let n_e = edges.len();
        if self.item_cells.len() < n_e {
            self.item_cells.resize(n_e, (0, 0, 0, 0, 0, 0));
        }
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

    pub fn build_edges(
        &mut self,
        pos: &[f64],
        edges: &[ClothEdge],
        aabb: &mut [f64],
        cell_size: f64,
        pad: f64,
    ) {
        self.build_swept_edges(pos, pos, edges, aabb, cell_size, pad);
    }

    #[inline]
    pub fn bucket(&self, ix: i32, iy: i32, iz: i32) -> &[u32] {
        let b = hash_cell(ix, iy, iz);
        let c = self.counts[b] as usize;
        if c == 0 {
            return &[];
        }
        let s = self.starts[b] as usize;
        &self.entries[s..s + c]
    }
}

pub fn count_mesh_intersections_with_hash(
    mesh: &SimMesh,
    pos: &[f64],
    tri_aabb: &[f64],
    spatial_hash: &FlatSpatialHash,
    cell: f64,
) -> usize {
    scan_mesh_intersections(mesh, pos, tri_aabb, spatial_hash, cell, false).0
}

/// Intersecting (cloth edge index, triangle index) pairs.
pub fn mesh_intersection_pairs_with_hash(
    mesh: &SimMesh,
    pos: &[f64],
    tri_aabb: &[f64],
    spatial_hash: &FlatSpatialHash,
    cell: f64,
) -> Vec<(usize, usize)> {
    scan_mesh_intersections(mesh, pos, tri_aabb, spatial_hash, cell, true).1
}

fn scan_mesh_intersections(
    mesh: &SimMesh,
    pos: &[f64],
    tri_aabb: &[f64],
    spatial_hash: &FlatSpatialHash,
    cell: f64,
    record: bool,
) -> (usize, Vec<(usize, usize)>) {
    let n_e = mesh.cloth_edges.len();
    let inv_cell = 1.0 / cell;
    let tris = &mesh.triangles;
    let wg = &mesh.weld_group;
    let counts = &spatial_hash.counts;
    let starts = &spatial_hash.starts;
    let entries = &spatial_hash.entries;
    let item_cells = &spatial_hash.item_cells;
    let edges = &mesh.cloth_edges;

    let check_edge = |(ei, ed): (usize, &ClothEdge)| -> (usize, Vec<(usize, usize)>) {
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
        let ix1 = ((emax_x * inv_cell).floor() as i32).min(ix0 + 5);
        let iy0 = (emin_y * inv_cell).floor() as i32;
        let iy1 = ((emax_y * inv_cell).floor() as i32).min(iy0 + 5);
        let iz0 = (emin_z * inv_cell).floor() as i32;
        let iz1 = ((emax_z * inv_cell).floor() as i32).min(iz0 + 5);

        let mut hits = 0usize;
        let mut pairs = Vec::new();

        for ix in ix0..=ix1 {
            for iy in iy0..=iy1 {
                for iz in iz0..=iz1 {
                    let b = hash_cell(ix, iy, iz);
                    let cnt = counts[b] as usize;
                    if cnt == 0 {
                        continue;
                    }
                    let s = starts[b] as usize;
                    for &tu in &entries[s..s + cnt] {
                        let t = tu as usize;
                        let (tx0, tx1, ty0, ty1, tz0, tz1) = item_cells[t];
                        if ix < tx0 || ix > tx1 || iy < ty0 || iy > ty1 || iz < tz0 || iz > tz1 {
                            continue;
                        }
                        if ix != ix0.max(tx0) || iy != iy0.max(ty0) || iz != iz0.max(tz0) {
                            continue;
                        }
                        let tb = t * 6;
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
                            if record {
                                pairs.push((ei, t));
                            }
                        }
                    }
                }
            }
        }
        (hits, pairs)
    };

    let merge = |mut a: (usize, Vec<(usize, usize)>), b: (usize, Vec<(usize, usize)>)| {
        a.0 += b.0;
        a.1.extend(b.1);
        a
    };
    if n_e >= 1536 {
        edges
            .par_iter()
            .enumerate()
            .map(check_edge)
            .reduce(|| (0, Vec::new()), merge)
    } else {
        edges
            .iter()
            .enumerate()
            .map(check_edge)
            .fold((0, Vec::new()), merge)
    }
}

#[derive(Clone)]
pub struct FlatU64Map<V: Copy> {
    keys: Vec<u64>,
    vals: Vec<V>,
    used: Vec<usize>,
    mask: usize,
    shift: u32,
}

impl<V: Copy + Default> Default for FlatU64Map<V> {
    fn default() -> Self {
        Self::with_capacity(1024)
    }
}

impl<V: Copy + Default> FlatU64Map<V> {
    pub fn with_capacity(min_cap: usize) -> Self {
        let cap = min_cap.next_power_of_two().max(64);
        let shift = 64 - cap.trailing_zeros();
        Self {
            keys: vec![u64::MAX; cap],
            vals: vec![V::default(); cap],
            used: Vec::with_capacity(cap / 2),
            mask: cap - 1,
            shift,
        }
    }

    #[inline]
    pub fn clear(&mut self) {
        for &idx in &self.used {
            self.keys[idx] = u64::MAX;
        }
        self.used.clear();
    }

    pub fn ensure_capacity_for(&mut self, expected_items: usize) {
        let needed = (expected_items.saturating_mul(4))
            .next_power_of_two()
            .max(1024);
        if needed > self.keys.len() {
            let shift = 64 - needed.trailing_zeros();
            self.keys.clear();
            self.keys.resize(needed, u64::MAX);
            self.vals.resize(needed, V::default());
            self.used.clear();
            self.mask = needed - 1;
            self.shift = shift;
        }
    }

    #[inline]
    pub fn get(&self, key: u64) -> Option<V> {
        let mut idx = ((key.wrapping_mul(0x9E37_79B9_7F4A_7C15)) >> self.shift) as usize;
        loop {
            let k = self.keys[idx];
            if k == key {
                return Some(self.vals[idx]);
            }
            if k == u64::MAX {
                return None;
            }
            idx = (idx + 1) & self.mask;
        }
    }

    #[inline]
    pub fn insert_unique(&mut self, key: u64, val: V) -> bool {
        let mut idx = ((key.wrapping_mul(0x9E37_79B9_7F4A_7C15)) >> self.shift) as usize;
        loop {
            let k = self.keys[idx];
            if k == u64::MAX {
                self.keys[idx] = key;
                self.vals[idx] = val;
                self.used.push(idx);
                return true;
            }
            if k == key {
                return false;
            }
            idx = (idx + 1) & self.mask;
        }
    }
}

/// Persistent `(vertex, triangle)` and `(edge_a, edge_b)` side memory retained while pairs remain within `r_q`.
#[derive(Clone, Default)]
pub struct ContactSideMemory {
    pub vt_sides: FlatU64Map<i8>,
    vt_next: FlatU64Map<i8>,
    pub ee_normals: FlatU64Map<[f32; 3]>,
    ee_next: FlatU64Map<[f32; 3]>,
}

impl ContactSideMemory {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn clear(&mut self) {
        self.vt_sides.clear();
        self.vt_next.clear();
        self.ee_normals.clear();
        self.ee_next.clear();
    }

    #[inline]
    pub fn vt_key(v: usize, tri: usize) -> u64 {
        ((v as u64) << 32) | (tri as u64)
    }

    #[inline]
    pub fn ee_key(ea: usize, eb: usize) -> u64 {
        ((ea as u64) << 32) | (eb as u64)
    }
}

#[derive(Clone, Copy)]
pub enum ContactKind {
    Vt {
        v: usize,
        tri: usize,
        side: i8,
    },
    Ee {
        ea: usize,
        eb: usize,
        prev_sn: [f32; 3],
    },
}

#[derive(Clone, Copy)]
pub struct ContactCandidate {
    pub kind: ContactKind,
    pub d_target: f64,
}

#[derive(Clone, Copy)]
pub struct ContactConstraint {
    pub v0: usize,
    pub v1: usize,
    pub v2: usize,
    pub v3: usize,
    pub w0: f64,
    pub w1: f64,
    pub w2: f64,
    pub w3: f64,
    pub snx: f64,
    pub sny: f64,
    pub snz: f64,
    pub d_target: f64,
    pub lambda_n: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OgcPartner {
    None,
    Vert(usize),
    Tri(usize),
    Edge(usize),
}

/// Asymmetric cylinder OGC per-vertex conservative displacement bounds + exact argmin partner.
/// Exact CPU parity with GPU `ogc_state` / `PASS 6C2`:
/// - `bv_neg`: tightest approaching bound along `-n0` (toward closest partner)
/// - `bv_pos`: separating bound along `+n0` (tightened only by opposite-side barriers, e.g. 3-sheet stacks)
/// - `bv_tan`: tangential bound perpendicular to `n0` (tightened only by oblique/perpendicular walls/creases)
/// - `b_outer`: broad-phase outer sphere radius `0.4 * r_query`
#[derive(Clone)]
pub struct OgcState {
    pub bv_neg: Vec<f64>,
    pub bv_pos: Vec<f64>,
    pub bv_tan: Vec<f64>,
    pub n0: Vec<[f64; 3]>,
    pub has_n0: Vec<bool>,
    pub partner: Vec<OgcPartner>,
    pub b_outer: f64,
}

impl OgcState {
    pub fn new(n_v: usize, init_b: f64) -> Self {
        let b = init_b.max(1e-5);
        Self {
            bv_neg: vec![b; n_v],
            bv_pos: vec![b; n_v],
            bv_tan: vec![b; n_v],
            n0: vec![[0.0, 1.0, 0.0]; n_v],
            has_n0: vec![false; n_v],
            partner: vec![OgcPartner::None; n_v],
            b_outer: b,
        }
    }

    pub fn reset(&mut self, init_b: f64) {
        let b = init_b.max(1e-5);
        self.b_outer = b;
        self.bv_neg.fill(b);
        self.bv_pos.fill(b);
        self.bv_tan.fill(b);
        self.has_n0.fill(false);
        self.partner.fill(OgcPartner::None);
    }

    pub fn copy_from(&mut self, other: &OgcState) {
        self.bv_neg.copy_from_slice(&other.bv_neg);
        self.bv_pos.copy_from_slice(&other.bv_pos);
        self.bv_tan.copy_from_slice(&other.bv_tan);
        self.n0.copy_from_slice(&other.n0);
        self.has_n0.copy_from_slice(&other.has_n0);
        self.partner.copy_from_slice(&other.partner);
        self.b_outer = other.b_outer;
    }

    /// `b` must come from the true distance: this only limits the approach to the closest
    /// partner, so a floor would let two nearly touching layers step past each other. The other
    /// directions keep a floor (`bound_dist`) so that squeezed fabric can still slide and part.
    #[inline]
    fn record_primary(&mut self, u: usize, b: f64, n_safe: [f64; 3], partner: OgcPartner) {
        if b < self.bv_neg[u] {
            self.bv_neg[u] = b;
            self.n0[u] = n_safe;
            self.has_n0[u] = true;
            self.partner[u] = partner;
        }
    }

    #[inline]
    fn record_non_cand(&mut self, u: usize, b: f64) {
        self.bv_pos[u] = self.bv_pos[u].min(b);
        self.bv_tan[u] = self.bv_tan[u].min(b);
    }

    #[inline]
    fn update_asym_bound(&mut self, u: usize, n_safe: [f64; 3], b_k: f64) {
        if !self.has_n0[u] {
            return;
        }
        let n0 = self.n0[u];
        let b0 = self.bv_neg[u];
        let c = v3_dot(n0, n_safe);
        let abs_c = c.abs();
        let sin_t = (1.0 - abs_c * abs_c).max(0.0).sqrt();
        if c < -0.25 {
            let denom = abs_c + sin_t;
            let b_pos_k = (b_k / denom).max(std::f64::consts::FRAC_1_SQRT_2 * b0);
            self.bv_pos[u] = self.bv_pos[u].min(b_pos_k);
            if abs_c <= 0.94 {
                self.bv_tan[u] = self.bv_tan[u].min(b_pos_k);
            }
        } else if c < -0.05 {
            let b_pos_k = ((0.25 * b_k) / (-c)).max(b0);
            let b_tan_k =
                ((0.75 * b_k) / sin_t.max(1e-3)).max(std::f64::consts::FRAC_1_SQRT_2 * b0);
            self.bv_pos[u] = self.bv_pos[u].min(b_pos_k);
            self.bv_tan[u] = self.bv_tan[u].min(b_tan_k);
        } else if abs_c <= 0.94 {
            let b_tan_k = ((b_k - b0 * c.max(0.0)) / sin_t.max(1e-3))
                .max(std::f64::consts::FRAC_1_SQRT_2 * b0);
            self.bv_tan[u] = self.bv_tan[u].min(b_tan_k);
        }
    }
}

struct RawVtCand {
    v: usize,
    tri: usize,
    side: i8,
    eff_d: f64,
    dist: f64,
    bound_dist: f64,
    n_safe: [f64; 3],
    /// Set when `v` is about to slip over this edge of a triangle it is connected to.
    /// Gives a movement bound only, never a contact force.
    slip_edge: Option<(usize, usize)>,
}

struct RawEeCand {
    ea: usize,
    eb: usize,
    sn: [f32; 3],
    has_sn: bool,
    eff_d: f64,
    dist: f64,
    bound_dist: f64,
    n_safe: [f64; 3],
}

/// Broad + narrow proximity detection within `r_query`, updating persistent side memory,
/// candidate pairs, and asymmetric cylinder OGC per-vertex conservative displacement bounds.
#[allow(clippy::too_many_arguments)]
pub fn detect_candidates_and_ogc_bounds(
    mesh: &SimMesh,
    pos: &[f64],
    d_contact: f64,
    r_query: f64,
    cell_size: f64,
    tri_aabb: &mut [f64],
    tri_hash: &mut FlatSpatialHash,
    edge_aabb: &mut [f64],
    edge_hash: &mut FlatSpatialHash,
    side_mem: &mut ContactSideMemory,
    candidates: &mut Vec<ContactCandidate>,
    ogc_state: &mut OgcState,
    use_ogc: bool,
) {
    let n_v = mesh.num_vertices;
    let n_t = mesh.num_triangles;
    let n_e = mesh.cloth_edges.len();
    candidates.clear();
    ogc_state.reset(OGC_GAMMA * r_query);
    if n_v == 0 || n_t == 0 {
        side_mem.clear();
        return;
    }

    let half_rq = r_query * 0.5;
    tri_hash.build_tris(pos, &mesh.triangles, tri_aabb, cell_size, half_rq);
    edge_hash.build_edges(pos, &mesh.cloth_edges, edge_aabb, cell_size, half_rq);

    let inv_cell = 1.0 / cell_size;
    let r_q_sq = r_query * r_query;
    let tan_init_sq = (d_contact * 1.5).powi(2);
    let tan_keep_sq = (d_contact * 3.0).max(r_query * 0.55).powi(2);
    let rest_uv = &mesh.rest_uv;
    let tris = &mesh.triangles;
    let weld = &mesh.weld_group;
    let excl_off = &mesh.contact_excl_offsets;
    let excl_grp = &mesh.contact_excl_groups;
    let v_piece = &mesh.vert_piece_idx;
    let t_piece = &mesh.tri_piece_idx;
    let prev_vt = &side_mem.vt_sides;
    let t_cells = &tri_hash.item_cells;

    let vt_cands: Vec<RawVtCand> = (0..n_v)
        .into_par_iter()
        .with_min_len(64)
        .fold(Vec::new, |mut local, v| {
            let v3 = v * 3;
            let p = [pos[v3], pos[v3 + 1], pos[v3 + 2]];
            if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
                return local;
            }
            let qmin_x = p[0] - half_rq;
            let qmax_x = p[0] + half_rq;
            let qmin_y = p[1] - half_rq;
            let qmax_y = p[1] + half_rq;
            let qmin_z = p[2] - half_rq;
            let qmax_z = p[2] + half_rq;
            let qx0 = (qmin_x * inv_cell).floor() as i32;
            let qx1 = ((qmax_x * inv_cell).floor() as i32).min(qx0 + 5);
            let qy0 = (qmin_y * inv_cell).floor() as i32;
            let qy1 = ((qmax_y * inv_cell).floor() as i32).min(qy0 + 5);
            let qz0 = (qmin_z * inv_cell).floor() as i32;
            let qz1 = ((qmax_z * inv_cell).floor() as i32).min(qz0 + 5);

            let vg = weld[v];
            let excl = &excl_grp[excl_off[v]..excl_off[v + 1]];
            let vp = v_piece[v];
            let vu = rest_uv[v * 2];
            let vv = rest_uv[v * 2 + 1];

            for ix in qx0..=qx1 {
                for iy in qy0..=qy1 {
                    for iz in qz0..=qz1 {
                        let bucket = tri_hash.bucket(ix, iy, iz);
                        for &tu in bucket {
                            let t = tu as usize;
                            let (tx0, tx1, ty0, ty1, tz0, tz1) = t_cells[t];
                            if ix < tx0 || ix > tx1 || iy < ty0 || iy > ty1 || iz < tz0 || iz > tz1
                            {
                                continue;
                            }
                            if ix != qx0.max(tx0) || iy != qy0.max(ty0) || iz != qz0.max(tz0) {
                                continue;
                            }
                            let t6 = t * 6;
                            if qmax_x < tri_aabb[t6]
                                || qmin_x > tri_aabb[t6 + 1]
                                || qmax_y < tri_aabb[t6 + 2]
                                || qmin_y > tri_aabb[t6 + 3]
                                || qmax_z < tri_aabb[t6 + 4]
                                || qmin_z > tri_aabb[t6 + 5]
                            {
                                continue;
                            }
                            let ia = tris[t * 3];
                            let ib = tris[t * 3 + 1];
                            let ic = tris[t * 3 + 2];
                            let wga = weld[ia];
                            let wgb = weld[ib];
                            let wgc = weld[ic];
                            let own = [wga == vg, wgb == vg, wgc == vg];
                            if own != [false; 3] {
                                // The vertex's own triangle is never a contact, but one squashed
                                // nearly flat lets the vertex slide over the opposite edge and
                                // out through the fabric beyond, so bound that approach.
                                let (e0, e1) = match own {
                                    [true, false, false] => (ib, ic),
                                    [false, true, false] => (ic, ia),
                                    [false, false, true] => (ia, ib),
                                    _ => continue,
                                };
                                let q0 = [pos[e0 * 3], pos[e0 * 3 + 1], pos[e0 * 3 + 2]];
                                let q1 = [pos[e1 * 3], pos[e1 * 3 + 1], pos[e1 * 3 + 2]];
                                let e = v3_sub(q1, q0);
                                let s = v3_dot(v3_sub(p, q0), e) / v3_dot(e, e).max(1e-24);
                                let r = v3_sub(p, v3_lerp(q0, q1, s));
                                let dist = v3_dot(r, r).sqrt();
                                if s > 0.0 && s < 1.0 && dist > 1e-7 && dist < r_query {
                                    local.push(RawVtCand {
                                        v,
                                        tri: t,
                                        side: 0,
                                        eff_d: 0.0,
                                        dist,
                                        bound_dist: dist,
                                        n_safe: v3_scale(r, 1.0 / dist),
                                        slip_edge: Some((e0, e1)),
                                    });
                                }
                                continue;
                            }
                            let tp = t_piece[t];

                            let (a3, b3, c3) = (ia * 3, ib * 3, ic * 3);
                            let a = [pos[a3], pos[a3 + 1], pos[a3 + 2]];
                            let b = [pos[b3], pos[b3 + 1], pos[b3 + 2]];
                            let c = [pos[c3], pos[c3 + 1], pos[c3 + 2]];
                            let (qx, qy, qz, bu, bvb, bw) = closest_point_on_triangle(
                                p[0], p[1], p[2], a[0], a[1], a[2], b[0], b[1], b[2], c[0], c[1],
                                c[2],
                            );
                            let r = [p[0] - qx, p[1] - qy, p[2] - qz];
                            let dist_sq = v3_dot(r, r);
                            if dist_sq >= r_q_sq {
                                continue;
                            }

                            let mut eff_d = d_contact;
                            if vp == tp {
                                let thresh = d_contact * 3.0;
                                let (ua, va) = (rest_uv[ia * 2], rest_uv[ia * 2 + 1]);
                                let (ub, vb_uv) = (rest_uv[ib * 2], rest_uv[ib * 2 + 1]);
                                let (uc, vc) = (rest_uv[ic * 2], rest_uv[ic * 2 + 1]);
                                let u_min = ua.min(ub).min(uc) - thresh;
                                let u_max = ua.max(ub).max(uc) + thresh;
                                let v_min = va.min(vb_uv).min(vc) - thresh;
                                let v_max = va.max(vb_uv).max(vc) + thresh;
                                if vu >= u_min && vu <= u_max && vv >= v_min && vv <= v_max {
                                    let rd2 =
                                        dist_sq_point_tri_2d(vu, vv, ua, va, ub, vb_uv, uc, vc);
                                    let min_rd = d_contact * 1.25;
                                    if rd2 <= min_rd * min_rd {
                                        continue;
                                    }
                                    if rd2 < thresh * thresh {
                                        let t_r = (rd2.sqrt() - min_rd) / (thresh - min_rd);
                                        eff_d = (d_contact * t_r).max(1e-4);
                                    }
                                }
                            }

                            let a_in_excl = excl.binary_search(&wga).is_ok();
                            let b_in_excl = excl.binary_search(&wgb).is_ok();
                            let c_in_excl = excl.binary_search(&wgc).is_ok();
                            let is_hinge = a_in_excl || b_in_excl || c_in_excl;
                            if is_hinge {
                                if (bu <= 1e-4 || a_in_excl)
                                    && (bvb <= 1e-4 || b_in_excl)
                                    && (bw <= 1e-4 || c_in_excl)
                                {
                                    // Not a contact, but the same slip as `own` above can happen
                                    // across an edge whose two ends both neighbour the vertex.
                                    let edge = match [bu > 1e-4, bvb > 1e-4, bw > 1e-4] {
                                        [true, true, false] => Some((ia, ib)),
                                        [false, true, true] => Some((ib, ic)),
                                        [true, false, true] => Some((ic, ia)),
                                        _ => None,
                                    };
                                    let dist = dist_sq.sqrt();
                                    if edge.is_some() && dist > 1e-7 {
                                        local.push(RawVtCand {
                                            v,
                                            tri: t,
                                            side: 0,
                                            eff_d: 0.0,
                                            dist,
                                            bound_dist: dist,
                                            n_safe: v3_scale(r, 1.0 / dist),
                                            slip_edge: edge,
                                        });
                                    }
                                    continue;
                                }
                                let mut hd_sq = f64::INFINITY;
                                if a_in_excl {
                                    let d = v3_sub(p, a);
                                    hd_sq = hd_sq.min(v3_dot(d, d));
                                }
                                if b_in_excl {
                                    let d = v3_sub(p, b);
                                    hd_sq = hd_sq.min(v3_dot(d, d));
                                }
                                if c_in_excl {
                                    let d = v3_sub(p, c);
                                    hd_sq = hd_sq.min(v3_dot(d, d));
                                }
                                let hd = hd_sq.sqrt();
                                if hd < eff_d * 2.0 {
                                    eff_d = eff_d.min((hd * 0.45).max(2e-4));
                                }
                            }

                            let n_raw = v3_cross(v3_sub(b, a), v3_sub(c, a));
                            let n_len_sq = v3_dot(n_raw, n_raw);
                            if n_len_sq < 1e-24 {
                                continue;
                            }
                            let n_unit = v3_scale(n_raw, 1.0 / n_len_sq.sqrt());
                            let plane_sep = v3_dot(r, n_unit);
                            let tan_sq = (dist_sq - plane_sep * plane_sep).max(0.0);

                            let key = ContactSideMemory::vt_key(v, t);
                            // Under OGC bounds a vertex cannot pass through a face between
                            // detections, so a remembered side that disagrees with the current
                            // plane side means the vertex wrapped around the triangle's boundary.
                            let side = if let Some(s) = prev_vt.get(key) {
                                if tan_sq > tan_keep_sq {
                                    0
                                } else if use_ogc && (s > 0) != (plane_sep >= 0.0) {
                                    if tan_sq <= tan_init_sq {
                                        if plane_sep >= 0.0 { 1 } else { -1 }
                                    } else {
                                        0
                                    }
                                } else {
                                    s
                                }
                            } else if tan_sq <= tan_init_sq {
                                if plane_sep >= 0.0 { 1 } else { -1 }
                            } else {
                                0
                            };

                            let dist = dist_sq.sqrt();
                            let bound_dist = dist.max(d_contact * 0.25);
                            let r_dir = if dist > 1e-7 {
                                v3_scale(r, 1.0 / dist)
                            } else if plane_sep >= 0.0 {
                                n_unit
                            } else {
                                v3_scale(n_unit, -1.0)
                            };
                            let rn_dot = v3_dot(r_dir, n_unit);
                            let n_safe = if rn_dot.abs() > 0.90 {
                                if rn_dot >= 0.0 {
                                    n_unit
                                } else {
                                    v3_scale(n_unit, -1.0)
                                }
                            } else {
                                r_dir
                            };
                            local.push(RawVtCand {
                                v,
                                tri: t,
                                side,
                                eff_d,
                                dist,
                                bound_dist,
                                n_safe,
                                slip_edge: None,
                            });
                        }
                    }
                }
            }
            local
        })
        .reduce(Vec::new, |mut a, b| {
            a.extend(b);
            a
        });

    let edges = &mesh.cloth_edges;
    let prev_ee = &side_mem.ee_normals;
    let e_cells = &edge_hash.item_cells;
    let ee_cands: Vec<RawEeCand> = (0..n_e)
        .into_par_iter()
        .with_min_len(64)
        .fold(Vec::new, |mut local, ea| {
            let ed_a = &edges[ea];
            let (a0i, a1i) = (ed_a.v0, ed_a.v1);
            let (wga0, wga1) = (weld[a0i], weld[a1i]);
            let (qx0, qx1, qy0, qy1, qz0, qz1) = e_cells[ea];
            if qx0 > qx1 {
                return local;
            }
            let ea6 = ea * 6;
            let (qmin_x, qmax_x) = (edge_aabb[ea6], edge_aabb[ea6 + 1]);
            let (qmin_y, qmax_y) = (edge_aabb[ea6 + 2], edge_aabb[ea6 + 3]);
            let (qmin_z, qmax_z) = (edge_aabb[ea6 + 4], edge_aabb[ea6 + 5]);

            let (a0_3, a1_3) = (a0i * 3, a1i * 3);
            let p0 = [pos[a0_3], pos[a0_3 + 1], pos[a0_3 + 2]];
            let p1 = [pos[a1_3], pos[a1_3 + 1], pos[a1_3 + 2]];
            let pa_idx = ed_a.piece_idx;
            let ex0 = &excl_grp[excl_off[a0i]..excl_off[a0i + 1]];
            let ex1 = &excl_grp[excl_off[a1i]..excl_off[a1i + 1]];

            for ix in qx0..=qx1 {
                for iy in qy0..=qy1 {
                    for iz in qz0..=qz1 {
                        let bucket = edge_hash.bucket(ix, iy, iz);
                        for &ebu in bucket {
                            let eb = ebu as usize;
                            if eb <= ea {
                                continue;
                            }
                            let (bx0, bx1, by0, by1, bz0, bz1) = e_cells[eb];
                            if ix < bx0 || ix > bx1 || iy < by0 || iy > by1 || iz < bz0 || iz > bz1
                            {
                                continue;
                            }
                            if ix != qx0.max(bx0) || iy != qy0.max(by0) || iz != qz0.max(bz0) {
                                continue;
                            }
                            let eb6 = eb * 6;
                            if qmax_x < edge_aabb[eb6]
                                || qmin_x > edge_aabb[eb6 + 1]
                                || qmax_y < edge_aabb[eb6 + 2]
                                || qmin_y > edge_aabb[eb6 + 3]
                                || qmax_z < edge_aabb[eb6 + 4]
                                || qmin_z > edge_aabb[eb6 + 5]
                            {
                                continue;
                            }
                            let ed_b = &edges[eb];
                            let (b0i, b1i) = (ed_b.v0, ed_b.v1);
                            let (wgb0, wgb1) = (weld[b0i], weld[b1i]);
                            if wga0 == wgb0 || wga0 == wgb1 || wga1 == wgb0 || wga1 == wgb1 {
                                continue;
                            }

                            let (b0_3, b1_3) = (b0i * 3, b1i * 3);
                            let q0 = [pos[b0_3], pos[b0_3 + 1], pos[b0_3 + 2]];
                            let q1 = [pos[b1_3], pos[b1_3 + 1], pos[b1_3 + 2]];
                            let (s, r, ca, cb) = closest_points_segments(p0, p1, q0, q1);
                            if s <= 0.01 || s >= 0.99 || r <= 0.01 || r >= 0.99 {
                                continue;
                            }
                            let diff = v3_sub(ca, cb);
                            let dist_sq = v3_dot(diff, diff);
                            if dist_sq >= r_q_sq {
                                continue;
                            }

                            let mut eff_d = d_contact;
                            if pa_idx == ed_b.piece_idx {
                                let thresh = d_contact * 3.0;
                                let (ua0, va0) = (rest_uv[a0i * 2], rest_uv[a0i * 2 + 1]);
                                let (ua1, va1) = (rest_uv[a1i * 2], rest_uv[a1i * 2 + 1]);
                                let (ub0, vb0) = (rest_uv[b0i * 2], rest_uv[b0i * 2 + 1]);
                                let (ub1, vb1) = (rest_uv[b1i * 2], rest_uv[b1i * 2 + 1]);
                                if ua0.max(ua1) + thresh >= ub0.min(ub1)
                                    && ua0.min(ua1) - thresh <= ub0.max(ub1)
                                    && va0.max(va1) + thresh >= vb0.min(vb1)
                                    && va0.min(va1) - thresh <= vb0.max(vb1)
                                {
                                    let rd2 =
                                        dist_sq_seg_seg_2d(ua0, va0, ua1, va1, ub0, vb0, ub1, vb1);
                                    let min_rd = d_contact * 1.25;
                                    if rd2 <= min_rd * min_rd {
                                        continue;
                                    }
                                    if rd2 < thresh * thresh {
                                        let t = (rd2.sqrt() - min_rd) / (thresh - min_rd);
                                        eff_d = (d_contact * t).max(1e-4);
                                    }
                                }
                            }

                            let a0_b0 = ex0.binary_search(&wgb0).is_ok();
                            let a0_b1 = ex0.binary_search(&wgb1).is_ok();
                            let a1_b0 = ex1.binary_search(&wgb0).is_ok();
                            let a1_b1 = ex1.binary_search(&wgb1).is_ok();
                            let a0_excl = a0_b0 || a0_b1;
                            let a1_excl = a1_b0 || a1_b1;
                            let b0_excl = a0_b0 || a1_b0;
                            let b1_excl = a0_b1 || a1_b1;
                            let is_hinge = a0_excl || a1_excl;
                            if is_hinge {
                                let mut hd_sq = f64::INFINITY;
                                if a0_excl {
                                    let d = v3_sub(ca, p0);
                                    hd_sq = hd_sq.min(v3_dot(d, d));
                                }
                                if a1_excl {
                                    let d = v3_sub(ca, p1);
                                    hd_sq = hd_sq.min(v3_dot(d, d));
                                }
                                if b0_excl {
                                    let d = v3_sub(cb, q0);
                                    hd_sq = hd_sq.min(v3_dot(d, d));
                                }
                                if b1_excl {
                                    let d = v3_sub(cb, q1);
                                    hd_sq = hd_sq.min(v3_dot(d, d));
                                }
                                let hd = hd_sq.sqrt();
                                if hd < eff_d * 2.0 {
                                    eff_d = eff_d.min((hd * 0.45).max(2e-4));
                                }
                            }

                            let key = ContactSideMemory::ee_key(ea, eb);
                            let prev_opt = prev_ee.get(key);
                            let cand_reach = eff_d * 5.2;
                            let (dist, sn, has_sn) =
                                if prev_opt.is_none() && dist_sq > cand_reach * cand_reach {
                                    (dist_sq.sqrt(), [0.0_f32; 3], false)
                                } else {
                                    let prev_sn = prev_opt
                                        .map(|n| [n[0] as f64, n[1] as f64, n[2] as f64])
                                        .unwrap_or([0.0; 3]);
                                    let Some((d, _, _, _, sn64)) =
                                        ee_signed_distance(p0, p1, q0, q1, prev_sn)
                                    else {
                                        continue;
                                    };
                                    (d, [sn64[0] as f32, sn64[1] as f32, sn64[2] as f32], true)
                                };

                            let bound_dist = dist.max(d_contact * 0.25);
                            let diff_len = dist_sq.sqrt();
                            let n_safe = if diff_len > 1e-7 {
                                v3_scale(diff, 1.0 / diff_len)
                            } else if has_sn {
                                [sn[0] as f64, sn[1] as f64, sn[2] as f64]
                            } else {
                                [0.0, 1.0, 0.0]
                            };
                            local.push(RawEeCand {
                                ea,
                                eb,
                                sn,
                                has_sn,
                                eff_d,
                                dist,
                                bound_dist,
                                n_safe,
                            });
                        }
                    }
                }
            }
            local
        })
        .reduce(Vec::new, |mut a, b| {
            a.extend(b);
            a
        });

    side_mem.vt_next.clear();
    side_mem.vt_next.ensure_capacity_for(vt_cands.len());
    side_mem.ee_next.clear();
    side_mem.ee_next.ensure_capacity_for(ee_cands.len());

    for c in &vt_cands {
        let b = (OGC_GAMMA * c.dist).max(1e-5);
        let b_nc = (OGC_GAMMA * c.bound_dist).max(1e-5);
        let ia = tris[c.tri * 3];
        let ib = tris[c.tri * 3 + 1];
        let ic = tris[c.tri * 3 + 2];
        let n_t = v3_scale(c.n_safe, -1.0);
        if let Some((e0, e1)) = c.slip_edge {
            // `c.v` may belong to the triangle, so name the edge's end as the reaction partner.
            ogc_state.record_primary(c.v, b, c.n_safe, OgcPartner::Vert(e0));
            ogc_state.record_primary(e0, b, n_t, OgcPartner::Vert(c.v));
            ogc_state.record_primary(e1, b, n_t, OgcPartner::Vert(c.v));
            continue;
        }
        ogc_state.record_primary(c.v, b, c.n_safe, OgcPartner::Tri(c.tri));
        ogc_state.record_primary(ia, b, n_t, OgcPartner::Vert(c.v));
        ogc_state.record_primary(ib, b, n_t, OgcPartner::Vert(c.v));
        ogc_state.record_primary(ic, b, n_t, OgcPartner::Vert(c.v));
        if c.side == 0 {
            ogc_state.record_non_cand(c.v, b_nc);
            ogc_state.record_non_cand(ia, b_nc);
            ogc_state.record_non_cand(ib, b_nc);
            ogc_state.record_non_cand(ic, b_nc);
            continue;
        }
        let key = ContactSideMemory::vt_key(c.v, c.tri);
        if !side_mem.vt_next.insert_unique(key, c.side) {
            continue;
        }
        if c.dist <= c.eff_d * 5.2 {
            candidates.push(ContactCandidate {
                kind: ContactKind::Vt {
                    v: c.v,
                    tri: c.tri,
                    side: c.side,
                },
                d_target: c.eff_d,
            });
        } else {
            ogc_state.record_non_cand(c.v, b_nc);
            ogc_state.record_non_cand(ia, b_nc);
            ogc_state.record_non_cand(ib, b_nc);
            ogc_state.record_non_cand(ic, b_nc);
        }
    }

    for c in &ee_cands {
        let b_nc = (OGC_GAMMA * c.bound_dist).max(1e-5);
        // `dist` is signed: an already crossed pair keeps the floor so it can move back out.
        let b = if c.dist > 0.0 {
            (OGC_GAMMA * c.dist).max(1e-5)
        } else {
            b_nc
        };
        let ed_a = &edges[c.ea];
        let ed_b = &edges[c.eb];
        let n_b = v3_scale(c.n_safe, -1.0);
        ogc_state.record_primary(ed_a.v0, b, c.n_safe, OgcPartner::Edge(c.eb));
        ogc_state.record_primary(ed_a.v1, b, c.n_safe, OgcPartner::Edge(c.eb));
        ogc_state.record_primary(ed_b.v0, b, n_b, OgcPartner::Edge(c.ea));
        ogc_state.record_primary(ed_b.v1, b, n_b, OgcPartner::Edge(c.ea));
        if !c.has_sn {
            ogc_state.record_non_cand(ed_a.v0, b_nc);
            ogc_state.record_non_cand(ed_a.v1, b_nc);
            ogc_state.record_non_cand(ed_b.v0, b_nc);
            ogc_state.record_non_cand(ed_b.v1, b_nc);
            continue;
        }
        let key = ContactSideMemory::ee_key(c.ea, c.eb);
        if !side_mem.ee_next.insert_unique(key, c.sn) {
            continue;
        }
        if c.dist <= c.eff_d * 5.2 {
            candidates.push(ContactCandidate {
                kind: ContactKind::Ee {
                    ea: c.ea,
                    eb: c.eb,
                    prev_sn: c.sn,
                },
                d_target: c.eff_d,
            });
        } else {
            ogc_state.record_non_cand(ed_a.v0, b_nc);
            ogc_state.record_non_cand(ed_a.v1, b_nc);
            ogc_state.record_non_cand(ed_b.v0, b_nc);
            ogc_state.record_non_cand(ed_b.v1, b_nc);
        }
    }

    if use_ogc {
        for c in &vt_cands {
            let b_k = (OGC_GAMMA * c.bound_dist).max(1e-5);
            if let Some((e0, e1)) = c.slip_edge {
                let n_e = v3_scale(c.n_safe, -1.0);
                ogc_state.update_asym_bound(c.v, c.n_safe, b_k);
                ogc_state.update_asym_bound(e0, n_e, b_k);
                ogc_state.update_asym_bound(e1, n_e, b_k);
                continue;
            }
            if c.side == 0 || c.dist > c.eff_d * 5.2 {
                continue;
            }
            let ia = tris[c.tri * 3];
            let ib = tris[c.tri * 3 + 1];
            let ic = tris[c.tri * 3 + 2];
            let n_t = v3_scale(c.n_safe, -1.0);
            ogc_state.update_asym_bound(c.v, c.n_safe, b_k);
            ogc_state.update_asym_bound(ia, n_t, b_k);
            ogc_state.update_asym_bound(ib, n_t, b_k);
            ogc_state.update_asym_bound(ic, n_t, b_k);
        }
        for c in &ee_cands {
            if !c.has_sn || c.dist > c.eff_d * 5.2 {
                continue;
            }
            let b_k = (OGC_GAMMA * c.bound_dist).max(1e-5);
            let ed_a = &edges[c.ea];
            let ed_b = &edges[c.eb];
            let n_b = v3_scale(c.n_safe, -1.0);
            ogc_state.update_asym_bound(ed_a.v0, c.n_safe, b_k);
            ogc_state.update_asym_bound(ed_a.v1, c.n_safe, b_k);
            ogc_state.update_asym_bound(ed_b.v0, n_b, b_k);
            ogc_state.update_asym_bound(ed_b.v1, n_b, b_k);
        }
    }

    std::mem::swap(&mut side_mem.vt_sides, &mut side_mem.vt_next);
    std::mem::swap(&mut side_mem.ee_normals, &mut side_mem.ee_next);
}

/// Evaluates live linearized normals and barycentric weights for the kept candidate list at the
/// start of a substep and resets `lambda_n = 0.0`.
pub fn refresh_substep_constraints(
    mesh: &SimMesh,
    pos: &[f64],
    r_query: f64,
    candidates: &[ContactCandidate],
    constraints: &mut Vec<ContactConstraint>,
) {
    constraints.clear();
    if candidates.is_empty() {
        return;
    }
    let tris = &mesh.triangles;
    let edges = &mesh.cloth_edges;
    let r_keep = r_query * 1.5;

    for cand in candidates {
        match cand.kind {
            ContactKind::Vt { v, tri, side } => {
                let ia = tris[tri * 3];
                let ib = tris[tri * 3 + 1];
                let ic = tris[tri * 3 + 2];
                let (v3, a3, b3, c3) = (v * 3, ia * 3, ib * 3, ic * 3);
                let p = [pos[v3], pos[v3 + 1], pos[v3 + 2]];
                let a = [pos[a3], pos[a3 + 1], pos[a3 + 2]];
                let b = [pos[b3], pos[b3 + 1], pos[b3 + 2]];
                let c = [pos[c3], pos[c3 + 1], pos[c3 + 2]];
                let Some((dist, _signed_sep, bary, sn)) =
                    vt_signed_distance(p, a, b, c, side as f64, cand.d_target)
                else {
                    continue;
                };
                if dist > r_keep {
                    continue;
                }
                constraints.push(ContactConstraint {
                    v0: v,
                    v1: ia,
                    v2: ib,
                    v3: ic,
                    w0: 1.0,
                    w1: -bary[0],
                    w2: -bary[1],
                    w3: -bary[2],
                    snx: sn[0],
                    sny: sn[1],
                    snz: sn[2],
                    d_target: cand.d_target,
                    lambda_n: 0.0,
                });
            }
            ContactKind::Ee { ea, eb, prev_sn } => {
                let ed_a = &edges[ea];
                let ed_b = &edges[eb];
                let (a0, a1, b0, b1) = (ed_a.v0, ed_a.v1, ed_b.v0, ed_b.v1);
                let (a0_3, a1_3, b0_3, b1_3) = (a0 * 3, a1 * 3, b0 * 3, b1 * 3);
                let p0 = [pos[a0_3], pos[a0_3 + 1], pos[a0_3 + 2]];
                let p1 = [pos[a1_3], pos[a1_3 + 1], pos[a1_3 + 2]];
                let q0 = [pos[b0_3], pos[b0_3 + 1], pos[b0_3 + 2]];
                let q1 = [pos[b1_3], pos[b1_3 + 1], pos[b1_3 + 2]];
                let psn = [prev_sn[0] as f64, prev_sn[1] as f64, prev_sn[2] as f64];
                let Some((dist, _signed_sep, s, r, sn)) = ee_signed_distance(p0, p1, q0, q1, psn)
                else {
                    continue;
                };
                if dist > r_keep {
                    continue;
                }
                constraints.push(ContactConstraint {
                    v0: a0,
                    v1: a1,
                    v2: b0,
                    v3: b1,
                    w0: 1.0 - s,
                    w1: s,
                    w2: -(1.0 - r),
                    w3: -r,
                    snx: sn[0],
                    sny: sn[1],
                    snz: sn[2],
                    d_target: cand.d_target,
                    lambda_n: 0.0,
                });
            }
        }
    }
}

/// Majorized XPBD Signorini inequality projection (`C = n·(x_v - x_tri) - d >= 0`, `λ_n >= 0`)
/// executed inside every Gauss–Seidel iteration. Exact momentum conservation and exact `λ_n`.
#[allow(clippy::too_many_arguments)]
pub fn project_contacts_xpbd(
    pos: &mut [f64],
    inv_mass: &[f64],
    inv_mass_scale: f64,
    alpha_c: f64,
    constraints: &mut [ContactConstraint],
    vert_deg: &mut [f64],
    deltas: &mut [[f64; 3]],
    touched: &mut Vec<usize>,
) {
    if constraints.is_empty() {
        return;
    }
    for _sweep in 0..2 {
        touched.clear();
        let mut any_active = false;
        for c in constraints.iter() {
            let (i0, i1, i2, i3) = (c.v0 * 3, c.v1 * 3, c.v2 * 3, c.v3 * 3);
            let rx = c.w0 * pos[i0] + c.w1 * pos[i1] + c.w2 * pos[i2] + c.w3 * pos[i3];
            let ry =
                c.w0 * pos[i0 + 1] + c.w1 * pos[i1 + 1] + c.w2 * pos[i2 + 1] + c.w3 * pos[i3 + 1];
            let rz =
                c.w0 * pos[i0 + 2] + c.w1 * pos[i1 + 2] + c.w2 * pos[i2 + 2] + c.w3 * pos[i3 + 2];
            let c_val = (rx * c.snx + ry * c.sny + rz * c.snz) - c.d_target;
            if c_val >= 0.0 && c.lambda_n <= 0.0 {
                continue;
            }
            any_active = true;
            for (v, w) in [(c.v0, c.w0), (c.v1, c.w1), (c.v2, c.w2), (c.v3, c.w3)] {
                let aw = w.abs();
                if aw > 1e-8 {
                    if vert_deg[v] == 0.0 {
                        touched.push(v);
                    }
                    vert_deg[v] += aw;
                }
            }
        }
        if !any_active {
            break;
        }

        for c in constraints.iter_mut() {
            let (i0, i1, i2, i3) = (c.v0 * 3, c.v1 * 3, c.v2 * 3, c.v3 * 3);
            let rx = c.w0 * pos[i0] + c.w1 * pos[i1] + c.w2 * pos[i2] + c.w3 * pos[i3];
            let ry =
                c.w0 * pos[i0 + 1] + c.w1 * pos[i1 + 1] + c.w2 * pos[i2 + 1] + c.w3 * pos[i3 + 1];
            let rz =
                c.w0 * pos[i0 + 2] + c.w1 * pos[i1 + 2] + c.w2 * pos[i2 + 2] + c.w3 * pos[i3 + 2];
            let c_val = (rx * c.snx + ry * c.sny + rz * c.snz) - c.d_target;
            if c_val >= 0.0 && c.lambda_n <= 0.0 {
                continue;
            }
            let im0 = inv_mass[c.v0] * inv_mass_scale;
            let im1 = inv_mass[c.v1] * inv_mass_scale;
            let im2 = inv_mass[c.v2] * inv_mass_scale;
            let im3 = inv_mass[c.v3] * inv_mass_scale;
            let w_sum =
                c.w0 * c.w0 * im0 + c.w1 * c.w1 * im1 + c.w2 * c.w2 * im2 + c.w3 * c.w3 * im3;
            if w_sum < 1e-14 {
                continue;
            }
            let raw_dl = (-c_val - alpha_c * c.lambda_n) / (w_sum + alpha_c);
            let target_l = (c.lambda_n + raw_dl).max(0.0);
            let diff_l = target_l - c.lambda_n;
            if diff_l.abs() < 1e-16 {
                continue;
            }
            let maj_den = im0 * c.w0.abs() * vert_deg[c.v0]
                + im1 * c.w1.abs() * vert_deg[c.v1]
                + im2 * c.w2.abs() * vert_deg[c.v2]
                + im3 * c.w3.abs() * vert_deg[c.v3];
            let omega = if maj_den > 1e-14 {
                (w_sum / maj_den).clamp(0.0, 1.0)
            } else {
                1.0
            };
            let dl = omega * diff_l;
            c.lambda_n = (c.lambda_n + dl).max(0.0);
            let ix = c.snx * dl;
            let iy = c.sny * dl;
            let iz = c.snz * dl;
            for (v, w, im) in [
                (c.v0, c.w0, im0),
                (c.v1, c.w1, im1),
                (c.v2, c.w2, im2),
                (c.v3, c.w3, im3),
            ] {
                let s = w * im;
                if s != 0.0 {
                    deltas[v][0] += ix * s;
                    deltas[v][1] += iy * s;
                    deltas[v][2] += iz * s;
                }
            }
        }

        for &v in touched.iter() {
            let v3 = v * 3;
            pos[v3] += deltas[v][0];
            pos[v3 + 1] += deltas[v][1];
            pos[v3 + 2] += deltas[v][2];
            deltas[v] = [0.0; 3];
            vert_deg[v] = 0.0;
        }
    }
}

/// Applies XPBD Coulomb tangential friction (`|Δx_t| <= μ · λ_n · W_c`) strictly once per substep
/// after the last constraint iteration from accumulated `λ_n`.
#[allow(clippy::too_many_arguments)]
pub fn apply_substep_contact_friction(
    pos: &mut [f64],
    prev_pos: &[f64],
    inv_mass: &[f64],
    inv_mass_scale: f64,
    friction_mu: f64,
    constraints: &[ContactConstraint],
    vert_deg: &mut [f64],
    deltas: &mut [[f64; 3]],
    touched: &mut Vec<usize>,
) {
    if friction_mu <= 1e-4 || constraints.is_empty() {
        return;
    }
    touched.clear();
    for c in constraints {
        if c.lambda_n <= 0.0 {
            continue;
        }
        for (v, w) in [(c.v0, c.w0), (c.v1, c.w1), (c.v2, c.w2), (c.v3, c.w3)] {
            let aw = w.abs();
            if aw > 1e-8 {
                if vert_deg[v] == 0.0 {
                    touched.push(v);
                }
                vert_deg[v] += aw;
            }
        }
    }
    if touched.is_empty() {
        return;
    }

    for c in constraints {
        if c.lambda_n <= 0.0 {
            continue;
        }
        let (i0, i1, i2, i3) = (c.v0 * 3, c.v1 * 3, c.v2 * 3, c.v3 * 3);
        let dpx = c.w0 * (pos[i0] - prev_pos[i0])
            + c.w1 * (pos[i1] - prev_pos[i1])
            + c.w2 * (pos[i2] - prev_pos[i2])
            + c.w3 * (pos[i3] - prev_pos[i3]);
        let dpy = c.w0 * (pos[i0 + 1] - prev_pos[i0 + 1])
            + c.w1 * (pos[i1 + 1] - prev_pos[i1 + 1])
            + c.w2 * (pos[i2 + 1] - prev_pos[i2 + 1])
            + c.w3 * (pos[i3 + 1] - prev_pos[i3 + 1]);
        let dpz = c.w0 * (pos[i0 + 2] - prev_pos[i0 + 2])
            + c.w1 * (pos[i1 + 2] - prev_pos[i1 + 2])
            + c.w2 * (pos[i2 + 2] - prev_pos[i2 + 2])
            + c.w3 * (pos[i3 + 2] - prev_pos[i3 + 2]);
        let dp_n = dpx * c.snx + dpy * c.sny + dpz * c.snz;
        let tx = dpx - dp_n * c.snx;
        let ty = dpy - dp_n * c.sny;
        let tz = dpz - dp_n * c.snz;
        let t_len = (tx * tx + ty * ty + tz * tz).sqrt();
        if t_len <= 1e-12 {
            continue;
        }
        let im0 = inv_mass[c.v0] * inv_mass_scale;
        let im1 = inv_mass[c.v1] * inv_mass_scale;
        let im2 = inv_mass[c.v2] * inv_mass_scale;
        let im3 = inv_mass[c.v3] * inv_mass_scale;
        let w_sum = c.w0 * c.w0 * im0 + c.w1 * c.w1 * im1 + c.w2 * c.w2 * im2 + c.w3 * c.w3 * im3;
        if w_sum < 1e-14 {
            continue;
        }
        let maj_den = im0 * c.w0.abs() * vert_deg[c.v0]
            + im1 * c.w1.abs() * vert_deg[c.v1]
            + im2 * c.w2.abs() * vert_deg[c.v2]
            + im3 * c.w3.abs() * vert_deg[c.v3];
        let omega = if maj_den > 1e-14 {
            (w_sum / maj_den).clamp(0.0, 1.0)
        } else {
            1.0
        };
        // Jacobi averaging only damps the stick correction; each contact keeps its full Coulomb cap.
        let dl_t = (omega * t_len / w_sum).min(friction_mu * c.lambda_n);
        let scale_t = -dl_t / t_len;
        let (ix, iy, iz) = (tx * scale_t, ty * scale_t, tz * scale_t);
        for (v, w, im) in [
            (c.v0, c.w0, im0),
            (c.v1, c.w1, im1),
            (c.v2, c.w2, im2),
            (c.v3, c.w3, im3),
        ] {
            let s = w * im;
            if s != 0.0 {
                deltas[v][0] += ix * s;
                deltas[v][1] += iy * s;
                deltas[v][2] += iz * s;
            }
        }
    }

    for &v in touched.iter() {
        let v3 = v * 3;
        pos[v3] += deltas[v][0];
        pos[v3 + 1] += deltas[v][1];
        pos[v3 + 2] += deltas[v][2];
        deltas[v] = [0.0; 3];
        vert_deg[v] = 0.0;
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn ogc_clamp_vec(
    d_in: [f64; 3],
    bv_neg: f64,
    bv_pos: f64,
    bv_tan: f64,
    b_outer: f64,
    n0: [f64; 3],
    has_n0: bool,
    sphere_mode: bool,
) -> [f64; 3] {
    if sphere_mode {
        let len_sq = v3_dot(d_in, d_in);
        if len_sq > bv_neg * bv_neg {
            return v3_scale(d_in, bv_neg / len_sq.sqrt());
        }
        return d_in;
    }
    let mut d = d_in;
    if has_n0 {
        let dn = v3_dot(d, n0);
        let mut dt = v3_sub(d, v3_scale(n0, dn));
        let dn_c = dn.clamp(-bv_neg, bv_pos);
        let dt_sq = v3_dot(dt, dt);
        if dt_sq > bv_tan * bv_tan {
            dt = v3_scale(dt, bv_tan / dt_sq.sqrt());
        }
        d = v3_add(v3_scale(n0, dn_c), dt);
    }
    let len_sq = v3_dot(d, d);
    if len_sq > b_outer * b_outer {
        d = v3_scale(d, b_outer / len_sq.sqrt());
    }
    d
}

/// Clamps accumulated displacement since last detection using Asymmetric Cylinder OGC bounds
/// (or conservative sphere bounds during CAD seam zipping) and records removed displacement in
/// `ogc_mom` for exact argmin-partner momentum conservation.
/// Returns `true` if any vertex was clamped.
#[allow(clippy::needless_range_loop)]
pub fn clamp_ogc_displacement(
    pos: &mut [f64],
    detect_pos: &[f64],
    ogc: &OgcState,
    sphere_mode: bool,
    ogc_mom: &mut [[f64; 3]],
    any_clamped: &mut bool,
) -> bool {
    let n_v = ogc.bv_neg.len();
    let b_outer = ogc.b_outer;
    let mut hit = false;
    for i in 0..n_v {
        let i3 = i * 3;
        let d = [
            pos[i3] - detect_pos[i3],
            pos[i3 + 1] - detect_pos[i3 + 1],
            pos[i3 + 2] - detect_pos[i3 + 2],
        ];
        let dc = ogc_clamp_vec(
            d,
            ogc.bv_neg[i],
            ogc.bv_pos[i],
            ogc.bv_tan[i],
            b_outer,
            ogc.n0[i],
            ogc.has_n0[i],
            sphere_mode,
        );
        let delta = v3_sub(d, dc);
        if v3_dot(delta, delta) > 0.0 {
            pos[i3] = detect_pos[i3] + dc[0];
            pos[i3 + 1] = detect_pos[i3 + 1] + dc[1];
            pos[i3 + 2] = detect_pos[i3 + 2] + dc[2];
            if !sphere_mode {
                ogc_mom[i][0] += delta[0];
                ogc_mom[i][1] += delta[1];
                ogc_mom[i][2] += delta[2];
                *any_clamped = true;
            }
            hit = true;
        }
    }
    hit
}

/// Returns `true` if any vertex finished a substep at `>= 98%` of its conservative OGC bound.
pub fn check_ogc_saturation(
    pos: &[f64],
    detect_pos: &[f64],
    ogc: &OgcState,
    sphere_mode: bool,
) -> bool {
    const SAT_SQ: f64 = 0.98 * 0.98;
    let n_v = ogc.bv_neg.len();
    let b_outer_sq = SAT_SQ * ogc.b_outer * ogc.b_outer;
    for i in 0..n_v {
        let i3 = i * 3;
        let d = [
            pos[i3] - detect_pos[i3],
            pos[i3 + 1] - detect_pos[i3 + 1],
            pos[i3 + 2] - detect_pos[i3 + 2],
        ];
        if sphere_mode {
            let bv = ogc.bv_neg[i];
            if v3_dot(d, d) >= SAT_SQ * bv * bv {
                return true;
            }
        } else {
            if ogc.has_n0[i] {
                let n0 = ogc.n0[i];
                let dn = v3_dot(d, n0);
                if dn <= -0.98 * ogc.bv_neg[i] || dn >= 0.98 * ogc.bv_pos[i] {
                    return true;
                }
                let dt = v3_sub(d, v3_scale(n0, dn));
                let bt = ogc.bv_tan[i];
                if v3_dot(dt, dt) >= SAT_SQ * bt * bt {
                    return true;
                }
            }
            if v3_dot(d, d) >= b_outer_sq {
                return true;
            }
        }
    }
    false
}

/// Exact argmin-partner OGC momentum reaction (CPU parity with GPU `PASS 6C2`).
/// Returns removed linear momentum from OGC clamps to the exact argmin partner (approach +
/// crease-tangential, split by closest-point weights) or back to `i` (separating normal).
#[allow(clippy::too_many_arguments)]
pub fn apply_ogc_clamp_reaction(
    mesh: &SimMesh,
    detect_pos: &[f64],
    inv_mass: &[f64],
    velocities: &mut [f64],
    ogc: &OgcState,
    ogc_mom: &mut [[f64; 3]],
    ogc_react: &mut [[f64; 3]],
    any_clamped: &mut bool,
    inv_dt_damp: f64,
    max_speed: f64,
) {
    if !*any_clamped {
        return;
    }
    *any_clamped = false;
    let n_v = ogc.bv_neg.len();
    let tris = &mesh.triangles;
    let edges = &mesh.cloth_edges;

    for i in 0..n_v {
        let d = ogc_mom[i];
        ogc_mom[i] = [0.0; 3];
        let w = inv_mass[i];
        if w <= 0.0 || v3_dot(d, d) <= 0.0 {
            continue;
        }
        let partner = ogc.partner[i];
        if partner == OgcPartner::None {
            continue;
        }
        let dp_i = [
            detect_pos[i * 3],
            detect_pos[i * 3 + 1],
            detect_pos[i * 3 + 2],
        ];
        let mom = v3_scale(d, 1.0 / w);

        let (dp_q, u0, u1, u2, w0, w1, w2, n_pts) = match partner {
            OgcPartner::None => continue,
            OgcPartner::Vert(v) => {
                let q = [
                    detect_pos[v * 3],
                    detect_pos[v * 3 + 1],
                    detect_pos[v * 3 + 2],
                ];
                (q, v, 0, 0, 1.0, 0.0, 0.0, 1)
            }
            OgcPartner::Tri(t) => {
                let ia = tris[t * 3];
                let ib = tris[t * 3 + 1];
                let ic = tris[t * 3 + 2];
                let a = [
                    detect_pos[ia * 3],
                    detect_pos[ia * 3 + 1],
                    detect_pos[ia * 3 + 2],
                ];
                let b = [
                    detect_pos[ib * 3],
                    detect_pos[ib * 3 + 1],
                    detect_pos[ib * 3 + 2],
                ];
                let c = [
                    detect_pos[ic * 3],
                    detect_pos[ic * 3 + 1],
                    detect_pos[ic * 3 + 2],
                ];
                let (qx, qy, qz, ba, bb, bc) = closest_point_on_triangle(
                    dp_i[0], dp_i[1], dp_i[2], a[0], a[1], a[2], b[0], b[1], b[2], c[0], c[1], c[2],
                );
                ([qx, qy, qz], ia, ib, ic, ba, bb, bc, 3)
            }
            OgcPartner::Edge(e) => {
                let ed = &edges[e];
                let a = [
                    detect_pos[ed.v0 * 3],
                    detect_pos[ed.v0 * 3 + 1],
                    detect_pos[ed.v0 * 3 + 2],
                ];
                let b = [
                    detect_pos[ed.v1 * 3],
                    detect_pos[ed.v1 * 3 + 1],
                    detect_pos[ed.v1 * 3 + 2],
                ];
                let ab = v3_sub(b, a);
                let ab_sq = v3_dot(ab, ab);
                let s = if ab_sq > 1e-18 {
                    (v3_dot(v3_sub(dp_i, a), ab) / ab_sq).clamp(0.0, 1.0)
                } else {
                    0.5
                };
                let cp = v3_add(a, v3_scale(ab, s));
                (cp, ed.v0, ed.v1, 0, 1.0 - s, s, 0.0, 2)
            }
        };

        let r0 = v3_sub(dp_i, dp_q);
        let r0_sq = v3_dot(r0, r0);
        let sep = if r0_sq > 1e-14 {
            let n0 = v3_scale(r0, 1.0 / r0_sq.sqrt());
            v3_scale(n0, v3_dot(mom, n0).max(0.0))
        } else {
            [0.0; 3]
        };
        let trans = v3_sub(mom, sep);

        ogc_react[i][0] += sep[0];
        ogc_react[i][1] += sep[1];
        ogc_react[i][2] += sep[2];

        if n_pts == 1 {
            ogc_react[u0][0] += trans[0];
            ogc_react[u0][1] += trans[1];
            ogc_react[u0][2] += trans[2];
        } else if n_pts == 2 {
            ogc_react[u0][0] += trans[0] * w0;
            ogc_react[u0][1] += trans[1] * w0;
            ogc_react[u0][2] += trans[2] * w0;
            ogc_react[u1][0] += trans[0] * w1;
            ogc_react[u1][1] += trans[1] * w1;
            ogc_react[u1][2] += trans[2] * w1;
        } else {
            ogc_react[u0][0] += trans[0] * w0;
            ogc_react[u0][1] += trans[1] * w0;
            ogc_react[u0][2] += trans[2] * w0;
            ogc_react[u1][0] += trans[0] * w1;
            ogc_react[u1][1] += trans[1] * w1;
            ogc_react[u1][2] += trans[2] * w1;
            ogc_react[u2][0] += trans[0] * w2;
            ogc_react[u2][1] += trans[1] * w2;
            ogc_react[u2][2] += trans[2] * w2;
        }
    }

    let max_speed_sq = max_speed * max_speed;
    for i in 0..n_v {
        let j = ogc_react[i];
        ogc_react[i] = [0.0; 3];
        let w = inv_mass[i];
        if w > 0.0 && v3_dot(j, j) > 0.0 {
            let i3 = i * 3;
            let s = w * inv_dt_damp;
            let mut vx = velocities[i3] + j[0] * s;
            let mut vy = velocities[i3 + 1] + j[1] * s;
            let mut vz = velocities[i3 + 2] + j[2] * s;
            let spd_sq = vx * vx + vy * vy + vz * vz;
            if spd_sq > max_speed_sq {
                let c = max_speed / spd_sq.sqrt();
                vx *= c;
                vy *= c;
                vz *= c;
            }
            velocities[i3] = vx;
            velocities[i3 + 1] = vy;
            velocities[i3 + 2] = vz;
        }
    }
}

/// Baraff et al. (2003) flood-fill / chamber-winding untangling fail-safe for initial poses
/// that already intersect when contact initializes.
pub fn untangle_initial_intersections(
    mesh: &SimMesh,
    pos: &mut [f64],
    inv_mass: &[f64],
    d_contact: f64,
    tri_aabb: &mut [f64],
    spatial_hash: &mut FlatSpatialHash,
) -> usize {
    let n_v = mesh.num_vertices;
    let n_t = mesh.num_triangles;
    let n_e = mesh.cloth_edges.len();
    if n_v == 0 || n_t == 0 || n_e == 0 {
        return 0;
    }
    let avg_edge = mesh.avg_edge_length_m.max(1e-5);
    let cell = (avg_edge * 1.5).max(d_contact * 4.0);
    // Pushes can deepen large tangles (e.g. bodies that settled through each other), so keep the best state.
    let mut best_pos = pos.to_vec();
    let mut best_isects = usize::MAX;

    for _pass in 0..8 {
        spatial_hash.build_tris(pos, &mesh.triangles, tri_aabb, cell, d_contact + 1e-4);
        let isects = count_mesh_intersections_with_hash(mesh, pos, tri_aabb, spatial_hash, cell);
        if isects == 0 {
            return 0;
        }
        if isects < best_isects {
            best_isects = isects;
            best_pos.copy_from_slice(pos);
        }

        let inv_cell = 1.0 / cell;
        let tris = &mesh.triangles;
        let wg = &mesh.weld_group;
        let mut edge_cut = vec![false; n_e];
        let mut cut_opposing_tris: Vec<Vec<usize>> = vec![Vec::new(); n_v];

        for (ei, ed) in mesh.cloth_edges.iter().enumerate() {
            let (v0, v1) = (ed.v0, ed.v1);
            let (wg0, wg1) = (wg[v0], wg[v1]);
            let p0 = [pos[v0 * 3], pos[v0 * 3 + 1], pos[v0 * 3 + 2]];
            let p1 = [pos[v1 * 3], pos[v1 * 3 + 1], pos[v1 * 3 + 2]];
            let d = v3_sub(p1, p0);
            let emin = [p0[0].min(p1[0]), p0[1].min(p1[1]), p0[2].min(p1[2])];
            let emax = [p0[0].max(p1[0]), p0[1].max(p1[1]), p0[2].max(p1[2])];
            let ix0 = (emin[0] * inv_cell).floor() as i32;
            let ix1 = ((emax[0] * inv_cell).floor() as i32).min(ix0 + 5);
            let iy0 = (emin[1] * inv_cell).floor() as i32;
            let iy1 = ((emax[1] * inv_cell).floor() as i32).min(iy0 + 5);
            let iz0 = (emin[2] * inv_cell).floor() as i32;
            let iz1 = ((emax[2] * inv_cell).floor() as i32).min(iz0 + 5);

            for ix in ix0..=ix1 {
                for iy in iy0..=iy1 {
                    for iz in iz0..=iz1 {
                        for &tu in spatial_hash.bucket(ix, iy, iz) {
                            let t = tu as usize;
                            let (tx0, tx1, ty0, ty1, tz0, tz1) = spatial_hash.item_cells[t];
                            if ix < tx0 || ix > tx1 || iy < ty0 || iy > ty1 || iz < tz0 || iz > tz1
                            {
                                continue;
                            }
                            if ix != ix0.max(tx0) || iy != iy0.max(ty0) || iz != iz0.max(tz0) {
                                continue;
                            }
                            let (i0, i1, i2) = (tris[t * 3], tris[t * 3 + 1], tris[t * 3 + 2]);
                            if wg0 == wg[i0]
                                || wg0 == wg[i1]
                                || wg0 == wg[i2]
                                || wg1 == wg[i0]
                                || wg1 == wg[i1]
                                || wg1 == wg[i2]
                            {
                                continue;
                            }
                            let a = [pos[i0 * 3], pos[i0 * 3 + 1], pos[i0 * 3 + 2]];
                            let b = [pos[i1 * 3], pos[i1 * 3 + 1], pos[i1 * 3 + 2]];
                            let c = [pos[i2 * 3], pos[i2 * 3 + 1], pos[i2 * 3 + 2]];
                            let e1 = v3_sub(b, a);
                            let e2 = v3_sub(c, a);
                            let h = v3_cross(d, e2);
                            let det = v3_dot(e1, h);
                            if det.abs() < 1e-10 {
                                continue;
                            }
                            let f = 1.0 / det;
                            let s = v3_sub(p0, a);
                            let u = f * v3_dot(s, h);
                            if u <= 1e-4 || u >= 1.0 - 1e-4 {
                                continue;
                            }
                            let q = v3_cross(s, e1);
                            let v = f * v3_dot(d, q);
                            if v <= 1e-4 || u + v >= 1.0 - 1e-4 {
                                continue;
                            }
                            let seg_t = f * v3_dot(e2, q);
                            if seg_t > 1e-4 && seg_t < 1.0 - 1e-4 {
                                edge_cut[ei] = true;
                                cut_opposing_tris[v0].push(t);
                                cut_opposing_tris[v1].push(t);
                            }
                        }
                    }
                }
            }
        }

        // Flood-fill non-cut vertex components per piece to isolate crossed pockets (Baraff §3)
        let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n_v];
        for (ei, ed) in mesh.cloth_edges.iter().enumerate() {
            if !edge_cut[ei] {
                adj[ed.v0].push(ed.v1);
                adj[ed.v1].push(ed.v0);
            }
        }
        let mut visited = vec![false; n_v];
        let mut pocket_target_tris: Vec<Option<Vec<usize>>> = vec![None; n_v];
        let mut queue = VecDeque::new();

        for pr in &mesh.piece_ranges {
            let piece_area: f64 = (pr.vert_start..pr.vert_end)
                .map(|v| mesh.vert_area[v])
                .sum();
            if piece_area <= 0.0 {
                continue;
            }
            for start_v in pr.vert_start..pr.vert_end {
                if visited[start_v] {
                    continue;
                }
                visited[start_v] = true;
                queue.clear();
                queue.push_back(start_v);
                let mut comp = Vec::new();
                let mut comp_area = 0.0;
                let mut opp_tris = Vec::new();
                while let Some(u) = queue.pop_front() {
                    comp.push(u);
                    comp_area += mesh.vert_area[u];
                    opp_tris.extend_from_slice(&cut_opposing_tris[u]);
                    for &nb in &adj[u] {
                        if nb >= pr.vert_start && nb < pr.vert_end && !visited[nb] {
                            visited[nb] = true;
                            queue.push_back(nb);
                        }
                    }
                }
                if !opp_tris.is_empty() && comp_area < piece_area * 0.45 {
                    opp_tris.sort_unstable();
                    opp_tris.dedup();
                    for &u in &comp {
                        pocket_target_tris[u] = Some(opp_tris.clone());
                    }
                }
            }
        }

        let mut moved = false;
        let mut deltas = vec![[0.0_f64; 3]; n_v];
        for v in 0..n_v {
            let Some(ref opp_tris) = pocket_target_tris[v] else {
                continue;
            };
            if inv_mass[v] <= 0.0 {
                continue;
            }
            let p = [pos[v * 3], pos[v * 3 + 1], pos[v * 3 + 2]];
            let mut best_d2 = f64::INFINITY;
            let mut best_push = [0.0; 3];
            for &t in opp_tris {
                let (ia, ib, ic) = (tris[t * 3], tris[t * 3 + 1], tris[t * 3 + 2]);
                let a = [pos[ia * 3], pos[ia * 3 + 1], pos[ia * 3 + 2]];
                let b = [pos[ib * 3], pos[ib * 3 + 1], pos[ib * 3 + 2]];
                let c = [pos[ic * 3], pos[ic * 3 + 1], pos[ic * 3 + 2]];
                let (qx, qy, qz, _, _, _) = closest_point_on_triangle(
                    p[0], p[1], p[2], a[0], a[1], a[2], b[0], b[1], b[2], c[0], c[1], c[2],
                );
                let r = [p[0] - qx, p[1] - qy, p[2] - qz];
                let d2 = v3_dot(r, r);
                if d2 < best_d2 {
                    let n_raw = v3_cross(v3_sub(b, a), v3_sub(c, a));
                    let nl = v3_dot(n_raw, n_raw).sqrt();
                    if nl > 1e-12 {
                        let n = v3_scale(n_raw, 1.0 / nl);
                        let sd = v3_dot(r, n);
                        // Push across triangle plane to opposite (untangled) side by d_contact
                        let target_sign = if sd >= 0.0 { -1.0 } else { 1.0 };
                        let shift = target_sign * d_contact - sd;
                        best_d2 = d2;
                        best_push = v3_scale(n, shift * 0.85);
                    }
                }
            }
            if best_d2.is_finite() {
                deltas[v] = best_push;
                moved = true;
            }
        }
        if !moved {
            break;
        }
        for v in 0..n_v {
            pos[v * 3] += deltas[v][0];
            pos[v * 3 + 1] += deltas[v][1];
            pos[v * 3 + 2] += deltas[v][2];
        }
    }

    spatial_hash.build_tris(pos, &mesh.triangles, tri_aabb, cell, d_contact + 1e-4);
    let isects = count_mesh_intersections_with_hash(mesh, pos, tri_aabb, spatial_hash, cell);
    if isects > best_isects {
        pos.copy_from_slice(&best_pos);
        return best_isects;
    }
    isects
}
