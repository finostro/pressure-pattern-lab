use std::collections::{BTreeMap, HashSet};

use crate::model::types::Vec2;

pub struct TriangulationInput<'a> {
    pub boundary: &'a [Vec2],
    pub holes: &'a [Vec<Vec2>],
    pub internal_polylines: &'a [Vec<Vec2>],
    pub resolution_cm: f64,
}

pub struct TriangulationResult {
    pub points: Vec<Vec2>,
    pub triangles: Vec<usize>,
    pub hole_vertex_indices: Vec<Vec<usize>>,
    pub internal_line_vertex_indices: Vec<Vec<usize>>,
}

#[inline]
fn orient2d(a: Vec2, b: Vec2, c: Vec2) -> f64 {
    (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x)
}

fn point_in_polygon(p: Vec2, poly: &[Vec2]) -> bool {
    let mut inside = false;
    let n = poly.len();
    if n < 3 {
        return false;
    }
    let mut j = n - 1;
    for i in 0..n {
        let xi = poly[i].x;
        let yi = poly[i].y;
        let xj = poly[j].x;
        let yj = poly[j].y;
        let intersect =
            ((yi > p.y) != (yj > p.y)) && (p.x < ((xj - xi) * (p.y - yi)) / (yj - yi + 1e-24) + xi);
        if intersect {
            inside = !inside;
        }
        j = i;
    }
    inside
}

fn dist_point_to_segment_sq(p: Vec2, a: Vec2, b: Vec2) -> f64 {
    let dx = b.x - a.x;
    let dy = b.y - a.y;
    let len_sq = dx * dx + dy * dy;
    if len_sq < 1e-18 {
        return (p.x - a.x).powi(2) + (p.y - a.y).powi(2);
    }
    let t = (((p.x - a.x) * dx + (p.y - a.y) * dy) / len_sq).clamp(0.0, 1.0);
    let px = a.x + t * dx;
    let py = a.y + t * dy;
    (p.x - px).powi(2) + (p.y - py).powi(2)
}

fn segments_properly_intersect(a: Vec2, b: Vec2, c: Vec2, d: Vec2, eps: f64) -> bool {
    let o1 = orient2d(a, b, c);
    let o2 = orient2d(a, b, d);
    let o3 = orient2d(c, d, a);
    let o4 = orient2d(c, d, b);
    ((o1 > eps && o2 < -eps) || (o1 < -eps && o2 > eps))
        && ((o3 > eps && o4 < -eps) || (o3 < -eps && o4 > eps))
}

#[inline]
fn edge_key(a: usize, b: usize) -> u64 {
    let (lo, hi) = if a < b { (a, b) } else { (b, a) };
    ((lo as u64) << 32) | (hi as u64)
}

#[derive(Clone, Copy)]
struct Tri {
    a: usize,
    b: usize,
    c: usize,
    cx: f64,
    cy: f64,
    r_sq: f64,
}

fn make_tri(a: usize, b: usize, c: usize, pts: &[Vec2]) -> Tri {
    let pa = pts[a];
    let pb = pts[b];
    let pc = pts[c];
    let ax = pa.x;
    let ay = pa.y;
    let bx = pb.x - ax;
    let by = pb.y - ay;
    let cx = pc.x - ax;
    let cy = pc.y - ay;
    let d = 2.0 * (bx * cy - by * cx);
    if d.abs() < 1e-24 {
        return Tri {
            a,
            b,
            c,
            cx: ax,
            cy: ay,
            r_sq: f64::INFINITY,
        };
    }
    let b_sq = bx * bx + by * by;
    let c_sq = cx * cx + cy * cy;
    let ux = (cy * b_sq - by * c_sq) / d;
    let uy = (bx * c_sq - cx * b_sq) / d;
    Tri {
        a,
        b,
        c,
        cx: ax + ux,
        cy: ay + uy,
        r_sq: ux * ux + uy * uy,
    }
}

/// Constrained Delaunay Triangulation (cached-circumcircle Bowyer-Watson + Sloan edge recovery + hex Steiner grid).
pub fn triangulate_piece_2d(input: TriangulationInput<'_>) -> TriangulationResult {
    let n_bound = input.boundary.len();
    if n_bound < 3 {
        return TriangulationResult {
            points: input.boundary.to_vec(),
            triangles: Vec::new(),
            hole_vertex_indices: Vec::new(),
            internal_line_vertex_indices: Vec::new(),
        };
    }

    let h = input.resolution_cm.max(0.001);
    let area_eps = h * h * 1e-7;
    let mut points: Vec<Vec2> = input.boundary.to_vec();
    let mut constrained_edges: Vec<(usize, usize)> = Vec::new();

    for i in 0..n_bound {
        constrained_edges.push((i, (i + 1) % n_bound));
    }

    let mut hole_vertex_indices = Vec::with_capacity(input.holes.len());
    for hole in input.holes {
        if hole.len() < 3 {
            hole_vertex_indices.push(Vec::new());
            continue;
        }
        let mut idxs = Vec::with_capacity(hole.len());
        for &pt in hole {
            let idx = points.len();
            points.push(pt);
            idxs.push(idx);
        }
        for i in 0..idxs.len() {
            let u = idxs[i];
            let v = idxs[(i + 1) % idxs.len()];
            if u != v {
                constrained_edges.push((u, v));
            }
        }
        hole_vertex_indices.push(idxs);
    }

    let interior_merge_tol_sq = (h * 0.15).powi(2);
    let endpoint_merge_tol_sq = (h * 0.28).powi(2);
    let mut internal_line_vertex_indices = Vec::with_capacity(input.internal_polylines.len());
    for poly in input.internal_polylines {
        let mut idxs = Vec::with_capacity(poly.len());
        let last_i = poly.len().saturating_sub(1);
        for (pi, &pt) in poly.iter().enumerate() {
            let tol_sq = if pi == 0 || pi == last_i {
                endpoint_merge_tol_sq
            } else {
                interior_merge_tol_sq
            };
            let mut best: Option<(usize, f64)> = None;
            for (i, p) in points.iter().enumerate() {
                let d2 = (p.x - pt.x).powi(2) + (p.y - pt.y).powi(2);
                if d2 <= tol_sq && best.is_none_or(|b| d2 < b.1) {
                    best = Some((i, d2));
                }
            }
            let idx = match best {
                Some((i, _)) => i,
                None => {
                    let i = points.len();
                    points.push(pt);
                    i
                }
            };
            idxs.push(idx);
        }
        for i in 0..idxs.len().saturating_sub(1) {
            if idxs[i] != idxs[i + 1] {
                constrained_edges.push((idxs[i], idxs[i + 1]));
            }
        }
        internal_line_vertex_indices.push(idxs);
    }

    let n_fixed = points.len();

    // Bounding box & interior hexagonal Steiner grid
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for &p in input.boundary {
        min_x = min_x.min(p.x);
        max_x = max_x.max(p.x);
        min_y = min_y.min(p.y);
        max_y = max_y.max(p.y);
    }

    let min_clear_sq = (h * 0.42).powi(2);
    let row_step = h * 0.866_025_403_784;
    let mut row = 0usize;
    let mut y = min_y + row_step * 0.5;
    while y < max_y - row_step * 0.25 {
        let x_offset = if row % 2 == 1 { h * 0.5 } else { 0.0 };
        let mut x = min_x + h * 0.5 + x_offset;
        while x < max_x - h * 0.25 {
            let cand = Vec2::new(x, y);
            if point_in_polygon(cand, input.boundary) {
                let mut inside_hole = false;
                for hole in input.holes {
                    if hole.len() >= 3 && point_in_polygon(cand, hole) {
                        inside_hole = true;
                        break;
                    }
                }
                if !inside_hole {
                    let mut clear = true;
                    for &(u, v) in &constrained_edges {
                        if dist_point_to_segment_sq(cand, points[u], points[v]) < min_clear_sq {
                            clear = false;
                            break;
                        }
                    }
                    if clear {
                        points.push(cand);
                    }
                }
            }
            x += h;
        }
        y += row_step;
        row += 1;
    }

    // Bowyer-Watson Delaunay triangulation with super-triangle
    let dx = (max_x - min_x).max(h);
    let dy = (max_y - min_y).max(h);
    let dmax = dx.max(dy);
    let mid_x = (min_x + max_x) * 0.5;
    let mid_y = (min_y + max_y) * 0.5;

    let n_pts = points.len();
    let mut all_pts = Vec::with_capacity(n_pts + 3);
    all_pts.extend_from_slice(&points);
    all_pts.push(Vec2::new(mid_x - 20.0 * dmax, mid_y - dmax));
    all_pts.push(Vec2::new(mid_x, mid_y + 20.0 * dmax));
    all_pts.push(Vec2::new(mid_x + 20.0 * dmax, mid_y - dmax));

    let s0 = n_pts;
    let s1 = n_pts + 1;
    let s2 = n_pts + 2;

    let mut tris = vec![make_tri(s0, s1, s2, &all_pts)];
    let mut bad_tris = Vec::new();
    let mut edge_counts: BTreeMap<u64, (usize, usize, u32)> = BTreeMap::new();

    for p_idx in 0..n_pts {
        let p = all_pts[p_idx];
        bad_tris.clear();
        let mut write = 0;
        for i in 0..tris.len() {
            let t = tris[i];
            let ddx = p.x - t.cx;
            let ddy = p.y - t.cy;
            if ddx * ddx + ddy * ddy <= t.r_sq * (1.0 + 1e-10) {
                bad_tris.push(t);
            } else {
                tris[write] = t;
                write += 1;
            }
        }
        tris.truncate(write);

        edge_counts.clear();
        for t in &bad_tris {
            for (u, v) in [(t.a, t.b), (t.b, t.c), (t.c, t.a)] {
                let k = edge_key(u, v);
                edge_counts
                    .entry(k)
                    .and_modify(|e| e.2 += 1)
                    .or_insert((u, v, 1));
            }
        }
        for &(u, v, cnt) in edge_counts.values() {
            if cnt == 1 {
                let mut a = u;
                let mut b = v;
                if orient2d(all_pts[a], all_pts[b], p) < 0.0 {
                    std::mem::swap(&mut a, &mut b);
                }
                tris.push(make_tri(a, b, p_idx, &all_pts));
            }
        }
    }

    // Remove super-triangle vertices
    tris.retain(|t| t.a < n_pts && t.b < n_pts && t.c < n_pts);

    // Constrained edge recovery via diagonal flipping (Sloan algorithm)
    let constrained_set: HashSet<u64> = constrained_edges
        .iter()
        .map(|&(u, v)| edge_key(u, v))
        .collect();

    for &(cu, cv) in &constrained_edges {
        let target_key = edge_key(cu, cv);
        let exists = tris.iter().any(|t| {
            edge_key(t.a, t.b) == target_key
                || edge_key(t.b, t.c) == target_key
                || edge_key(t.c, t.a) == target_key
        });
        if exists {
            continue;
        }
        let pa = points[cu];
        let pb = points[cv];
        // Self-crossing outlines contain constraints that can never be recovered, and flipping
        // then toggles the same diagonal forever. Valid outlines need far fewer flips than this.
        let mut flips_left = 4 * tris.len() + 256;
        for _pass in 0..32 {
            let mut flipped_any = false;
            let mut i = 0;
            while i < tris.len() && flips_left > 0 {
                let t1 = tris[i];
                let t1_edges = [(t1.a, t1.b, t1.c), (t1.b, t1.c, t1.a), (t1.c, t1.a, t1.b)];
                let mut did_flip = false;
                for (e0, e1, opp1) in t1_edges {
                    if e0 == cu || e0 == cv || e1 == cu || e1 == cv {
                        continue;
                    }
                    let ek = edge_key(e0, e1);
                    if constrained_set.contains(&ek) {
                        continue;
                    }
                    if !segments_properly_intersect(pa, pb, points[e0], points[e1], area_eps) {
                        continue;
                    }
                    // Find adjacent triangle sharing (e0, e1)
                    if let Some(j) = tris.iter().enumerate().position(|(idx, t2)| {
                        idx != i
                            && (edge_key(t2.a, t2.b) == ek
                                || edge_key(t2.b, t2.c) == ek
                                || edge_key(t2.c, t2.a) == ek)
                    }) {
                        let t2 = tris[j];
                        let opp2 = if t2.a != e0 && t2.a != e1 {
                            t2.a
                        } else if t2.b != e0 && t2.b != e1 {
                            t2.b
                        } else {
                            t2.c
                        };
                        // Check strict convexity of quad (opp1, e0, opp2, e1)
                        let o_a = orient2d(points[opp1], points[opp2], points[e0]);
                        let o_b = orient2d(points[opp1], points[opp2], points[e1]);
                        if o_a * o_b < -area_eps {
                            let (mut a1, mut b1, c1) = (opp1, opp2, e0);
                            if orient2d(points[a1], points[b1], points[c1]) < 0.0 {
                                std::mem::swap(&mut a1, &mut b1);
                            }
                            let (mut a2, mut b2, c2) = (opp1, opp2, e1);
                            if orient2d(points[a2], points[b2], points[c2]) < 0.0 {
                                std::mem::swap(&mut a2, &mut b2);
                            }
                            tris[i] = make_tri(a1, b1, c1, &points);
                            tris[j] = make_tri(a2, b2, c2, &points);
                            flipped_any = true;
                            did_flip = true;
                            flips_left -= 1;
                            break;
                        }
                    }
                }
                if !did_flip {
                    i += 1;
                }
            }
            if !flipped_any || flips_left == 0 {
                break;
            }
        }
    }

    // Keep only triangles whose centroids lie inside outer boundary and outside all cutout holes
    let mut out_tris = Vec::with_capacity(tris.len() * 3);
    for t in tris {
        let pa = points[t.a];
        let pb = points[t.b];
        let pc = points[t.c];
        let area = orient2d(pa, pb, pc);
        if area.abs() < area_eps {
            continue;
        }
        let centroid = Vec2::new((pa.x + pb.x + pc.x) / 3.0, (pa.y + pb.y + pc.y) / 3.0);
        if !point_in_polygon(centroid, input.boundary) {
            continue;
        }
        let mut in_hole = false;
        for hole in input.holes {
            if hole.len() >= 3 && point_in_polygon(centroid, hole) {
                in_hole = true;
                break;
            }
        }
        if in_hole {
            continue;
        }
        if area > 0.0 {
            out_tris.push(t.a);
            out_tris.push(t.b);
            out_tris.push(t.c);
        } else {
            out_tris.push(t.a);
            out_tris.push(t.c);
            out_tris.push(t.b);
        }
    }

    if points.len() > n_fixed {
        // Constrained Laplacian smoothing of interior Steiner vertices + Lawson Delaunay flips
        // to eliminate skinny boundary-adjacent triangles while keeping all boundary/hole/seam
        // vertices and constrained edges strictly intact.
        let n_p = points.len();
        for _iter in 0..6 {
            let mut inc: Vec<Vec<usize>> = vec![Vec::new(); n_p];
            let n_t = out_tris.len() / 3;
            for t in 0..n_t {
                inc[out_tris[t * 3]].push(t);
                inc[out_tris[t * 3 + 1]].push(t);
                inc[out_tris[t * 3 + 2]].push(t);
            }
            for v in n_fixed..n_p {
                if inc[v].is_empty() {
                    continue;
                }
                let mut sx = 0.0;
                let mut sy = 0.0;
                let mut cnt = 0.0;
                for &t in &inc[v] {
                    for k in 0..3 {
                        let u = out_tris[t * 3 + k];
                        if u != v {
                            sx += points[u].x;
                            sy += points[u].y;
                            cnt += 1.0;
                        }
                    }
                }
                if cnt < 2.0 {
                    continue;
                }
                let old = points[v];
                let cand = Vec2::new(
                    old.x + 0.6 * (sx / cnt - old.x),
                    old.y + 0.6 * (sy / cnt - old.y),
                );
                let mut ok = true;
                for &t in &inc[v] {
                    let a = if out_tris[t * 3] == v {
                        cand
                    } else {
                        points[out_tris[t * 3]]
                    };
                    let b = if out_tris[t * 3 + 1] == v {
                        cand
                    } else {
                        points[out_tris[t * 3 + 1]]
                    };
                    let c = if out_tris[t * 3 + 2] == v {
                        cand
                    } else {
                        points[out_tris[t * 3 + 2]]
                    };
                    if orient2d(a, b, c) <= area_eps {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    points[v] = cand;
                }
            }
            // Lawson Delaunay edge flips on unconstrained interior edges
            for _flip_pass in 0..4 {
                let mut edge_adj: BTreeMap<u64, Vec<(usize, usize, usize, usize)>> =
                    BTreeMap::new();
                for t in 0..n_t {
                    let (a, b, c) = (out_tris[t * 3], out_tris[t * 3 + 1], out_tris[t * 3 + 2]);
                    for (u, v, opp) in [(a, b, c), (b, c, a), (c, a, b)] {
                        let k = edge_key(u, v);
                        if !constrained_set.contains(&k) {
                            edge_adj.entry(k).or_default().push((t, u, v, opp));
                        }
                    }
                }
                let mut touched = vec![false; n_t];
                let mut flipped = false;
                for list in edge_adj.values() {
                    if list.len() != 2 {
                        continue;
                    }
                    let (t1, u1, v1, o1) = list[0];
                    let (t2, _, _, o2) = list[1];
                    if touched[t1] || touched[t2] || o1 == o2 {
                        continue;
                    }
                    // Check convex quad (o1, u1, o2, v1) and circumcircle test
                    if orient2d(points[o1], points[o2], points[u1])
                        * orient2d(points[o1], points[o2], points[v1])
                        >= -area_eps
                    {
                        continue;
                    }
                    let tri_cur = make_tri(u1, v1, o1, &points);
                    let dx = points[o2].x - tri_cur.cx;
                    let dy = points[o2].y - tri_cur.cy;
                    if dx * dx + dy * dy < tri_cur.r_sq * (1.0 - 1e-6) {
                        let (mut a1, mut b1, c1) = (o1, o2, u1);
                        if orient2d(points[a1], points[b1], points[c1]) < 0.0 {
                            std::mem::swap(&mut a1, &mut b1);
                        }
                        let (mut a2, mut b2, c2) = (o1, o2, v1);
                        if orient2d(points[a2], points[b2], points[c2]) < 0.0 {
                            std::mem::swap(&mut a2, &mut b2);
                        }
                        if orient2d(points[a1], points[b1], points[c1]) > area_eps
                            && orient2d(points[a2], points[b2], points[c2]) > area_eps
                        {
                            out_tris[t1 * 3] = a1;
                            out_tris[t1 * 3 + 1] = b1;
                            out_tris[t1 * 3 + 2] = c1;
                            out_tris[t2 * 3] = a2;
                            out_tris[t2 * 3 + 1] = b2;
                            out_tris[t2 * 3 + 2] = c2;
                            touched[t1] = true;
                            touched[t2] = true;
                            flipped = true;
                        }
                    }
                }
                if !flipped {
                    break;
                }
            }
        }
    }

    TriangulationResult {
        points,
        triangles: out_tris,
        hole_vertex_indices,
        internal_line_vertex_indices,
    }
}
