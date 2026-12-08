use std::collections::{BTreeMap, HashMap, HashSet};

use crate::model::geometry::{
    compute_piece_cut_outline, get_boundary_sides, get_cut_outline_bounds, get_piece_area,
    get_piece_side_allowance_cm, is_point_in_polygon, polygon_signed_area, sample_polyline,
};
use crate::model::types::*;

/// Strength multiplier for a flat-felled / top-stitched seam over a plain inside-out (reversed)
/// lockstitch seam (capped at the fabric's ultimate cloth break strength).
pub const TOP_STITCH_STRENGTH_MULT: f64 = 1.25;

/// Returns `true` when all members of `seam` belong to the same pattern piece
/// (e.g., a longitudinal cylinder seam rolling a flat panel into a closed tube/sleeve).
pub fn is_self_seam(seam: &Seam) -> bool {
    seam.members.len() >= 2
        && seam
            .members
            .iter()
            .all(|m| m.piece_id == seam.members[0].piece_id)
}

/// Resolves `SeamConstruction::Auto` into a concrete construction method (`TopStitched`,
/// `Reversed`, or `JoinedFold`).
///
/// - Self-seams (closing a tube or sleeve onto itself) default to `Reversed` because the closed
///   tube cannot be pressed flat under a sewing machine for top-stitching.
/// - Open multi-piece seams default to `TopStitched`.
pub fn resolve_seam_construction(_project: &InflatableProject, seam: &Seam) -> SeamConstruction {
    match seam.construction {
        SeamConstruction::Auto => {
            if is_self_seam(seam) {
                SeamConstruction::Reversed
            } else {
                SeamConstruction::TopStitched
            }
        }
        explicit => explicit,
    }
}

/// Effective seam break strength in N/cm for a given material and resolved seam construction.
///
/// Returns `None` for `SeamConstruction::JoinedFold` (continuous fabric — evaluated by the cloth
/// membrane break check rather than seam rip).
pub fn effective_seam_break_n_per_cm(
    mat: &FabricMaterial,
    resolved: SeamConstruction,
) -> Option<f64> {
    match resolved {
        SeamConstruction::JoinedFold => None,
        SeamConstruction::Reversed => Some(mat.seam_break_strength_n_per_cm.max(1.0)),
        SeamConstruction::TopStitched | SeamConstruction::Auto => Some(
            (mat.seam_break_strength_n_per_cm * TOP_STITCH_STRENGTH_MULT)
                .min(mat.cloth_break_strength_n_per_cm)
                .max(1.0),
        ),
    }
}

#[derive(Debug, Clone, Copy)]
struct Rigid2D {
    cos_t: f64,
    sin_t: f64,
    tx: f64,
    ty: f64,
}

impl Rigid2D {
    /// Builds the unique proper 2D rigid transform (rotation + translation, no reflection)
    /// mapping `src0 -> dst0` and aligning `src1 - src0` with `dst1 - dst0`.
    fn from_segments(src0: Vec2, src1: Vec2, dst0: Vec2, dst1: Vec2) -> Self {
        let ang_src = (src1.y - src0.y).atan2(src1.x - src0.x);
        let ang_dst = (dst1.y - dst0.y).atan2(dst1.x - dst0.x);
        let theta = ang_dst - ang_src;
        let cos_t = theta.cos();
        let sin_t = theta.sin();
        let rx = src0.x * cos_t - src0.y * sin_t;
        let ry = src0.x * sin_t + src0.y * cos_t;
        Self {
            cos_t,
            sin_t,
            tx: dst0.x - rx,
            ty: dst0.y - ry,
        }
    }

    fn apply(self, p: Vec2) -> Vec2 {
        Vec2::new(
            p.x * self.cos_t - p.y * self.sin_t + self.tx,
            p.x * self.sin_t + p.y * self.cos_t + self.ty,
        )
    }
}

#[derive(Debug, Clone)]
pub struct JoinPlan {
    pub seam_id: String,
    pub keep_piece_idx: usize,
    pub absorb_piece_idx: usize,
    pub keep_side_index: usize,
    pub absorb_side_index: usize,
    transform: Rigid2D,
}

#[derive(Debug, Clone)]
pub struct FabricationBuildResult {
    pub project: InflatableProject,
    pub joined_count: usize,
    pub joined_seam_names: Vec<String>,
    pub warnings: Vec<String>,
}

fn segments_properly_intersect(a0: Vec2, a1: Vec2, b0: Vec2, b1: Vec2) -> bool {
    let orient = |p: Vec2, q: Vec2, r: Vec2| -> f64 {
        (q.x - p.x) * (r.y - p.y) - (q.y - p.y) * (r.x - p.x)
    };
    let eps = 1e-6;
    // Bounding box reject
    if a0.x.max(a1.x) < b0.x.min(b1.x) - eps
        || b0.x.max(b1.x) < a0.x.min(a1.x) - eps
        || a0.y.max(a1.y) < b0.y.min(b1.y) - eps
        || b0.y.max(b1.y) < a0.y.min(a1.y) - eps
    {
        return false;
    }
    let o1 = orient(a0, a1, b0);
    let o2 = orient(a0, a1, b1);
    let o3 = orient(b0, b1, a0);
    let o4 = orient(b0, b1, a1);
    (o1 * o2 < -eps) && (o3 * o4 < -eps)
}

fn outer_anchor_indices(piece: &PatternPiece) -> Vec<usize> {
    let mut anchors: Vec<usize> = piece
        .vertices
        .iter()
        .enumerate()
        .filter(|(_, v)| v.is_anchor)
        .map(|(i, _)| i)
        .collect();
    if anchors.is_empty() && !piece.vertices.is_empty() {
        anchors.push(0);
    }
    anchors
}

type SplicedBoundaries = (
    Vec<PatternVertex>,
    HashMap<usize, usize>,
    HashMap<usize, usize>,
);

/// Splices the outer boundaries of `keep` and `absorb` (already transformed by `tr`)
/// along `keep_side` and `absorb_side`.
///
/// Returns `(merged_outer_verts, keep_outer_side_map, absorb_outer_side_map)`.
fn splice_outer_boundaries(
    keep: &PatternPiece,
    keep_side_idx: usize,
    absorb: &PatternPiece,
    absorb_side_idx: usize,
    tr: Rigid2D,
) -> Option<SplicedBoundaries> {
    let ka_list = outer_anchor_indices(keep);
    let kb_list = outer_anchor_indices(absorb);
    let ka = ka_list.len();
    let kb = kb_list.len();
    if ka < 2 || kb < 2 || keep_side_idx >= ka || absorb_side_idx >= kb {
        return None;
    }
    let na = keep.vertices.len();
    let nb = absorb.vertices.len();

    let a_start = ka_list[keep_side_idx];
    let a_end = ka_list[(keep_side_idx + 1) % ka];
    let b_start = kb_list[absorb_side_idx];
    let b_end = kb_list[(absorb_side_idx + 1) % kb];

    let mut merged = Vec::with_capacity(na + nb);
    let mut keep_map = HashMap::new();
    let mut absorb_map = HashMap::new();

    // 1. Walk `keep` CCW from `a_end` around to `a_start` (exclusive of `a_start`),
    //    covering keep's `ka - 1` remaining outer sides.
    let mut cur = a_end;
    let mut guard = 0;
    loop {
        let mut v = keep.vertices[cur].clone();
        if cur == a_end {
            v.is_anchor = true;
        }
        merged.push(v);
        cur = (cur + 1) % na;
        guard += 1;
        if cur == a_start || guard > na + 1 {
            break;
        }
    }
    for step in 0..(ka - 1) {
        let old_side = (keep_side_idx + 1 + step) % ka;
        keep_map.insert(old_side, step);
    }

    // 2. Emit `a_start` (== T(b_end)) and walk `absorb` CCW strictly after `b_end` up to `b_start`
    //    (exclusive of `b_start`), covering absorb's `kb - 1` remaining outer sides.
    let mut j_start = keep.vertices[a_start].clone();
    j_start.is_anchor = true;
    merged.push(j_start);

    let mut cur_b = (b_end + 1) % nb;
    let mut guard_b = 0;
    while cur_b != b_start && guard_b <= nb + 1 {
        let src = &absorb.vertices[cur_b];
        let tp = tr.apply(Vec2::new(src.x, src.y));
        merged.push(PatternVertex {
            id: format!("j_{}_{}", absorb.id, src.id),
            x: tp.x,
            y: tp.y,
            is_anchor: src.is_anchor,
        });
        cur_b = (cur_b + 1) % nb;
        guard_b += 1;
    }
    let base_absorb = ka - 1;
    for step in 0..(kb - 1) {
        let old_side = (absorb_side_idx + 1 + step) % kb;
        absorb_map.insert(old_side, base_absorb + step);
    }

    Some((merged, keep_map, absorb_map))
}

/// Checks whether seam `seam_idx` can be flat-joined into a single continuous cut piece
/// without distortion, face-flipping, or 2D self-overlap.
pub fn check_seam_joinability(
    project: &InflatableProject,
    seam_idx: usize,
) -> Result<JoinPlan, String> {
    let seam = project
        .seams
        .get(seam_idx)
        .ok_or_else(|| "Seam not found".to_string())?;

    if seam.members.len() != 2 {
        return Err(format!(
            "Only 2-way seams can be joined ({}-way seam cannot flatten into 1 piece)",
            seam.members.len()
        ));
    }
    let m0 = &seam.members[0];
    let m1 = &seam.members[1];
    if m0.kind != SeamMemberKind::Boundary || m1.kind != SeamMemberKind::Boundary {
        return Err("Only outer boundary seams can be joined".into());
    }
    if m0.piece_id == m1.piece_id {
        return Err("Cannot join a piece to itself (tube/cylinder closing seam)".into());
    }
    if m0.reverse == m1.reverse {
        return Err(
            "Seam members share the same winding direction (joining would flip one piece face-down)"
                .into(),
        );
    }

    let idx0 = project
        .pieces
        .iter()
        .position(|p| p.id == m0.piece_id)
        .ok_or_else(|| "Missing piece for seam member 0".to_string())?;
    let idx1 = project
        .pieces
        .iter()
        .position(|p| p.id == m1.piece_id)
        .ok_or_else(|| "Missing piece for seam member 1".to_string())?;
    let p0 = &project.pieces[idx0];
    let p1 = &project.pieces[idx1];

    if p0.patch_link.is_some() || p1.patch_link.is_some() {
        return Err("Reinforcement patch seams cannot be flat-joined".into());
    }
    if p0.chamber_in != p1.chamber_in || p0.chamber_out != p1.chamber_out {
        return Err("Pieces belong to different chambers".into());
    }
    if p0.material_override != p1.material_override {
        return Err("Pieces use different fabric overrides".into());
    }

    let s0_idx = m0
        .side_index
        .ok_or_else(|| "Missing side index on seam member 0".to_string())?;
    let s1_idx = m1
        .side_index
        .ok_or_else(|| "Missing side index on seam member 1".to_string())?;
    let sides0 = get_boundary_sides(p0);
    let sides1 = get_boundary_sides(p1);
    let side0 = sides0
        .iter()
        .find(|s| s.side_index == s0_idx)
        .ok_or_else(|| "Invalid side index on seam member 0".to_string())?;
    let side1 = sides1
        .iter()
        .find(|s| s.side_index == s1_idx)
        .ok_or_else(|| "Invalid side index on seam member 1".to_string())?;

    if side0.hole_id.is_some() || side1.hole_id.is_some() {
        return Err("Hole boundary seams cannot be flat-joined".into());
    }
    if side0.is_full_loop || side1.is_full_loop {
        return Err("Closed-loop cap seams cannot be flat-joined".into());
    }

    // Keep the larger-area piece stationary (tie-break by lower index).
    let a0 = get_piece_area(p0);
    let a1 = get_piece_area(p1);
    let (keep_idx, absorb_idx, keep_side, absorb_side) = if a0 + 1e-6 >= a1 {
        (idx0, idx1, side0, side1)
    } else {
        (idx1, idx0, side1, side0)
    };
    let keep = &project.pieces[keep_idx];
    let absorb = &project.pieces[absorb_idx];

    if (keep_side.length_cm - absorb_side.length_cm).abs() > 0.30 {
        return Err(format!(
            "Seam edge lengths differ ({:.1} cm vs {:.1} cm)",
            keep_side.length_cm, absorb_side.length_cm
        ));
    }

    let k_start = keep_side.points[0];
    let k_end = *keep_side.points.last().unwrap();
    let ab_start = absorb_side.points[0];
    let ab_end = *absorb_side.points.last().unwrap();

    let chord_k = k_start.dist(k_end);
    let chord_ab = ab_start.dist(ab_end);
    if chord_k < 1e-4 || (chord_k - chord_ab).abs() > 0.30 {
        return Err("Seam chord lengths do not match".into());
    }

    // With opposite CCW winding: ab_end -> k_start and ab_start -> k_end.
    let tr = Rigid2D::from_segments(ab_end, ab_start, k_start, k_end);

    // Verify full curve congruence along the seam (rejects 3D miter/dart curvature like elbow hinges).
    let sample_k = sample_polyline(&keep_side.points, 32, false);
    let ab_rev: Vec<Vec2> = absorb_side
        .points
        .iter()
        .rev()
        .map(|&p| tr.apply(p))
        .collect();
    let sample_ab = sample_polyline(&ab_rev, 32, false);
    let mut max_dev = 0.0_f64;
    for (pa, pb) in sample_k.iter().zip(sample_ab.iter()) {
        max_dev = max_dev.max(pa.dist(*pb));
    }
    if max_dev > 0.15 {
        return Err(format!(
            "Seam edges curve apart by {:.2} cm when laid flat (3D dart/miter curvature)",
            max_dev
        ));
    }

    // Build candidate merged polygon and verify zero 2D self-overlap.
    let (merged_verts, _, _) = splice_outer_boundaries(
        keep,
        keep_side.side_index,
        absorb,
        absorb_side.side_index,
        tr,
    )
    .ok_or_else(|| "Failed to splice outer boundaries".to_string())?;
    let mpts: Vec<Vec2> = merged_verts.iter().map(|v| Vec2::new(v.x, v.y)).collect();
    let merged_signed_area = polygon_signed_area(&mpts);
    let expected_area = get_piece_area(keep) + get_piece_area(absorb);
    // Use outer polygon areas (without holes) for area-sum verification.
    let keep_outer_pts: Vec<Vec2> = keep.vertices.iter().map(|v| Vec2::new(v.x, v.y)).collect();
    let absorb_outer_pts: Vec<Vec2> = absorb
        .vertices
        .iter()
        .map(|v| tr.apply(Vec2::new(v.x, v.y)))
        .collect();
    let expected_outer_area =
        polygon_signed_area(&keep_outer_pts).abs() + polygon_signed_area(&absorb_outer_pts).abs();
    if merged_signed_area <= 0.0
        || (merged_signed_area - expected_outer_area).abs() > (expected_outer_area * 0.02 + 0.5)
    {
        let _ = expected_area;
        return Err("Joined pieces would overlap or fold back on top of each other in 2D".into());
    }

    let n = mpts.len();
    for i in 0..n {
        let a0 = mpts[i];
        let a1 = mpts[(i + 1) % n];
        for j in (i + 2)..n {
            if i == 0 && j + 1 == n {
                continue;
            }
            let b0 = mpts[j];
            let b1 = mpts[(j + 1) % n];
            if segments_properly_intersect(a0, a1, b0, b1) {
                return Err("Joined outline self-intersects in 2D".into());
            }
        }
    }

    // Also guard against one piece's centroid falling inside the other.
    let ab_cx: f64 =
        absorb_outer_pts.iter().map(|p| p.x).sum::<f64>() / (absorb_outer_pts.len().max(1) as f64);
    let ab_cy: f64 =
        absorb_outer_pts.iter().map(|p| p.y).sum::<f64>() / (absorb_outer_pts.len().max(1) as f64);
    if is_point_in_polygon(Vec2::new(ab_cx, ab_cy), &keep_outer_pts) {
        return Err("Joined pieces overlap in 2D".into());
    }

    Ok(JoinPlan {
        seam_id: seam.id.clone(),
        keep_piece_idx: keep_idx,
        absorb_piece_idx: absorb_idx,
        keep_side_index: keep_side.side_index,
        absorb_side_index: absorb_side.side_index,
        transform: tr,
    })
}

fn hole_side_count(piece: &PatternPiece) -> usize {
    let Some(holes) = &piece.holes else {
        return 0;
    };
    holes
        .iter()
        .map(|h| h.vertices.iter().filter(|v| v.is_anchor).count().max(1))
        .sum()
}

/// Coalesces pairs of adjacent collinear 2-way self-seams on `piece_id` across junction anchors
/// (e.g., `Collar Cylinder Seam` + `Proximal Cylinder Seam` becoming one continuous cylinder seam
/// once the collar and proximal tube are joined).
fn coalesce_collinear_self_seams(project: &mut InflatableProject, piece_id: &str) {
    loop {
        let Some(p_idx) = project.pieces.iter().position(|p| p.id == piece_id) else {
            return;
        };
        let piece = &project.pieces[p_idx];
        let anchors = outer_anchor_indices(piece);
        let k_outer = anchors.len();
        if k_outer < 4 {
            return;
        }
        let sides = get_boundary_sides(piece);

        // Find two distinct 2-way outer-boundary self-seams on `piece_id` whose sides are
        // adjacent and collinear across two distinct junction anchors.
        let mut merge_candidate: Option<(usize, usize, usize, usize)> = None;
        'outer: for i in 0..project.seams.len() {
            let s1 = &project.seams[i];
            if s1.members.len() != 2 || !is_self_seam(s1) || s1.members[0].piece_id != piece_id {
                continue;
            }
            if s1.members[0].kind != SeamMemberKind::Boundary
                || s1.members[1].kind != SeamMemberKind::Boundary
            {
                continue;
            }
            let (Some(a0), Some(a1)) = (s1.members[0].side_index, s1.members[1].side_index) else {
                continue;
            };
            if a0 >= k_outer || a1 >= k_outer || a0 == a1 {
                continue;
            }
            let c1 = resolve_seam_construction(project, s1);

            for j in (i + 1)..project.seams.len() {
                let s2 = &project.seams[j];
                if s2.members.len() != 2 || !is_self_seam(s2) || s2.members[0].piece_id != piece_id
                {
                    continue;
                }
                if s2.members[0].kind != SeamMemberKind::Boundary
                    || s2.members[1].kind != SeamMemberKind::Boundary
                {
                    continue;
                }
                if resolve_seam_construction(project, s2) != c1 {
                    continue;
                }
                let (Some(b0), Some(b1)) = (s2.members[0].side_index, s2.members[1].side_index)
                else {
                    continue;
                };
                if b0 >= k_outer || b1 >= k_outer || b0 == b1 {
                    continue;
                }

                // Check both pairings (b0 with a0, b1 with a1) and (b1 with a0, b0 with a1)
                for (m0_b, m1_b, rev0_b, rev1_b) in [
                    (b0, b1, s2.members[0].reverse, s2.members[1].reverse),
                    (b1, b0, s2.members[1].reverse, s2.members[0].reverse),
                ] {
                    if rev0_b != s1.members[0].reverse || rev1_b != s1.members[1].reverse {
                        continue;
                    }
                    // Determine shared junction anchor for (a0, m0_b) and (a1, m1_b).
                    let adj_anchor = |x: usize, y: usize| -> Option<(usize, usize, usize)> {
                        if (x + 1) % k_outer == y {
                            Some((y, x, y)) // junction anchor index in `anchors` is `y`; x precedes y
                        } else if (y + 1) % k_outer == x {
                            Some((x, y, x)) // junction anchor index is `x`; y precedes x
                        } else {
                            None
                        }
                    };
                    let (Some((ja, pre_a, post_a)), Some((jb, pre_b, post_b))) =
                        (adj_anchor(a0, m0_b), adj_anchor(a1, m1_b))
                    else {
                        continue;
                    };
                    if ja == jb {
                        continue;
                    }
                    // Verify continuous stitch ordering across the two junctions:
                    // if s1.members[0] precedes s2 on side 0 (in seam travel dir),
                    // then s1.members[1] must also precede s2 on side 1 (in seam travel dir).
                    let s1_before_s2_on_0 = if !s1.members[0].reverse {
                        pre_a == a0
                    } else {
                        post_a == a0
                    };
                    let s1_before_s2_on_1 = if !s1.members[1].reverse {
                        pre_b == a1
                    } else {
                        post_b == a1
                    };
                    if s1_before_s2_on_0 != s1_before_s2_on_1 {
                        continue;
                    }

                    // Check collinearity & equal seam allowance at both junctions.
                    let is_collinear_pair = |pre: usize, post: usize| -> bool {
                        let sp = &sides[pre];
                        let sn = &sides[post];
                        if sp.points.len() < 2 || sn.points.len() < 2 {
                            return false;
                        }
                        let dp = Vec2::new(
                            sp.points[sp.points.len() - 1].x - sp.points[sp.points.len() - 2].x,
                            sp.points[sp.points.len() - 1].y - sp.points[sp.points.len() - 2].y,
                        );
                        let dn = Vec2::new(
                            sn.points[1].x - sn.points[0].x,
                            sn.points[1].y - sn.points[0].y,
                        );
                        let lp = dp.x.hypot(dp.y);
                        let ln = dn.x.hypot(dn.y);
                        if lp < 1e-6 || ln < 1e-6 {
                            return false;
                        }
                        let dot = (dp.x * dn.x + dp.y * dn.y) / (lp * ln);
                        let allow_p = get_piece_side_allowance_cm(project, piece, pre);
                        let allow_n = get_piece_side_allowance_cm(project, piece, post);
                        dot >= 0.996 && (allow_p - allow_n).abs() <= 0.05
                    };

                    if is_collinear_pair(pre_a, post_a) && is_collinear_pair(pre_b, post_b) {
                        merge_candidate = Some((i, j, ja, jb));
                        break 'outer;
                    }
                }
            }
        }

        let Some((keep_seam_idx, drop_seam_idx, ja, jb)) = merge_candidate else {
            return;
        };

        // Build side-index remapping after demoting outer anchors `ja` and `jb`.
        let piece = &mut project.pieces[p_idx];
        let old_anchors = outer_anchor_indices(piece);
        let old_k = old_anchors.len();
        let kept_anchor_flags: Vec<bool> = (0..old_k).map(|idx| idx != ja && idx != jb).collect();

        // Map each old outer side `s` to the new outer side that contains it.
        // The new outer anchor list has `old_k - 2` anchors in cyclic order.
        let mut new_anchor_pos: Vec<Option<usize>> = vec![None; old_k];
        let mut next_new = 0usize;
        for idx in 0..old_k {
            if kept_anchor_flags[idx] {
                new_anchor_pos[idx] = Some(next_new);
                next_new += 1;
            }
        }
        let new_k = next_new;
        let mut side_remap: HashMap<usize, usize> = HashMap::new();
        for old_s in 0..old_k {
            // Walk backward to the nearest kept anchor (wrapping around).
            let mut cur = old_s;
            while !kept_anchor_flags[cur] {
                cur = (cur + old_k - 1) % old_k;
            }
            side_remap.insert(old_s, new_anchor_pos[cur].unwrap());
        }
        let n_hole_sides = hole_side_count(piece);
        for hs in 0..n_hole_sides {
            side_remap.insert(old_k + hs, new_k + hs);
        }

        // Demote the two junction anchors.
        piece.vertices[old_anchors[ja]].is_anchor = false;
        piece.vertices[old_anchors[jb]].is_anchor = false;

        // Remap per-side seam allowances.
        let old_allow = std::mem::take(&mut piece.side_seam_allowance_cm);
        let mut new_allow = BTreeMap::new();
        for (old_s, val) in old_allow {
            if let Some(&ns) = side_remap.get(&old_s) {
                new_allow.entry(ns).or_insert(val);
            }
        }
        piece.side_seam_allowance_cm = new_allow;

        // Remove `drop_seam_idx` and remap all seams referencing `piece_id`.
        let _ = keep_seam_idx;
        project.seams.remove(drop_seam_idx);
        for seam in &mut project.seams {
            for m in &mut seam.members {
                if m.piece_id == piece_id
                    && m.kind == SeamMemberKind::Boundary
                    && let Some(old_s) = m.side_index
                    && let Some(&ns) = side_remap.get(&old_s)
                {
                    m.side_index = Some(ns);
                }
            }
        }
    }
}

/// Joins the two pieces connected by `seam_id` in-place on `project`.
pub fn join_seam_in_place(
    project: &mut InflatableProject,
    seam_id: &str,
) -> Result<String, String> {
    let seam_idx = project
        .seams
        .iter()
        .position(|s| s.id == seam_id)
        .ok_or_else(|| format!("Seam '{seam_id}' not found"))?;
    let plan = check_seam_joinability(project, seam_idx)?;

    let seam_name = project.seams[seam_idx].name.clone();
    let keep_id = project.pieces[plan.keep_piece_idx].id.clone();
    let absorb_id = project.pieces[plan.absorb_piece_idx].id.clone();

    let keep_piece = project.pieces[plan.keep_piece_idx].clone();
    let absorb_piece = project.pieces[plan.absorb_piece_idx].clone();
    let keep_sides = get_boundary_sides(&keep_piece);
    let fold_pts = keep_sides
        .iter()
        .find(|s| s.side_index == plan.keep_side_index)
        .map(|s| s.points.clone())
        .unwrap_or_default();

    let (merged_verts, mut keep_side_map, mut absorb_side_map) = splice_outer_boundaries(
        &keep_piece,
        plan.keep_side_index,
        &absorb_piece,
        plan.absorb_side_index,
        plan.transform,
    )
    .ok_or_else(|| "Failed to splice outer boundaries".to_string())?;

    let ka = outer_anchor_indices(&keep_piece).len();
    let kb = outer_anchor_indices(&absorb_piece).len();
    let k_new = ka + kb - 2;
    let keep_hole_sides = hole_side_count(&keep_piece);
    let absorb_hole_sides = hole_side_count(&absorb_piece);
    for hs in 0..keep_hole_sides {
        keep_side_map.insert(ka + hs, k_new + hs);
    }
    for hs in 0..absorb_hole_sides {
        absorb_side_map.insert(kb + hs, k_new + keep_hole_sides + hs);
    }

    // Merge holes (transforming absorb's hole vertices).
    let mut merged_holes = keep_piece.holes.clone().unwrap_or_default();
    let mut used_hole_ids: HashSet<String> = merged_holes.iter().map(|h| h.id.clone()).collect();
    if let Some(ab_holes) = &absorb_piece.holes {
        for h in ab_holes {
            let mut hid = h.id.clone();
            if used_hole_ids.contains(&hid) {
                hid = format!("{}_{}", absorb_id, h.id);
            }
            used_hole_ids.insert(hid.clone());
            let verts = h
                .vertices
                .iter()
                .map(|v| {
                    let tp = plan.transform.apply(Vec2::new(v.x, v.y));
                    PatternVertex {
                        id: format!("j_{}_{}", absorb_id, v.id),
                        x: tp.x,
                        y: tp.y,
                        is_anchor: v.is_anchor,
                    }
                })
                .collect();
            merged_holes.push(PatternHole {
                id: hid,
                name: h.name.clone(),
                vertices: verts,
                symmetry_link: None,
            });
        }
    }

    // Merge internal lines + add dashed fold/join reference line along the eliminated seam.
    let mut merged_ilines = keep_piece.internal_lines.clone();
    let mut used_iline_ids: HashSet<String> = merged_ilines.iter().map(|l| l.id.clone()).collect();
    let mut iline_id_remap: HashMap<String, String> = HashMap::new();
    for l in &absorb_piece.internal_lines {
        let mut lid = l.id.clone();
        if used_iline_ids.contains(&lid) {
            lid = format!("{}_{}", absorb_id, l.id);
        }
        used_iline_ids.insert(lid.clone());
        iline_id_remap.insert(l.id.clone(), lid.clone());
        merged_ilines.push(InternalSewLine {
            id: lid,
            name: l.name.clone(),
            points: l.points.iter().map(|&p| plan.transform.apply(p)).collect(),
            closed: l.closed,
            point_anchors: l.point_anchors.clone(),
            is_fold_line: l.is_fold_line,
        });
    }
    if fold_pts.len() >= 2 {
        let mut fold_id = format!("join_fold_{}", plan.seam_id);
        while used_iline_ids.contains(&fold_id) {
            fold_id.push('_');
        }
        merged_ilines.push(InternalSewLine {
            id: fold_id,
            name: format!("Fold / Join ({})", seam_name.replace(" Seam", "")),
            points: fold_pts,
            closed: false,
            point_anchors: Vec::new(),
            is_fold_line: true,
        });
    }

    // Merge per-side seam allowances.
    let mut merged_allow: BTreeMap<usize, f64> = BTreeMap::new();
    for (&old_s, &val) in &keep_piece.side_seam_allowance_cm {
        if let Some(&ns) = keep_side_map.get(&old_s) {
            merged_allow.insert(ns, val);
        }
    }
    let keep_def_allow = keep_piece
        .seam_allowance_cm
        .unwrap_or(project.default_seam_allowance_cm);
    for old_s in 0..(kb + absorb_hole_sides) {
        if old_s == plan.absorb_side_index {
            continue;
        }
        if let Some(&ns) = absorb_side_map.get(&old_s) {
            if let Some(&val) = absorb_piece.side_seam_allowance_cm.get(&old_s) {
                merged_allow.insert(ns, val);
            } else if let Some(ab_def) = absorb_piece.seam_allowance_cm
                && (ab_def - keep_def_allow).abs() > 1e-4
            {
                merged_allow.insert(ns, ab_def);
            }
        }
    }

    let merged_name = if keep_piece.name == absorb_piece.name {
        format!("{} (Joined Fold)", keep_piece.name)
    } else {
        format!("{} + {}", keep_piece.name, absorb_piece.name)
    };

    let merged_piece = PatternPiece {
        id: keep_id.clone(),
        name: merged_name,
        offset_x: keep_piece.offset_x,
        offset_y: keep_piece.offset_y,
        vertices: merged_verts,
        holes: if merged_holes.is_empty() {
            None
        } else {
            Some(merged_holes)
        },
        internal_lines: merged_ilines,
        chamber_in: keep_piece.chamber_in,
        chamber_out: keep_piece.chamber_out,
        parametric: ParametricMeta::Polygon,
        symmetry_link: None,
        self_symmetry: None,
        init3d: None,
        bend_role: keep_piece.bend_role.or(absorb_piece.bend_role),
        is_base: match (keep_piece.is_base, absorb_piece.is_base) {
            (Some(true), _) | (_, Some(true)) => Some(true),
            _ => None,
        },
        grain_angle_deg: keep_piece.grain_angle_deg,
        seam_allowance_cm: keep_piece.seam_allowance_cm,
        side_seam_allowance_cm: merged_allow,
        material_override: keep_piece.material_override,
        patch_link: None,
    };

    // Apply piece replacement & remove absorbed piece.
    project.pieces[plan.keep_piece_idx] = merged_piece;
    project.pieces.remove(plan.absorb_piece_idx);

    // Clear any symmetry links targeting the removed piece.
    for p in &mut project.pieces {
        if p.symmetry_link
            .as_ref()
            .is_some_and(|l| l.target_piece_id == absorb_id || l.target_piece_id == keep_id)
        {
            p.symmetry_link = None;
        }
    }

    // Remap mounted weights from absorbed piece into keep piece.
    for w in &mut project.weights {
        if w.piece_id == absorb_id {
            let tp = plan.transform.apply(Vec2::new(w.x, w.y));
            w.piece_id = keep_id.clone();
            w.x = tp.x;
            w.y = tp.y;
        }
    }

    // Remove the joined seam and remap all remaining seams.
    project.seams.remove(seam_idx);
    for seam in &mut project.seams {
        for m in &mut seam.members {
            if m.piece_id == keep_id && m.kind == SeamMemberKind::Boundary {
                if let Some(old_s) = m.side_index
                    && let Some(&ns) = keep_side_map.get(&old_s)
                {
                    m.side_index = Some(ns);
                }
            } else if m.piece_id == absorb_id {
                m.piece_id = keep_id.clone();
                match m.kind {
                    SeamMemberKind::Boundary => {
                        if let Some(old_s) = m.side_index
                            && let Some(&ns) = absorb_side_map.get(&old_s)
                        {
                            m.side_index = Some(ns);
                        }
                    }
                    SeamMemberKind::Internal => {
                        if let Some(old_lid) = &m.internal_line_id
                            && let Some(new_lid) = iline_id_remap.get(old_lid)
                        {
                            m.internal_line_id = Some(new_lid.clone());
                        }
                    }
                }
            }
        }
    }

    // Coalesce collinear self-seams across the newly merged junctions (e.g. collar + tube cylinder seam).
    coalesce_collinear_self_seams(project, &keep_id);

    Ok(seam_name)
}

/// Nudges any pieces whose 1:1 cut outlines overlap after joining so exported plots never collide.
fn resolve_cut_overlaps_after_join(
    project: &mut InflatableProject,
    joined_piece_ids: &HashSet<String>,
) {
    if project.pieces.len() < 2 {
        return;
    }
    let gap_cm = 2.5;
    let piece_cut_box = |proj: &InflatableProject, idx: usize| -> (f64, f64, f64, f64) {
        let p = &proj.pieces[idx];
        let cut = compute_piece_cut_outline(p, proj);
        let cb = get_cut_outline_bounds(&cut);
        (
            p.offset_x + cb.min_x,
            p.offset_y + cb.min_y,
            p.offset_x + cb.max_x,
            p.offset_y + cb.max_y,
        )
    };
    let boxes_overlap = |a: (f64, f64, f64, f64), b: (f64, f64, f64, f64)| -> bool {
        a.0 < b.2 - 0.05 && b.0 < a.2 - 0.05 && a.1 < b.3 - 0.05 && b.1 < a.3 - 0.05
    };

    // Prioritize moving joined pieces if they now collide with an unjoined piece.
    let mut order: Vec<usize> = (0..project.pieces.len()).collect();
    order.sort_by_key(|&i| !joined_piece_ids.contains(&project.pieces[i].id));

    for &idx in &order {
        let b_cur = piece_cut_box(project, idx);
        let mut collides = false;
        let mut max_x_all = f64::NEG_INFINITY;
        let mut min_y_all = f64::INFINITY;
        for other in 0..project.pieces.len() {
            if other == idx {
                continue;
            }
            let b_oth = piece_cut_box(project, other);
            max_x_all = max_x_all.max(b_oth.2);
            min_y_all = min_y_all.min(b_oth.1);
            if boxes_overlap(b_cur, b_oth) {
                collides = true;
            }
        }
        if collides && max_x_all.is_finite() {
            let p = &project.pieces[idx];
            let cut = compute_piece_cut_outline(p, project);
            let cb = get_cut_outline_bounds(&cut);
            // Place cleanly to the right of all other pieces, aligned with bottom edge.
            project.pieces[idx].offset_x = (max_x_all + gap_cm) - cb.min_x;
            project.pieces[idx].offset_y = min_y_all - cb.min_y;
        }
    }
}

/// Builds a non-destructive fabrication/printing clone of `project` by merging every seam
/// marked `SeamConstruction::JoinedFold` into a single continuous cut piece with fold/reference
/// lines, coalescing collinear self-seams, and resolving any resulting cut-outline overlaps.
pub fn build_fabrication_project(project: &InflatableProject) -> FabricationBuildResult {
    let mut out = project.clone();
    let mut joined_seam_names = Vec::new();
    let mut warnings = Vec::new();
    let mut joined_piece_ids = HashSet::new();

    // Collect seam IDs explicitly marked JoinedFold in stable order.
    let target_ids: Vec<String> = project
        .seams
        .iter()
        .filter(|s| s.construction == SeamConstruction::JoinedFold)
        .map(|s| s.id.clone())
        .collect();

    for sid in target_ids {
        // Track which piece will absorb the other before joining.
        let keep_id_opt = out
            .seams
            .iter()
            .position(|s| s.id == sid)
            .and_then(|si| check_seam_joinability(&out, si).ok())
            .map(|plan| out.pieces[plan.keep_piece_idx].id.clone());

        match join_seam_in_place(&mut out, &sid) {
            Ok(sname) => {
                joined_seam_names.push(sname);
                if let Some(kid) = keep_id_opt {
                    joined_piece_ids.insert(kid);
                }
            }
            Err(reason) => {
                let sname = out
                    .seams
                    .iter()
                    .find(|s| s.id == sid)
                    .map(|s| s.name.clone())
                    .unwrap_or(sid);
                warnings.push(format!("Could not join '{sname}': {reason}"));
            }
        }
    }

    if !joined_seam_names.is_empty() {
        resolve_cut_overlaps_after_join(&mut out, &joined_piece_ids);
    }

    FabricationBuildResult {
        project: out,
        joined_count: joined_seam_names.len(),
        joined_seam_names,
        warnings,
    }
}

/// Scans `project` and returns the IDs of all seams that can be simultaneously flat-joined
/// into continuous cut pieces (respecting any seams already marked `JoinedFold`).
pub fn auto_detect_joinable_seams(project: &InflatableProject) -> Vec<String> {
    // First apply any already-marked JoinedFold seams on a working clone.
    let mut working = build_fabrication_project(project).project;
    let mut detected = Vec::new();

    let candidate_ids: Vec<String> = working
        .seams
        .iter()
        .filter(|s| s.construction != SeamConstruction::JoinedFold)
        .map(|s| s.id.clone())
        .collect();

    for sid in candidate_ids {
        let Some(si) = working.seams.iter().position(|s| s.id == sid) else {
            continue;
        };
        if check_seam_joinability(&working, si).is_ok()
            && join_seam_in_place(&mut working, &sid).is_ok()
        {
            detected.push(sid);
        }
    }

    detected
}
