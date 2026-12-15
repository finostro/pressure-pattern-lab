use std::collections::HashSet;

use crate::model::geometry::*;
use crate::model::presets::SEAM_COLORS;
use crate::model::types::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PatchShape {
    Rectangle,
    Octagon,
    Oval,
}

impl PatchShape {
    pub fn label(self) -> &'static str {
        match self {
            Self::Rectangle => "Rect",
            Self::Octagon => "Octagon",
            Self::Oval => "Oval",
        }
    }
}

pub type PatchStitchPattern = PatchStitchKind;

#[derive(Debug, Clone)]
pub struct PatchSpec {
    pub shape: PatchShape,
    pub stitch: PatchStitchPattern,
    /// Width along the seam (or local X for interior patches), in cm.
    pub width_cm: f64,
    /// Total height across the seam (half into each side; or local Y for interior), in cm.
    pub height_cm: f64,
    /// Rotation angle in degrees (used for single-piece interior patches).
    pub angle_deg: f64,
    /// Optional fabric override (`None` = use project material).
    pub material_override: Option<FabricMaterial>,
    /// Optional per-piece seam allowance override in cm (`Some(0.0)` = cut flush for top-stitched patches).
    pub seam_allowance_cm: Option<f64>,
    /// Optional custom piece name.
    pub name: Option<String>,
}

impl Default for PatchSpec {
    fn default() -> Self {
        Self {
            shape: PatchShape::Rectangle,
            stitch: PatchStitchKind::BoxX,
            width_cm: 5.0,
            height_cm: 8.0,
            angle_deg: 0.0,
            material_override: None,
            seam_allowance_cm: Some(0.0),
            name: None,
        }
    }
}

/// Visual preview footprint for one host piece (in that piece's local 2D coordinates).
#[derive(Debug, Clone)]
pub struct PatchHostFootprint {
    pub piece_id: String,
    /// Closed outline polygon (in piece-local cm) for shaded preview fill.
    pub outline: Vec<Vec2>,
    /// Stitch lines (open polylines in piece-local cm) for preview stroke.
    pub stitch_lines: Vec<Vec<Vec2>>,
    /// True if all corners lie inside the host piece polygon.
    pub fits_inside: bool,
}

/// Complete placement preview for either a seam-bridging or single-piece reinforcement patch.
#[derive(Debug, Clone)]
pub struct PatchPlacementPreview {
    pub is_bridge: bool,
    pub seam_name: Option<String>,
    pub footprints: Vec<PatchHostFootprint>,
    pub effective_width_cm: f64,
    pub effective_height_cm: f64,
    pub(crate) bridge_plan: Option<SeamBridgePlan>,
    pub(crate) interior_plan: Option<InteriorPatchPlan>,
}

#[derive(Debug, Clone)]
pub(crate) struct SeamBridgePlan {
    pub bridged_seam_id: String,
    pub piece_a_id: String,
    pub side_a_index: usize,
    pub side_a_reverse: bool,
    pub piece_b_id: String,
    pub side_b_index: usize,
    pub side_b_reverse: bool,
    pub a_pts: [Vec2; 4], // [a0(seam L), a1(in L), a2(in R), a3(seam R)]
    pub b_pts: [Vec2; 4], // [b0(seam L), b1(in L), b2(in R), b3(seam R)]
    pub a_mid: Vec2,      // midpoint on seam A
    pub width_cm: f64,
    pub h_a_cm: f64,
    pub h_b_cm: f64,
}

#[derive(Debug, Clone)]
pub(crate) struct InteriorPatchPlan {
    pub piece_id: String,
    pub center_local: Vec2,
    pub host_outline_pts: Vec<(Vec2, bool)>,
}

/// Result of applying a reinforcement patch to a project.
#[derive(Debug, Clone)]
pub struct AppliedPatchResult {
    pub patch_piece_id: String,
    pub patch_name: String,
    pub seams_created: usize,
    pub host_piece_ids: Vec<String>,
}

/// Sample a point at arc-length fraction `t` in `[0, 1]` along a polyline.
fn sample_polyline_at_frac(pts: &[Vec2], t: f64) -> Vec2 {
    if pts.is_empty() {
        return Vec2::new(0.0, 0.0);
    }
    if pts.len() == 1 {
        return pts[0];
    }
    let total = polyline_length(pts);
    if total <= 1e-12 {
        return pts[0];
    }
    let target = t.clamp(0.0, 1.0) * total;
    let mut acc = 0.0;
    for w in pts.windows(2) {
        let seg = w[0].dist(w[1]);
        if acc + seg >= target || seg <= 1e-12 {
            let local_t = if seg > 1e-12 {
                ((target - acc) / seg).clamp(0.0, 1.0)
            } else {
                0.0
            };
            return Vec2::new(
                w[0].x + (w[1].x - w[0].x) * local_t,
                w[0].y + (w[1].y - w[0].y) * local_t,
            );
        }
        acc += seg;
    }
    *pts.last().unwrap()
}

/// Project `pt` onto polyline `pts` and return its normalized arc-length fraction in `[0, 1]`.
fn project_point_to_polyline_frac(pts: &[Vec2], pt: Vec2) -> f64 {
    if pts.len() < 2 {
        return 0.0;
    }
    let total = polyline_length(pts);
    if total <= 1e-12 {
        return 0.0;
    }
    let mut acc = 0.0;
    let mut best_d2 = f64::INFINITY;
    let mut best_s = 0.0;
    for w in pts.windows(2) {
        let (a, b) = (w[0], w[1]);
        let dx = b.x - a.x;
        let dy = b.y - a.y;
        let l2 = dx * dx + dy * dy;
        let t = if l2 > 1e-12 {
            (((pt.x - a.x) * dx + (pt.y - a.y) * dy) / l2).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let px = a.x + dx * t;
        let py = a.y + dy * t;
        let d2 = (pt.x - px).powi(2) + (pt.y - py).powi(2);
        let seg = l2.sqrt();
        if d2 < best_d2 {
            best_d2 = d2;
            best_s = acc + seg * t;
        }
        acc += seg;
    }
    (best_s / total).clamp(0.0, 1.0)
}

/// Determine the unit inward normal into `piece` perpendicular to chord `p_left -> p_right`,
/// tested around `p_mid`.
fn inward_normal_for_piece(piece: &PatternPiece, p_left: Vec2, p_mid: Vec2, p_right: Vec2) -> Vec2 {
    let dx = p_right.x - p_left.x;
    let dy = p_right.y - p_left.y;
    let len = dx.hypot(dy).max(1e-9);
    let n1 = Vec2::new(-dy / len, dx / len);
    let n2 = Vec2::new(dy / len, -dx / len);
    let poly: Vec<Vec2> = piece.vertices.iter().map(|v| Vec2::new(v.x, v.y)).collect();
    for eps in [0.15, 0.5, 1.5, 0.03] {
        let in1 = is_point_in_polygon(Vec2::new(p_mid.x + n1.x * eps, p_mid.y + n1.y * eps), &poly);
        let in2 = is_point_in_polygon(Vec2::new(p_mid.x + n2.x * eps, p_mid.y + n2.y * eps), &poly);
        if in1 && !in2 {
            return n1;
        }
        if in2 && !in1 {
            return n2;
        }
    }
    let c = get_piece_centroid(piece);
    let to_c = Vec2::new(c.x - p_mid.x, c.y - p_mid.y);
    if to_c.x * n1.x + to_c.y * n1.y >= 0.0 {
        n1
    } else {
        n2
    }
}

/// Clamp inward depth `h` so both `p_left + n * h` and `p_right + n * h` remain inside `piece`.
fn fit_inward_depth(
    piece: &PatternPiece,
    p_left: Vec2,
    p_right: Vec2,
    normal: Vec2,
    desired_h: f64,
) -> (f64, bool) {
    let poly: Vec<Vec2> = piece.vertices.iter().map(|v| Vec2::new(v.x, v.y)).collect();
    let test = |h: f64| -> bool {
        let a = Vec2::new(p_left.x + normal.x * h, p_left.y + normal.y * h);
        let b = Vec2::new(p_right.x + normal.x * h, p_right.y + normal.y * h);
        let m = Vec2::new((a.x + b.x) * 0.5, (a.y + b.y) * 0.5);
        is_point_in_polygon(a, &poly)
            && is_point_in_polygon(b, &poly)
            && is_point_in_polygon(m, &poly)
    };
    if test(desired_h) {
        return (desired_h, true);
    }
    let mut lo = 0.25_f64.min(desired_h);
    let mut hi = desired_h;
    for _ in 0..14 {
        let mid = 0.5 * (lo + hi);
        if test(mid) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    (lo.max(0.5), false)
}

/// Find the best seam partner for a boundary side `(piece_id, side_index)`.
/// Returns `(seam_id, seam_name, member_a, member_b)`.
pub fn find_seam_bridge_partner(
    project: &InflatableProject,
    piece_id: &str,
    side_index: usize,
) -> Option<(String, String, SeamMember, SeamMember)> {
    let mut best: Option<(i32, String, String, SeamMember, SeamMember)> = None;
    let piece_a = project.pieces.iter().find(|p| p.id == piece_id)?;

    for seam in &project.seams {
        let Some(ma) = seam.members.iter().find(|m| {
            m.piece_id == piece_id
                && m.kind == SeamMemberKind::Boundary
                && m.side_index == Some(side_index)
        }) else {
            continue;
        };
        for mb in &seam.members {
            if mb.kind != SeamMemberKind::Boundary {
                continue;
            }
            if mb.piece_id == piece_id && mb.side_index == Some(side_index) {
                continue;
            }
            let Some(pb) = project.pieces.iter().find(|p| p.id == mb.piece_id) else {
                continue;
            };
            if pb.chamber_in.is_none() && pb.chamber_out.is_none() {
                continue;
            }
            let is_divider_b = pb.chamber_in.is_some() && pb.chamber_out.is_some();
            let same_chamber = piece_a.chamber_in.is_some() && piece_a.chamber_in == pb.chamber_in;
            let diff_piece = pb.id != piece_a.id;
            let score = (if !is_divider_b { 100 } else { 0 })
                + (if diff_piece { 20 } else { 0 })
                + (if same_chamber { 10 } else { 0 });
            if best.as_ref().is_none_or(|b| score > b.0) {
                best = Some((
                    score,
                    seam.id.clone(),
                    seam.name.clone(),
                    ma.clone(),
                    mb.clone(),
                ));
            }
        }
    }
    best.map(|(_, sid, name, ma, mb)| (sid, name, ma, mb))
}

/// Compute a live preview for a seam-bridging reinforcement patch centered at `frac` along
/// `(piece_id, side_index)`. Returns `None` if that edge is not part of a boundary-to-boundary seam.
pub fn compute_seam_bridge_preview(
    project: &InflatableProject,
    piece_id: &str,
    side_index: usize,
    frac: f64,
    spec: &PatchSpec,
) -> Option<PatchPlacementPreview> {
    let (bridged_seam_id, seam_name, ma, mb) =
        find_seam_bridge_partner(project, piece_id, side_index)?;
    let piece_a = project.pieces.iter().find(|p| p.id == ma.piece_id)?;
    let piece_b = project.pieces.iter().find(|p| p.id == mb.piece_id)?;

    let sides_a = get_boundary_sides(piece_a);
    let sides_b = get_boundary_sides(piece_b);
    let side_a_idx = ma.side_index?;
    let side_b_idx = mb.side_index?;
    let side_a = sides_a.iter().find(|s| s.side_index == side_a_idx)?;
    let side_b = sides_b.iter().find(|s| s.side_index == side_b_idx)?;

    let mut pts_a = side_a.points.clone();
    if ma.reverse {
        pts_a.reverse();
    }
    let mut pts_b = side_b.points.clone();
    if mb.reverse {
        pts_b.reverse();
    }

    let len_a = polyline_length(&pts_a);
    let len_b = polyline_length(&pts_b);
    let seam_len = len_a.min(len_b);
    if seam_len < 0.8 {
        return None;
    }

    let seam_frac = if ma.reverse {
        1.0 - frac.clamp(0.0, 1.0)
    } else {
        frac.clamp(0.0, 1.0)
    };

    let eff_w = spec
        .width_cm
        .clamp(1.0, (seam_len - 0.05).max(1.0))
        .min(seam_len);
    let half_t = (0.5 * eff_w / seam_len).clamp(0.0, 0.5);
    let center_t = seam_frac.clamp(half_t, 1.0 - half_t);
    let t0 = (center_t - half_t).clamp(0.0, 1.0);
    let t1 = (center_t + half_t).clamp(0.0, 1.0);
    let tm = 0.5 * (t0 + t1);

    let a0 = sample_polyline_at_frac(&pts_a, t0);
    let a_mid = sample_polyline_at_frac(&pts_a, tm);
    let a3 = sample_polyline_at_frac(&pts_a, t1);
    let b0 = sample_polyline_at_frac(&pts_b, t0);
    let b_mid = sample_polyline_at_frac(&pts_b, tm);
    let b3 = sample_polyline_at_frac(&pts_b, t1);

    let na = inward_normal_for_piece(piece_a, a0, a_mid, a3);
    let nb = inward_normal_for_piece(piece_b, b0, b_mid, b3);

    let half_h = (spec.height_cm * 0.5).clamp(0.75, 40.0);
    let (h_a, fits_a) = fit_inward_depth(piece_a, a0, a3, na, half_h);
    let (h_b, fits_b) = fit_inward_depth(piece_b, b0, b3, nb, half_h);

    let a1 = Vec2::new(a0.x + na.x * h_a, a0.y + na.y * h_a);
    let a2 = Vec2::new(a3.x + na.x * h_a, a3.y + na.y * h_a);
    let b1 = Vec2::new(b0.x + nb.x * h_b, b0.y + nb.y * h_b);
    let b2 = Vec2::new(b3.x + nb.x * h_b, b3.y + nb.y * h_b);

    let chord_w = 0.5 * (a0.dist(a3) + b0.dist(b3));
    if chord_w < 0.4 {
        return None;
    }

    let build_host_stitch_lines =
        |p0: Vec2, p1: Vec2, p2: Vec2, p3: Vec2, pm: Vec2| -> Vec<Vec<Vec2>> {
            let mut lines = vec![vec![p0, p1, p2, p3]];
            match spec.stitch {
                PatchStitchKind::BoxX => {
                    lines.push(vec![p1, pm]);
                    lines.push(vec![p2, pm]);
                }
                PatchStitchKind::Cross => {
                    let outer_mid = Vec2::new(0.5 * (p1.x + p2.x), 0.5 * (p1.y + p2.y));
                    let left_mid = Vec2::new(0.5 * (p0.x + p1.x), 0.5 * (p0.y + p1.y));
                    let right_mid = Vec2::new(0.5 * (p3.x + p2.x), 0.5 * (p3.y + p2.y));
                    lines.push(vec![outer_mid, pm]);
                    lines.push(vec![left_mid, right_mid]);
                }
                PatchStitchKind::PerimeterOnly => {}
            }
            lines
        };

    let fp_a = PatchHostFootprint {
        piece_id: piece_a.id.clone(),
        outline: vec![a0, a1, a2, a3],
        stitch_lines: build_host_stitch_lines(a0, a1, a2, a3, a_mid),
        fits_inside: fits_a,
    };
    let fp_b = PatchHostFootprint {
        piece_id: piece_b.id.clone(),
        outline: vec![b0, b1, b2, b3],
        stitch_lines: build_host_stitch_lines(b0, b1, b2, b3, b_mid),
        fits_inside: fits_b,
    };

    Some(PatchPlacementPreview {
        is_bridge: true,
        seam_name: Some(seam_name),
        footprints: vec![fp_a, fp_b],
        effective_width_cm: chord_w,
        effective_height_cm: h_a + h_b,
        bridge_plan: Some(SeamBridgePlan {
            bridged_seam_id,
            piece_a_id: piece_a.id.clone(),
            side_a_index: side_a_idx,
            side_a_reverse: ma.reverse,
            piece_b_id: piece_b.id.clone(),
            side_b_index: side_b_idx,
            side_b_reverse: mb.reverse,
            a_pts: [a0, a1, a2, a3],
            b_pts: [b0, b1, b2, b3],
            a_mid,
            width_cm: chord_w,
            h_a_cm: h_a,
            h_b_cm: h_b,
        }),
        interior_plan: None,
    })
}

/// Compute a live preview for a single-piece interior reinforcement patch centered at `center_local`
/// inside `piece_id`.
pub fn compute_interior_patch_preview(
    project: &InflatableProject,
    piece_id: &str,
    center_local: Vec2,
    spec: &PatchSpec,
) -> Option<PatchPlacementPreview> {
    let piece = project.pieces.iter().find(|p| p.id == piece_id)?;
    let w = spec.width_cm.clamp(1.0, 80.0);
    let h = spec.height_cm.clamp(1.0, 80.0);
    let hw = w * 0.5;
    let hh = h * 0.5;

    let raw_local: Vec<(Vec2, bool)> = match spec.shape {
        PatchShape::Rectangle => vec![
            (Vec2::new(-hw, -hh), true),
            (Vec2::new(hw, -hh), true),
            (Vec2::new(hw, hh), true),
            (Vec2::new(-hw, hh), true),
        ],
        PatchShape::Octagon => {
            let c = (w.min(h) * 0.25).clamp(0.3, hw.min(hh) * 0.45);
            vec![
                (Vec2::new(-hw + c, -hh), true),
                (Vec2::new(hw - c, -hh), true),
                (Vec2::new(hw, -hh + c), true),
                (Vec2::new(hw, hh - c), true),
                (Vec2::new(hw - c, hh), true),
                (Vec2::new(-hw + c, hh), true),
                (Vec2::new(-hw, hh - c), true),
                (Vec2::new(-hw, -hh + c), true),
            ]
        }
        PatchShape::Oval => {
            let segs = 16usize;
            (0..segs)
                .map(|i| {
                    let a = 2.0 * std::f64::consts::PI * (i as f64) / (segs as f64);
                    (Vec2::new(hw * a.cos(), hh * a.sin()), i == 0)
                })
                .collect()
        }
    };

    let rad = spec.angle_deg.to_radians();
    let (cos_a, sin_a) = (rad.cos(), rad.sin());
    let to_host = |p: Vec2| -> Vec2 {
        Vec2::new(
            center_local.x + p.x * cos_a - p.y * sin_a,
            center_local.y + p.x * sin_a + p.y * cos_a,
        )
    };

    let host_outline_pts: Vec<(Vec2, bool)> =
        raw_local.iter().map(|&(p, a)| (to_host(p), a)).collect();

    let piece_poly: Vec<Vec2> = piece.vertices.iter().map(|v| Vec2::new(v.x, v.y)).collect();
    let fits_inside = host_outline_pts
        .iter()
        .all(|&(pt, _)| is_point_in_polygon(pt, &piece_poly));

    let host_pts_only: Vec<Vec2> = host_outline_pts.iter().map(|&(p, _)| p).collect();
    let host_anchors: Vec<bool> = host_outline_pts.iter().map(|&(_, a)| a).collect();
    let host_stitches = compute_interior_stitch_lines(&host_pts_only, &host_anchors, spec.stitch);
    let c_host = points_centroid(&host_pts_only);
    let stitch_pairs: Vec<(Vec<Vec2>, Vec<Vec2>)> = host_stitches
        .into_iter()
        .map(|hpts| {
            let ppts = hpts
                .iter()
                .map(|p| Vec2::new(p.x - c_host.x, p.y - c_host.y))
                .collect();
            (ppts, hpts)
        })
        .collect();

    let mut preview_lines: Vec<Vec<Vec2>> = Vec::new();
    let mut closed_ring = host_pts_only.clone();
    if let Some(&first) = closed_ring.first() {
        closed_ring.push(first);
    }
    preview_lines.push(closed_ring);
    for (_, hline) in &stitch_pairs {
        preview_lines.push(hline.clone());
    }

    let fp = PatchHostFootprint {
        piece_id: piece.id.clone(),
        outline: host_pts_only,
        stitch_lines: preview_lines,
        fits_inside,
    };

    Some(PatchPlacementPreview {
        is_bridge: false,
        seam_name: None,
        footprints: vec![fp],
        effective_width_cm: w,
        effective_height_cm: h,
        bridge_plan: None,
        interior_plan: Some(InteriorPatchPlan {
            piece_id: piece.id.clone(),
            center_local,
            host_outline_pts,
        }),
    })
}

fn find_non_overlapping_offset(
    project: &InflatableProject,
    piece: &PatternPiece,
    near_world: Vec2,
) -> (f64, f64) {
    let b = get_piece_bounds(piece);
    let cx = (b.min_x + b.max_x) * 0.5;
    let cy = (b.min_y + b.max_y) * 0.5;
    let step_x = b.width.max(4.0) + 2.5;
    let step_y = b.height.max(4.0) + 2.5;

    let overlaps_any = |ox: f64, oy: f64| -> bool {
        let a_min_x = ox + b.min_x;
        let a_max_x = ox + b.max_x;
        let a_min_y = oy + b.min_y;
        let a_max_y = oy + b.max_y;
        project.pieces.iter().any(|other| {
            let ob = get_piece_bounds(other);
            let b_min_x = other.offset_x + ob.min_x;
            let b_max_x = other.offset_x + ob.max_x;
            let b_min_y = other.offset_y + ob.min_y;
            let b_max_y = other.offset_y + ob.max_y;
            a_min_x < b_max_x + 1.0
                && a_max_x + 1.0 > b_min_x
                && a_min_y < b_max_y + 1.0
                && a_max_y + 1.0 > b_min_y
        })
    };

    let max_proj_x = project
        .pieces
        .iter()
        .map(|p| p.offset_x + get_piece_bounds(p).max_x)
        .fold(near_world.x, f64::max);
    let start_x = (max_proj_x + 3.0 - b.min_x).round();
    let start_y = (near_world.y - cy).round();
    for row in 0..8 {
        for col in 0..8 {
            let ox = start_x + (col as f64) * step_x;
            let oy = start_y + (row as f64) * step_y;
            if !overlaps_any(ox, oy) {
                return (ox, oy);
            }
        }
    }
    (start_x - cx, start_y)
}

fn next_patch_number(project: &InflatableProject) -> usize {
    project
        .pieces
        .iter()
        .filter(|p| p.chamber_in.is_none() && p.chamber_out.is_none())
        .count()
        + 1
}

/// Apply a computed `PatchPlacementPreview` directly into `project`, creating the linked
/// reinforcement patch piece, host internal sew lines, and all 2-way seams.
pub fn apply_patch_preview(
    project: &mut InflatableProject,
    preview: &PatchPlacementPreview,
    spec: &PatchSpec,
) -> Option<AppliedPatchResult> {
    if let Some(plan) = &preview.bridge_plan {
        return apply_seam_bridge_plan(project, plan, spec);
    }
    if let Some(plan) = &preview.interior_plan {
        return apply_interior_plan(project, plan, spec);
    }
    None
}

fn push_two_way_seam(
    project: &mut InflatableProject,
    name: String,
    m0: SeamMember,
    m1: SeamMember,
) {
    let color = SEAM_COLORS[project.seams.len() % SEAM_COLORS.len()].to_string();
    project.seams.push(Seam {
        id: gen_id("seam"),
        name,
        members: vec![m0, m1],
        lock_length: project.global_lock_seam_lengths,
        color,
        fold_hint: SeamFoldHint::Auto,
        construction: SeamConstruction::Auto,
        symmetry: crate::model::types::SeamSymmetryMode::Off,
    });
}

fn apply_seam_bridge_plan(
    project: &mut InflatableProject,
    plan: &SeamBridgePlan,
    spec: &PatchSpec,
) -> Option<AppliedPatchResult> {
    let patch_num = next_patch_number(project);
    let patch_name = spec
        .name
        .clone()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| format!("Reinforcement Patch {patch_num}"));

    let patch_id = gen_id("patch");

    // 1. Add U-shaped 3-segment internal sew outlines on Host A and Host B
    let il_a_id = {
        let pa = project
            .pieces
            .iter_mut()
            .find(|p| p.id == plan.piece_a_id)?;
        add_internal_sew_line_ex(
            pa,
            format!("{patch_name} Outline"),
            plan.a_pts.to_vec(),
            false,
            vec![true, true, true, true],
        )
    };
    let il_b_id = {
        let pb = project
            .pieces
            .iter_mut()
            .find(|p| p.id == plan.piece_b_id)?;
        add_internal_sew_line_ex(
            pb,
            format!("{patch_name} Outline"),
            plan.b_pts.to_vec(),
            false,
            vec![true, true, true, true],
        )
    };

    // 2. Create placeholder patch piece with its live PatchLink, then let the canonical sync
    //    engine build exact vertices, stitch lines, and seams (single source of truth!).
    let w = plan.width_cm;
    let ha = plan.h_a_cm;
    let hb = plan.h_b_cm;
    let mut patch_piece = PatternPiece {
        id: patch_id.clone(),
        name: patch_name.clone(),
        offset_x: 0.0,
        offset_y: 0.0,
        vertices: vec![
            PatternVertex {
                id: gen_id("v"),
                x: 0.0,
                y: 0.0,
                is_anchor: true,
            },
            PatternVertex {
                id: gen_id("v"),
                x: 0.0,
                y: -ha,
                is_anchor: true,
            },
            PatternVertex {
                id: gen_id("v"),
                x: w,
                y: -ha,
                is_anchor: true,
            },
            PatternVertex {
                id: gen_id("v"),
                x: w,
                y: 0.0,
                is_anchor: true,
            },
            PatternVertex {
                id: gen_id("v"),
                x: w,
                y: hb,
                is_anchor: true,
            },
            PatternVertex {
                id: gen_id("v"),
                x: 0.0,
                y: hb,
                is_anchor: true,
            },
        ],
        holes: None,
        internal_lines: Vec::new(),
        chamber_in: None,
        chamber_out: None,
        parametric: ParametricMeta::Polygon,
        symmetry_link: None,
        self_symmetry: None,
        init3d: None,
        bend_role: None,
        is_base: None,
        grain_angle_deg: None,
        seam_allowance_cm: spec.seam_allowance_cm,
        side_seam_allowance_cm: std::collections::BTreeMap::new(),
        material_override: spec.material_override.clone(),
        patch_link: Some(PatchLink::SeamBridge {
            bridged_seam_id: plan.bridged_seam_id.clone(),
            piece_a_id: plan.piece_a_id.clone(),
            side_a_index: plan.side_a_index,
            side_a_reverse: plan.side_a_reverse,
            outline_a_line_id: il_a_id,
            stitch_a_line_ids: Vec::new(),
            piece_b_id: plan.piece_b_id.clone(),
            side_b_index: plan.side_b_index,
            side_b_reverse: plan.side_b_reverse,
            outline_b_line_id: il_b_id,
            stitch_b_line_ids: Vec::new(),
            patch_stitch_a_line_ids: Vec::new(),
            patch_stitch_b_line_ids: Vec::new(),
            stitch: spec.stitch,
        }),
    };

    let near_world = project
        .pieces
        .iter()
        .find(|p| p.id == plan.piece_a_id)
        .map(|p| Vec2::new(p.offset_x + plan.a_mid.x, p.offset_y + plan.a_mid.y))
        .unwrap_or(Vec2::new(0.0, 0.0));
    let (ox, oy) = find_non_overlapping_offset(project, &patch_piece, near_world);
    patch_piece.offset_x = ox;
    patch_piece.offset_y = oy;

    let seams_before = project.seams.len();
    project.pieces.push(patch_piece);
    sync_seam_bridge_from_hosts(project, &patch_id, Some(&plan.piece_a_id), true);
    let seams_created = project.seams.len().saturating_sub(seams_before);

    let mut hosts = vec![plan.piece_a_id.clone()];
    if plan.piece_b_id != plan.piece_a_id {
        hosts.push(plan.piece_b_id.clone());
    }

    Some(AppliedPatchResult {
        patch_piece_id: patch_id,
        patch_name,
        seams_created,
        host_piece_ids: hosts,
    })
}

fn apply_interior_plan(
    project: &mut InflatableProject,
    plan: &InteriorPatchPlan,
    spec: &PatchSpec,
) -> Option<AppliedPatchResult> {
    let patch_num = next_patch_number(project);
    let patch_name = spec
        .name
        .clone()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| format!("Reinforcement Patch {patch_num}"));

    let patch_id = gen_id("patch");
    let host_pts: Vec<Vec2> = plan.host_outline_pts.iter().map(|&(p, _)| p).collect();
    let host_anchors: Vec<bool> = plan.host_outline_pts.iter().map(|&(_, a)| a).collect();
    let c_host = points_centroid(&host_pts);

    let vertices: Vec<PatternVertex> = plan
        .host_outline_pts
        .iter()
        .map(|&(pt, is_anchor)| PatternVertex {
            id: gen_id("v"),
            x: pt.x - c_host.x,
            y: pt.y - c_host.y,
            is_anchor,
        })
        .collect();

    let host_outline_il_id = {
        let host = project.pieces.iter_mut().find(|p| p.id == plan.piece_id)?;
        add_internal_sew_line_ex(
            host,
            format!("{patch_name} Outline"),
            host_pts,
            true,
            host_anchors,
        )
    };

    let mut patch_piece = PatternPiece {
        id: patch_id.clone(),
        name: patch_name.clone(),
        offset_x: 0.0,
        offset_y: 0.0,
        vertices,
        holes: None,
        internal_lines: Vec::new(),
        chamber_in: None,
        chamber_out: None,
        parametric: ParametricMeta::Polygon,
        symmetry_link: None,
        self_symmetry: None,
        init3d: None,
        bend_role: None,
        is_base: None,
        grain_angle_deg: None,
        seam_allowance_cm: spec.seam_allowance_cm,
        side_seam_allowance_cm: std::collections::BTreeMap::new(),
        material_override: spec.material_override.clone(),
        patch_link: Some(PatchLink::Interior {
            host_piece_id: plan.piece_id.clone(),
            host_outline_line_id: host_outline_il_id,
            stitch: spec.stitch,
            host_stitch_line_ids: Vec::new(),
            patch_stitch_line_ids: Vec::new(),
        }),
    };

    let near_world = project
        .pieces
        .iter()
        .find(|p| p.id == plan.piece_id)
        .map(|p| {
            Vec2::new(
                p.offset_x + plan.center_local.x,
                p.offset_y + plan.center_local.y,
            )
        })
        .unwrap_or(Vec2::new(0.0, 0.0));
    let (ox, oy) = find_non_overlapping_offset(project, &patch_piece, near_world);
    patch_piece.offset_x = ox;
    patch_piece.offset_y = oy;

    let seams_before = project.seams.len();
    project.pieces.push(patch_piece);
    sync_interior_from_host(project, &patch_id, true);
    let seams_created = project.seams.len().saturating_sub(seams_before);

    Some(AppliedPatchResult {
        patch_piece_id: patch_id,
        patch_name,
        seams_created,
        host_piece_ids: vec![plan.piece_id.clone()],
    })
}

// ============================================================================
// Live Patch <-> Host Cloth Synchronization Engine
// ============================================================================

fn points_centroid(pts: &[Vec2]) -> Vec2 {
    if pts.is_empty() {
        return Vec2::new(0.0, 0.0);
    }
    let inv = 1.0 / (pts.len() as f64);
    let (sx, sy) = pts
        .iter()
        .fold((0.0, 0.0), |(ax, ay), p| (ax + p.x, ay + p.y));
    Vec2::new(sx * inv, sy * inv)
}

/// Ray-cast from `origin` along unit vector `dir` against closed polygon `poly`;
/// returns the furthest positive ray intersection point (falling back to bounding projection).
fn ray_polygon_hit(origin: Vec2, dir: Vec2, poly: &[Vec2]) -> Vec2 {
    let n = poly.len();
    let mut best_t = 0.0_f64;
    let mut found = false;
    for i in 0..n {
        let a = poly[i];
        let b = poly[(i + 1) % n];
        let ex = b.x - a.x;
        let ey = b.y - a.y;
        let denom = dir.x * ey - dir.y * ex;
        if denom.abs() < 1e-12 {
            continue;
        }
        let rx = a.x - origin.x;
        let ry = a.y - origin.y;
        let t = (rx * ey - ry * ex) / denom;
        let u = (rx * dir.y - ry * dir.x) / denom;
        if t > 1e-6 && (-1e-6..=1.0 + 1e-6).contains(&u) && (!found || t < best_t) {
            best_t = t;
            found = true;
        }
    }
    if found {
        Vec2::new(origin.x + dir.x * best_t, origin.y + dir.y * best_t)
    } else {
        // Fallback: furthest projection along `dir`
        let proj = poly
            .iter()
            .map(|p| (p.x - origin.x) * dir.x + (p.y - origin.y) * dir.y)
            .fold(0.0_f64, f64::max);
        Vec2::new(origin.x + dir.x * proj, origin.y + dir.y * proj)
    }
}

/// Compute derived internal stitch lines (Box-X / Cross) for an arbitrary closed interior polygon.
fn compute_interior_stitch_lines(
    pts: &[Vec2],
    anchors: &[bool],
    stitch: PatchStitchKind,
) -> Vec<Vec<Vec2>> {
    if pts.len() < 3 || stitch == PatchStitchKind::PerimeterOnly {
        return Vec::new();
    }
    let anchor_idxs: Vec<usize> = if anchors.len() == pts.len() {
        anchors
            .iter()
            .enumerate()
            .filter_map(|(i, &a)| if a { Some(i) } else { None })
            .collect()
    } else {
        Vec::new()
    };

    // Exact quad corners/midpoints for 4-anchor polygons (rectangles, trapezoids, kites)
    if anchor_idxs.len() == 4 {
        let a0 = pts[anchor_idxs[0]];
        let a1 = pts[anchor_idxs[1]];
        let a2 = pts[anchor_idxs[2]];
        let a3 = pts[anchor_idxs[3]];
        return match stitch {
            PatchStitchKind::BoxX => vec![vec![a0, a2], vec![a1, a3]],
            PatchStitchKind::Cross => {
                let m01 = Vec2::new(0.5 * (a0.x + a1.x), 0.5 * (a0.y + a1.y));
                let m12 = Vec2::new(0.5 * (a1.x + a2.x), 0.5 * (a1.y + a2.y));
                let m23 = Vec2::new(0.5 * (a2.x + a3.x), 0.5 * (a2.y + a3.y));
                let m30 = Vec2::new(0.5 * (a3.x + a0.x), 0.5 * (a3.y + a0.y));
                vec![vec![m30, m12], vec![m01, m23]]
            }
            PatchStitchKind::PerimeterOnly => Vec::new(),
        };
    }

    // General polygon / octagon / oval: principal-axis ray chords
    let c = points_centroid(pts);
    let (mut cxx, mut cxy, mut cyy) = (0.0, 0.0, 0.0);
    for p in pts {
        let dx = p.x - c.x;
        let dy = p.y - c.y;
        cxx += dx * dx;
        cxy += dx * dy;
        cyy += dy * dy;
    }
    let theta = if (cxx - cyy).hypot(2.0 * cxy) > 1e-6 {
        0.5 * (2.0 * cxy).atan2(cxx - cyy)
    } else {
        0.0
    };
    let e1 = Vec2::new(theta.cos(), theta.sin());
    let e2 = Vec2::new(-theta.sin(), theta.cos());

    let dirs = match stitch {
        PatchStitchKind::BoxX => {
            let s = std::f64::consts::FRAC_1_SQRT_2;
            [
                Vec2::new((e1.x + e2.x) * s, (e1.y + e2.y) * s),
                Vec2::new((e1.x - e2.x) * s, (e1.y - e2.y) * s),
            ]
        }
        PatchStitchKind::Cross => [e1, e2],
        PatchStitchKind::PerimeterOnly => return Vec::new(),
    };

    dirs.iter()
        .map(|&d| {
            let p_neg = ray_polygon_hit(c, Vec2::new(-d.x, -d.y), pts);
            let p_pos = ray_polygon_hit(c, d, pts);
            vec![p_neg, p_pos]
        })
        .collect()
}

/// Compute derived stitch lines for one half of a seam-bridging patch (`pts` starts & ends on seam).
fn compute_bridge_half_stitch_lines(
    pts: &[Vec2],
    anchors: &[bool],
    seam_mid: Vec2,
    stitch: PatchStitchKind,
) -> Vec<Vec<Vec2>> {
    if pts.len() < 3 || stitch == PatchStitchKind::PerimeterOnly {
        return Vec::new();
    }
    let n = pts.len();
    let p_start = pts[0];
    let p_end = pts[n - 1];

    // Pick first & last interior anchor (falling back to first & last interior point)
    let int_anchors: Vec<usize> = (1..(n - 1))
        .filter(|&i| anchors.get(i).copied().unwrap_or(true))
        .collect();
    let (idx_l, idx_r) = if int_anchors.len() >= 2 {
        (int_anchors[0], *int_anchors.last().unwrap())
    } else if int_anchors.len() == 1 {
        (int_anchors[0], int_anchors[0])
    } else {
        (1, n - 2)
    };
    let p_l = pts[idx_l];
    let p_r = pts[idx_r];

    match stitch {
        PatchStitchKind::BoxX => {
            if idx_l == idx_r || p_l.dist(p_r) < 1e-4 {
                vec![vec![p_l, seam_mid]]
            } else {
                vec![vec![p_l, seam_mid], vec![p_r, seam_mid]]
            }
        }
        PatchStitchKind::Cross => {
            let outer_mid = Vec2::new(0.5 * (p_l.x + p_r.x), 0.5 * (p_l.y + p_r.y));
            let left_mid = Vec2::new(0.5 * (p_start.x + p_l.x), 0.5 * (p_start.y + p_l.y));
            let right_mid = Vec2::new(0.5 * (p_end.x + p_r.x), 0.5 * (p_end.y + p_r.y));
            vec![vec![outer_mid, seam_mid], vec![left_mid, right_mid]]
        }
        PatchStitchKind::PerimeterOnly => Vec::new(),
    }
}

/// Resolve the current boundary side polyline (in canonical bridged-seam direction) for a SeamBridge link.
fn resolve_bridge_side_polyline(
    project: &InflatableProject,
    bridged_seam_id: &str,
    piece_id: &str,
    fallback_side_index: usize,
    fallback_reverse: bool,
) -> Option<(Vec<Vec2>, usize, bool)> {
    let piece = project.pieces.iter().find(|p| p.id == piece_id)?;
    let (side_idx, rev) = project
        .seams
        .iter()
        .find(|s| !bridged_seam_id.is_empty() && s.id == bridged_seam_id)
        .and_then(|s| {
            s.members
                .iter()
                .find(|m| m.piece_id == piece_id && m.kind == SeamMemberKind::Boundary)
        })
        .and_then(|m| m.side_index.map(|si| (si, m.reverse)))
        .unwrap_or((fallback_side_index, fallback_reverse));

    let sides = get_boundary_sides(piece);
    let side = sides.iter().find(|s| s.side_index == side_idx)?;
    let mut pts = side.points.clone();
    if rev {
        pts.reverse();
    }
    Some((pts, side_idx, rev))
}

/// Update (or create/remove) a list of managed internal stitch lines on `piece` in-place,
/// returning the updated line IDs and whether the list of IDs changed.
fn upsert_managed_stitch_lines(
    piece: &mut PatternPiece,
    existing_ids: &[String],
    desired_lines: &[Vec<Vec2>],
    name_prefix: &str,
) -> (Vec<String>, bool) {
    let mut new_ids = Vec::with_capacity(desired_lines.len());
    let mut topology_changed = existing_ids.len() != desired_lines.len();

    for (k, pts) in desired_lines.iter().enumerate() {
        let anchors = vec![true; pts.len()];
        if let Some(eid) = existing_ids.get(k)
            && let Some(line) = piece.internal_lines.iter_mut().find(|l| &l.id == eid)
        {
            line.points = pts.clone();
            line.closed = false;
            line.point_anchors = anchors;
            new_ids.push(eid.clone());
        } else {
            let lid = add_internal_sew_line_ex(
                piece,
                format!("{name_prefix} {}", k + 1),
                pts.clone(),
                false,
                anchors,
            );
            new_ids.push(lid);
            topology_changed = true;
        }
    }

    // Remove any leftover stitch lines if count shrank (e.g., Box-X -> PerimeterOnly)
    if existing_ids.len() > desired_lines.len() {
        let drop_set: HashSet<&str> = existing_ids[desired_lines.len()..]
            .iter()
            .map(String::as_str)
            .collect();
        piece
            .internal_lines
            .retain(|l| !drop_set.contains(l.id.as_str()));
        topology_changed = true;
    }

    (new_ids, topology_changed)
}

/// Check if the project already has the exact desired 2-way seams for a linked patch;
/// if not (or `force_rebuild`), replace only this patch's managed seams.
fn reconcile_patch_seams(
    project: &mut InflatableProject,
    patch_id: &str,
    patch_name: &str,
    desired: &[(String, SeamMember, SeamMember)],
    force_rebuild: bool,
) {
    fn member_key(m: &SeamMember) -> (&str, SeamMemberKind, usize, &str, bool) {
        (
            m.piece_id.as_str(),
            m.kind,
            m.side_index.unwrap_or(0),
            m.internal_line_id.as_deref().unwrap_or(""),
            m.reverse,
        )
    }

    if !force_rebuild {
        let existing_patch_seams: Vec<&Seam> = project
            .seams
            .iter()
            .filter(|s| s.members.len() == 2 && s.members.iter().any(|m| m.piece_id == patch_id))
            .collect();
        if existing_patch_seams.len() == desired.len() {
            let all_match = desired.iter().all(|(_, d0, d1)| {
                let k0 = member_key(d0);
                let k1 = member_key(d1);
                existing_patch_seams.iter().any(|s| {
                    let a = member_key(&s.members[0]);
                    let b = member_key(&s.members[1]);
                    (a == k0 && b == k1) || (a == k1 && b == k0)
                })
            });
            if all_match {
                return;
            }
        }
    }

    project
        .seams
        .retain(|s| !s.members.iter().any(|m| m.piece_id == patch_id));
    for (tag, m0, m1) in desired {
        push_two_way_seam(
            project,
            format!("{patch_name} ({tag})"),
            m0.clone(),
            m1.clone(),
        );
    }
}

/// Sync an `Interior` linked patch from its host piece's internal outline.
fn sync_interior_from_host(
    project: &mut InflatableProject,
    patch_id: &str,
    force_seam_rebuild: bool,
) {
    let Some(patch_idx) = project.pieces.iter().position(|p| p.id == patch_id) else {
        return;
    };
    let Some(PatchLink::Interior {
        host_piece_id,
        host_outline_line_id,
        stitch,
        host_stitch_line_ids,
        patch_stitch_line_ids,
    }) = project.pieces[patch_idx].patch_link.clone()
    else {
        return;
    };
    let patch_name = project.pieces[patch_idx].name.clone();

    let Some(host_idx) = project.pieces.iter().position(|p| p.id == host_piece_id) else {
        project.pieces[patch_idx].patch_link = None;
        return;
    };
    let Some(outline) = project.pieces[host_idx]
        .internal_lines
        .iter()
        .find(|l| l.id == host_outline_line_id)
        .cloned()
    else {
        project.pieces[patch_idx].patch_link = None;
        return;
    };
    if outline.points.len() < 3 {
        return;
    }

    let pts = &outline.points;
    let anchors: Vec<bool> = if outline.point_anchors.len() == pts.len() {
        outline.point_anchors.clone()
    } else {
        (0..pts.len()).map(|i| i == 0).collect()
    };
    let c = points_centroid(pts);

    // 1. Sync patch outer vertices (exact 2D isometric translation of host outline!)
    let old_verts = &project.pieces[patch_idx].vertices;
    let new_verts: Vec<PatternVertex> = pts
        .iter()
        .enumerate()
        .map(|(k, p)| PatternVertex {
            id: old_verts
                .get(k)
                .map(|v| v.id.clone())
                .unwrap_or_else(|| gen_id("v")),
            x: p.x - c.x,
            y: p.y - c.y,
            is_anchor: anchors[k],
        })
        .collect();
    let old_side_count = get_boundary_sides(&project.pieces[patch_idx]).len();
    project.pieces[patch_idx].vertices = new_verts;
    project.pieces[patch_idx].init3d = None;
    let new_sides = get_boundary_sides(&project.pieces[patch_idx]);
    let mut need_seam_rebuild = force_seam_rebuild || old_side_count != new_sides.len();

    // 2. Sync derived stitch lines on host & patch
    let desired_host_stitches = compute_interior_stitch_lines(pts, &anchors, stitch);
    let desired_patch_stitches: Vec<Vec<Vec2>> = desired_host_stitches
        .iter()
        .map(|line| {
            line.iter()
                .map(|p| Vec2::new(p.x - c.x, p.y - c.y))
                .collect()
        })
        .collect();

    let (new_host_stitch_ids, h_changed) = upsert_managed_stitch_lines(
        &mut project.pieces[host_idx],
        &host_stitch_line_ids,
        &desired_host_stitches,
        &format!("{patch_name} Stitch"),
    );
    let (new_patch_stitch_ids, p_changed) = upsert_managed_stitch_lines(
        &mut project.pieces[patch_idx],
        &patch_stitch_line_ids,
        &desired_patch_stitches,
        "Stitch",
    );
    need_seam_rebuild |= h_changed || p_changed;

    project.pieces[patch_idx].patch_link = Some(PatchLink::Interior {
        host_piece_id: host_piece_id.clone(),
        host_outline_line_id: host_outline_line_id.clone(),
        stitch,
        host_stitch_line_ids: new_host_stitch_ids.clone(),
        patch_stitch_line_ids: new_patch_stitch_ids.clone(),
    });

    // 3. Reconcile seams
    let multi_seg = new_sides.len() > 1;
    let mut desired_seams: Vec<(String, SeamMember, SeamMember)> = Vec::new();
    for side in &new_sides {
        desired_seams.push((
            format!("Edge {}", side.side_index + 1),
            SeamMember {
                piece_id: patch_id.to_string(),
                kind: SeamMemberKind::Boundary,
                side_index: Some(side.side_index),
                internal_line_id: None,
                reverse: false,
            },
            SeamMember {
                piece_id: host_piece_id.clone(),
                kind: SeamMemberKind::Internal,
                side_index: if multi_seg {
                    Some(side.side_index)
                } else {
                    None
                },
                internal_line_id: Some(host_outline_line_id.clone()),
                reverse: false,
            },
        ));
    }
    for (k, (p_il, h_il)) in new_patch_stitch_ids
        .iter()
        .zip(new_host_stitch_ids.iter())
        .enumerate()
    {
        desired_seams.push((
            format!("Stitch {}", k + 1),
            SeamMember {
                piece_id: patch_id.to_string(),
                kind: SeamMemberKind::Internal,
                side_index: None,
                internal_line_id: Some(p_il.clone()),
                reverse: false,
            },
            SeamMember {
                piece_id: host_piece_id.clone(),
                kind: SeamMemberKind::Internal,
                side_index: None,
                internal_line_id: Some(h_il.clone()),
                reverse: false,
            },
        ));
    }

    reconcile_patch_seams(
        project,
        patch_id,
        &patch_name,
        &desired_seams,
        need_seam_rebuild,
    );
}

/// Sync an `Interior` linked patch's host cloth outline when the user edits the patch piece itself.
fn sync_interior_from_patch(project: &mut InflatableProject, patch_id: &str) {
    let Some(patch_idx) = project.pieces.iter().position(|p| p.id == patch_id) else {
        return;
    };
    let Some(PatchLink::Interior {
        host_piece_id,
        host_outline_line_id,
        ..
    }) = project.pieces[patch_idx].patch_link.clone()
    else {
        return;
    };
    let Some(host_idx) = project.pieces.iter().position(|p| p.id == host_piece_id) else {
        return;
    };
    let Some(il_idx) = project.pieces[host_idx]
        .internal_lines
        .iter()
        .position(|l| l.id == host_outline_line_id)
    else {
        return;
    };
    let patch_pts: Vec<Vec2> = project.pieces[patch_idx]
        .vertices
        .iter()
        .map(|v| Vec2::new(v.x, v.y))
        .collect();
    if patch_pts.len() < 3 {
        return;
    }
    let patch_anchors: Vec<bool> = project.pieces[patch_idx]
        .vertices
        .iter()
        .map(|v| v.is_anchor)
        .collect();
    let c_patch = points_centroid(&patch_pts);
    let c_host = points_centroid(&project.pieces[host_idx].internal_lines[il_idx].points);

    let line = &mut project.pieces[host_idx].internal_lines[il_idx];
    line.points = patch_pts
        .iter()
        .map(|p| Vec2::new(c_host.x + p.x - c_patch.x, c_host.y + p.y - c_patch.y))
        .collect();
    line.closed = true;
    line.point_anchors = patch_anchors;

    sync_interior_from_host(project, patch_id, false);
}

/// Drift-free affine frame remap for interior points of a bridge outline when its seam endpoints move.
fn remap_bridge_interior_points(
    pts: &mut [Vec2],
    old_start: Vec2,
    old_end: Vec2,
    old_normal: Vec2,
    new_start: Vec2,
    new_end: Vec2,
    new_normal: Vec2,
) {
    let old_w = old_start.dist(old_end);
    let new_w = new_start.dist(new_end);
    if old_w < 1e-5 || new_w < 1e-5 || pts.len() < 3 {
        return;
    }
    let old_e = Vec2::new(
        (old_end.x - old_start.x) / old_w,
        (old_end.y - old_start.y) / old_w,
    );
    let new_e = Vec2::new(
        (new_end.x - new_start.x) / new_w,
        (new_end.y - new_start.y) / new_w,
    );
    let n = pts.len();
    for p in pts.iter_mut().take(n - 1).skip(1) {
        let rx = p.x - old_start.x;
        let ry = p.y - old_start.y;
        let u_frac = (rx * old_e.x + ry * old_e.y) / old_w;
        let depth = rx * old_normal.x + ry * old_normal.y;
        p.x = new_start.x + new_e.x * (u_frac * new_w) + new_normal.x * depth;
        p.y = new_start.y + new_e.y * (u_frac * new_w) + new_normal.y * depth;
    }
}

/// Sync a `SeamBridge` linked patch from its host cloth piece(s).
/// `driver_piece_id` indicates which host piece was just modified (if known), so its seam endpoints
/// drive the partner piece's seam endpoints along the bridged seam.
fn sync_seam_bridge_from_hosts(
    project: &mut InflatableProject,
    patch_id: &str,
    driver_piece_id: Option<&str>,
    force_seam_rebuild: bool,
) {
    let Some(patch_idx) = project.pieces.iter().position(|p| p.id == patch_id) else {
        return;
    };
    let Some(PatchLink::SeamBridge {
        bridged_seam_id,
        piece_a_id,
        side_a_index,
        side_a_reverse,
        outline_a_line_id,
        stitch_a_line_ids,
        piece_b_id,
        side_b_index,
        side_b_reverse,
        outline_b_line_id,
        stitch_b_line_ids,
        patch_stitch_a_line_ids,
        patch_stitch_b_line_ids,
        stitch,
    }) = project.pieces[patch_idx].patch_link.clone()
    else {
        return;
    };
    let patch_name = project.pieces[patch_idx].name.clone();

    let Some(idx_a) = project.pieces.iter().position(|p| p.id == piece_a_id) else {
        project.pieces[patch_idx].patch_link = None;
        return;
    };
    let Some(idx_b) = project.pieces.iter().position(|p| p.id == piece_b_id) else {
        project.pieces[patch_idx].patch_link = None;
        return;
    };
    let Some(il_a_pos) = project.pieces[idx_a]
        .internal_lines
        .iter()
        .position(|l| l.id == outline_a_line_id)
    else {
        project.pieces[patch_idx].patch_link = None;
        return;
    };
    let Some(il_b_pos) = project.pieces[idx_b]
        .internal_lines
        .iter()
        .position(|l| l.id == outline_b_line_id)
    else {
        project.pieces[patch_idx].patch_link = None;
        return;
    };

    let Some((side_a_pts, cur_sa_idx, cur_sa_rev)) = resolve_bridge_side_polyline(
        project,
        &bridged_seam_id,
        &piece_a_id,
        side_a_index,
        side_a_reverse,
    ) else {
        return;
    };
    let Some((side_b_pts, cur_sb_idx, cur_sb_rev)) = resolve_bridge_side_polyline(
        project,
        &bridged_seam_id,
        &piece_b_id,
        side_b_index,
        side_b_reverse,
    ) else {
        return;
    };
    let seam_len = polyline_length(&side_a_pts).min(polyline_length(&side_b_pts));
    if seam_len < 0.5 {
        return;
    }

    let mut line_a = project.pieces[idx_a].internal_lines[il_a_pos].clone();
    let mut line_b = project.pieces[idx_b].internal_lines[il_b_pos].clone();
    if line_a.points.len() < 3 || line_b.points.len() < 3 {
        return;
    }

    // 1. Project driving host's seam endpoints onto the bridged boundary & sync partner endpoints
    let driver_is_b = driver_piece_id == Some(piece_b_id.as_str()) && piece_b_id != piece_a_id;
    let (raw_t0, raw_t1) = if driver_is_b {
        (
            project_point_to_polyline_frac(&side_b_pts, line_b.points[0]),
            project_point_to_polyline_frac(&side_b_pts, *line_b.points.last().unwrap()),
        )
    } else {
        (
            project_point_to_polyline_frac(&side_a_pts, line_a.points[0]),
            project_point_to_polyline_frac(&side_a_pts, *line_a.points.last().unwrap()),
        )
    };
    let min_dt = (0.5 / seam_len).min(0.45);
    let (t0, t1) = if raw_t1 >= raw_t0 + min_dt {
        (raw_t0, raw_t1)
    } else {
        let mid = 0.5 * (raw_t0 + raw_t1);
        let lo = (mid - 0.5 * min_dt).clamp(0.0, 1.0 - min_dt);
        (lo, (lo + min_dt).min(1.0))
    };
    let tm = 0.5 * (t0 + t1);

    let new_a0 = sample_polyline_at_frac(&side_a_pts, t0);
    let new_a_mid = sample_polyline_at_frac(&side_a_pts, tm);
    let new_a_end = sample_polyline_at_frac(&side_a_pts, t1);
    let new_b0 = sample_polyline_at_frac(&side_b_pts, t0);
    let new_b_mid = sample_polyline_at_frac(&side_b_pts, tm);
    let new_b_end = sample_polyline_at_frac(&side_b_pts, t1);

    let old_a0 = line_a.points[0];
    let old_a_end = *line_a.points.last().unwrap();
    let old_b0 = line_b.points[0];
    let old_b_end = *line_b.points.last().unwrap();

    let old_na = inward_normal_for_piece(
        &project.pieces[idx_a],
        old_a0,
        Vec2::new(
            0.5 * (old_a0.x + old_a_end.x),
            0.5 * (old_a0.y + old_a_end.y),
        ),
        old_a_end,
    );
    let new_na = inward_normal_for_piece(&project.pieces[idx_a], new_a0, new_a_mid, new_a_end);

    let old_nb = inward_normal_for_piece(
        &project.pieces[idx_b],
        old_b0,
        Vec2::new(
            0.5 * (old_b0.x + old_b_end.x),
            0.5 * (old_b0.y + old_b_end.y),
        ),
        old_b_end,
    );
    let new_nb = inward_normal_for_piece(&project.pieces[idx_b], new_b0, new_b_mid, new_b_end);

    // Snap endpoints onto the bridged boundary seam and remap follower interior points if endpoints shifted
    if driver_is_b {
        if old_a0.dist(new_a0) > 1e-5 || old_a_end.dist(new_a_end) > 1e-5 {
            remap_bridge_interior_points(
                &mut line_a.points,
                old_a0,
                old_a_end,
                old_na,
                new_a0,
                new_a_end,
                new_na,
            );
        }
    } else if old_b0.dist(new_b0) > 1e-5 || old_b_end.dist(new_b_end) > 1e-5 {
        remap_bridge_interior_points(
            &mut line_b.points,
            old_b0,
            old_b_end,
            old_nb,
            new_b0,
            new_b_end,
            new_nb,
        );
    }

    line_a.points[0] = new_a0;
    *line_a.points.last_mut().unwrap() = new_a_end;
    ensure_internal_point_anchors(&mut line_a);
    line_a.point_anchors[0] = true;
    *line_a.point_anchors.last_mut().unwrap() = true;

    line_b.points[0] = new_b0;
    *line_b.points.last_mut().unwrap() = new_b_end;
    ensure_internal_point_anchors(&mut line_b);
    line_b.point_anchors[0] = true;
    *line_b.point_anchors.last_mut().unwrap() = true;

    project.pieces[idx_a].internal_lines[il_a_pos] = line_a.clone();
    project.pieces[idx_b].internal_lines[il_b_pos] = line_b.clone();

    // 2. Unfold BOTH host outlines into the patch's exact 2D (u, v) frame (seam line at y = 0!)
    let w_a = new_a0.dist(new_a_end).max(1e-5);
    let w_b = new_b0.dist(new_b_end).max(1e-5);
    let w_avg = 0.5 * (w_a + w_b);
    let ea = Vec2::new(
        (new_a_end.x - new_a0.x) / w_a,
        (new_a_end.y - new_a0.y) / w_a,
    );
    let eb = Vec2::new(
        (new_b_end.x - new_b0.x) / w_b,
        (new_b_end.y - new_b0.y) / w_b,
    );
    let scale_u_a = w_avg / w_a;
    let scale_u_b = w_avg / w_b;

    let map_a = |p: Vec2| -> Vec2 {
        let rx = p.x - new_a0.x;
        let ry = p.y - new_a0.y;
        let u = (rx * ea.x + ry * ea.y) * scale_u_a;
        let depth = rx * new_na.x + ry * new_na.y;
        Vec2::new(u, -depth)
    };
    let map_b = |p: Vec2| -> Vec2 {
        let rx = p.x - new_b0.x;
        let ry = p.y - new_b0.y;
        let u = (rx * eb.x + ry * eb.y) * scale_u_b;
        let depth = rx * new_nb.x + ry * new_nb.y;
        Vec2::new(u, depth)
    };

    let mut patch_pts_anchors: Vec<(Vec2, bool)> =
        Vec::with_capacity(line_a.points.len() + line_b.points.len() - 2);
    // Start on seam: (0, 0)
    patch_pts_anchors.push((Vec2::new(0.0, 0.0), true));
    // A interior points in forward order (y <= 0)
    for k in 1..(line_a.points.len() - 1) {
        patch_pts_anchors.push((map_a(line_a.points[k]), line_a.point_anchors[k]));
    }
    // End on seam: (w_avg, 0)
    patch_pts_anchors.push((Vec2::new(w_avg, 0.0), true));
    // B interior points in reverse order (y >= 0) -> strictly CCW around patch!
    for k in (1..(line_b.points.len() - 1)).rev() {
        patch_pts_anchors.push((map_b(line_b.points[k]), line_b.point_anchors[k]));
    }

    let old_verts = &project.pieces[patch_idx].vertices;
    let old_side_count = get_boundary_sides(&project.pieces[patch_idx]).len();
    let new_verts: Vec<PatternVertex> = patch_pts_anchors
        .iter()
        .enumerate()
        .map(|(k, &(pt, is_anchor))| PatternVertex {
            id: old_verts
                .get(k)
                .map(|v| v.id.clone())
                .unwrap_or_else(|| gen_id("v")),
            x: pt.x,
            y: pt.y,
            is_anchor,
        })
        .collect();
    project.pieces[patch_idx].vertices = new_verts;
    project.pieces[patch_idx].init3d = None;

    let segs_a = get_internal_line_segments(&line_a);
    let segs_b = get_internal_line_segments(&line_b);
    let new_side_count = get_boundary_sides(&project.pieces[patch_idx]).len();
    let mut need_seam_rebuild = force_seam_rebuild
        || old_side_count != new_side_count
        || new_side_count != segs_a.len() + segs_b.len();

    // 3. Sync derived Box-X / Cross internal stitch lines on Host A, Host B, and Patch.
    //    Mapping directly through `map_a` / `map_b` preserves exact stitch lengths even on curved seams
    //    (where the curved seam midpoint bows out of one piece by -δ and into the partner by +δ,
    //    so both map to the same crossing point `(0.5 * w_avg, +δ)` inside the patch!).
    let host_a_stitches =
        compute_bridge_half_stitch_lines(&line_a.points, &line_a.point_anchors, new_a_mid, stitch);
    let host_b_stitches =
        compute_bridge_half_stitch_lines(&line_b.points, &line_b.point_anchors, new_b_mid, stitch);
    let patch_a_stitches: Vec<Vec<Vec2>> = host_a_stitches
        .iter()
        .map(|l| l.iter().map(|&p| map_a(p)).collect())
        .collect();
    let patch_b_stitches: Vec<Vec<Vec2>> = host_b_stitches
        .iter()
        .map(|l| l.iter().map(|&p| map_b(p)).collect())
        .collect();

    let (new_st_a, ca) = upsert_managed_stitch_lines(
        &mut project.pieces[idx_a],
        &stitch_a_line_ids,
        &host_a_stitches,
        &format!("{patch_name} Stitch"),
    );
    let (new_st_b, cb) = upsert_managed_stitch_lines(
        &mut project.pieces[idx_b],
        &stitch_b_line_ids,
        &host_b_stitches,
        &format!("{patch_name} Stitch"),
    );
    let (new_pst_a, cpa) = upsert_managed_stitch_lines(
        &mut project.pieces[patch_idx],
        &patch_stitch_a_line_ids,
        &patch_a_stitches,
        "Stitch A",
    );
    let (new_pst_b, cpb) = upsert_managed_stitch_lines(
        &mut project.pieces[patch_idx],
        &patch_stitch_b_line_ids,
        &patch_b_stitches,
        "Stitch B",
    );
    need_seam_rebuild |= ca || cb || cpa || cpb;

    project.pieces[patch_idx].patch_link = Some(PatchLink::SeamBridge {
        bridged_seam_id,
        piece_a_id: piece_a_id.clone(),
        side_a_index: cur_sa_idx,
        side_a_reverse: cur_sa_rev,
        outline_a_line_id: outline_a_line_id.clone(),
        stitch_a_line_ids: new_st_a.clone(),
        piece_b_id: piece_b_id.clone(),
        side_b_index: cur_sb_idx,
        side_b_reverse: cur_sb_rev,
        outline_b_line_id: outline_b_line_id.clone(),
        stitch_b_line_ids: new_st_b.clone(),
        patch_stitch_a_line_ids: new_pst_a.clone(),
        patch_stitch_b_line_ids: new_pst_b.clone(),
        stitch,
    });

    // 4. Reconcile all perimeter & stitch seams
    let mut desired_seams: Vec<(String, SeamMember, SeamMember)> = Vec::new();
    let n_sa = segs_a.len();
    let n_sb = segs_b.len();
    for k in 0..n_sa {
        desired_seams.push((
            format!("A-{}", k + 1),
            SeamMember {
                piece_id: patch_id.to_string(),
                kind: SeamMemberKind::Boundary,
                side_index: Some(k),
                internal_line_id: None,
                reverse: false,
            },
            SeamMember {
                piece_id: piece_a_id.clone(),
                kind: SeamMemberKind::Internal,
                side_index: if n_sa > 1 { Some(k) } else { None },
                internal_line_id: Some(outline_a_line_id.clone()),
                reverse: false,
            },
        ));
    }
    for j in 0..n_sb {
        let seg_b = n_sb - 1 - j;
        desired_seams.push((
            format!("B-{}", j + 1),
            SeamMember {
                piece_id: patch_id.to_string(),
                kind: SeamMemberKind::Boundary,
                side_index: Some(n_sa + j),
                internal_line_id: None,
                reverse: false,
            },
            SeamMember {
                piece_id: piece_b_id.clone(),
                kind: SeamMemberKind::Internal,
                side_index: if n_sb > 1 { Some(seg_b) } else { None },
                internal_line_id: Some(outline_b_line_id.clone()),
                reverse: true,
            },
        ));
    }
    for (k, (p_il, h_il)) in new_pst_a.iter().zip(new_st_a.iter()).enumerate() {
        desired_seams.push((
            format!("Stitch A{}", k + 1),
            SeamMember {
                piece_id: patch_id.to_string(),
                kind: SeamMemberKind::Internal,
                side_index: None,
                internal_line_id: Some(p_il.clone()),
                reverse: false,
            },
            SeamMember {
                piece_id: piece_a_id.clone(),
                kind: SeamMemberKind::Internal,
                side_index: None,
                internal_line_id: Some(h_il.clone()),
                reverse: false,
            },
        ));
    }
    for (k, (p_il, h_il)) in new_pst_b.iter().zip(new_st_b.iter()).enumerate() {
        desired_seams.push((
            format!("Stitch B{}", k + 1),
            SeamMember {
                piece_id: patch_id.to_string(),
                kind: SeamMemberKind::Internal,
                side_index: None,
                internal_line_id: Some(p_il.clone()),
                reverse: false,
            },
            SeamMember {
                piece_id: piece_b_id.clone(),
                kind: SeamMemberKind::Internal,
                side_index: None,
                internal_line_id: Some(h_il.clone()),
                reverse: false,
            },
        ));
    }

    reconcile_patch_seams(
        project,
        patch_id,
        &patch_name,
        &desired_seams,
        need_seam_rebuild,
    );
}

/// Reverse sync: when the user directly edits/resizes the `SeamBridge` patch piece itself,
/// map its A-half and B-half back onto Host A and Host B's internal outlines!
fn sync_seam_bridge_from_patch(project: &mut InflatableProject, patch_id: &str) {
    let Some(patch_idx) = project.pieces.iter().position(|p| p.id == patch_id) else {
        return;
    };
    let Some(PatchLink::SeamBridge {
        bridged_seam_id,
        piece_a_id,
        side_a_index,
        side_a_reverse,
        outline_a_line_id,
        piece_b_id,
        side_b_index,
        side_b_reverse,
        outline_b_line_id,
        ..
    }) = project.pieces[patch_idx].patch_link.clone()
    else {
        return;
    };

    let Some(idx_a) = project.pieces.iter().position(|p| p.id == piece_a_id) else {
        return;
    };
    let Some(idx_b) = project.pieces.iter().position(|p| p.id == piece_b_id) else {
        return;
    };
    let Some(il_a_pos) = project.pieces[idx_a]
        .internal_lines
        .iter()
        .position(|l| l.id == outline_a_line_id)
    else {
        return;
    };
    let Some(il_b_pos) = project.pieces[idx_b]
        .internal_lines
        .iter()
        .position(|l| l.id == outline_b_line_id)
    else {
        return;
    };
    let Some((side_a_pts, _, _)) = resolve_bridge_side_polyline(
        project,
        &bridged_seam_id,
        &piece_a_id,
        side_a_index,
        side_a_reverse,
    ) else {
        return;
    };
    let Some((side_b_pts, _, _)) = resolve_bridge_side_polyline(
        project,
        &bridged_seam_id,
        &piece_b_id,
        side_b_index,
        side_b_reverse,
    ) else {
        return;
    };

    let patch_verts = project.pieces[patch_idx].vertices.clone();
    let n_v = patch_verts.len();
    if n_v < 4 {
        return;
    }

    // Identify the two seam-crossing anchor vertices on the patch via its current A-side seams
    let patch_sides = get_boundary_sides(&project.pieces[patch_idx]);
    let mut a_side_indices: Vec<usize> = project
        .seams
        .iter()
        .filter_map(|s| {
            let mut p_si = None;
            let mut is_a = false;
            for m in &s.members {
                if m.piece_id == patch_id && m.kind == SeamMemberKind::Boundary {
                    p_si = m.side_index;
                } else if m.piece_id == piece_a_id
                    && m.kind == SeamMemberKind::Internal
                    && m.internal_line_id.as_deref() == Some(outline_a_line_id.as_str())
                {
                    is_a = true;
                }
            }
            if is_a { p_si } else { None }
        })
        .collect();
    a_side_indices.sort_unstable();
    a_side_indices.dedup();
    if a_side_indices.is_empty() {
        return;
    }
    let first_a_side = a_side_indices[0];
    let last_a_side = *a_side_indices.last().unwrap();
    let Some(v_start_idx) = patch_sides
        .iter()
        .find(|s| s.side_index == first_a_side)
        .map(|s| s.start_vertex_idx)
    else {
        return;
    };
    let Some(v_end_idx) = patch_sides
        .iter()
        .find(|s| s.side_index == last_a_side)
        .map(|s| s.end_vertex_idx)
    else {
        return;
    };
    if v_start_idx == v_end_idx {
        return;
    }

    let p_start = Vec2::new(patch_verts[v_start_idx].x, patch_verts[v_start_idx].y);
    let p_end = Vec2::new(patch_verts[v_end_idx].x, patch_verts[v_end_idx].y);
    let new_w = p_start.dist(p_end);
    let seam_len = polyline_length(&side_a_pts).min(polyline_length(&side_b_pts));
    if new_w < 0.5 || seam_len < 0.5 {
        return;
    }

    let ep = Vec2::new((p_end.x - p_start.x) / new_w, (p_end.y - p_start.y) / new_w);
    let np = Vec2::new(-ep.y, ep.x); // +Y in canonical patch coords -> Side B; -Y -> Side A

    // Keep seam midpoint fixed and expand/shrink to `new_w` along bridged seam
    let old_a_pts = &project.pieces[idx_a].internal_lines[il_a_pos].points;
    let old_t0 = project_point_to_polyline_frac(&side_a_pts, old_a_pts[0]);
    let old_t1 = project_point_to_polyline_frac(&side_a_pts, *old_a_pts.last().unwrap());
    let old_mid = 0.5 * (old_t0 + old_t1);
    let half_t = (0.5 * new_w / seam_len).clamp(0.01, 0.5);
    let center_t = old_mid.clamp(half_t, 1.0 - half_t);
    let t0 = (center_t - half_t).clamp(0.0, 1.0);
    let t1 = (center_t + half_t).clamp(0.0, 1.0);
    let tm = 0.5 * (t0 + t1);

    let a0 = sample_polyline_at_frac(&side_a_pts, t0);
    let a_mid = sample_polyline_at_frac(&side_a_pts, tm);
    let a_end = sample_polyline_at_frac(&side_a_pts, t1);
    let b0 = sample_polyline_at_frac(&side_b_pts, t0);
    let b_mid = sample_polyline_at_frac(&side_b_pts, tm);
    let b_end = sample_polyline_at_frac(&side_b_pts, t1);

    let wa = a0.dist(a_end).max(1e-5);
    let wb = b0.dist(b_end).max(1e-5);
    let ea = Vec2::new((a_end.x - a0.x) / wa, (a_end.y - a0.y) / wa);
    let eb = Vec2::new((b_end.x - b0.x) / wb, (b_end.y - b0.y) / wb);
    let na = inward_normal_for_piece(&project.pieces[idx_a], a0, a_mid, a_end);
    let nb = inward_normal_for_piece(&project.pieces[idx_b], b0, b_mid, b_end);

    // Walk patch vertices v_start_idx -> v_end_idx (A-half)
    let mut new_a_pts = vec![a0];
    let mut new_a_anc = vec![true];
    let mut cur = (v_start_idx + 1) % n_v;
    let mut guard = 0;
    while cur != v_end_idx && guard < n_v {
        let v = &patch_verts[cur];
        let u_frac = ((v.x - p_start.x) * ep.x + (v.y - p_start.y) * ep.y) / new_w;
        let depth_a = -((v.x - p_start.x) * np.x + (v.y - p_start.y) * np.y);
        new_a_pts.push(Vec2::new(
            a0.x + ea.x * (u_frac * wa) + na.x * depth_a,
            a0.y + ea.y * (u_frac * wa) + na.y * depth_a,
        ));
        new_a_anc.push(v.is_anchor);
        cur = (cur + 1) % n_v;
        guard += 1;
    }
    new_a_pts.push(a_end);
    new_a_anc.push(true);

    // Walk patch vertices v_end_idx -> v_start_idx (B-half in reverse, so reverse to get b0 -> b_end!)
    let mut rev_b_int: Vec<(Vec2, bool)> = Vec::new();
    let mut cur_b = (v_end_idx + 1) % n_v;
    guard = 0;
    while cur_b != v_start_idx && guard < n_v {
        let v = &patch_verts[cur_b];
        let u_frac = ((v.x - p_start.x) * ep.x + (v.y - p_start.y) * ep.y) / new_w;
        let depth_b = (v.x - p_start.x) * np.x + (v.y - p_start.y) * np.y;
        rev_b_int.push((
            Vec2::new(
                b0.x + eb.x * (u_frac * wb) + nb.x * depth_b,
                b0.y + eb.y * (u_frac * wb) + nb.y * depth_b,
            ),
            v.is_anchor,
        ));
        cur_b = (cur_b + 1) % n_v;
        guard += 1;
    }
    rev_b_int.reverse();
    let mut new_b_pts = vec![b0];
    let mut new_b_anc = vec![true];
    for (pt, anc) in rev_b_int {
        new_b_pts.push(pt);
        new_b_anc.push(anc);
    }
    new_b_pts.push(b_end);
    new_b_anc.push(true);

    if new_a_pts.len() >= 3 && new_b_pts.len() >= 3 {
        project.pieces[idx_a].internal_lines[il_a_pos].points = new_a_pts;
        project.pieces[idx_a].internal_lines[il_a_pos].point_anchors = new_a_anc;
        project.pieces[idx_b].internal_lines[il_b_pos].points = new_b_pts;
        project.pieces[idx_b].internal_lines[il_b_pos].point_anchors = new_b_anc;
        sync_seam_bridge_from_hosts(project, patch_id, Some(&piece_a_id), false);
    }
}

/// Synchronize all linked reinforcement patches affected by edits to `changed_piece_ids`.
/// Called automatically from `propagate_symmetry` so every 2D drag, split, curve edit, delete,
/// and numeric inspector edit keeps patched cloth seams and patch shapes in exact sync.
pub fn sync_linked_patches(project: &mut InflatableProject, changed_piece_ids: &[String]) {
    if changed_piece_ids.is_empty() {
        return;
    }
    let changed_set: HashSet<&str> = changed_piece_ids.iter().map(String::as_str).collect();
    let linked_patches: Vec<(String, PatchLink)> = project
        .pieces
        .iter()
        .filter_map(|p| p.patch_link.as_ref().map(|l| (p.id.clone(), l.clone())))
        .collect();

    for (patch_id, link) in linked_patches {
        match link {
            PatchLink::Interior { host_piece_id, .. } => {
                if changed_set.contains(host_piece_id.as_str()) {
                    sync_interior_from_host(project, &patch_id, false);
                } else if changed_set.contains(patch_id.as_str()) {
                    sync_interior_from_patch(project, &patch_id);
                }
            }
            PatchLink::SeamBridge {
                piece_a_id,
                piece_b_id,
                ..
            } => {
                let a_changed = changed_set.contains(piece_a_id.as_str());
                let b_changed = changed_set.contains(piece_b_id.as_str());
                if a_changed {
                    sync_seam_bridge_from_hosts(project, &patch_id, Some(&piece_a_id), false);
                } else if b_changed {
                    sync_seam_bridge_from_hosts(project, &patch_id, Some(&piece_b_id), false);
                } else if changed_set.contains(patch_id.as_str()) {
                    sync_seam_bridge_from_patch(project, &patch_id);
                }
            }
        }
    }
}

/// Change the stitch pattern (`Box-X` / `Cross` / `PerimeterOnly`) on an already-placed linked patch.
pub fn set_linked_patch_stitch(
    project: &mut InflatableProject,
    patch_piece_id: &str,
    new_stitch: PatchStitchKind,
) -> bool {
    let Some(p_idx) = project.pieces.iter().position(|p| p.id == patch_piece_id) else {
        return false;
    };
    let Some(link) = &mut project.pieces[p_idx].patch_link else {
        return false;
    };
    let is_bridge = match link {
        PatchLink::Interior { stitch, .. } => {
            *stitch = new_stitch;
            false
        }
        PatchLink::SeamBridge { stitch, .. } => {
            *stitch = new_stitch;
            true
        }
    };
    if is_bridge {
        sync_seam_bridge_from_hosts(project, patch_piece_id, None, true);
    } else {
        sync_interior_from_host(project, patch_piece_id, true);
    }
    true
}

/// Returns `Some(patch_piece_id)` if `(piece_id, line_id)` is the editable host outline of a linked patch.
pub fn find_patch_for_host_outline(
    project: &InflatableProject,
    piece_id: &str,
    line_id: &str,
) -> Option<String> {
    for p in &project.pieces {
        match &p.patch_link {
            Some(PatchLink::Interior {
                host_piece_id,
                host_outline_line_id,
                ..
            }) if host_piece_id == piece_id && host_outline_line_id == line_id => {
                return Some(p.id.clone());
            }
            Some(PatchLink::SeamBridge {
                piece_a_id,
                outline_a_line_id,
                piece_b_id,
                outline_b_line_id,
                ..
            }) if (piece_a_id == piece_id && outline_a_line_id == line_id)
                || (piece_b_id == piece_id && outline_b_line_id == line_id) =>
            {
                return Some(p.id.clone());
            }
            _ => {}
        }
    }
    None
}

/// Returns `true` if `(piece_id, line_id)` is a derived (auto-managed) stitch line of a linked patch,
/// so hit-testing can prioritize the editable outline corners when they coincide.
pub fn is_derived_patch_stitch_line(
    project: &InflatableProject,
    piece_id: &str,
    line_id: &str,
) -> bool {
    for p in &project.pieces {
        match &p.patch_link {
            Some(PatchLink::Interior {
                host_piece_id,
                host_stitch_line_ids,
                patch_stitch_line_ids,
                ..
            }) => {
                if host_piece_id == piece_id && host_stitch_line_ids.iter().any(|id| id == line_id)
                {
                    return true;
                }
                if p.id == piece_id && patch_stitch_line_ids.iter().any(|id| id == line_id) {
                    return true;
                }
            }
            Some(PatchLink::SeamBridge {
                piece_a_id,
                stitch_a_line_ids,
                piece_b_id,
                stitch_b_line_ids,
                patch_stitch_a_line_ids,
                patch_stitch_b_line_ids,
                ..
            }) => {
                if piece_a_id == piece_id && stitch_a_line_ids.iter().any(|id| id == line_id) {
                    return true;
                }
                if piece_b_id == piece_id && stitch_b_line_ids.iter().any(|id| id == line_id) {
                    return true;
                }
                if p.id == piece_id
                    && (patch_stitch_a_line_ids.iter().any(|id| id == line_id)
                        || patch_stitch_b_line_ids.iter().any(|id| id == line_id))
                {
                    return true;
                }
            }
            None => {}
        }
    }
    false
}
