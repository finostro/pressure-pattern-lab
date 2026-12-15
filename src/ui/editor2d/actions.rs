use eframe::egui::Rect;

use crate::model::geometry::*;
use crate::model::patch::{
    PatchPlacementPreview, apply_patch_preview, compute_interior_patch_preview,
    compute_seam_bridge_preview,
};
use crate::model::presets::SEAM_COLORS;
use crate::model::types::*;
use crate::model::validation::delete_pieces;
use crate::ui::editor2d::PatternEditorState;
use crate::ui::editor2d::canvas::{screen_to_world, world_to_screen};
use crate::ui::editor2d::hit_test::{
    EDGE_HIT_RADIUS_PX, EdgeHit, FrameHits, HoveredHandle, find_closest_edge_hit, find_piece_at,
};
use crate::ui::editor2d::snap::{SNAP_RADIUS_PX, SnapCtx, SnapGuide, apply_snap_local};
use crate::ui::outcome::{EditCtx, Selection, UiOutcome};
use crate::ui::status::StatusMsg;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AlignOp {
    Left,
    CenterX,
    Right,
    Top,
    CenterY,
    Bottom,
    DistributeX,
    DistributeY,
}

/// Single shared helper for finishing an internal sew line or polygon (F4 + B2).
/// Guarantees `propagate_symmetry` is called from ALL finish paths (button, Enter, context menu, close-click).
pub fn finish_internal_line(
    state: &mut PatternEditorState,
    project: &mut InflatableProject,
    selection: &mut Selection,
    closed: bool,
    edit_ctx: &mut EditCtx,
    out: &mut UiOutcome,
) -> bool {
    let min_pts = if closed { 3 } else { 2 };
    if state.drawing_internal_points.len() < min_pts {
        return false;
    }
    let Some(pid) = state.drawing_internal_piece_id.take() else {
        return false;
    };
    let pts = std::mem::take(&mut state.drawing_internal_points);
    edit_ctx.begin_edit(project);
    let Some(piece) = project.pieces.iter_mut().find(|p| p.id == pid) else {
        return false;
    };
    let idx = piece.internal_lines.len() + 1;
    let name = if closed {
        format!("Internal Polygon {idx}")
    } else {
        format!("Internal Line {idx}")
    };
    add_internal_sew_line_ex(piece, name, pts, closed, Vec::new());
    selection.select_single(Some(pid.clone()));
    *project = propagate_symmetry(project, &pid);
    out.project_changed = true;
    out.commit_history = true;
    out.rebuild_mesh = true;
    out.set_status(StatusMsg::info(if closed {
        "Added closed internal sew polygon."
    } else {
        "Added internal sew line."
    }));
    true
}

/// Single shared helper for committing a queued seam (F4).
/// Always includes the fold hint in the status message.
pub fn commit_pending_seam(
    state: &mut PatternEditorState,
    project: &mut InflatableProject,
    edit_ctx: &mut EditCtx,
    out: &mut UiOutcome,
) -> bool {
    let n = state.pending_sew_members.len();
    if n < 2 {
        return false;
    }
    edit_ctx.begin_edit(project);
    let color = SEAM_COLORS[project.seams.len() % SEAM_COLORS.len()].to_string();
    let fold_hint = state.pending_sew_fold_hint;
    let seam = Seam {
        id: gen_id("seam"),
        name: format!("Seam {} ({n}-way)", project.seams.len() + 1),
        members: std::mem::take(&mut state.pending_sew_members),
        lock_length: project.global_lock_seam_lengths,
        color,
        fold_hint,
        construction: SeamConstruction::Auto,
        symmetry: crate::model::types::SeamSymmetryMode::Off,
    };
    project.seams.push(seam);
    out.project_changed = true;
    out.commit_history = true;
    out.rebuild_mesh = true;
    out.set_status(StatusMsg::info(format!(
        "Created {n}-way seam ({}).",
        fold_hint.short_label()
    )));
    true
}

/// Place a newly added shape at the visible canvas center, stepping right by width + 2 cm
/// until it doesn't overlap any existing piece, select it, and pan into view if needed (E7).
pub fn add_shape_smart(
    state: &mut PatternEditorState,
    project: &mut InflatableProject,
    selection: &mut Selection,
    rect: Rect,
    mut piece: PatternPiece,
    edit_ctx: &mut EditCtx,
    out: &mut UiOutcome,
) {
    edit_ctx.begin_edit(project);
    let b = get_piece_bounds(&piece);
    let center_w = screen_to_world(rect, state.pan, state.zoom, rect.center());
    let cx_local = (b.min_x + b.max_x) * 0.5;
    let cy_local = (b.min_y + b.max_y) * 0.5;
    let mut ox = (center_w.x - cx_local).round();
    let oy = (center_w.y - cy_local).round();

    let step_x = b.width.max(4.0) + 2.0;
    for _ in 0..40 {
        let a_min_x = ox + b.min_x;
        let a_max_x = ox + b.max_x;
        let a_min_y = oy + b.min_y;
        let a_max_y = oy + b.max_y;
        let overlaps = project.pieces.iter().any(|other| {
            let ob = get_piece_bounds(other);
            let b_min_x = other.offset_x + ob.min_x;
            let b_max_x = other.offset_x + ob.max_x;
            let b_min_y = other.offset_y + ob.min_y;
            let b_max_y = other.offset_y + ob.max_y;
            a_min_x < b_max_x + 0.5
                && a_max_x + 0.5 > b_min_x
                && a_min_y < b_max_y + 0.5
                && a_max_y + 0.5 > b_min_y
        });
        if !overlaps {
            break;
        }
        ox += step_x;
    }

    piece.offset_x = ox;
    piece.offset_y = oy;

    // Pan smoothly if the new piece center landed outside the visible rect
    let new_center_s = world_to_screen(rect, state.pan, state.zoom, ox + cx_local, oy + cy_local);
    if !rect.shrink(24.0).contains(new_center_s) {
        state.pan += rect.center() - new_center_s;
    }

    let name = piece.name.clone();
    selection.select_single(Some(piece.id.clone()));
    project.pieces.push(piece);
    out.project_changed = true;
    out.commit_history = true;
    out.rebuild_mesh = true;
    out.set_status(StatusMsg::info(format!("Added '{name}'.")));
}

/// Create a regular N-gon pattern piece (used by "+ Add ▾ → Regular Polygon").
pub fn create_regular_polygon_piece(
    name: &str,
    radius_cm: f64,
    sides: usize,
    chamber_in: Option<i32>,
) -> PatternPiece {
    let mut p = create_circle_piece(
        None,
        name,
        radius_cm,
        sides.max(3),
        0.0,
        0.0,
        chamber_in,
        None,
    );
    for v in &mut p.vertices {
        v.is_anchor = true;
    }
    p
}

/// Delete a vertex/internal-point/weight handle (used by Delete key and context menu).
pub fn delete_handle(
    project: &mut InflatableProject,
    handle: &HoveredHandle,
    edit_ctx: &mut EditCtx,
    out: &mut UiOutcome,
) -> bool {
    match handle {
        HoveredHandle::InternalPoint {
            piece_id,
            line_id,
            pt_idx,
            ..
        } => {
            let (pts_len, is_closed) = project
                .pieces
                .iter()
                .find(|p| &p.id == piece_id)
                .and_then(|p| p.internal_lines.iter().find(|l| &l.id == line_id))
                .map(|l| (l.points.len(), l.closed))
                .unwrap_or((0, false));
            let min_pts = if is_closed { 3 } else { 2 };
            if pts_len > min_pts {
                edit_ctx.begin_edit(project);
                *project = remove_point_from_internal_line(project, piece_id, line_id, *pt_idx);
                out.project_changed = true;
                out.commit_history = true;
                out.rebuild_mesh = true;
                out.set_status(StatusMsg::info("Removed internal sew line point."));
                true
            } else {
                out.set_status(StatusMsg::warn(format!(
                    "Internal {} needs ≥ {min_pts} points (remove it in the Inspector).",
                    if is_closed { "polygon" } else { "line" }
                )));
                false
            }
        }
        HoveredHandle::HoleVertex {
            piece_id,
            hole_id,
            vertex_idx,
            ..
        } => {
            edit_ctx.begin_edit(project);
            *project = remove_hole_vertex_with_remap(project, piece_id, hole_id, *vertex_idx);
            out.project_changed = true;
            out.commit_history = true;
            out.rebuild_mesh = true;
            out.set_status(StatusMsg::info("Removed hole vertex."));
            true
        }
        HoveredHandle::OuterVertex {
            piece_id,
            vertex_idx,
            ..
        } => {
            let can_remove = project
                .pieces
                .iter()
                .find(|p| &p.id == piece_id)
                .is_some_and(|p| p.vertices.len() > 3);
            if !can_remove {
                out.set_status(StatusMsg::warn("A piece needs at least 3 vertices."));
                return false;
            }
            edit_ctx.begin_edit(project);
            *project = remove_vertex_with_remap(project, piece_id, *vertex_idx);
            out.project_changed = true;
            out.commit_history = true;
            out.rebuild_mesh = true;
            out.set_status(StatusMsg::info("Removed vertex."));
            true
        }
        HoveredHandle::Weight { weight_id, .. } => {
            if let Some(pos) = project.weights.iter().position(|w| &w.id == weight_id) {
                edit_ctx.begin_edit(project);
                let name = project.weights[pos].name.clone();
                project.weights.remove(pos);
                out.project_changed = true;
                out.commit_history = true;
                out.live_sim_update = true;
                out.set_status(StatusMsg::info(format!(
                    "Removed weight '{name}' — Ctrl+Z to undo."
                )));
                true
            } else {
                false
            }
        }
        HoveredHandle::ResizeCorner { .. } => false,
    }
}

/// Toggle an outer vertex between corner anchor and smooth curve control point (E3).
pub fn toggle_vertex_anchor(
    project: &mut InflatableProject,
    piece_id: &str,
    vertex_idx: usize,
    edit_ctx: &mut EditCtx,
    out: &mut UiOutcome,
) {
    let Some(p_idx) = project.pieces.iter().position(|p| p.id == piece_id) else {
        return;
    };
    if vertex_idx >= project.pieces[p_idx].vertices.len() {
        return;
    }
    let anchor_count = project.pieces[p_idx]
        .vertices
        .iter()
        .filter(|v| v.is_anchor)
        .count();
    if project.pieces[p_idx].vertices[vertex_idx].is_anchor && anchor_count <= 2 {
        out.set_status(StatusMsg::warn("A piece needs at least 2 corner anchors."));
        return;
    }
    edit_ctx.begin_edit(project);
    let orig_piece = project.pieces[p_idx].clone();
    let next = !project.pieces[p_idx].vertices[vertex_idx].is_anchor;
    project.pieces[p_idx].vertices[vertex_idx].is_anchor = next;
    propagate_seam_symmetry_for_piece(project, piece_id, Some(&orig_piece));
    *project = propagate_symmetry(project, piece_id);
    out.project_changed = true;
    out.commit_history = true;
    out.rebuild_mesh = true;
    out.set_status(StatusMsg::info(if next {
        "Converted vertex to corner anchor."
    } else {
        "Converted vertex to curve control point."
    }));
}

/// Toggle per-edge seam allowance, guarded by `project.show_seam_allowance` (B5).
pub fn toggle_side_allowance(
    project: &mut InflatableProject,
    piece_id: &str,
    side_index: usize,
    edit_ctx: &mut EditCtx,
    out: &mut UiOutcome,
) {
    if !project.show_seam_allowance {
        out.set_status(StatusMsg::info(
            "Enable 'Cut allowance' to edit per-edge seam allowance.",
        ));
        return;
    }
    let Some(p_idx) = project.pieces.iter().position(|p| p.id == piece_id) else {
        return;
    };
    edit_ctx.begin_edit(project);
    let cur = get_piece_side_allowance_cm(project, &project.pieces[p_idx], side_index);
    let def = get_piece_default_allowance_cm(project, &project.pieces[p_idx]);
    let msg = if cur > 1e-4 {
        project.pieces[p_idx]
            .side_seam_allowance_cm
            .insert(side_index, 0.0);
        format!("Set Side #{side_index} seam allowance to 0.0 cm.")
    } else {
        project.pieces[p_idx]
            .side_seam_allowance_cm
            .remove(&side_index);
        format!("Restored Side #{side_index} seam allowance to +{def:.1} cm.")
    };
    *project = propagate_symmetry(project, piece_id);
    out.project_changed = true;
    out.commit_history = true;
    out.set_status(StatusMsg::info(msg));
}

pub fn duplicate_piece(
    project: &mut InflatableProject,
    selection: &mut Selection,
    piece_id: &str,
    mirror: bool,
    edit_ctx: &mut EditCtx,
    out: &mut UiOutcome,
) {
    let Some(src) = project.pieces.iter().find(|p| p.id == piece_id).cloned() else {
        return;
    };
    edit_ctx.begin_edit(project);
    let mut copy = if mirror {
        create_symmetry_copy(&src, SymmetryMode::MirrorX)
    } else {
        let mut c = src.clone();
        c.id = gen_id("piece");
        c.name = format!("{} Copy", src.name);
        c.symmetry_link = None;
        c.patch_link = None;
        let b = get_piece_bounds(&src);
        c.offset_x += b.width + 4.0;
        c
    };
    if mirror {
        let b = get_piece_bounds(&src);
        copy.offset_x = src.offset_x + b.width + 4.0;
        copy.offset_y = src.offset_y;
    }
    let name = copy.name.clone();
    selection.select_single(Some(copy.id.clone()));
    project.pieces.push(copy);
    out.project_changed = true;
    out.commit_history = true;
    out.rebuild_mesh = true;
    out.set_status(StatusMsg::info(format!(
        "{} '{name}'.",
        if mirror {
            "Created mirror copy"
        } else {
            "Duplicated"
        }
    )));
}

pub fn delete_selected_pieces(
    project: &mut InflatableProject,
    selection: &mut Selection,
    edit_ctx: &mut EditCtx,
    out: &mut UiOutcome,
) {
    if selection.is_empty() {
        return;
    }
    edit_ctx.begin_edit(project);
    let summary = delete_pieces(project, &selection.pieces);
    if !summary.removed_names.is_empty() {
        selection.clear();
        out.project_changed = true;
        out.commit_history = true;
        out.rebuild_mesh = true;
        out.set_status(StatusMsg::info(summary.status_text()));
    }
}

/// Align or distribute multiple selected pieces in world coordinates (E5).
pub fn align_selected_pieces(
    project: &mut InflatableProject,
    selection: &Selection,
    op: AlignOp,
    edit_ctx: &mut EditCtx,
    out: &mut UiOutcome,
) {
    let indices: Vec<usize> = project
        .pieces
        .iter()
        .enumerate()
        .filter(|(_, p)| selection.is_selected(&p.id))
        .map(|(i, _)| i)
        .collect();
    if indices.len() < 2 {
        return;
    }
    edit_ctx.begin_edit(project);

    let boxes: Vec<(usize, f64, f64, f64, f64)> = indices
        .iter()
        .map(|&i| {
            let p = &project.pieces[i];
            let b = get_piece_bounds(p);
            (
                i,
                p.offset_x + b.min_x,
                p.offset_x + b.max_x,
                p.offset_y + b.min_y,
                p.offset_y + b.max_y,
            )
        })
        .collect();

    let min_x = boxes.iter().map(|b| b.1).fold(f64::INFINITY, f64::min);
    let max_x = boxes.iter().map(|b| b.2).fold(f64::NEG_INFINITY, f64::max);
    let min_y = boxes.iter().map(|b| b.3).fold(f64::INFINITY, f64::min);
    let max_y = boxes.iter().map(|b| b.4).fold(f64::NEG_INFINITY, f64::max);

    match op {
        AlignOp::Left => {
            for &(i, x0, _, _, _) in &boxes {
                project.pieces[i].offset_x += min_x - x0;
            }
        }
        AlignOp::Right => {
            for &(i, _, x1, _, _) in &boxes {
                project.pieces[i].offset_x += max_x - x1;
            }
        }
        AlignOp::CenterX => {
            let cx = (min_x + max_x) * 0.5;
            for &(i, x0, x1, _, _) in &boxes {
                project.pieces[i].offset_x += cx - (x0 + x1) * 0.5;
            }
        }
        AlignOp::Bottom => {
            for &(i, _, _, y0, _) in &boxes {
                project.pieces[i].offset_y += min_y - y0;
            }
        }
        AlignOp::Top => {
            for &(i, _, _, _, y1) in &boxes {
                project.pieces[i].offset_y += max_y - y1;
            }
        }
        AlignOp::CenterY => {
            let cy = (min_y + max_y) * 0.5;
            for &(i, _, _, y0, y1) in &boxes {
                project.pieces[i].offset_y += cy - (y0 + y1) * 0.5;
            }
        }
        AlignOp::DistributeX => {
            if boxes.len() < 3 {
                return;
            }
            let mut sorted = boxes;
            sorted.sort_by(|a, b| ((a.1 + a.2) * 0.5).total_cmp(&((b.1 + b.2) * 0.5)));
            let c0 = (sorted[0].1 + sorted[0].2) * 0.5;
            let c1 = (sorted[sorted.len() - 1].1 + sorted[sorted.len() - 1].2) * 0.5;
            let n = (sorted.len() - 1) as f64;
            for (k, &(i, x0, x1, _, _)) in sorted.iter().enumerate() {
                let target = c0 + (c1 - c0) * (k as f64 / n);
                project.pieces[i].offset_x += target - (x0 + x1) * 0.5;
            }
        }
        AlignOp::DistributeY => {
            if boxes.len() < 3 {
                return;
            }
            let mut sorted = boxes;
            sorted.sort_by(|a, b| ((a.3 + a.4) * 0.5).total_cmp(&((b.3 + b.4) * 0.5)));
            let c0 = (sorted[0].3 + sorted[0].4) * 0.5;
            let c1 = (sorted[sorted.len() - 1].3 + sorted[sorted.len() - 1].4) * 0.5;
            let n = (sorted.len() - 1) as f64;
            for (k, &(i, _, _, y0, y1)) in sorted.iter().enumerate() {
                let target = c0 + (c1 - c0) * (k as f64 / n);
                project.pieces[i].offset_y += target - (y0 + y1) * 0.5;
            }
        }
    }

    out.project_changed = true;
    out.commit_history = true;
    out.set_status(StatusMsg::info("Aligned selected pieces."));
}

/// Shared WYSIWYG resolver for the Reinforcement Patch tool (used by both `paint.rs` and `tools.rs`).
/// If the pointer is near a boundary edge belonging to a seam, snaps to corner/midpoint and returns
/// a seam-bridging preview across both joined pieces; otherwise returns an interior patch preview
/// on the hovered piece. Returns `(preview, snap_label)`.
#[allow(clippy::too_many_arguments)]
pub fn compute_active_patch_preview(
    project: &InflatableProject,
    boundary_sides: &std::collections::HashMap<String, Vec<BoundarySide>>,
    state: &PatternEditorState,
    hits: &FrameHits,
    rect: Rect,
    pointer_pos: eframe::egui::Pos2,
    shift_down: bool,
    active_guides: &mut Vec<SnapGuide>,
) -> Option<(PatchPlacementPreview, String)> {
    let effective_snap = project.snap_to_grid && !shift_down && project.grid_size_cm > 0.0;
    let effective_center_snap = state.snap_to_center && !shift_down;
    let effective_vertex_snap = state.snap_to_vertices && !shift_down;

    // 1. Check boundary edge hit (prefers bridging a seam when hovering near a sewn boundary!)
    let edge_hit = hits.edge.clone().or_else(|| {
        find_closest_edge_hit(
            project,
            boundary_sides,
            rect,
            state.pan,
            state.zoom,
            pointer_pos,
            false,
            EDGE_HIT_RADIUS_PX * 1.15,
        )
    });
    if let Some(EdgeHit::Boundary {
        piece_id,
        side_index,
        frac,
        side_length_cm,
        ..
    }) = edge_hit
    {
        let px_per_cm = state.zoom.max(0.1) as f64;
        let corner_tol_frac = ((SNAP_RADIUS_PX as f64) * 1.4
            / (side_length_cm.max(0.1) * px_per_cm))
            .clamp(0.03, 0.18);
        let mid_tol_frac =
            ((SNAP_RADIUS_PX as f64) / (side_length_cm.max(0.1) * px_per_cm)).clamp(0.02, 0.12);
        let (eff_frac, snap_tag) =
            if !shift_down && effective_vertex_snap && frac <= corner_tol_frac {
                (0.0, "Corner".to_string())
            } else if !shift_down && effective_vertex_snap && (1.0 - frac) <= corner_tol_frac {
                (1.0, "Corner".to_string())
            } else if !shift_down && effective_center_snap && (frac - 0.5).abs() <= mid_tol_frac {
                (0.5, "Midpoint".to_string())
            } else {
                (frac, format!("{:.0}%", frac * 100.0))
            };
        if let Some(prev) =
            compute_seam_bridge_preview(project, &piece_id, side_index, eff_frac, &state.patch_spec)
        {
            return Some((prev, snap_tag));
        }
    }

    // 2. Fall back to single-piece interior patch centered at the snapped pointer
    let pid = hits
        .piece_id
        .clone()
        .or_else(|| find_piece_at(project, rect, state.pan, state.zoom, pointer_pos))?;
    let piece = project.pieces.iter().find(|p| p.id == pid)?;
    // Avoid nesting a new patch inside an existing unpressurized patch unless no other piece hit
    let world = screen_to_world(rect, state.pan, state.zoom, pointer_pos);
    let raw_local = Vec2::new(world.x - piece.offset_x, world.y - piece.offset_y);
    let sctx = SnapCtx {
        grid_enabled: effective_snap,
        grid_size_cm: project.grid_size_cm,
        center_enabled: effective_center_snap,
        vertex_enabled: effective_vertex_snap,
        bypass: shift_down,
        zoom_px_per_cm: state.zoom,
        all_pieces: &project.pieces,
        active_piece: Some(piece),
        exclude_vertex: None,
    };
    let (snapped, tag) = apply_snap_local(raw_local, piece, &sctx, active_guides);
    let prev = compute_interior_patch_preview(project, &pid, snapped, &state.patch_spec)?;
    let tag_s = tag.map(|t| t.label().to_string()).unwrap_or_default();
    Some((prev, tag_s))
}

/// Commit a reinforcement patch preview into the project with full undo support.
pub fn place_reinforcement_patch(
    project: &mut InflatableProject,
    selection: &mut Selection,
    state: &PatternEditorState,
    preview: &PatchPlacementPreview,
    edit_ctx: &mut EditCtx,
    out: &mut UiOutcome,
) -> bool {
    edit_ctx.begin_edit(project);
    let Some(res) = apply_patch_preview(project, preview, &state.patch_spec) else {
        out.set_status(StatusMsg::warn("Could not place reinforcement patch here."));
        return false;
    };
    selection.select_single(Some(res.patch_piece_id.clone()));
    out.project_changed = true;
    out.commit_history = true;
    out.rebuild_mesh = true;
    if let Some(sname) = &preview.seam_name {
        out.set_status(StatusMsg::success(format!(
            "Added '{}' bridging '{}' ({:.1}×{:.1} cm, {}, {} seams) — Ctrl+Z to undo.",
            res.patch_name,
            sname,
            preview.effective_width_cm,
            preview.effective_height_cm,
            state.patch_spec.stitch.label(),
            res.seams_created,
        )));
    } else {
        let host_name = res
            .host_piece_ids
            .first()
            .and_then(|id| project.pieces.iter().find(|p| &p.id == id))
            .map(|p| p.name.as_str())
            .unwrap_or("piece");
        out.set_status(StatusMsg::success(format!(
            "Added '{}' on '{}' ({:.1}×{:.1} cm, {}, {} seams) — Ctrl+Z to undo.",
            res.patch_name,
            host_name,
            preview.effective_width_cm,
            preview.effective_height_cm,
            state.patch_spec.stitch.label(),
            res.seams_created,
        )));
    }
    true
}
