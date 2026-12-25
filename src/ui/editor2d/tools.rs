use eframe::egui::{self, Rect};

use crate::model::geometry::*;
use crate::model::patch::{
    compute_seam_bridge_preview, find_patch_for_host_outline, find_seam_bridge_partner,
    is_derived_patch_stitch_line,
};
use crate::model::types::*;
use crate::ui::editor2d::actions::{
    commit_pending_seam, compute_active_patch_preview, delete_handle, delete_selected_pieces,
    duplicate_piece, finish_internal_line, place_reinforcement_patch, toggle_side_allowance,
    toggle_vertex_anchor,
};
use crate::ui::editor2d::canvas::{screen_to_world, world_to_screen};
use crate::ui::editor2d::hit_test::{
    EDGE_HIT_RADIUS_PX, EdgeHit, FrameHits, HoveredHandle, find_closest_edge_hit, find_piece_at,
    find_select_handle,
};
use crate::ui::editor2d::snap::{
    SNAP_RADIUS_PX, SnapCtx, SnapGuide, apply_snap_local, snap_piece_offset_to_other_centers,
};
use crate::ui::editor2d::vertex::{
    VertexGizmoHit, VertexRef, add_vertices_unique, apply_vertex_group_transform,
    collect_edge_vertices, collect_seam_vertices, collect_vertices_in_screen_rect,
    delete_selected_vertices, find_seam_for_edge, hit_test_vertex_gizmo, remove_vertices,
    set_selected_vertices_anchor, snapshot_touched_pieces, toggle_vertex, vertex_group_bounds,
    vertex_group_gizmo_handles,
};
use crate::ui::editor2d::{DragAction, Editor2DCache, EditorTool, PatternEditorState};
use crate::ui::outcome::{EditCtx, Selection, UiOutcome};
use crate::ui::status::StatusMsg;

/// Update the mouse cursor based on active tool, drag state, and hovered target (E2).
pub fn update_cursor(
    ui: &egui::Ui,
    response: &egui::Response,
    rect: Rect,
    project: &InflatableProject,
    state: &PatternEditorState,
    hits: &FrameHits,
) {
    if !response.hovered() && state.drag.is_none() {
        return;
    }
    if let Some(drag) = &state.drag {
        let icon = match drag {
            DragAction::Pan => egui::CursorIcon::Grabbing,
            DragAction::MovePieces { .. } | DragAction::MoveVertexGroup { .. } => {
                egui::CursorIcon::Move
            }
            DragAction::ResizePiece { corner, .. }
            | DragAction::ScaleVertexGroup { corner, .. } => match corner {
                0 | 2 => egui::CursorIcon::ResizeNeSw,
                _ => egui::CursorIcon::ResizeNwSe,
            },
            DragAction::RotateVertexGroup { .. } => egui::CursorIcon::Grabbing,
            DragAction::BoxSelect { .. } | DragAction::BoxSelectVertices { .. } => {
                egui::CursorIcon::Crosshair
            }
            _ => egui::CursorIcon::Grabbing,
        };
        ui.ctx().set_cursor_icon(icon);
        return;
    }

    let hover_pos = ui.input(|i| i.pointer.hover_pos());
    let icon = match state.tool {
        EditorTool::Select => match &hits.handle {
            Some(HoveredHandle::ResizeCorner { corner, .. }) => match corner {
                0 | 2 => egui::CursorIcon::ResizeNeSw,
                _ => egui::CursorIcon::ResizeNwSe,
            },
            Some(_) => egui::CursorIcon::Grab,
            None => {
                if hits.piece_id.is_some() {
                    egui::CursorIcon::Move
                } else {
                    egui::CursorIcon::Default
                }
            }
        },
        EditorTool::Vertex => {
            let gizmo_hit = hover_pos.and_then(|hp| {
                if state.selected_vertices.len() >= 2 {
                    let b = vertex_group_bounds(project, &state.selected_vertices)?;
                    let (corners, rot_knob, _) =
                        vertex_group_gizmo_handles(rect, state.pan, state.zoom, &b);
                    hit_test_vertex_gizmo(hp, &corners, rot_knob)
                } else {
                    None
                }
            });
            match gizmo_hit {
                Some(VertexGizmoHit::ScaleCorner(c)) => match c {
                    0 | 2 => egui::CursorIcon::ResizeNeSw,
                    _ => egui::CursorIcon::ResizeNwSe,
                },
                Some(VertexGizmoHit::RotateKnob) => egui::CursorIcon::Grab,
                None => {
                    if hits
                        .handle
                        .as_ref()
                        .and_then(VertexRef::from_hovered_handle)
                        .is_some()
                    {
                        egui::CursorIcon::Grab
                    } else if hits.edge.is_some() {
                        egui::CursorIcon::PointingHand
                    } else {
                        egui::CursorIcon::Crosshair
                    }
                }
            }
        }
        EditorTool::SplitEdge
        | EditorTool::AddCurvePoint
        | EditorTool::DrawInternalLine
        | EditorTool::MountWeight => egui::CursorIcon::Crosshair,
        EditorTool::Sew => {
            if hits.edge.is_some() {
                egui::CursorIcon::PointingHand
            } else {
                egui::CursorIcon::Crosshair
            }
        }
        EditorTool::ReinforcementPatch => {
            let on_linked_pt = matches!(
                &hits.handle,
                Some(HoveredHandle::InternalPoint { piece_id, line_id, .. })
                    if find_patch_for_host_outline(project, piece_id, line_id).is_some()
            );
            if on_linked_pt {
                egui::CursorIcon::Grab
            } else if hits.edge.is_some() {
                egui::CursorIcon::PointingHand
            } else {
                egui::CursorIcon::Crosshair
            }
        }
    };
    ui.ctx().set_cursor_icon(icon);
}

#[allow(clippy::too_many_arguments)]
pub fn handle_pointer_interactions(
    ui: &egui::Ui,
    response: &egui::Response,
    rect: Rect,
    hint_hud_rect: Rect,
    project: &mut InflatableProject,
    cache: &Editor2DCache,
    selection: &mut Selection,
    state: &mut PatternEditorState,
    hits: &FrameHits,
    active_guides: &mut Vec<SnapGuide>,
    edit_ctx: &mut EditCtx,
    out: &mut UiOutcome,
) {
    let pointer_pos = ui.input(|i| i.pointer.interact_pos());
    let press_origin = ui.input(|i| i.pointer.press_origin());
    let shift_down = ui.input(|i| i.modifiers.shift);
    let ctrl_down = ui.input(|i| i.modifiers.command || i.modifiers.ctrl);
    let effective_snap = project.snap_to_grid && !shift_down && project.grid_size_cm > 0.0;
    let effective_center_snap = state.snap_to_center && !shift_down;
    let effective_vertex_snap = state.snap_to_vertices && !shift_down;

    let over_hint_hud = press_origin
        .or(pointer_pos)
        .is_some_and(|p| hint_hud_rect.contains(p));

    // Middle or Right drag -> Pan
    if !over_hint_hud
        && (response.drag_started_by(egui::PointerButton::Middle)
            || response.drag_started_by(egui::PointerButton::Secondary))
    {
        state.drag = Some(DragAction::Pan);
        state.pre_drag_project = None;
    }

    // Primary pointer drag start (use press_origin so drag threshold never misses a handle!)
    if !over_hint_hud
        && response.drag_started_by(egui::PointerButton::Primary)
        && let Some(pp) = press_origin.or(pointer_pos)
    {
        let world = screen_to_world(rect, state.pan, state.zoom, pp);
        if state.tool == EditorTool::Select {
            let mut started = false;

            // Strict priority (E9 + E2):
            // 1. Vertex handles (any piece! Direct vertex drag on unselected piece selects & drags in one gesture)
            // 2. Resize handles (on primary selected piece)
            // 3. Mounted weights
            if let Some(handle) = find_select_handle(
                project, selection, rect, state.pan, state.zoom, pp, true, true,
            ) {
                match handle {
                    HoveredHandle::InternalPoint {
                        piece_id,
                        line_id,
                        pt_idx,
                        ..
                    } => {
                        if let Some(piece) =
                            project.pieces.iter().find(|p| p.id == piece_id).cloned()
                        {
                            selection.select_single(Some(piece_id.clone()));
                            state.pre_drag_project = Some(project.clone());
                            state.drag = Some(DragAction::MoveInternalPoint {
                                piece_id,
                                line_id,
                                pt_idx,
                                orig_piece: piece,
                            });
                            started = true;
                        }
                    }
                    HoveredHandle::HoleVertex {
                        piece_id,
                        hole_id,
                        vertex_idx,
                        ..
                    } => {
                        if let Some(piece) =
                            project.pieces.iter().find(|p| p.id == piece_id).cloned()
                        {
                            selection.select_single(Some(piece_id.clone()));
                            state.pre_drag_project = Some(project.clone());
                            state.drag = Some(DragAction::MoveHoleVertex {
                                piece_id,
                                hole_id,
                                vertex_idx,
                                orig_piece: piece,
                            });
                            started = true;
                        }
                    }
                    HoveredHandle::OuterVertex {
                        piece_id,
                        vertex_idx,
                        ..
                    } => {
                        if let Some(piece) =
                            project.pieces.iter().find(|p| p.id == piece_id).cloned()
                        {
                            selection.select_single(Some(piece_id.clone()));
                            state.pre_drag_project = Some(project.clone());
                            state.drag = Some(DragAction::MoveVertex {
                                piece_id,
                                vertex_idx,
                                orig_piece: piece,
                            });
                            started = true;
                        }
                    }
                    HoveredHandle::ResizeCorner {
                        piece_id, corner, ..
                    } => {
                        if let Some(piece) =
                            project.pieces.iter().find(|p| p.id == piece_id).cloned()
                        {
                            let b = get_piece_bounds(&piece);
                            state.pre_drag_project = Some(project.clone());
                            state.drag = Some(DragAction::ResizePiece {
                                piece_id,
                                corner,
                                orig_piece: piece,
                                orig_bounds: b,
                            });
                            started = true;
                        }
                    }
                    HoveredHandle::Weight {
                        weight_id,
                        piece_id,
                        ..
                    } => {
                        if let Some(piece) =
                            project.pieces.iter().find(|p| p.id == piece_id).cloned()
                        {
                            selection.select_single(Some(piece_id));
                            selection.weight_id = Some(weight_id.clone());
                            state.pre_drag_project = Some(project.clone());
                            state.drag = Some(DragAction::MoveWeight {
                                weight_id,
                                orig_piece: piece,
                            });
                            started = true;
                        }
                    }
                }
            }

            // 4. Internal sew line body or hole interior on primary selected piece
            if !started
                && let Some(sel_id) = selection.primary()
                && let Some(piece) = project.pieces.iter().find(|p| p.id == sel_id).cloned()
            {
                let local = Vec2::new(world.x - piece.offset_x, world.y - piece.offset_y);
                'iline_seg: for iline in &piece.internal_lines {
                    if is_derived_patch_stitch_line(project, &piece.id, &iline.id) {
                        continue;
                    }
                    for iseg in get_internal_line_segments(iline) {
                        for seg in iseg.points.windows(2) {
                            let (a, b) = (seg[0], seg[1]);
                            let dx = b.x - a.x;
                            let dy = b.y - a.y;
                            let l2 = dx * dx + dy * dy;
                            let t = if l2 > 1e-12 {
                                (((local.x - a.x) * dx + (local.y - a.y) * dy) / l2).clamp(0.0, 1.0)
                            } else {
                                0.0
                            };
                            let proj = Vec2::new(a.x + dx * t, a.y + dy * t);
                            let sp = world_to_screen(
                                rect,
                                state.pan,
                                state.zoom,
                                piece.offset_x + proj.x,
                                piece.offset_y + proj.y,
                            );
                            if sp.distance(pp) < 9.0 {
                                state.pre_drag_project = Some(project.clone());
                                state.drag = Some(DragAction::MoveInternalLine {
                                    piece_id: piece.id.clone(),
                                    line_id: iline.id.clone(),
                                    start_world: world,
                                    orig_piece: piece.clone(),
                                });
                                started = true;
                                break 'iline_seg;
                            }
                        }
                    }
                }
                if !started && let Some(holes) = &piece.holes {
                    for hole in holes {
                        let hpoly: Vec<Vec2> =
                            hole.vertices.iter().map(|v| Vec2::new(v.x, v.y)).collect();
                        if is_point_in_polygon(local, &hpoly) {
                            state.pre_drag_project = Some(project.clone());
                            state.drag = Some(DragAction::MoveHole {
                                piece_id: piece.id.clone(),
                                hole_id: hole.id.clone(),
                                start_world: world,
                                orig_piece: piece.clone(),
                            });
                            started = true;
                            break;
                        }
                    }
                }
            }

            // 5. Piece body (single or multi-selection move — E5!)
            if !started
                && let Some(hit_pid) = find_piece_at(project, rect, state.pan, state.zoom, pp)
            {
                if !selection.is_selected(&hit_pid) {
                    if shift_down {
                        selection.toggle_piece(&hit_pid);
                    } else {
                        selection.select_single(Some(hit_pid.clone()));
                    }
                }
                let moving: Vec<(String, Vec2)> = project
                    .pieces
                    .iter()
                    .filter(|p| selection.is_selected(&p.id))
                    .map(|p| (p.id.clone(), Vec2::new(p.offset_x, p.offset_y)))
                    .collect();
                if !moving.is_empty() {
                    state.pre_drag_project = Some(project.clone());
                    state.drag = Some(DragAction::MovePieces {
                        anchor_piece_id: hit_pid,
                        start_world: world,
                        orig_offsets: moving,
                    });
                    started = true;
                }
            }

            // 6. Empty canvas: Shift+left-drag -> Box Select (E5), plain left-drag -> Pan
            if !started {
                if shift_down {
                    state.drag = Some(DragAction::BoxSelect {
                        start_screen: pp,
                        current_screen: pp,
                    });
                    state.pre_drag_project = None;
                } else {
                    state.drag = Some(DragAction::Pan);
                    state.pre_drag_project = None;
                }
            }
        } else if state.tool == EditorTool::Vertex {
            let mut started = false;

            // 1. Vertex group gizmo handles (scale corners & top rotation knob when >= 2 selected)
            if state.selected_vertices.len() >= 2
                && let Some(b) = vertex_group_bounds(project, &state.selected_vertices)
            {
                let (corners, rot_knob, _) =
                    vertex_group_gizmo_handles(rect, state.pan, state.zoom, &b);
                if let Some(ghit) = hit_test_vertex_gizmo(pp, &corners, rot_knob) {
                    let orig_pieces = snapshot_touched_pieces(project, &state.selected_vertices);
                    state.pre_drag_project = Some(project.clone());
                    match ghit {
                        VertexGizmoHit::ScaleCorner(corner) => {
                            let half_w = ((b.max_x - b.min_x) * 0.5).max(0.25);
                            let half_h = ((b.max_y - b.min_y) * 0.5).max(0.25);
                            state.drag = Some(DragAction::ScaleVertexGroup {
                                corner,
                                centroid_world: b.centroid,
                                orig_half_w: half_w,
                                orig_half_h: half_h,
                                orig_pieces,
                            });
                        }
                        VertexGizmoHit::RotateKnob => {
                            let ang = (world.y - b.centroid.y).atan2(world.x - b.centroid.x);
                            state.drag = Some(DragAction::RotateVertexGroup {
                                centroid_world: b.centroid,
                                start_angle_rad: ang,
                                orig_pieces,
                            });
                        }
                    }
                    started = true;
                }
            }

            // 2. Drag a vertex handle (moves all selected vertices together!)
            if !started
                && let Some(handle) = find_select_handle(
                    project, selection, rect, state.pan, state.zoom, pp, false, false,
                )
                && let Some(vref) = VertexRef::from_hovered_handle(&handle)
            {
                if !state.selected_vertices.contains(&vref) {
                    if shift_down {
                        state.selected_vertices.push(vref.clone());
                    } else {
                        state.selected_vertices.clear();
                        state.selected_vertices.push(vref.clone());
                    }
                }
                if let Some(anchor_w) = vref.world_pos(project) {
                    let orig_pieces = snapshot_touched_pieces(project, &state.selected_vertices);
                    state.pre_drag_project = Some(project.clone());
                    state.drag = Some(DragAction::MoveVertexGroup {
                        anchor: vref,
                        anchor_orig_world: anchor_w,
                        start_world: world,
                        orig_pieces,
                    });
                    started = true;
                }
            }

            // 3. Otherwise left-drag marquee box-selects vertices across any piece!
            if !started {
                state.drag = Some(DragAction::BoxSelectVertices {
                    start_screen: pp,
                    current_screen: pp,
                    additive: shift_down,
                    subtractive: ctrl_down,
                });
                state.pre_drag_project = None;
            }
        } else if state.tool == EditorTool::ReinforcementPatch {
            // Allow dragging existing linked patch outline corners or bodies directly in the Patch tool!
            let mut started = false;
            if let Some(HoveredHandle::InternalPoint {
                piece_id,
                line_id,
                pt_idx,
                ..
            }) = find_select_handle(
                project, selection, rect, state.pan, state.zoom, pp, false, false,
            ) && find_patch_for_host_outline(project, &piece_id, &line_id).is_some()
                && let Some(piece) = project.pieces.iter().find(|p| p.id == piece_id).cloned()
            {
                selection.select_single(Some(piece_id.clone()));
                state.pre_drag_project = Some(project.clone());
                state.drag = Some(DragAction::MoveInternalPoint {
                    piece_id,
                    line_id,
                    pt_idx,
                    orig_piece: piece,
                });
                started = true;
            }
            if !started {
                'patch_body: for piece in project.pieces.iter().rev() {
                    let local = Vec2::new(world.x - piece.offset_x, world.y - piece.offset_y);
                    for iline in &piece.internal_lines {
                        if find_patch_for_host_outline(project, &piece.id, &iline.id).is_none() {
                            continue;
                        }
                        for iseg in get_internal_line_segments(iline) {
                            for seg in iseg.points.windows(2) {
                                let (a, b) = (seg[0], seg[1]);
                                let dx = b.x - a.x;
                                let dy = b.y - a.y;
                                let l2 = dx * dx + dy * dy;
                                let t = if l2 > 1e-12 {
                                    (((local.x - a.x) * dx + (local.y - a.y) * dy) / l2)
                                        .clamp(0.0, 1.0)
                                } else {
                                    0.0
                                };
                                let proj = Vec2::new(a.x + dx * t, a.y + dy * t);
                                let sp = world_to_screen(
                                    rect,
                                    state.pan,
                                    state.zoom,
                                    piece.offset_x + proj.x,
                                    piece.offset_y + proj.y,
                                );
                                if sp.distance(pp) < 9.0 {
                                    selection.select_single(Some(piece.id.clone()));
                                    state.pre_drag_project = Some(project.clone());
                                    state.drag = Some(DragAction::MoveInternalLine {
                                        piece_id: piece.id.clone(),
                                        line_id: iline.id.clone(),
                                        start_world: world,
                                        orig_piece: piece.clone(),
                                    });
                                    break 'patch_body;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Active drag update — use Option::take to avoid cloning DragAction every frame (C2!)
    if response.dragged()
        && let Some(mut drag) = state.drag.take()
    {
        match &mut drag {
            DragAction::Pan => {
                state.pan += response.drag_delta();
            }
            DragAction::BoxSelect { current_screen, .. }
            | DragAction::BoxSelectVertices { current_screen, .. } => {
                if let Some(pp) = pointer_pos {
                    *current_screen = pp;
                }
            }
            DragAction::MoveVertexGroup {
                anchor,
                anchor_orig_world,
                start_world,
                orig_pieces,
            } => {
                if let Some(pp) = pointer_pos {
                    let w = screen_to_world(rect, state.pan, state.zoom, pp);
                    let raw_dx = w.x - start_world.x;
                    let raw_dy = w.y - start_world.y;
                    let anchor_target_w =
                        Vec2::new(anchor_orig_world.x + raw_dx, anchor_orig_world.y + raw_dy);
                    let mut dx = raw_dx;
                    let mut dy = raw_dy;
                    let mut tag_s = String::new();
                    if let Some(orig_piece) = orig_pieces.get(anchor.piece_id()) {
                        let raw_local = Vec2::new(
                            anchor_target_w.x - orig_piece.offset_x,
                            anchor_target_w.y - orig_piece.offset_y,
                        );
                        let exclude = match anchor {
                            VertexRef::Outer {
                                piece_id,
                                vertex_idx,
                            } => Some((piece_id.as_str(), *vertex_idx)),
                            _ => None,
                        };
                        let sctx = SnapCtx {
                            grid_enabled: effective_snap,
                            grid_size_cm: project.grid_size_cm,
                            center_enabled: effective_center_snap,
                            vertex_enabled: effective_vertex_snap,
                            bypass: shift_down,
                            zoom_px_per_cm: state.zoom,
                            all_pieces: &project.pieces,
                            active_piece: Some(orig_piece),
                            exclude_vertex: exclude,
                        };
                        let (snapped_local, tag) =
                            apply_snap_local(raw_local, orig_piece, &sctx, active_guides);
                        let snapped_w = Vec2::new(
                            orig_piece.offset_x + snapped_local.x,
                            orig_piece.offset_y + snapped_local.y,
                        );
                        dx = snapped_w.x - anchor_orig_world.x;
                        dy = snapped_w.y - anchor_orig_world.y;
                        if let Some(t) = tag {
                            tag_s = format!(" · {}", t.label());
                        }
                    }
                    apply_vertex_group_transform(
                        project,
                        state.pre_drag_project.as_ref(),
                        orig_pieces,
                        &state.selected_vertices,
                        |pt| Vec2::new(pt.x + dx, pt.y + dy),
                    );
                    let nv = state.selected_vertices.len();
                    state.live_resize_label = Some(format!(
                        "Move {nv} {} ({dx:+.1}, {dy:+.1}) cm{tag_s}",
                        if nv == 1 { "vertex" } else { "vertices" }
                    ));
                    out.project_changed = true;
                }
            }
            DragAction::ScaleVertexGroup {
                centroid_world,
                orig_half_w,
                orig_half_h,
                orig_pieces,
                ..
            } => {
                if let Some(pp) = pointer_pos {
                    let w = screen_to_world(rect, state.pan, state.zoom, pp);
                    let rx = (w.x - centroid_world.x).abs();
                    let ry = (w.y - centroid_world.y).abs();
                    let raw_sx = (rx / *orig_half_w).clamp(0.1, 8.0);
                    let raw_sy = (ry / *orig_half_h).clamp(0.1, 8.0);
                    let (sx, sy) = if ctrl_down {
                        (raw_sx, raw_sy)
                    } else {
                        let u = if *orig_half_w >= *orig_half_h {
                            raw_sx
                        } else {
                            raw_sy
                        };
                        (u, u)
                    };
                    let c = *centroid_world;
                    apply_vertex_group_transform(
                        project,
                        state.pre_drag_project.as_ref(),
                        orig_pieces,
                        &state.selected_vertices,
                        |pt| Vec2::new(c.x + (pt.x - c.x) * sx, c.y + (pt.y - c.y) * sy),
                    );
                    let mode_s = if ctrl_down {
                        format!("Scale X {:.0}% · Y {:.0}%", sx * 100.0, sy * 100.0)
                    } else {
                        format!("Scale {:.0}% (Ctrl: free X/Y)", sx * 100.0)
                    };
                    state.live_resize_label = Some(mode_s);
                    out.project_changed = true;
                }
            }
            DragAction::RotateVertexGroup {
                centroid_world,
                start_angle_rad,
                orig_pieces,
            } => {
                if let Some(pp) = pointer_pos {
                    let w = screen_to_world(rect, state.pan, state.zoom, pp);
                    let cur_ang = (w.y - centroid_world.y).atan2(w.x - centroid_world.x);
                    let mut delta_deg = (cur_ang - *start_angle_rad).to_degrees();
                    while delta_deg > 180.0 {
                        delta_deg -= 360.0;
                    }
                    while delta_deg < -180.0 {
                        delta_deg += 360.0;
                    }
                    if ctrl_down {
                        delta_deg = (delta_deg / 15.0).round() * 15.0;
                    }
                    let (sin_a, cos_a) = delta_deg.to_radians().sin_cos();
                    let c = *centroid_world;
                    apply_vertex_group_transform(
                        project,
                        state.pre_drag_project.as_ref(),
                        orig_pieces,
                        &state.selected_vertices,
                        |pt| {
                            let rx = pt.x - c.x;
                            let ry = pt.y - c.y;
                            Vec2::new(c.x + rx * cos_a - ry * sin_a, c.y + rx * sin_a + ry * cos_a)
                        },
                    );
                    let snap_s = if ctrl_down {
                        " · 15° snap"
                    } else {
                        " (Ctrl: 15°)"
                    };
                    state.live_resize_label = Some(format!("Rotate {delta_deg:+.1}°{snap_s}"));
                    out.project_changed = true;
                }
            }
            DragAction::MovePieces {
                anchor_piece_id,
                start_world,
                orig_offsets,
            } => {
                if let Some(pp) = pointer_pos {
                    let w = screen_to_world(rect, state.pan, state.zoom, pp);
                    let mut dx = w.x - start_world.x;
                    let mut dy = w.y - start_world.y;
                    let anchor_orig = orig_offsets
                        .iter()
                        .find(|(id, _)| id == anchor_piece_id)
                        .map(|(_, o)| *o)
                        .unwrap_or(Vec2::new(0.0, 0.0));
                    let mut nx = anchor_orig.x + dx;
                    let mut ny = anchor_orig.y + dy;
                    if effective_snap {
                        let g = project.grid_size_cm;
                        nx = (nx / g).round() * g;
                        ny = (ny / g).round() * g;
                    }
                    let mut tag = "";
                    if effective_center_snap
                        && orig_offsets.len() == 1
                        && let Some(piece_snap) = project
                            .pieces
                            .iter()
                            .find(|p| p.id == *anchor_piece_id)
                            .cloned()
                    {
                        let thresh_cm = (SNAP_RADIUS_PX / state.zoom.max(0.1)) as f64;
                        let (sx, sy, fx, fy) = snap_piece_offset_to_other_centers(
                            nx,
                            ny,
                            &piece_snap,
                            &project.pieces,
                            thresh_cm,
                            active_guides,
                        );
                        nx = sx;
                        ny = sy;
                        if fx && fy {
                            tag = " · CENTERED";
                        } else if fx {
                            tag = " · MID-X";
                        } else if fy {
                            tag = " · MID-Y";
                        }
                    }
                    dx = nx - anchor_orig.x;
                    dy = ny - anchor_orig.y;
                    for (pid, orig_off) in orig_offsets.iter() {
                        if let Some(p) = project.pieces.iter_mut().find(|p| &p.id == pid) {
                            p.offset_x = orig_off.x + dx;
                            p.offset_y = orig_off.y + dy;
                            out.project_changed = true;
                        }
                    }
                    state.live_resize_label = Some(format!(
                        "Move {} ({dx:+.1}, {dy:+.1}) cm{tag}",
                        if orig_offsets.len() > 1 {
                            format!("{} pieces", orig_offsets.len())
                        } else {
                            "piece".to_string()
                        }
                    ));
                }
            }
            DragAction::MoveVertex {
                piece_id,
                vertex_idx,
                orig_piece,
            } => {
                if let Some(pp) = pointer_pos {
                    let w = screen_to_world(rect, state.pan, state.zoom, pp);
                    let raw_local = Vec2::new(w.x - orig_piece.offset_x, w.y - orig_piece.offset_y);
                    let sctx = SnapCtx {
                        grid_enabled: effective_snap,
                        grid_size_cm: project.grid_size_cm,
                        center_enabled: effective_center_snap,
                        vertex_enabled: effective_vertex_snap,
                        bypass: shift_down,
                        zoom_px_per_cm: state.zoom,
                        all_pieces: &project.pieces,
                        active_piece: Some(orig_piece),
                        exclude_vertex: Some((piece_id.as_str(), *vertex_idx)),
                    };
                    let (snapped, tag) =
                        apply_snap_local(raw_local, orig_piece, &sctx, active_guides);
                    let orig_v = orig_piece.vertices.get(*vertex_idx).cloned();
                    let updated = move_vertex_with_self_symmetry(
                        orig_piece,
                        *vertex_idx,
                        snapped.x,
                        snapped.y,
                    );
                    if let Some(base) = state.pre_drag_project.as_ref() {
                        *project = base.clone();
                    }
                    if let Some(p) = project.pieces.iter_mut().find(|p| &p.id == piece_id) {
                        *p = updated;
                    }
                    propagate_seam_symmetry_for_piece(project, piece_id, Some(orig_piece));
                    *project = propagate_seam_lengths(project, piece_id);
                    let tag_s = tag.map(|t| format!(" · {}", t.label())).unwrap_or_default();
                    let delta_s = orig_v
                        .map(|ov| {
                            let dx = snapped.x - ov.x;
                            let dy = snapped.y - ov.y;
                            let ang = dy.atan2(dx).to_degrees();
                            format!(" (Δ {dx:+.1}, {dy:+.1} cm, {ang:.0}°)")
                        })
                        .unwrap_or_default();
                    state.live_resize_label = Some(format!(
                        "Vertex ({:.1}, {:.1}) cm{delta_s}{tag_s}",
                        snapped.x, snapped.y
                    ));
                    out.project_changed = true;
                }
            }
            DragAction::MoveHoleVertex {
                piece_id,
                hole_id,
                vertex_idx,
                orig_piece,
            } => {
                if let Some(pp) = pointer_pos {
                    let w = screen_to_world(rect, state.pan, state.zoom, pp);
                    let raw_local = Vec2::new(w.x - orig_piece.offset_x, w.y - orig_piece.offset_y);
                    let sctx = SnapCtx {
                        grid_enabled: effective_snap,
                        grid_size_cm: project.grid_size_cm,
                        center_enabled: effective_center_snap,
                        vertex_enabled: effective_vertex_snap,
                        bypass: shift_down,
                        zoom_px_per_cm: state.zoom,
                        all_pieces: &project.pieces,
                        active_piece: Some(orig_piece),
                        exclude_vertex: None,
                    };
                    let (snapped, tag) =
                        apply_snap_local(raw_local, orig_piece, &sctx, active_guides);
                    let updated = move_hole_vertex_with_self_symmetry(
                        orig_piece,
                        hole_id,
                        *vertex_idx,
                        snapped.x,
                        snapped.y,
                    );
                    if let Some(base) = state.pre_drag_project.as_ref() {
                        *project = base.clone();
                    }
                    if let Some(p) = project.pieces.iter_mut().find(|p| &p.id == piece_id) {
                        *p = updated;
                    }
                    propagate_seam_symmetry_for_piece(project, piece_id, Some(orig_piece));
                    *project = propagate_seam_lengths(project, piece_id);
                    let tag_s = tag.map(|t| format!(" · {}", t.label())).unwrap_or_default();
                    state.live_resize_label = Some(format!(
                        "Hole Pt ({:.1}, {:.1}) cm{tag_s}",
                        snapped.x, snapped.y
                    ));
                    out.project_changed = true;
                }
            }
            DragAction::MoveHole {
                piece_id,
                hole_id,
                start_world,
                orig_piece,
            } => {
                if let Some(pp) = pointer_pos {
                    let w = screen_to_world(rect, state.pan, state.zoom, pp);
                    let mut dx = w.x - start_world.x;
                    let mut dy = w.y - start_world.y;
                    let mut tag_s = String::new();
                    if let Some(orig_hole) = orig_piece
                        .holes
                        .as_ref()
                        .and_then(|hs| hs.iter().find(|h| &h.id == hole_id))
                    {
                        let hc = get_hole_centroid(orig_hole);
                        let sctx = SnapCtx {
                            grid_enabled: effective_snap,
                            grid_size_cm: project.grid_size_cm,
                            center_enabled: effective_center_snap,
                            vertex_enabled: false,
                            bypass: shift_down,
                            zoom_px_per_cm: state.zoom,
                            all_pieces: &project.pieces,
                            active_piece: Some(orig_piece),
                            exclude_vertex: None,
                        };
                        let (snapped, tag) = apply_snap_local(
                            Vec2::new(hc.x + dx, hc.y + dy),
                            orig_piece,
                            &sctx,
                            active_guides,
                        );
                        dx = snapped.x - hc.x;
                        dy = snapped.y - hc.y;
                        if let Some(t) = tag {
                            tag_s = format!(" · {}", t.label());
                        }
                    }
                    let updated = translate_hole(orig_piece, hole_id, dx, dy);
                    if let Some(p) = project.pieces.iter_mut().find(|p| &p.id == piece_id) {
                        *p = updated;
                    }
                    *project = propagate_symmetry(project, piece_id);
                    state.live_resize_label =
                        Some(format!("Move Hole ({dx:+.1}, {dy:+.1}) cm{tag_s}"));
                    out.project_changed = true;
                }
            }
            DragAction::MoveInternalPoint {
                piece_id,
                line_id,
                pt_idx,
                orig_piece,
            } => {
                if let Some(pp) = pointer_pos {
                    let w = screen_to_world(rect, state.pan, state.zoom, pp);
                    let raw_local = Vec2::new(w.x - orig_piece.offset_x, w.y - orig_piece.offset_y);
                    let sctx = SnapCtx {
                        grid_enabled: effective_snap,
                        grid_size_cm: project.grid_size_cm,
                        center_enabled: effective_center_snap,
                        vertex_enabled: effective_vertex_snap,
                        bypass: shift_down,
                        zoom_px_per_cm: state.zoom,
                        all_pieces: &project.pieces,
                        active_piece: Some(orig_piece),
                        exclude_vertex: None,
                    };
                    let (snapped, tag) =
                        apply_snap_local(raw_local, orig_piece, &sctx, active_guides);
                    let updated = move_internal_line_point(
                        orig_piece, line_id, *pt_idx, snapped.x, snapped.y,
                    );
                    let len_cm = updated
                        .internal_lines
                        .iter()
                        .find(|l| &l.id == line_id)
                        .map(|l| polyline_length(&l.points))
                        .unwrap_or(0.0);
                    if let Some(base) = state.pre_drag_project.as_ref() {
                        *project = base.clone();
                    }
                    if let Some(p) = project.pieces.iter_mut().find(|p| &p.id == piece_id) {
                        *p = updated;
                    }
                    propagate_seam_symmetry_for_piece(project, piece_id, Some(orig_piece));
                    *project = propagate_seam_lengths(project, piece_id);
                    let tag_s = tag.map(|t| format!(" · {}", t.label())).unwrap_or_default();
                    let sync_s =
                        if find_patch_for_host_outline(project, piece_id, line_id).is_some() {
                            " · Patch Synced"
                        } else {
                            ""
                        };
                    state.live_resize_label = Some(format!(
                        "Line Pt ({:.1}, {:.1}) cm · L={len_cm:.1} cm{tag_s}{sync_s}",
                        snapped.x, snapped.y
                    ));
                    out.project_changed = true;
                }
            }
            DragAction::MoveInternalLine {
                piece_id,
                line_id,
                start_world,
                orig_piece,
            } => {
                if let Some(pp) = pointer_pos {
                    let w = screen_to_world(rect, state.pan, state.zoom, pp);
                    let mut dx = w.x - start_world.x;
                    let mut dy = w.y - start_world.y;
                    let mut tag_s = String::new();
                    if let Some(orig_line) =
                        orig_piece.internal_lines.iter().find(|l| &l.id == line_id)
                        && !orig_line.points.is_empty()
                    {
                        let (mut mn_x, mut mx_x) = (f64::INFINITY, f64::NEG_INFINITY);
                        let (mut mn_y, mut mx_y) = (f64::INFINITY, f64::NEG_INFINITY);
                        for p in &orig_line.points {
                            mn_x = mn_x.min(p.x);
                            mx_x = mx_x.max(p.x);
                            mn_y = mn_y.min(p.y);
                            mx_y = mx_y.max(p.y);
                        }
                        let lc_x = (mn_x + mx_x) * 0.5;
                        let lc_y = (mn_y + mx_y) * 0.5;
                        let sctx = SnapCtx {
                            grid_enabled: effective_snap,
                            grid_size_cm: project.grid_size_cm,
                            center_enabled: effective_center_snap,
                            vertex_enabled: false,
                            bypass: shift_down,
                            zoom_px_per_cm: state.zoom,
                            all_pieces: &project.pieces,
                            active_piece: Some(orig_piece),
                            exclude_vertex: None,
                        };
                        let (snapped, tag) = apply_snap_local(
                            Vec2::new(lc_x + dx, lc_y + dy),
                            orig_piece,
                            &sctx,
                            active_guides,
                        );
                        dx = snapped.x - lc_x;
                        dy = snapped.y - lc_y;
                        if let Some(t) = tag {
                            tag_s = format!(" · {}", t.label());
                        }
                    }
                    let updated = translate_internal_line(orig_piece, line_id, dx, dy);
                    if let Some(p) = project.pieces.iter_mut().find(|p| &p.id == piece_id) {
                        *p = updated;
                    }
                    *project = propagate_symmetry(project, piece_id);
                    let sync_s =
                        if find_patch_for_host_outline(project, piece_id, line_id).is_some() {
                            " · Patch Synced"
                        } else {
                            ""
                        };
                    state.live_resize_label =
                        Some(format!("Move Line ({dx:+.1}, {dy:+.1}) cm{tag_s}{sync_s}"));
                    out.project_changed = true;
                }
            }
            DragAction::ResizePiece {
                piece_id,
                corner,
                orig_piece,
                orig_bounds,
            } => {
                if let Some(pp) = pointer_pos {
                    let w = screen_to_world(rect, state.pan, state.zoom, pp);
                    let lx = w.x - orig_piece.offset_x;
                    let ly = w.y - orig_piece.offset_y;
                    let (opp_x, opp_y) = match *corner {
                        0 => (orig_bounds.max_x, orig_bounds.max_y),
                        1 => (orig_bounds.min_x, orig_bounds.max_y),
                        2 => (orig_bounds.min_x, orig_bounds.min_y),
                        _ => (orig_bounds.max_x, orig_bounds.min_y),
                    };
                    let raw_w = (lx - opp_x).abs().max(0.5);
                    let raw_h = (ly - opp_y).abs().max(0.5);
                    let ow = orig_bounds.width.max(1.0);
                    let oh = orig_bounds.height.max(1.0);

                    // E4: Ctrl = free aspect (replaces Alt); locked-aspect snaps dominant dimension only!
                    let (fx, fy) = if ctrl_down {
                        let mut nw = raw_w;
                        let mut nh = raw_h;
                        if effective_snap {
                            let g = project.grid_size_cm;
                            nw = ((nw / g).round() * g).max(g);
                            nh = ((nh / g).round() * g).max(g);
                        }
                        ((nw / ow).clamp(0.1, 8.0), (nh / oh).clamp(0.1, 8.0))
                    } else {
                        let rel_dx = (raw_w - ow).abs() / ow;
                        let rel_dy = (raw_h - oh).abs() / oh;
                        let u = if rel_dx >= rel_dy {
                            let mut nw = raw_w;
                            if effective_snap {
                                let g = project.grid_size_cm;
                                nw = ((nw / g).round() * g).max(g);
                            }
                            (nw / ow).clamp(0.1, 8.0)
                        } else {
                            let mut nh = raw_h;
                            if effective_snap {
                                let g = project.grid_size_cm;
                                nh = ((nh / g).round() * g).max(g);
                            }
                            (nh / oh).clamp(0.1, 8.0)
                        };
                        (u, u)
                    };

                    let scaled = scale_piece_xy(orig_piece, fx, fy);
                    let sb = get_piece_bounds(&scaled);
                    state.live_resize_label = Some(format!(
                        "{:.1}×{:.1} cm · {} · Release for 3D",
                        sb.width,
                        sb.height,
                        if ctrl_down {
                            "Free (Ctrl)"
                        } else {
                            "Lock Aspect"
                        }
                    ));
                    if let Some(p) = project.pieces.iter_mut().find(|p| &p.id == piece_id) {
                        *p = scaled;
                    }
                    *project = propagate_seam_lengths(project, piece_id);
                    out.project_changed = true;
                }
            }
            DragAction::MoveWeight {
                weight_id,
                orig_piece,
            } => {
                if let Some(pp) = pointer_pos {
                    let w = screen_to_world(rect, state.pan, state.zoom, pp);
                    let raw_local = Vec2::new(w.x - orig_piece.offset_x, w.y - orig_piece.offset_y);
                    let sctx = SnapCtx {
                        grid_enabled: effective_snap,
                        grid_size_cm: project.grid_size_cm,
                        center_enabled: effective_center_snap,
                        vertex_enabled: effective_vertex_snap,
                        bypass: shift_down,
                        zoom_px_per_cm: state.zoom,
                        all_pieces: &project.pieces,
                        active_piece: Some(orig_piece),
                        exclude_vertex: None,
                    };
                    let (snapped, tag) =
                        apply_snap_local(raw_local, orig_piece, &sctx, active_guides);
                    if let Some(wt) = project.weights.iter_mut().find(|wt| &wt.id == weight_id) {
                        wt.x = snapped.x;
                        wt.y = snapped.y;
                    }
                    let tag_s = tag.map(|t| format!(" · {}", t.label())).unwrap_or_default();
                    state.live_resize_label = Some(format!(
                        "Weight ({:.1}, {:.1}) cm{tag_s}",
                        snapped.x, snapped.y
                    ));
                    out.project_changed = true;
                    out.live_sim_update = true;
                }
            }
        }
        state.drag = Some(drag);
    }

    // Drag finish -> commit single history entry
    if response.drag_stopped() {
        if let Some(d) = state.drag.take() {
            let pre = state.pre_drag_project.take();
            match d {
                DragAction::Pan => {}
                DragAction::BoxSelect {
                    start_screen,
                    current_screen,
                } => {
                    let sel_rect = Rect::from_two_pos(start_screen, current_screen);
                    if sel_rect.width() > 3.0 || sel_rect.height() > 3.0 {
                        let mut picked = Vec::new();
                        for p in &project.pieces {
                            let b = get_piece_bounds(p);
                            let tl = world_to_screen(
                                rect,
                                state.pan,
                                state.zoom,
                                p.offset_x + b.min_x,
                                p.offset_y + b.max_y,
                            );
                            let br = world_to_screen(
                                rect,
                                state.pan,
                                state.zoom,
                                p.offset_x + b.max_x,
                                p.offset_y + b.min_y,
                            );
                            let prect = Rect::from_two_pos(tl, br);
                            if sel_rect.intersects(prect) {
                                picked.push(p.id.clone());
                            }
                        }
                        if !picked.is_empty() {
                            let n = picked.len();
                            selection.set_pieces(picked);
                            out.set_status(StatusMsg::info(format!("Selected {n} piece(s).")));
                        }
                    }
                }
                DragAction::BoxSelectVertices {
                    start_screen,
                    current_screen,
                    additive,
                    subtractive,
                } => {
                    let sel_rect = Rect::from_two_pos(start_screen, current_screen);
                    if sel_rect.width() > 3.0 || sel_rect.height() > 3.0 {
                        let picked = collect_vertices_in_screen_rect(
                            project, rect, state.pan, state.zoom, sel_rect,
                        );
                        if subtractive {
                            remove_vertices(&mut state.selected_vertices, &picked);
                        } else if additive {
                            add_vertices_unique(&mut state.selected_vertices, picked);
                        } else {
                            state.selected_vertices = picked;
                        }
                        let n = state.selected_vertices.len();
                        out.set_status(StatusMsg::info(format!(
                            "Selected {n} {}.",
                            if n == 1 { "vertex" } else { "vertices" }
                        )));
                    }
                }
                DragAction::MovePieces { .. } => {
                    out.history_snapshot = pre;
                    out.commit_history = true;
                }
                DragAction::MoveWeight { .. } => {
                    out.history_snapshot = pre;
                    out.commit_history = true;
                    out.live_sim_update = true;
                }
                DragAction::MoveVertex { .. }
                | DragAction::MoveHoleVertex { .. }
                | DragAction::MoveHole { .. }
                | DragAction::MoveInternalPoint { .. }
                | DragAction::MoveInternalLine { .. }
                | DragAction::ResizePiece { .. }
                | DragAction::MoveVertexGroup { .. }
                | DragAction::ScaleVertexGroup { .. }
                | DragAction::RotateVertexGroup { .. } => {
                    out.history_snapshot = pre;
                    out.commit_history = true;
                    out.rebuild_mesh = true;
                }
            }
        }
        state.live_resize_label = None;
    }

    // Single primary click handling
    if !over_hint_hud
        && response.clicked_by(egui::PointerButton::Primary)
        && let Some(pp) = pointer_pos
    {
        let world = screen_to_world(rect, state.pan, state.zoom, pp);
        match state.tool {
            EditorTool::Select => {
                // Check weight click first if directly on weight handle (E5)
                if let Some(HoveredHandle::Weight {
                    weight_id,
                    piece_id,
                    ..
                }) = &hits.handle
                {
                    selection.select_single(Some(piece_id.clone()));
                    selection.weight_id = Some(weight_id.clone());
                } else if let Some(hit_id) = find_piece_at(project, rect, state.pan, state.zoom, pp)
                {
                    if shift_down {
                        selection.toggle_piece(&hit_id);
                    } else {
                        selection.select_single(Some(hit_id));
                    }
                } else if !shift_down {
                    selection.clear();
                }
            }
            EditorTool::Vertex => {
                let double_clicked = response.double_clicked_by(egui::PointerButton::Primary);
                if let Some(handle) = find_select_handle(
                    project, selection, rect, state.pan, state.zoom, pp, false, false,
                ) && let Some(vref) = VertexRef::from_hovered_handle(&handle)
                {
                    if shift_down {
                        toggle_vertex(&mut state.selected_vertices, vref);
                    } else {
                        state.selected_vertices.clear();
                        state.selected_vertices.push(vref);
                    }
                } else if let Some(edge) = hits.edge.clone().or_else(|| {
                    find_closest_edge_hit(
                        project,
                        &cache.boundary_sides,
                        rect,
                        state.pan,
                        state.zoom,
                        pp,
                        true,
                        EDGE_HIT_RADIUS_PX,
                    )
                }) {
                    let (picked, lbl) = if double_clicked
                        && let Some(seam_idx) = find_seam_for_edge(project, &edge)
                    {
                        (
                            collect_seam_vertices(project, seam_idx),
                            format!("seam '{}'", project.seams[seam_idx].name),
                        )
                    } else {
                        (collect_edge_vertices(project, &edge), "edge".to_string())
                    };
                    if shift_down {
                        add_vertices_unique(&mut state.selected_vertices, picked);
                    } else {
                        state.selected_vertices = picked;
                    }
                    let n = state.selected_vertices.len();
                    out.set_status(StatusMsg::info(format!(
                        "Selected {n} vertices along {lbl}."
                    )));
                } else if !shift_down {
                    state.selected_vertices.clear();
                }
            }
            EditorTool::DrawInternalLine => {
                let target_pid = state
                    .drawing_internal_piece_id
                    .clone()
                    .or_else(|| find_piece_at(project, rect, state.pan, state.zoom, pp));
                if let Some(pid) = target_pid {
                    let close_clicked = state.drawing_internal_points.len() >= 3
                        && project
                            .pieces
                            .iter()
                            .find(|p| p.id == pid)
                            .is_some_and(|p| {
                                let p0 = state.drawing_internal_points[0];
                                let s0 = world_to_screen(
                                    rect,
                                    state.pan,
                                    state.zoom,
                                    p.offset_x + p0.x,
                                    p.offset_y + p0.y,
                                );
                                s0.distance(pp) <= 10.0
                            });
                    if close_clicked {
                        finish_internal_line(state, project, selection, true, edit_ctx, out);
                    } else if let Some(piece) = project.pieces.iter().find(|p| p.id == pid) {
                        let raw_local =
                            Vec2::new(world.x - piece.offset_x, world.y - piece.offset_y);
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
                        let (snapped, _) = apply_snap_local(raw_local, piece, &sctx, active_guides);
                        selection.select_single(Some(pid.clone()));
                        state.drawing_internal_piece_id = Some(pid);
                        state.drawing_internal_points.push(snapped);
                    }
                } else {
                    out.set_status(StatusMsg::info(
                        "Click inside a pattern piece to place internal sew line points.",
                    ));
                }
            }
            EditorTool::SplitEdge | EditorTool::AddCurvePoint | EditorTool::Sew => {
                if let Some(hit) = hits.edge.clone().or_else(|| {
                    find_closest_edge_hit(
                        project,
                        &cache.boundary_sides,
                        rect,
                        state.pan,
                        state.zoom,
                        pp,
                        true,
                        EDGE_HIT_RADIUS_PX,
                    )
                }) {
                    handle_edge_tool_click(
                        state,
                        project,
                        selection,
                        hit,
                        effective_center_snap,
                        edit_ctx,
                        out,
                    );
                }
            }
            EditorTool::MountWeight => {
                if let Some(pid) = find_piece_at(project, rect, state.pan, state.zoom, pp)
                    && let Some(piece) = project.pieces.iter().find(|p| p.id == pid).cloned()
                {
                    let raw_local = Vec2::new(world.x - piece.offset_x, world.y - piece.offset_y);
                    let sctx = SnapCtx {
                        grid_enabled: effective_snap,
                        grid_size_cm: project.grid_size_cm,
                        center_enabled: effective_center_snap,
                        vertex_enabled: effective_vertex_snap,
                        bypass: shift_down,
                        zoom_px_per_cm: state.zoom,
                        all_pieces: &project.pieces,
                        active_piece: Some(&piece),
                        exclude_vertex: None,
                    };
                    let (snapped, _) = apply_snap_local(raw_local, &piece, &sctx, active_guides);
                    edit_ctx.begin_edit(project);
                    let idx = project.weights.len() + 1;
                    let wid = gen_id("weight");
                    project.weights.push(MountedWeight {
                        id: wid.clone(),
                        name: format!("Weight {idx}"),
                        piece_id: piece.id.clone(),
                        x: snapped.x,
                        y: snapped.y,
                        radius_cm: 3.0,
                        mass_kg: 1.0,
                        enabled: true,
                    });
                    selection.select_single(Some(piece.id.clone()));
                    selection.weight_id = Some(wid);
                    out.project_changed = true;
                    out.commit_history = true;
                    out.live_sim_update = true;
                    out.set_status(StatusMsg::info(format!(
                        "Mounted Weight {idx} (1.0 kg) on '{}' at ({:.1}, {:.1}) cm.",
                        piece.name, snapped.x, snapped.y
                    )));
                } else {
                    out.set_status(StatusMsg::info(
                        "Click inside a pattern piece to mount a weight.",
                    ));
                }
            }
            EditorTool::ReinforcementPatch => {
                if let Some(HoveredHandle::InternalPoint {
                    piece_id, line_id, ..
                }) = &hits.handle
                    && let Some(patch_pid) = find_patch_for_host_outline(project, piece_id, line_id)
                {
                    selection.select_single(Some(patch_pid));
                    out.set_status(StatusMsg::info(
                        "Selected linked patch — drag any green outline corner to reshape, or use Vertex (2) / Split (3) / Curve (4).",
                    ));
                } else if let Some((preview, _)) = compute_active_patch_preview(
                    project,
                    &cache.boundary_sides,
                    state,
                    hits,
                    rect,
                    pp,
                    shift_down,
                    active_guides,
                ) {
                    place_reinforcement_patch(project, selection, state, &preview, edit_ctx, out);
                } else {
                    out.set_status(StatusMsg::info(
                        "Click a sewn seam edge to bridge across both pieces, or inside any piece to place a reinforcement patch.",
                    ));
                }
            }
        }
    }

    // Shift+Right-Click fast split accelerator (documented in context menu — E3)
    if !over_hint_hud
        && shift_down
        && response.clicked_by(egui::PointerButton::Secondary)
        && let Some(pp) = pointer_pos
        && let Some(hit) = find_closest_edge_hit(
            project,
            &cache.boundary_sides,
            rect,
            state.pan,
            state.zoom,
            pp,
            true,
            EDGE_HIT_RADIUS_PX,
        )
    {
        match hit {
            EdgeHit::Boundary {
                piece_id,
                side_index,
                ..
            } => {
                edit_ctx.begin_edit(project);
                selection.select_single(Some(piece_id.clone()));
                *project = split_side_with_remap(project, &piece_id, side_index, 0.5);
                out.project_changed = true;
                out.commit_history = true;
                out.rebuild_mesh = true;
                out.set_status(StatusMsg::info(format!(
                    "Split Side #{side_index} at exact midpoint (50%)."
                )));
            }
            EdgeHit::Internal {
                piece_id,
                line_id,
                segment_index,
                ..
            } => {
                edit_ctx.begin_edit(project);
                selection.select_single(Some(piece_id.clone()));
                *project = split_internal_line_with_remap(
                    project,
                    &piece_id,
                    &line_id,
                    segment_index,
                    0.5,
                );
                out.project_changed = true;
                out.commit_history = true;
                out.rebuild_mesh = true;
                out.set_status(StatusMsg::info(format!(
                    "Split Internal #{segment_index} at exact midpoint (50%)."
                )));
            }
        }
        return;
    }

    // Record right-click hit context when secondary button opens context menu (E3)
    if !over_hint_hud
        && !shift_down
        && response.clicked_by(egui::PointerButton::Secondary)
        && let Some(pp) = pointer_pos
    {
        state.context_menu_pos = Some(pp);
        state.context_menu_hits = FrameHits {
            handle: find_select_handle(
                project, selection, rect, state.pan, state.zoom, pp, false, true,
            ),
            edge: find_closest_edge_hit(
                project,
                &cache.boundary_sides,
                rect,
                state.pan,
                state.zoom,
                pp,
                true,
                EDGE_HIT_RADIUS_PX,
            ),
            piece_id: find_piece_at(project, rect, state.pan, state.zoom, pp),
        };
    }

    // Right-click context menu (replaces overloaded invisible right-click actions — E3 + B5!)
    if !shift_down {
        response.context_menu(|ui| {
            render_context_menu(ui, rect, project, selection, state, edit_ctx, out);
        });
    }
}

fn handle_edge_tool_click(
    state: &mut PatternEditorState,
    project: &mut InflatableProject,
    selection: &mut Selection,
    hit: EdgeHit,
    effective_center_snap: bool,
    edit_ctx: &mut EditCtx,
    out: &mut UiOutcome,
) {
    match (state.tool, hit) {
        (
            EditorTool::SplitEdge,
            EdgeHit::Boundary {
                piece_id,
                side_index,
                frac,
                side_length_cm,
                ..
            },
        ) => {
            let eff_frac = if effective_center_snap
                && ((frac - 0.5).abs() * side_length_cm) * (state.zoom as f64)
                    <= SNAP_RADIUS_PX as f64
            {
                0.5
            } else {
                frac
            };
            edit_ctx.begin_edit(project);
            selection.select_single(Some(piece_id.clone()));
            *project = split_side_with_remap(project, &piece_id, side_index, eff_frac);
            out.project_changed = true;
            out.commit_history = true;
            out.rebuild_mesh = true;
            out.set_status(StatusMsg::info(if (eff_frac - 0.5).abs() < 1e-6 {
                "Split edge at exact midpoint (50%) & remapped seams."
            } else {
                "Split edge & remapped seams."
            }));
        }
        (
            EditorTool::SplitEdge,
            EdgeHit::Internal {
                piece_id,
                line_id,
                segment_index,
                frac,
                line_length_cm,
                ..
            },
        ) => {
            let eff_frac = if effective_center_snap
                && ((frac - 0.5).abs() * line_length_cm) * (state.zoom as f64)
                    <= SNAP_RADIUS_PX as f64
            {
                0.5
            } else {
                frac
            };
            edit_ctx.begin_edit(project);
            selection.select_single(Some(piece_id.clone()));
            *project = split_internal_line_with_remap(
                project,
                &piece_id,
                &line_id,
                segment_index,
                eff_frac,
            );
            out.project_changed = true;
            out.commit_history = true;
            out.rebuild_mesh = true;
            out.set_status(StatusMsg::info(if (eff_frac - 0.5).abs() < 1e-6 {
                "Split internal seam at midpoint (50%) & remapped seams."
            } else {
                "Split internal seam & remapped seams."
            }));
        }
        (
            EditorTool::AddCurvePoint,
            EdgeHit::Boundary {
                piece_id,
                side_index,
                frac,
                side_length_cm,
                ..
            },
        ) => {
            let eff_frac = if effective_center_snap
                && ((frac - 0.5).abs() * side_length_cm) * (state.zoom as f64)
                    <= SNAP_RADIUS_PX as f64
            {
                0.5
            } else {
                frac
            };
            edit_ctx.begin_edit(project);
            selection.select_single(Some(piece_id.clone()));
            *project = add_curve_point_on_side(project, &piece_id, side_index, eff_frac);
            out.project_changed = true;
            out.commit_history = true;
            out.rebuild_mesh = true;
            out.set_status(StatusMsg::info(if (eff_frac - 0.5).abs() < 1e-6 {
                "Added curve control point at midpoint (50%)."
            } else {
                "Added curve control point (segment kept intact)."
            }));
        }
        (
            EditorTool::AddCurvePoint,
            EdgeHit::Internal {
                piece_id,
                line_id,
                segment_index,
                frac,
                line_length_cm,
                ..
            },
        ) => {
            let eff_frac = if effective_center_snap
                && ((frac - 0.5).abs() * line_length_cm) * (state.zoom as f64)
                    <= SNAP_RADIUS_PX as f64
            {
                0.5
            } else {
                frac
            };
            edit_ctx.begin_edit(project);
            selection.select_single(Some(piece_id.clone()));
            *project = add_curve_point_on_internal_segment(
                project,
                &piece_id,
                &line_id,
                segment_index,
                eff_frac,
            );
            out.project_changed = true;
            out.commit_history = true;
            out.rebuild_mesh = true;
            out.set_status(StatusMsg::info(
                "Added curve control point on internal seam.",
            ));
        }
        (
            EditorTool::Sew,
            EdgeHit::Boundary {
                piece_id,
                side_index,
                ..
            },
        ) => {
            selection.select_single(Some(piece_id.clone()));
            let already = state.pending_sew_members.iter().position(|m| {
                m.piece_id == piece_id
                    && m.kind == SeamMemberKind::Boundary
                    && m.side_index == Some(side_index)
            });
            if let Some(idx) = already {
                state.pending_sew_members.remove(idx);
            } else {
                state.pending_sew_members.push(SeamMember {
                    piece_id,
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(side_index),
                    internal_line_id: None,
                    reverse: !state.pending_sew_members.is_empty(),
                });
            }
        }
        (
            EditorTool::Sew,
            EdgeHit::Internal {
                piece_id,
                line_id,
                segment_index,
                ..
            },
        ) => {
            selection.select_single(Some(piece_id.clone()));
            let already = state.pending_sew_members.iter().position(|m| {
                m.piece_id == piece_id
                    && m.kind == SeamMemberKind::Internal
                    && m.internal_line_id.as_deref() == Some(line_id.as_str())
                    && m.side_index.unwrap_or(0) == segment_index
            });
            if let Some(idx) = already {
                state.pending_sew_members.remove(idx);
            } else {
                let multi_seg = project
                    .pieces
                    .iter()
                    .find(|p| p.id == piece_id)
                    .and_then(|p| p.internal_lines.iter().find(|l| l.id == line_id))
                    .is_some_and(|l| get_internal_line_segments(l).len() > 1);
                state.pending_sew_members.push(SeamMember {
                    piece_id,
                    kind: SeamMemberKind::Internal,
                    side_index: if multi_seg || segment_index > 0 {
                        Some(segment_index)
                    } else {
                        None
                    },
                    internal_line_id: Some(line_id),
                    reverse: !state.pending_sew_members.is_empty(),
                });
            }
        }
        _ => {}
    }
}

fn render_context_menu(
    ui: &mut egui::Ui,
    rect: Rect,
    project: &mut InflatableProject,
    selection: &mut Selection,
    state: &mut PatternEditorState,
    edit_ctx: &mut EditCtx,
    out: &mut UiOutcome,
) {
    // 1. In-progress internal line menu
    if state.tool == EditorTool::DrawInternalLine && !state.drawing_internal_points.is_empty() {
        let npts = state.drawing_internal_points.len();
        if ui
            .add_enabled(npts >= 2, egui::Button::new("Finish Sew Line (Enter)"))
            .clicked()
        {
            finish_internal_line(state, project, selection, false, edit_ctx, out);
            ui.close();
        }
        if npts >= 3 && ui.button("Close as Polygon").clicked() {
            finish_internal_line(state, project, selection, true, edit_ctx, out);
            ui.close();
        }
        if ui.button("Cancel Line (Esc)").clicked() {
            state.drawing_internal_piece_id = None;
            state.drawing_internal_points.clear();
            ui.close();
        }
        return;
    }

    // 2. Queued sew menu
    if state.tool == EditorTool::Sew && !state.pending_sew_members.is_empty() {
        let n = state.pending_sew_members.len();
        if ui
            .add_enabled(
                n >= 2,
                egui::Button::new(format!("Create {n}-Way Seam (Enter)")),
            )
            .clicked()
        {
            commit_pending_seam(state, project, edit_ctx, out);
            ui.close();
        }
        if let Some(last) = state.pending_sew_members.last_mut()
            && ui.button("Flip Last Direction (F)").clicked()
        {
            last.reverse = !last.reverse;
            ui.close();
        }
        if ui.button("Clear Queue (Esc)").clicked() {
            state.pending_sew_members.clear();
            ui.close();
        }
        return;
    }

    let ctx_hits = state.context_menu_hits.clone();
    let mut any_item = false;

    // 3. Vertex Mode group selection items (when multiple vertices are selected)
    if state.tool == EditorTool::Vertex && !state.selected_vertices.is_empty() {
        let nv = state.selected_vertices.len();
        any_item = true;
        if ui
            .button(format!("Convert {nv} Selected to Corner Anchor"))
            .clicked()
        {
            edit_ctx.begin_edit(project);
            let (chg, _) = set_selected_vertices_anchor(project, &state.selected_vertices, true);
            if chg > 0 {
                out.project_changed = true;
                out.commit_history = true;
                out.rebuild_mesh = true;
            }
            ui.close();
        }
        if ui
            .button(format!("Convert {nv} Selected to Curve Point"))
            .clicked()
        {
            edit_ctx.begin_edit(project);
            let (chg, _) = set_selected_vertices_anchor(project, &state.selected_vertices, false);
            if chg > 0 {
                out.project_changed = true;
                out.commit_history = true;
                out.rebuild_mesh = true;
            }
            ui.close();
        }
        if ui
            .button(format!("Delete {nv} Selected Vertices (Del)"))
            .clicked()
        {
            edit_ctx.begin_edit(project);
            let (del, _) = delete_selected_vertices(project, &mut state.selected_vertices);
            if del > 0 {
                out.project_changed = true;
                out.commit_history = true;
                out.rebuild_mesh = true;
            }
            ui.close();
        }
        if ui.button("Clear Vertex Selection").clicked() {
            state.selected_vertices.clear();
            ui.close();
        }
        ui.separator();
    }

    // 3b. Vertex / Weight handle items
    if let Some(handle) = &ctx_hits.handle {
        any_item = true;
        match handle {
            HoveredHandle::OuterVertex {
                piece_id,
                vertex_idx,
                ..
            } => {
                let is_anchor = project
                    .pieces
                    .iter()
                    .find(|p| &p.id == piece_id)
                    .and_then(|p| p.vertices.get(*vertex_idx))
                    .is_some_and(|v| v.is_anchor);
                let toggle_lbl = if is_anchor {
                    "Convert to Curve Point"
                } else {
                    "Convert to Corner Anchor"
                };
                if ui.button(toggle_lbl).clicked() {
                    toggle_vertex_anchor(project, piece_id, *vertex_idx, edit_ctx, out);
                    ui.close();
                }
                if ui.button("Delete Vertex (Del)").clicked() {
                    delete_handle(project, handle, edit_ctx, out);
                    ui.close();
                }
            }
            HoveredHandle::HoleVertex { .. } | HoveredHandle::InternalPoint { .. } => {
                if ui.button("Delete Point (Del)").clicked() {
                    delete_handle(project, handle, edit_ctx, out);
                    ui.close();
                }
            }
            HoveredHandle::Weight { .. } => {
                if ui.button("Remove Weight (Del)").clicked() {
                    delete_handle(project, handle, edit_ctx, out);
                    ui.close();
                }
            }
            HoveredHandle::ResizeCorner { .. } => {}
        }
    }

    // 4. Edge items
    if let Some(edge) = &ctx_hits.edge {
        if any_item {
            ui.separator();
        }
        any_item = true;
        if ui.button("Select Edge Vertices (Vertex Mode)").clicked() {
            state.tool = EditorTool::Vertex;
            state.selected_vertices = collect_edge_vertices(project, edge);
            let n = state.selected_vertices.len();
            out.set_status(StatusMsg::info(format!(
                "Selected {n} vertices along edge in Vertex Mode."
            )));
            ui.close();
        }
        if let Some(seam_idx) = find_seam_for_edge(project, edge) {
            let sname = project.seams[seam_idx].name.clone();
            if ui
                .button(format!("Select All Seam Vertices ({sname})"))
                .clicked()
            {
                state.tool = EditorTool::Vertex;
                state.selected_vertices = collect_seam_vertices(project, seam_idx);
                let n = state.selected_vertices.len();
                out.set_status(StatusMsg::info(format!(
                    "Selected {n} vertices across seam '{sname}'."
                )));
                ui.close();
            }
        }
        match edge {
            EdgeHit::Boundary {
                piece_id,
                side_index,
                frac,
                ..
            } => {
                if ui.button("Split at Midpoint (Shift+Right-Click)").clicked() {
                    edit_ctx.begin_edit(project);
                    selection.select_single(Some(piece_id.clone()));
                    *project = split_side_with_remap(project, piece_id, *side_index, 0.5);
                    out.project_changed = true;
                    out.commit_history = true;
                    out.rebuild_mesh = true;
                    out.set_status(StatusMsg::info(format!(
                        "Split Side #{side_index} at exact midpoint (50%)."
                    )));
                    ui.close();
                }
                if ui.button("Split Here").clicked() {
                    edit_ctx.begin_edit(project);
                    selection.select_single(Some(piece_id.clone()));
                    *project = split_side_with_remap(project, piece_id, *side_index, *frac);
                    out.project_changed = true;
                    out.commit_history = true;
                    out.rebuild_mesh = true;
                    out.set_status(StatusMsg::info(format!("Split Side #{side_index}.")));
                    ui.close();
                }
                if ui
                    .add_enabled(
                        project.show_seam_allowance,
                        egui::Button::new("Toggle Seam Allowance on Edge"),
                    )
                    .on_disabled_hover_text(
                        "Enable 'Cut allowance' in the toolbar to edit per-edge allowance",
                    )
                    .clicked()
                {
                    toggle_side_allowance(project, piece_id, *side_index, edit_ctx, out);
                    ui.close();
                }
                if ui.button("Start Seam from This Edge").clicked() {
                    state.tool = EditorTool::Sew;
                    state.pending_sew_members.clear();
                    state.pending_sew_members.push(SeamMember {
                        piece_id: piece_id.clone(),
                        kind: SeamMemberKind::Boundary,
                        side_index: Some(*side_index),
                        internal_line_id: None,
                        reverse: false,
                    });
                    out.set_status(StatusMsg::info(
                        "Started seam from edge — click a second edge to sew.",
                    ));
                    ui.close();
                }
                if find_seam_bridge_partner(project, piece_id, *side_index).is_some()
                    && ui.button("Bridge Seam with Reinforcement Patch").clicked()
                {
                    if let Some(prev) = compute_seam_bridge_preview(
                        project,
                        piece_id,
                        *side_index,
                        *frac,
                        &state.patch_spec,
                    ) {
                        place_reinforcement_patch(project, selection, state, &prev, edit_ctx, out);
                    }
                    ui.close();
                }
                // Quick seam construction toggle if this edge belongs to an existing seam
                if let Some(seam_idx) = project.seams.iter().position(|s| {
                    s.members.iter().any(|m| {
                        m.piece_id == *piece_id
                            && m.kind == SeamMemberKind::Boundary
                            && m.side_index == Some(*side_index)
                    })
                }) {
                    let sname = project.seams[seam_idx].name.clone();
                    let cur_c = project.seams[seam_idx].construction;
                    let join_check =
                        crate::model::fabrication::check_seam_joinability(project, seam_idx);
                    ui.separator();
                    ui.menu_button(format!("Seam Construction ({sname})"), |ui| {
                        for (opt, label) in [
                            (SeamConstruction::Auto, "Auto (Reversed on tube self-seams)"),
                            (
                                SeamConstruction::TopStitched,
                                "Top-Stitched / Flat-Felled [TS]",
                            ),
                            (
                                SeamConstruction::Reversed,
                                "Reversed / Inside-Out — No Top-Stitch [REV]",
                            ),
                        ] {
                            if ui.selectable_label(cur_c == opt, label).clicked() {
                                edit_ctx.begin_edit(project);
                                project.seams[seam_idx].construction = opt;
                                out.project_changed = true;
                                out.commit_history = true;
                                out.rebuild_mesh = true;
                                out.set_status(StatusMsg::info(format!(
                                    "Set '{sname}' to {}.",
                                    opt.short_label()
                                )));
                                ui.close();
                            }
                        }
                        let can_join = join_check.is_ok();
                        let join_btn = ui.add_enabled(
                            can_join,
                            egui::Button::selectable(
                                cur_c == SeamConstruction::JoinedFold,
                                "Joined / Continuous Fold (Merge on Print) [FOLD]",
                            ),
                        );
                        let join_btn = match &join_check {
                            Ok(_) => join_btn.on_hover_text(
                                "Merge these two pieces into one continuous cut pattern on SVG/DXF export and treat as continuous cloth in simulation.",
                            ),
                            Err(why) => join_btn.on_disabled_hover_text(why),
                        };
                        if join_btn.clicked() {
                            edit_ctx.begin_edit(project);
                            project.seams[seam_idx].construction = SeamConstruction::JoinedFold;
                            out.project_changed = true;
                            out.commit_history = true;
                            out.rebuild_mesh = true;
                            out.set_status(StatusMsg::info(format!(
                                "Marked '{sname}' as Joined / Continuous Fold for print & strength."
                            )));
                            ui.close();
                        }
                    });

                    let cur_sym = project.seams[seam_idx].symmetry;
                    let clicked_member_idx = project.seams[seam_idx]
                        .members
                        .iter()
                        .position(|m| {
                            m.piece_id == *piece_id
                                && m.kind == SeamMemberKind::Boundary
                                && m.side_index == Some(*side_index)
                        })
                        .unwrap_or(0);
                    ui.menu_button(format!("Seam Symmetry ({sname})"), |ui| {
                        for (opt, label) in [
                            (SeamSymmetryMode::Off, "Off"),
                            (
                                SeamSymmetryMode::MirrorOutward,
                                "Mirror (Outward) — mirror bulge on partner",
                            ),
                            (
                                SeamSymmetryMode::NestedOpposite,
                                "Nested (Opposite) — convex fits concave",
                            ),
                        ] {
                            if ui.selectable_label(cur_sym == opt, label).clicked() {
                                edit_ctx.begin_edit(project);
                                project.seams[seam_idx].symmetry = opt;
                                if !opt.is_off() {
                                    let modified = sync_seam_member_shape(
                                        project,
                                        seam_idx,
                                        clicked_member_idx,
                                        SeamEndpointAnchor::CenterMidpoint,
                                    );
                                    for mpid in modified {
                                        *project = propagate_symmetry(project, &mpid);
                                    }
                                }
                                out.project_changed = true;
                                out.commit_history = true;
                                out.rebuild_mesh = true;
                                out.set_status(StatusMsg::info(format!(
                                    "Seam symmetry for '{sname}': {}.",
                                    opt.short_label()
                                )));
                                ui.close();
                            }
                        }
                    });
                }
            }
            EdgeHit::Internal {
                piece_id,
                line_id,
                segment_index,
                frac,
                ..
            } => {
                if ui
                    .button("Split Internal Line at Midpoint (Shift+Right-Click)")
                    .clicked()
                {
                    edit_ctx.begin_edit(project);
                    selection.select_single(Some(piece_id.clone()));
                    *project = split_internal_line_with_remap(
                        project,
                        piece_id,
                        line_id,
                        *segment_index,
                        0.5,
                    );
                    out.project_changed = true;
                    out.commit_history = true;
                    out.rebuild_mesh = true;
                    out.set_status(StatusMsg::info("Split internal line at midpoint."));
                    ui.close();
                }
                if ui.button("Split Internal Line Here").clicked() {
                    edit_ctx.begin_edit(project);
                    selection.select_single(Some(piece_id.clone()));
                    *project = split_internal_line_with_remap(
                        project,
                        piece_id,
                        line_id,
                        *segment_index,
                        *frac,
                    );
                    out.project_changed = true;
                    out.commit_history = true;
                    out.rebuild_mesh = true;
                    ui.close();
                }
                if ui.button("Start Seam from Internal Line").clicked() {
                    state.tool = EditorTool::Sew;
                    state.pending_sew_members.clear();
                    state.pending_sew_members.push(SeamMember {
                        piece_id: piece_id.clone(),
                        kind: SeamMemberKind::Internal,
                        side_index: Some(*segment_index),
                        internal_line_id: Some(line_id.clone()),
                        reverse: false,
                    });
                    ui.close();
                }
                if let Some(seam_idx) = project.seams.iter().position(|s| {
                    s.members.iter().any(|m| {
                        m.piece_id == *piece_id
                            && m.kind == SeamMemberKind::Internal
                            && m.internal_line_id.as_deref() == Some(line_id.as_str())
                            && m.side_index.unwrap_or(0) == *segment_index
                    })
                }) {
                    let sname = project.seams[seam_idx].name.clone();
                    let cur_sym = project.seams[seam_idx].symmetry;
                    let clicked_member_idx = project.seams[seam_idx]
                        .members
                        .iter()
                        .position(|m| {
                            m.piece_id == *piece_id
                                && m.kind == SeamMemberKind::Internal
                                && m.internal_line_id.as_deref() == Some(line_id.as_str())
                                && m.side_index.unwrap_or(0) == *segment_index
                        })
                        .unwrap_or(0);
                    ui.separator();
                    ui.menu_button(format!("Seam Symmetry ({sname})"), |ui| {
                        for (opt, label) in [
                            (SeamSymmetryMode::Off, "Off"),
                            (SeamSymmetryMode::MirrorOutward, "Mirror (Outward)"),
                            (SeamSymmetryMode::NestedOpposite, "Nested (Opposite)"),
                        ] {
                            if ui.selectable_label(cur_sym == opt, label).clicked() {
                                edit_ctx.begin_edit(project);
                                project.seams[seam_idx].symmetry = opt;
                                if !opt.is_off() {
                                    let modified = sync_seam_member_shape(
                                        project,
                                        seam_idx,
                                        clicked_member_idx,
                                        SeamEndpointAnchor::CenterMidpoint,
                                    );
                                    for mpid in modified {
                                        *project = propagate_symmetry(project, &mpid);
                                    }
                                }
                                out.project_changed = true;
                                out.commit_history = true;
                                out.rebuild_mesh = true;
                                out.set_status(StatusMsg::info(format!(
                                    "Seam symmetry for '{sname}': {}.",
                                    opt.short_label()
                                )));
                                ui.close();
                            }
                        }
                    });
                }
            }
        }
    }

    // 5. Piece items
    if let Some(pid) = &ctx_hits.piece_id {
        if any_item {
            ui.separator();
        }
        any_item = true;
        if let Some(menu_pos) = state.context_menu_pos
            && let Some(piece) = project.pieces.iter().find(|p| &p.id == pid).cloned()
            && !(piece.chamber_in.is_none() && piece.chamber_out.is_none())
            && ui.button("Place Reinforcement Patch Here").clicked()
        {
            let w = screen_to_world(rect, state.pan, state.zoom, menu_pos);
            let local = Vec2::new(w.x - piece.offset_x, w.y - piece.offset_y);
            if let Some(prev) = crate::model::patch::compute_interior_patch_preview(
                project,
                pid,
                local,
                &state.patch_spec,
            ) {
                place_reinforcement_patch(project, selection, state, &prev, edit_ctx, out);
            }
            ui.close();
        }
        if ui.button("Duplicate Piece").clicked() {
            duplicate_piece(project, selection, pid, false, edit_ctx, out);
            ui.close();
        }
        if ui.button("Create Mirror Copy").clicked() {
            duplicate_piece(project, selection, pid, true, edit_ctx, out);
            ui.close();
        }
        if ui.button("Fit View to Piece").clicked() {
            state.fit_piece(project, pid, rect);
            ui.close();
        }
        if ui.button("Delete Piece (Del)").clicked() {
            if !selection.is_selected(pid) {
                selection.select_single(Some(pid.clone()));
            }
            delete_selected_pieces(project, selection, edit_ctx, out);
            ui.close();
        }
    }

    if !any_item && ui.button("Fit All Pieces (Home)").clicked() {
        state.fitted_once = false;
        ui.close();
    }
}
