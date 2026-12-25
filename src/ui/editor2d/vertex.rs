use std::collections::{HashMap, HashSet};

use eframe::egui::{Pos2, Rect, Vec2 as EguiVec2};

use crate::model::geometry::{
    find_self_symmetry_partners, get_boundary_sides, get_internal_line_segments,
    propagate_seam_lengths, propagate_seam_symmetry_for_piece, propagate_symmetry,
    remove_hole_vertex_with_remap, remove_point_from_internal_line, remove_vertex_with_remap,
    toggle_internal_line_point_anchor,
};
use crate::model::patch::is_derived_patch_stitch_line;
use crate::model::types::{InflatableProject, ParametricMeta, PatternPiece, SeamMemberKind, Vec2};
use crate::ui::editor2d::canvas::world_to_screen;
use crate::ui::editor2d::hit_test::{EdgeHit, HoveredHandle};

pub const VERTEX_GIZMO_HIT_RADIUS_PX: f32 = 11.0;
pub const VERTEX_GIZMO_PAD_PX: f32 = 14.0;
pub const VERTEX_ROTATE_STEM_PX: f32 = 24.0;

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum VertexRef {
    Outer {
        piece_id: String,
        vertex_idx: usize,
    },
    Hole {
        piece_id: String,
        hole_id: String,
        vertex_idx: usize,
    },
    Internal {
        piece_id: String,
        line_id: String,
        pt_idx: usize,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VertexGizmoHit {
    ScaleCorner(usize),
    RotateKnob,
}

#[derive(Debug, Clone, Copy)]
pub struct VertexGroupBounds {
    pub min_x: f64,
    pub max_x: f64,
    pub min_y: f64,
    pub max_y: f64,
    pub centroid: Vec2,
}

impl VertexRef {
    pub fn piece_id(&self) -> &str {
        match self {
            VertexRef::Outer { piece_id, .. }
            | VertexRef::Hole { piece_id, .. }
            | VertexRef::Internal { piece_id, .. } => piece_id,
        }
    }

    pub fn from_hovered_handle(h: &HoveredHandle) -> Option<Self> {
        match h {
            HoveredHandle::OuterVertex {
                piece_id,
                vertex_idx,
                ..
            } => Some(VertexRef::Outer {
                piece_id: piece_id.clone(),
                vertex_idx: *vertex_idx,
            }),
            HoveredHandle::HoleVertex {
                piece_id,
                hole_id,
                vertex_idx,
                ..
            } => Some(VertexRef::Hole {
                piece_id: piece_id.clone(),
                hole_id: hole_id.clone(),
                vertex_idx: *vertex_idx,
            }),
            HoveredHandle::InternalPoint {
                piece_id,
                line_id,
                pt_idx,
                ..
            } => Some(VertexRef::Internal {
                piece_id: piece_id.clone(),
                line_id: line_id.clone(),
                pt_idx: *pt_idx,
            }),
            HoveredHandle::ResizeCorner { .. } | HoveredHandle::Weight { .. } => None,
        }
    }

    pub fn is_valid(&self, project: &InflatableProject) -> bool {
        let Some(piece) = project.pieces.iter().find(|p| p.id == self.piece_id()) else {
            return false;
        };
        match self {
            VertexRef::Outer { vertex_idx, .. } => *vertex_idx < piece.vertices.len(),
            VertexRef::Hole {
                hole_id,
                vertex_idx,
                ..
            } => piece
                .holes
                .as_ref()
                .and_then(|hs| hs.iter().find(|h| &h.id == hole_id))
                .is_some_and(|h| *vertex_idx < h.vertices.len()),
            VertexRef::Internal {
                line_id, pt_idx, ..
            } => {
                !is_derived_patch_stitch_line(project, &piece.id, line_id)
                    && piece
                        .internal_lines
                        .iter()
                        .find(|l| &l.id == line_id)
                        .is_some_and(|l| *pt_idx < l.points.len())
            }
        }
    }

    pub fn local_pos(&self, project: &InflatableProject) -> Option<Vec2> {
        let piece = project.pieces.iter().find(|p| p.id == self.piece_id())?;
        self.local_pos_in_piece(piece)
    }

    pub fn local_pos_in_piece(&self, piece: &PatternPiece) -> Option<Vec2> {
        match self {
            VertexRef::Outer { vertex_idx, .. } => {
                piece.vertices.get(*vertex_idx).map(|v| Vec2::new(v.x, v.y))
            }
            VertexRef::Hole {
                hole_id,
                vertex_idx,
                ..
            } => piece
                .holes
                .as_ref()?
                .iter()
                .find(|h| &h.id == hole_id)?
                .vertices
                .get(*vertex_idx)
                .map(|v| Vec2::new(v.x, v.y)),
            VertexRef::Internal {
                line_id, pt_idx, ..
            } => piece
                .internal_lines
                .iter()
                .find(|l| &l.id == line_id)?
                .points
                .get(*pt_idx)
                .copied(),
        }
    }

    pub fn world_pos(&self, project: &InflatableProject) -> Option<Vec2> {
        let piece = project.pieces.iter().find(|p| p.id == self.piece_id())?;
        let local = self.local_pos_in_piece(piece)?;
        Some(Vec2::new(
            piece.offset_x + local.x,
            piece.offset_y + local.y,
        ))
    }
}

pub fn prune_vertex_selection(selected: &mut Vec<VertexRef>, project: &InflatableProject) {
    selected.retain(|v| v.is_valid(project));
}

pub fn toggle_vertex(selected: &mut Vec<VertexRef>, v: VertexRef) {
    if let Some(pos) = selected.iter().position(|x| x == &v) {
        selected.remove(pos);
    } else {
        selected.push(v);
    }
}

pub fn add_vertices_unique(
    selected: &mut Vec<VertexRef>,
    incoming: impl IntoIterator<Item = VertexRef>,
) {
    for v in incoming {
        if !selected.contains(&v) {
            selected.push(v);
        }
    }
}

pub fn remove_vertices(selected: &mut Vec<VertexRef>, to_remove: &[VertexRef]) {
    selected.retain(|v| !to_remove.contains(v));
}

/// Collect all outer, hole, and non-derived internal vertices across ALL visible pieces
/// whose screen position lies inside `screen_box`.
pub fn collect_vertices_in_screen_rect(
    project: &InflatableProject,
    canvas_rect: Rect,
    pan: EguiVec2,
    zoom: f32,
    screen_box: Rect,
) -> Vec<VertexRef> {
    let mut out = Vec::new();
    for piece in &project.pieces {
        for (vi, v) in piece.vertices.iter().enumerate() {
            let sp = world_to_screen(
                canvas_rect,
                pan,
                zoom,
                piece.offset_x + v.x,
                piece.offset_y + v.y,
            );
            if screen_box.contains(sp) {
                out.push(VertexRef::Outer {
                    piece_id: piece.id.clone(),
                    vertex_idx: vi,
                });
            }
        }
        if let Some(holes) = &piece.holes {
            for hole in holes {
                for (vi, v) in hole.vertices.iter().enumerate() {
                    let sp = world_to_screen(
                        canvas_rect,
                        pan,
                        zoom,
                        piece.offset_x + v.x,
                        piece.offset_y + v.y,
                    );
                    if screen_box.contains(sp) {
                        out.push(VertexRef::Hole {
                            piece_id: piece.id.clone(),
                            hole_id: hole.id.clone(),
                            vertex_idx: vi,
                        });
                    }
                }
            }
        }
        for iline in &piece.internal_lines {
            if is_derived_patch_stitch_line(project, &piece.id, &iline.id) {
                continue;
            }
            for (pi, pt) in iline.points.iter().enumerate() {
                let sp = world_to_screen(
                    canvas_rect,
                    pan,
                    zoom,
                    piece.offset_x + pt.x,
                    piece.offset_y + pt.y,
                );
                if screen_box.contains(sp) {
                    out.push(VertexRef::Internal {
                        piece_id: piece.id.clone(),
                        line_id: iline.id.clone(),
                        pt_idx: pi,
                    });
                }
            }
        }
    }
    out
}

/// Collect all vertices belonging to the clicked boundary side or internal sew segment.
pub fn collect_edge_vertices(project: &InflatableProject, edge: &EdgeHit) -> Vec<VertexRef> {
    let mut out = Vec::new();
    match edge {
        EdgeHit::Boundary {
            piece_id,
            side_index,
            ..
        } => {
            if let Some(piece) = project.pieces.iter().find(|p| &p.id == piece_id) {
                let sides = get_boundary_sides(piece);
                if let Some(side) = sides.into_iter().find(|s| s.side_index == *side_index) {
                    for vi in side.vertex_indices {
                        let vref = if let Some(hid) = &side.hole_id {
                            VertexRef::Hole {
                                piece_id: piece_id.clone(),
                                hole_id: hid.clone(),
                                vertex_idx: vi,
                            }
                        } else {
                            VertexRef::Outer {
                                piece_id: piece_id.clone(),
                                vertex_idx: vi,
                            }
                        };
                        if !out.contains(&vref) {
                            out.push(vref);
                        }
                    }
                }
            }
        }
        EdgeHit::Internal {
            piece_id,
            line_id,
            segment_index,
            ..
        } => {
            if !is_derived_patch_stitch_line(project, piece_id, line_id)
                && let Some(piece) = project.pieces.iter().find(|p| &p.id == piece_id)
                && let Some(iline) = piece.internal_lines.iter().find(|l| &l.id == line_id)
            {
                let segs = get_internal_line_segments(iline);
                if let Some(seg) = segs.into_iter().find(|s| s.segment_index == *segment_index) {
                    for pi in seg.point_indices {
                        let vref = VertexRef::Internal {
                            piece_id: piece_id.clone(),
                            line_id: line_id.clone(),
                            pt_idx: pi,
                        };
                        if !out.contains(&vref) {
                            out.push(vref);
                        }
                    }
                }
            }
        }
    }
    out
}

/// Find the seam index (if any) containing the given `EdgeHit`.
pub fn find_seam_for_edge(project: &InflatableProject, edge: &EdgeHit) -> Option<usize> {
    match edge {
        EdgeHit::Boundary {
            piece_id,
            side_index,
            ..
        } => project.seams.iter().position(|s| {
            s.members.iter().any(|m| {
                m.piece_id == *piece_id
                    && m.kind == SeamMemberKind::Boundary
                    && m.side_index == Some(*side_index)
            })
        }),
        EdgeHit::Internal {
            piece_id,
            line_id,
            segment_index,
            ..
        } => project.seams.iter().position(|s| {
            s.members.iter().any(|m| {
                m.piece_id == *piece_id
                    && m.kind == SeamMemberKind::Internal
                    && m.internal_line_id.as_deref() == Some(line_id.as_str())
                    && m.side_index.unwrap_or(0) == *segment_index
            })
        }),
    }
}

/// Collect all vertices across every member of `project.seams[seam_idx]`.
pub fn collect_seam_vertices(project: &InflatableProject, seam_idx: usize) -> Vec<VertexRef> {
    let Some(seam) = project.seams.get(seam_idx) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for m in &seam.members {
        let Some(piece) = project.pieces.iter().find(|p| p.id == m.piece_id) else {
            continue;
        };
        match m.kind {
            SeamMemberKind::Boundary => {
                let sidx = m.side_index.unwrap_or(0);
                let sides = get_boundary_sides(piece);
                if let Some(side) = sides.into_iter().find(|s| s.side_index == sidx) {
                    for vi in side.vertex_indices {
                        let vref = if let Some(hid) = &side.hole_id {
                            VertexRef::Hole {
                                piece_id: m.piece_id.clone(),
                                hole_id: hid.clone(),
                                vertex_idx: vi,
                            }
                        } else {
                            VertexRef::Outer {
                                piece_id: m.piece_id.clone(),
                                vertex_idx: vi,
                            }
                        };
                        if !out.contains(&vref) {
                            out.push(vref);
                        }
                    }
                }
            }
            SeamMemberKind::Internal => {
                if let Some(lid) = &m.internal_line_id
                    && !is_derived_patch_stitch_line(project, &m.piece_id, lid)
                    && let Some(iline) = piece.internal_lines.iter().find(|l| &l.id == lid)
                {
                    let segs = get_internal_line_segments(iline);
                    let sidx = m.side_index.unwrap_or(0);
                    if let Some(seg) = segs.into_iter().find(|s| s.segment_index == sidx) {
                        for pi in seg.point_indices {
                            let vref = VertexRef::Internal {
                                piece_id: m.piece_id.clone(),
                                line_id: lid.clone(),
                                pt_idx: pi,
                            };
                            if !out.contains(&vref) {
                                out.push(vref);
                            }
                        }
                    }
                }
            }
        }
    }
    out
}

pub fn vertex_group_bounds(
    project: &InflatableProject,
    selected: &[VertexRef],
) -> Option<VertexGroupBounds> {
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    let mut sum_x = 0.0;
    let mut sum_y = 0.0;
    let mut count = 0usize;

    for v in selected {
        if let Some(w) = v.world_pos(project) {
            min_x = min_x.min(w.x);
            max_x = max_x.max(w.x);
            min_y = min_y.min(w.y);
            max_y = max_y.max(w.y);
            sum_x += w.x;
            sum_y += w.y;
            count += 1;
        }
    }
    if count == 0 {
        return None;
    }
    Some(VertexGroupBounds {
        min_x,
        max_x,
        min_y,
        max_y,
        centroid: Vec2::new(sum_x / count as f64, sum_y / count as f64),
    })
}

/// Screen positions of the 4 corner scale handles (BL, BR, TR, TL) and the top rotation knob.
pub fn vertex_group_gizmo_handles(
    canvas_rect: Rect,
    pan: EguiVec2,
    zoom: f32,
    b: &VertexGroupBounds,
) -> ([Pos2; 4], Pos2, Rect) {
    let tl = world_to_screen(canvas_rect, pan, zoom, b.min_x, b.max_y);
    let br = world_to_screen(canvas_rect, pan, zoom, b.max_x, b.min_y);
    let box_rect = Rect::from_min_max(
        Pos2::new(
            tl.x.min(br.x) - VERTEX_GIZMO_PAD_PX,
            tl.y.min(br.y) - VERTEX_GIZMO_PAD_PX,
        ),
        Pos2::new(
            tl.x.max(br.x) + VERTEX_GIZMO_PAD_PX,
            tl.y.max(br.y) + VERTEX_GIZMO_PAD_PX,
        ),
    );
    let corners = [
        Pos2::new(box_rect.min.x, box_rect.max.y), // 0 = BL
        Pos2::new(box_rect.max.x, box_rect.max.y), // 1 = BR
        Pos2::new(box_rect.max.x, box_rect.min.y), // 2 = TR
        Pos2::new(box_rect.min.x, box_rect.min.y), // 3 = TL
    ];
    let rot_knob = Pos2::new(box_rect.center().x, box_rect.min.y - VERTEX_ROTATE_STEM_PX);
    (corners, rot_knob, box_rect)
}

pub fn hit_test_vertex_gizmo(
    pointer: Pos2,
    corners: &[Pos2; 4],
    rot_knob: Pos2,
) -> Option<VertexGizmoHit> {
    if rot_knob.distance(pointer) <= VERTEX_GIZMO_HIT_RADIUS_PX {
        return Some(VertexGizmoHit::RotateKnob);
    }
    let mut best: Option<(f32, usize)> = None;
    for (ci, c) in corners.iter().enumerate() {
        let d = c.distance(pointer);
        if d <= VERTEX_GIZMO_HIT_RADIUS_PX && best.is_none_or(|(bd, _)| d < bd) {
            best = Some((d, ci));
        }
    }
    best.map(|(_, ci)| VertexGizmoHit::ScaleCorner(ci))
}

/// Apply an arbitrary world-space transform to all `selected` vertices from `orig_pieces`.
/// Respects piece `self_symmetry` (without double-applying to co-selected mirror partners),
/// seam-only symmetry, piece-level symmetry links, and locked seams.
pub fn apply_vertex_group_transform<F>(
    project: &mut InflatableProject,
    base_project: Option<&InflatableProject>,
    orig_pieces: &HashMap<String, PatternPiece>,
    selected: &[VertexRef],
    transform_world: F,
) where
    F: Fn(Vec2) -> Vec2,
{
    if selected.is_empty() {
        return;
    }
    if let Some(base) = base_project {
        *project = base.clone();
    }

    // Group selected vertices by piece_id while preserving deterministic order.
    let mut piece_order: Vec<String> = Vec::new();
    let mut outer_by_piece: HashMap<String, Vec<usize>> = HashMap::new();
    let mut hole_by_piece: HashMap<String, HashMap<String, Vec<usize>>> = HashMap::new();
    let mut internal_by_piece: HashMap<String, HashMap<String, Vec<usize>>> = HashMap::new();

    for v in selected {
        let pid = v.piece_id().to_string();
        if !piece_order.contains(&pid) {
            piece_order.push(pid.clone());
        }
        match v {
            VertexRef::Outer { vertex_idx, .. } => {
                outer_by_piece.entry(pid).or_default().push(*vertex_idx);
            }
            VertexRef::Hole {
                hole_id,
                vertex_idx,
                ..
            } => {
                hole_by_piece
                    .entry(pid)
                    .or_default()
                    .entry(hole_id.clone())
                    .or_default()
                    .push(*vertex_idx);
            }
            VertexRef::Internal {
                line_id, pt_idx, ..
            } => {
                internal_by_piece
                    .entry(pid)
                    .or_default()
                    .entry(line_id.clone())
                    .or_default()
                    .push(*pt_idx);
            }
        }
    }

    for pid in &piece_order {
        let Some(orig) = orig_pieces.get(pid) else {
            continue;
        };
        let mut updated = orig.clone();
        let sym_cfg = orig.self_symmetry;

        // 1. Outer vertices
        if let Some(idxs) = outer_by_piece.get(pid) {
            let sel_set: HashSet<usize> = idxs.iter().copied().collect();
            for &vi in idxs {
                if let Some(ov) = orig.vertices.get(vi) {
                    let w = Vec2::new(orig.offset_x + ov.x, orig.offset_y + ov.y);
                    let nw = transform_world(w);
                    let nlx = nw.x - orig.offset_x;
                    let nly = nw.y - orig.offset_y;
                    updated.vertices[vi].x = nlx;
                    updated.vertices[vi].y = nly;

                    if let Some(sym) = sym_cfg {
                        let (_, _, partners) =
                            find_self_symmetry_partners(&orig.vertices, vi, sym, 1.5);
                        for (pi, fx, fy) in partners {
                            if sel_set.contains(&pi) {
                                continue;
                            }
                            if let Some(pv) = updated.vertices.get_mut(pi) {
                                if fx && let Some(cx) = sym.x_coord() {
                                    pv.x = 2.0 * cx - nlx;
                                } else {
                                    pv.x = nlx;
                                }
                                if fy && let Some(cy) = sym.y_coord() {
                                    pv.y = 2.0 * cy - nly;
                                } else {
                                    pv.y = nly;
                                }
                            }
                        }
                    }
                }
            }
            updated.parametric = ParametricMeta::Polygon;
        }

        // 2. Hole vertices
        if let Some(by_hole) = hole_by_piece.get(pid)
            && let Some(orig_holes) = &orig.holes
            && let Some(upd_holes) = &mut updated.holes
        {
            for (hid, idxs) in by_hole {
                let Some(orig_h) = orig_holes.iter().find(|h| &h.id == hid) else {
                    continue;
                };
                let Some(upd_h) = upd_holes.iter_mut().find(|h| &h.id == hid) else {
                    continue;
                };
                let sel_set: HashSet<usize> = idxs.iter().copied().collect();
                for &vi in idxs {
                    if let Some(ov) = orig_h.vertices.get(vi) {
                        let w = Vec2::new(orig.offset_x + ov.x, orig.offset_y + ov.y);
                        let nw = transform_world(w);
                        let nlx = nw.x - orig.offset_x;
                        let nly = nw.y - orig.offset_y;
                        upd_h.vertices[vi].x = nlx;
                        upd_h.vertices[vi].y = nly;

                        if let Some(sym) = sym_cfg {
                            let (_, _, partners) =
                                find_self_symmetry_partners(&orig_h.vertices, vi, sym, 1.5);
                            for (pi, fx, fy) in partners {
                                if sel_set.contains(&pi) {
                                    continue;
                                }
                                if let Some(pv) = upd_h.vertices.get_mut(pi) {
                                    if fx && let Some(cx) = sym.x_coord() {
                                        pv.x = 2.0 * cx - nlx;
                                    } else {
                                        pv.x = nlx;
                                    }
                                    if fy && let Some(cy) = sym.y_coord() {
                                        pv.y = 2.0 * cy - nly;
                                    } else {
                                        pv.y = nly;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // 3. Internal sew line points
        if let Some(by_line) = internal_by_piece.get(pid) {
            for (lid, idxs) in by_line {
                let Some(orig_l) = orig.internal_lines.iter().find(|l| &l.id == lid) else {
                    continue;
                };
                let Some(upd_l) = updated.internal_lines.iter_mut().find(|l| &l.id == lid) else {
                    continue;
                };
                for &pi in idxs {
                    if let Some(op) = orig_l.points.get(pi) {
                        let w = Vec2::new(orig.offset_x + op.x, orig.offset_y + op.y);
                        let nw = transform_world(w);
                        upd_l.points[pi] = Vec2::new(nw.x - orig.offset_x, nw.y - orig.offset_y);
                    }
                }
            }
        }

        if let Some(slot) = project.pieces.iter_mut().find(|p| &p.id == pid) {
            *slot = updated;
        }
    }

    // Propagate seam-only symmetry, piece-level symmetry, and locked seam lengths.
    for pid in &piece_order {
        propagate_seam_symmetry_for_piece(project, pid, orig_pieces.get(pid));
    }
    for pid in &piece_order {
        *project = propagate_seam_lengths(project, pid);
    }
}

pub fn snapshot_touched_pieces(
    project: &InflatableProject,
    selected: &[VertexRef],
) -> HashMap<String, PatternPiece> {
    let mut map = HashMap::new();
    for v in selected {
        let pid = v.piece_id();
        if !map.contains_key(pid)
            && let Some(p) = project.pieces.iter().find(|p| p.id == pid)
        {
            map.insert(pid.to_string(), p.clone());
        }
    }
    map
}

pub fn translate_selected_vertices(
    project: &mut InflatableProject,
    selected: &[VertexRef],
    dx: f64,
    dy: f64,
) {
    let orig = snapshot_touched_pieces(project, selected);
    apply_vertex_group_transform(project, None, &orig, selected, |w| {
        Vec2::new(w.x + dx, w.y + dy)
    });
}

pub fn scale_selected_vertices(
    project: &mut InflatableProject,
    selected: &[VertexRef],
    sx: f64,
    sy: f64,
) {
    let Some(b) = vertex_group_bounds(project, selected) else {
        return;
    };
    let c = b.centroid;
    let orig = snapshot_touched_pieces(project, selected);
    apply_vertex_group_transform(project, None, &orig, selected, |w| {
        Vec2::new(c.x + (w.x - c.x) * sx, c.y + (w.y - c.y) * sy)
    });
}

pub fn rotate_selected_vertices(
    project: &mut InflatableProject,
    selected: &[VertexRef],
    angle_deg: f64,
) {
    let Some(b) = vertex_group_bounds(project, selected) else {
        return;
    };
    let c = b.centroid;
    let rad = angle_deg.to_radians();
    let (sin_a, cos_a) = rad.sin_cos();
    let orig = snapshot_touched_pieces(project, selected);
    apply_vertex_group_transform(project, None, &orig, selected, |w| {
        let rx = w.x - c.x;
        let ry = w.y - c.y;
        Vec2::new(c.x + rx * cos_a - ry * sin_a, c.y + rx * sin_a + ry * cos_a)
    });
}

/// Bulk-delete selected vertices safely (preserving minimum vertex counts & remapping seams).
/// Uses stable vertex IDs for outer/hole vertices so symmetry partner removals never shift indices.
/// Returns `(deleted_count, skipped_count)`.
pub fn delete_selected_vertices(
    project: &mut InflatableProject,
    selected: &mut Vec<VertexRef>,
) -> (usize, usize) {
    let mut outer_ids: Vec<(String, String)> = Vec::new();
    let mut hole_ids: Vec<(String, String, String)> = Vec::new();
    let mut internal_pts: HashMap<(String, String), Vec<usize>> = HashMap::new();

    for v in selected.iter() {
        match v {
            VertexRef::Outer {
                piece_id,
                vertex_idx,
            } => {
                if let Some(vid) = project
                    .pieces
                    .iter()
                    .find(|p| &p.id == piece_id)
                    .and_then(|p| p.vertices.get(*vertex_idx))
                    .map(|v| v.id.clone())
                {
                    outer_ids.push((piece_id.clone(), vid));
                }
            }
            VertexRef::Hole {
                piece_id,
                hole_id,
                vertex_idx,
            } => {
                if let Some(vid) = project
                    .pieces
                    .iter()
                    .find(|p| &p.id == piece_id)
                    .and_then(|p| p.holes.as_ref())
                    .and_then(|hs| hs.iter().find(|h| &h.id == hole_id))
                    .and_then(|h| h.vertices.get(*vertex_idx))
                    .map(|v| v.id.clone())
                {
                    hole_ids.push((piece_id.clone(), hole_id.clone(), vid));
                }
            }
            VertexRef::Internal {
                piece_id,
                line_id,
                pt_idx,
            } => {
                internal_pts
                    .entry((piece_id.clone(), line_id.clone()))
                    .or_default()
                    .push(*pt_idx);
            }
        }
    }

    let mut deleted = 0usize;
    let mut skipped = 0usize;

    for (pid, vid) in outer_ids {
        let Some((vi, vlen, is_anc, anc_cnt)) =
            project.pieces.iter().find(|p| p.id == pid).and_then(|p| {
                let vi = p.vertices.iter().position(|v| v.id == vid)?;
                let anc_cnt = p.vertices.iter().filter(|v| v.is_anchor).count();
                Some((vi, p.vertices.len(), p.vertices[vi].is_anchor, anc_cnt))
            })
        else {
            continue;
        };
        if vlen <= 3 || (is_anc && anc_cnt <= 2) {
            skipped += 1;
            continue;
        }
        *project = remove_vertex_with_remap(project, &pid, vi);
        deleted += 1;
    }

    for (pid, hid, vid) in hole_ids {
        let Some((vi, vlen, is_anc, anc_cnt)) = project
            .pieces
            .iter()
            .find(|p| p.id == pid)
            .and_then(|p| p.holes.as_ref())
            .and_then(|hs| hs.iter().find(|h| h.id == hid))
            .and_then(|h| {
                let vi = h.vertices.iter().position(|v| v.id == vid)?;
                let anc_cnt = h.vertices.iter().filter(|v| v.is_anchor).count();
                Some((vi, h.vertices.len(), h.vertices[vi].is_anchor, anc_cnt))
            })
        else {
            continue;
        };
        if vlen <= 3 || (is_anc && anc_cnt <= 1) {
            skipped += 1;
            continue;
        }
        *project = remove_hole_vertex_with_remap(project, &pid, &hid, vi);
        deleted += 1;
    }

    for ((pid, lid), mut idxs) in internal_pts {
        idxs.sort_unstable();
        idxs.dedup();
        for pi in idxs.into_iter().rev() {
            let can_rm = project
                .pieces
                .iter()
                .find(|p| p.id == pid)
                .and_then(|p| p.internal_lines.iter().find(|l| l.id == lid))
                .is_some_and(|l| {
                    let min_pts = if l.closed { 3 } else { 2 };
                    l.points.len() > min_pts && pi < l.points.len()
                });
            if !can_rm {
                skipped += 1;
                continue;
            }
            *project = remove_point_from_internal_line(project, &pid, &lid, pi);
            deleted += 1;
        }
    }

    selected.clear();
    (deleted, skipped)
}

/// Bulk convert selected vertices to Corner Anchor (`is_anchor = true`) or Smooth Curve Point (`false`).
/// Enforces >= 2 anchors on outer piece boundaries and keeps open internal line endpoints anchored.
/// Returns `(changed_count, skipped_count)`.
pub fn set_selected_vertices_anchor(
    project: &mut InflatableProject,
    selected: &[VertexRef],
    target_anchor: bool,
) -> (usize, usize) {
    let orig_pieces = snapshot_touched_pieces(project, selected);
    let mut changed = 0usize;
    let mut skipped = 0usize;
    let mut touched_pieces: Vec<String> = Vec::new();
    let mut internal_toggles: Vec<(String, String, usize)> = Vec::new();

    for v in selected {
        match v {
            VertexRef::Outer {
                piece_id,
                vertex_idx,
            } => {
                let Some(p) = project.pieces.iter_mut().find(|p| &p.id == piece_id) else {
                    continue;
                };
                if *vertex_idx >= p.vertices.len() {
                    continue;
                }
                if p.vertices[*vertex_idx].is_anchor == target_anchor {
                    continue;
                }
                if !target_anchor {
                    let anc_cnt = p.vertices.iter().filter(|v| v.is_anchor).count();
                    if anc_cnt <= 2 {
                        skipped += 1;
                        continue;
                    }
                }
                p.vertices[*vertex_idx].is_anchor = target_anchor;
                changed += 1;
                if !touched_pieces.contains(piece_id) {
                    touched_pieces.push(piece_id.clone());
                }
            }
            VertexRef::Hole {
                piece_id,
                hole_id,
                vertex_idx,
            } => {
                let Some(p) = project.pieces.iter_mut().find(|p| &p.id == piece_id) else {
                    continue;
                };
                let Some(h) = p
                    .holes
                    .as_mut()
                    .and_then(|hs| hs.iter_mut().find(|h| &h.id == hole_id))
                else {
                    continue;
                };
                if *vertex_idx >= h.vertices.len() {
                    continue;
                }
                if h.vertices[*vertex_idx].is_anchor == target_anchor {
                    continue;
                }
                if !target_anchor {
                    let anc_cnt = h.vertices.iter().filter(|v| v.is_anchor).count();
                    if anc_cnt <= 1 {
                        skipped += 1;
                        continue;
                    }
                }
                h.vertices[*vertex_idx].is_anchor = target_anchor;
                changed += 1;
                if !touched_pieces.contains(piece_id) {
                    touched_pieces.push(piece_id.clone());
                }
            }
            VertexRef::Internal {
                piece_id,
                line_id,
                pt_idx,
            } => {
                let should_toggle = project
                    .pieces
                    .iter()
                    .find(|p| &p.id == piece_id)
                    .and_then(|p| p.internal_lines.iter().find(|l| &l.id == line_id))
                    .map(|l| {
                        let is_end = !l.closed && (*pt_idx == 0 || *pt_idx + 1 == l.points.len());
                        if is_end && !target_anchor {
                            return Err(());
                        }
                        let cur = crate::model::geometry::is_internal_point_anchor(l, *pt_idx);
                        Ok(cur != target_anchor)
                    });
                match should_toggle {
                    Some(Ok(true)) => {
                        internal_toggles.push((piece_id.clone(), line_id.clone(), *pt_idx));
                    }
                    Some(Err(())) => skipped += 1,
                    _ => {}
                }
            }
        }
    }

    for (pid, lid, pi) in internal_toggles {
        *project = toggle_internal_line_point_anchor(project, &pid, &lid, pi);
        changed += 1;
        if !touched_pieces.contains(&pid) {
            touched_pieces.push(pid);
        }
    }

    for pid in &touched_pieces {
        propagate_seam_symmetry_for_piece(project, pid, orig_pieces.get(pid));
        *project = propagate_symmetry(project, pid);
    }

    (changed, skipped)
}
