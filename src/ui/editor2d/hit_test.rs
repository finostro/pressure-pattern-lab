use std::collections::HashMap;

use eframe::egui::{Pos2, Rect};

use crate::model::geometry::{
    PieceBounds, get_internal_line_segments, get_piece_bounds, is_point_in_polygon,
};
use crate::model::types::{BoundarySide, InflatableProject, PatternPiece, Vec2};
use crate::ui::editor2d::canvas::{screen_to_world, world_to_screen};
use crate::ui::outcome::Selection;

pub const VERTEX_HIT_RADIUS_PX: f32 = 13.0;
pub const RESIZE_HANDLE_OFFSET_PX: f32 = 12.0;
pub const RESIZE_HIT_RADIUS_PX: f32 = 12.0;
pub const WEIGHT_HIT_RADIUS_PX: f32 = 13.0;
pub const EDGE_HIT_RADIUS_PX: f32 = 14.0;

#[derive(Debug, Clone)]
pub enum HoveredHandle {
    OuterVertex {
        piece_id: String,
        vertex_idx: usize,
        screen_pos: Pos2,
    },
    HoleVertex {
        piece_id: String,
        hole_id: String,
        vertex_idx: usize,
        screen_pos: Pos2,
    },
    InternalPoint {
        piece_id: String,
        line_id: String,
        pt_idx: usize,
        screen_pos: Pos2,
    },
    ResizeCorner {
        piece_id: String,
        corner: usize,
        screen_pos: Pos2,
    },
    Weight {
        weight_id: String,
        piece_id: String,
        screen_pos: Pos2,
    },
}

#[derive(Debug, Clone)]
pub enum EdgeHit {
    Boundary {
        piece_id: String,
        side_index: usize,
        frac: f64,
        side_length_cm: f64,
        proj_world: Vec2,
        px_dist: f32,
    },
    Internal {
        piece_id: String,
        line_id: String,
        segment_index: usize,
        frac: f64,
        line_length_cm: f64,
        proj_world: Vec2,
        px_dist: f32,
    },
}

/// Single-pass per-frame hit-test results (C2, E2, E9).
#[derive(Debug, Clone, Default)]
pub struct FrameHits {
    pub handle: Option<HoveredHandle>,
    pub edge: Option<EdgeHit>,
    pub piece_id: Option<String>,
}

pub fn resize_handle_positions(
    rect: Rect,
    pan: eframe::egui::Vec2,
    zoom: f32,
    piece: &PatternPiece,
    b: &PieceBounds,
) -> [Pos2; 4] {
    let tl = world_to_screen(
        rect,
        pan,
        zoom,
        piece.offset_x + b.min_x,
        piece.offset_y + b.max_y,
    );
    let br = world_to_screen(
        rect,
        pan,
        zoom,
        piece.offset_x + b.max_x,
        piece.offset_y + b.min_y,
    );
    let o = RESIZE_HANDLE_OFFSET_PX;
    [
        Pos2::new(tl.x - o, br.y + o), // 0 = BL
        Pos2::new(br.x + o, br.y + o), // 1 = BR
        Pos2::new(br.x + o, tl.y - o), // 2 = TR
        Pos2::new(tl.x - o, tl.y - o), // 3 = TL
    ]
}

/// Find closest vertex/handle in strict priority order (E9 + E2):
/// 1. Vertex handles (selected piece first, then any piece for direct vertex drag!)
/// 2. Resize handles on primary selected piece
/// 3. Mounted weights
#[allow(clippy::too_many_arguments)]
pub fn find_select_handle(
    project: &InflatableProject,
    selection: &Selection,
    rect: Rect,
    pan: eframe::egui::Vec2,
    zoom: f32,
    pointer: Pos2,
    include_resize: bool,
    include_weights: bool,
) -> Option<HoveredHandle> {
    let mut best_v: Option<(f32, HoveredHandle)> = None;
    let check_piece_vertices = |piece: &PatternPiece, best: &mut Option<(f32, HoveredHandle)>| {
        for iline in &piece.internal_lines {
            if crate::model::patch::is_derived_patch_stitch_line(project, &piece.id, &iline.id) {
                continue;
            }
            for (pi, pt) in iline.points.iter().enumerate() {
                let sp = world_to_screen(
                    rect,
                    pan,
                    zoom,
                    piece.offset_x + pt.x,
                    piece.offset_y + pt.y,
                );
                let dist = sp.distance(pointer);
                if dist <= VERTEX_HIT_RADIUS_PX && best.as_ref().is_none_or(|(bd, _)| dist < *bd) {
                    *best = Some((
                        dist,
                        HoveredHandle::InternalPoint {
                            piece_id: piece.id.clone(),
                            line_id: iline.id.clone(),
                            pt_idx: pi,
                            screen_pos: sp,
                        },
                    ));
                }
            }
        }
        if let Some(holes) = &piece.holes {
            for hole in holes {
                for (vi, v) in hole.vertices.iter().enumerate() {
                    let sp = world_to_screen(
                        rect,
                        pan,
                        zoom,
                        piece.offset_x + v.x,
                        piece.offset_y + v.y,
                    );
                    let dist = sp.distance(pointer);
                    if dist <= VERTEX_HIT_RADIUS_PX
                        && best.as_ref().is_none_or(|(bd, _)| dist < *bd)
                    {
                        *best = Some((
                            dist,
                            HoveredHandle::HoleVertex {
                                piece_id: piece.id.clone(),
                                hole_id: hole.id.clone(),
                                vertex_idx: vi,
                                screen_pos: sp,
                            },
                        ));
                    }
                }
            }
        }
        for (vi, v) in piece.vertices.iter().enumerate() {
            let sp = world_to_screen(rect, pan, zoom, piece.offset_x + v.x, piece.offset_y + v.y);
            let dist = sp.distance(pointer);
            if dist <= VERTEX_HIT_RADIUS_PX && best.as_ref().is_none_or(|(bd, _)| dist < *bd) {
                *best = Some((
                    dist,
                    HoveredHandle::OuterVertex {
                        piece_id: piece.id.clone(),
                        vertex_idx: vi,
                        screen_pos: sp,
                    },
                ));
            }
        }
    };

    // Prefer primary selected piece's vertices first
    if let Some(sel_id) = selection.primary()
        && let Some(piece) = project.pieces.iter().find(|p| p.id == sel_id)
    {
        check_piece_vertices(piece, &mut best_v);
    }
    // Also allow grabbing vertices of unselected pieces directly (E2)
    if best_v.is_none() {
        for piece in project.pieces.iter().rev() {
            if selection.primary() == Some(piece.id.as_str()) {
                continue;
            }
            check_piece_vertices(piece, &mut best_v);
        }
    }
    if let Some((_, h)) = best_v {
        return Some(h);
    }

    // 2. Resize handles (only on single primary selected piece)
    if include_resize
        && selection.len() <= 1
        && let Some(sel_id) = selection.primary()
        && let Some(piece) = project.pieces.iter().find(|p| p.id == sel_id)
    {
        let b = get_piece_bounds(piece);
        let mut best_r: Option<(f32, HoveredHandle)> = None;
        for (ci, sp) in resize_handle_positions(rect, pan, zoom, piece, &b)
            .into_iter()
            .enumerate()
        {
            let dist = sp.distance(pointer);
            if dist <= RESIZE_HIT_RADIUS_PX && best_r.as_ref().is_none_or(|(bd, _)| dist < *bd) {
                best_r = Some((
                    dist,
                    HoveredHandle::ResizeCorner {
                        piece_id: piece.id.clone(),
                        corner: ci,
                        screen_pos: sp,
                    },
                ));
            }
        }
        if let Some((_, h)) = best_r {
            return Some(h);
        }
    }

    // 3. Weights (after vertices and resize handles so a weight on a vertex never blocks dragging it — E9!)
    if include_weights {
        for w in project.weights.iter().rev() {
            if let Some(piece) = project.pieces.iter().find(|p| p.id == w.piece_id) {
                let wp =
                    world_to_screen(rect, pan, zoom, piece.offset_x + w.x, piece.offset_y + w.y);
                if wp.distance(pointer) <= WEIGHT_HIT_RADIUS_PX {
                    return Some(HoveredHandle::Weight {
                        weight_id: w.id.clone(),
                        piece_id: piece.id.clone(),
                        screen_pos: wp,
                    });
                }
            }
        }
    }

    None
}

#[allow(clippy::too_many_arguments)]
pub fn find_closest_edge_hit(
    project: &InflatableProject,
    cached_sides: &HashMap<String, Vec<BoundarySide>>,
    rect: Rect,
    pan: eframe::egui::Vec2,
    zoom: f32,
    pointer: Pos2,
    include_internal: bool,
    max_px: f32,
) -> Option<EdgeHit> {
    let world = screen_to_world(rect, pan, zoom, pointer);
    let mut best: Option<EdgeHit> = None;
    let best_dist = |b: &Option<EdgeHit>| -> f32 {
        match b {
            None => f32::INFINITY,
            Some(EdgeHit::Boundary { px_dist, .. }) => *px_dist,
            Some(EdgeHit::Internal { px_dist, .. }) => *px_dist,
        }
    };

    for piece in &project.pieces {
        let local = Vec2::new(world.x - piece.offset_x, world.y - piece.offset_y);
        if let Some(sides) = cached_sides.get(&piece.id) {
            for side in sides {
                let mut acc = 0.0;
                for i in 0..side.points.len().saturating_sub(1) {
                    let a = side.points[i];
                    let b = side.points[i + 1];
                    let dx = b.x - a.x;
                    let dy = b.y - a.y;
                    let l2 = dx * dx + dy * dy;
                    let slen = l2.sqrt();
                    let t = if l2 > 1e-12 {
                        (((local.x - a.x) * dx + (local.y - a.y) * dy) / l2).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    let proj = Vec2::new(a.x + dx * t, a.y + dy * t);
                    let sp = world_to_screen(
                        rect,
                        pan,
                        zoom,
                        piece.offset_x + proj.x,
                        piece.offset_y + proj.y,
                    );
                    let px_dist = sp.distance(pointer);
                    if px_dist < max_px && px_dist < best_dist(&best) {
                        let frac: f64 = if side.length_cm > 1e-6 {
                            (acc + slen * t) / side.length_cm
                        } else {
                            0.5
                        };
                        best = Some(EdgeHit::Boundary {
                            piece_id: piece.id.clone(),
                            side_index: side.side_index,
                            frac: frac.clamp(0.02, 0.98),
                            side_length_cm: side.length_cm,
                            proj_world: Vec2::new(piece.offset_x + proj.x, piece.offset_y + proj.y),
                            px_dist,
                        });
                    }
                    acc += slen;
                }
            }
        }

        if include_internal {
            for iline in &piece.internal_lines {
                for seg in get_internal_line_segments(iline) {
                    let mut acc = 0.0;
                    for i in 0..seg.points.len().saturating_sub(1) {
                        let a = seg.points[i];
                        let b = seg.points[i + 1];
                        let dx = b.x - a.x;
                        let dy = b.y - a.y;
                        let l2 = dx * dx + dy * dy;
                        let slen = l2.sqrt();
                        let t = if l2 > 1e-12 {
                            (((local.x - a.x) * dx + (local.y - a.y) * dy) / l2).clamp(0.0, 1.0)
                        } else {
                            0.0
                        };
                        let proj = Vec2::new(a.x + dx * t, a.y + dy * t);
                        let sp = world_to_screen(
                            rect,
                            pan,
                            zoom,
                            piece.offset_x + proj.x,
                            piece.offset_y + proj.y,
                        );
                        let px_dist = sp.distance(pointer);
                        if px_dist < max_px && px_dist < best_dist(&best) {
                            let frac = if seg.length_cm > 1e-6 {
                                (acc + slen * t) / seg.length_cm
                            } else {
                                0.5
                            };
                            best = Some(EdgeHit::Internal {
                                piece_id: piece.id.clone(),
                                line_id: iline.id.clone(),
                                segment_index: seg.segment_index,
                                frac: frac.clamp(0.02, 0.98),
                                line_length_cm: seg.length_cm,
                                proj_world: Vec2::new(
                                    piece.offset_x + proj.x,
                                    piece.offset_y + proj.y,
                                ),
                                px_dist,
                            });
                        }
                        acc += slen;
                    }
                }
            }
        }
    }
    best
}

pub fn find_piece_at(
    project: &InflatableProject,
    rect: Rect,
    pan: eframe::egui::Vec2,
    zoom: f32,
    pointer: Pos2,
) -> Option<String> {
    let world = screen_to_world(rect, pan, zoom, pointer);
    for piece in project.pieces.iter().rev() {
        let local = Vec2::new(world.x - piece.offset_x, world.y - piece.offset_y);
        let poly: Vec<Vec2> = piece.vertices.iter().map(|v| Vec2::new(v.x, v.y)).collect();
        if is_point_in_polygon(local, &poly) {
            return Some(piece.id.clone());
        }
    }
    None
}

pub fn compute_frame_hits(
    project: &InflatableProject,
    cached_sides: &HashMap<String, Vec<BoundarySide>>,
    selection: &Selection,
    rect: Rect,
    pan: eframe::egui::Vec2,
    zoom: f32,
    hover_pos: Option<Pos2>,
) -> FrameHits {
    let Some(hp) = hover_pos else {
        return FrameHits::default();
    };
    FrameHits {
        handle: find_select_handle(project, selection, rect, pan, zoom, hp, true, true),
        edge: find_closest_edge_hit(
            project,
            cached_sides,
            rect,
            pan,
            zoom,
            hp,
            true,
            EDGE_HIT_RADIUS_PX,
        ),
        piece_id: find_piece_at(project, rect, pan, zoom, hp),
    }
}
