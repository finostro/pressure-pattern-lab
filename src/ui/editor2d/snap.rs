use eframe::egui::Stroke;

use crate::model::geometry::{get_boundary_sides, get_piece_bounds};
use crate::model::types::{PatternPiece, Vec2};
use crate::ui::editor2d::canvas::CanvasCtx;

pub const SNAP_RADIUS_PX: f32 = 10.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SnapTag {
    Vertex,
    Mid,
    Center,
    CenterX,
    CenterY,
    Grid,
}

impl SnapTag {
    pub fn label(self) -> &'static str {
        match self {
            SnapTag::Vertex => "VERTEX",
            SnapTag::Mid => "MID",
            SnapTag::Center => "CENTER",
            SnapTag::CenterX => "MID-X",
            SnapTag::CenterY => "MID-Y",
            SnapTag::Grid => "GRID",
        }
    }
}

#[derive(Debug, Clone)]
pub enum SnapGuide {
    Vertical {
        x_world: f64,
        y0_world: f64,
        y1_world: f64,
    },
    Horizontal {
        y_world: f64,
        x0_world: f64,
        x1_world: f64,
    },
    Point {
        x_world: f64,
        y_world: f64,
    },
}

/// Parameters for unified 2D snapping (F4 + E4).
pub struct SnapCtx<'a> {
    pub grid_enabled: bool,
    pub grid_size_cm: f64,
    pub center_enabled: bool,
    pub vertex_enabled: bool,
    pub bypass: bool,
    pub zoom_px_per_cm: f32,
    pub all_pieces: &'a [PatternPiece],
    pub active_piece: Option<&'a PatternPiece>,
    /// Optional `(piece_id, vertex_idx)` to exclude (so a dragged vertex doesn't snap to itself).
    pub exclude_vertex: Option<(&'a str, usize)>,
}

impl<'a> SnapCtx<'a> {
    #[inline]
    pub fn thresh_cm(&self) -> f64 {
        (SNAP_RADIUS_PX / self.zoom_px_per_cm.max(0.1)) as f64
    }
}

/// Unified world-coordinate snapping (E4):
/// Priority:
/// 1. Vertices / internal endpoints across all pieces
/// 2. Edge midpoints across all pieces
/// 3. Active piece centre lines
/// 4. World metric grid
pub fn apply_snap_world(
    world_pt: Vec2,
    ctx: &SnapCtx<'_>,
    guides: &mut Vec<SnapGuide>,
) -> (Vec2, Option<SnapTag>) {
    if ctx.bypass {
        return (world_pt, None);
    }

    let thresh = ctx.thresh_cm();
    let thresh2 = thresh * thresh;

    // 1. Vertices & internal endpoints across all pieces
    if ctx.vertex_enabled {
        let mut best_v: Option<(f64, Vec2)> = None;
        for p in ctx.all_pieces {
            for (vi, v) in p.vertices.iter().enumerate() {
                if let Some((ex_pid, ex_vi)) = ctx.exclude_vertex
                    && p.id == ex_pid
                    && vi == ex_vi
                {
                    continue;
                }
                let wx = p.offset_x + v.x;
                let wy = p.offset_y + v.y;
                let d2 = (wx - world_pt.x).powi(2) + (wy - world_pt.y).powi(2);
                if d2 <= thresh2 && best_v.is_none_or(|(bd, _)| d2 < bd) {
                    best_v = Some((d2, Vec2::new(wx, wy)));
                }
            }
            for il in &p.internal_lines {
                for pt in &il.points {
                    let wx = p.offset_x + pt.x;
                    let wy = p.offset_y + pt.y;
                    let d2 = (wx - world_pt.x).powi(2) + (wy - world_pt.y).powi(2);
                    if d2 <= thresh2 && best_v.is_none_or(|(bd, _)| d2 < bd) {
                        best_v = Some((d2, Vec2::new(wx, wy)));
                    }
                }
            }
        }
        if let Some((_, pt)) = best_v {
            guides.push(SnapGuide::Point {
                x_world: pt.x,
                y_world: pt.y,
            });
            return (pt, Some(SnapTag::Vertex));
        }

        // 2. Edge midpoints across all pieces
        let mut best_m: Option<(f64, Vec2)> = None;
        for p in ctx.all_pieces {
            if let Some((ex_pid, _)) = ctx.exclude_vertex
                && p.id == ex_pid
            {
                continue;
            }
            for side in get_boundary_sides(p) {
                let wx = p.offset_x + side.midpoint.x;
                let wy = p.offset_y + side.midpoint.y;
                let d2 = (wx - world_pt.x).powi(2) + (wy - world_pt.y).powi(2);
                if d2 <= thresh2 && best_m.is_none_or(|(bd, _)| d2 < bd) {
                    best_m = Some((d2, Vec2::new(wx, wy)));
                }
            }
        }
        if let Some((_, pt)) = best_m {
            guides.push(SnapGuide::Point {
                x_world: pt.x,
                y_world: pt.y,
            });
            return (pt, Some(SnapTag::Mid));
        }
    }

    // 3. Active piece centre lines (applied on top of grid when within threshold)
    let mut out = world_pt;
    let mut tag: Option<SnapTag> = None;

    if ctx.grid_enabled && ctx.grid_size_cm > 0.0 {
        let g = ctx.grid_size_cm;
        out.x = (out.x / g).round() * g;
        out.y = (out.y / g).round() * g;
        tag = Some(SnapTag::Grid);
    }

    if ctx.center_enabled
        && let Some(piece) = ctx.active_piece
    {
        let b = get_piece_bounds(piece);
        let mid_wx = piece.offset_x + (b.min_x + b.max_x) * 0.5;
        let mid_wy = piece.offset_y + (b.min_y + b.max_y) * 0.5;
        let mut sx = false;
        let mut sy = false;
        if (world_pt.x - mid_wx).abs() <= thresh {
            out.x = mid_wx;
            sx = true;
            guides.push(SnapGuide::Vertical {
                x_world: mid_wx,
                y0_world: piece.offset_y + b.min_y - 3.0,
                y1_world: piece.offset_y + b.max_y + 3.0,
            });
        }
        if (world_pt.y - mid_wy).abs() <= thresh {
            out.y = mid_wy;
            sy = true;
            guides.push(SnapGuide::Horizontal {
                y_world: mid_wy,
                x0_world: piece.offset_x + b.min_x - 3.0,
                x1_world: piece.offset_x + b.max_x + 3.0,
            });
        }
        if sx && sy {
            tag = Some(SnapTag::Center);
        } else if sx {
            tag = Some(SnapTag::CenterX);
        } else if sy {
            tag = Some(SnapTag::CenterY);
        }
    }

    (out, tag)
}

/// Convenience wrapper: snap a piece-local point by converting through world coordinates (E4).
pub fn apply_snap_local(
    local_pt: Vec2,
    piece: &PatternPiece,
    ctx: &SnapCtx<'_>,
    guides: &mut Vec<SnapGuide>,
) -> (Vec2, Option<SnapTag>) {
    let world = Vec2::new(piece.offset_x + local_pt.x, piece.offset_y + local_pt.y);
    let (snapped_w, tag) = apply_snap_world(world, ctx, guides);
    (
        Vec2::new(snapped_w.x - piece.offset_x, snapped_w.y - piece.offset_y),
        tag,
    )
}

/// Snap a moving piece's center to the centerlines of any other piece.
pub fn snap_piece_offset_to_other_centers(
    mut nx: f64,
    mut ny: f64,
    piece: &PatternPiece,
    all_pieces: &[PatternPiece],
    thresh_cm: f64,
    guides: &mut Vec<SnapGuide>,
) -> (f64, f64, bool, bool) {
    let b = get_piece_bounds(piece);
    let mid_x = (b.min_x + b.max_x) * 0.5;
    let mid_y = (b.min_y + b.max_y) * 0.5;
    let cur_cx = nx + mid_x;
    let cur_cy = ny + mid_y;

    let mut best_x: Option<(f64, f64, f64, f64)> = None;
    let mut best_y: Option<(f64, f64, f64, f64)> = None;

    for other in all_pieces {
        if other.id == piece.id {
            continue;
        }
        let ob = get_piece_bounds(other);
        let ocx = other.offset_x + (ob.min_x + ob.max_x) * 0.5;
        let ocy = other.offset_y + (ob.min_y + ob.max_y) * 0.5;
        let dx = (cur_cx - ocx).abs();
        if dx <= thresh_cm && best_x.is_none_or(|b| dx < b.0) {
            let y0 = (ny + b.min_y).min(other.offset_y + ob.min_y) - 3.0;
            let y1 = (ny + b.max_y).max(other.offset_y + ob.max_y) + 3.0;
            best_x = Some((dx, ocx, y0, y1));
        }
        let dy = (cur_cy - ocy).abs();
        if dy <= thresh_cm && best_y.is_none_or(|b| dy < b.0) {
            let x0 = (nx + b.min_x).min(other.offset_x + ob.min_x) - 3.0;
            let x1 = (nx + b.max_x).max(other.offset_x + ob.max_x) + 3.0;
            best_y = Some((dy, ocy, x0, x1));
        }
    }

    let mut sx = false;
    let mut sy = false;
    if let Some((_, target_cx, y0, y1)) = best_x {
        nx = target_cx - mid_x;
        sx = true;
        guides.push(SnapGuide::Vertical {
            x_world: target_cx,
            y0_world: y0,
            y1_world: y1,
        });
    }
    if let Some((_, target_cy, x0, x1)) = best_y {
        ny = target_cy - mid_y;
        sy = true;
        guides.push(SnapGuide::Horizontal {
            y_world: target_cy,
            x0_world: x0,
            x1_world: x1,
        });
    }
    (nx, ny, sx, sy)
}

pub fn paint_snap_guides(ctx: &CanvasCtx<'_>, guides: &[SnapGuide]) {
    if guides.is_empty() {
        return;
    }
    let col = ctx.palette.snap_guide;
    let stroke = Stroke::new(1.35, col);
    let mut vx_list = Vec::new();
    let mut hy_list = Vec::new();
    for g in guides {
        match *g {
            SnapGuide::Vertical {
                x_world,
                y0_world,
                y1_world,
            } => {
                let p0 = ctx.world_to_screen(x_world, y0_world);
                let p1 = ctx.world_to_screen(x_world, y1_world);
                ctx.painter.line_segment([p0, p1], stroke);
                vx_list.push(x_world);
            }
            SnapGuide::Horizontal {
                y_world,
                x0_world,
                x1_world,
            } => {
                let p0 = ctx.world_to_screen(x0_world, y_world);
                let p1 = ctx.world_to_screen(x1_world, y_world);
                ctx.painter.line_segment([p0, p1], stroke);
                hy_list.push(y_world);
            }
            SnapGuide::Point { x_world, y_world } => {
                let cp = ctx.world_to_screen(x_world, y_world);
                ctx.painter.circle_stroke(cp, 7.0, Stroke::new(1.8, col));
                ctx.painter.circle_filled(cp, 2.5, ctx.palette.vertex_fill);
            }
        }
    }
    for &vx in &vx_list {
        for &hy in &hy_list {
            let cp = ctx.world_to_screen(vx, hy);
            ctx.painter.circle_stroke(cp, 6.0, Stroke::new(1.5, col));
            ctx.painter.circle_filled(cp, 2.5, ctx.palette.vertex_fill);
        }
    }
}
