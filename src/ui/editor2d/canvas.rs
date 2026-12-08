use eframe::egui::{self, Color32, Pos2, Rect, Stroke, Vec2 as EguiVec2};

use crate::model::geometry::triangulate_polygon_earclip;
use crate::model::types::Vec2;
use crate::ui::theme::Palette;

pub const ZOOM_MIN: f32 = 0.3;
pub const ZOOM_MAX: f32 = 40.0;

pub struct CanvasCtx<'a> {
    pub rect: Rect,
    pub pan: EguiVec2,
    pub zoom: f32,
    pub painter: &'a egui::Painter,
    pub palette: &'a Palette,
}

impl<'a> CanvasCtx<'a> {
    #[inline]
    pub fn world_to_screen(&self, x: f64, y: f64) -> Pos2 {
        world_to_screen(self.rect, self.pan, self.zoom, x, y)
    }

    #[inline]
    pub fn screen_to_world(&self, pos: Pos2) -> Vec2 {
        screen_to_world(self.rect, self.pan, self.zoom, pos)
    }
}

#[inline]
pub fn world_to_screen(rect: Rect, pan: EguiVec2, zoom: f32, x: f64, y: f64) -> Pos2 {
    Pos2::new(
        rect.min.x + pan.x + (x as f32) * zoom,
        rect.min.y + pan.y - (y as f32) * zoom,
    )
}

#[inline]
pub fn screen_to_world(rect: Rect, pan: EguiVec2, zoom: f32, pos: Pos2) -> Vec2 {
    Vec2::new(
        ((pos.x - rect.min.x - pan.x) / zoom) as f64,
        (-(pos.y - rect.min.y - pan.y) / zoom) as f64,
    )
}

/// Adaptive metric grid spacing (cm), including 50 cm and 100 cm at far zoom (E8).
pub fn grid_step_cm(zoom: f32) -> f64 {
    if zoom > 12.0 {
        1.0
    } else if zoom > 4.0 {
        5.0
    } else if zoom > 1.6 {
        10.0
    } else if zoom > 0.7 {
        25.0
    } else if zoom > 0.45 {
        50.0
    } else {
        100.0
    }
}

/// Draw adaptive metric grid with major/minor lines, origin axes, and optional snap dots (E4/E8).
pub fn paint_grid(ctx: &CanvasCtx<'_>, snap_enabled: bool, snap_step_cm: f64) -> f64 {
    let pal = ctx.palette;
    ctx.painter.rect_filled(ctx.rect, 0.0, pal.canvas_bg);

    let step_cm = grid_step_cm(ctx.zoom);
    let major_every: i32 = if (step_cm - 1.0).abs() < 1e-6 || (step_cm - 10.0).abs() < 1e-6 {
        5
    } else {
        4
    };

    let w_tl = ctx.screen_to_world(ctx.rect.min);
    let w_br = ctx.screen_to_world(ctx.rect.max);
    let gx0 = (w_tl.x / step_cm).floor() as i32;
    let gx1 = (w_br.x / step_cm).ceil() as i32;
    let gy0 = (w_br.y / step_cm).floor() as i32;
    let gy1 = (w_tl.y / step_cm).ceil() as i32;

    let minor_stroke = Stroke::new(1.0, pal.grid_minor);
    let major_stroke = Stroke::new(1.2, pal.grid_major);
    let axis_x_stroke = Stroke::new(1.6, pal.grid_axis_x);
    let axis_y_stroke = Stroke::new(1.6, pal.grid_axis_y);

    for gx in gx0..=gx1 {
        let x = (gx as f64) * step_cm;
        let sx = ctx.world_to_screen(x, 0.0).x;
        let stroke = if gx == 0 {
            axis_y_stroke
        } else if gx.rem_euclid(major_every) == 0 {
            major_stroke
        } else {
            minor_stroke
        };
        ctx.painter.line_segment(
            [Pos2::new(sx, ctx.rect.min.y), Pos2::new(sx, ctx.rect.max.y)],
            stroke,
        );
    }
    for gy in gy0..=gy1 {
        let y = (gy as f64) * step_cm;
        let sy = ctx.world_to_screen(0.0, y).y;
        let stroke = if gy == 0 {
            axis_x_stroke
        } else if gy.rem_euclid(major_every) == 0 {
            major_stroke
        } else {
            minor_stroke
        };
        ctx.painter.line_segment(
            [Pos2::new(ctx.rect.min.x, sy), Pos2::new(ctx.rect.max.x, sy)],
            stroke,
        );
    }

    // Draw world snap dots when grid snap is active and spacing >= 8 px (E4)
    if snap_enabled && snap_step_cm > 0.0 {
        let px_spacing = (snap_step_cm as f32) * ctx.zoom;
        if px_spacing >= 8.0 {
            let sx0 = (w_tl.x / snap_step_cm).floor() as i32;
            let sx1 = (w_br.x / snap_step_cm).ceil() as i32;
            let sy0 = (w_br.y / snap_step_cm).floor() as i32;
            let sy1 = (w_tl.y / snap_step_cm).ceil() as i32;
            let count = ((sx1 - sx0 + 1).max(0) as i64) * ((sy1 - sy0 + 1).max(0) as i64);
            if count <= 3500 {
                for ix in sx0..=sx1 {
                    let wx = ix as f64 * snap_step_cm;
                    let sx = ctx.world_to_screen(wx, 0.0).x;
                    for iy in sy0..=sy1 {
                        let wy = iy as f64 * snap_step_cm;
                        let sy = ctx.world_to_screen(0.0, wy).y;
                        ctx.painter
                            .circle_filled(Pos2::new(sx, sy), 1.35, pal.snap_dot);
                    }
                }
            }
        }
    }

    step_cm
}

/// Draw a dashed screen-space line segment with optional animated phase offset.
pub fn paint_dashed_segment_phase(
    painter: &egui::Painter,
    a: Pos2,
    b: Pos2,
    dash_px: f32,
    gap_px: f32,
    phase_px: f32,
    stroke: Stroke,
) {
    let delta = b - a;
    let len = delta.length();
    if len < 0.5 {
        return;
    }
    let dir = delta / len;
    let step = (dash_px + gap_px).max(2.0);
    let mut t = -(phase_px.rem_euclid(step));
    while t < len {
        let t_start = t.max(0.0);
        let t_end = (t + dash_px).min(len);
        if t_end > t_start {
            painter.line_segment([a + dir * t_start, a + dir * t_end], stroke);
        }
        t += step;
    }
}

pub fn paint_dashed_segment(
    painter: &egui::Painter,
    a: Pos2,
    b: Pos2,
    dash_px: f32,
    gap_px: f32,
    stroke: Stroke,
) {
    paint_dashed_segment_phase(painter, a, b, dash_px, gap_px, 0.0, stroke);
}

/// Fill any simple (possibly concave) polygon using ear-clipping triangulation.
pub fn paint_filled_polygon(painter: &egui::Painter, screen_pts: &[Pos2], color: Color32) {
    if screen_pts.len() < 3 {
        return;
    }
    let vec_pts: Vec<Vec2> = screen_pts
        .iter()
        .map(|p| Vec2::new(p.x as f64, p.y as f64))
        .collect();
    let tris = triangulate_polygon_earclip(&vec_pts);
    if tris.is_empty() {
        return;
    }
    let mut mesh = egui::Mesh::default();
    mesh.vertices.reserve(screen_pts.len());
    for &p in screen_pts {
        mesh.colored_vertex(p, color);
    }
    mesh.indices.reserve(tris.len() * 3);
    for [a, b, c] in tris {
        mesh.add_triangle(a as u32, b as u32, c as u32);
    }
    painter.add(egui::Shape::mesh(mesh));
}

/// Draw a directional chevron arrow at the midpoint of a screen-space polyline.
pub fn paint_polyline_direction_arrow(
    painter: &egui::Painter,
    pts: &[Pos2],
    reverse: bool,
    color: Color32,
) {
    if pts.len() < 2 {
        return;
    }
    let mut total = 0.0_f32;
    for w in pts.windows(2) {
        total += w[0].distance(w[1]);
    }
    if total < 14.0 {
        return;
    }
    let half = total * 0.5;
    let mut acc = 0.0_f32;
    for w in pts.windows(2) {
        let seg = w[0].distance(w[1]);
        if acc + seg >= half && seg > 1e-3 {
            let t = (half - acc) / seg;
            let mid = Pos2::new(
                w[0].x + (w[1].x - w[0].x) * t,
                w[0].y + (w[1].y - w[0].y) * t,
            );
            let mut dir = (w[1] - w[0]).normalized();
            if reverse {
                dir = -dir;
            }
            let perp = EguiVec2::new(-dir.y, dir.x);
            let tip = mid + dir * 6.0;
            let left = mid - dir * 4.5 + perp * 4.5;
            let right = mid - dir * 4.5 - perp * 4.5;
            let stroke = Stroke::new(2.0, color);
            painter.line_segment([left, tip], stroke);
            painter.line_segment([right, tip], stroke);
            break;
        }
        acc += seg;
    }
}

/// Draw a diamond marker (used for curve control vertices to distinguish from square anchors).
pub fn paint_diamond(
    painter: &egui::Painter,
    center: Pos2,
    radius: f32,
    fill: Color32,
    stroke: Stroke,
) {
    let pts = vec![
        Pos2::new(center.x, center.y - radius),
        Pos2::new(center.x + radius, center.y),
        Pos2::new(center.x, center.y + radius),
        Pos2::new(center.x - radius, center.y),
    ];
    painter.add(egui::Shape::convex_polygon(pts, fill, stroke));
}

/// Measure text with `layout_no_wrap` and draw a pill clamped inside `canvas_rect` (E8).
#[allow(clippy::too_many_arguments)]
pub fn paint_clamped_pill(
    painter: &egui::Painter,
    canvas_rect: Rect,
    anchor: Pos2,
    text: impl Into<String>,
    font: egui::FontId,
    text_color: Color32,
    bg_color: Color32,
    border_color: Color32,
) -> Rect {
    let galley = painter.layout_no_wrap(text.into(), font, text_color);
    let pad = EguiVec2::new(8.0, 4.0);
    let size = galley.size() + pad * 2.0;
    let margin = 6.0;
    let min_x = anchor.x.clamp(
        canvas_rect.min.x + margin,
        (canvas_rect.max.x - size.x - margin).max(canvas_rect.min.x + margin),
    );
    let min_y = anchor.y.clamp(
        canvas_rect.min.y + margin,
        (canvas_rect.max.y - size.y - margin).max(canvas_rect.min.y + margin),
    );
    let pill = Rect::from_min_size(Pos2::new(min_x, min_y), size);
    painter.rect_filled(pill, 4.0, bg_color);
    painter.rect_stroke(
        pill,
        4.0,
        Stroke::new(1.0, border_color),
        egui::StrokeKind::Middle,
    );
    painter.galley(pill.min + pad, galley, text_color);
    pill
}
