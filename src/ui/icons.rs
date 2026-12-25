use eframe::egui::{
    self, Color32, CornerRadius, FontId, Pos2, Rect, Response, Sense, Stroke, Ui, Vec2,
    epaint::{CubicBezierShape, PathShape},
};

use crate::ui::theme;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IconKind {
    // 2D Editor tools
    Select,
    Vertex,
    Split,
    Curve,
    SewLine,
    Sew,
    Weight,
    Patch,
    // App & Simulation controls
    Undo,
    Redo,
    Play,
    Pause,
    Step,
    Reset,
    Fit,
    // Status & Inspector
    Info,
    Success,
    Warning,
    Error,
    Close,
    Edit,
    Refresh,
    SeamSymmetry,
    ChevronRight,
    ChevronDown,
    Dot,
}

/// Paint a crisp vector icon into `rect` using `painter` (no font glyphs — never shows □ tofu squares).
pub fn paint_icon(painter: &egui::Painter, rect: Rect, kind: IconKind, color: Color32) {
    let p = |u: f32, v: f32| -> Pos2 {
        Pos2::new(
            rect.min.x + rect.width() * u,
            rect.min.y + rect.height() * v,
        )
    };
    let s = rect.width().min(rect.height());
    let sw = (s * 0.115).clamp(1.25, 2.2);
    let thin = (s * 0.085).clamp(1.0, 1.7);
    let stroke = Stroke::new(sw, color);
    let thin_stroke = Stroke::new(thin, color);

    match kind {
        IconKind::Select => {
            // Classic CAD pointer arrow
            let pts = vec![
                p(0.22, 0.12),
                p(0.22, 0.84),
                p(0.42, 0.66),
                p(0.56, 0.90),
                p(0.68, 0.84),
                p(0.54, 0.60),
                p(0.80, 0.58),
            ];
            painter.add(PathShape::convex_polygon(
                pts.clone(),
                color.gamma_multiply(0.28),
                Stroke::NONE,
            ));
            painter.add(PathShape::closed_line(pts, Stroke::new(thin, color)));
        }
        IconKind::Vertex => {
            // Polyline with 3 vertex squares; center vertex highlighted
            let a = p(0.16, 0.78);
            let b = p(0.50, 0.24);
            let c = p(0.84, 0.72);
            painter.line_segment([a, b], thin_stroke);
            painter.line_segment([b, c], thin_stroke);
            let node_r = s * 0.13;
            for pt in [a, c] {
                let r = Rect::from_center_size(pt, Vec2::splat(node_r * 2.0));
                painter.rect_stroke(r, 1.5, thin_stroke, egui::StrokeKind::Middle);
            }
            let r_mid = Rect::from_center_size(b, Vec2::splat(node_r * 2.3));
            painter.rect_filled(r_mid, 2.0, color);
        }
        IconKind::Split => {
            // Edge split into two segments with diagonal cut / shear gap
            painter.line_segment([p(0.10, 0.50), p(0.38, 0.50)], stroke);
            painter.line_segment([p(0.62, 0.50), p(0.90, 0.50)], stroke);
            // Cut slash & scissors rings
            painter.line_segment([p(0.36, 0.18), p(0.64, 0.82)], stroke);
            painter.line_segment([p(0.64, 0.18), p(0.36, 0.82)], thin_stroke);
            painter.circle_filled(p(0.50, 0.50), s * 0.09, color);
        }
        IconKind::Curve => {
            // Smooth cubic curve with control point & handle
            let bez = CubicBezierShape::from_points_stroke(
                [p(0.14, 0.78), p(0.20, 0.16), p(0.80, 0.84), p(0.86, 0.22)],
                false,
                Color32::TRANSPARENT,
                stroke,
            );
            painter.add(bez);
            // Control point at mid-curve & endpoints
            painter.circle_filled(p(0.14, 0.78), s * 0.09, color);
            painter.circle_filled(p(0.86, 0.22), s * 0.09, color);
            painter.circle_stroke(p(0.50, 0.50), s * 0.12, thin_stroke);
        }
        IconKind::SewLine => {
            // Dashed internal sew line with anchor dots
            for i in 0..4 {
                let t0 = 0.16 + i as f32 * 0.19;
                let t1 = (t0 + 0.11).min(0.84);
                painter.line_segment([p(t0, 1.0 - t0), p(t1, 1.0 - t1)], Stroke::new(sw, color));
            }
            painter.circle_filled(p(0.16, 0.84), s * 0.10, color);
            painter.circle_filled(p(0.84, 0.16), s * 0.10, color);
        }
        IconKind::Sew => {
            // Two fabric edges stitched together by horizontal stitch rungs
            painter.line_segment([p(0.22, 0.14), p(0.22, 0.86)], stroke);
            painter.line_segment([p(0.78, 0.14), p(0.78, 0.86)], stroke);
            for y in [0.26, 0.50, 0.74] {
                painter.line_segment([p(0.22, y), p(0.78, y)], thin_stroke);
                painter.circle_filled(p(0.22, y), s * 0.065, color);
                painter.circle_filled(p(0.78, y), s * 0.065, color);
            }
        }
        IconKind::Weight => {
            // Top handle ring + trapezoid weight body
            painter.circle_stroke(p(0.50, 0.24), s * 0.13, thin_stroke);
            let body = vec![p(0.30, 0.38), p(0.70, 0.38), p(0.84, 0.86), p(0.16, 0.86)];
            painter.add(PathShape::convex_polygon(
                body.clone(),
                color.gamma_multiply(0.30),
                Stroke::NONE,
            ));
            painter.add(PathShape::closed_line(body, stroke));
        }
        IconKind::Patch => {
            // Rectangular reinforcement patch with Box-X stitching
            let r = Rect::from_min_max(p(0.14, 0.20), p(0.86, 0.80));
            painter.rect_filled(r, 2.0, color.gamma_multiply(0.18));
            painter.rect_stroke(r, 2.0, stroke, egui::StrokeKind::Middle);
            painter.line_segment([r.left_top(), r.right_bottom()], thin_stroke);
            painter.line_segment([r.right_top(), r.left_bottom()], thin_stroke);
        }
        IconKind::Undo => {
            // Curved arrow pointing left (counter-clockwise)
            let arc_pts = [
                p(0.22, 0.42),
                p(0.42, 0.28),
                p(0.68, 0.32),
                p(0.80, 0.50),
                p(0.74, 0.72),
                p(0.50, 0.78),
            ];
            painter.add(PathShape::line(arc_pts.to_vec(), stroke));
            // Arrowhead at (0.22, 0.42)
            painter.line_segment([p(0.20, 0.43), p(0.36, 0.20)], stroke);
            painter.line_segment([p(0.20, 0.43), p(0.44, 0.50)], stroke);
        }
        IconKind::Redo => {
            // Curved arrow pointing right (clockwise)
            let arc_pts = [
                p(0.78, 0.42),
                p(0.58, 0.28),
                p(0.32, 0.32),
                p(0.20, 0.50),
                p(0.26, 0.72),
                p(0.50, 0.78),
            ];
            painter.add(PathShape::line(arc_pts.to_vec(), stroke));
            // Arrowhead at (0.78, 0.42)
            painter.line_segment([p(0.80, 0.43), p(0.64, 0.20)], stroke);
            painter.line_segment([p(0.80, 0.43), p(0.56, 0.50)], stroke);
        }
        IconKind::Play => {
            let tri = vec![p(0.26, 0.16), p(0.84, 0.50), p(0.26, 0.84)];
            painter.add(PathShape::convex_polygon(tri, color, Stroke::NONE));
        }
        IconKind::Pause => {
            let r1 = Rect::from_min_max(p(0.22, 0.18), p(0.42, 0.82));
            let r2 = Rect::from_min_max(p(0.58, 0.18), p(0.78, 0.82));
            painter.rect_filled(r1, 1.5, color);
            painter.rect_filled(r2, 1.5, color);
        }
        IconKind::Step => {
            let tri = vec![p(0.18, 0.20), p(0.62, 0.50), p(0.18, 0.80)];
            painter.add(PathShape::convex_polygon(tri, color, Stroke::NONE));
            let bar = Rect::from_min_max(p(0.68, 0.20), p(0.82, 0.80));
            painter.rect_filled(bar, 1.2, color);
        }
        IconKind::Reset => {
            // Circular counter-clockwise arrow
            let c = p(0.52, 0.52);
            let r = s * 0.32;
            let mut pts = Vec::with_capacity(14);
            for i in 0..=12 {
                // From -140 deg to +140 deg clockwise (leaving gap at top-left)
                let ang = (-130.0_f32 + i as f32 * 23.0).to_radians();
                pts.push(Pos2::new(c.x + ang.cos() * r, c.y + ang.sin() * r));
            }
            painter.add(PathShape::line(pts, stroke));
            let tip = Pos2::new(
                c.x + (-130.0_f32).to_radians().cos() * r,
                c.y + (-130.0_f32).to_radians().sin() * r,
            );
            painter.line_segment([tip, tip + Vec2::new(-s * 0.04, -s * 0.20)], stroke);
            painter.line_segment([tip, tip + Vec2::new(s * 0.20, -s * 0.03)], stroke);
        }
        IconKind::Refresh => {
            // Circular clockwise arrow
            let c = p(0.50, 0.50);
            let r = s * 0.32;
            let mut pts = Vec::with_capacity(14);
            for i in 0..=12 {
                let ang = (-45.0_f32 + i as f32 * 22.0).to_radians();
                pts.push(Pos2::new(c.x + ang.cos() * r, c.y + ang.sin() * r));
            }
            painter.add(PathShape::line(pts, stroke));
            let tip = Pos2::new(
                c.x + (-45.0_f32).to_radians().cos() * r,
                c.y + (-45.0_f32).to_radians().sin() * r,
            );
            painter.line_segment([tip, tip + Vec2::new(s * 0.02, -s * 0.20)], stroke);
            painter.line_segment([tip, tip + Vec2::new(-s * 0.20, s * 0.02)], stroke);
        }
        IconKind::Fit => {
            // Four corner viewfinder brackets
            let m = 0.16;
            let l = 0.22;
            // TL
            painter.line_segment([p(m, m + l), p(m, m)], stroke);
            painter.line_segment([p(m, m), p(m + l, m)], stroke);
            // TR
            painter.line_segment([p(1.0 - m - l, m), p(1.0 - m, m)], stroke);
            painter.line_segment([p(1.0 - m, m), p(1.0 - m, m + l)], stroke);
            // BR
            painter.line_segment([p(1.0 - m, 1.0 - m - l), p(1.0 - m, 1.0 - m)], stroke);
            painter.line_segment([p(1.0 - m, 1.0 - m), p(1.0 - m - l, 1.0 - m)], stroke);
            // BL
            painter.line_segment([p(m + l, 1.0 - m), p(m, 1.0 - m)], stroke);
            painter.line_segment([p(m, 1.0 - m), p(m, 1.0 - m - l)], stroke);
            painter.circle_filled(p(0.50, 0.50), s * 0.08, color);
        }
        IconKind::Info => {
            painter.circle_stroke(p(0.50, 0.50), s * 0.39, thin_stroke);
            painter.circle_filled(p(0.50, 0.30), s * 0.065, color);
            painter.line_segment([p(0.50, 0.44), p(0.50, 0.72)], stroke);
        }
        IconKind::Success => {
            painter.add(PathShape::line(
                vec![p(0.18, 0.54), p(0.42, 0.78), p(0.84, 0.26)],
                Stroke::new((sw * 1.15).min(2.6), color),
            ));
        }
        IconKind::Warning => {
            let tri = vec![p(0.50, 0.14), p(0.88, 0.84), p(0.12, 0.84)];
            painter.add(PathShape::closed_line(tri, thin_stroke));
            painter.line_segment([p(0.50, 0.36), p(0.50, 0.60)], stroke);
            painter.circle_filled(p(0.50, 0.72), s * 0.065, color);
        }
        IconKind::Error => {
            painter.circle_stroke(p(0.50, 0.50), s * 0.39, thin_stroke);
            painter.line_segment([p(0.34, 0.34), p(0.66, 0.66)], stroke);
            painter.line_segment([p(0.66, 0.34), p(0.34, 0.66)], stroke);
        }
        IconKind::Close => {
            painter.line_segment([p(0.24, 0.24), p(0.76, 0.76)], stroke);
            painter.line_segment([p(0.76, 0.24), p(0.24, 0.76)], stroke);
        }
        IconKind::Edit => {
            // Angled pencil
            let pts = vec![
                p(0.66, 0.16),
                p(0.84, 0.34),
                p(0.36, 0.82),
                p(0.16, 0.86),
                p(0.20, 0.66),
            ];
            painter.add(PathShape::closed_line(pts, thin_stroke));
            painter.line_segment([p(0.56, 0.26), p(0.74, 0.44)], thin_stroke);
        }
        IconKind::SeamSymmetry => {
            // Vertical dashed axis with mirrored curves on left & right
            for i in 0..4 {
                let y0 = 0.12 + i as f32 * 0.22;
                painter.line_segment([p(0.50, y0), p(0.50, (y0 + 0.11).min(0.88))], thin_stroke);
            }
            let left_arc = CubicBezierShape::from_points_stroke(
                [p(0.34, 0.20), p(0.12, 0.40), p(0.12, 0.60), p(0.34, 0.80)],
                false,
                Color32::TRANSPARENT,
                stroke,
            );
            let right_arc = CubicBezierShape::from_points_stroke(
                [p(0.66, 0.20), p(0.88, 0.40), p(0.88, 0.60), p(0.66, 0.80)],
                false,
                Color32::TRANSPARENT,
                stroke,
            );
            painter.add(left_arc);
            painter.add(right_arc);
        }
        IconKind::ChevronRight => {
            painter.add(PathShape::line(
                vec![p(0.34, 0.20), p(0.68, 0.50), p(0.34, 0.80)],
                stroke,
            ));
        }
        IconKind::ChevronDown => {
            painter.add(PathShape::line(
                vec![p(0.20, 0.34), p(0.50, 0.68), p(0.80, 0.34)],
                stroke,
            ));
        }
        IconKind::Dot => {
            painter.circle_filled(p(0.50, 0.50), s * 0.28, color);
        }
    }
}

/// Allocate and paint an inline non-interactive vector icon.
pub fn icon_inline(ui: &mut Ui, kind: IconKind, size: f32, color: Color32) -> Response {
    let (rect, resp) = ui.allocate_exact_size(Vec2::splat(size), Sense::hover());
    if ui.is_rect_visible(rect) {
        paint_icon(ui.painter(), rect, kind, color);
    }
    resp
}

/// Square or compact vector icon-only button (for Undo, Redo, Reset, Close, etc.).
pub fn icon_button(ui: &mut Ui, kind: IconKind, button_size: Vec2) -> Response {
    let (rect, resp) = ui.allocate_exact_size(button_size, Sense::click());
    if ui.is_rect_visible(rect) {
        let visuals = ui.style().interact(&resp);
        let fill = if resp.hovered() || resp.is_pointer_button_down_on() {
            visuals.bg_fill
        } else {
            ui.visuals().widgets.inactive.weak_bg_fill
        };
        let stroke = if resp.hovered() || resp.has_focus() {
            visuals.bg_stroke
        } else {
            ui.visuals().widgets.inactive.bg_stroke
        };
        ui.painter().rect(
            rect,
            CornerRadius::same(5),
            fill,
            stroke,
            egui::StrokeKind::Inside,
        );
        let icon_dim = (button_size.x.min(button_size.y) - 8.0).max(10.0);
        let icon_rect = Rect::from_center_size(rect.center(), Vec2::splat(icon_dim));
        paint_icon(ui.painter(), icon_rect, kind, visuals.text_color());
    }
    resp
}

/// Button with a crisp vector icon on the left and text label on the right.
pub fn icon_text_button(ui: &mut Ui, kind: IconKind, label: &str, selected: bool) -> Response {
    let font_id = egui::TextStyle::Button.resolve(ui.style());
    let text_color_preview = ui.visuals().text_color();
    let galley = ui
        .painter()
        .layout_no_wrap(label.to_owned(), font_id, text_color_preview);
    let icon_size = 13.5_f32;
    let gap = if label.is_empty() { 0.0 } else { 5.0 };
    let pad = Vec2::new(8.0, 4.0);
    let total = Vec2::new(
        pad.x * 2.0 + icon_size + gap + galley.size().x,
        (galley.size().y.max(icon_size) + pad.y * 2.0).max(24.0),
    );
    let (rect, resp) = ui.allocate_exact_size(total, Sense::click());
    if ui.is_rect_visible(rect) {
        let visuals = ui.style().interact_selectable(&resp, selected);
        let pal = theme::palette(ui);
        let (fill, stroke, fg) = if selected {
            (
                pal.accent
                    .gamma_multiply(if pal.dark { 0.22 } else { 0.16 }),
                Stroke::new(1.2, pal.accent),
                if pal.dark {
                    pal.accent_soft
                } else {
                    pal.accent
                },
            )
        } else if resp.hovered() {
            (visuals.bg_fill, visuals.bg_stroke, visuals.text_color())
        } else {
            (
                ui.visuals().widgets.inactive.weak_bg_fill,
                ui.visuals().widgets.inactive.bg_stroke,
                visuals.text_color(),
            )
        };
        ui.painter().rect(
            rect,
            CornerRadius::same(5),
            fill,
            stroke,
            egui::StrokeKind::Inside,
        );

        let icon_rect = Rect::from_center_size(
            Pos2::new(rect.min.x + pad.x + icon_size * 0.5, rect.center().y),
            Vec2::splat(icon_size),
        );
        paint_icon(ui.painter(), icon_rect, kind, fg);

        if !label.is_empty() {
            let text_galley = ui.painter().layout_no_wrap(
                label.to_owned(),
                egui::TextStyle::Button.resolve(ui.style()),
                fg,
            );
            let text_pos = Pos2::new(
                icon_rect.max.x + gap,
                rect.center().y - text_galley.size().y * 0.5,
            );
            ui.painter().galley(text_pos, text_galley, fg);
        }
    }
    resp
}

/// 2D CAD tool-strip button: crisp keycap badge (`1`–`8`) + vector icon + optional label.
pub fn tool_strip_button(
    ui: &mut Ui,
    key_num: u8,
    kind: IconKind,
    label: &str,
    compact: bool,
    selected: bool,
) -> Response {
    let pal = theme::palette(ui);
    let badge_w = 13.0_f32;
    let icon_size = 14.0_f32;
    let pad_x = 6.0_f32;
    let height = 25.0_f32;

    let label_font = FontId::proportional(12.0);
    let label_galley = if compact {
        None
    } else {
        Some(
            ui.painter()
                .layout_no_wrap(label.to_owned(), label_font.clone(), pal.text_primary),
        )
    };
    let label_w = label_galley
        .as_ref()
        .map(|g| g.size().x + 5.0)
        .unwrap_or(0.0);
    let total_w = pad_x * 2.0 + badge_w + 4.0 + icon_size + label_w;

    let (rect, resp) = ui.allocate_exact_size(Vec2::new(total_w, height), Sense::click());
    if ui.is_rect_visible(rect) {
        let visuals = ui.style().interact_selectable(&resp, selected);
        let (fill, stroke, fg, badge_bg, badge_fg) = if selected {
            (
                pal.accent
                    .gamma_multiply(if pal.dark { 0.24 } else { 0.16 }),
                Stroke::new(1.3, pal.accent),
                if pal.dark {
                    pal.text_primary
                } else {
                    pal.accent
                },
                pal.accent,
                if pal.dark {
                    Color32::from_rgb(12, 18, 28)
                } else {
                    Color32::WHITE
                },
            )
        } else if resp.hovered() {
            (
                visuals.bg_fill,
                Stroke::new(1.0, pal.accent.gamma_multiply(0.55)),
                visuals.text_color(),
                pal.pill_border.gamma_multiply(0.7),
                pal.text_primary,
            )
        } else {
            (
                ui.visuals().widgets.inactive.weak_bg_fill,
                ui.visuals().widgets.inactive.bg_stroke,
                pal.text_primary.gamma_multiply(0.9),
                pal.pill_border.gamma_multiply(0.45),
                pal.text_muted,
            )
        };

        ui.painter().rect(
            rect,
            CornerRadius::same(5),
            fill,
            stroke,
            egui::StrokeKind::Inside,
        );

        // Keycap badge
        let badge_rect = Rect::from_center_size(
            Pos2::new(rect.min.x + pad_x + badge_w * 0.5, rect.center().y),
            Vec2::new(badge_w, 14.0),
        );
        ui.painter()
            .rect_filled(badge_rect, CornerRadius::same(3), badge_bg);
        ui.painter().text(
            badge_rect.center(),
            egui::Align2::CENTER_CENTER,
            key_num.to_string(),
            FontId::monospace(9.5),
            badge_fg,
        );

        // Vector icon
        let icon_rect = Rect::from_center_size(
            Pos2::new(badge_rect.max.x + 4.0 + icon_size * 0.5, rect.center().y),
            Vec2::splat(icon_size),
        );
        paint_icon(
            ui.painter(),
            icon_rect,
            kind,
            if selected { pal.accent } else { fg },
        );

        // Text label
        if let Some(g) = label_galley {
            let g_colored = ui
                .painter()
                .layout_no_wrap(label.to_owned(), label_font, fg);
            let pos = Pos2::new(icon_rect.max.x + 5.0, rect.center().y - g.size().y * 0.5);
            ui.painter().galley(pos, g_colored, fg);
        }
    }
    resp
}
