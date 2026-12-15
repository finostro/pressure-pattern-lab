use eframe::egui::{self, Color32, FontId, TextStyle};

/// Semantic color palette for Pressure Pattern Lab (supports both Dark and Light themes).
pub struct Palette {
    pub dark: bool,
    pub panel_fill: Color32,
    pub accent: Color32,
    pub accent_soft: Color32,
    pub ok: Color32,
    pub warn: Color32,
    pub err: Color32,
    pub err_banner_bg: Color32,
    pub err_banner_fg: Color32,
    pub info: Color32,
    pub text_primary: Color32,
    pub text_muted: Color32,
    pub text_weak: Color32,
    // 2D Canvas
    pub canvas_bg: Color32,
    pub grid_minor: Color32,
    pub grid_major: Color32,
    pub grid_axis_x: Color32,
    pub grid_axis_y: Color32,
    pub snap_dot: Color32,
    pub piece_fill: Color32,
    pub piece_stroke: Color32,
    pub piece_hover: Color32,
    pub piece_selected: Color32,
    pub piece_multi_selected: Color32,
    pub hole_fill: Color32,
    pub hole_stroke: Color32,
    pub seam_default: Color32,
    pub seam_highlight: Color32,
    pub seam_highlight_glow: Color32,
    pub seam_pending: Color32,
    pub seam_link: Color32,
    pub curve_point: Color32,
    pub snap_guide: Color32,
    pub weight: Color32,
    pub weight_stroke: Color32,
    pub cut_line: Color32,
    pub notch: Color32,
    pub divider_wall: Color32,
    pub internal_line: Color32,
    pub internal_line_preview: Color32,
    pub vertex_fill: Color32,
    pub vertex_stroke: Color32,
    pub vertex_selected_fill: Color32,
    pub vertex_selected_ring: Color32,
    pub seam_sym_badge: Color32,
    pub handle_fill: Color32,
    pub handle_stroke: Color32,
    pub pill_bg: Color32,
    pub pill_border: Color32,
    pub pill_text: Color32,
    pub box_select_fill: Color32,
    pub box_select_stroke: Color32,
    pub sparkline_bg: Color32,
    pub sparkline_grid: Color32,
    pub sparkline_pmax: Color32,
    pub sparkline_bend: Color32,
    // 3D Viewport
    pub vp_bg_top: [f32; 3],
    pub vp_bg_bottom: [f32; 3],
    pub vp_wire: [f32; 4],
    pub vp_xray_wire: [f32; 4],
    pub vp_grid_minor: [f32; 3],
    pub vp_grid_major: [f32; 3],
    pub vp_hud_bg: Color32,
    pub vp_hud_border: Color32,
    pub vp_selection_outline: [f32; 3],
    pub vp_hover_outline: [f32; 3],
    pub axis_x: Color32,
    pub axis_x_hl: Color32,
    pub axis_y: Color32,
    pub axis_y_hl: Color32,
    pub axis_z: Color32,
    pub axis_z_hl: Color32,
}

pub const DARK: Palette = Palette {
    dark: true,
    panel_fill: Color32::from_rgb(20, 23, 30),
    accent: Color32::from_rgb(56, 189, 248),
    accent_soft: Color32::from_rgb(147, 197, 253),
    ok: Color32::from_rgb(52, 211, 153),
    warn: Color32::from_rgb(251, 191, 36),
    err: Color32::from_rgb(248, 113, 113),
    err_banner_bg: Color32::from_rgb(185, 28, 28),
    err_banner_fg: Color32::from_rgb(254, 242, 242),
    info: Color32::from_rgb(148, 163, 184),
    text_primary: Color32::from_rgb(226, 232, 240),
    text_muted: Color32::from_rgb(148, 163, 184),
    text_weak: Color32::from_rgb(115, 130, 152),
    // 2D Canvas
    canvas_bg: Color32::from_rgb(22, 26, 34),
    grid_minor: Color32::from_rgb(42, 48, 62),
    grid_major: Color32::from_rgb(64, 73, 94),
    grid_axis_x: Color32::from_rgb(180, 72, 72),
    grid_axis_y: Color32::from_rgb(72, 160, 108),
    snap_dot: Color32::from_rgb(86, 98, 124),
    piece_fill: Color32::from_rgba_premultiplied(38, 52, 74, 150),
    piece_stroke: Color32::from_rgb(125, 150, 185),
    piece_hover: Color32::from_rgb(147, 197, 253),
    piece_selected: Color32::from_rgb(56, 189, 248),
    piece_multi_selected: Color32::from_rgb(96, 165, 250),
    hole_fill: Color32::from_rgba_premultiplied(12, 15, 21, 180),
    hole_stroke: Color32::from_rgb(244, 114, 182),
    seam_default: Color32::from_rgb(168, 85, 247),
    seam_highlight: Color32::from_rgb(34, 211, 238),
    seam_highlight_glow: Color32::from_rgba_premultiplied(12, 74, 90, 90),
    seam_pending: Color32::from_rgb(245, 158, 11),
    seam_link: Color32::from_rgb(148, 163, 184),
    curve_point: Color32::from_rgb(192, 132, 252),
    snap_guide: Color32::from_rgb(52, 211, 153),
    weight: Color32::from_rgb(251, 146, 60),
    weight_stroke: Color32::from_rgb(254, 215, 170),
    cut_line: Color32::from_rgb(148, 163, 184),
    notch: Color32::from_rgb(248, 250, 252),
    divider_wall: Color32::from_rgb(251, 146, 60),
    internal_line: Color32::from_rgb(52, 211, 153),
    internal_line_preview: Color32::from_rgb(245, 158, 11),
    vertex_fill: Color32::from_rgb(226, 232, 240),
    vertex_stroke: Color32::from_rgb(15, 23, 42),
    vertex_selected_fill: Color32::from_rgb(56, 189, 248),
    vertex_selected_ring: Color32::from_rgb(248, 250, 252),
    seam_sym_badge: Color32::from_rgb(45, 212, 191),
    handle_fill: Color32::from_rgb(56, 189, 248),
    handle_stroke: Color32::from_rgb(15, 23, 42),
    pill_bg: Color32::from_rgba_premultiplied(15, 19, 28, 220),
    pill_border: Color32::from_rgb(56, 70, 92),
    pill_text: Color32::from_rgb(226, 232, 240),
    box_select_fill: Color32::from_rgba_premultiplied(14, 48, 72, 65),
    box_select_stroke: Color32::from_rgb(56, 189, 248),
    sparkline_bg: Color32::from_rgb(16, 19, 26),
    sparkline_grid: Color32::from_rgb(38, 45, 58),
    sparkline_pmax: Color32::from_rgb(56, 189, 248),
    sparkline_bend: Color32::from_rgb(52, 211, 153),
    // 3D Viewport
    vp_bg_top: [0.065, 0.080, 0.115],
    vp_bg_bottom: [0.115, 0.135, 0.180],
    vp_wire: [0.08, 0.11, 0.16, 0.55],
    vp_xray_wire: [0.72, 0.80, 0.92, 0.35],
    vp_grid_minor: [0.22, 0.26, 0.34],
    vp_grid_major: [0.34, 0.40, 0.52],
    vp_hud_bg: Color32::from_rgba_premultiplied(16, 20, 28, 215),
    vp_hud_border: Color32::from_rgb(52, 62, 82),
    vp_selection_outline: [0.22, 0.74, 0.97],
    vp_hover_outline: [0.65, 0.85, 0.98],
    axis_x: Color32::from_rgb(239, 68, 68),
    axis_x_hl: Color32::from_rgb(254, 162, 162),
    axis_y: Color32::from_rgb(34, 197, 94),
    axis_y_hl: Color32::from_rgb(154, 248, 188),
    axis_z: Color32::from_rgb(59, 130, 246),
    axis_z_hl: Color32::from_rgb(165, 206, 255),
};

pub const LIGHT: Palette = Palette {
    dark: false,
    panel_fill: Color32::from_rgb(244, 246, 249),
    accent: Color32::from_rgb(3, 105, 161),
    accent_soft: Color32::from_rgb(2, 132, 199),
    ok: Color32::from_rgb(4, 120, 87),
    warn: Color32::from_rgb(180, 83, 9),
    err: Color32::from_rgb(185, 28, 28),
    err_banner_bg: Color32::from_rgb(185, 28, 28),
    err_banner_fg: Color32::from_rgb(255, 255, 255),
    info: Color32::from_rgb(51, 65, 85),
    text_primary: Color32::from_rgb(15, 23, 42),
    text_muted: Color32::from_rgb(71, 85, 105),
    text_weak: Color32::from_rgb(100, 116, 139),
    // 2D Canvas
    canvas_bg: Color32::from_rgb(248, 250, 252),
    grid_minor: Color32::from_rgb(218, 224, 234),
    grid_major: Color32::from_rgb(182, 194, 212),
    grid_axis_x: Color32::from_rgb(220, 38, 38),
    grid_axis_y: Color32::from_rgb(22, 163, 74),
    snap_dot: Color32::from_rgb(148, 163, 184),
    piece_fill: Color32::from_rgba_premultiplied(219, 234, 254, 160),
    piece_stroke: Color32::from_rgb(71, 85, 105),
    piece_hover: Color32::from_rgb(2, 132, 199),
    piece_selected: Color32::from_rgb(3, 105, 161),
    piece_multi_selected: Color32::from_rgb(37, 99, 235),
    hole_fill: Color32::from_rgba_premultiplied(226, 232, 240, 200),
    hole_stroke: Color32::from_rgb(190, 24, 93),
    seam_default: Color32::from_rgb(126, 34, 206),
    seam_highlight: Color32::from_rgb(8, 145, 178),
    seam_highlight_glow: Color32::from_rgba_premultiplied(6, 182, 212, 80),
    seam_pending: Color32::from_rgb(217, 119, 6),
    seam_link: Color32::from_rgb(100, 116, 139),
    curve_point: Color32::from_rgb(147, 51, 234),
    snap_guide: Color32::from_rgb(5, 150, 105),
    weight: Color32::from_rgb(234, 88, 12),
    weight_stroke: Color32::from_rgb(124, 45, 18),
    cut_line: Color32::from_rgb(100, 116, 139),
    notch: Color32::from_rgb(15, 23, 42),
    divider_wall: Color32::from_rgb(234, 88, 12),
    internal_line: Color32::from_rgb(4, 120, 87),
    internal_line_preview: Color32::from_rgb(217, 119, 6),
    vertex_fill: Color32::from_rgb(255, 255, 255),
    vertex_stroke: Color32::from_rgb(15, 23, 42),
    vertex_selected_fill: Color32::from_rgb(2, 132, 199),
    vertex_selected_ring: Color32::from_rgb(15, 23, 42),
    seam_sym_badge: Color32::from_rgb(13, 148, 136),
    handle_fill: Color32::from_rgb(3, 105, 161),
    handle_stroke: Color32::from_rgb(255, 255, 255),
    pill_bg: Color32::from_rgba_premultiplied(245, 247, 250, 235),
    pill_border: Color32::from_rgb(180, 192, 208),
    pill_text: Color32::from_rgb(15, 23, 42),
    box_select_fill: Color32::from_rgba_premultiplied(14, 116, 144, 45),
    box_select_stroke: Color32::from_rgb(3, 105, 161),
    sparkline_bg: Color32::from_rgb(236, 240, 246),
    sparkline_grid: Color32::from_rgb(203, 213, 225),
    sparkline_pmax: Color32::from_rgb(3, 105, 161),
    sparkline_bend: Color32::from_rgb(4, 120, 87),
    // 3D Viewport
    vp_bg_top: [0.84, 0.87, 0.92],
    vp_bg_bottom: [0.94, 0.96, 0.98],
    vp_wire: [0.15, 0.20, 0.28, 0.50],
    vp_xray_wire: [0.18, 0.25, 0.36, 0.35],
    vp_grid_minor: [0.76, 0.80, 0.86],
    vp_grid_major: [0.58, 0.64, 0.74],
    vp_hud_bg: Color32::from_rgba_premultiplied(244, 246, 249, 230),
    vp_hud_border: Color32::from_rgb(186, 198, 214),
    vp_selection_outline: [0.01, 0.41, 0.63],
    vp_hover_outline: [0.06, 0.56, 0.82],
    axis_x: Color32::from_rgb(220, 38, 38),
    axis_x_hl: Color32::from_rgb(248, 113, 113),
    axis_y: Color32::from_rgb(22, 163, 74),
    axis_y_hl: Color32::from_rgb(74, 222, 128),
    axis_z: Color32::from_rgb(37, 99, 235),
    axis_z_hl: Color32::from_rgb(96, 165, 250),
};

#[inline]
pub fn rgb_f32_to_color32(rgb: [f32; 3]) -> Color32 {
    Color32::from_rgb(
        (rgb[0].clamp(0.0, 1.0) * 255.0) as u8,
        (rgb[1].clamp(0.0, 1.0) * 255.0) as u8,
        (rgb[2].clamp(0.0, 1.0) * 255.0) as u8,
    )
}

#[inline]
pub fn palette(ui: &egui::Ui) -> &'static Palette {
    if ui.visuals().dark_mode {
        &DARK
    } else {
        &LIGHT
    }
}

#[inline]
pub fn palette_for_mode(dark: bool) -> &'static Palette {
    if dark { &DARK } else { &LIGHT }
}

/// Minimum small on-canvas font (>= 11 px at scale 1.0, scaled by egui's points system).
#[inline]
pub fn font_small() -> FontId {
    FontId::proportional(11.0)
}

#[inline]
pub fn font_mono_small() -> FontId {
    FontId::monospace(11.0)
}

#[inline]
pub fn font_label() -> FontId {
    FontId::proportional(12.0)
}

/// Apply Dark or Light visuals, modern surface hierarchy, crisp widget borders, and readable text sizes (>= 11 px) to egui.
pub fn apply(ctx: &egui::Context, dark: bool) {
    let pal = palette_for_mode(dark);
    let egui_theme = if dark {
        egui::Theme::Dark
    } else {
        egui::Theme::Light
    };
    ctx.set_theme(egui_theme);
    let mut visuals = if dark {
        egui::Visuals::dark()
    } else {
        egui::Visuals::light()
    };

    let radius_sm = egui::CornerRadius::same(5);
    let radius_md = egui::CornerRadius::same(7);
    visuals.panel_fill = pal.panel_fill;
    visuals.window_corner_radius = radius_md;
    visuals.menu_corner_radius = radius_sm;

    if dark {
        visuals.window_fill = Color32::from_rgb(25, 29, 38);
        visuals.faint_bg_color = Color32::from_rgb(27, 32, 42);
        visuals.extreme_bg_color = Color32::from_rgb(14, 17, 23);
        visuals.code_bg_color = Color32::from_rgb(30, 36, 48);
        visuals.window_stroke = egui::Stroke::new(1.0, Color32::from_rgb(52, 62, 82));

        visuals.widgets.noninteractive.bg_fill = Color32::from_rgb(26, 30, 40);
        visuals.widgets.noninteractive.weak_bg_fill = Color32::from_rgb(24, 28, 37);
        visuals.widgets.noninteractive.bg_stroke =
            egui::Stroke::new(1.0, Color32::from_rgb(44, 52, 68));
        visuals.widgets.noninteractive.fg_stroke = egui::Stroke::new(1.0, pal.text_primary);
        visuals.widgets.noninteractive.corner_radius = radius_sm;

        visuals.widgets.inactive.bg_fill = Color32::from_rgb(33, 39, 52);
        visuals.widgets.inactive.weak_bg_fill = Color32::from_rgb(29, 35, 46);
        visuals.widgets.inactive.bg_stroke =
            egui::Stroke::new(1.0, Color32::from_rgb(52, 63, 82));
        visuals.widgets.inactive.fg_stroke = egui::Stroke::new(1.0, pal.text_primary);
        visuals.widgets.inactive.corner_radius = radius_sm;

        visuals.widgets.hovered.bg_fill = Color32::from_rgb(43, 52, 69);
        visuals.widgets.hovered.weak_bg_fill = Color32::from_rgb(38, 46, 62);
        visuals.widgets.hovered.bg_stroke =
            egui::Stroke::new(1.0, pal.accent.gamma_multiply(0.75));
        visuals.widgets.hovered.fg_stroke = egui::Stroke::new(1.2, Color32::from_rgb(244, 248, 252));
        visuals.widgets.hovered.corner_radius = radius_sm;
        visuals.widgets.hovered.expansion = 0.0;

        visuals.widgets.active.bg_fill = Color32::from_rgb(30, 64, 96);
        visuals.widgets.active.weak_bg_fill = Color32::from_rgb(28, 56, 84);
        visuals.widgets.active.bg_stroke = egui::Stroke::new(1.2, pal.accent);
        visuals.widgets.active.fg_stroke = egui::Stroke::new(1.5, Color32::WHITE);
        visuals.widgets.active.corner_radius = radius_sm;
        visuals.widgets.active.expansion = 0.0;

        visuals.widgets.open.bg_fill = Color32::from_rgb(38, 46, 62);
        visuals.widgets.open.weak_bg_fill = Color32::from_rgb(35, 42, 56);
        visuals.widgets.open.bg_stroke = egui::Stroke::new(1.0, pal.accent.gamma_multiply(0.7));
        visuals.widgets.open.corner_radius = radius_sm;

        visuals.selection.bg_fill = pal.accent.gamma_multiply(0.26);
        visuals.selection.stroke = egui::Stroke::new(1.2, pal.accent);
    } else {
        visuals.window_fill = Color32::from_rgb(252, 253, 255);
        visuals.faint_bg_color = Color32::from_rgb(236, 240, 246);
        visuals.extreme_bg_color = Color32::from_rgb(255, 255, 255);
        visuals.code_bg_color = Color32::from_rgb(233, 238, 246);
        visuals.window_stroke = egui::Stroke::new(1.0, Color32::from_rgb(196, 206, 220));

        visuals.widgets.noninteractive.bg_fill = Color32::from_rgb(240, 243, 248);
        visuals.widgets.noninteractive.weak_bg_fill = Color32::from_rgb(244, 246, 249);
        visuals.widgets.noninteractive.bg_stroke =
            egui::Stroke::new(1.0, Color32::from_rgb(208, 216, 228));
        visuals.widgets.noninteractive.fg_stroke = egui::Stroke::new(1.0, pal.text_primary);
        visuals.widgets.noninteractive.corner_radius = radius_sm;

        visuals.widgets.inactive.bg_fill = Color32::from_rgb(232, 237, 244);
        visuals.widgets.inactive.weak_bg_fill = Color32::from_rgb(238, 242, 248);
        visuals.widgets.inactive.bg_stroke =
            egui::Stroke::new(1.0, Color32::from_rgb(196, 206, 220));
        visuals.widgets.inactive.fg_stroke = egui::Stroke::new(1.0, pal.text_primary);
        visuals.widgets.inactive.corner_radius = radius_sm;

        visuals.widgets.hovered.bg_fill = Color32::from_rgb(218, 228, 242);
        visuals.widgets.hovered.weak_bg_fill = Color32::from_rgb(225, 233, 245);
        visuals.widgets.hovered.bg_stroke =
            egui::Stroke::new(1.0, pal.accent.gamma_multiply(0.8));
        visuals.widgets.hovered.fg_stroke = egui::Stroke::new(1.2, pal.text_primary);
        visuals.widgets.hovered.corner_radius = radius_sm;
        visuals.widgets.hovered.expansion = 0.0;

        visuals.widgets.active.bg_fill = Color32::from_rgb(196, 224, 246);
        visuals.widgets.active.weak_bg_fill = Color32::from_rgb(206, 230, 248);
        visuals.widgets.active.bg_stroke = egui::Stroke::new(1.2, pal.accent);
        visuals.widgets.active.fg_stroke = egui::Stroke::new(1.5, pal.accent);
        visuals.widgets.active.corner_radius = radius_sm;
        visuals.widgets.active.expansion = 0.0;

        visuals.widgets.open.bg_fill = Color32::from_rgb(222, 232, 244);
        visuals.widgets.open.weak_bg_fill = Color32::from_rgb(228, 236, 246);
        visuals.widgets.open.bg_stroke = egui::Stroke::new(1.0, pal.accent);
        visuals.widgets.open.corner_radius = radius_sm;

        visuals.selection.bg_fill = pal.accent.gamma_multiply(0.18);
        visuals.selection.stroke = egui::Stroke::new(1.2, pal.accent);
    }

    ctx.set_visuals_of(egui_theme, visuals);

    ctx.all_styles_mut(|style| {
        style.spacing.item_spacing = egui::vec2(6.0, 5.0);
        style.spacing.button_padding = egui::vec2(8.0, 4.0);
        style.spacing.window_margin = egui::Margin::same(10);
        style.spacing.menu_margin = egui::Margin::same(6);
        style
            .text_styles
            .insert(TextStyle::Small, FontId::proportional(11.0));
        style
            .text_styles
            .insert(TextStyle::Body, FontId::proportional(13.0));
        style
            .text_styles
            .insert(TextStyle::Button, FontId::proportional(12.5));
        style
            .text_styles
            .insert(TextStyle::Monospace, FontId::monospace(12.0));
        style
            .text_styles
            .insert(TextStyle::Heading, FontId::proportional(15.5));
    });
}
