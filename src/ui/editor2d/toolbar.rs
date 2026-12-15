use eframe::egui::{self, Pos2, Rect, RichText};

use crate::model::geometry::{
    create_circle_piece, create_gore_piece, create_half_disc_piece, create_lens_piece,
    create_rectangle_piece,
};
use crate::model::patch::{PatchShape, PatchStitchPattern};
use crate::model::types::{InflatableProject, SeamFoldHint, fabric_presets};
use crate::ui::editor2d::actions::{
    AlignOp, add_shape_smart, align_selected_pieces, commit_pending_seam,
    create_regular_polygon_piece, finish_internal_line,
};
use crate::ui::editor2d::vertex::{
    delete_selected_vertices, rotate_selected_vertices, scale_selected_vertices,
    set_selected_vertices_anchor, translate_selected_vertices,
};
use crate::ui::editor2d::{EditorTool, PatternEditorState};
use crate::ui::icons::{self, IconKind};
use crate::ui::outcome::{EditCtx, Selection, UiOutcome};
use crate::ui::status::StatusMsg;
use crate::ui::theme;

/// Render the compact 2D CAD toolbar (E1, B10, L7 — no export buttons, no per-piece allowance).
/// Returns an optional piece to insert once the canvas `Rect` is known (so E7 smart placement uses the real canvas rect).
pub fn render_toolbar(
    ui: &mut egui::Ui,
    project: &mut InflatableProject,
    selection: &mut Selection,
    state: &mut PatternEditorState,
    edit_ctx: &mut EditCtx,
    out: &mut UiOutcome,
) -> Option<crate::model::types::PatternPiece> {
    let mut piece_to_add = None;
    let narrow = ui.available_width() < 470.0;

    // Row 1: Crisp vector-icon tool strip with keycap badges (E1)
    let prev_tool = state.tool;
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = egui::vec2(3.0, 3.0);
        let tools = [
            (
                EditorTool::Select,
                1u8,
                IconKind::Select,
                "Select",
                "Select, move, resize pieces, drag single vertices & weights (1)",
            ),
            (
                EditorTool::Vertex,
                2u8,
                IconKind::Vertex,
                "Vertex",
                "Vertex Mode: box-select or click edges/seams to move, scale, rotate, or edit groups of vertices together (2)",
            ),
            (
                EditorTool::SplitEdge,
                3u8,
                IconKind::Split,
                "Split",
                "Split an edge or internal line into two sewable segments (3)",
            ),
            (
                EditorTool::AddCurvePoint,
                4u8,
                IconKind::Curve,
                "Curve",
                "Insert a smooth curve control point without splitting the seam side (4)",
            ),
            (
                EditorTool::DrawInternalLine,
                5u8,
                IconKind::SewLine,
                "Sew Line",
                "Draw an internal sew line or closed polygon inside a piece (5)",
            ),
            (
                EditorTool::Sew,
                6u8,
                IconKind::Sew,
                "Sew",
                "Click 2+ edges or internal lines to create a seam (6)",
            ),
            (
                EditorTool::MountWeight,
                7u8,
                IconKind::Weight,
                "Weight",
                "Click inside a piece to mount a payload weight (7)",
            ),
            (
                EditorTool::ReinforcementPatch,
                8u8,
                IconKind::Patch,
                "Patch",
                "Place a reinforcement patch bridging a seam or inside a piece (8)",
            ),
        ];
        for (tool, key_num, icon, label, tip) in tools {
            if icons::tool_strip_button(ui, key_num, icon, label, narrow, state.tool == tool)
                .on_hover_text(tip)
                .clicked()
            {
                state.tool = tool;
            }
        }

        if selection.len() >= 2 {
            ui.separator();
            ui.menu_button(format!("Align ({})", selection.len()), |ui| {
                for (op, label) in [
                    (AlignOp::Left, "Align Left"),
                    (AlignOp::CenterX, "Align Center Horizontal"),
                    (AlignOp::Right, "Align Right"),
                    (AlignOp::Top, "Align Top"),
                    (AlignOp::CenterY, "Align Center Vertical"),
                    (AlignOp::Bottom, "Align Bottom"),
                ] {
                    if ui.button(label).clicked() {
                        align_selected_pieces(project, selection, op, edit_ctx, out);
                        ui.close();
                    }
                }
                if selection.len() >= 3 {
                    ui.separator();
                    if ui.button("Distribute Horizontally").clicked() {
                        align_selected_pieces(
                            project,
                            selection,
                            AlignOp::DistributeX,
                            edit_ctx,
                            out,
                        );
                        ui.close();
                    }
                    if ui.button("Distribute Vertically").clicked() {
                        align_selected_pieces(
                            project,
                            selection,
                            AlignOp::DistributeY,
                            edit_ctx,
                            out,
                        );
                        ui.close();
                    }
                }
            });
        }
    });

    // Auto-cancel pending sew/line work when switching tools (E6)
    if state.tool != prev_tool {
        if !state.pending_sew_members.is_empty() {
            state.pending_sew_members.clear();
            out.set_status(StatusMsg::info("Sew queue cleared."));
        }
        if !state.drawing_internal_points.is_empty() || state.drawing_internal_piece_id.is_some() {
            state.drawing_internal_points.clear();
            state.drawing_internal_piece_id = None;
            out.set_status(StatusMsg::info("In-progress sew line cleared."));
        }
    }

    // Row 2: Insert shapes + Grouped Snap & View settings + Fit (E1 + B10)
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing.x = 5.0;
        let default_ch = project.chambers.first().map(|c| c.id);
        let second_ch = project.chambers.get(1).map(|c| c.id).or(default_ch);

        ui.menu_button("+ Add", |ui| {
            if ui.button("Rectangle (30×20 cm)").clicked() {
                piece_to_add = Some(create_rectangle_piece(
                    None,
                    "Rectangle",
                    30.0,
                    20.0,
                    0.0,
                    0.0,
                    default_ch,
                    None,
                ));
                ui.close();
            }
            if ui.button("Circle (Ø24 cm)").clicked() {
                piece_to_add = Some(create_circle_piece(
                    None, "Circle", 12.0, 28, 0.0, 0.0, default_ch, None,
                ));
                ui.close();
            }
            if ui.button("Lens (36×14 cm)").clicked() {
                piece_to_add = Some(create_lens_piece(
                    None, "Lens", 36.0, 14.0, 16, 0.0, 0.0, second_ch, None,
                ));
                ui.close();
            }
            if ui.button("Half-Disc Wall (R16.5 cm)").clicked() {
                piece_to_add = Some(create_half_disc_piece(
                    None,
                    "Half-Disc Wall",
                    16.5,
                    16,
                    0.0,
                    0.0,
                    second_ch,
                    default_ch,
                ));
                ui.close();
            }
            if ui.button("Polygon (Hexagon, R14 cm)").clicked() {
                piece_to_add = Some(create_regular_polygon_piece("Hexagon", 14.0, 6, default_ch));
                ui.close();
            }
            if ui
                .button("Balloon Gore (6-Gore, Ø60 cm)")
                .on_hover_text("Spherical balloon gore with 2 curved sewable edges between south & north poles")
                .clicked()
            {
                piece_to_add = Some(create_gore_piece(
                    None, "Gore", 60.0, 6, 12, 0.0, 0.0, default_ch, None,
                ));
                ui.close();
            }
        });

        ui.separator();

        // Snap group (B10: Grid toggle & size are dirty + undoable!)
        let mut grid_on = project.snap_to_grid;
        if ui
            .checkbox(&mut grid_on, "Grid")
            .on_hover_text("Snap to world metric grid (hold Shift to bypass)")
            .changed()
        {
            edit_ctx.begin_edit(project);
            project.snap_to_grid = grid_on;
            out.project_changed = true;
            out.commit_history = true;
        }
        if project.snap_to_grid {
            let mut gsize = project.grid_size_cm;
            let r_g = ui
                .add(
                    egui::DragValue::new(&mut gsize)
                        .range(0.1..=25.0)
                        .speed(0.1)
                        .suffix(" cm"),
                )
                .on_hover_text("Grid snap increment (cm)");
            if r_g.drag_started() {
                state.pre_toolbar_snapshot = Some(project.clone());
            }
            if r_g.changed() {
                edit_ctx.begin_edit(project);
                project.grid_size_cm = gsize;
                out.project_changed = true;
                if r_g.drag_stopped() || !r_g.dragged() {
                    if let Some(snap) = state.pre_toolbar_snapshot.take() {
                        out.history_snapshot = Some(snap);
                    }
                    out.commit_history = true;
                }
            }
            if r_g.drag_stopped()
                && let Some(snap) = state.pre_toolbar_snapshot.take()
            {
                out.history_snapshot = Some(snap);
                out.commit_history = true;
            }
        }
        ui.checkbox(&mut state.snap_to_center, "Centre snap")
            .on_hover_text("Snap to piece centre lines and edge midpoints (hold Shift to bypass)");
        ui.checkbox(&mut state.snap_to_vertices, "Vertices")
            .on_hover_text(
                "Snap to vertices and internal endpoints of all pieces (hold Shift to bypass)",
            );

        ui.separator();

        // View group
        ui.checkbox(&mut state.show_stitch_links, "Seam links")
            .on_hover_text("Draw dashed stitch links between paired seam edges");
        let mut show_allow = project.show_seam_allowance;
        if ui
            .checkbox(&mut show_allow, "Cut allowance")
            .on_hover_text("Show outer/inner cutting seam allowance contours and alignment notches")
            .changed()
        {
            edit_ctx.begin_edit(project);
            project.show_seam_allowance = show_allow;
            out.project_changed = true;
            out.commit_history = true;
        }
        ui.checkbox(&mut state.show_stress_overlay, "Stress on 2D")
            .on_hover_text(
                "Project the live 3D Strain / Tension / Safety Factor heatmap onto the flat 2D pieces (uses Safety Factor when 3D is in Chamber mode)",
            );
        if icons::icon_text_button(ui, IconKind::Fit, "Fit", false)
            .on_hover_text("Fit all pattern pieces into view (Home / Ctrl+0)")
            .clicked()
        {
            state.fitted_once = false;
        }
    });

    piece_to_add
}

/// Apply smart shape placement once canvas `rect` is known (E7).
pub fn apply_pending_shape_add(
    piece: Option<crate::model::types::PatternPiece>,
    state: &mut PatternEditorState,
    project: &mut InflatableProject,
    selection: &mut Selection,
    rect: Rect,
    edit_ctx: &mut EditCtx,
    out: &mut UiOutcome,
) {
    if let Some(p) = piece {
        add_shape_smart(state, project, selection, rect, p, edit_ctx, out);
    }
}

/// Floating contextual hint overlay anchored to the top of the 2D canvas (fixes B4 zero canvas jump!).
/// Returns the screen `Rect` occupied by the overlay so pointer events over it don't pass through to the canvas.
pub fn render_floating_hint_bar(
    ui: &egui::Ui,
    canvas_rect: Rect,
    project: &mut InflatableProject,
    selection: &mut Selection,
    state: &mut PatternEditorState,
    edit_ctx: &mut EditCtx,
    out: &mut UiOutcome,
) -> Rect {
    let pal = theme::palette(ui);
    let mut hud_rect = Rect::NOTHING;

    let max_w = (canvas_rect.width() - 16.0).max(160.0);
    egui::Area::new(egui::Id::unique("editor2d_hint_overlay"))
        .order(egui::Order::Middle)
        .fixed_pos(Pos2::new(canvas_rect.min.x + 8.0, canvas_rect.min.y + 8.0))
        .show(ui.ctx(), |ui| {
            let resp = egui::Frame::popup(ui.style())
                .fill(pal.vp_hud_bg)
                .stroke(egui::Stroke::new(1.0, pal.vp_hud_border))
                .corner_radius(5.0)
                .inner_margin(egui::Margin::symmetric(8, 4))
                .show(ui, |ui| {
                    ui.set_max_width(max_w);
                    ui.horizontal_wrapped(|ui| {
                        ui.spacing_mut().item_spacing.x = 6.0;
                        match state.tool {
                            EditorTool::Select => {
                                let hint = if selection.len() > 1 {
                                    format!(
                                        "{} pieces selected · Drag to move all · Del: Delete · Esc: Clear",
                                        selection.len()
                                    )
                                } else {
                                    "Drag vertices/pieces · Shift+Click/Drag: Multi-select · Ctrl+Resize: Free aspect · Right-Click: Menu".to_string()
                                };
                                ui.label(RichText::new(hint).small().color(pal.text_muted));
                            }
                            EditorTool::Vertex => {
                                let nv = state.selected_vertices.len();
                                if nv == 0 {
                                    ui.label(
                                        RichText::new(
                                            "Vertex Mode: Drag box to select vertices · Click edge (double-click seam) to select its vertices · Shift: Add · Esc: Select",
                                        )
                                        .small()
                                        .color(pal.text_muted),
                                    );
                                } else {
                                    ui.label(
                                        RichText::new(format!(
                                            "{nv} {}",
                                            if nv == 1 { "vertex" } else { "vertices" }
                                        ))
                                        .small()
                                        .strong()
                                        .color(pal.accent),
                                    );
                                    ui.separator();
                                    ui.label(RichText::new("dX:").small().color(pal.text_muted));
                                    ui.add(
                                        egui::DragValue::new(&mut state.vertex_nudge_dx)
                                            .range(-500.0..=500.0)
                                            .speed(0.1)
                                            .fixed_decimals(1)
                                            .suffix(" cm"),
                                    );
                                    ui.label(RichText::new("dY:").small().color(pal.text_muted));
                                    ui.add(
                                        egui::DragValue::new(&mut state.vertex_nudge_dy)
                                            .range(-500.0..=500.0)
                                            .speed(0.1)
                                            .fixed_decimals(1)
                                            .suffix(" cm"),
                                    );
                                    if ui
                                        .small_button("Move")
                                        .on_hover_text(
                                            "Translate selected vertices by (dX, dY) cm (or use Arrow keys)",
                                        )
                                        .clicked()
                                        && (state.vertex_nudge_dx.abs() > 1e-6
                                            || state.vertex_nudge_dy.abs() > 1e-6)
                                    {
                                        edit_ctx.begin_edit(project);
                                        translate_selected_vertices(
                                            project,
                                            &state.selected_vertices,
                                            state.vertex_nudge_dx,
                                            state.vertex_nudge_dy,
                                        );
                                        out.project_changed = true;
                                        out.commit_history = true;
                                        out.rebuild_mesh = true;
                                        out.set_status(StatusMsg::info(format!(
                                            "Moved {nv} vertices by ({:+.1}, {:+.1}) cm.",
                                            state.vertex_nudge_dx, state.vertex_nudge_dy
                                        )));
                                    }
                                    if nv >= 2 {
                                        ui.separator();
                                        ui.label(
                                            RichText::new("Scale:").small().color(pal.text_muted),
                                        );
                                        ui.add(
                                            egui::DragValue::new(&mut state.vertex_scale_pct)
                                                .range(10.0..=400.0)
                                                .speed(1.0)
                                                .fixed_decimals(0)
                                                .suffix("%"),
                                        );
                                        if ui
                                            .small_button("Apply")
                                            .on_hover_text(
                                                "Scale selected vertices around their centroid",
                                            )
                                            .clicked()
                                            && (state.vertex_scale_pct - 100.0).abs() > 1e-4
                                        {
                                            let f = (state.vertex_scale_pct / 100.0).clamp(0.1, 4.0);
                                            edit_ctx.begin_edit(project);
                                            scale_selected_vertices(
                                                project,
                                                &state.selected_vertices,
                                                f,
                                                f,
                                            );
                                            out.project_changed = true;
                                            out.commit_history = true;
                                            out.rebuild_mesh = true;
                                            out.set_status(StatusMsg::info(format!(
                                                "Scaled {nv} vertices to {:.0}%.",
                                                state.vertex_scale_pct
                                            )));
                                            state.vertex_scale_pct = 100.0;
                                        }
                                        ui.label(
                                            RichText::new("Rot:").small().color(pal.text_muted),
                                        );
                                        ui.add(
                                            egui::DragValue::new(&mut state.vertex_rot_deg)
                                                .range(-180.0..=180.0)
                                                .speed(1.0)
                                                .fixed_decimals(0)
                                                .suffix("°"),
                                        );
                                        if ui
                                            .small_button("Turn")
                                            .on_hover_text(
                                                "Rotate selected vertices around their centroid",
                                            )
                                            .clicked()
                                            && state.vertex_rot_deg.abs() > 1e-4
                                        {
                                            let deg = state.vertex_rot_deg;
                                            edit_ctx.begin_edit(project);
                                            rotate_selected_vertices(
                                                project,
                                                &state.selected_vertices,
                                                deg,
                                            );
                                            out.project_changed = true;
                                            out.commit_history = true;
                                            out.rebuild_mesh = true;
                                            out.set_status(StatusMsg::info(format!(
                                                "Rotated {nv} vertices by {deg:+.0}°."
                                            )));
                                            state.vertex_rot_deg = 0.0;
                                        }
                                    }
                                    ui.separator();
                                    if ui
                                        .small_button("Anchor")
                                        .on_hover_text("Convert selected vertices to corner anchors")
                                        .clicked()
                                    {
                                        edit_ctx.begin_edit(project);
                                        let (chg, _) = set_selected_vertices_anchor(
                                            project,
                                            &state.selected_vertices,
                                            true,
                                        );
                                        if chg > 0 {
                                            out.project_changed = true;
                                            out.commit_history = true;
                                            out.rebuild_mesh = true;
                                            out.set_status(StatusMsg::info(format!(
                                                "Converted {chg} vertices to corner anchors."
                                            )));
                                        }
                                    }
                                    if ui
                                        .small_button("Curve")
                                        .on_hover_text(
                                            "Convert selected vertices to smooth curve control points",
                                        )
                                        .clicked()
                                    {
                                        edit_ctx.begin_edit(project);
                                        let (chg, skip) = set_selected_vertices_anchor(
                                            project,
                                            &state.selected_vertices,
                                            false,
                                        );
                                        if chg > 0 {
                                            out.project_changed = true;
                                            out.commit_history = true;
                                            out.rebuild_mesh = true;
                                            out.set_status(StatusMsg::info(format!(
                                                "Converted {chg} vertices to curve points{}.",
                                                if skip > 0 {
                                                    format!(" ({skip} kept anchored)")
                                                } else {
                                                    String::new()
                                                }
                                            )));
                                        } else if skip > 0 {
                                            out.set_status(StatusMsg::warn(
                                                "Kept required corner anchors (pieces need >= 2 anchors).",
                                            ));
                                        }
                                    }
                                    if ui
                                        .small_button(RichText::new("Delete").color(pal.err))
                                        .on_hover_text("Delete selected vertices (Del)")
                                        .clicked()
                                    {
                                        edit_ctx.begin_edit(project);
                                        let (del, skip) = delete_selected_vertices(
                                            project,
                                            &mut state.selected_vertices,
                                        );
                                        if del > 0 {
                                            out.project_changed = true;
                                            out.commit_history = true;
                                            out.rebuild_mesh = true;
                                            out.set_status(StatusMsg::info(format!(
                                                "Deleted {del} vertices{} — Ctrl+Z to undo.",
                                                if skip > 0 {
                                                    format!(" ({skip} kept)")
                                                } else {
                                                    String::new()
                                                }
                                            )));
                                        } else if skip > 0 {
                                            out.set_status(StatusMsg::warn(
                                                "Cannot delete selected vertices (minimum count reached).",
                                            ));
                                        }
                                    }
                                    if ui.small_button("Clear").clicked() {
                                        state.selected_vertices.clear();
                                    }
                                }
                            }
                            EditorTool::SplitEdge => {
                                ui.label(
                                    RichText::new(
                                        "Click an edge or internal line to split into two sewable segments · Esc: Select",
                                    )
                                    .small()
                                    .color(pal.text_muted),
                                );
                            }
                            EditorTool::AddCurvePoint => {
                                ui.label(
                                    RichText::new(
                                        "Click an edge or internal line to insert a curve control point · Esc: Select",
                                    )
                                    .small()
                                    .color(pal.text_muted),
                                );
                            }
                            EditorTool::MountWeight => {
                                ui.label(
                                    RichText::new(
                                        "Click inside a piece to mount a 1 kg payload weight · Shift: Free snap · Esc: Select",
                                    )
                                    .small()
                                    .color(pal.text_muted),
                                );
                            }
                            EditorTool::ReinforcementPatch => {
                                ui.label(
                                    RichText::new("Patch:")
                                        .small()
                                        .strong()
                                        .color(pal.ok),
                                );
                                egui::ComboBox::from_id_salt("patch_stitch_cb")
                                    .selected_text(state.patch_spec.stitch.label())
                                    .width(78.0)
                                    .show_ui(ui, |ui| {
                                        for st in [
                                            PatchStitchPattern::BoxX,
                                            PatchStitchPattern::Cross,
                                            PatchStitchPattern::PerimeterOnly,
                                        ] {
                                            ui.selectable_value(
                                                &mut state.patch_spec.stitch,
                                                st,
                                                st.label(),
                                            );
                                        }
                                    });
                                egui::ComboBox::from_id_salt("patch_shape_cb")
                                    .selected_text(state.patch_spec.shape.label())
                                    .width(66.0)
                                    .show_ui(ui, |ui| {
                                        for sh in [
                                            PatchShape::Rectangle,
                                            PatchShape::Octagon,
                                            PatchShape::Oval,
                                        ] {
                                            ui.selectable_value(
                                                &mut state.patch_spec.shape,
                                                sh,
                                                sh.label(),
                                            );
                                        }
                                    });
                                ui.label(RichText::new("W:").small().color(pal.text_muted));
                                ui.add(
                                    egui::DragValue::new(&mut state.patch_spec.width_cm)
                                        .range(1.5..=40.0)
                                        .speed(0.2)
                                        .fixed_decimals(1)
                                        .suffix(" cm"),
                                )
                                .on_hover_text("Patch width along seam (or local X)");
                                ui.label(RichText::new("H:").small().color(pal.text_muted));
                                ui.add(
                                    egui::DragValue::new(&mut state.patch_spec.height_cm)
                                        .range(1.5..=40.0)
                                        .speed(0.2)
                                        .fixed_decimals(1)
                                        .suffix(" cm"),
                                )
                                .on_hover_text("Total patch height across seam (half on each side) or local Y");
                                ui.label(RichText::new("Rot:").small().color(pal.text_muted));
                                ui.add(
                                    egui::DragValue::new(&mut state.patch_spec.angle_deg)
                                        .range(-180.0..=180.0)
                                        .speed(1.0)
                                        .fixed_decimals(0)
                                        .suffix("°"),
                                )
                                .on_hover_text("Rotation for single-piece interior patches (R: +15°, Shift+R: +45°)");
                                let cur_mat_lbl = state
                                    .patch_spec
                                    .material_override
                                    .as_ref()
                                    .map(|m| m.name.as_str())
                                    .unwrap_or("Project Fabric");
                                egui::ComboBox::from_id_salt("patch_mat_cb")
                                    .selected_text(cur_mat_lbl)
                                    .width(116.0)
                                    .show_ui(ui, |ui| {
                                        if ui
                                            .selectable_label(
                                                state.patch_spec.material_override.is_none(),
                                                "Project Fabric",
                                            )
                                            .clicked()
                                        {
                                            state.patch_spec.material_override = None;
                                        }
                                        for preset in fabric_presets() {
                                            let is_cur = state
                                                .patch_spec
                                                .material_override
                                                .as_ref()
                                                .is_some_and(|m| m.id == preset.id);
                                            if ui.selectable_label(is_cur, &preset.name).clicked() {
                                                state.patch_spec.material_override = Some(preset);
                                            }
                                        }
                                    });
                                let mut flush_cut = state.patch_spec.seam_allowance_cm == Some(0.0);
                                if ui
                                    .checkbox(&mut flush_cut, "Flush cut")
                                    .on_hover_text("Cut patch flush with stitch line (0 cm allowance) instead of project seam allowance")
                                    .changed()
                                {
                                    state.patch_spec.seam_allowance_cm =
                                        if flush_cut { Some(0.0) } else { None };
                                }
                                ui.label(
                                    RichText::new(
                                        "Click seam/piece to place · Drag patch sew corners to reshape · R: Rotate · Esc: Select",
                                    )
                                    .small()
                                    .color(pal.text_muted),
                                );
                            }
                            EditorTool::Sew => {
                                let n = state.pending_sew_members.len();
                                if n == 0 {
                                    ui.label(
                                        RichText::new("Click 2+ edges/lines to sew · Fold:")
                                            .small()
                                            .color(pal.text_muted),
                                    );
                                } else {
                                    ui.label(
                                        RichText::new(format!(
                                            "{n} queued · Enter: Create · F: Flip · Esc: Clear"
                                        ))
                                        .small()
                                        .color(pal.seam_pending)
                                        .strong(),
                                    );
                                }
                                egui::ComboBox::from_id_salt("pending_sew_fold_hint")
                                    .selected_text(format!(
                                        "Fold: {}",
                                        state.pending_sew_fold_hint.short_label()
                                    ))
                                    .width(118.0)
                                    .show_ui(ui, |ui| {
                                        for (hint, desc) in [
                                            (SeamFoldHint::Auto, "Auto (infer 3D orientation)"),
                                            (SeamFoldHint::Flat, "Flat (0° — continue straight)"),
                                            (SeamFoldHint::CurveIn, "Curve In (+45° — round tube)"),
                                            (SeamFoldHint::CornerIn, "Corner In (+90° — cap/wall)"),
                                            (SeamFoldHint::CornerOut, "Corner Out (-90° — flange)"),
                                            (SeamFoldHint::FoldBack, "Fold Back (180° — pillow)"),
                                        ] {
                                            ui.selectable_value(
                                                &mut state.pending_sew_fold_hint,
                                                hint,
                                                desc,
                                            );
                                        }
                                        let is_custom = matches!(
                                            state.pending_sew_fold_hint,
                                            SeamFoldHint::Custom { .. }
                                        );
                                        if ui.selectable_label(is_custom, "Custom angle…").clicked()
                                            && !is_custom
                                        {
                                            state.pending_sew_fold_hint =
                                                SeamFoldHint::Custom { angle_deg: 60.0 };
                                        }
                                    });
                                if let SeamFoldHint::Custom { angle_deg } =
                                    &mut state.pending_sew_fold_hint
                                {
                                    ui.add(
                                        egui::DragValue::new(angle_deg)
                                            .range(-180.0..=180.0)
                                            .speed(1.0)
                                            .fixed_decimals(0)
                                            .suffix("°"),
                                    );
                                }
                                if n >= 2
                                    && ui.button(format!("Create {n}-Way Seam")).clicked()
                                {
                                    commit_pending_seam(state, project, edit_ctx, out);
                                }
                                if let Some(last) = state.pending_sew_members.last_mut()
                                    && ui.button("Flip (F)").clicked()
                                {
                                    last.reverse = !last.reverse;
                                }
                                if n > 0 && ui.button("Clear").clicked() {
                                    state.pending_sew_members.clear();
                                }
                            }
                            EditorTool::DrawInternalLine => {
                                let npts = state.drawing_internal_points.len();
                                if npts == 0 {
                                    ui.label(
                                        RichText::new(
                                            "Click inside a piece to start an internal sew line · Enter: Finish · Esc: Cancel",
                                        )
                                        .small()
                                        .color(pal.internal_line),
                                    );
                                } else {
                                    ui.label(
                                        RichText::new(format!(
                                            "Drawing sew line ({npts} pt) · Enter: Finish · Esc: Cancel"
                                        ))
                                        .small()
                                        .color(pal.internal_line)
                                        .strong(),
                                    );
                                    if npts >= 2 && ui.button("Finish Line").clicked() {
                                        finish_internal_line(
                                            state, project, selection, false, edit_ctx, out,
                                        );
                                    }
                                    if npts >= 3
                                        && ui
                                            .button("Close Polygon")
                                            .on_hover_text(
                                                "Close as a polygon loop (or click first point)",
                                            )
                                            .clicked()
                                    {
                                        finish_internal_line(
                                            state, project, selection, true, edit_ctx, out,
                                        );
                                    }
                                    if ui.button("Cancel").clicked() {
                                        state.drawing_internal_piece_id = None;
                                        state.drawing_internal_points.clear();
                                    }
                                }
                            }
                        }
                    });
                });
            hud_rect = resp.response.rect;
        });

    hud_rect
}
