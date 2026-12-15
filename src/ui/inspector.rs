use std::collections::{HashSet, VecDeque};
use std::f64::consts::PI;

use eframe::egui::{self, Color32, Pos2, RichText, Stroke};

use crate::model::fabrication::{
    auto_detect_joinable_seams, build_fabrication_project, check_seam_joinability,
    effective_seam_break_n_per_cm, resolve_seam_construction,
};
use crate::model::geometry::*;
use crate::model::presets::CHAMBER_COLORS;
use crate::model::types::*;
use crate::model::validation::{IssueTarget, ValidationIssue, delete_pieces};
use crate::sim::{
    Init3DKind, SimFieldSnapshot, SimMesh, SimTelemetry, ValveAction, default_init3d_hint_for_kind,
    euler_deg_to_plane_axes, infer_piece_init3d_hint, init3d_kind, piece_init_centroid_cm,
    plane_axes_to_euler_deg, plane_center_cm, plane_origin_from_center_cm,
    set_lens_rotation_in_place,
};
use crate::ui::colormap::{parse_hex_color32, safety_factor_rgb};
use crate::ui::icons::{self, IconKind};
use crate::ui::outcome::{EditCtx, Selection, UiOutcome};
use crate::ui::status::StatusMsg;
use crate::ui::theme;

pub struct InspectorState {
    pub cut_partner_id: String,
    pub cut_link_equal: bool,
    pub match_src_side: Option<usize>, // None = Full Perimeter
    pub match_target_piece_id: String,
    pub match_target_side: usize,
    pub link_target_piece_id: String,
    pub link_mode: SymmetryMode,
    pub hole_link_target_piece_id: String,
    pub hole_link_mode: SymmetryMode,
    pub expanded_seam_id: Option<String>,
    /// Rolling 240-sample history of `(step_count, sim_time_s, max_pressure_kpa, bend_angle_deg)` for live sparklines
    pub telemetry_history: VecDeque<(usize, f64, f64, f64)>,
    /// Pre-drag snapshot captured when dragging 3D starting-pose DragValues
    pub pending_pose_snapshot: Option<InflatableProject>,
    /// Chamber index focused for keyboard Q/A valve holds (A5)
    pub active_valve_chamber_idx: usize,
    /// Pending material preset overwrite confirmation when current material was modified (L10)
    pub pending_material_preset: Option<FabricMaterial>,
    /// Configurable pressure slider lower bound (kPa, default 0.0)
    pub pressure_slider_min_kpa: f64,
    /// Configurable pressure slider upper bound (kPa, default 50.0)
    pub pressure_slider_max_kpa: f64,
    /// Logarithmic pressure slider toggle (spans low-pressure balloons to high-pressure actuators)
    pub pressure_slider_log: bool,
}

impl Default for InspectorState {
    fn default() -> Self {
        Self {
            cut_partner_id: String::new(),
            cut_link_equal: true,
            match_src_side: None,
            match_target_piece_id: String::new(),
            match_target_side: 0,
            link_target_piece_id: String::new(),
            link_mode: SymmetryMode::Equal,
            hole_link_target_piece_id: String::new(),
            hole_link_mode: SymmetryMode::Equal,
            expanded_seam_id: None,
            telemetry_history: VecDeque::with_capacity(240),
            pending_pose_snapshot: None,
            active_valve_chamber_idx: 0,
            pending_material_preset: None,
            pressure_slider_min_kpa: 0.0,
            pressure_slider_max_kpa: 50.0,
            pressure_slider_log: false,
        }
    }
}

/// Accessible >= 18x18 px delete button with vector icon, spacing, tooltip, and error-colored hover (L10 + A5).
fn delete_icon_button(ui: &mut egui::Ui, tooltip: &str, pal: &theme::Palette) -> egui::Response {
    ui.add_space(6.0);
    let resp = icons::icon_button(ui, IconKind::Close, egui::vec2(20.0, 20.0));
    if resp.hovered() {
        ui.painter().rect_stroke(
            resp.rect,
            4.0,
            Stroke::new(1.2, pal.err),
            egui::StrokeKind::Inside,
        );
    }
    resp.on_hover_text(tooltip)
}

/// Frameless-look inline name editor that reveals a frame on hover + vector edit-pencil affordance (A5).
fn editable_name_field(
    ui: &mut egui::Ui,
    text: &mut String,
    width: f32,
    pal: &theme::Palette,
) -> egui::Response {
    let mut resp = ui.add(
        egui::TextEdit::singleline(text)
            .desired_width(width)
            .frame(egui::Frame::NONE),
    );
    if resp.hovered() || resp.has_focus() {
        ui.painter().rect_stroke(
            resp.rect.expand(2.0),
            3.0,
            Stroke::new(
                1.0,
                if resp.has_focus() {
                    pal.accent
                } else {
                    pal.vp_hud_border
                },
            ),
            egui::StrokeKind::Outside,
        );
    } else {
        let icon_rect = egui::Rect::from_center_size(
            Pos2::new(resp.rect.max.x - 8.0, resp.rect.center().y),
            egui::vec2(11.0, 11.0),
        );
        icons::paint_icon(ui.painter(), icon_rect, IconKind::Edit, pal.text_weak);
    }
    resp = resp.on_hover_text("Click to rename");
    resp
}

/// Safety factor badge with color + icon + text (A2 — readable in grayscale!).
fn sf_status(tel: &SimTelemetry, pal: &theme::Palette) -> (IconKind, &'static str, Color32) {
    if tel.will_break || tel.overall_safety_factor < 1.0 {
        (IconKind::Error, "Fail", pal.err)
    } else if tel.overall_safety_factor < 2.0 {
        (IconKind::Warning, "Low", pal.warn)
    } else {
        (IconKind::Success, "OK", pal.ok)
    }
}

fn is_material_modified(mat: &FabricMaterial) -> bool {
    let Some(preset) = fabric_presets().into_iter().find(|p| p.id == mat.id) else {
        return true;
    };
    (mat.tensile_stiffness_n_per_mm - preset.tensile_stiffness_n_per_mm).abs() > 1e-4
        || (mat.cloth_break_strength_n_per_cm - preset.cloth_break_strength_n_per_cm).abs() > 1e-4
        || (mat.seam_break_strength_n_per_cm - preset.seam_break_strength_n_per_cm).abs() > 1e-4
        || (mat.areal_density_gsm - preset.areal_density_gsm).abs() > 1e-4
        || (mat.thickness_mm - preset.thickness_mm).abs() > 1e-4
        || (mat.bending_factor - preset.bending_factor).abs() > 1e-4
        || (mat.is_orthotropic() != preset.is_orthotropic())
        || (mat.bias_ratio() - preset.bias_ratio()).abs() > 1e-4
        || (mat.weft_ratio() - preset.weft_ratio()).abs() > 1e-4
        || (mat.shear_lock() - preset.shear_lock()).abs() > 1e-4
        || (mat.friction_mu() - preset.friction_mu()).abs() > 1e-4
        || mat.weft_break_strength_n_per_cm != preset.weft_break_strength_n_per_cm
        || mat.weft_bending_factor != preset.weft_bending_factor
        || mat.warp_crimp_pct != preset.warp_crimp_pct
        || mat.weft_crimp_pct != preset.weft_crimp_pct
        || mat.toe_stiffness_ratio != preset.toe_stiffness_ratio
}

/// Woven anisotropy & nonlinearity rows (shared by project and per-piece fabric editors).
fn woven_extra_rows(ui: &mut egui::Ui, m: &mut FabricMaterial) -> bool {
    let mut changed = false;
    let mut weft_break = m.weft_break_strength();
    ui.label("Weft Break:")
        .on_hover_text("Cross-grain strip break strength (N/cm); Cloth Break applies to warp");
    if ui
        .add(
            egui::DragValue::new(&mut weft_break)
                .range(10.0..=2000.0)
                .speed(2.0)
                .suffix(" N/cm"),
        )
        .changed()
    {
        m.weft_break_strength_n_per_cm = Some(weft_break);
        changed = true;
    }
    ui.end_row();

    let mut wb_pct = if m.bending_factor > 1e-9 {
        m.weft_bending() / m.bending_factor * 100.0
    } else {
        100.0
    };
    ui.label("Weft / Warp Bending:")
        .on_hover_text("Bending rigidity for curvature across the weft yarns, relative to warp");
    if ui
        .add(egui::Slider::new(&mut wb_pct, 10.0..=300.0).suffix("%"))
        .changed()
    {
        m.weft_bending_factor = Some(m.bending_factor * wb_pct / 100.0);
        changed = true;
    }
    ui.end_row();

    let mut crimp = m.warp_crimp_pct.unwrap_or(0.0);
    ui.label("Crimp (J-curve):").on_hover_text(
        "Low-stiffness toe region before yarns straighten (% strain, warp & weft). 0 = linear",
    );
    if ui
        .add(egui::Slider::new(&mut crimp, 0.0..=8.0).suffix("%"))
        .changed()
    {
        m.warp_crimp_pct = Some(crimp);
        m.weft_crimp_pct = Some(crimp);
        changed = true;
    }
    ui.end_row();

    let mut toe = m.toe_ratio() * 100.0;
    ui.label("Toe Stiffness:")
        .on_hover_text("Modulus inside the crimp region as a percentage of the yarn modulus");
    if ui
        .add(egui::Slider::new(&mut toe, 2.0..=100.0).suffix("%"))
        .changed()
    {
        m.toe_stiffness_ratio = Some(toe / 100.0);
        changed = true;
    }
    ui.end_row();
    changed
}

/// Dedicated 2D Pattern & Seams Inspector (no 3D pose controls or export buttons — L6 & L7).
pub fn render_pattern_inspector_panel(
    ui: &mut egui::Ui,
    project: &mut InflatableProject,
    selection: &mut Selection,
    issues: &[ValidationIssue],
    state: &mut InspectorState,
    field_snapshot: Option<&SimFieldSnapshot>,
) -> UiOutcome {
    let mut out = UiOutcome::default();
    let mut edit_ctx = EditCtx::default();
    let pal = theme::palette(ui);

    out.highlighted_seam_id = Some(state.expanded_seam_id.clone());

    ui.horizontal(|ui| {
        ui.label(
            RichText::new("2D Pattern & Seams")
                .strong()
                .color(pal.accent_soft),
        );
    });
    ui.separator();

    egui::ScrollArea::both()
        .id_salt("pattern_inspector_scroll")
        .auto_shrink([false, false])
        .show(ui, |ui| {
            render_pattern_tab(
                ui,
                project,
                selection,
                issues,
                state,
                field_snapshot,
                &mut edit_ctx,
                &mut out,
            );
        });

    if out.commit_history && out.history_snapshot.is_none() {
        out.history_snapshot = edit_ctx.take_snapshot();
    }
    out
}

/// Dedicated 3D Simulation & Pneumatics Panel with pinned status strip & collapsible sections (L5, L6).
#[allow(clippy::too_many_arguments)]
pub fn render_sim_inspector_panel(
    ui: &mut egui::Ui,
    project: &mut InflatableProject,
    selection: &mut Selection,
    mesh: &SimMesh,
    state: &mut InspectorState,
    hidden_piece_ids: &mut HashSet<String>,
    hidden_chamber_ids: &mut HashSet<i32>,
    telemetry: &SimTelemetry,
    field_snapshot: Option<&SimFieldSnapshot>,
    is_settled: bool,
    issues: &[ValidationIssue],
    pose_edit_enabled: bool,
    show_compact_piece_picker: bool,
    kbd_valve_action: Option<(i32, ValveAction)>,
) -> UiOutcome {
    let mut out = UiOutcome::default();
    let mut edit_ctx = EditCtx::default();
    let pal = theme::palette(ui);

    // Update rolling sparkline ring buffer
    if telemetry.step_count == 0 {
        state.telemetry_history.clear();
    } else if state
        .telemetry_history
        .back()
        .is_none_or(|&(last_s, _, _, _)| last_s != telemetry.step_count)
    {
        if state
            .telemetry_history
            .back()
            .is_some_and(|&(last_s, _, _, _)| telemetry.step_count < last_s)
        {
            state.telemetry_history.clear();
        }
        let max_p = telemetry
            .volumes
            .iter()
            .map(|v| v.pressure_kpa)
            .fold(0.0_f64, f64::max);
        if state.telemetry_history.len() >= 240 {
            state.telemetry_history.pop_front();
        }
        state.telemetry_history.push_back((
            telemetry.step_count,
            telemetry.sim_time_s,
            max_p,
            telemetry.bend_angle_deg,
        ));
    }

    ui.horizontal(|ui| {
        ui.label(
            RichText::new("3D Simulation & Pneumatics")
                .strong()
                .color(pal.ok),
        );
    });

    // Pinned full-width failure banner when will_break (L5 + A2)
    if telemetry.will_break {
        egui::Frame::new()
            .fill(pal.err_banner_bg)
            .corner_radius(5.0)
            .inner_margin(egui::Margin::symmetric(8, 5))
            .show(ui, |ui| {
                ui.horizontal(|ui| {
                    icons::icon_inline(ui, IconKind::Error, 14.0, pal.err_banner_fg);
                    ui.add(
                        egui::Label::new(
                            RichText::new(format!(
                                "FAILURE PREDICTED: {} (SF {:.2}×)",
                                telemetry.failure_mode, telemetry.overall_safety_factor
                            ))
                            .strong()
                            .color(pal.err_banner_fg),
                        )
                        .wrap(),
                    );
                });
            });
    }

    // Pinned 2x2 status strip above ScrollArea (L5 + A2)
    let (sf_icon, sf_lbl, sf_col) = sf_status(telemetry, pal);
    let max_p = telemetry
        .volumes
        .iter()
        .map(|v| v.pressure_kpa)
        .fold(0.0_f64, f64::max);
    let compute_rtf = if telemetry.last_step_ms > 0.05 {
        Some((1000.0 / 60.0) / telemetry.last_step_ms)
    } else {
        None
    };
    let (rtf_icon, rtf_text, rtf_col) = match compute_rtf {
        Some(r) => {
            let paced = r.min(1.0);
            if paced >= 0.90 {
                (Some(IconKind::Success), format!("{paced:.2}× RT"), pal.ok)
            } else if paced >= 0.40 {
                (Some(IconKind::Warning), format!("{paced:.2}× RT"), pal.warn)
            } else {
                (Some(IconKind::Error), format!("{paced:.2}× RT"), pal.err)
            }
        }
        None => (None, "—".to_string(), pal.text_muted),
    };

    egui::Frame::group(ui.style())
        .inner_margin(egui::Margin::symmetric(8, 5))
        .show(ui, |ui| {
            egui::Grid::new("sim_pinned_strip")
                .num_columns(2)
                .spacing([12.0, 3.0])
                .show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 4.0;
                        icons::icon_inline(ui, sf_icon, 12.5, sf_col);
                        ui.label(
                            RichText::new(format!(
                                "{sf_lbl} · SF {:.2}×",
                                telemetry.overall_safety_factor
                            ))
                            .strong()
                            .small()
                            .color(sf_col),
                        )
                        .on_hover_text(
                            "Safety factor = break strength ÷ peak tension. Below 1.0 means failure is predicted.",
                        );
                    });
                    ui.label(
                        RichText::new(format!("Pmax: {max_p:.1} kPa"))
                            .small()
                            .monospace()
                            .color(pal.accent),
                    );
                    ui.end_row();
                    ui.label(
                        RichText::new(format!("Bend: {:.1}°", telemetry.bend_angle_deg))
                            .small()
                            .monospace()
                            .color(pal.text_primary),
                    );
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 4.0;
                        if let Some(ic) = rtf_icon {
                            icons::icon_inline(ui, ic, 12.0, rtf_col);
                        }
                        ui.label(
                            RichText::new(rtf_text)
                                .small()
                                .monospace()
                                .color(rtf_col),
                        )
                        .on_hover_text("Real-Time Factor at 60 Hz pacing (1.00× = true real-time)");
                    });
                    ui.end_row();
                });
        });
    ui.separator();

    egui::ScrollArea::both()
        .id_salt("sim_inspector_scroll")
        .auto_shrink([false, false])
        .show(ui, |ui| {
            render_simulate_tab(
                ui,
                project,
                selection,
                mesh,
                state,
                hidden_piece_ids,
                hidden_chamber_ids,
                telemetry,
                field_snapshot,
                is_settled,
                issues,
                pose_edit_enabled,
                show_compact_piece_picker,
                kbd_valve_action,
                &mut edit_ctx,
                &mut out,
            );
        });

    // Material preset overwrite confirmation dialog (L10)
    if let Some(pending_mat) = state.pending_material_preset.clone() {
        let mut clear_modal = false;
        egui::Window::new("Replace Modified Material?")
            .collapsible(false)
            .resizable(false)
            .anchor(egui::Align2::CENTER_CENTER, egui::vec2(0.0, 0.0))
            .show(ui.ctx(), |ui| {
                ui.label(format!(
                    "Current material properties were modified. Replace them with '{}'?",
                    pending_mat.name
                ));
                ui.add_space(8.0);
                ui.horizontal(|ui| {
                    if ui.button("Replace").clicked() {
                        edit_ctx.begin_edit(project);
                        project.material = pending_mat.clone();
                        out.project_changed = true;
                        out.commit_history = true;
                        out.live_sim_update = true;
                        out.set_status(StatusMsg::info(format!(
                            "Applied material preset '{}' — Ctrl+Z to undo.",
                            pending_mat.name
                        )));
                        clear_modal = true;
                    }
                    if ui.button("Cancel").clicked() {
                        clear_modal = true;
                    }
                });
            });
        if clear_modal {
            state.pending_material_preset = None;
        }
    }

    if out.commit_history && out.history_snapshot.is_none() {
        out.history_snapshot = edit_ctx.take_snapshot();
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn render_simulate_tab(
    ui: &mut egui::Ui,
    project: &mut InflatableProject,
    selection: &mut Selection,
    mesh: &SimMesh,
    state: &mut InspectorState,
    hidden_piece_ids: &mut HashSet<String>,
    hidden_chamber_ids: &mut HashSet<i32>,
    tel: &SimTelemetry,
    field_snapshot: Option<&SimFieldSnapshot>,
    is_settled: bool,
    issues: &[ValidationIssue],
    pose_edit_enabled: bool,
    show_compact_piece_picker: bool,
    kbd_valve_action: Option<(i32, ValveAction)>,
    edit_ctx: &mut EditCtx,
    out: &mut UiOutcome,
) {
    let pal = theme::palette(ui);

    // =========================================================================
    // 1. Status & Telemetry (Collapsible, L5 + L8 + A2 + A4)
    // =========================================================================
    let (_, sf_lbl, _) = sf_status(tel, pal);
    egui::CollapsingHeader::new(format!(
        "Status & Telemetry — {sf_lbl} · {:.1}°",
        tel.bend_angle_deg
    ))
    .id_salt("sim_sec_telemetry")
    .default_open(true)
    .show(ui, |ui| {
        egui::Grid::new("sim_tel_grid")
            .num_columns(2)
            .spacing([10.0, 3.0])
            .show(ui, |ui| {
                ui.label("Safety Factor:")
                    .on_hover_text(
                        "Design safety factor = break strength ÷ 1.5 cm averaged tension (mesh-independent characteristic length). Below 1.0 means failure is predicted.",
                    );
                let (ic, lbl, col) = sf_status(tel, pal);
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 4.0;
                    icons::icon_inline(ui, ic, 12.5, col);
                    ui.label(
                        RichText::new(format!(
                            "{lbl} — {} ({:.2}×)",
                            tel.failure_mode, tel.overall_safety_factor
                        ))
                        .strong()
                        .color(col),
                    )
                    .on_hover_text(format!(
                        "1.5 cm averaged — Cloth SF: {:.2}× · Seam SF: {:.2}×\nRaw nodal peak SF: {:.2}×",
                        tel.cloth_safety_factor, tel.seam_safety_factor, tel.peak_nodal_safety_factor
                    ));
                });
                ui.end_row();

                if let Some(snap) = field_snapshot
                    && !snap.weakest_point.is_empty()
                    && snap.weakest_point != "—"
                {
                    ui.label("Weakest Point:");
                    ui.label(
                        RichText::new(&snap.weakest_point)
                            .small()
                            .strong()
                            .color(if tel.overall_safety_factor < 1.5 {
                                col
                            } else {
                                pal.text_primary
                            }),
                    );
                    ui.end_row();
                }

                ui.label("State:");
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 4.0;
                    if is_settled {
                        icons::icon_inline(ui, IconKind::Success, 12.0, pal.ok);
                        ui.label(RichText::new("Settled (equilibrium)").small().color(pal.ok));
                    } else if tel.step_count == 0 {
                        ui.label(RichText::new("Idle").small().color(pal.text_muted));
                    } else {
                        icons::icon_inline(ui, IconKind::Dot, 10.0, pal.accent);
                        ui.label(RichText::new("Settling…").small().color(pal.text_muted));
                    }
                });
                ui.end_row();

                ui.label("Stress (1.5 cm):");
                ui.add(
                    egui::Label::new(format!(
                        "Cloth {:.1} · Seam {:.1} N/cm ({:.2}%)",
                        tel.max_cloth_tension_n_per_cm,
                        tel.max_seam_tension_n_per_cm,
                        tel.max_cloth_strain_pct
                    ))
                    .wrap(),
                )
                .on_hover_text(format!(
                    "1.5 cm characteristic-length averaged design tension & peak strain.\nRaw unaveraged nodal peak: Cloth {:.1} · Seam {:.1} N/cm",
                    tel.peak_nodal_cloth_tension_n_per_cm, tel.peak_nodal_seam_tension_n_per_cm
                ));
                ui.end_row();

                // Overlap % against the SMALLER chamber volume (L8 + A2)
                if !tel.volumes.is_empty() {
                    let ref_vol = tel
                        .volumes
                        .iter()
                        .filter(|v| v.volume_liters > 0.01)
                        .min_by(|a, b| a.volume_liters.total_cmp(&b.volume_liters))
                        .map(|v| (v.chamber_id, v.volume_liters));
                    let pct_str = match ref_vol {
                        Some((cid, vol)) => {
                            format!(" ({:.1}% of C{cid})", (tel.overlap_liters / vol) * 100.0)
                        }
                        None => String::new(),
                    };
                    let (ov_ic, ov_tag, ov_col) = if tel.overlap_liters < 0.05 {
                        (IconKind::Success, "Low", pal.ok)
                    } else if tel.overlap_liters < 0.25 {
                        (IconKind::Warning, "Med", pal.warn)
                    } else {
                        (IconKind::Error, "High", pal.err)
                    };
                    ui.label(if tel.volumes.len() >= 2 {
                        "Chamber Overlap:"
                    } else {
                        "Self-Overlap:"
                    });
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 4.0;
                        icons::icon_inline(ui, ov_ic, 12.0, ov_col);
                        ui.label(
                            RichText::new(format!("{ov_tag} {:.3} L{pct_str}", tel.overlap_liters))
                                .strong()
                                .color(ov_col),
                        )
                        .on_hover_text(
                            "Inter-chamber or self-penetration volume. Percentage is relative to the smallest non-empty chamber.",
                        );
                    });
                    ui.end_row();
                }

                // Intersections (A2)
                let (is_ic, is_tag, is_col) = if tel.intersection_count == 0 {
                    (IconKind::Success, "Clean", pal.ok)
                } else if tel.intersection_count < 4 {
                    (IconKind::Warning, "Minor", pal.warn)
                } else {
                    (IconKind::Error, "Pierced", pal.err)
                };
                ui.label("Intersections:");
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 4.0;
                    icons::icon_inline(ui, is_ic, 12.0, is_col);
                    ui.label(
                        RichText::new(format!("{is_tag} ({})", tel.intersection_count))
                            .strong()
                            .color(is_col),
                    )
                    .on_hover_text(
                        "Non-adjacent edge-triangle piercings detected via spatial hash.",
                    );
                });
                ui.end_row();

                if tel.contact_count > 0 {
                    ui.label("Contact:");
                    ui.add(
                        egui::Label::new(
                            RichText::new(format!(
                                "{} · {:.1} N · {:.1} kPa · {:.2} mm",
                                tel.contact_count,
                                tel.total_contact_force_n,
                                tel.max_contact_pressure_kpa,
                                tel.max_penetration_mm
                            ))
                            .small()
                            .color(pal.text_muted),
                        )
                        .wrap(),
                    )
                    .on_hover_text(
                        "Active self-contacts · total normal force · peak smoothed contact pressure · max penetration below the enforcement thickness.",
                    );
                    ui.end_row();
                }

                ui.label("Timing:");
                let compute_rtf_str = if tel.last_step_ms > 0.05 {
                    format!("{:.1}×", (1000.0 / 60.0) / tel.last_step_ms)
                } else {
                    "—".into()
                };
                ui.add(
                    egui::Label::new(
                        RichText::new(format!(
                            "t={:.2}s · {:.1}ms ({compute_rtf_str}) · {} tris",
                            tel.sim_time_s, tel.last_step_ms, tel.triangle_count
                        ))
                        .small()
                        .color(pal.text_muted),
                    )
                    .wrap(),
                );
                ui.end_row();
            });

        // Chamber Volume Grid Table (L8: ● | Name | V (L) | P (kPa) | Mode)
        if !tel.volumes.is_empty() {
            ui.add_space(3.0);
            egui::Grid::new("sim_ch_vol_table")
                .num_columns(5)
                .striped(true)
                .spacing([6.0, 2.0])
                .show(ui, |ui| {
                    ui.label(RichText::new("").small());
                    ui.label(RichText::new("Chamber").small().strong().color(pal.text_muted));
                    ui.label(RichText::new("V (L)").small().strong().color(pal.text_muted));
                    ui.label(RichText::new("P (kPa)").small().strong().color(pal.text_muted));
                    ui.label(RichText::new("Mode").small().strong().color(pal.text_muted));
                    ui.end_row();
                    for v in &tel.volumes {
                        let ch_info = project.chambers.iter().find(|c| c.id == v.chamber_id);
                        let dot_col = ch_info
                            .map(|c| parse_hex_color32(&c.color, 255))
                            .unwrap_or(pal.accent);
                        let (r, _) = ui.allocate_exact_size(egui::vec2(8.0, 8.0), egui::Sense::hover());
                        ui.painter().circle_filled(r.center(), 3.8, dot_col);
                        let cname = ch_info
                            .map(|c| c.name.as_str())
                            .unwrap_or("Chamber");
                        ui.label(RichText::new(cname).small());
                        ui.label(RichText::new(format!("{:.2}", v.volume_liters)).small().monospace());
                        ui.label(RichText::new(format!("{:.1}", v.pressure_kpa)).small().monospace());
                        ui.label(
                            RichText::new(if v.sealed { "Sealed" } else { "Regulated" })
                                .small()
                                .color(if v.sealed { pal.warn } else { pal.text_muted }),
                        );
                        ui.end_row();
                    }
                });
        }

        if let Some(n) = &tel.newton_ipc {
            let (ic, txt, col) = if n.converged {
                (IconKind::Success, "Newton-IPC converged".to_owned(), pal.accent)
            } else {
                (
                    IconKind::Refresh,
                    format!("Newton-IPC solving · load {:.0}%", n.load_factor * 100.0),
                    pal.warn,
                )
            };
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 4.0;
                icons::icon_inline(ui, ic, 12.0, col);
                ui.label(RichText::new(txt).small().color(col)).on_hover_text(
                    "Static equilibrium solve: Newton iterations on the total energy with barrier contact. Results are final once converged.",
                );
            });
            let dmin = if n.min_distance_m.is_finite() {
                format!("{:.2} mm", n.min_distance_m * 1e3)
            } else {
                "—".to_owned()
            };
            ui.label(
                RichText::new(format!(
                    "|grad E| {:.1e} · iters {} · alpha {:.2} · barriers {} · gap min {dmin}",
                    n.residual, n.iterations, n.alpha, n.active_barriers
                ))
                .small()
                .color(pal.text_muted),
            )
            .on_hover_text(
                "|grad E|: largest residual force relative to p*edge^2 (converged below 1e-4). alpha: last line-search step. Barriers: active contact pairs within d_hat. Gap min: smallest contact distance (never zero).",
            );
            if !n.status.is_empty() && !n.converged {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 4.0;
                    icons::icon_inline(ui, IconKind::Warning, 12.0, pal.warn);
                    ui.label(RichText::new(&n.status).small().color(pal.warn));
                });
            }
        }

        if tel.backtrack_count > 0 {
            let bt_col = if tel.last_step_backtracked {
                pal.warn
            } else {
                pal.accent
            };
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 4.0;
                icons::icon_inline(ui, IconKind::Warning, 12.0, bt_col);
                ui.label(
                    RichText::new(format!(
                        "Adaptive Backtrack: {} recovery step(s)",
                        tel.backtrack_count
                    ))
                    .small()
                    .color(bt_col),
                )
                .on_hover_text(
                    "Detected sudden buckling/instability and automatically re-simulated with smaller substeps + extra damping",
                );
            });
        }
        let reasons = tel.stabilization_reasons();
        if !reasons.is_empty() {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 4.0;
                icons::icon_inline(ui, IconKind::Warning, 12.0, pal.warn);
                ui.label(
                    RichText::new(format!("Stabilized: {}", reasons.join(", ")))
                        .small()
                        .color(pal.warn),
                )
                .on_hover_text(
                    "Numerical stabilizers altered the physics this frame; treat stresses as approximate. Use the Validation quality preset to disable the startup ramp and backtracking.",
                );
            });
        }
        let resid_txt = if tel.convergence_residual.is_finite() {
            format!("{:.1e} edge", tel.convergence_residual)
        } else {
            "n/a (GPU)".to_owned()
        };
        ui.label(
            RichText::new(format!(
                "Residual {resid_txt} · inertia ×{:.0}",
                tel.effective_mass_ratio
            ))
            .small()
            .color(pal.text_muted),
        )
        .on_hover_text(
            "Residual: largest position correction in the last solver iteration, relative to mean edge length (lower = better converged).\nInertia: effective fabric mass / real fabric mass used by the quasi-static solver.",
        );
        if tel.was_resolution_clamped {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 4.0;
                icons::icon_inline(ui, IconKind::Warning, 12.0, pal.warn);
                ui.label(
                    RichText::new(format!(
                        "Mesh clamped to {:.2} cm (interactive cap)",
                        tel.effective_resolution_cm
                    ))
                    .small()
                    .color(pal.warn),
                );
            });
        }

        // Rolling Sparkline Plot (~64 px tall with Pmax/Bend min/max axis labels & actual time span — A4)
        // Allocate a compact minimum width (120 px) so the plot never pushes the side panel wider
        // or blocks shrinking, then paint across the full available width inside the clip rect.
        if state.telemetry_history.len() >= 2 {
            ui.add_space(4.0);
            let avail_w = (ui.available_width() - 2.0).max(120.0);
            let (min_rect, _) =
                ui.allocate_exact_size(egui::vec2(120.0, 64.0), egui::Sense::hover());
            let plot_rect = egui::Rect::from_min_size(min_rect.min, egui::vec2(avail_w, 64.0));
            let painter = ui.painter_at(plot_rect);
            painter.rect_filled(plot_rect, 4.0, pal.sparkline_bg);
            painter.rect_stroke(
                plot_rect,
                4.0,
                Stroke::new(1.0, pal.sparkline_grid),
                egui::StrokeKind::Inside,
            );

            let max_p = state
                .telemetry_history
                .iter()
                .map(|s| s.2)
                .fold(25.0_f64, f64::max);
            let min_p = state
                .telemetry_history
                .iter()
                .map(|s| s.2)
                .fold(max_p, f64::min)
                .min(0.0);
            let max_b = state
                .telemetry_history
                .iter()
                .map(|s| s.3)
                .fold(15.0_f64, f64::max);
            let min_b = state
                .telemetry_history
                .iter()
                .map(|s| s.3)
                .fold(max_b, f64::min)
                .min(0.0);

            let y_top = plot_rect.min.y + 16.0;
            let y_bot = plot_rect.max.y - 14.0;
            let y_mid = (y_top + y_bot) * 0.5;
            painter.line_segment(
                [Pos2::new(plot_rect.min.x + 4.0, y_mid), Pos2::new(plot_rect.max.x - 4.0, y_mid)],
                Stroke::new(0.8, pal.sparkline_grid),
            );

            let n = state.telemetry_history.len();
            let x_span = (plot_rect.width() - 8.0).max(10.0);
            let y_span = (y_bot - y_top).max(8.0);
            let p_range = (max_p - min_p).max(1.0);
            let b_range = (max_b - min_b).max(1.0);

            let mut p_pts = Vec::with_capacity(n);
            let mut b_pts = Vec::with_capacity(n);
            for (i, &(_, _, p_kpa, bend_deg)) in state.telemetry_history.iter().enumerate() {
                let tx = plot_rect.min.x + 4.0 + (i as f32 / (n - 1).max(1) as f32) * x_span;
                let yp = y_bot - (((p_kpa - min_p) / p_range).clamp(0.0, 1.0) as f32) * y_span;
                let yb = y_bot - (((bend_deg - min_b) / b_range).clamp(0.0, 1.0) as f32) * y_span;
                p_pts.push(Pos2::new(tx, yp));
                b_pts.push(Pos2::new(tx, yb));
            }
            for w in p_pts.windows(2) {
                painter.line_segment([w[0], w[1]], Stroke::new(1.6, pal.sparkline_pmax));
            }
            for w in b_pts.windows(2) {
                painter.line_segment([w[0], w[1]], Stroke::new(1.5, pal.sparkline_bend));
            }

            let last_p = state.telemetry_history.back().map(|s| s.2).unwrap_or(0.0);
            let last_b = state.telemetry_history.back().map(|s| s.3).unwrap_or(0.0);
            let span_s = (state.telemetry_history.back().map(|s| s.1).unwrap_or(0.0)
                - state.telemetry_history.front().map(|s| s.1).unwrap_or(0.0))
            .max(0.0);

            painter.text(
                Pos2::new(plot_rect.min.x + 6.0, plot_rect.min.y + 8.0),
                egui::Align2::LEFT_CENTER,
                format!("Pmax {last_p:.1} kPa (0–{max_p:.0})"),
                theme::font_mono_small(),
                pal.sparkline_pmax,
            );
            painter.text(
                Pos2::new(plot_rect.max.x - 6.0, plot_rect.min.y + 8.0),
                egui::Align2::RIGHT_CENTER,
                format!("Bend {last_b:.1}° (0–{max_b:.0})"),
                theme::font_mono_small(),
                pal.sparkline_bend,
            );
            painter.text(
                Pos2::new(plot_rect.center().x, plot_rect.max.y - 7.0),
                egui::Align2::CENTER_CENTER,
                format!("last {:.1} s", span_s),
                theme::font_mono_small(),
                pal.text_weak,
            );
        }
    });

    ui.add_space(4.0);

    // =========================================================================
    // 2. Chambers & Valves (Collapsible, B6, B7, L5, L8, L9, L10, A5)
    // =========================================================================
    let sealed_cnt = project.chambers.iter().filter(|c| c.sealed).count();
    let ch_summary = if sealed_cnt > 0 {
        format!(
            "Chambers & Valves ({} · {sealed_cnt} sealed)",
            project.chambers.len()
        )
    } else {
        format!("Chambers & Valves ({})", project.chambers.len())
    };
    egui::CollapsingHeader::new(ch_summary)
        .id_salt("sim_sec_chambers")
        .default_open(true)
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                if ui
                    .button("+ Chamber")
                    .on_hover_text("Add a new independent pressure compartment")
                    .clicked()
                {
                    edit_ctx.begin_edit(project);
                    let next_id = project.chambers.iter().map(|c| c.id).max().unwrap_or(0) + 1;
                    let color =
                        CHAMBER_COLORS[(next_id as usize - 1) % CHAMBER_COLORS.len()].to_string();
                    project.chambers.push(Chamber::new(
                        next_id,
                        format!("Chamber {next_id}"),
                        0.0,
                        color,
                    ));
                    out.project_changed = true;
                    out.commit_history = true;
                    out.rebuild_mesh = true;
                    out.set_status(StatusMsg::info(format!("Added Chamber {next_id}.")));
                }
                // Undoable Vent All (B7)
                if ui
                    .button("Vent All")
                    .on_hover_text("Unseal and vent all chambers to 0 kPa (undoable via Ctrl+Z)")
                    .clicked()
                {
                    edit_ctx.begin_edit(project);
                    for ch in &mut project.chambers {
                        ch.sealed = false;
                        ch.pressure_kpa = 0.0;
                    }
                    out.project_changed = true;
                    out.commit_history = true;
                    out.live_sim_update = true;
                    out.set_status(StatusMsg::info("Vented all chambers to 0 kPa — Ctrl+Z to undo."));
                }
                let all_sealed =
                    !project.chambers.is_empty() && project.chambers.iter().all(|c| c.sealed);
                if ui
                    .button(if all_sealed { "Unseal All" } else { "Seal All" })
                    .on_hover_text(
                        "Toggle closed-volume Ideal Gas (PV = nRT) on every chamber (undoable via Ctrl+Z)",
                    )
                    .clicked()
                {
                    edit_ctx.begin_edit(project);
                    let next_sealed = !all_sealed;
                    for ch in &mut project.chambers {
                        ch.sealed = next_sealed;
                    }
                    out.project_changed = true;
                    out.commit_history = true;
                    out.live_sim_update = true;
                    out.set_status(StatusMsg::info(if next_sealed {
                        "Sealed all chambers (Ideal Gas) — Ctrl+Z to undo."
                    } else {
                        "Unsealed all chambers to regulated setpoints — Ctrl+Z to undo."
                    }));
                }
            });

            // Configurable Pressure Slider Range (defaults to 0..50 kPa; non-clamping so out-of-range
            // values remain intact and widening the panel gives proportionally finer slider control)
            if !state.pressure_slider_min_kpa.is_finite() {
                state.pressure_slider_min_kpa = 0.0;
            }
            if !state.pressure_slider_max_kpa.is_finite() {
                state.pressure_slider_max_kpa = 50.0;
            }
            if state.pressure_slider_max_kpa < state.pressure_slider_min_kpa + 1.0 {
                state.pressure_slider_max_kpa = state.pressure_slider_min_kpa + 1.0;
            }
            ui.horizontal(|ui| {
                ui.label(RichText::new("Slider Range:").small().color(pal.text_muted))
                    .on_hover_text(
                        "Configure min & max pressure (kPa) for the reservoir and chamber sliders. Widen this panel for finer drag resolution.",
                    );
                let min_resp = ui.add(
                    egui::DragValue::new(&mut state.pressure_slider_min_kpa)
                        .range(-95.0..=999.0)
                        .speed(0.5)
                        .fixed_decimals(0)
                        .suffix(" kPa"),
                );
                if min_resp.changed()
                    && state.pressure_slider_min_kpa > state.pressure_slider_max_kpa - 1.0
                {
                    state.pressure_slider_max_kpa = (state.pressure_slider_min_kpa + 1.0).min(1000.0);
                }
                ui.label(RichText::new("–").small().color(pal.text_muted));
                let max_resp = ui.add(
                    egui::DragValue::new(&mut state.pressure_slider_max_kpa)
                        .range(-94.0..=1000.0)
                        .speed(0.5)
                        .fixed_decimals(0)
                        .suffix(" kPa"),
                );
                if max_resp.changed()
                    && state.pressure_slider_max_kpa < state.pressure_slider_min_kpa + 1.0
                {
                    state.pressure_slider_min_kpa = (state.pressure_slider_max_kpa - 1.0).max(-95.0);
                }
                let is_default_range = (state.pressure_slider_min_kpa - 0.0).abs() < 1e-6
                    && (state.pressure_slider_max_kpa - 50.0).abs() < 1e-6;
                if !is_default_range
                    && ui
                        .small_button("0–50")
                        .on_hover_text("Reset pressure slider range to 0–50 kPa")
                        .clicked()
                {
                    state.pressure_slider_min_kpa = 0.0;
                    state.pressure_slider_max_kpa = 50.0;
                }
                ui.checkbox(&mut state.pressure_slider_log, "Log")
                    .on_hover_text(
                        "Use logarithmic slider scale (finer precision at low balloon pressures 0.05–5 kPa)",
                    );
            });
            let p_min = state.pressure_slider_min_kpa;
            let p_max = state.pressure_slider_max_kpa.max(p_min + 1.0);

            // Air Reservoir slider (uses configurable range; reserves full DragValue + spacing so it never pushes the panel wider)
            ui.label(RichText::new("Air Reservoir:").small().strong())
                .on_hover_text("Supply tank gauge pressure for Hold-to-Inflate solenoid valves");
            ui.horizontal(|ui| {
                let value_box_w = 104.0;
                ui.spacing_mut().slider_width = (ui.available_width() - value_box_w).max(60.0);
                let resp = ui.add(
                    egui::Slider::new(
                        &mut project.sim_settings.reservoir_pressure_kpa,
                        p_min..=p_max,
                    )
                    .clamping(egui::SliderClamping::Never)
                    .max_decimals(2)
                    .suffix(" kPa"),
                );
                if resp.changed() {
                    edit_ctx.begin_edit(project);
                    out.project_changed = true;
                    out.live_sim_update = true;
                }
                if resp.drag_stopped() {
                    out.commit_history = true;
                }
            });

            if !project.chambers.is_empty() {
                state.active_valve_chamber_idx =
                    state.active_valve_chamber_idx.min(project.chambers.len() - 1);
                ui.label(
                    RichText::new("Tip: Hold Q (Inflate) / A (Vent) for active chamber · [ / ] to switch")
                        .small()
                        .color(pal.text_weak),
                );
            }

            let can_delete_chamber = project.chambers.len() > 1;
            let mut chamber_to_delete: Option<i32> = None;

            for ci in 0..project.chambers.len() {
                let ch_id = project.chambers[ci].id;
                let ch_color = project.chambers[ci].color.clone();
                let is_kbd_active = ci == state.active_valve_chamber_idx;
                let vol_info = tel.volumes.iter().find(|v| v.chamber_id == ch_id);
                let live_p = vol_info
                    .map(|v| v.pressure_kpa)
                    .unwrap_or(project.chambers[ci].pressure_kpa);
                let mass_g = vol_info.map(|v| v.air_mass_g).unwrap_or(0.0);
                let flow_gs = vol_info.map(|v| v.flow_rate_g_per_s).unwrap_or(0.0);
                let ch_issue = issues
                    .iter()
                    .find(|iss| iss.target == IssueTarget::Chamber(ch_id));

                let frame = egui::Frame::group(ui.style()).stroke(Stroke::new(
                    if is_kbd_active { 1.4 } else { 1.0 },
                    if is_kbd_active {
                        pal.accent
                    } else {
                        pal.vp_hud_border
                    },
                ));
                frame.show(ui, |ui| {
                    ui.horizontal(|ui| {
                        let dot_col = parse_hex_color32(&ch_color, 255);
                        let (r, dot_resp) =
                            ui.allocate_exact_size(egui::vec2(12.0, 12.0), egui::Sense::click());
                        ui.painter().circle_filled(r.center(), 4.8, dot_col);
                        if dot_resp
                            .on_hover_text("Click to target this chamber for Q/A keyboard valves")
                            .clicked()
                        {
                            state.active_valve_chamber_idx = ci;
                        }
                        let mut cname = project.chambers[ci].name.clone();
                        if editable_name_field(ui, &mut cname, 102.0, pal).changed() {
                            edit_ctx.begin_edit(project);
                            project.chambers[ci].name = cname;
                            out.project_changed = true;
                        }
                        if let Some(iss) = ch_issue {
                            icons::icon_inline(ui, IconKind::Warning, 13.0, pal.warn)
                                .on_hover_text(&iss.message);
                        }
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            if can_delete_chamber
                                && delete_icon_button(ui, "Delete chamber", pal).clicked()
                            {
                                chamber_to_delete = Some(ch_id);
                            }
                            if ui
                                .button("Vent")
                                .on_hover_text(
                                    "Unseal and set this chamber setpoint to 0 kPa (Ctrl+Z to undo)",
                                )
                                .clicked()
                            {
                                edit_ctx.begin_edit(project);
                                project.chambers[ci].sealed = false;
                                project.chambers[ci].pressure_kpa = 0.0;
                                out.project_changed = true;
                                out.commit_history = true;
                                out.live_sim_update = true;
                            }
                            let is_sealed = project.chambers[ci].sealed;
                            let seal_lbl = if is_sealed { "Sealed" } else { "Regulated" };
                            let seal_btn = if is_sealed {
                                egui::Button::new(RichText::new(seal_lbl).small().color(pal.warn))
                            } else {
                                egui::Button::new(RichText::new(seal_lbl).small())
                            };
                            if ui
                                .add(seal_btn)
                                .on_hover_text(
                                    "Toggle Closed Volume (Ideal Gas PV = nRT) vs Constant-Pressure Regulator",
                                )
                                .clicked()
                            {
                                edit_ctx.begin_edit(project);
                                project.chambers[ci].sealed = !is_sealed;
                                out.project_changed = true;
                                out.commit_history = true;
                                out.live_sim_update = true;
                            }
                        });
                    });

                    // B7: Always display setpoint & live pressure separately, plus psi & cm H₂O!
                    let is_sealed = project.chambers[ci].sealed;
                    let ref_p = if is_sealed {
                        live_p
                    } else {
                        project.chambers[ci].pressure_kpa
                    };
                    let ref_psi = ref_p / 6.894_757;
                    let ref_cmh2o = ref_p * 10.197_16;
                    ui.horizontal_wrapped(|ui| {
                        ui.label(
                            RichText::new(format!(
                                "Set {:.2} kPa · Live {:.2} kPa",
                                project.chambers[ci].pressure_kpa, live_p
                            ))
                            .small()
                            .monospace()
                            .color(if is_sealed { pal.warn } else { pal.text_muted }),
                        )
                        .on_hover_text(format!(
                            "{ref_p:.3} kPa = {ref_psi:.3} psi = {ref_cmh2o:.1} cm H₂O"
                        ));
                        ui.label(
                            RichText::new(format!("({ref_psi:.2} psi · {ref_cmh2o:.0} cmH₂O)"))
                                .small()
                                .monospace()
                                .color(pal.text_weak),
                        );
                        if is_sealed {
                            ui.label(
                                RichText::new(format!("· {mass_g:.2} g"))
                                    .small()
                                    .color(pal.text_weak),
                            );
                        }
                        if flow_gs.abs() > 1e-3 {
                            let fc = if flow_gs > 0.0 { pal.ok } else { pal.err };
                            ui.label(
                                RichText::new(format!("{flow_gs:+.2} g/s"))
                                    .small()
                                    .strong()
                                    .color(fc),
                            );
                        }
                    });

                    // Chamber Pressure Slider (configurable range, linear or log scale)
                    ui.horizontal(|ui| {
                        let value_box_w = 104.0;
                        ui.spacing_mut().slider_width =
                            (ui.available_width() - value_box_w).max(60.0);
                        let mut sp = project.chambers[ci].pressure_kpa;
                        let mut slider = egui::Slider::new(&mut sp, p_min..=p_max)
                            .clamping(egui::SliderClamping::Never)
                            .max_decimals(2)
                            .suffix(" kPa");
                        if state.pressure_slider_log && p_min >= 0.0 {
                            slider = slider.logarithmic(true).smallest_positive(0.05);
                        }
                        let resp = ui.add(slider);
                        if resp.changed() {
                            edit_ctx.begin_edit(project);
                            project.chambers[ci].pressure_kpa = sp;
                            out.project_changed = true;
                            out.live_sim_update = true;
                        }
                        if resp.drag_stopped() {
                            out.commit_history = true;
                        }
                    });

                    // Solenoid valve push buttons + keyboard hold state (B7 + A5: never overwrites setpoint!)
                    let kbd_cmd = kbd_valve_action
                        .filter(|&(cid, _)| cid == ch_id)
                        .map(|(_, a)| a)
                        .unwrap_or(ValveAction::Closed);
                    let mut valve_cmd = kbd_cmd;

                    ui.horizontal(|ui| {
                        let mut inf_btn = egui::Button::new(
                            RichText::new("+ Inflate (Hold)")
                                .small()
                                .color(if kbd_cmd == ValveAction::Inflate {
                                    pal.err_banner_fg
                                } else {
                                    pal.ok
                                }),
                        )
                        .sense(egui::Sense::click_and_drag());
                        if kbd_cmd == ValveAction::Inflate {
                            inf_btn = inf_btn.fill(pal.ok);
                        }
                        let inf_resp = ui.add(inf_btn).on_hover_text(format!(
                            "Hold (or press Q) to open inlet solenoid from {:.0} kPa reservoir. Preserves saved setpoint.",
                            project.sim_settings.reservoir_pressure_kpa
                        ));
                        if inf_resp.is_pointer_button_down_on() {
                            state.active_valve_chamber_idx = ci;
                            valve_cmd = ValveAction::Inflate;
                            ui.painter().rect_stroke(
                                inf_resp.rect,
                                3.0,
                                Stroke::new(2.0, pal.ok),
                                egui::StrokeKind::Inside,
                            );
                            if !project.chambers[ci].sealed {
                                project.chambers[ci].sealed = true;
                                out.project_changed = true;
                            }
                        }

                        let mut vent_btn = egui::Button::new(
                            RichText::new("- Vent (Hold)")
                                .small()
                                .color(if kbd_cmd == ValveAction::Vent {
                                    pal.err_banner_fg
                                } else {
                                    pal.err
                                }),
                        )
                        .sense(egui::Sense::click_and_drag());
                        if kbd_cmd == ValveAction::Vent {
                            vent_btn = vent_btn.fill(pal.err);
                        }
                        let vent_resp = ui.add(vent_btn).on_hover_text(
                            "Hold (or press A) to open exhaust solenoid to atmosphere. Preserves saved setpoint.",
                        );
                        if vent_resp.is_pointer_button_down_on() {
                            state.active_valve_chamber_idx = ci;
                            valve_cmd = ValveAction::Vent;
                            ui.painter().rect_stroke(
                                vent_resp.rect,
                                3.0,
                                Stroke::new(2.0, pal.err),
                                egui::StrokeKind::Inside,
                            );
                            if !project.chambers[ci].sealed {
                                project.chambers[ci].sealed = true;
                                out.project_changed = true;
                            }
                        }
                    });
                    if kbd_cmd != ValveAction::Closed && !project.chambers[ci].sealed {
                        project.chambers[ci].sealed = true;
                        out.project_changed = true;
                    }
                    out.valve_commands.push((ch_id, valve_cmd));

                    let (orif_mm, hose_id_mm, hose_len_m) = (
                        project.chambers[ci].valve_orifice_mm,
                        project.chambers[ci].hose_inner_diam_mm,
                        project.chambers[ci].hose_length_m,
                    );
                    egui::CollapsingHeader::new(
                        RichText::new(format!(
                            "Valve & Hose (Ø {orif_mm:.1} mm · Ø {hose_id_mm:.1} mm × {hose_len_m:.1} m)"
                        ))
                        .small()
                        .color(pal.text_muted),
                    )
                    .id_salt(format!("valve_cfg_{ch_id}"))
                    .default_open(false)
                    .show(ui, |ui| {
                        egui::Grid::new(format!("valve_grid_{ch_id}"))
                            .num_columns(2)
                            .spacing([8.0, 3.0])
                            .show(ui, |ui| {
                                let mut o = project.chambers[ci].valve_orifice_mm;
                                ui.label(RichText::new("Orifice Ø:").small());
                                if ui
                                    .add(
                                        egui::Slider::new(&mut o, 0.3..=12.0)
                                            .suffix(" mm")
                                            .step_by(0.1),
                                    )
                                    .changed()
                                {
                                    edit_ctx.begin_edit(project);
                                    project.chambers[ci].valve_orifice_mm = o;
                                    out.project_changed = true;
                                    out.live_sim_update = true;
                                }
                                ui.end_row();
                                let mut h = project.chambers[ci].hose_inner_diam_mm;
                                ui.label(RichText::new("Hose ID:").small());
                                if ui
                                    .add(
                                        egui::Slider::new(&mut h, 1.0..=20.0)
                                            .suffix(" mm")
                                            .step_by(0.2),
                                    )
                                    .changed()
                                {
                                    edit_ctx.begin_edit(project);
                                    project.chambers[ci].hose_inner_diam_mm = h;
                                    out.project_changed = true;
                                    out.live_sim_update = true;
                                }
                                ui.end_row();
                                let mut l = project.chambers[ci].hose_length_m;
                                ui.label(RichText::new("Hose Length:").small());
                                if ui
                                    .add(
                                        egui::Slider::new(&mut l, 0.05..=15.0)
                                            .suffix(" m")
                                            .step_by(0.05),
                                    )
                                    .changed()
                                {
                                    edit_ctx.begin_edit(project);
                                    project.chambers[ci].hose_length_m = l;
                                    out.project_changed = true;
                                    out.live_sim_update = true;
                                }
                                ui.end_row();
                            });
                    });
                });
            }

            if let Some(cid) = chamber_to_delete {
                edit_ctx.begin_edit(project);
                project.chambers.retain(|c| c.id != cid);
                for p in &mut project.pieces {
                    if p.chamber_in == Some(cid) {
                        p.chamber_in = None;
                    }
                    if p.chamber_out == Some(cid) {
                        p.chamber_out = None;
                    }
                }
                hidden_chamber_ids.remove(&cid);
                out.project_changed = true;
                out.commit_history = true;
                out.rebuild_mesh = true;
                out.set_status(StatusMsg::info(format!(
                    "Removed Chamber {cid} — Ctrl+Z to undo."
                )));
            }
        });

    ui.add_space(4.0);

    // =========================================================================
    // 3. Loads (Weights, Gravity, Floor, Press Plate — L5 + B6 + L9 + A2 + A5)
    // =========================================================================
    let active_w_kg: f64 = project
        .weights
        .iter()
        .filter(|w| w.enabled)
        .map(|w| w.mass_kg)
        .sum();
    let loads_summary = if project.weights.is_empty() && !project.sim_settings.press_plate_enabled {
        format!(
            "Loads — {}",
            if project.sim_settings.gravity_enabled {
                "Gravity ON"
            } else {
                "Zero-G"
            }
        )
    } else {
        format!(
            "Loads — {:.1} kg{}",
            active_w_kg,
            if project.sim_settings.press_plate_enabled {
                format!(" + {:.0} N plate", project.sim_settings.press_plate_load_n)
            } else {
                String::new()
            }
        )
    };
    egui::CollapsingHeader::new(loads_summary)
        .id_salt("sim_sec_loads")
        .default_open(false)
        .show(ui, |ui| {
            if ui
                .checkbox(
                    &mut project.sim_settings.gravity_enabled,
                    "Gravity (9.81 m/s²)",
                )
                .changed()
            {
                edit_ctx.begin_edit(project);
                out.project_changed = true;
                out.commit_history = true;
                out.live_sim_update = true;
            }
            if ui
                .checkbox(&mut project.sim_settings.floor_enabled, "Fixed Floor Plane")
                .changed()
            {
                edit_ctx.begin_edit(project);
                out.project_changed = true;
                out.commit_history = true;
                out.live_sim_update = true;
            }
            if ui
                .checkbox(
                    &mut project.sim_settings.press_plate_enabled,
                    "Weighted Press Plate",
                )
                .changed()
            {
                edit_ctx.begin_edit(project);
                out.project_changed = true;
                out.commit_history = true;
                out.live_sim_update = true;
            }
            if project.sim_settings.press_plate_enabled {
                egui::Grid::new("plate_load_grid")
                    .num_columns(2)
                    .spacing([8.0, 4.0])
                    .show(ui, |ui| {
                        ui.label("Plate Load:");
                        let r = ui.add(
                            egui::Slider::new(
                                &mut project.sim_settings.press_plate_load_n,
                                0.0..=300.0,
                            )
                            .suffix(" N"),
                        );
                        if r.changed() {
                            edit_ctx.begin_edit(project);
                            out.project_changed = true;
                            out.live_sim_update = true;
                        }
                        if r.drag_stopped() {
                            out.commit_history = true;
                        }
                        ui.end_row();

                        ui.label("Plate Size:").on_hover_text(
                            "Square plate footprint width in cm (0 = full-width infinite plate)",
                        );
                        let rs = ui.add(
                            egui::DragValue::new(&mut project.sim_settings.press_plate_size_cm)
                                .range(0.0..=250.0)
                                .speed(0.5)
                                .fixed_decimals(1)
                                .suffix(" cm"),
                        );
                        if rs.changed() {
                            edit_ctx.begin_edit(project);
                            out.project_changed = true;
                            out.live_sim_update = true;
                        }
                        if rs.drag_stopped() {
                            out.commit_history = true;
                        }
                        ui.end_row();

                        let loaded_h_cm = ((tel.press_plate_y - tel.floor_y).max(0.0)) * 100.0;
                        let mean_kpa = if tel.plate_contact_area_cm2 > 1e-3 {
                            (tel.plate_force_n / (tel.plate_contact_area_cm2 * 1e-4)) * 1e-3
                        } else {
                            0.0
                        };
                        ui.label("Plate Force:");
                        ui.label(
                            RichText::new(format!(
                                "{:.1} N (target {:.1} N / {:.1} kg)",
                                tel.plate_force_n,
                                project.sim_settings.press_plate_load_n,
                                project.sim_settings.press_plate_load_n / 9.81
                            ))
                            .small()
                            .monospace(),
                        );
                        ui.end_row();

                        ui.label("Contact Area:");
                        ui.label(
                            RichText::new(format!(
                                "{:.0} cm² (mean {mean_kpa:.2} kPa)",
                                tel.plate_contact_area_cm2
                            ))
                            .small()
                            .monospace(),
                        );
                        ui.end_row();

                        ui.label("Height:");
                        ui.label(
                            RichText::new(format!(
                                "{loaded_h_cm:.1} cm (unloaded {:.1} cm)",
                                tel.plate_unloaded_height_cm
                            ))
                            .small()
                            .monospace(),
                        );
                        ui.end_row();
                    });
            }

            ui.separator();
            ui.horizontal(|ui| {
                ui.label(RichText::new("Mounted Weights").strong());
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    let can_add = !project.pieces.is_empty();
                    if ui
                        .add_enabled(can_add, egui::Button::new("+ Mount"))
                        .on_hover_text(
                            "Attach a payload weight to test 3D deflection & lifting force",
                        )
                        .on_disabled_hover_text(
                            "Add at least one pattern piece before mounting weights",
                        )
                        .clicked()
                    {
                        let target_piece = selection
                            .primary()
                            .and_then(|pid| project.pieces.iter().find(|p| p.id == pid))
                            .or_else(|| project.pieces.first())
                            .cloned();
                        if let Some(piece) = target_piece {
                            edit_ctx.begin_edit(project);
                            let b = get_piece_bounds(&piece);
                            let idx = project.weights.len() + 1;
                            project.weights.push(MountedWeight {
                                id: gen_id("weight"),
                                name: format!("Weight {idx}"),
                                piece_id: piece.id.clone(),
                                x: (b.min_x + b.max_x) * 0.5,
                                y: (b.min_y + b.max_y) * 0.5,
                                radius_cm: 3.0,
                                mass_kg: 1.0,
                                enabled: true,
                            });
                            out.project_changed = true;
                            out.commit_history = true;
                            out.live_sim_update = true;
                            out.set_status(StatusMsg::info(format!(
                                "Mounted Weight {idx} (1.0 kg) on '{}'.",
                                piece.name
                            )));
                        }
                    }
                });
            });

            if project.weights.is_empty() {
                ui.label(
                    RichText::new(
                        "No weights mounted — click '+ Mount' above or use tool 6 in 2D.",
                    )
                    .small()
                    .color(pal.text_muted),
                );
            } else {
                let piece_choices: Vec<(String, String)> = project
                    .pieces
                    .iter()
                    .map(|p| (p.id.clone(), p.name.clone()))
                    .collect();
                let mut weight_to_delete: Option<usize> = None;

                for wi in 0..project.weights.len() {
                    let wid = project.weights[wi].id.clone();
                    let w_issue = issues
                        .iter()
                        .find(|iss| iss.target == IssueTarget::Weight(wid.clone()));
                    egui::Frame::group(ui.style()).show(ui, |ui| {
                        ui.horizontal(|ui| {
                            let mut en = project.weights[wi].enabled;
                            if ui.checkbox(&mut en, "").changed() {
                                edit_ctx.begin_edit(project);
                                project.weights[wi].enabled = en;
                                out.project_changed = true;
                                out.commit_history = true;
                                out.live_sim_update = true;
                            }
                            let mut wname = project.weights[wi].name.clone();
                            if editable_name_field(ui, &mut wname, 108.0, pal).changed() {
                                edit_ctx.begin_edit(project);
                                project.weights[wi].name = wname;
                                out.project_changed = true;
                                out.live_sim_update = true;
                            }
                            if let Some(iss) = w_issue {
                                icons::icon_inline(ui, IconKind::Warning, 13.0, pal.err)
                                    .on_hover_text(&iss.message);
                            }
                            ui.with_layout(
                                egui::Layout::right_to_left(egui::Align::Center),
                                |ui| {
                                    if delete_icon_button(ui, "Remove weight", pal).clicked() {
                                        weight_to_delete = Some(wi);
                                    }
                                    ui.label(
                                        RichText::new(format!(
                                            "{:.1} N",
                                            project.weights[wi].mass_kg * 9.81
                                        ))
                                        .small()
                                        .color(pal.weight),
                                    );
                                },
                            );
                        });

                        // B6: Unified Weight slider 0–200 kg (logarithmic)
                        egui::Grid::new(format!("wt_grid_{wid}"))
                            .num_columns(2)
                            .spacing([8.0, 3.0])
                            .show(ui, |ui| {
                                ui.label(RichText::new("Mass:").small());
                                let mut mass = project.weights[wi].mass_kg;
                                let mr = ui.add(
                                    egui::Slider::new(&mut mass, 0.0..=200.0)
                                        .logarithmic(true)
                                        .suffix(" kg"),
                                );
                                if mr.changed() {
                                    edit_ctx.begin_edit(project);
                                    project.weights[wi].mass_kg = mass;
                                    out.project_changed = true;
                                    out.live_sim_update = true;
                                }
                                if mr.drag_stopped() {
                                    out.commit_history = true;
                                }
                                ui.end_row();
                            });

                        ui.horizontal(|ui| {
                            let cur_pid = project.weights[wi].piece_id.clone();
                            let cur_name = piece_choices
                                .iter()
                                .find(|(id, _)| id == &cur_pid)
                                .map(|(_, n)| n.as_str())
                                .unwrap_or("Missing Piece");
                            egui::ComboBox::from_id_salt(format!("wt_piece_{wid}"))
                                .selected_text(cur_name)
                                .width(105.0)
                                .show_ui(ui, |ui| {
                                    for (pid, pname) in &piece_choices {
                                        if ui.selectable_label(cur_pid == *pid, pname).clicked() {
                                            edit_ctx.begin_edit(project);
                                            project.weights[wi].piece_id = pid.clone();
                                            out.project_changed = true;
                                            out.commit_history = true;
                                            out.live_sim_update = true;
                                        }
                                    }
                                });
                            ui.label(RichText::new("Pad:").small());
                            let mut rad = project.weights[wi].radius_cm;
                            if ui
                                .add(
                                    egui::DragValue::new(&mut rad)
                                        .range(0.5..=20.0)
                                        .speed(0.1)
                                        .suffix(" cm"),
                                )
                                .on_hover_text("Mounting pad radius distributing load over cloth")
                                .changed()
                            {
                                edit_ctx.begin_edit(project);
                                project.weights[wi].radius_cm = rad;
                                out.project_changed = true;
                                out.live_sim_update = true;
                            }
                        });

                        if let Some(wt) = tel.weights.iter().find(|t| t.id == wid) {
                            let (lift_lbl, lift_col) = if wt.lift_cm >= 0.2 {
                                ("↑ Lift", pal.ok)
                            } else if wt.lift_cm <= -1.0 {
                                ("↓ Sag", pal.err)
                            } else {
                                ("· Level", pal.text_primary)
                            };
                            ui.horizontal(|ui| {
                                ui.label(
                                    RichText::new(format!("{lift_lbl} {:+.1} cm", wt.lift_cm))
                                        .small()
                                        .strong()
                                        .color(lift_col),
                                );
                                ui.separator();
                                ui.label(
                                    RichText::new(format!("3D Y: {:.1} cm", wt.pos_m[1] * 100.0))
                                        .small()
                                        .color(pal.text_muted),
                                );
                            });
                        }
                    });
                }

                if let Some(wi) = weight_to_delete {
                    edit_ctx.begin_edit(project);
                    let removed = project.weights.remove(wi);
                    out.project_changed = true;
                    out.commit_history = true;
                    out.live_sim_update = true;
                    out.set_status(StatusMsg::info(format!(
                        "Removed weight '{}' — Ctrl+Z to undo.",
                        removed.name
                    )));
                }
            }
        });

    ui.add_space(4.0);

    // =========================================================================
    // 4. Material (Collapsible, L5, L6 no Strain Scale Max, L8 tooltips & Grid, L10 modified check)
    // =========================================================================
    let modified = is_material_modified(&project.material);
    let mat_header = if modified {
        format!("Material — {} (modified)", project.material.name)
    } else {
        format!("Material — {}", project.material.name)
    };
    egui::CollapsingHeader::new(mat_header)
        .id_salt("sim_sec_material")
        .default_open(false)
        .show(ui, |ui| {
            let presets = fabric_presets();
            let combo_lbl = if modified {
                format!("{} (modified)", project.material.name)
            } else {
                project.material.name.clone()
            };
            egui::ComboBox::from_label("Fabric Preset")
                .selected_text(combo_lbl)
                .show_ui(ui, |ui| {
                    for mat in &presets {
                        if ui
                            .selectable_label(project.material.id == mat.id && !modified, &mat.name)
                            .clicked()
                        {
                            if modified {
                                state.pending_material_preset = Some(mat.clone());
                            } else {
                                edit_ctx.begin_edit(project);
                                project.material = mat.clone();
                                out.project_changed = true;
                                out.commit_history = true;
                                out.live_sim_update = true;
                            }
                        }
                    }
                });
            if !project.material.description.is_empty() {
                ui.label(
                    RichText::new(&project.material.description)
                        .small()
                        .color(pal.text_muted),
                );
            }

            let mut ortho = project.material.is_orthotropic();
            if ui
                .checkbox(&mut ortho, "Woven Bias Anisotropy (45° Diagonal Stretch)")
                .changed()
            {
                edit_ctx.begin_edit(project);
                project.material.orthotropic_enabled = Some(ortho);
                out.project_changed = true;
                out.commit_history = true;
                out.live_sim_update = true;
            }

            if ortho {
                egui::Grid::new("ortho_bias_grid")
                    .num_columns(2)
                    .spacing([8.0, 4.0])
                    .show(ui, |ui| {
                        let mut bias_pct = project.material.bias_ratio() * 100.0;
                        let weft_r = project.material.weft_ratio();
                        let e45_stretch = (1.0 + 1.0 / weft_r + 1.0 / (bias_pct / 100.0)) / 4.0;
                        ui.label(format!("Bias Shear ({e45_stretch:.1}×):"))
                            .on_hover_text("In-plane shear stiffness relative to warp (lower = more 45° bias stretch)");
                        if ui
                            .add(egui::Slider::new(&mut bias_pct, 2.0..=50.0).suffix("%"))
                            .changed()
                        {
                            edit_ctx.begin_edit(project);
                            project.material.bias_shear_ratio = Some(bias_pct / 100.0);
                            out.project_changed = true;
                            out.live_sim_update = true;
                        }
                        ui.end_row();

                        let mut weft_pct = weft_r * 100.0;
                        ui.label("Weft / Warp:")
                            .on_hover_text("Cross-grain (weft) stiffness as a percentage of warp stiffness");
                        if ui
                            .add(egui::Slider::new(&mut weft_pct, 40.0..=120.0).suffix("%"))
                            .changed()
                        {
                            edit_ctx.begin_edit(project);
                            project.material.weft_stiffness_ratio = Some(weft_pct / 100.0);
                            out.project_changed = true;
                            out.live_sim_update = true;
                        }
                        ui.end_row();

                        let mut lock_deg = project.material.shear_lock();
                        ui.label("Shear Lock:")
                            .on_hover_text("Trellis angle where woven yarns jam and rapidly stiffen");
                        if ui
                            .add(egui::Slider::new(&mut lock_deg, 15.0..=55.0).suffix("°"))
                            .changed()
                        {
                            edit_ctx.begin_edit(project);
                            project.material.shear_lock_deg = Some(lock_deg);
                            out.project_changed = true;
                            out.live_sim_update = true;
                        }
                        ui.end_row();

                        let mut m = project.material.clone();
                        if woven_extra_rows(ui, &mut m) {
                            edit_ctx.begin_edit(project);
                            project.material = m;
                            out.project_changed = true;
                            out.live_sim_update = true;
                        }
                    });
            }

            egui::CollapsingHeader::new("Material Properties (Editable)")
                .id_salt("mat_props_editable")
                .default_open(false)
                .show(ui, |ui| {
                    egui::Grid::new("mat_props_grid")
                        .num_columns(2)
                        .spacing([8.0, 4.0])
                        .show(ui, |ui| {
                            ui.label("Warp Stiffness:")
                                .on_hover_text("In-plane tensile stiffness along the warp grain (N/mm)");
                            if ui
                                .add(
                                    egui::DragValue::new(
                                        &mut project.material.tensile_stiffness_n_per_mm,
                                    )
                                    .range(10.0..=1000.0)
                                    .speed(1.0)
                                    .suffix(" N/mm"),
                                )
                                .changed()
                            {
                                edit_ctx.begin_edit(project);
                                out.project_changed = true;
                                out.live_sim_update = true;
                            }
                            ui.end_row();

                            ui.label("Cloth Break:")
                                .on_hover_text("Fabric strip tensile break strength (N/cm) used for Cloth Safety Factor");
                            if ui
                                .add(
                                    egui::DragValue::new(
                                        &mut project.material.cloth_break_strength_n_per_cm,
                                    )
                                    .range(10.0..=2000.0)
                                    .speed(2.0)
                                    .suffix(" N/cm"),
                                )
                                .changed()
                            {
                                edit_ctx.begin_edit(project);
                                out.project_changed = true;
                                out.live_sim_update = true;
                            }
                            ui.end_row();

                            ui.label("Seam Break:")
                                .on_hover_text("Stitched/welded seam break strength (N/cm) used for Seam Safety Factor");
                            if ui
                                .add(
                                    egui::DragValue::new(
                                        &mut project.material.seam_break_strength_n_per_cm,
                                    )
                                    .range(10.0..=2000.0)
                                    .speed(2.0)
                                    .suffix(" N/cm"),
                                )
                                .changed()
                            {
                                edit_ctx.begin_edit(project);
                                out.project_changed = true;
                                out.live_sim_update = true;
                            }
                            ui.end_row();

                            ui.label("Areal Density:")
                                .on_hover_text("Fabric mass per square meter (g/m²)");
                            if ui
                                .add(
                                    egui::DragValue::new(&mut project.material.areal_density_gsm)
                                        .range(20.0..=1500.0)
                                        .speed(5.0)
                                        .suffix(" g/m²"),
                                )
                                .changed()
                            {
                                edit_ctx.begin_edit(project);
                                out.project_changed = true;
                                out.rebuild_mesh = true;
                            }
                            ui.end_row();

                            ui.label("Thickness:");
                            if ui
                                .add(
                                    egui::DragValue::new(&mut project.material.thickness_mm)
                                        .range(0.03..=5.0)
                                        .speed(0.02)
                                        .suffix(" mm"),
                                )
                                .changed()
                            {
                                edit_ctx.begin_edit(project);
                                out.project_changed = true;
                                out.live_sim_update = true;
                            }
                            ui.end_row();

                            ui.label("Bending Factor:")
                                .on_hover_text("Relative out-of-plane fabric bending resistance (0 = pure membrane, 1 = stiff canvas)");
                            if ui
                                .add(
                                    egui::DragValue::new(&mut project.material.bending_factor)
                                        .range(0.0..=2.0)
                                        .speed(0.02),
                                )
                                .changed()
                            {
                                edit_ctx.begin_edit(project);
                                out.project_changed = true;
                                out.live_sim_update = true;
                            }
                            ui.end_row();

                            ui.label("Contact Friction (μ):")
                                .on_hover_text("Coulomb friction coefficient (0.18 silnylon, 0.36 TPU nylon, 0.45 denim, 1.1 rubber grip)");
                            let mut mu = project.material.friction_mu();
                            if ui
                                .add(
                                    egui::DragValue::new(&mut mu)
                                        .range(0.0..=1.5)
                                        .speed(0.02),
                                )
                                .changed()
                            {
                                edit_ctx.begin_edit(project);
                                project.material.contact_friction = Some(mu);
                                out.project_changed = true;
                                out.live_sim_update = true;
                            }
                            ui.end_row();
                        });
                });
        });

    ui.add_space(4.0);

    // =========================================================================
    // 5. Mesh & Solver (Collapsible, L5 + L8: no "(K4)", selectable_label presets, short True-Time label)
    // =========================================================================
    let mesh_summary = format!(
        "Mesh & Solver — {:.2} cm · {} tris",
        project.sim_settings.mesh_resolution_cm, tel.triangle_count
    );
    egui::CollapsingHeader::new(mesh_summary)
        .id_salt("sim_sec_mesh_solver")
        .default_open(false)
        .show(ui, |ui| {
            egui::Grid::new("mesh_res_grid")
                .num_columns(2)
                .spacing([8.0, 4.0])
                .show(ui, |ui| {
                    ui.label("Mesh Size:");
                    let res_resp = ui.add(
                        egui::Slider::new(&mut project.sim_settings.mesh_resolution_cm, 0.25..=5.0)
                            .suffix(" cm")
                            .logarithmic(true),
                    );
                    if res_resp.drag_stopped() || (res_resp.changed() && !res_resp.dragged()) {
                        edit_ctx.begin_edit(project);
                        out.project_changed = true;
                        out.commit_history = true;
                        out.rebuild_mesh = true;
                    }
                    ui.end_row();
                });

            let cur_res = project.sim_settings.mesh_resolution_cm;
            let cur_tris = tel.triangle_count.max(1) as f64;
            ui.horizontal_wrapped(|ui| {
                for val in [0.5_f64, 1.0, 1.5, 2.5, 3.0] {
                    let est_tris = (cur_tris * (cur_res / val).powi(2)).round() as usize;
                    if ui
                        .selectable_label((cur_res - val).abs() < 0.02, format!("{val:.1} cm"))
                        .on_hover_text(format!("~{est_tris} triangles estimated"))
                        .clicked()
                    {
                        edit_ctx.begin_edit(project);
                        project.sim_settings.mesh_resolution_cm = val;
                        out.project_changed = true;
                        out.commit_history = true;
                        out.rebuild_mesh = true;
                    }
                }
            });

            if ui
                .checkbox(
                    &mut project.sim_settings.contact_enabled,
                    "Cloth & Chamber Contact",
                )
                .changed()
            {
                edit_ctx.begin_edit(project);
                out.project_changed = true;
                out.commit_history = true;
                out.live_sim_update = true;
            }
            if project.sim_settings.contact_enabled {
                ui.indent("settle_indent", |ui| {
                    if ui
                        .checkbox(
                            &mut project.sim_settings.settle_before_contact,
                            "Settle Fabric Before Contact",
                        )
                        .on_hover_text(
                            "Allow fabric to inflate and settle before enabling self/chamber collision",
                        )
                        .changed()
                    {
                        edit_ctx.begin_edit(project);
                        out.project_changed = true;
                        out.commit_history = true;
                        out.live_sim_update = true;
                    }
                    if project.sim_settings.settle_before_contact {
                        ui.horizontal(|ui| {
                            ui.label("Settle Steps:");
                            if ui
                                .add(
                                    egui::DragValue::new(&mut project.sim_settings.settle_steps)
                                        .range(10..=600)
                                        .speed(2.0),
                                )
                                .changed()
                            {
                                edit_ctx.begin_edit(project);
                                out.project_changed = true;
                                out.live_sim_update = true;
                            }
                        });
                    }
                });
            }

            if ui
                .checkbox(&mut project.sim_settings.stabilize_base, "Stabilize Base")
                .changed()
            {
                edit_ctx.begin_edit(project);
                out.project_changed = true;
                out.commit_history = true;
                out.live_sim_update = true;
            }
            let base_names: Vec<String> = project
                .pieces
                .iter()
                .filter(|p| p.is_base == Some(true))
                .map(|p| p.name.clone())
                .collect();
            if !base_names.is_empty() {
                ui.label(
                    RichText::new(format!("Active Base: {}", base_names.join(", ")))
                        .small()
                        .color(pal.accent),
                );
            } else if project.sim_settings.stabilize_base {
                ui.label(
                    RichText::new("Auto-anchoring lowest face (or select Fixed Base pieces below)")
                        .small()
                        .color(pal.text_muted),
                );
            }
            if project.sim_settings.stabilize_base && !project.pieces.is_empty() {
                ui.indent("base_pieces_indent", |ui| {
                    egui::CollapsingHeader::new("Select Fixed Base Piece(s)")
                        .default_open(false)
                        .show(ui, |ui| {
                            for pi in 0..project.pieces.len() {
                                let mut is_b = project.pieces[pi].is_base == Some(true);
                                let pname = project.pieces[pi].name.clone();
                                if ui.checkbox(&mut is_b, &pname).changed() {
                                    edit_ctx.begin_edit(project);
                                    project.pieces[pi].is_base = if is_b { Some(true) } else { None };
                                    out.project_changed = true;
                                    out.commit_history = true;
                                    out.rebuild_mesh = true;
                                }
                            }
                        });
                });
            }
            if ui
                .checkbox(
                    &mut project.sim_settings.true_time_dynamics,
                    "True-Time Dynamics",
                )
                .on_hover_text(
                    "Uses 30× nodal mass scaling (4× lighter than quasi-static 120×), lighter frame damping, and 2× substeps for livelier transient response. Still not true real-time inertia; leave off for faster quasi-static CAD settling.",
                )
                .changed()
            {
                edit_ctx.begin_edit(project);
                out.project_changed = true;
                out.commit_history = true;
                out.live_sim_update = true;
            }
        });

    ui.add_space(4.0);

    // =========================================================================
    // 6. Visibility (Chamber/Piece visibility ONLY — color/wire/seams/X-Ray live in viewport! L6)
    // =========================================================================
    let vis_count = project
        .pieces
        .iter()
        .filter(|p| !hidden_piece_ids.contains(&p.id))
        .count();
    egui::CollapsingHeader::new(format!(
        "Visibility ({vis_count}/{} pieces)",
        project.pieces.len()
    ))
    .id_salt("sim_sec_visibility")
    .default_open(false)
    .show(ui, |ui| {
        if project.chambers.len() >= 2 {
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new("Chambers:").small().color(pal.text_muted));
                for ch in &project.chambers {
                    let mut visible = !hidden_chamber_ids.contains(&ch.id);
                    if ui.checkbox(&mut visible, &ch.name).changed() {
                        if visible {
                            hidden_chamber_ids.remove(&ch.id);
                        } else {
                            hidden_chamber_ids.insert(ch.id);
                        }
                    }
                }
            });
        }
        if !hidden_piece_ids.is_empty() && ui.button("Show All Pieces").clicked() {
            hidden_piece_ids.clear();
        }
        for p in &project.pieces {
            ui.horizontal(|ui| {
                let mut vis = !hidden_piece_ids.contains(&p.id);
                if ui.checkbox(&mut vis, "").changed() {
                    if vis {
                        hidden_piece_ids.remove(&p.id);
                    } else {
                        hidden_piece_ids.insert(p.id.clone());
                    }
                }
                let is_sel = selection.primary() == Some(p.id.as_str());
                if ui.selectable_label(is_sel, &p.name).clicked() {
                    selection.select_single(Some(p.id.clone()));
                }
            });
        }
    });

    // =========================================================================
    // 7. Piece Pose (moved from Pattern Inspector into Sim Inspector — L6!)
    // =========================================================================
    if pose_edit_enabled || selection.primary().is_some() || show_compact_piece_picker {
        ui.add_space(4.0);
        if show_compact_piece_picker && !project.pieces.is_empty() {
            let cur_label = selection
                .primary()
                .and_then(|id| project.pieces.iter().find(|p| p.id == id))
                .map(|p| p.name.as_str())
                .unwrap_or("(None selected)");
            egui::ComboBox::from_label("Selected Piece")
                .selected_text(cur_label)
                .show_ui(ui, |ui| {
                    for p in &project.pieces {
                        if ui
                            .selectable_label(selection.primary() == Some(p.id.as_str()), &p.name)
                            .clicked()
                        {
                            selection.select_single(Some(p.id.clone()));
                        }
                    }
                });
        }
        if let Some(sel_id) = selection.primary()
            && let Some(idx) = project.pieces.iter().position(|p| p.id == sel_id)
        {
            render_piece_3d_pose_section(ui, project, idx, mesh, state, out);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn render_pattern_tab(
    ui: &mut egui::Ui,
    project: &mut InflatableProject,
    selection: &mut Selection,
    issues: &[ValidationIssue],
    state: &mut InspectorState,
    field_snapshot: Option<&SimFieldSnapshot>,
    edit_ctx: &mut EditCtx,
    out: &mut UiOutcome,
) {
    let pal = theme::palette(ui);

    // 0. Project-level 2D Pattern settings (L7: global seam allowance, grid size, global lock)
    egui::CollapsingHeader::new(format!(
        "Project — Allow {:.1} cm · Grid {:.1} cm",
        project.default_seam_allowance_cm, project.grid_size_cm
    ))
    .id_salt("pat_sec_project")
    .default_open(false)
    .show(ui, |ui| {
        egui::Grid::new("pat_project_grid")
            .num_columns(2)
            .spacing([8.0, 4.0])
            .show(ui, |ui| {
                ui.label("Default Seam Allowance:");
                let r_def = ui.add(
                    egui::DragValue::new(&mut project.default_seam_allowance_cm)
                        .range(0.0..=10.0)
                        .speed(0.05)
                        .suffix(" cm"),
                );
                if r_def.changed() {
                    edit_ctx.begin_edit(project);
                    out.project_changed = true;
                    if r_def.drag_stopped() || !r_def.dragged() {
                        out.commit_history = true;
                    }
                }
                ui.end_row();

                ui.label("Grid Step:");
                let r_grid = ui.add(
                    egui::DragValue::new(&mut project.grid_size_cm)
                        .range(0.1..=25.0)
                        .speed(0.1)
                        .suffix(" cm"),
                );
                if r_grid.changed() {
                    edit_ctx.begin_edit(project);
                    out.project_changed = true;
                    if r_grid.drag_stopped() || !r_grid.dragged() {
                        out.commit_history = true;
                    }
                }
                ui.end_row();
            });
        if ui
            .checkbox(
                &mut project.global_lock_seam_lengths,
                "Lock All Seam Lengths by Default",
            )
            .on_hover_text("Keep sewn edge lengths matched automatically when editing")
            .changed()
        {
            edit_ctx.begin_edit(project);
            out.project_changed = true;
            out.commit_history = true;
        }
    });

    ui.add_space(4.0);

    // 1. Pieces Outliner (peer CollapsingHeader — L7)
    egui::CollapsingHeader::new(format!("Pieces ({})", project.pieces.len()))
        .id_salt("pat_sec_pieces")
        .default_open(true)
        .show(ui, |ui| {
            if project.pieces.is_empty() {
                ui.label(
                    RichText::new("No pieces yet — use '+ Add' in the 2D panel toolbar.")
                        .small()
                        .color(pal.text_muted),
                );
            }
            for piece in &project.pieces {
                let is_sel = selection.is_selected(&piece.id);
                let is_divider = piece.chamber_in.is_some() && piece.chamber_out.is_some();
                let is_patch = piece.chamber_in.is_none() && piece.chamber_out.is_none();
                let dot_col = if is_divider {
                    pal.divider_wall
                } else if is_patch {
                    pal.ok
                } else {
                    project
                        .chambers
                        .iter()
                        .find(|c| Some(c.id) == piece.chamber_in || Some(c.id) == piece.chamber_out)
                        .map(|c| parse_hex_color32(&c.color, 255))
                        .unwrap_or(pal.text_muted)
                };
                let pb = get_piece_bounds(piece);
                let piece_issue = issues
                    .iter()
                    .find(|iss| iss.target == IssueTarget::Piece(piece.id.clone()));
                ui.horizontal(|ui| {
                    let (r, _) = ui.allocate_exact_size(egui::vec2(8.0, 8.0), egui::Sense::hover());
                    ui.painter().circle_filled(r.center(), 3.8, dot_col);
                    let mut lbl = piece.name.clone();
                    if is_divider {
                        lbl.push_str(" [Wall]");
                    } else if is_patch {
                        lbl.push_str(" [Patch]");
                    }
                    if ui.selectable_label(is_sel, lbl).clicked() {
                        if ui.input(|i| i.modifiers.shift) {
                            selection.toggle_piece(&piece.id);
                        } else {
                            selection.select_single(Some(piece.id.clone()));
                        }
                    }
                    if let Some(iss) = piece_issue {
                        icons::icon_inline(ui, IconKind::Warning, 13.0, pal.err)
                            .on_hover_text(&iss.message);
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.label(
                            RichText::new(format!("{:.1}×{:.1} cm", pb.width, pb.height))
                                .small()
                                .monospace()
                                .color(pal.text_muted),
                        );
                    });
                });
            }
        });

    ui.add_space(4.0);

    // 2. Selected Piece (peer CollapsingHeader — L7, so Seams is always reachable!)
    let sel_idx = selection
        .primary()
        .and_then(|id| project.pieces.iter().position(|p| p.id == id));
    let sel_header = if selection.len() > 1 {
        format!(
            "Selected Piece ({} selected — {})",
            selection.len(),
            sel_idx
                .map(|i| project.pieces[i].name.as_str())
                .unwrap_or("None")
        )
    } else if let Some(i) = sel_idx {
        format!("Selected Piece — {}", project.pieces[i].name)
    } else {
        "Selected Piece (None)".to_string()
    };

    egui::CollapsingHeader::new(sel_header)
        .id_salt("pat_sec_selected_piece")
        .default_open(true)
        .show(ui, |ui| {
    if let Some(idx) = sel_idx {
        let pid = project.pieces[idx].id.clone();

        // Name
        ui.horizontal(|ui| {
            ui.label("Name:");
            if ui
                .text_edit_singleline(&mut project.pieces[idx].name)
                .changed()
            {
                edit_ctx.begin_edit(project);
                out.project_changed = true;
            }
        });

        // Chamber In AND Chamber Out (enables internal divider walls!)
        let chamber_ids: Vec<i32> = project.chambers.iter().map(|c| c.id).collect();
        ui.horizontal(|ui| {
            ui.label("In:");
            let cur_in = project.pieces[idx].chamber_in;
            egui::ComboBox::from_id_salt("ch_in_cb")
                .width(86.0)
                .selected_text(cur_in.map_or("Outside".into(), |c| format!("C{c}")))
                .show_ui(ui, |ui| {
                    if ui.selectable_label(cur_in.is_none(), "Outside").clicked() {
                        project.pieces[idx].chamber_in = None;
                        out.project_changed = true;
                        out.commit_history = true;
                        out.rebuild_mesh = true;
                    }
                    for &cid in &chamber_ids {
                        if ui
                            .selectable_label(cur_in == Some(cid), format!("Chamber {cid}"))
                            .clicked()
                        {
                            project.pieces[idx].chamber_in = Some(cid);
                            out.project_changed = true;
                            out.commit_history = true;
                            out.rebuild_mesh = true;
                        }
                    }
                });

            ui.label("Out:");
            let cur_out = project.pieces[idx].chamber_out;
            egui::ComboBox::from_id_salt("ch_out_cb")
                .width(86.0)
                .selected_text(cur_out.map_or("Outside".into(), |c| format!("C{c}")))
                .show_ui(ui, |ui| {
                    if ui.selectable_label(cur_out.is_none(), "Outside").clicked() {
                        project.pieces[idx].chamber_out = None;
                        out.project_changed = true;
                        out.commit_history = true;
                        out.rebuild_mesh = true;
                    }
                    for &cid in &chamber_ids {
                        if ui
                            .selectable_label(cur_out == Some(cid), format!("Chamber {cid}"))
                            .clicked()
                        {
                            project.pieces[idx].chamber_out = Some(cid);
                            out.project_changed = true;
                            out.commit_history = true;
                            out.rebuild_mesh = true;
                        }
                    }
                });
        });
        if let (Some(cin), Some(cout)) = (
            project.pieces[idx].chamber_in,
            project.pieces[idx].chamber_out,
        ) {
            ui.label(
                RichText::new(format!("Internal divider wall between C{cin} and C{cout}"))
                    .small()
                    .color(pal.warn),
            );
        } else if project.pieces[idx].chamber_in.is_none()
            && project.pieces[idx].chamber_out.is_none()
        {
            ui.label(
                RichText::new("Reinforcement patch / strap (unpressurized: Outside / Outside)")
                    .small()
                    .color(pal.ok),
            );
            if let Some(link) = project.pieces[idx].patch_link.clone() {
                let (link_desc, cur_stitch) = match &link {
                    PatchLink::Interior {
                        host_piece_id,
                        stitch,
                        ..
                    } => {
                        let hn = project
                            .pieces
                            .iter()
                            .find(|p| p.id == *host_piece_id)
                            .map(|p| p.name.as_str())
                            .unwrap_or("host");
                        (format!("Synced to sew outline on '{hn}'"), *stitch)
                    }
                    PatchLink::SeamBridge {
                        piece_a_id,
                        piece_b_id,
                        stitch,
                        ..
                    } => {
                        let na = project
                            .pieces
                            .iter()
                            .find(|p| p.id == *piece_a_id)
                            .map(|p| p.name.as_str())
                            .unwrap_or("Piece A");
                        let nb = project
                            .pieces
                            .iter()
                            .find(|p| p.id == *piece_b_id)
                            .map(|p| p.name.as_str())
                            .unwrap_or("Piece B");
                        (format!("Synced across '{na}' ↔ '{nb}'"), *stitch)
                    }
                };
                ui.label(RichText::new(link_desc).small().color(pal.text_muted));
                ui.horizontal(|ui| {
                    ui.label("Stitch:");
                    let mut next_stitch = cur_stitch;
                    egui::ComboBox::from_id_salt(format!("linked_patch_stitch_{pid}"))
                        .selected_text(cur_stitch.label())
                        .width(96.0)
                        .show_ui(ui, |ui| {
                            for st in [
                                PatchStitchKind::BoxX,
                                PatchStitchKind::Cross,
                                PatchStitchKind::PerimeterOnly,
                            ] {
                                ui.selectable_value(&mut next_stitch, st, st.label());
                            }
                        });
                    if next_stitch != cur_stitch {
                        edit_ctx.begin_edit(project);
                        crate::model::patch::set_linked_patch_stitch(project, &pid, next_stitch);
                        out.project_changed = true;
                        out.commit_history = true;
                        out.rebuild_mesh = true;
                    }
                    if ui
                        .small_button("Unlink")
                        .on_hover_text("Detach automatic shape synchronization from host sew lines")
                        .clicked()
                    {
                        edit_ctx.begin_edit(project);
                        project.pieces[idx].patch_link = None;
                        out.project_changed = true;
                        out.commit_history = true;
                    }
                });
                ui.label(
                    RichText::new(
                        "Tip: drag, split (2), or curve (3) the sew outline on the cloth — patch stays in sync.",
                    )
                    .small()
                    .color(pal.text_weak),
                );
            }
        } else if ui
            .small_button("Set as Reinforcement Patch (Outside / Outside)")
            .on_hover_text(
                "Clear chamber assignments so this piece acts as an unpressurized structural reinforcement layer",
            )
            .clicked()
        {
            edit_ctx.begin_edit(project);
            project.pieces[idx].chamber_in = None;
            project.pieces[idx].chamber_out = None;
            project.pieces[idx].init3d = None;
            out.project_changed = true;
            out.commit_history = true;
            out.rebuild_mesh = true;
        }

        // Exact Numeric Dimensions & Match Perimeter/Edge (P2, P3)
        ui.add_space(4.0);
        ui.label(RichText::new("Dimensions (cm)").strong());
        let b = get_piece_bounds(&project.pieces[idx]);
        let perim = get_piece_perimeter(&project.pieces[idx]);
        let mut w_val = (b.width * 100.0).round() / 100.0;
        let mut h_val = (b.height * 100.0).round() / 100.0;
        ui.horizontal(|ui| {
            ui.label("W:");
            let rw = ui.add(
                egui::DragValue::new(&mut w_val)
                    .range(1.0..=500.0)
                    .speed(0.2)
                    .suffix(" cm"),
            );
            ui.label("H:");
            let rh = ui.add(
                egui::DragValue::new(&mut h_val)
                    .range(1.0..=500.0)
                    .speed(0.2)
                    .suffix(" cm"),
            );
            if rw.changed() || rh.changed() {
                project.pieces[idx] =
                    resize_piece_to_dimensions(&project.pieces[idx], w_val, h_val);
                *project = propagate_seam_lengths(project, &pid);
                out.project_changed = true;
                if rw.drag_stopped() || rh.drag_stopped() || (!rw.dragged() && !rh.dragged()) {
                    out.commit_history = true;
                    out.rebuild_mesh = true;
                }
            }
        });
        if matches!(
            project.pieces[idx].parametric,
            ParametricMeta::Circle { .. } | ParametricMeta::HalfDisc { .. }
        ) {
            let mut diam = (b.width * 100.0).round() / 100.0;
            ui.horizontal(|ui| {
                ui.label("Ø:");
                let rd = ui.add(
                    egui::DragValue::new(&mut diam)
                        .range(1.0..=500.0)
                        .speed(0.2)
                        .suffix(" cm"),
                );
                ui.label(
                    RichText::new(format!("Perim: {perim:.1} cm (πØ={:.1})", PI * diam))
                        .small()
                        .color(pal.text_muted),
                );
                if rd.changed() && b.width > 1e-4 {
                    let ratio = diam / b.width;
                    project.pieces[idx] = scale_piece_uniform(&project.pieces[idx], ratio);
                    *project = propagate_seam_lengths(project, &pid);
                    out.project_changed = true;
                    if rd.drag_stopped() || !rd.dragged() {
                        out.commit_history = true;
                        out.rebuild_mesh = true;
                    }
                }
            });
        } else {
            ui.label(
                RichText::new(format!("Perimeter: {perim:.2} cm"))
                    .small()
                    .color(pal.text_muted),
            );
        }

        // P3: Match Perimeter / Side Length to another piece's edge
        type PieceSidesMeta = (String, String, Vec<(usize, f64)>);
        let other_pieces_meta: Vec<PieceSidesMeta> = project
            .pieces
            .iter()
            .filter(|p| p.id != pid)
            .map(|p| {
                let s: Vec<(usize, f64)> = get_boundary_sides(p)
                    .into_iter()
                    .map(|side| (side.side_index, side.length_cm))
                    .collect();
                (p.id.clone(), p.name.clone(), s)
            })
            .collect();
        if !other_pieces_meta.is_empty() {
            egui::CollapsingHeader::new("Match Perimeter / Side to Edge")
                .default_open(false)
                .show(ui, |ui| {
                    let my_sides = get_boundary_sides(&project.pieces[idx]);
                    let my_sel_txt = match state.match_src_side {
                        None => format!("Full Perimeter ({perim:.1} cm)"),
                        Some(si) => {
                            let l = my_sides
                                .iter()
                                .find(|s| s.side_index == si)
                                .map(|s| s.length_cm)
                                .unwrap_or(0.0);
                            format!("Side #{si} ({l:.1} cm)")
                        }
                    };
                    egui::ComboBox::from_id_salt("match_src_cb")
                        .selected_text(my_sel_txt)
                        .show_ui(ui, |ui| {
                            ui.selectable_value(
                                &mut state.match_src_side,
                                None,
                                format!("Full Perimeter ({perim:.1} cm)"),
                            );
                            for s in &my_sides {
                                ui.selectable_value(
                                    &mut state.match_src_side,
                                    Some(s.side_index),
                                    format!("Side #{} ({:.1} cm)", s.side_index, s.length_cm),
                                );
                            }
                        });

                    if !other_pieces_meta
                        .iter()
                        .any(|(id, _, _)| id == &state.match_target_piece_id)
                    {
                        state.match_target_piece_id = other_pieces_meta[0].0.clone();
                        state.match_target_side = 0;
                    }
                    let tgt_entry = other_pieces_meta
                        .iter()
                        .find(|(id, _, _)| id == &state.match_target_piece_id)
                        .unwrap();
                    egui::ComboBox::from_id_salt("match_tgt_piece_cb")
                        .selected_text(&tgt_entry.1)
                        .show_ui(ui, |ui| {
                            for (oid, oname, _) in &other_pieces_meta {
                                if ui
                                    .selectable_value(
                                        &mut state.match_target_piece_id,
                                        oid.clone(),
                                        oname,
                                    )
                                    .clicked()
                                {
                                    state.match_target_side = 0;
                                }
                            }
                        });

                    let tgt_sides = &tgt_entry.2;
                    if !tgt_sides
                        .iter()
                        .any(|(si, _)| *si == state.match_target_side)
                    {
                        state.match_target_side = tgt_sides.first().map(|x| x.0).unwrap_or(0);
                    }
                    let tgt_len = tgt_sides
                        .iter()
                        .find(|(si, _)| *si == state.match_target_side)
                        .map(|x| x.1)
                        .unwrap_or(0.0);
                    egui::ComboBox::from_id_salt("match_tgt_side_cb")
                        .selected_text(format!(
                            "Side #{} ({tgt_len:.1} cm)",
                            state.match_target_side
                        ))
                        .show_ui(ui, |ui| {
                            for &(si, slen) in tgt_sides {
                                ui.selectable_value(
                                    &mut state.match_target_side,
                                    si,
                                    format!("Side #{si} ({slen:.1} cm)"),
                                );
                            }
                        });

                    if tgt_len > 1e-4
                        && ui
                            .button(format!("Scale to Match {tgt_len:.1} cm"))
                            .clicked()
                    {
                        project.pieces[idx] = resize_piece_to_match_length(
                            &project.pieces[idx],
                            state.match_src_side,
                            tgt_len,
                        );
                        *project = propagate_seam_lengths(project, &pid);
                        out.project_changed = true;
                        out.commit_history = true;
                        out.rebuild_mesh = true;
                        out.set_status(StatusMsg::info(format!(
                            "Resized {} to match {:.1} cm.",
                            project.pieces[idx].name, tgt_len
                        )));
                    }
                });
        }

        // Seam Allowance (Per-Piece & Per-Side; global default moved to Project, export moved to File menu — L7)
        ui.add_space(4.0);
        egui::CollapsingHeader::new("Seam Allowance")
            .id_salt(format!("piece_allow_sec_{pid}"))
            .default_open(false)
            .show(ui, |ui| {
                let cut_preview = compute_piece_cut_outline(&project.pieces[idx], project);
                let cut_b = get_cut_outline_bounds(&cut_preview);
                let cut_area = get_cut_outline_area(&cut_preview);
                ui.label(
                    RichText::new(format!(
                        "Cut Box: {:.1}×{:.1} cm · Cut Area: {:.0} cm² ({} notches)",
                        cut_b.width,
                        cut_b.height,
                        cut_area,
                        cut_preview.notches.len()
                    ))
                    .small()
                    .color(pal.ok),
                );
                ui.horizontal_wrapped(|ui| {
                    let mut piece_allow =
                        get_piece_default_allowance_cm(project, &project.pieces[idx]);
                    let r_pa = ui.add(
                        egui::DragValue::new(&mut piece_allow)
                            .range(0.0..=10.0)
                            .speed(0.05)
                            .prefix("Piece: ")
                            .suffix(" cm"),
                    );
                    if r_pa.changed() {
                        edit_ctx.begin_edit(project);
                        project.pieces[idx].seam_allowance_cm = Some(piece_allow);
                        *project = propagate_symmetry(project, &pid);
                        out.project_changed = true;
                        if r_pa.drag_stopped() || !r_pa.dragged() {
                            out.commit_history = true;
                        }
                    }
                    if ui
                        .small_button("Sewn Edges Only")
                        .on_hover_text(
                            "Set 0 cm allowance on unsewn edges and keep allowance on sewn edges",
                        )
                        .clicked()
                    {
                        edit_ctx.begin_edit(project);
                        set_piece_allowance_sewn_edges_only(project, idx);
                        *project = propagate_symmetry(project, &pid);
                        out.project_changed = true;
                        out.commit_history = true;
                    }
                    if (project.pieces[idx].seam_allowance_cm.is_some()
                        || !project.pieces[idx].side_seam_allowance_cm.is_empty())
                        && ui
                            .small_button("Reset to Default")
                            .on_hover_text(
                                "Clear custom piece/side overrides and use project default on all edges",
                            )
                            .clicked()
                    {
                        edit_ctx.begin_edit(project);
                        project.pieces[idx].seam_allowance_cm = None;
                        project.pieces[idx].side_seam_allowance_cm.clear();
                        *project = propagate_symmetry(project, &pid);
                        out.project_changed = true;
                        out.commit_history = true;
                    }
                });

                // Per-side seam allowance editor
                let piece_sides = get_boundary_sides(&project.pieces[idx]);
                egui::CollapsingHeader::new(format!(
                    "Per-Side Allowance ({} sides)",
                    piece_sides.len()
                ))
                .id_salt(format!("side_allow_{pid}"))
                .default_open(false)
                .show(ui, |ui| {
                    let mut side_edit: Option<(usize, Option<f64>, bool)> = None;
                    for s in &piece_sides {
                        let sewn = is_piece_side_sewn(project, &pid, s.side_index);
                        let has_ov = project.pieces[idx]
                            .side_seam_allowance_cm
                            .contains_key(&s.side_index);
                        let mut val = get_piece_side_allowance_cm(
                            project,
                            &project.pieces[idx],
                            s.side_index,
                        );
                        ui.horizontal(|ui| {
                            let tag = match (&s.hole_id, sewn) {
                                (Some(_), true) => "Hole·Sewn",
                                (Some(_), false) => "Hole·Free",
                                (None, true) => "Sewn",
                                (None, false) => "Free",
                            };
                            ui.label(
                                RichText::new(format!(
                                    "S#{} ({:.1} cm · {tag}):",
                                    s.side_index, s.length_cm
                                ))
                                .small()
                                .monospace(),
                            );
                            let rs = ui.add(
                                egui::DragValue::new(&mut val)
                                    .range(0.0..=10.0)
                                    .speed(0.05)
                                    .suffix(" cm"),
                            );
                            if rs.changed() {
                                let commit = rs.drag_stopped() || !rs.dragged();
                                side_edit = Some((s.side_index, Some(val), commit));
                            }
                            if has_ov
                                && icons::icon_button(ui, IconKind::Reset, egui::vec2(20.0, 20.0))
                                    .on_hover_text("Reset side to piece default")
                                    .clicked()
                            {
                                side_edit = Some((s.side_index, None, true));
                            }
                        });
                    }
                    if let Some((si, new_opt, commit)) = side_edit {
                        edit_ctx.begin_edit(project);
                        match new_opt {
                            Some(v) => {
                                project.pieces[idx].side_seam_allowance_cm.insert(si, v);
                            }
                            None => {
                                project.pieces[idx].side_seam_allowance_cm.remove(&si);
                            }
                        }
                        *project = propagate_symmetry(project, &pid);
                        out.project_changed = true;
                        if commit {
                            out.commit_history = true;
                        }
                    }
                });
            });

        // Collapsible Grain Direction, Self-Symmetry & Transforms (keeps Seams visible without scrolling)
        ui.add_space(4.0);
        egui::CollapsingHeader::new("Grain, Symmetry & Transforms")
            .id_salt(format!("grain_sym_{pid}"))
            .default_open(false)
            .show(ui, |ui| {
                ui.label(RichText::new("Fabric Grain Direction (Warp)").strong());
                let mut gdeg = project.pieces[idx].grain_angle_deg.unwrap_or(0.0);
                ui.horizontal(|ui| {
                    if ui
                        .selectable_label(gdeg.abs() < 0.5, "0° Straight")
                        .clicked()
                    {
                        gdeg = 0.0;
                        project.pieces[idx].grain_angle_deg = Some(0.0);
                        out.project_changed = true;
                        out.commit_history = true;
                        out.rebuild_mesh = true;
                    }
                    if ui
                        .selectable_label((gdeg - 45.0).abs() < 0.5, "45° Bias")
                        .clicked()
                    {
                        gdeg = 45.0;
                        project.pieces[idx].grain_angle_deg = Some(45.0);
                        out.project_changed = true;
                        out.commit_history = true;
                        out.rebuild_mesh = true;
                    }
                    if ui
                        .selectable_label((gdeg - 90.0).abs() < 0.5, "90° Cross")
                        .clicked()
                    {
                        gdeg = 90.0;
                        project.pieces[idx].grain_angle_deg = Some(90.0);
                        out.project_changed = true;
                        out.commit_history = true;
                        out.rebuild_mesh = true;
                    }
                });
                let g_resp = ui.add(
                    egui::Slider::new(&mut gdeg, -90.0..=90.0)
                        .text("Grain Angle")
                        .suffix("°"),
                );
                if g_resp.changed() {
                    project.pieces[idx].grain_angle_deg = Some(gdeg);
                    out.project_changed = true;
                    if g_resp.drag_stopped() || !g_resp.dragged() {
                        out.rebuild_mesh = true;
                    }
                }

                ui.add_space(4.0);
                ui.label(RichText::new("Piece Fabric").strong());
                let cur = project.pieces[idx].material_override.clone();
                let sel_txt = cur
                    .as_ref()
                    .map_or_else(|| format!("Project ({})", project.material.name), |m| m.name.clone());
                let mut pick: Option<Option<FabricMaterial>> = None;
                egui::ComboBox::from_id_salt(format!("piece_fabric_{pid}"))
                    .selected_text(sel_txt)
                    .show_ui(ui, |ui| {
                        if ui.selectable_label(cur.is_none(), "Project fabric").clicked() {
                            pick = Some(None);
                        }
                        for m in fabric_presets() {
                            let on = cur.as_ref().is_some_and(|c| c.id == m.id);
                            if ui.selectable_label(on, &m.name).clicked() {
                                pick = Some(Some(m));
                            }
                        }
                    })
                    .response
                    .on_hover_text("Override the project fabric for this piece (e.g. a TPU baffle in a ripstop shell)");
                if let Some(m) = pick {
                    project.pieces[idx].material_override = m;
                    out.project_changed = true;
                    out.commit_history = true;
                    out.live_sim_update = true;
                }
                if let Some(mut m) = project.pieces[idx].material_override.clone() {
                    let mut changed = false;
                    egui::Grid::new(format!("piece_fabric_grid_{pid}"))
                        .num_columns(2)
                        .spacing([8.0, 4.0])
                        .show(ui, |ui| {
                            ui.label("Warp Stiffness:");
                            changed |= ui
                                .add(
                                    egui::DragValue::new(&mut m.tensile_stiffness_n_per_mm)
                                        .range(10.0..=1000.0)
                                        .suffix(" N/mm"),
                                )
                                .changed();
                            ui.end_row();
                            ui.label("Areal Density:");
                            changed |= ui
                                .add(
                                    egui::DragValue::new(&mut m.areal_density_gsm)
                                        .range(10.0..=2000.0)
                                        .suffix(" g/m²"),
                                )
                                .changed();
                            ui.end_row();
                            ui.label("Cloth Break:");
                            changed |= ui
                                .add(
                                    egui::DragValue::new(&mut m.cloth_break_strength_n_per_cm)
                                        .range(10.0..=2000.0)
                                        .suffix(" N/cm"),
                                )
                                .changed();
                            ui.end_row();
                            ui.label("Floor Friction (μ):")
                                .on_hover_text("Per-piece Coulomb friction on floor and press plate (e.g. 0.36 TPU nylon, 1.1 rubber foot patch)");
                            let mut mu = m.friction_mu();
                            if ui
                                .add(
                                    egui::DragValue::new(&mut mu)
                                        .range(0.0..=1.5)
                                        .speed(0.02),
                                )
                                .changed()
                            {
                                m.contact_friction = Some(mu);
                                changed = true;
                            }
                            ui.end_row();
                            changed |= woven_extra_rows(ui, &mut m);
                        });
                    if changed {
                        project.pieces[idx].material_override = Some(m);
                        out.project_changed = true;
                        out.live_sim_update = true;
                    }
                }

                // Self-Symmetry
                ui.add_space(4.0);
                ui.label(RichText::new("Piece Self-Symmetry").strong());
                let cur_x = project.pieces[idx].self_symmetry.and_then(|s| s.x_coord());
                let cur_y = project.pieces[idx].self_symmetry.and_then(|s| s.y_coord());
                ui.horizontal_wrapped(|ui| {
                    if ui
                        .selectable_label(cur_x.is_none() && cur_y.is_none(), "Off")
                        .clicked()
                    {
                        project.pieces[idx].self_symmetry = None;
                        out.project_changed = true;
                        out.commit_history = true;
                    }
                    if ui
                        .selectable_label(cur_x.is_some(), "Left↔Right (X)")
                        .clicked()
                    {
                        let next_x = if cur_x.is_some() {
                            None
                        } else {
                            let b = get_piece_bounds(&project.pieces[idx]);
                            Some((b.min_x + b.max_x) * 0.5)
                        };
                        project.pieces[idx].self_symmetry =
                            SelfSymmetryConfig::from_axes(next_x, cur_y);
                        out.project_changed = true;
                        out.commit_history = true;
                    }
                    if ui
                        .selectable_label(cur_y.is_some(), "Top↕Bottom (Y)")
                        .clicked()
                    {
                        let next_y = if cur_y.is_some() {
                            None
                        } else {
                            let b = get_piece_bounds(&project.pieces[idx]);
                            Some((b.min_y + b.max_y) * 0.5)
                        };
                        project.pieces[idx].self_symmetry =
                            SelfSymmetryConfig::from_axes(cur_x, next_y);
                        out.project_changed = true;
                        out.commit_history = true;
                    }
                    if ui
                        .selectable_label(cur_x.is_some() && cur_y.is_some(), "Both (X+Y)")
                        .clicked()
                    {
                        let b = get_piece_bounds(&project.pieces[idx]);
                        let cx = cur_x.unwrap_or((b.min_x + b.max_x) * 0.5);
                        let cy = cur_y.unwrap_or((b.min_y + b.max_y) * 0.5);
                        project.pieces[idx].self_symmetry =
                            SelfSymmetryConfig::from_axes(Some(cx), Some(cy));
                        out.project_changed = true;
                        out.commit_history = true;
                    }
                });

                // Quick Transform + Symmetry Links
                ui.add_space(4.0);
                ui.label(RichText::new("Transform & Symmetry Links").strong());
                ui.horizontal(|ui| {
                    if ui.small_button("0.5×").clicked() {
                        project.pieces[idx] = scale_piece_uniform(&project.pieces[idx], 0.5);
                        *project = propagate_seam_lengths(project, &pid);
                        out.project_changed = true;
                        out.commit_history = true;
                        out.rebuild_mesh = true;
                    }
                    if ui.small_button("1.5×").clicked() {
                        project.pieces[idx] = scale_piece_uniform(&project.pieces[idx], 1.5);
                        *project = propagate_seam_lengths(project, &pid);
                        out.project_changed = true;
                        out.commit_history = true;
                        out.rebuild_mesh = true;
                    }
                    if ui.small_button("Rot -15°").clicked() {
                        project.pieces[idx] = rotate_piece(&project.pieces[idx], -15.0);
                        *project = propagate_symmetry(project, &pid);
                        out.project_changed = true;
                        out.commit_history = true;
                        out.rebuild_mesh = true;
                    }
                    if ui.small_button("Rot +15°").clicked() {
                        project.pieces[idx] = rotate_piece(&project.pieces[idx], 15.0);
                        *project = propagate_symmetry(project, &pid);
                        out.project_changed = true;
                        out.commit_history = true;
                        out.rebuild_mesh = true;
                    }
                });
                ui.horizontal_wrapped(|ui| {
                    if ui.small_button("+ Equal Copy").clicked() {
                        let c = create_symmetry_copy(&project.pieces[idx], SymmetryMode::Equal);
                        selection.select_single(Some(c.id.clone()));
                        project.pieces.push(c);
                        out.project_changed = true;
                        out.commit_history = true;
                        out.rebuild_mesh = true;
                    }
                    if ui.small_button("+ Mirror X").clicked() {
                        let c = create_symmetry_copy(&project.pieces[idx], SymmetryMode::MirrorX);
                        selection.select_single(Some(c.id.clone()));
                        project.pieces.push(c);
                        out.project_changed = true;
                        out.commit_history = true;
                        out.rebuild_mesh = true;
                    }
                    if ui.small_button("+ Mirror Y").clicked() {
                        let c = create_symmetry_copy(&project.pieces[idx], SymmetryMode::MirrorY);
                        selection.select_single(Some(c.id.clone()));
                        project.pieces.push(c);
                        out.project_changed = true;
                        out.commit_history = true;
                        out.rebuild_mesh = true;
                    }
                    if ui.small_button("+ Mirror XY").clicked() {
                        let c = create_symmetry_copy(&project.pieces[idx], SymmetryMode::MirrorXY);
                        selection.select_single(Some(c.id.clone()));
                        project.pieces.push(c);
                        out.project_changed = true;
                        out.commit_history = true;
                        out.rebuild_mesh = true;
                    }
                });

                // Show / manage existing symmetry link
                if let Some(link) = project.pieces[idx].symmetry_link.clone() {
                    let tgt_name = project
                        .pieces
                        .iter()
                        .find(|p| p.id == link.target_piece_id)
                        .map(|p| p.name.clone())
                        .unwrap_or_else(|| "(missing)".to_string());
                    let mode_txt = match link.mode {
                        SymmetryMode::Equal => "Equal",
                        SymmetryMode::MirrorX => "Mirror X",
                        SymmetryMode::MirrorY => "Mirror Y",
                        SymmetryMode::MirrorXY => "Mirror XY",
                    };
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new(format!("Linked → {tgt_name} ({mode_txt})"))
                                .small()
                                .color(pal.curve_point),
                        );
                        if ui.small_button("Unlink").clicked() {
                            project.pieces[idx].symmetry_link = None;
                            out.project_changed = true;
                            out.commit_history = true;
                        }
                    });
                } else if !other_pieces_meta.is_empty() {
                    if !other_pieces_meta
                        .iter()
                        .any(|(id, _, _)| id == &state.link_target_piece_id)
                    {
                        state.link_target_piece_id = other_pieces_meta[0].0.clone();
                    }
                    let tname = other_pieces_meta
                        .iter()
                        .find(|(id, _, _)| id == &state.link_target_piece_id)
                        .map(|x| x.1.as_str())
                        .unwrap_or("");
                    ui.horizontal(|ui| {
                        egui::ComboBox::from_id_salt("link_tgt_cb")
                            .width(110.0)
                            .selected_text(tname)
                            .show_ui(ui, |ui| {
                                for (oid, oname, _) in &other_pieces_meta {
                                    ui.selectable_value(
                                        &mut state.link_target_piece_id,
                                        oid.clone(),
                                        oname,
                                    );
                                }
                            });
                        let mode_lbl = match state.link_mode {
                            SymmetryMode::Equal => "Equal",
                            SymmetryMode::MirrorX => "Mirror X",
                            SymmetryMode::MirrorY => "Mirror Y",
                            SymmetryMode::MirrorXY => "Mirror XY",
                        };
                        egui::ComboBox::from_id_salt("link_mode_cb")
                            .width(74.0)
                            .selected_text(mode_lbl)
                            .show_ui(ui, |ui| {
                                ui.selectable_value(
                                    &mut state.link_mode,
                                    SymmetryMode::Equal,
                                    "Equal",
                                );
                                ui.selectable_value(
                                    &mut state.link_mode,
                                    SymmetryMode::MirrorX,
                                    "Mirror X",
                                );
                                ui.selectable_value(
                                    &mut state.link_mode,
                                    SymmetryMode::MirrorY,
                                    "Mirror Y",
                                );
                                ui.selectable_value(
                                    &mut state.link_mode,
                                    SymmetryMode::MirrorXY,
                                    "Mirror XY",
                                );
                            });
                    });
                    if ui.small_button("Link & Sync Geometry").clicked() {
                        let target_id = state.link_target_piece_id.clone();
                        project.pieces[idx].symmetry_link = Some(SymmetryLink {
                            target_piece_id: target_id.clone(),
                            mode: state.link_mode,
                        });
                        *project = propagate_symmetry(project, &target_id);
                        out.project_changed = true;
                        out.commit_history = true;
                        out.rebuild_mesh = true;
                        out.set_status(StatusMsg::info("Linked pieces for live symmetry."));
                    }
                }
            });

        // 3D Starting Placement (Init3DHint editor)
        // 3D Starting Placement moved to Sim Inspector (L6)

        // Internal Sew Lines (W3) — fully editable in 2D & Inspector
        let iline_count = project.pieces[idx].internal_lines.len();
        if iline_count > 0 {
            ui.add_space(4.0);
            ui.label(RichText::new(format!("Internal Sew Lines ({iline_count})")).strong());
            ui.label(
                RichText::new(
                    "Tip: Drag points/lines in 2D · Split & + Curve work on internal seams · Right-click removes.",
                )
                .small()
                .color(pal.text_muted),
            );
            let ilines_snapshot = project.pieces[idx].internal_lines.clone();
            let mut iline_to_remove: Option<String> = None;
            let mut iline_pt_edit: Option<(String, usize, f64, f64, bool)> = None;
            let mut iline_scale_len: Option<(String, f64, bool)> = None;
            let mut iline_add_mid: Option<String> = None;
            let mut iline_split_mid: Option<String> = None;
            let mut iline_rm_pt: Option<(String, usize)> = None;
            let mut iline_toggle_anchor: Option<(String, usize)> = None;
            let mut iline_set_closed: Option<(String, bool)> = None;
            let mut iline_set_all_anchors: Option<(String, bool)> = None;
            let mut iline_rename: Option<(String, String)> = None;

            for iline in &ilines_snapshot {
                let len = internal_line_length(iline);
                let segs = get_internal_line_segments(iline);
                let closed_tag = if iline.closed && iline.points.len() >= 3 {
                    " · Closed"
                } else {
                    ""
                };
                let seg_tag = if segs.len() > 1 {
                    format!(" · {} segs", segs.len())
                } else {
                    String::new()
                };
                let header = format!(
                    "{} ({:.1} cm · {} pts{seg_tag}{closed_tag})",
                    iline.name,
                    len,
                    iline.points.len()
                );
                egui::CollapsingHeader::new(header)
                    .id_salt(format!("iline_{}", iline.id))
                    .default_open(false)
                    .show(ui, |ui| {
                        let mut name_buf = iline.name.clone();
                        ui.horizontal(|ui| {
                            ui.label("Name:");
                            if ui.text_edit_singleline(&mut name_buf).changed() {
                                iline_rename = Some((iline.id.clone(), name_buf));
                            }
                        });
                        let mut target_len = (len * 100.0).round() / 100.0;
                        ui.horizontal(|ui| {
                            ui.label(if iline.closed { "Perim:" } else { "Length:" });
                            let rl = ui.add(
                                egui::DragValue::new(&mut target_len)
                                    .range(0.5..=500.0)
                                    .speed(0.2)
                                    .suffix(" cm"),
                            );
                            if rl.changed() {
                                let commit = rl.drag_stopped() || !rl.dragged();
                                iline_scale_len = Some((iline.id.clone(), target_len, commit));
                            }
                        });
                        ui.horizontal_wrapped(|ui| {
                            if iline.points.len() >= 3 {
                                let mut is_closed = iline.closed;
                                if ui
                                    .checkbox(&mut is_closed, "Closed Polygon")
                                    .on_hover_text("Connect last point back to P0 to form a closed internal sew loop")
                                    .changed()
                                {
                                    iline_set_closed = Some((iline.id.clone(), is_closed));
                                }
                            }
                            if ui
                                .small_button("+ Curve")
                                .on_hover_text("Insert smooth curve control point on longest segment")
                                .clicked()
                            {
                                iline_add_mid = Some(iline.id.clone());
                            }
                            if ui
                                .small_button("Split Mid")
                                .on_hover_text("Split longest segment into two independently sewable segments")
                                .clicked()
                            {
                                iline_split_mid = Some(iline.id.clone());
                            }
                            if iline.points.len() >= 3 {
                                if ui
                                    .small_button("Split Corners")
                                    .on_hover_text("Make every vertex a split anchor (each edge separately sewable)")
                                    .clicked()
                                {
                                    iline_set_all_anchors = Some((iline.id.clone(), true));
                                }
                                if segs.len() > 1
                                    && ui
                                        .small_button(if iline.closed { "1 Loop" } else { "Merge" })
                                        .on_hover_text("Merge all sub-segments back into one continuous seam")
                                        .clicked()
                                {
                                    iline_set_all_anchors = Some((iline.id.clone(), false));
                                }
                            }
                        });
                        let min_pts = if iline.closed { 3 } else { 2 };
                        let can_rm_pt = iline.points.len() > min_pts;
                        let anchor_count = get_internal_line_anchors(iline).len();
                        for (pi, pt) in iline.points.iter().enumerate() {
                            let mut px = (pt.x * 100.0).round() / 100.0;
                            let mut py = (pt.y * 100.0).round() / 100.0;
                            let is_anchor = is_internal_point_anchor(iline, pi);
                            let can_toggle = if iline.closed && iline.points.len() >= 3 {
                                !is_anchor || anchor_count > 1
                            } else {
                                pi > 0 && pi + 1 < iline.points.len()
                            };
                            ui.horizontal(|ui| {
                                if can_toggle {
                                    let (sym, col, tip) = if is_anchor {
                                        (
                                            "Anchor",
                                            pal.internal_line,
                                            "Split anchor (click to convert to smooth curve point)",
                                        )
                                    } else {
                                        (
                                            "Curve",
                                            pal.curve_point,
                                            "Curve control point (click to convert to split anchor)",
                                        )
                                    };
                                    if ui
                                        .small_button(RichText::new(sym).color(col))
                                        .on_hover_text(tip)
                                        .clicked()
                                    {
                                        iline_toggle_anchor = Some((iline.id.clone(), pi));
                                    }
                                } else {
                                    ui.label(
                                        RichText::new("Anchor")
                                            .small()
                                            .color(pal.internal_line),
                                    )
                                    .on_hover_text("Endpoint anchor (cannot convert to curve)");
                                }
                                ui.label(RichText::new(format!("P{pi}:")).small().monospace());
                                let rx = ui.add(
                                    egui::DragValue::new(&mut px)
                                        .speed(0.2)
                                        .prefix("x:")
                                        .suffix(" cm"),
                                );
                                let ry = ui.add(
                                    egui::DragValue::new(&mut py)
                                        .speed(0.2)
                                        .prefix("y:")
                                        .suffix(" cm"),
                                );
                                if rx.changed() || ry.changed() {
                                    let commit = rx.drag_stopped()
                                        || ry.drag_stopped()
                                        || (!rx.dragged() && !ry.dragged());
                                    iline_pt_edit = Some((iline.id.clone(), pi, px, py, commit));
                                }
                                if can_rm_pt
                                    && delete_icon_button(ui, "Remove internal line point", pal).clicked()
                                {
                                    iline_rm_pt = Some((iline.id.clone(), pi));
                                }
                            });
                        }
                        if ui
                            .small_button(
                                RichText::new("Remove Line")
                                    .color(pal.err),
                            )
                            .clicked()
                        {
                            iline_to_remove = Some(iline.id.clone());
                        }
                    });
            }

            if let Some((lid, new_name)) = iline_rename
                && let Some(l) = project.pieces[idx]
                    .internal_lines
                    .iter_mut()
                    .find(|l| l.id == lid)
            {
                l.name = new_name;
                out.project_changed = true;
            }
            if let Some((lid, tlen, commit)) = iline_scale_len {
                project.pieces[idx] =
                    scale_internal_line_to_length(&project.pieces[idx], &lid, tlen);
                *project = propagate_seam_lengths(project, &pid);
                out.project_changed = true;
                if commit {
                    out.commit_history = true;
                    out.rebuild_mesh = true;
                }
            }
            if let Some((lid, pi, px, py, commit)) = iline_pt_edit {
                project.pieces[idx] =
                    move_internal_line_point(&project.pieces[idx], &lid, pi, px, py);
                *project = propagate_seam_lengths(project, &pid);
                out.project_changed = true;
                if commit {
                    out.commit_history = true;
                    out.rebuild_mesh = true;
                }
            }
            if let Some((lid, closed)) = iline_set_closed {
                *project = set_internal_line_closed(project, &pid, &lid, closed);
                out.project_changed = true;
                out.commit_history = true;
                out.rebuild_mesh = true;
                out.set_status(StatusMsg::info(if closed {
                    "Converted internal seam to closed polygon."
                } else {
                    "Opened internal sew polygon."
                }));
            }
            if let Some((lid, split_all)) = iline_set_all_anchors {
                *project = set_all_internal_line_anchors(project, &pid, &lid, split_all);
                out.project_changed = true;
                out.commit_history = true;
                out.rebuild_mesh = true;
                out.set_status(StatusMsg::info(if split_all {
                    "Split internal seam at all corners."
                } else {
                    "Merged internal seam into one continuous loop/line."
                }));
            }
            if let Some((lid, pi)) = iline_toggle_anchor {
                *project = toggle_internal_line_point_anchor(project, &pid, &lid, pi);
                out.project_changed = true;
                out.commit_history = true;
                out.rebuild_mesh = true;
            }
            if let Some(lid) = iline_add_mid
                && let Some(line) = project.pieces[idx]
                    .internal_lines
                    .iter()
                    .find(|l| l.id == lid)
            {
                let segs = get_internal_line_segments(line);
                if let Some(longest) = segs
                    .iter()
                    .max_by(|a, b| a.length_cm.total_cmp(&b.length_cm))
                {
                    let seg_idx = longest.segment_index;
                    *project = add_curve_point_on_internal_segment(project, &pid, &lid, seg_idx, 0.5);
                    out.project_changed = true;
                    out.commit_history = true;
                    out.rebuild_mesh = true;
                }
            }
            if let Some(lid) = iline_split_mid
                && let Some(line) = project.pieces[idx]
                    .internal_lines
                    .iter()
                    .find(|l| l.id == lid)
            {
                let segs = get_internal_line_segments(line);
                if let Some(longest) = segs
                    .iter()
                    .max_by(|a, b| a.length_cm.total_cmp(&b.length_cm))
                {
                    let seg_idx = longest.segment_index;
                    *project = split_internal_line_with_remap(project, &pid, &lid, seg_idx, 0.5);
                    out.project_changed = true;
                    out.commit_history = true;
                    out.rebuild_mesh = true;
                }
            }
            if let Some((lid, pi)) = iline_rm_pt {
                *project = remove_point_from_internal_line(project, &pid, &lid, pi);
                out.project_changed = true;
                out.commit_history = true;
                out.rebuild_mesh = true;
            }
            if let Some(lid) = iline_to_remove {
                *project = remove_internal_sew_line(project, &pid, &lid);
                out.project_changed = true;
                out.commit_history = true;
                out.rebuild_mesh = true;
                out.set_status(StatusMsg::info("Removed internal sew line."));
            }
        }

        // Boolean Shape Cutout
        ui.add_space(4.0);
        egui::CollapsingHeader::new("Boolean Shape Cutout")
            .default_open(false)
            .show(ui, |ui| {
                let others: Vec<(String, String, bool)> = project
                    .pieces
                    .iter()
                    .filter(|p| p.id != pid)
                    .map(|p| {
                        (
                            p.id.clone(),
                            p.name.clone(),
                            does_piece_overlap_piece(&project.pieces[idx], p),
                        )
                    })
                    .collect();
                if !others.is_empty() {
                    if !others.iter().any(|(id, _, _)| id == &state.cut_partner_id) {
                        state.cut_partner_id = others
                            .iter()
                            .find(|(_, _, ov)| *ov)
                            .unwrap_or(&others[0])
                            .0
                            .clone();
                    }
                    let partner_name = others
                        .iter()
                        .find(|(id, _, _)| id == &state.cut_partner_id)
                        .map(|(_, n, _)| n.as_str())
                        .unwrap_or("");
                    egui::ComboBox::from_id_salt("cut_partner_cb")
                        .selected_text(partner_name)
                        .show_ui(ui, |ui| {
                            for (oid, oname, ov) in &others {
                                let lbl = if *ov {
                                    format!("{oname} (overlaps)")
                                } else {
                                    oname.clone()
                                };
                                ui.selectable_value(&mut state.cut_partner_id, oid.clone(), lbl);
                            }
                        });
                    ui.checkbox(&mut state.cut_link_equal, "Track cutter edits (Equal link)")
                        .on_hover_text("Automatically link the cutout hole to the cutter piece with Equal symmetry so edits to either stay in sync.");
                    if ui.button("Cut Hole Using Selected Partner").clicked()
                        && let Some(cutter) = project
                            .pieces
                            .iter()
                            .find(|p| p.id == state.cut_partner_id)
                            .cloned()
                    {
                        match cut_hole_with_piece(&project.pieces[idx], &cutter) {
                            Ok((mut updated, _)) => {
                                if !state.cut_link_equal
                                    && let Some(holes) = &mut updated.holes
                                    && let Some(last) = holes.last_mut()
                                {
                                    last.symmetry_link = None;
                                }
                                project.pieces[idx] = updated;
                                *project = propagate_symmetry(project, &pid);
                                out.project_changed = true;
                                out.commit_history = true;
                                out.rebuild_mesh = true;
                                out.set_status(StatusMsg::info(if state.cut_link_equal {
                                    format!("Punched {} cutout hole (linked Equal).", cutter.name)
                                } else {
                                    format!("Punched {} cutout hole.", cutter.name)
                                }));
                            }
                            Err(err) => {
                                out.set_status(StatusMsg::error(err));
                            }
                        }
                    }
                }
            });

        // Existing cutout holes on this piece — fully editable in 2D & Inspector!
        let holes_snapshot: Vec<PatternHole> =
            project.pieces[idx].holes.clone().unwrap_or_default();
        if !holes_snapshot.is_empty() {
            ui.add_space(4.0);
            ui.label(RichText::new(format!("Cutout Holes ({})", holes_snapshot.len())).strong());
            ui.label(
                RichText::new(
                    "Tip: Drag hole or vertices in 2D · Split / + Curve work on hole edges.",
                )
                .small()
                .color(pal.text_muted),
            );
            let mut hole_to_remove: Option<String> = None;
            let mut hole_rename: Option<(String, String)> = None;
            let mut hole_translate: Option<(String, f64, f64, bool)> = None;
            let mut hole_scale: Option<(String, f64, f64, bool)> = None;
            let mut hole_rotate: Option<(String, f64)> = None;
            let mut hole_center: Option<String> = None;
            let mut hole_unlink: Option<String> = None;
            let mut hole_link: Option<(String, String, SymmetryMode)> = None;

            for hole in &holes_snapshot {
                let hb = get_hole_bounds(hole);
                let hc = get_hole_centroid(hole);
                let hp = get_hole_perimeter(hole);
                let link_suffix = if hole.symmetry_link.is_some() {
                    " · Linked"
                } else {
                    ""
                };
                let header = format!(
                    "{} ({:.1}×{:.1} cm){link_suffix}",
                    hole.name, hb.width, hb.height
                );
                egui::CollapsingHeader::new(header)
                    .id_salt(format!("hole_{}", hole.id))
                    .default_open(false)
                    .show(ui, |ui| {
                        let mut hname_buf = hole.name.clone();
                        ui.horizontal(|ui| {
                            ui.label("Name:");
                            if ui.text_edit_singleline(&mut hname_buf).changed() {
                                hole_rename = Some((hole.id.clone(), hname_buf));
                            }
                        });

                        // Center position (local cm)
                        let mut cx = (hc.x * 100.0).round() / 100.0;
                        let mut cy = (hc.y * 100.0).round() / 100.0;
                        ui.horizontal(|ui| {
                            ui.label("Pos:");
                            let rx = ui.add(
                                egui::DragValue::new(&mut cx)
                                    .speed(0.2)
                                    .prefix("x:")
                                    .suffix(" cm"),
                            );
                            let ry = ui.add(
                                egui::DragValue::new(&mut cy)
                                    .speed(0.2)
                                    .prefix("y:")
                                    .suffix(" cm"),
                            );
                            if rx.changed() || ry.changed() {
                                let commit = rx.drag_stopped()
                                    || ry.drag_stopped()
                                    || (!rx.dragged() && !ry.dragged());
                                hole_translate =
                                    Some((hole.id.clone(), cx - hc.x, cy - hc.y, commit));
                            }
                        });

                        // Exact W x H resize
                        let mut hw = (hb.width * 100.0).round() / 100.0;
                        let mut hh = (hb.height * 100.0).round() / 100.0;
                        ui.horizontal(|ui| {
                            ui.label("Size:");
                            let rw = ui.add(
                                egui::DragValue::new(&mut hw)
                                    .range(0.5..=500.0)
                                    .speed(0.2)
                                    .prefix("W:")
                                    .suffix(" cm"),
                            );
                            let rh = ui.add(
                                egui::DragValue::new(&mut hh)
                                    .range(0.5..=500.0)
                                    .speed(0.2)
                                    .prefix("H:")
                                    .suffix(" cm"),
                            );
                            if (rw.changed() || rh.changed()) && hb.width > 1e-4 && hb.height > 1e-4
                            {
                                let commit = rw.drag_stopped()
                                    || rh.drag_stopped()
                                    || (!rw.dragged() && !rh.dragged());
                                hole_scale =
                                    Some((hole.id.clone(), hw / hb.width, hh / hb.height, commit));
                            }
                        });
                        ui.label(
                            RichText::new(format!(
                                "Perimeter: {hp:.1} cm · {} vertices",
                                hole.vertices.len()
                            ))
                            .small()
                            .color(pal.text_muted),
                        );

                        ui.horizontal_wrapped(|ui| {
                            if ui.small_button("0.8×").clicked() {
                                hole_scale = Some((hole.id.clone(), 0.8, 0.8, true));
                            }
                            if ui.small_button("1.25×").clicked() {
                                hole_scale = Some((hole.id.clone(), 1.25, 1.25, true));
                            }
                            if ui.small_button("Rot -15°").clicked() {
                                hole_rotate = Some((hole.id.clone(), -15.0));
                            }
                            if ui.small_button("Rot +15°").clicked() {
                                hole_rotate = Some((hole.id.clone(), 15.0));
                            }
                            if ui
                                .small_button("Center")
                                .on_hover_text("Center hole on piece")
                                .clicked()
                            {
                                hole_center = Some(hole.id.clone());
                            }
                        });

                        // Hole Symmetry Link (tracks modifications with linked piece, like Equal copies)
                        if let Some(link) = &hole.symmetry_link {
                            let tgt_name = project
                                .pieces
                                .iter()
                                .find(|p| p.id == link.target_piece_id)
                                .map(|p| p.name.clone())
                                .unwrap_or_else(|| "(missing)".to_string());
                            let mode_txt = match link.mode {
                                SymmetryMode::Equal => "Equal",
                                SymmetryMode::MirrorX => "Mirror X",
                                SymmetryMode::MirrorY => "Mirror Y",
                                SymmetryMode::MirrorXY => "Mirror XY",
                            };
                            ui.horizontal(|ui| {
                                ui.label(
                                    RichText::new(format!("Linked → {tgt_name} ({mode_txt})"))
                                        .small()
                                        .color(pal.curve_point),
                                );
                                if ui.small_button("Unlink").clicked() {
                                    hole_unlink = Some(hole.id.clone());
                                }
                            });
                        } else if !other_pieces_meta.is_empty() {
                            if !other_pieces_meta
                                .iter()
                                .any(|(id, _, _)| id == &state.hole_link_target_piece_id)
                            {
                                state.hole_link_target_piece_id = other_pieces_meta[0].0.clone();
                            }
                            let tname = other_pieces_meta
                                .iter()
                                .find(|(id, _, _)| id == &state.hole_link_target_piece_id)
                                .map(|x| x.1.as_str())
                                .unwrap_or("");
                            ui.horizontal(|ui| {
                                egui::ComboBox::from_id_salt(format!("hole_link_tgt_{}", hole.id))
                                    .width(105.0)
                                    .selected_text(tname)
                                    .show_ui(ui, |ui| {
                                        for (oid, oname, _) in &other_pieces_meta {
                                            ui.selectable_value(
                                                &mut state.hole_link_target_piece_id,
                                                oid.clone(),
                                                oname,
                                            );
                                        }
                                    });
                                let mode_lbl = match state.hole_link_mode {
                                    SymmetryMode::Equal => "Equal",
                                    SymmetryMode::MirrorX => "Mirror X",
                                    SymmetryMode::MirrorY => "Mirror Y",
                                    SymmetryMode::MirrorXY => "Mirror XY",
                                };
                                egui::ComboBox::from_id_salt(format!("hole_link_mode_{}", hole.id))
                                    .width(74.0)
                                    .selected_text(mode_lbl)
                                    .show_ui(ui, |ui| {
                                        ui.selectable_value(
                                            &mut state.hole_link_mode,
                                            SymmetryMode::Equal,
                                            "Equal",
                                        );
                                        ui.selectable_value(
                                            &mut state.hole_link_mode,
                                            SymmetryMode::MirrorX,
                                            "Mirror X",
                                        );
                                        ui.selectable_value(
                                            &mut state.hole_link_mode,
                                            SymmetryMode::MirrorY,
                                            "Mirror Y",
                                        );
                                        ui.selectable_value(
                                            &mut state.hole_link_mode,
                                            SymmetryMode::MirrorXY,
                                            "Mirror XY",
                                        );
                                    });
                            });
                            if ui.small_button("Link Hole & Sync").clicked() {
                                hole_link = Some((
                                    hole.id.clone(),
                                    state.hole_link_target_piece_id.clone(),
                                    state.hole_link_mode,
                                ));
                            }
                        }

                        if ui
                            .small_button(
                                RichText::new("Remove Hole")
                                    .color(pal.err),
                            )
                            .clicked()
                        {
                            hole_to_remove = Some(hole.id.clone());
                        }
                    });
            }

            if let Some((hid, new_name)) = hole_rename
                && let Some(holes) = &mut project.pieces[idx].holes
                && let Some(h) = holes.iter_mut().find(|h| h.id == hid)
            {
                h.name = new_name;
                out.project_changed = true;
            }
            if let Some((hid, dx, dy, commit)) = hole_translate {
                project.pieces[idx] = translate_hole(&project.pieces[idx], &hid, dx, dy);
                *project = propagate_symmetry(project, &pid);
                out.project_changed = true;
                if commit {
                    out.commit_history = true;
                    out.rebuild_mesh = true;
                }
            }
            if let Some((hid, fx, fy, commit)) = hole_scale {
                project.pieces[idx] = scale_hole_xy(&project.pieces[idx], &hid, fx, fy);
                *project = propagate_seam_lengths(project, &pid);
                out.project_changed = true;
                if commit {
                    out.commit_history = true;
                    out.rebuild_mesh = true;
                }
            }
            if let Some((hid, deg)) = hole_rotate {
                project.pieces[idx] = rotate_hole(&project.pieces[idx], &hid, deg);
                *project = propagate_symmetry(project, &pid);
                out.project_changed = true;
                out.commit_history = true;
                out.rebuild_mesh = true;
            }
            if let Some(hid) = hole_center {
                let pc = get_piece_centroid(&project.pieces[idx]);
                if let Some(holes) = &project.pieces[idx].holes
                    && let Some(h) = holes.iter().find(|h| h.id == hid)
                {
                    let hc = get_hole_centroid(h);
                    project.pieces[idx] =
                        translate_hole(&project.pieces[idx], &hid, pc.x - hc.x, pc.y - hc.y);
                    *project = propagate_symmetry(project, &pid);
                    out.project_changed = true;
                    out.commit_history = true;
                    out.rebuild_mesh = true;
                }
            }
            if let Some(hid) = hole_unlink
                && let Some(holes) = &mut project.pieces[idx].holes
                && let Some(h) = holes.iter_mut().find(|h| h.id == hid)
            {
                h.symmetry_link = None;
                *project = propagate_symmetry(project, &pid);
                out.project_changed = true;
                out.commit_history = true;
                out.set_status(StatusMsg::info("Unlinked cutout hole."));
            }
            if let Some((hid, target_id, mode)) = hole_link
                && let Some(holes) = &mut project.pieces[idx].holes
                && let Some(h) = holes.iter_mut().find(|h| h.id == hid)
            {
                h.symmetry_link = Some(SymmetryLink {
                    target_piece_id: target_id.clone(),
                    mode,
                });
                *project = propagate_symmetry(project, &target_id);
                out.project_changed = true;
                out.commit_history = true;
                out.rebuild_mesh = true;
                out.set_status(StatusMsg::info("Linked cutout hole for live symmetry."));
            }
            if let Some(hid) = hole_to_remove {
                *project = remove_hole_from_piece(project, &pid, &hid);
                out.project_changed = true;
                out.commit_history = true;
                out.rebuild_mesh = true;
                out.set_status(StatusMsg::info("Removed cutout hole."));
            }
        }

        ui.add_space(4.0);
        if ui
            .button(RichText::new("Delete Piece").color(pal.err))
            .on_hover_text("Delete this piece and clean up attached seams & weights (Ctrl+Z to undo)")
            .clicked()
        {
            edit_ctx.begin_edit(project);
            let summary = delete_pieces(project, std::slice::from_ref(&pid));
            selection.prune(project);
            out.project_changed = true;
            out.commit_history = true;
            out.rebuild_mesh = true;
            if !summary.removed_names.is_empty() {
                out.set_status(StatusMsg::info(summary.status_text()));
            }
        }
    } else {
        ui.label(
            RichText::new("Click any piece in the 2D canvas or Pieces list to edit it.")
                .small()
                .color(pal.text_muted),
        );
    }
    }); // end Selected Piece CollapsingHeader

    // 3. Seams peer CollapsingHeader with mismatch badge (L7 + L8 + L9 + L10)
    ui.add_space(4.0);
    let mismatched_count = project
        .seams
        .iter()
        .filter(|seam| {
            let mut mn = f64::INFINITY;
            let mut mx = 0.0_f64;
            for m in &seam.members {
                if let Some(p) = project.pieces.iter().find(|p| p.id == m.piece_id) {
                    let l = get_seam_member_length(p, m);
                    if l > 1e-4 {
                        mn = mn.min(l);
                        mx = mx.max(l);
                    }
                }
            }
            mn.is_finite() && (mx - mn) > 0.5
        })
        .count();
    let seams_header = if mismatched_count > 0 {
        format!(
            "Seams ({} · {} mismatched)",
            project.seams.len(),
            mismatched_count
        )
    } else {
        format!("Seams ({})", project.seams.len())
    };

    egui::CollapsingHeader::new(seams_header)
        .id_salt("pat_sec_seams")
        .default_open(true)
        .show(ui, |ui| {
            // Fabrication & stitch construction toolbar (Auto-Join + Materialize Joined Layout)
            let joined_count = project
                .seams
                .iter()
                .filter(|s| s.construction == SeamConstruction::JoinedFold)
                .count();
            let rev_count = project
                .seams
                .iter()
                .filter(|s| resolve_seam_construction(project, s) == SeamConstruction::Reversed)
                .count();
            let ts_count = project
                .seams
                .iter()
                .filter(|s| resolve_seam_construction(project, s) == SeamConstruction::TopStitched)
                .count();

            ui.horizontal_wrapped(|ui| {
                if ui
                    .small_button("Auto-Join Print Pieces")
                    .on_hover_text(
                        "Detect flat-joinable 2-way seams (e.g. root collar to tube, bellows hinge walls) and mark them Joined / Fold for stronger continuous cloth & merged 1:1 plot export.",
                    )
                    .clicked()
                {
                    let detected = auto_detect_joinable_seams(project);
                    if detected.is_empty() {
                        out.set_status(StatusMsg::info(
                            "No additional flat-joinable seams detected.",
                        ));
                    } else {
                        edit_ctx.begin_edit(project);
                        let mut names = Vec::new();
                        for sid in &detected {
                            if let Some(s) = project.seams.iter_mut().find(|s| s.id == *sid) {
                                s.construction = SeamConstruction::JoinedFold;
                                names.push(s.name.clone());
                            }
                        }
                        out.project_changed = true;
                        out.commit_history = true;
                        out.rebuild_mesh = true;
                        out.set_status(StatusMsg::success(format!(
                            "Marked {} seam(s) as Joined / Fold: {}",
                            names.len(),
                            names.join(", ")
                        )));
                    }
                }
                if ui
                    .add_enabled(joined_count > 0, egui::Button::new("Materialize Joined Layout").small())
                    .on_hover_text(
                        "Preview/apply all Joined / Fold seams directly onto the 2D pattern canvas (Ctrl+Z restores the unjoined 3D simulation layout). SVG/DXF export applies joins automatically even without clicking this.",
                    )
                    .on_disabled_hover_text("Mark at least one seam as Joined / Fold (or click Auto-Join Print Pieces) first")
                    .clicked()
                {
                    let fab = build_fabrication_project(project);
                    if fab.joined_count > 0 {
                        edit_ctx.begin_edit(project);
                        *project = fab.project;
                        state.expanded_seam_id = None;
                        out.project_changed = true;
                        out.commit_history = true;
                        out.rebuild_mesh = true;
                        out.set_status(StatusMsg::success(format!(
                            "Merged {} joined seam(s) into {} pieces — Ctrl+Z to restore unjoined simulation layout.",
                            fab.joined_count,
                            project.pieces.len()
                        )));
                    } else if !fab.warnings.is_empty() {
                        out.set_status(StatusMsg::warn(fab.warnings.join("; ")));
                    }
                }
            });
            ui.label(
                RichText::new(format!(
                    "FOLD: {joined_count}  ·  TS (top-stitch): {ts_count}  ·  REV (no top-stitch): {rev_count}"
                ))
                .small()
                .color(pal.text_muted),
            );
            ui.add_space(2.0);

            let pieces_ref = project.pieces.clone();
            let mut seam_to_delete: Option<usize> = None;

            for si in 0..project.seams.len() {
                let seam_id = project.seams[si].id.clone();
                let seam_name = project.seams[si].name.clone();
                let seam_color = project.seams[si].color.clone();
                let seam_members_len = project.seams[si].members.len();
                let seam_fold_hint = project.seams[si].fold_hint;
                let seam_constr = project.seams[si].construction;
                let resolved_constr = resolve_seam_construction(project, &project.seams[si]);
                let mut min_len = f64::INFINITY;
                let mut max_len = 0.0_f64;
                for m in &project.seams[si].members {
                    if let Some(p) = pieces_ref.iter().find(|p| p.id == m.piece_id) {
                        let l = get_seam_member_length(p, m);
                        if l > 1e-4 {
                            min_len = min_len.min(l);
                            max_len = max_len.max(l);
                        }
                    }
                }
                let mismatch = if min_len.is_finite() {
                    (max_len - min_len).max(0.0)
                } else {
                    0.0
                };
                let is_expanded = state.expanded_seam_id.as_deref() == Some(seam_id.as_str());
                let scol = parse_hex_color32(&seam_color, 255);
                let seam_issue = issues
                    .iter()
                    .find(|iss| iss.target == IssueTarget::Seam(seam_id.clone()));

                let row_resp = ui.horizontal(|ui| {
                    let (r, _) = ui.allocate_exact_size(egui::vec2(8.0, 8.0), egui::Sense::hover());
                    ui.painter().circle_filled(r.center(), 3.8, scol);
                    let chevron = if is_expanded {
                        IconKind::ChevronDown
                    } else {
                        IconKind::ChevronRight
                    };
                    if icons::icon_text_button(
                        ui,
                        chevron,
                        &format!("{seam_name} ({seam_members_len}-way)"),
                        is_expanded,
                    )
                    .clicked()
                    {
                        if is_expanded {
                            state.expanded_seam_id = None;
                        } else {
                            state.expanded_seam_id = Some(seam_id.clone());
                        }
                    }
                    if let Some(deg) = seam_fold_hint.angle_deg() {
                        ui.label(
                            RichText::new(format!("{deg:+.0}°"))
                                .small()
                                .monospace()
                                .color(pal.accent),
                        )
                        .on_hover_text(format!(
                            "3D fold direction hint: {}",
                            seam_fold_hint.short_label()
                        ));
                    }
                    let (badge_col, badge_tip) = match resolved_constr {
                        SeamConstruction::JoinedFold => (
                            Color32::from_rgb(13, 148, 136),
                            format!(
                                "Joined / Continuous Fold — merged into 1 cut piece on SVG/DXF export; continuous cloth strength ({:.0} N/cm, no seam rip/leak).",
                                project.material.cloth_break_strength_n_per_cm
                            ),
                        ),
                        SeamConstruction::Reversed => (
                            pal.warn,
                            format!(
                                "Reversed / Inside-Out — CANNOT top-stitch (plain seam strength {:.0} N/cm).{}",
                                effective_seam_break_n_per_cm(&project.material, resolved_constr)
                                    .unwrap_or(project.material.seam_break_strength_n_per_cm),
                                if seam_constr.is_auto() { " [Auto: tube self-seam]" } else { "" }
                            ),
                        ),
                        SeamConstruction::TopStitched | SeamConstruction::Auto => (
                            pal.ok,
                            format!(
                                "Top-Stitched / Flat-Felled — accessible flat under machine (~{:.0} N/cm).{}",
                                effective_seam_break_n_per_cm(&project.material, resolved_constr)
                                    .unwrap_or(project.material.seam_break_strength_n_per_cm),
                                if seam_constr.is_auto() { " [Auto]" } else { "" }
                            ),
                        ),
                    };
                    ui.label(
                        RichText::new(format!("[{}]", resolved_constr.badge_tag()))
                            .small()
                            .monospace()
                            .strong()
                            .color(badge_col),
                    )
                    .on_hover_text(badge_tip);
                    let seam_sym = project.seams[si].symmetry;
                    if !seam_sym.is_off() {
                        ui.label(
                            RichText::new(format!("[{}]", seam_sym.badge_tag()))
                                .small()
                                .monospace()
                                .strong()
                                .color(pal.seam_sym_badge),
                        )
                        .on_hover_text(format!(
                            "Seam-only vertex symmetry: {} — editing vertices/curves on one side syncs partner seam edge(s) while keeping the rest of each piece independent.",
                            seam_sym.short_label()
                        ));
                    }
                    if mismatch > 0.5 {
                        icons::icon_inline(ui, IconKind::Warning, 12.0, pal.warn);
                        ui.label(
                            RichText::new(format!("Δ {mismatch:.1} cm"))
                                .small()
                                .color(pal.warn),
                        )
                        .on_hover_text(format!(
                            "Member edge lengths differ by {mismatch:.2} cm ({min_len:.1}–{max_len:.1} cm)"
                        ));
                    } else if let Some(iss) = seam_issue {
                        icons::icon_inline(ui, IconKind::Warning, 12.0, pal.err)
                            .on_hover_text(&iss.message);
                    }
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if delete_icon_button(ui, "Delete seam", pal).clicked() {
                            seam_to_delete = Some(si);
                        }
                        let mut lock_len = project.seams[si].lock_length;
                        if ui.checkbox(&mut lock_len, "Lock").changed() {
                            edit_ctx.begin_edit(project);
                            project.seams[si].lock_length = lock_len;
                            out.project_changed = true;
                        }
                    });
                });

                if row_resp.response.hovered() {
                    out.highlighted_seam_id = Some(Some(seam_id.clone()));
                }

                // Live per-seam load readout & utilization bar (when simulation has run)
                if let Some(sl) = field_snapshot.and_then(|s| s.seam_loads.get(si))
                    && sl.peak_n_per_cm > 0.05
                {
                    let pct = (sl.max_util * 100.0).max(0.0);
                    let u_col = theme::rgb_f32_to_color32(safety_factor_rgb(sl.max_util as f32));
                    ui.indent(format!("seam_load_bar_{si}"), |ui| {
                        ui.horizontal(|ui| {
                            ui.label(
                                RichText::new(format!(
                                    "peak {:.1} · mean {:.1} N/cm · {:.0}%{}",
                                    sl.peak_n_per_cm,
                                    sl.mean_n_per_cm,
                                    pct,
                                    if sl.is_joined_fold { " cloth" } else { " seam" }
                                ))
                                .small()
                                .monospace()
                                .color(if sl.max_util >= 1.0 {
                                    pal.err
                                } else if sl.max_util >= 0.67 {
                                    pal.warn
                                } else {
                                    pal.text_muted
                                }),
                            );
                        });
                        let bar_w = (ui.available_width() - 2.0).max(40.0);
                        let (min_bar_r, _) =
                            ui.allocate_exact_size(egui::vec2(40.0, 4.0), egui::Sense::hover());
                        let bar_r =
                            egui::Rect::from_min_size(min_bar_r.min, egui::vec2(bar_w, 4.0));
                        ui.painter()
                            .rect_filled(bar_r, 2.0, pal.sparkline_grid);
                        let fill_w = (bar_r.width() * (sl.max_util as f32).clamp(0.0, 1.0)).max(2.0);
                        let fill_r = egui::Rect::from_min_size(
                            bar_r.min,
                            egui::vec2(fill_w, bar_r.height()),
                        );
                        ui.painter().rect_filled(fill_r, 2.0, u_col);
                    });
                }

                if is_expanded {
                    out.highlighted_seam_id = Some(Some(seam_id.clone()));
                    ui.indent(format!("seam_detail_{si}"), |ui| {
                        let can_rm_member = project.seams[si].members.len() > 2;
                        let mut member_to_remove: Option<usize> = None;
                        for mi in 0..project.seams[si].members.len() {
                            let m_clone = project.seams[si].members[mi].clone();
                            let pname = pieces_ref
                                .iter()
                                .find(|p| p.id == m_clone.piece_id)
                                .map(|p| p.name.as_str())
                                .unwrap_or("Missing Piece");
                            let mlen = pieces_ref
                                .iter()
                                .find(|p| p.id == m_clone.piece_id)
                                .map(|p| get_seam_member_length(p, &m_clone))
                                .unwrap_or(0.0);
                            let kind_lbl = match m_clone.kind {
                                SeamMemberKind::Boundary => {
                                    format!("Side #{}", m_clone.side_index.unwrap_or(0))
                                }
                                SeamMemberKind::Internal => {
                                    if let Some(sidx) = m_clone.side_index {
                                        format!("Sew Line #{sidx}")
                                    } else {
                                        "Sew Line".into()
                                    }
                                }
                            };
                            let dir_lbl = if m_clone.reverse { "← Rev" } else { "→ Fwd" };
                            ui.horizontal(|ui| {
                                ui.label(
                                    RichText::new(format!("{pname} · {kind_lbl} ({mlen:.1} cm)"))
                                        .small()
                                        .color(pal.text_primary),
                                );
                                ui.with_layout(
                                    egui::Layout::right_to_left(egui::Align::Center),
                                    |ui| {
                                        if can_rm_member
                                            && delete_icon_button(ui, "Remove edge from seam", pal)
                                                .clicked()
                                        {
                                            member_to_remove = Some(mi);
                                        }
                                        if ui
                                            .small_button(dir_lbl)
                                            .on_hover_text("Flip stitch direction along this edge")
                                            .clicked()
                                        {
                                            edit_ctx.begin_edit(project);
                                            project.seams[si].members[mi].reverse = !m_clone.reverse;
                                            out.project_changed = true;
                                            out.commit_history = true;
                                            out.rebuild_mesh = true;
                                        }
                                    },
                                );
                            });
                        }
                        if let Some(mi) = member_to_remove {
                            edit_ctx.begin_edit(project);
                            project.seams[si].members.remove(mi);
                            out.project_changed = true;
                            out.commit_history = true;
                            out.rebuild_mesh = true;
                        }
                        ui.horizontal(|ui| {
                            ui.label(RichText::new("Fold Hint:").small().color(pal.text_muted));
                            let mut next_hint = project.seams[si].fold_hint;
                            egui::ComboBox::from_id_salt(format!("seam_fold_hint_{si}"))
                                .selected_text(next_hint.short_label())
                                .width(126.0)
                                .show_ui(ui, |ui| {
                                    for (hint, desc) in [
                                        (SeamFoldHint::Auto, "Auto (infer 3D orientation)"),
                                        (SeamFoldHint::Flat, "Flat (0° — continue straight)"),
                                        (SeamFoldHint::CurveIn, "Curve In (+45° — round tube)"),
                                        (SeamFoldHint::CornerIn, "Corner In (+90° — cap/wall)"),
                                        (SeamFoldHint::CornerOut, "Corner Out (-90° — flange)"),
                                        (SeamFoldHint::FoldBack, "Fold Back (180° — pillow)"),
                                    ] {
                                        ui.selectable_value(&mut next_hint, hint, desc);
                                    }
                                    let is_custom = matches!(next_hint, SeamFoldHint::Custom { .. });
                                    if ui.selectable_label(is_custom, "Custom angle…").clicked()
                                        && !is_custom
                                    {
                                        next_hint = SeamFoldHint::Custom { angle_deg: 60.0 };
                                    }
                                });
                            if next_hint != project.seams[si].fold_hint {
                                edit_ctx.begin_edit(project);
                                project.seams[si].fold_hint = next_hint;
                                out.project_changed = true;
                                out.commit_history = true;
                                out.rebuild_mesh = true;
                            }
                            if let SeamFoldHint::Custom { mut angle_deg } = project.seams[si].fold_hint
                            {
                                let r = ui.add(
                                    egui::DragValue::new(&mut angle_deg)
                                        .range(-180.0..=180.0)
                                        .speed(1.0)
                                        .fixed_decimals(0)
                                        .suffix("°"),
                                );
                                if r.changed() {
                                    edit_ctx.begin_edit(project);
                                    project.seams[si].fold_hint = SeamFoldHint::Custom { angle_deg };
                                    out.project_changed = true;
                                    out.rebuild_mesh = true;
                                }
                                if r.drag_stopped() || r.lost_focus() {
                                    out.commit_history = true;
                                }
                            }
                        });
                        ui.horizontal(|ui| {
                            ui.label(RichText::new("Stitch:").small().color(pal.text_muted));
                            let mut next_constr = project.seams[si].construction;
                            let join_check = check_seam_joinability(project, si);
                            let selected_txt = if next_constr.is_auto() {
                                format!("Auto ({})", resolved_constr.short_label())
                            } else {
                                next_constr.short_label().to_string()
                            };
                            egui::ComboBox::from_id_salt(format!("seam_constr_{si}"))
                                .selected_text(selected_txt)
                                .width(175.0)
                                .show_ui(ui, |ui| {
                                    ui.selectable_value(
                                        &mut next_constr,
                                        SeamConstruction::Auto,
                                        "Auto (REV on self-seams, TS else)",
                                    );
                                    ui.selectable_value(
                                        &mut next_constr,
                                        SeamConstruction::TopStitched,
                                        "Top-Stitched / Flat-Felled [TS]",
                                    );
                                    ui.selectable_value(
                                        &mut next_constr,
                                        SeamConstruction::Reversed,
                                        "Reversed / Inside-Out — No TS [REV]",
                                    );
                                    let can_join = join_check.is_ok();
                                    let join_resp = ui.add_enabled(
                                        can_join,
                                        egui::Button::selectable(
                                            next_constr == SeamConstruction::JoinedFold,
                                            "Joined / Fold — Merge on Print [FOLD]",
                                        ),
                                    );
                                    let join_resp = match &join_check {
                                        Ok(_) => join_resp.on_hover_text(
                                            "Flat-joinable! Merges pieces into 1 continuous cut pattern on SVG/DXF export and removes seam weakness in simulation.",
                                        ),
                                        Err(why) => join_resp.on_disabled_hover_text(why),
                                    };
                                    if join_resp.clicked() {
                                        next_constr = SeamConstruction::JoinedFold;
                                    }
                                });
                            if next_constr != project.seams[si].construction {
                                edit_ctx.begin_edit(project);
                                project.seams[si].construction = next_constr;
                                out.project_changed = true;
                                out.commit_history = true;
                                out.rebuild_mesh = true;
                            }
                        });
                        ui.horizontal(|ui| {
                            ui.label(RichText::new("Symmetry:").small().color(pal.text_muted));
                            let mut next_sym = project.seams[si].symmetry;
                            egui::ComboBox::from_id_salt(format!("seam_sym_{si}"))
                                .selected_text(next_sym.short_label())
                                .width(142.0)
                                .show_ui(ui, |ui| {
                                    ui.selectable_value(
                                        &mut next_sym,
                                        SeamSymmetryMode::Off,
                                        "Off",
                                    );
                                    ui.selectable_value(
                                        &mut next_sym,
                                        SeamSymmetryMode::MirrorOutward,
                                        "Mirror (Outward)",
                                    )
                                    .on_hover_text(
                                        "Outward curve bulge on one edge mirrors as outward bulge on partner seam edge(s).",
                                    );
                                    ui.selectable_value(
                                        &mut next_sym,
                                        SeamSymmetryMode::NestedOpposite,
                                        "Nested (Opposite)",
                                    )
                                    .on_hover_text(
                                        "Outward curve bulge on one edge maps as inward curve on partner seam edge(s).",
                                    );
                                });
                            if next_sym != project.seams[si].symmetry {
                                edit_ctx.begin_edit(project);
                                project.seams[si].symmetry = next_sym;
                                if !next_sym.is_off() {
                                    let modified = sync_seam_member_shape(
                                        project,
                                        si,
                                        0,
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
                                    "Seam symmetry for '{}': {}.",
                                    project.seams[si].name,
                                    next_sym.short_label()
                                )));
                            }
                            if !project.seams[si].symmetry.is_off()
                                && ui
                                    .small_button("Sync")
                                    .on_hover_text(
                                        "Immediately sync partner seam vertices to match Member #1",
                                    )
                                    .clicked()
                            {
                                edit_ctx.begin_edit(project);
                                let modified = sync_seam_member_shape(
                                    project,
                                    si,
                                    0,
                                    SeamEndpointAnchor::CenterMidpoint,
                                );
                                for mpid in modified {
                                    *project = propagate_symmetry(project, &mpid);
                                }
                                out.project_changed = true;
                                out.commit_history = true;
                                out.rebuild_mesh = true;
                                out.set_status(StatusMsg::info(format!(
                                    "Synced seam vertices for '{}'.",
                                    project.seams[si].name
                                )));
                            }
                        });
                    });
                }
            }

            if let Some(si) = seam_to_delete {
                edit_ctx.begin_edit(project);
                let removed = project.seams.remove(si);
                if state.expanded_seam_id.as_deref() == Some(removed.id.as_str()) {
                    state.expanded_seam_id = None;
                }
                out.project_changed = true;
                out.commit_history = true;
                out.rebuild_mesh = true;
                out.set_status(StatusMsg::info(format!(
                    "Deleted '{}' — Ctrl+Z to undo.",
                    removed.name
                )));
            }
        });
}

fn render_piece_3d_pose_section(
    ui: &mut egui::Ui,
    project: &mut InflatableProject,
    idx: usize,
    mesh: &SimMesh,
    state: &mut InspectorState,
    out: &mut UiOutcome,
) {
    let pal = theme::palette(ui);
    let pid = project.pieces[idx].id.clone();
    let cur_kind = init3d_kind(&project.pieces[idx].init3d);
    let header_title = format!(
        "Piece Pose — {} [{}]",
        project.pieces[idx].name,
        cur_kind.short_label()
    );

    ui.add_space(4.0);
    egui::CollapsingHeader::new(header_title)
        .id_salt(format!("init3d_pose_{pid}"))
        .default_open(project.pieces[idx].init3d.is_some())
        .show(ui, |ui| {
            let mut next_kind = cur_kind;
            ui.horizontal(|ui| {
                ui.label("Mode:");
                egui::ComboBox::from_id_salt(format!("init3d_kind_{pid}"))
                    .width(155.0)
                    .selected_text(cur_kind.label())
                    .show_ui(ui, |ui| {
                        for k in [
                            Init3DKind::Auto,
                            Init3DKind::Plane,
                            Init3DKind::Cylinder,
                            Init3DKind::CylinderX,
                            Init3DKind::LensCurved,
                        ] {
                            ui.selectable_value(&mut next_kind, k, k.label());
                        }
                    });
            });

            if next_kind != cur_kind {
                let piece_ref = &project.pieces[idx];
                let center_cm = piece_init_centroid_cm(piece_ref, mesh);
                let new_hint = if next_kind == Init3DKind::Auto {
                    None
                } else {
                    let inferred = infer_piece_init3d_hint(piece_ref, project, mesh);
                    if init3d_kind(&Some(inferred.clone())) == next_kind {
                        Some(inferred)
                    } else {
                        default_init3d_hint_for_kind(piece_ref, next_kind, center_cm)
                    }
                };
                project.pieces[idx].init3d = new_hint;
                out.project_changed = true;
                out.commit_history = true;
                out.rebuild_mesh = true;
                out.pause_sim = true;
                out.set_status(StatusMsg::info(format!(
                    "Set '{}' 3D starting placement to {}.",
                    project.pieces[idx].name,
                    next_kind.label()
                )));
                return;
            }

            let Some(mut hint) = project.pieces[idx].init3d.clone() else {
                let c = piece_init_centroid_cm(&project.pieces[idx], mesh);
                ui.label(
                    RichText::new(format!(
                        "Auto center: ({:+.1}, {:+.1}, {:+.1}) cm",
                        c[0], c[1], c[2]
                    ))
                    .small()
                    .monospace()
                    .color(pal.text_muted),
                );
                if ui
                    .small_button("Capture & Edit Current 3D Pose")
                    .on_hover_text(
                        "Bake the auto-aligned 3D starting pose into editable coordinates",
                    )
                    .clicked()
                {
                    let baked = infer_piece_init3d_hint(&project.pieces[idx], project, mesh);
                    project.pieces[idx].init3d = Some(baked);
                    out.project_changed = true;
                    out.commit_history = true;
                    out.rebuild_mesh = true;
                    out.pause_sim = true;
                    out.set_status(StatusMsg::info(format!(
                        "Captured current 3D pose for '{}'.",
                        project.pieces[idx].name
                    )));
                }
                ui.label(
                    RichText::new(
                        "Tip: Toggle 'Pose 3D' in the 3D viewport to drag/rotate directly.",
                    )
                    .small()
                    .color(pal.text_muted),
                );
                return;
            };

            #[derive(Default)]
            struct DragTrack {
                started: bool,
                stopped: bool,
                dragged: bool,
                changed: bool,
                instant_commit: bool,
            }
            impl DragTrack {
                fn record(&mut self, r: &egui::Response) -> bool {
                    if r.drag_started() {
                        self.started = true;
                    }
                    if r.drag_stopped() {
                        self.stopped = true;
                    }
                    if r.dragged() {
                        self.dragged = true;
                    }
                    if r.changed() {
                        self.changed = true;
                        true
                    } else {
                        false
                    }
                }
            }

            let mut dt = DragTrack::default();
            let piece_snapshot = project.pieces[idx].clone();

            let mut lens_new_euler: Option<[f64; 3]> = None;
            match &mut hint {
                Init3DHint::Plane {
                    origin_cm,
                    axis_x,
                    axis_y,
                    flip_normal,
                } => {
                    let mut center = plane_center_cm(&piece_snapshot, *origin_cm, *axis_x, *axis_y);
                    let mut euler = plane_axes_to_euler_deg(*axis_x, *axis_y);

                    let mut center_changed = false;
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Center:").small());
                        for (lbl, val) in ["X", "Y", "Z"].into_iter().zip(center.iter_mut()) {
                            ui.label(RichText::new(lbl).small().monospace());
                            let r = ui.add(
                                egui::DragValue::new(val)
                                    .speed(0.25)
                                    .fixed_decimals(1)
                                    .suffix(" cm"),
                            );
                            if dt.record(&r) {
                                center_changed = true;
                            }
                        }
                    });
                    if center_changed {
                        *origin_cm =
                            plane_origin_from_center_cm(&piece_snapshot, center, *axis_x, *axis_y);
                    }

                    let mut rot_changed = false;
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Rot:").small());
                        for (lbl, val) in ["Rx", "Ry", "Rz"].into_iter().zip(euler.iter_mut()) {
                            ui.label(RichText::new(lbl).small().monospace());
                            let r = ui.add(
                                egui::DragValue::new(val)
                                    .range(-360.0..=360.0)
                                    .speed(0.5)
                                    .fixed_decimals(1)
                                    .suffix("°"),
                            );
                            if dt.record(&r) {
                                rot_changed = true;
                            }
                        }
                    });
                    if rot_changed {
                        let (ax, ay) = euler_deg_to_plane_axes(euler);
                        *axis_x = ax;
                        *axis_y = ay;
                        *origin_cm =
                            plane_origin_from_center_cm(&piece_snapshot, center, *axis_x, *axis_y);
                    }

                    ui.horizontal_wrapped(|ui| {
                        ui.spacing_mut().item_spacing.x = 4.0;
                        if ui
                            .small_button("XY")
                            .on_hover_text("Align flat in XY plane (normal +Z)")
                            .clicked()
                        {
                            *axis_x = [1.0, 0.0, 0.0];
                            *axis_y = [0.0, 1.0, 0.0];
                            *origin_cm = plane_origin_from_center_cm(
                                &piece_snapshot,
                                center,
                                *axis_x,
                                *axis_y,
                            );
                            dt.changed = true;
                            dt.instant_commit = true;
                        }
                        if ui
                            .small_button("XZ")
                            .on_hover_text("Align horizontal in XZ plane (normal +Y)")
                            .clicked()
                        {
                            *axis_x = [1.0, 0.0, 0.0];
                            *axis_y = [0.0, 0.0, -1.0];
                            *origin_cm = plane_origin_from_center_cm(
                                &piece_snapshot,
                                center,
                                *axis_x,
                                *axis_y,
                            );
                            dt.changed = true;
                            dt.instant_commit = true;
                        }
                        if ui
                            .small_button("YZ")
                            .on_hover_text("Align side in YZ plane (normal +X)")
                            .clicked()
                        {
                            *axis_x = [0.0, 0.0, -1.0];
                            *axis_y = [0.0, 1.0, 0.0];
                            *origin_cm = plane_origin_from_center_cm(
                                &piece_snapshot,
                                center,
                                *axis_x,
                                *axis_y,
                            );
                            dt.changed = true;
                            dt.instant_commit = true;
                        }
                        if ui.checkbox(flip_normal, "Flip Normal").changed() {
                            dt.changed = true;
                            dt.instant_commit = true;
                        }
                    });
                }
                Init3DHint::Cylinder {
                    radius_cm,
                    origin_cm,
                    angle_offset_rad,
                    y_sign,
                    normal_outward,
                } => {
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Origin:").small());
                        for (lbl, val) in ["X", "Y", "Z"].into_iter().zip(origin_cm.iter_mut()) {
                            ui.label(RichText::new(lbl).small().monospace());
                            let r = ui.add(
                                egui::DragValue::new(val)
                                    .speed(0.25)
                                    .fixed_decimals(1)
                                    .suffix(" cm"),
                            );
                            dt.record(&r);
                        }
                    });
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Radius:").small());
                        let rr = ui.add(
                            egui::DragValue::new(radius_cm)
                                .range(0.5..=200.0)
                                .speed(0.1)
                                .fixed_decimals(2)
                                .suffix(" cm"),
                        );
                        dt.record(&rr);
                        if ui
                            .small_button("Fit W")
                            .on_hover_text("Set radius = piece width / (2π)")
                            .clicked()
                        {
                            let b = get_piece_bounds(&piece_snapshot);
                            *radius_cm = (b.width / (2.0 * PI)).max(0.5);
                            dt.changed = true;
                            dt.instant_commit = true;
                        }
                    });
                    let mut ang_deg = angle_offset_rad.to_degrees();
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Angle:").small());
                        let ra = ui.add(
                            egui::DragValue::new(&mut ang_deg)
                                .range(-360.0..=360.0)
                                .speed(0.5)
                                .fixed_decimals(1)
                                .suffix("°"),
                        );
                        if dt.record(&ra) {
                            *angle_offset_rad = ang_deg.to_radians();
                        }
                    });
                    ui.horizontal(|ui| {
                        let sign_lbl = if *y_sign >= 0 { "+Y Up" } else { "-Y Down" };
                        if ui.small_button(sign_lbl).clicked() {
                            *y_sign = if *y_sign >= 0 { -1 } else { 1 };
                            dt.changed = true;
                            dt.instant_commit = true;
                        }
                        if ui.checkbox(normal_outward, "Normal Outward").changed() {
                            dt.changed = true;
                            dt.instant_commit = true;
                        }
                    });
                }
                Init3DHint::CylinderX {
                    radius_cm,
                    origin_cm,
                    angle_offset_rad,
                    x_sign,
                    normal_outward,
                    ..
                } => {
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Origin:").small());
                        for (lbl, val) in ["X", "Y", "Z"].into_iter().zip(origin_cm.iter_mut()) {
                            ui.label(RichText::new(lbl).small().monospace());
                            let r = ui.add(
                                egui::DragValue::new(val)
                                    .speed(0.25)
                                    .fixed_decimals(1)
                                    .suffix(" cm"),
                            );
                            dt.record(&r);
                        }
                    });
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Radius:").small());
                        let rr = ui.add(
                            egui::DragValue::new(radius_cm)
                                .range(0.5..=200.0)
                                .speed(0.1)
                                .fixed_decimals(2)
                                .suffix(" cm"),
                        );
                        dt.record(&rr);
                        if ui
                            .small_button("Fit W")
                            .on_hover_text("Set radius = piece width / (2π)")
                            .clicked()
                        {
                            let b = get_piece_bounds(&piece_snapshot);
                            *radius_cm = (b.width / (2.0 * PI)).max(0.5);
                            dt.changed = true;
                            dt.instant_commit = true;
                        }
                    });
                    let mut ang_deg = angle_offset_rad.to_degrees();
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Angle:").small());
                        let ra = ui.add(
                            egui::DragValue::new(&mut ang_deg)
                                .range(-360.0..=360.0)
                                .speed(0.5)
                                .fixed_decimals(1)
                                .suffix("°"),
                        );
                        if dt.record(&ra) {
                            *angle_offset_rad = ang_deg.to_radians();
                        }
                    });
                    ui.horizontal(|ui| {
                        let sign_lbl = if *x_sign >= 0 { "+X Right" } else { "-X Left" };
                        if ui.small_button(sign_lbl).clicked() {
                            *x_sign = if *x_sign >= 0 { -1 } else { 1 };
                            dt.changed = true;
                            dt.instant_commit = true;
                        }
                        if ui.checkbox(normal_outward, "Normal Outward").changed() {
                            dt.changed = true;
                            dt.instant_commit = true;
                        }
                    });
                }
                Init3DHint::LensCurved {
                    origin_cm,
                    radius_cm,
                    center_angle_rad,
                    angular_span_rad,
                    radial_offset_cm,
                    axis_x,
                    rot_euler_deg,
                } => {
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Origin:").small());
                        for (lbl, val) in ["X", "Y", "Z"].into_iter().zip(origin_cm.iter_mut()) {
                            ui.label(RichText::new(lbl).small().monospace());
                            let r = ui.add(
                                egui::DragValue::new(val)
                                    .speed(0.25)
                                    .fixed_decimals(1)
                                    .suffix(" cm"),
                            );
                            dt.record(&r);
                        }
                    });
                    let mut euler = *rot_euler_deg;
                    let mut rot_changed = false;
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Rot:").small());
                        for (lbl, val) in ["X", "Y", "Z"].into_iter().zip(euler.iter_mut()) {
                            ui.label(RichText::new(lbl).small().monospace());
                            let r = ui.add(
                                egui::DragValue::new(val)
                                    .range(-180.0..=180.0)
                                    .speed(0.5)
                                    .fixed_decimals(1)
                                    .suffix("°"),
                            );
                            if dt.record(&r) {
                                rot_changed = true;
                            }
                        }
                    });
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Radius:").small());
                        let rr = ui.add(
                            egui::DragValue::new(radius_cm)
                                .range(0.5..=200.0)
                                .speed(0.1)
                                .fixed_decimals(1)
                                .suffix(" cm"),
                        );
                        dt.record(&rr);
                        ui.label(RichText::new("Offset:").small());
                        let ro = ui.add(
                            egui::DragValue::new(radial_offset_cm)
                                .range(-50.0..=50.0)
                                .speed(0.1)
                                .fixed_decimals(1)
                                .suffix(" cm"),
                        );
                        dt.record(&ro);
                    });
                    let mut c_deg = center_angle_rad.to_degrees();
                    let mut s_deg = angular_span_rad.to_degrees();
                    ui.horizontal(|ui| {
                        ui.label(RichText::new("Center:").small());
                        let rc = ui.add(
                            egui::DragValue::new(&mut c_deg)
                                .range(-360.0..=360.0)
                                .speed(0.5)
                                .fixed_decimals(1)
                                .suffix("°"),
                        );
                        if dt.record(&rc) {
                            *center_angle_rad = c_deg.to_radians();
                        }
                        ui.label(RichText::new("Span:").small());
                        let rs = ui.add(
                            egui::DragValue::new(&mut s_deg)
                                .range(10.0..=360.0)
                                .speed(0.5)
                                .fixed_decimals(1)
                                .suffix("°"),
                        );
                        if dt.record(&rs) {
                            *angular_span_rad = s_deg.to_radians();
                        }
                    });
                    let mut reset_rot = false;
                    ui.horizontal(|ui| {
                        let ax_lbl = if *axis_x {
                            "Axis: X (Horizontal)"
                        } else {
                            "Axis: Y (Vertical)"
                        };
                        if ui
                            .small_button(ax_lbl)
                            .on_hover_text(
                                "Toggle lens wrap axis between vertical Y and horizontal X",
                            )
                            .clicked()
                        {
                            *axis_x = !*axis_x;
                            dt.changed = true;
                            dt.instant_commit = true;
                        }
                        let has_rot = rot_euler_deg.iter().any(|v| v.abs() > 1e-4);
                        if has_rot
                            && ui
                                .small_button("Reset Rot")
                                .on_hover_text("Reset 3D Euler rotation back to 0° in place")
                                .clicked()
                        {
                            euler = [0.0, 0.0, 0.0];
                            reset_rot = true;
                            dt.changed = true;
                            dt.instant_commit = true;
                        }
                    });
                    if rot_changed || reset_rot {
                        lens_new_euler = Some(euler);
                    }
                }
            }
            if let Some(euler) = lens_new_euler {
                set_lens_rotation_in_place(&piece_snapshot, &mut hint, euler);
            }

            if dt.started || (dt.changed && dt.dragged && state.pending_pose_snapshot.is_none()) {
                state.pending_pose_snapshot = Some(project.clone());
            }
            if dt.changed {
                project.pieces[idx].init3d = Some(hint);
                out.project_changed = true;
                out.rebuild_mesh = true;
                out.pause_sim = true;
                if dt.instant_commit || !dt.dragged {
                    out.commit_history = true;
                    state.pending_pose_snapshot = None;
                }
            }
            if dt.stopped
                && let Some(snap) = state.pending_pose_snapshot.take()
            {
                out.history_snapshot = Some(snap);
                out.commit_history = true;
            }

            ui.horizontal(|ui| {
                if ui
                    .small_button("Reset to Auto")
                    .on_hover_text("Clear explicit 3D hint and let seams auto-align this piece")
                    .clicked()
                {
                    project.pieces[idx].init3d = None;
                    state.pending_pose_snapshot = None;
                    out.project_changed = true;
                    out.commit_history = true;
                    out.rebuild_mesh = true;
                    out.pause_sim = true;
                    out.set_status(StatusMsg::info(format!(
                        "Reset '{}' to automatic 3D placement.",
                        project.pieces[idx].name
                    )));
                }
            });
            ui.label(
                RichText::new("Tip: Toggle 'Pose 3D' in the 3D viewport to drag/rotate directly.")
                    .small()
                    .color(pal.text_muted),
            );
        });
}
