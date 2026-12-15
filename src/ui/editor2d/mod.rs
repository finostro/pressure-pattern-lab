pub mod actions;
pub mod canvas;
pub mod hit_test;
pub mod paint;
pub mod snap;
pub mod toolbar;
pub mod tools;
pub mod vertex;

use std::collections::HashMap;

use eframe::egui::{self, Color32, Pos2, Rect, Vec2 as EguiVec2};

use crate::model::geometry::{
    PieceBounds, PieceCutOutline, compute_piece_cut_outline, get_boundary_sides, get_piece_bounds,
    get_piece_default_allowance_cm,
};
use crate::model::patch::PatchSpec;
use crate::model::types::{
    BoundarySide, InflatableProject, PatternPiece, SeamConstruction, SeamFoldHint, SeamMember,
    SeamMemberKind, SeamSymmetryMode, Vec2,
};
use crate::sim::{SimFieldSnapshot, SimMesh};
use crate::ui::colormap::{ColormapKind, parse_hex_color32};
use crate::ui::editor2d::actions::{
    commit_pending_seam, delete_handle, delete_selected_pieces, finish_internal_line,
};
use crate::ui::editor2d::canvas::{
    CanvasCtx, ZOOM_MAX, ZOOM_MIN, paint_grid, screen_to_world, world_to_screen,
};
use crate::ui::editor2d::hit_test::{FrameHits, compute_frame_hits};
use crate::ui::editor2d::paint::paint_scene;
use crate::ui::editor2d::snap::{SnapGuide, paint_snap_guides};
use crate::ui::editor2d::toolbar::{
    apply_pending_shape_add, render_floating_hint_bar, render_toolbar,
};
use crate::ui::editor2d::tools::{handle_pointer_interactions, update_cursor};
use crate::ui::editor2d::vertex::{
    VertexRef, delete_selected_vertices, prune_vertex_selection, translate_selected_vertices,
};
use crate::ui::outcome::{EditCtx, Selection, UiOutcome};
use crate::ui::status::StatusMsg;
use crate::ui::theme;
use crate::ui::viewport3d::ColorMode3D;

/// Live 3D simulation field projected onto the 2D flat pattern pieces.
pub struct PatternStressOverlay<'a> {
    pub mesh: &'a SimMesh,
    pub snapshot: &'a SimFieldSnapshot,
    pub color_mode: ColorMode3D,
    pub colormap: ColormapKind,
    pub high_strain_pct: f64,
    pub cloth_break_n_per_cm: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EditorTool {
    Select,
    Vertex,
    SplitEdge,
    AddCurvePoint,
    DrawInternalLine,
    Sew,
    MountWeight,
    ReinforcementPatch,
}

#[derive(Debug, Clone)]
pub(crate) enum DragAction {
    Pan,
    BoxSelect {
        start_screen: Pos2,
        current_screen: Pos2,
    },
    BoxSelectVertices {
        start_screen: Pos2,
        current_screen: Pos2,
        additive: bool,
        subtractive: bool,
    },
    MoveVertexGroup {
        anchor: VertexRef,
        anchor_orig_world: Vec2,
        start_world: Vec2,
        orig_pieces: HashMap<String, PatternPiece>,
    },
    ScaleVertexGroup {
        corner: usize,
        centroid_world: Vec2,
        orig_half_w: f64,
        orig_half_h: f64,
        orig_pieces: HashMap<String, PatternPiece>,
    },
    RotateVertexGroup {
        centroid_world: Vec2,
        start_angle_rad: f64,
        orig_pieces: HashMap<String, PatternPiece>,
    },
    MovePieces {
        anchor_piece_id: String,
        start_world: Vec2,
        orig_offsets: Vec<(String, Vec2)>,
    },
    MoveVertex {
        piece_id: String,
        vertex_idx: usize,
        orig_piece: PatternPiece,
    },
    MoveHoleVertex {
        piece_id: String,
        hole_id: String,
        vertex_idx: usize,
        orig_piece: PatternPiece,
    },
    MoveHole {
        piece_id: String,
        hole_id: String,
        start_world: Vec2,
        orig_piece: PatternPiece,
    },
    MoveInternalPoint {
        piece_id: String,
        line_id: String,
        pt_idx: usize,
        orig_piece: PatternPiece,
    },
    MoveInternalLine {
        piece_id: String,
        line_id: String,
        start_world: Vec2,
        orig_piece: PatternPiece,
    },
    ResizePiece {
        piece_id: String,
        corner: usize,
        orig_piece: PatternPiece,
        orig_bounds: PieceBounds,
    },
    MoveWeight {
        weight_id: String,
        orig_piece: PatternPiece,
    },
}

/// Revision-keyed cache for derived 2D pattern geometry (C2).
#[derive(Default)]
pub struct Editor2DCache {
    pub cached_revision: u64,
    pub cached_hl_seam: Option<String>,
    pub cached_show_allow: bool,
    pub boundary_sides: HashMap<String, Vec<BoundarySide>>,
    pub cut_outlines: HashMap<String, PieceCutOutline>,
    pub side_seam_color: HashMap<(String, usize), Color32>,
    pub side_seam_construction: HashMap<(String, usize), SeamConstruction>,
    pub side_seam_symmetry: HashMap<(String, usize), SeamSymmetryMode>,
    pub internal_seam_color: HashMap<(String, String, usize), Color32>,
    pub internal_seam_symmetry: HashMap<(String, String, usize), SeamSymmetryMode>,
    pub hl_boundary: HashMap<(String, usize), bool>,
    pub hl_internal: HashMap<(String, String, usize), bool>,
}

impl Editor2DCache {
    pub fn ensure_up_to_date(
        &mut self,
        project: &InflatableProject,
        revision: u64,
        highlighted_seam_id: Option<&str>,
    ) {
        let rev_changed = self.cached_revision != revision
            || self.cached_show_allow != project.show_seam_allowance
            || self.boundary_sides.len() != project.pieces.len();
        let hl_changed = self.cached_hl_seam.as_deref() != highlighted_seam_id;

        if rev_changed {
            self.boundary_sides.clear();
            self.cut_outlines.clear();
            for p in &project.pieces {
                self.boundary_sides
                    .insert(p.id.clone(), get_boundary_sides(p));
                if project.show_seam_allowance {
                    self.cut_outlines
                        .insert(p.id.clone(), compute_piece_cut_outline(p, project));
                }
            }
            self.cached_revision = revision;
            self.cached_show_allow = project.show_seam_allowance;
        }

        if rev_changed || hl_changed {
            self.side_seam_color.clear();
            self.side_seam_construction.clear();
            self.side_seam_symmetry.clear();
            self.internal_seam_color.clear();
            self.internal_seam_symmetry.clear();
            self.hl_boundary.clear();
            self.hl_internal.clear();
            for seam in &project.seams {
                let col = parse_hex_color32(&seam.color, 235);
                let resolved_constr =
                    crate::model::fabrication::resolve_seam_construction(project, seam);
                let is_hl = highlighted_seam_id == Some(seam.id.as_str());
                for m in &seam.members {
                    match m.kind {
                        SeamMemberKind::Boundary => {
                            let key = (m.piece_id.clone(), m.side_index.unwrap_or(0));
                            self.side_seam_color.insert(key.clone(), col);
                            self.side_seam_construction
                                .insert(key.clone(), resolved_constr);
                            if !seam.symmetry.is_off() {
                                self.side_seam_symmetry.insert(key.clone(), seam.symmetry);
                            }
                            if is_hl {
                                self.hl_boundary.insert(key, m.reverse);
                            }
                        }
                        SeamMemberKind::Internal => {
                            if let Some(lid) = &m.internal_line_id {
                                let key =
                                    (m.piece_id.clone(), lid.clone(), m.side_index.unwrap_or(0));
                                self.internal_seam_color.insert(key.clone(), col);
                                if !seam.symmetry.is_off() {
                                    self.internal_seam_symmetry
                                        .insert(key.clone(), seam.symmetry);
                                }
                                if is_hl {
                                    self.hl_internal.insert(key, m.reverse);
                                }
                            }
                        }
                    }
                }
            }
            self.cached_hl_seam = highlighted_seam_id.map(|s| s.to_string());
        }
    }
}

pub struct PatternEditorState {
    pub tool: EditorTool,
    pub pan: EguiVec2,
    pub zoom: f32, // pixels per cm
    pub snap_to_center: bool,
    pub snap_to_vertices: bool,
    pub show_stitch_links: bool,
    pub show_stress_overlay: bool,
    pub pending_sew_members: Vec<SeamMember>,
    pub pending_sew_fold_hint: SeamFoldHint,
    pub patch_spec: PatchSpec,
    pub drawing_internal_piece_id: Option<String>,
    pub drawing_internal_points: Vec<Vec2>,
    pub selected_vertices: Vec<VertexRef>,
    pub vertex_nudge_dx: f64,
    pub vertex_nudge_dy: f64,
    pub vertex_scale_pct: f64,
    pub vertex_rot_deg: f64,
    pub(crate) drag: Option<DragAction>,
    pub(crate) pre_drag_project: Option<InflatableProject>,
    pub(crate) pre_toolbar_snapshot: Option<InflatableProject>,
    pub live_resize_label: Option<String>,
    pub fitted_once: bool,
    pub(crate) context_menu_pos: Option<Pos2>,
    pub(crate) context_menu_hits: FrameHits,
    pub cache: Editor2DCache,
}

impl Default for PatternEditorState {
    fn default() -> Self {
        Self {
            tool: EditorTool::Select,
            pan: EguiVec2::new(60.0, 260.0),
            zoom: 3.2,
            snap_to_center: true,
            snap_to_vertices: true,
            show_stitch_links: true,
            show_stress_overlay: false,
            pending_sew_members: Vec::new(),
            pending_sew_fold_hint: SeamFoldHint::Auto,
            patch_spec: PatchSpec::default(),
            drawing_internal_piece_id: None,
            drawing_internal_points: Vec::new(),
            selected_vertices: Vec::new(),
            vertex_nudge_dx: 0.0,
            vertex_nudge_dy: 0.0,
            vertex_scale_pct: 100.0,
            vertex_rot_deg: 0.0,
            drag: None,
            pre_drag_project: None,
            pre_toolbar_snapshot: None,
            live_resize_label: None,
            fitted_once: false,
            context_menu_pos: None,
            context_menu_hits: FrameHits::default(),
            cache: Editor2DCache::default(),
        }
    }
}

impl PatternEditorState {
    /// Two-stage Esc step 1 (E6): cancel any pending queue, half-drawn line, or active drag.
    /// Returns true if something was cancelled (stay in current tool).
    pub fn cancel_pending(&mut self, project: &mut InflatableProject) -> bool {
        let mut cancelled = false;
        if let Some(pre) = self.pre_drag_project.take()
            && self.drag.is_some()
        {
            *project = pre;
            self.drag = None;
            self.live_resize_label = None;
            cancelled = true;
        } else if self.drag.is_some() {
            self.drag = None;
            self.live_resize_label = None;
            cancelled = true;
        }
        if !self.pending_sew_members.is_empty() {
            self.pending_sew_members.clear();
            cancelled = true;
        }
        if !self.drawing_internal_points.is_empty() || self.drawing_internal_piece_id.is_some() {
            self.drawing_internal_points.clear();
            self.drawing_internal_piece_id = None;
            cancelled = true;
        }
        if !cancelled && !self.selected_vertices.is_empty() {
            self.selected_vertices.clear();
            cancelled = true;
        }
        cancelled
    }

    /// Two-stage Esc step 2 (E6): return to Select tool.
    pub fn reset_tool(&mut self) {
        self.tool = EditorTool::Select;
    }

    pub fn cancel_active_operations(&mut self) {
        self.pending_sew_members.clear();
        self.drawing_internal_piece_id = None;
        self.drawing_internal_points.clear();
        self.selected_vertices.clear();
        self.drag = None;
        self.pre_drag_project = None;
        self.live_resize_label = None;
        self.tool = EditorTool::Select;
    }

    pub fn fit_project(&mut self, project: &InflatableProject, rect: Rect) {
        let mut min_x = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        for p in &project.pieces {
            let b = get_piece_bounds(p);
            let allow = if project.show_seam_allowance {
                get_piece_default_allowance_cm(project, p)
            } else {
                0.0
            };
            min_x = min_x.min(p.offset_x + b.min_x - allow);
            max_x = max_x.max(p.offset_x + b.max_x + allow);
            min_y = min_y.min(p.offset_y + b.min_y - allow);
            max_y = max_y.max(p.offset_y + b.max_y + allow);
        }
        self.fit_bounds(min_x, max_x, min_y, max_y, rect);
        self.fitted_once = true;
    }

    pub fn fit_piece(&mut self, project: &InflatableProject, piece_id: &str, rect: Rect) {
        if let Some(p) = project.pieces.iter().find(|p| p.id == piece_id) {
            let b = get_piece_bounds(p);
            let allow = if project.show_seam_allowance {
                get_piece_default_allowance_cm(project, p)
            } else {
                0.0
            };
            self.fit_bounds(
                p.offset_x + b.min_x - allow,
                p.offset_x + b.max_x + allow,
                p.offset_y + b.min_y - allow,
                p.offset_y + b.max_y + allow,
                rect,
            );
        }
    }

    fn fit_bounds(&mut self, min_x: f64, max_x: f64, min_y: f64, max_y: f64, rect: Rect) {
        if !min_x.is_finite() {
            self.pan = EguiVec2::new(rect.width() * 0.5, rect.height() * 0.5);
            self.zoom = 3.2;
            return;
        }
        let w = (max_x - min_x).max(10.0) as f32;
        let h = (max_y - min_y).max(10.0) as f32;
        let pad = 42.0;
        let zx = (rect.width() - pad * 2.0).max(40.0) / w;
        let zy = (rect.height() - pad * 2.0).max(40.0) / h;
        // Unified zoom limits across scroll and fit (E8)
        self.zoom = zx.min(zy).clamp(ZOOM_MIN, ZOOM_MAX);
        let cx = ((min_x + max_x) * 0.5) as f32;
        let cy = ((min_y + max_y) * 0.5) as f32;
        self.pan = EguiVec2::new(
            rect.width() * 0.5 - cx * self.zoom,
            rect.height() * 0.5 + cy * self.zoom,
        );
    }
}

/// Clean orchestrator for the 2D Pattern CAD Editor (E0, < 160 lines).
#[allow(clippy::too_many_arguments)]
pub fn render_pattern_editor_2d(
    ui: &mut egui::Ui,
    project: &mut InflatableProject,
    revision: u64,
    selection: &mut Selection,
    highlighted_seam_id: Option<&str>,
    state: &mut PatternEditorState,
    canvas_focused: bool,
    stress_overlay: Option<PatternStressOverlay<'_>>,
) -> UiOutcome {
    let mut out = UiOutcome::default();
    let mut edit_ctx = EditCtx::default();

    // 1. Top tool strip & settings rows (fixed layout height regardless of active tool — B4!)
    let pending_shape = render_toolbar(ui, project, selection, state, &mut edit_ctx, &mut out);

    let rect = ui.available_rect_before_wrap();
    apply_pending_shape_add(
        pending_shape,
        state,
        project,
        selection,
        rect,
        &mut edit_ctx,
        &mut out,
    );

    if !state.fitted_once && rect.width() > 20.0 && rect.height() > 20.0 {
        state.fit_project(project, rect);
    }

    // 2. Ensure revision-keyed geometry cache is fresh (C2) & prune stale vertex selections
    prune_vertex_selection(&mut state.selected_vertices, project);
    state
        .cache
        .ensure_up_to_date(project, revision, highlighted_seam_id);

    let response = ui.allocate_rect(rect, egui::Sense::click_and_drag());
    let painter = ui.painter_at(rect);
    let pal = theme::palette(ui);

    // 3. Zoom (scroll + trackpad pinch) & horizontal-scroll pan (E8)
    let hover_pos = if response.hovered() {
        ui.input(|i| i.pointer.hover_pos())
    } else {
        None
    };
    if response.hovered() {
        let (scroll_x, scroll_y, pinch) = ui.input(|i| {
            (
                i.smooth_scroll_delta.x,
                i.smooth_scroll_delta.y,
                i.zoom_delta(),
            )
        });
        if scroll_x.abs() > 0.1 {
            state.pan.x += scroll_x;
        }
        let zoom_factor = if (pinch - 1.0).abs() > 1e-4 {
            pinch
        } else if scroll_y.abs() > 0.1 {
            1.0 + scroll_y * 0.0018
        } else {
            1.0
        };
        if (zoom_factor - 1.0).abs() > 1e-4
            && let Some(pointer) = hover_pos
        {
            let before = screen_to_world(rect, state.pan, state.zoom, pointer);
            state.zoom = (state.zoom * zoom_factor).clamp(ZOOM_MIN, ZOOM_MAX);
            let after = world_to_screen(rect, state.pan, state.zoom, before.x, before.y);
            state.pan += pointer - after;
        }
    }

    // 4. Single-pass per-frame hit testing (C2)
    let hits = compute_frame_hits(
        project,
        &state.cache.boundary_sides,
        selection,
        rect,
        state.pan,
        state.zoom,
        hover_pos,
    );

    // 5. Canvas keyboard actions (Enter, F, Home/Ctrl+0, Delete hovered vertex or selected piece — E6 + B2!)
    if !ui.ctx().egui_wants_keyboard_input() && (response.hovered() || canvas_focused) {
        if state.tool == EditorTool::DrawInternalLine
            && state.drawing_internal_points.len() >= 2
            && ui.input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::Enter))
        {
            finish_internal_line(state, project, selection, false, &mut edit_ctx, &mut out);
        } else if state.tool == EditorTool::Sew && !state.pending_sew_members.is_empty() {
            if state.pending_sew_members.len() >= 2
                && ui.input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::Enter))
            {
                commit_pending_seam(state, project, &mut edit_ctx, &mut out);
            } else if ui.input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::F))
                && let Some(last) = state.pending_sew_members.last_mut()
            {
                last.reverse = !last.reverse;
                out.set_status(StatusMsg::info(
                    "Flipped stitch direction of last queued edge.",
                ));
            }
        } else if state.tool == EditorTool::ReinforcementPatch {
            let rot_step = if ui.input_mut(|i| i.consume_key(egui::Modifiers::SHIFT, egui::Key::R))
            {
                Some(45.0)
            } else if ui.input_mut(|i| i.consume_key(egui::Modifiers::NONE, egui::Key::R)) {
                Some(15.0)
            } else {
                None
            };
            if let Some(step) = rot_step {
                let mut ang = (state.patch_spec.angle_deg + step) % 360.0;
                if ang > 180.0 {
                    ang -= 360.0;
                }
                state.patch_spec.angle_deg = ang;
                out.set_status(StatusMsg::info(format!("Patch rotation: {ang:.0}°")));
            }
        }
        if ui.input_mut(|i| {
            i.consume_key(egui::Modifiers::NONE, egui::Key::Home)
                || i.consume_shortcut(&egui::KeyboardShortcut::new(
                    egui::Modifiers::COMMAND,
                    egui::Key::Num0,
                ))
        }) {
            state.fit_project(project, rect);
        }
        if ui.input_mut(|i| {
            i.consume_key(egui::Modifiers::NONE, egui::Key::Delete)
                || i.consume_key(egui::Modifiers::NONE, egui::Key::Backspace)
        }) {
            if state.tool == EditorTool::Vertex && !state.selected_vertices.is_empty() {
                edit_ctx.begin_edit(project);
                let (del, skip) = delete_selected_vertices(project, &mut state.selected_vertices);
                if del > 0 {
                    out.project_changed = true;
                    out.commit_history = true;
                    out.rebuild_mesh = true;
                    let msg = if skip > 0 {
                        format!(
                            "Deleted {del} vertices ({skip} kept to preserve minimum piece/line topology)."
                        )
                    } else {
                        format!("Deleted {del} vertices — Ctrl+Z to undo.")
                    };
                    out.set_status(StatusMsg::info(msg));
                } else if skip > 0 {
                    out.set_status(StatusMsg::warn(
                        "Cannot delete selected vertices (minimum vertex/anchor count reached).",
                    ));
                }
            } else if let Some(h) = &hits.handle
                && delete_handle(project, h, &mut edit_ctx, &mut out)
            {
                // Deleted hovered vertex/point/weight
            } else {
                delete_selected_pieces(project, selection, &mut edit_ctx, &mut out);
            }
        }
        // Arrow-key nudge for selected vertices in Vertex Mode
        if state.tool == EditorTool::Vertex && !state.selected_vertices.is_empty() {
            let fine = ui.input(|i| i.modifiers.shift);
            let step = if fine {
                0.1
            } else if project.snap_to_grid && project.grid_size_cm > 0.0 {
                project.grid_size_cm
            } else {
                0.5
            };
            let mut nudge = (0.0_f64, 0.0_f64);
            let mods = if fine {
                egui::Modifiers::SHIFT
            } else {
                egui::Modifiers::NONE
            };
            if ui.input_mut(|i| i.consume_key(mods, egui::Key::ArrowLeft)) {
                nudge.0 -= step;
            }
            if ui.input_mut(|i| i.consume_key(mods, egui::Key::ArrowRight)) {
                nudge.0 += step;
            }
            if ui.input_mut(|i| i.consume_key(mods, egui::Key::ArrowUp)) {
                nudge.1 += step;
            }
            if ui.input_mut(|i| i.consume_key(mods, egui::Key::ArrowDown)) {
                nudge.1 -= step;
            }
            if nudge.0.abs() > 0.0 || nudge.1.abs() > 0.0 {
                edit_ctx.begin_edit(project);
                translate_selected_vertices(project, &state.selected_vertices, nudge.0, nudge.1);
                out.project_changed = true;
                out.commit_history = true;
                out.rebuild_mesh = true;
                out.set_status(StatusMsg::info(format!(
                    "Nudged {} vertices ({:+.2}, {:+.2}) cm.",
                    state.selected_vertices.len(),
                    nudge.0,
                    nudge.1
                )));
            }
        }
    }

    // 6. Floating contextual hint overlay (B4 — zero canvas layout shift!)
    let hint_hud_rect =
        render_floating_hint_bar(ui, rect, project, selection, state, &mut edit_ctx, &mut out);

    // 7. Pointer interactions (drag, click, context menu) & cursor updates
    let mut active_guides: Vec<SnapGuide> = Vec::new();
    let cache_snapshot = std::mem::take(&mut state.cache);
    handle_pointer_interactions(
        ui,
        &response,
        rect,
        hint_hud_rect,
        project,
        &cache_snapshot,
        selection,
        state,
        &hits,
        &mut active_guides,
        &mut edit_ctx,
        &mut out,
    );
    state.cache = cache_snapshot;
    if out.project_changed {
        state
            .cache
            .ensure_up_to_date(project, revision.wrapping_add(1), highlighted_seam_id);
    }

    update_cursor(ui, &response, rect, project, state, &hits);

    // 8. Paint grid, pieces, seams, previews, guides, and HUD pills
    let shift_down = ui.input(|i| i.modifiers.shift);
    let effective_snap = project.snap_to_grid && !shift_down && project.grid_size_cm > 0.0;
    let cctx = CanvasCtx {
        rect,
        pan: state.pan,
        zoom: state.zoom,
        painter: &painter,
        palette: pal,
    };
    let step_cm = paint_grid(&cctx, effective_snap, project.grid_size_cm);
    let box_rect = match &state.drag {
        Some(DragAction::BoxSelect {
            start_screen,
            current_screen,
        })
        | Some(DragAction::BoxSelectVertices {
            start_screen,
            current_screen,
            ..
        }) => Some(Rect::from_two_pos(*start_screen, *current_screen)),
        _ => None,
    };
    paint_scene(
        ui,
        &cctx,
        project,
        &state.cache,
        selection,
        highlighted_seam_id,
        state,
        &hits,
        hover_pos,
        step_cm,
        shift_down,
        &mut active_guides,
        box_rect,
        hint_hud_rect.max.y,
        stress_overlay.as_ref(),
    );
    paint_snap_guides(&cctx, &active_guides);

    if out.commit_history && out.history_snapshot.is_none() {
        out.history_snapshot = edit_ctx.take_snapshot();
    }
    out
}
