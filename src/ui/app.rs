use std::collections::HashSet;
use std::path::{Path, PathBuf};

use eframe::egui::{self, KeyboardShortcut, Modifiers, RichText};

use crate::model::plotter::save_plotter_file;
use crate::model::presets::*;
use crate::model::storage::{load_project_file, save_project_file};
use crate::model::types::InflatableProject;
use crate::model::validation::{
    IssueSeverity, IssueTarget, ValidationIssue, delete_pieces, validate_project,
};
use crate::sim::{
    GpuContext, GpuInflatableSolver, InflatableSolver, RenderVisualParams, SimFieldSnapshot,
    SimMesh, SimTelemetry, SolverMethod, ValveAction,
};
use crate::ui::editor2d::{
    EditorTool, PatternEditorState, PatternStressOverlay, render_pattern_editor_2d,
};
use crate::ui::icons::{self, IconKind};
use crate::ui::inspector::{
    InspectorState, render_pattern_inspector_panel, render_sim_inspector_panel,
};
use crate::ui::outcome::{Selection, UiOutcome};
use crate::ui::prefs::{SimQuality, UiPrefs, Workspace};
use crate::ui::status::{StatusLog, StatusMsg};
use crate::ui::theme;
use crate::ui::viewport3d::{
    OrbitCamera, Viewport3DCache, ViewportSolverRef, WgpuViewportResources, render_viewport_3d,
};

const MAX_HISTORY: usize = 60;

/// Single source of truth for shortcuts (reused by Help window and status bar — B9 + L1).
pub const SHORTCUTS: &[(&str, &str)] = &[
    ("Ctrl+N", "New blank project"),
    ("Ctrl+O", "Open project (*.json)"),
    ("Ctrl+S / Ctrl+Shift+S", "Save / Save As"),
    ("Ctrl+Z / Ctrl+Shift+Z", "Undo / Redo"),
    (
        "Ctrl+1 / 2 / 3",
        "Switch Workspace (Pattern / Simulate / Split)",
    ),
    ("Space", "Play / Pause simulation"),
    (
        "1 – 8 (in 2D view)",
        "Select / Vertex / Split / Curve / Sew Line / Sew / Weight / Patch",
    ),
    (
        "Shift (in 2D view)",
        "Bypass snap · Shift+Click/Drag multi-select",
    ),
    (
        "Ctrl (2D resize / 3D gizmo)",
        "2D Free aspect resize · 3D Gizmo snap (0.5 cm / 15°)",
    ),
    ("F", "2D Sew: Flip edge direction · 3D: Frame selection/all"),
    ("Home / Ctrl+0", "2D: Fit all pieces · 3D: Isometric view"),
    ("O (in 3D view)", "Toggle Perspective / Orthographic"),
    (
        "Q / A (in 3D or Sim)",
        "Hold to Inflate / Vent active chamber",
    ),
    (
        "[ / ] (in 3D or Sim)",
        "Cycle active chamber for keyboard valves",
    ),
    (
        "Delete / Backspace",
        "Delete hovered vertex or selected piece(s)",
    ),
    (
        "Esc",
        "1st press: Cancel pending/drag · 2nd press: Select tool",
    ),
    ("F1", "Toggle Keyboard Shortcuts help"),
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HoveredRegion {
    None,
    Editor2D,
    Viewport3D,
    SimPanel,
    PatternInspector,
}

#[derive(Clone)]
enum PendingAction {
    New,
    OpenDialog,
    OpenPath(PathBuf),
    LoadPreset(fn() -> InflatableProject),
    Quit,
}

/// Pure file path & dirty state helper (unit-tested for B8).
#[derive(Debug, Clone, Default)]
pub struct FileWorkflowState {
    pub current_path: Option<PathBuf>,
    pub is_dirty: bool,
}

impl FileWorkflowState {
    pub fn mark_dirty(&mut self) {
        self.is_dirty = true;
    }

    pub fn on_opened(&mut self, path: PathBuf) {
        self.current_path = Some(path);
        self.is_dirty = false;
    }

    pub fn on_saved(&mut self, path: PathBuf) {
        self.current_path = Some(path);
        self.is_dirty = false;
    }

    pub fn on_new_or_preset(&mut self) {
        self.current_path = None;
        self.is_dirty = false;
    }

    pub fn window_title(&self, project_name: &str) -> String {
        let display = self
            .current_path
            .as_ref()
            .and_then(|p| p.file_name())
            .and_then(|s| s.to_str())
            .filter(|s| !s.is_empty())
            .unwrap_or(if project_name.is_empty() {
                "Untitled"
            } else {
                project_name
            });
        let star = if self.is_dirty { "*" } else { "" };
        format!("{display}{star} — Pressure Pattern Lab")
    }
}

enum ActiveSolver {
    Gpu(Box<GpuInflatableSolver>),
    Cpu(Box<InflatableSolver>),
}

/// Runs a solver/mesh build, turning a panic into an error message so that a pattern the mesher
/// cannot handle never takes the app (and unsaved edits) down with it.
pub(crate) fn catch_build<T>(build: impl FnOnce() -> T) -> Result<T, String> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(build)).map_err(|p| {
        p.downcast_ref::<String>()
            .cloned()
            .or_else(|| p.downcast_ref::<&str>().map(|m| m.to_string()))
            .unwrap_or_else(|| "unknown error".into())
    })
}

/// Same chambers, fabric and settings but nothing to mesh: stands in when a build fails.
pub(crate) fn without_geometry(project: &InflatableProject) -> InflatableProject {
    InflatableProject {
        pieces: Vec::new(),
        seams: Vec::new(),
        weights: Vec::new(),
        ..project.clone()
    }
}

/// GPU is used only when requested and the selected method supports it.
fn build_solver(
    gpu_ctx: &GpuContext,
    project: &InflatableProject,
    use_gpu: bool,
    prefs: &UiPrefs,
) -> ActiveSolver {
    let method = prefs.solver_method;
    let mut solver = if use_gpu && method.supports_gpu() {
        let mut g = GpuInflatableSolver::new(gpu_ctx.clone(), project);
        if method == SolverMethod::Vbd {
            g.set_use_vbd(true);
        }
        ActiveSolver::Gpu(Box::new(g))
    } else {
        let mut c = InflatableSolver::new(project);
        c.set_method(method);
        ActiveSolver::Cpu(Box::new(c))
    };
    if !prefs.sim_quality.stabilization_enabled() {
        solver.set_stabilization_modes(false);
    }
    solver
}

impl ActiveSolver {
    fn is_gpu(&self) -> bool {
        matches!(self, ActiveSolver::Gpu(_))
    }

    fn reset(&mut self) {
        match self {
            ActiveSolver::Gpu(g) => g.reset(),
            ActiveSolver::Cpu(c) => c.reset(),
        }
    }

    fn update_live_parameters(&mut self, project: &InflatableProject) {
        match self {
            ActiveSolver::Gpu(g) => g.update_live_parameters(project),
            ActiveSolver::Cpu(c) => c.update_live_parameters(project),
        }
    }

    fn set_chamber_valve(&mut self, cid: i32, action: ValveAction) {
        match self {
            ActiveSolver::Gpu(g) => g.set_chamber_valve(cid, action),
            ActiveSolver::Cpu(c) => c.set_chamber_valve(cid, action),
        }
    }

    fn set_stabilization_modes(&mut self, enabled: bool) {
        match self {
            ActiveSolver::Gpu(g) => g.set_stabilization_modes(enabled, enabled),
            ActiveSolver::Cpu(c) => c.set_stabilization_modes(enabled, enabled),
        }
    }

    fn get_telemetry(&self) -> SimTelemetry {
        match self {
            ActiveSolver::Gpu(g) => g.get_telemetry(),
            ActiveSolver::Cpu(c) => c.get_telemetry(),
        }
    }

    fn initial_positions(&self) -> &[f64] {
        match self {
            ActiveSolver::Gpu(g) => &g.mesh.init_positions,
            ActiveSolver::Cpu(c) => &c.positions,
        }
    }

    fn mesh(&self) -> &SimMesh {
        match self {
            ActiveSolver::Gpu(g) => &g.mesh,
            ActiveSolver::Cpu(c) => &c.mesh,
        }
    }

    fn capture_field_snapshot(
        &self,
        project: &InflatableProject,
        mesh_gen: u64,
    ) -> SimFieldSnapshot {
        match self {
            ActiveSolver::Gpu(g) => g.capture_field_snapshot(project, mesh_gen),
            ActiveSolver::Cpu(c) => c.capture_field_snapshot(project, mesh_gen),
        }
    }
}

pub struct PressurePatternLabApp {
    project: InflatableProject,
    revision: u64,
    history_past: Vec<InflatableProject>,
    history_future: Vec<InflatableProject>,
    file_state: FileWorkflowState,
    last_window_title: String,
    pending_action: Option<PendingAction>,
    allow_close_now: bool,

    gpu_ctx: GpuContext,
    use_gpu: bool,
    solver: ActiveSolver,
    mesh_gen: u64,

    viewport_cache: Viewport3DCache,
    camera: OrbitCamera,
    editor2d: PatternEditorState,
    inspector: InspectorState,

    selection: Selection,
    highlighted_seam_id: Option<String>,
    hidden_piece_ids: HashSet<String>,
    hidden_chamber_ids: HashSet<i32>,

    prefs: UiPrefs,
    is_running: bool,
    status_log: StatusLog,
    last_step_wall: Option<std::time::Instant>,
    live_rtf: f64,

    // Cached unified field snapshot for 2D stress overlay, 3D hover inspector, p99 scale & seam bars
    field_snapshot: Option<SimFieldSnapshot>,
    last_snapshot_wall: Option<std::time::Instant>,

    // Automatic equilibrium ("Settled") detection & optional auto-pause / auto-wake
    last_settle_sig: Option<[f64; 4]>,
    settled_frames: usize,
    is_settled: bool,
    auto_paused_on_settle: bool,

    // Cached validation issues (recomputed only when revision changes — L9 + C2)
    validation_rev: u64,
    validation_issues: Vec<ValidationIssue>,
    issues_window_open: bool,
    shortcuts_window_open: bool,
    about_window_open: bool,
    last_hovered: HoveredRegion,
}

impl PressurePatternLabApp {
    pub fn new(cc: &eframe::CreationContext<'_>) -> Self {
        let render_state = cc
            .wgpu_render_state
            .as_ref()
            .expect("Pressure Pattern Lab requires a wgpu render context");

        let vp_resources = WgpuViewportResources::new(render_state);
        render_state
            .renderer
            .write()
            .callback_resources
            .insert(vp_resources);

        let gpu_ctx = GpuContext::from_render_state(render_state);
        let use_gpu = gpu_ctx.is_hardware_gpu;
        let prefs = UiPrefs::load();

        theme::apply(&cc.egui_ctx, prefs.theme_dark);

        let project = create_knee_actuator_preset();
        let solver = build_solver(&gpu_ctx, &project, use_gpu, &prefs);

        let mut camera = OrbitCamera::default();
        camera.fit_mesh(solver.initial_positions());

        let editor2d = PatternEditorState {
            snap_to_center: prefs.editor_snap_to_center,
            snap_to_vertices: prefs.editor_snap_to_vertices,
            show_stitch_links: prefs.show_stitch_links,
            show_stress_overlay: prefs.show_2d_stress_overlay,
            ..Default::default()
        };

        let mut selection = Selection::default();
        selection.select_single(project.pieces.first().map(|p| p.id.clone()));

        let mut status_log = StatusLog::default();
        status_log.push(StatusMsg::info(if use_gpu {
            format!(
                "Ready — wgpu {} GPU Compute ({})",
                gpu_ctx.backend_name, gpu_ctx.adapter_name
            )
        } else {
            format!(
                "Ready — wgpu {} Renderer + CPU Rayon XPBD ({})",
                gpu_ctx.backend_name, gpu_ctx.adapter_name
            )
        }));

        let validation_issues = validate_project(&project);

        let p_min = prefs.pressure_slider_min_kpa.clamp(-95.0, 999.0);
        let p_max = prefs.pressure_slider_max_kpa.clamp(p_min + 1.0, 1000.0);
        let inspector = InspectorState {
            pressure_slider_min_kpa: p_min,
            pressure_slider_max_kpa: p_max,
            pressure_slider_log: prefs.pressure_slider_log,
            ..Default::default()
        };

        Self {
            project,
            revision: 1,
            history_past: Vec::new(),
            history_future: Vec::new(),
            file_state: FileWorkflowState::default(),
            last_window_title: String::new(),
            pending_action: None,
            allow_close_now: false,
            gpu_ctx,
            use_gpu,
            solver,
            mesh_gen: 1,
            viewport_cache: Viewport3DCache::default(),
            camera,
            editor2d,
            inspector,
            selection,
            highlighted_seam_id: None,
            hidden_piece_ids: HashSet::new(),
            hidden_chamber_ids: HashSet::new(),
            prefs,
            is_running: true,
            status_log,
            last_step_wall: None,
            live_rtf: 1.0,
            field_snapshot: None,
            last_snapshot_wall: None,
            last_settle_sig: None,
            settled_frames: 0,
            is_settled: false,
            auto_paused_on_settle: false,
            validation_rev: 1,
            validation_issues,
            issues_window_open: false,
            shortcuts_window_open: false,
            about_window_open: false,
            last_hovered: HoveredRegion::None,
        }
    }

    fn sync_prefs_from_state(&mut self) {
        self.prefs.editor_snap_to_center = self.editor2d.snap_to_center;
        self.prefs.editor_snap_to_vertices = self.editor2d.snap_to_vertices;
        self.prefs.show_stitch_links = self.editor2d.show_stitch_links;
        self.prefs.show_2d_stress_overlay = self.editor2d.show_stress_overlay;
        self.prefs.pressure_slider_min_kpa = self.inspector.pressure_slider_min_kpa;
        self.prefs.pressure_slider_max_kpa = self.inspector.pressure_slider_max_kpa;
        self.prefs.pressure_slider_log = self.inspector.pressure_slider_log;
        self.prefs.save();
    }

    fn clear_settle_state(&mut self) {
        self.last_settle_sig = None;
        self.settled_frames = 0;
        self.is_settled = false;
    }

    fn refresh_field_snapshot_if_needed(&mut self, step_count: usize, force: bool) {
        let stale_gen = self
            .field_snapshot
            .as_ref()
            .is_none_or(|s| s.mesh_gen != self.mesh_gen);
        let stale_step = self
            .field_snapshot
            .as_ref()
            .is_none_or(|s| s.step_count != step_count);
        let should_refresh = if force || stale_gen {
            true
        } else if !self.solver.is_gpu() || !self.is_running {
            stale_step
        } else {
            stale_step
                && self
                    .last_snapshot_wall
                    .is_none_or(|t| t.elapsed().as_millis() >= 150)
        };
        if should_refresh {
            self.field_snapshot = Some(
                self.solver
                    .capture_field_snapshot(&self.project, self.mesh_gen),
            );
            self.last_snapshot_wall = Some(std::time::Instant::now());
        }
    }

    fn update_settle_detection(&mut self, telemetry: &SimTelemetry, any_valve_active: bool) {
        if !self.is_running {
            return;
        }
        if telemetry.step_count < 120 || any_valve_active {
            self.clear_settle_state();
            return;
        }
        if !telemetry.step_count.is_multiple_of(3) {
            return;
        }
        let total_vol: f64 = telemetry.volumes.iter().map(|v| v.volume_liters).sum();
        let sig = [
            telemetry.max_cloth_tension_n_per_cm,
            telemetry.max_seam_tension_n_per_cm,
            total_vol,
            telemetry.bend_angle_deg,
        ];
        if let Some(prev) = self.last_settle_sig {
            let max_rel = sig
                .iter()
                .zip(prev.iter())
                .map(|(&a, &b)| (a - b).abs() / a.abs().max(b.abs()).max(1e-3))
                .fold(0.0_f64, f64::max);
            if max_rel < 2e-4 {
                self.settled_frames += 3;
            } else {
                self.settled_frames = 0;
                self.is_settled = false;
            }
        }
        self.last_settle_sig = Some(sig);
        if self.settled_frames >= 36 {
            self.is_settled = true;
            if self.prefs.auto_pause_on_settle {
                self.is_running = false;
                self.auto_paused_on_settle = true;
                self.refresh_field_snapshot_if_needed(telemetry.step_count, true);
            }
        }
    }

    fn visual_params(&self) -> RenderVisualParams {
        let hl_idx = self
            .highlighted_seam_id
            .as_deref()
            .and_then(|sid| self.project.seams.iter().position(|s| s.id == sid))
            .map(|i| i as i32)
            .unwrap_or(-1);
        // Pack ColormapKind into bits [8..16) so WGSL matches CPU colormap bit-for-bit (A3)
        let packed_mode = self.prefs.color_mode.as_u32() | (self.prefs.colormap.as_u32() << 8);
        RenderVisualParams {
            color_mode: packed_mode,
            show_seams: self.prefs.show_seams,
            highlighted_seam_idx: hl_idx,
        }
    }

    fn bump_revision(&mut self) {
        self.revision = self.revision.wrapping_add(1);
    }

    fn push_history(&mut self, snapshot: InflatableProject) {
        self.history_past.push(snapshot);
        if self.history_past.len() > MAX_HISTORY {
            self.history_past.remove(0);
        }
        self.history_future.clear();
        self.file_state.mark_dirty();
    }

    fn undo(&mut self) {
        if let Some(prev) = self.history_past.pop() {
            let cur = std::mem::replace(&mut self.project, prev);
            self.history_future.push(cur);
            self.selection.prune(&self.project);
            self.bump_revision();
            self.rebuild_solver(false);
            self.file_state.mark_dirty();
            self.status_log.push(StatusMsg::info("Undid last change."));
        }
    }

    fn redo(&mut self) {
        if let Some(next) = self.history_future.pop() {
            let cur = std::mem::replace(&mut self.project, next);
            self.history_past.push(cur);
            self.selection.prune(&self.project);
            self.bump_revision();
            self.rebuild_solver(false);
            self.file_state.mark_dirty();
            self.status_log.push(StatusMsg::info("Redid change."));
        }
    }

    fn rebuild_solver(&mut self, refit_camera: bool) {
        let build = |project: &InflatableProject| {
            catch_build(|| build_solver(&self.gpu_ctx, project, self.use_gpu, &self.prefs))
        };
        match build(&self.project) {
            Ok(solver) => self.solver = solver,
            Err(e) => {
                // The old mesh no longer matches the pattern, so show an empty 3D view instead.
                if let Ok(empty) = build(&without_geometry(&self.project)) {
                    self.solver = empty;
                }
                self.status_log.push(StatusMsg::error(format!(
                    "3D simulation off: this pattern could not be meshed ({e}). \
                     Your edits are kept; undo or fix the last change to bring it back."
                )));
            }
        }
        self.mesh_gen = self.mesh_gen.wrapping_add(1);
        self.field_snapshot = None;
        self.clear_settle_state();
        if refit_camera {
            self.camera.fit_mesh(self.solver.initial_positions());
            self.editor2d.fitted_once = false;
        }
    }

    fn project_slug(&self) -> String {
        self.project
            .name
            .to_lowercase()
            .replace(' ', "_")
            .replace(['(', ')'], "")
    }

    fn save_to(&mut self, path: &Path) -> bool {
        match save_project_file(path, &self.project) {
            Ok(()) => {
                self.file_state.on_saved(path.to_path_buf());
                self.prefs.record_recent(path);
                self.prefs.record_project_dir(path);
                self.sync_prefs_from_state();
                self.status_log
                    .push(StatusMsg::success(format!("Saved to {}", path.display())));
                true
            }
            Err(e) => {
                self.status_log.push(StatusMsg::error(e));
                false
            }
        }
    }

    fn save_as_dialog(&mut self) -> bool {
        let slug = self.project_slug();
        let mut dialog = rfd::FileDialog::new()
            .set_file_name(format!("{slug}.json"))
            .add_filter("Pressure Pattern Lab Project", &["json"]);
        if let Some(dir) = self
            .prefs
            .effective_project_dir(self.file_state.current_path.as_deref())
        {
            dialog = dialog.set_directory(dir);
        }
        if let Some(path) = dialog.save_file() {
            self.save_to(&path)
        } else {
            false
        }
    }

    fn save_current_or_as(&mut self) -> bool {
        if let Some(path) = self.file_state.current_path.clone() {
            self.save_to(&path)
        } else {
            self.save_as_dialog()
        }
    }

    fn export_plotter_dialog(&mut self, ext: &str, filter_name: &str) {
        let slug = self.project_slug();
        let mut dialog = rfd::FileDialog::new()
            .set_file_name(format!("{slug}_plot.{ext}"))
            .add_filter(filter_name, &[ext]);
        if let Some(dir) = self
            .prefs
            .effective_export_dir(self.file_state.current_path.as_deref())
        {
            dialog = dialog.set_directory(dir);
        }
        if let Some(path) = dialog.save_file() {
            match save_plotter_file(&path, &self.project) {
                Ok(msg) => {
                    self.prefs.record_export_dir(&path);
                    self.sync_prefs_from_state();
                    self.status_log.push(StatusMsg::success(msg));
                }
                Err(e) => self.status_log.push(StatusMsg::error(e)),
            }
        }
    }

    fn load_project_internal(&mut self, proj: InflatableProject, opened_path: Option<PathBuf>) {
        self.project = proj;
        self.history_past.clear();
        self.history_future.clear();
        if let Some(path) = opened_path {
            self.file_state.on_opened(path.clone());
            self.prefs.record_recent(&path);
            self.prefs.record_project_dir(&path);
            self.sync_prefs_from_state();
        } else {
            self.file_state.on_new_or_preset();
        }
        self.selection
            .select_single(self.project.pieces.first().map(|p| p.id.clone()));
        self.hidden_piece_ids.clear();
        self.hidden_chamber_ids.clear();
        self.highlighted_seam_id = None;
        self.inspector.expanded_seam_id = None;
        self.editor2d.cancel_active_operations();
        self.bump_revision();
        self.rebuild_solver(true);
    }

    fn open_path(&mut self, path: &Path) {
        match load_project_file(path) {
            Ok(proj) => {
                let name = proj.name.clone();
                self.load_project_internal(proj, Some(path.to_path_buf()));
                self.status_log.push(StatusMsg::success(format!(
                    "Opened '{name}' from {}",
                    path.display()
                )));
            }
            Err(e) => {
                self.status_log.push(StatusMsg::error(e));
            }
        }
    }

    fn open_dialog(&mut self) {
        let mut dialog =
            rfd::FileDialog::new().add_filter("Pressure Pattern Lab Project", &["json"]);
        if let Some(dir) = self
            .prefs
            .effective_project_dir(self.file_state.current_path.as_deref())
        {
            dialog = dialog.set_directory(dir);
        }
        if let Some(path) = dialog.pick_file() {
            self.open_path(&path);
        }
    }

    /// Gate destructive project-replacing actions behind an unsaved-changes prompt (B8).
    fn request_action(&mut self, action: PendingAction, ctx: &egui::Context) {
        if self.file_state.is_dirty {
            self.pending_action = Some(action);
        } else {
            self.execute_action(action, ctx);
        }
    }

    fn execute_action(&mut self, action: PendingAction, ctx: &egui::Context) {
        match action {
            PendingAction::New => {
                self.load_project_internal(create_blank_project(), None);
                self.prefs.workspace = Workspace::Pattern;
                self.prefs.show_2d_panel = true;
                self.prefs.show_pattern_inspector = true;
                self.sync_prefs_from_state();
                self.status_log
                    .push(StatusMsg::info("Created new blank project."));
            }
            PendingAction::OpenDialog => self.open_dialog(),
            PendingAction::OpenPath(path) => self.open_path(&path),
            PendingAction::LoadPreset(make_fn) => {
                let proj = make_fn();
                let name = proj.name.clone();
                self.load_project_internal(proj, None);
                self.status_log
                    .push(StatusMsg::info(format!("Loaded preset: {name}")));
            }
            PendingAction::Quit => {
                self.sync_prefs_from_state();
                self.allow_close_now = true;
                ctx.send_viewport_cmd(egui::ViewportCommand::Close);
            }
        }
    }

    fn delete_selected_pieces(&mut self) {
        if self.selection.is_empty() {
            return;
        }
        let snap = self.project.clone();
        let summary = delete_pieces(&mut self.project, &self.selection.pieces);
        if !summary.removed_names.is_empty() {
            for pid in &self.selection.pieces {
                self.hidden_piece_ids.remove(pid);
            }
            self.selection.clear();
            self.push_history(snap);
            self.bump_revision();
            self.rebuild_solver(false);
            self.status_log.push(StatusMsg::info(summary.status_text()));
        }
    }

    fn set_workspace(&mut self, ws: Workspace) {
        self.prefs.workspace = ws;
        match ws {
            Workspace::Pattern => {
                self.prefs.show_2d_panel = true;
                self.prefs.show_pattern_inspector = true;
            }
            Workspace::Simulate => {
                self.prefs.show_sim_panel = true;
            }
            Workspace::Split => {
                self.prefs.show_2d_panel = true;
                self.prefs.show_pattern_inspector = true;
                self.prefs.show_sim_panel = true;
            }
        }
        self.sync_prefs_from_state();
    }

    /// Unified outcome applier for ALL UI panels (F1).
    fn apply_outcome(&mut self, out: UiOutcome, ctx: &egui::Context) {
        if out.project_changed {
            self.file_state.mark_dirty();
            self.bump_revision();
        }
        if out.pause_sim {
            self.is_running = false;
            self.auto_paused_on_settle = false;
        }
        if out.commit_history
            && let Some(snap) = out.history_snapshot
        {
            self.push_history(snap);
        }
        if let Some(hl) = out.highlighted_seam_id {
            self.highlighted_seam_id = hl;
        }
        if out.rebuild_mesh {
            self.rebuild_solver(false);
            if self.auto_paused_on_settle && !out.pause_sim {
                self.is_running = true;
                self.auto_paused_on_settle = false;
            }
            ctx.request_repaint();
        } else if out.reset_sim {
            self.solver.reset();
            self.field_snapshot = None;
            self.clear_settle_state();
            let vis = self.visual_params();
            if let ActiveSolver::Gpu(g) = &mut self.solver {
                g.refresh_render_buffers(vis);
            }
            ctx.request_repaint();
        } else if out.live_sim_update {
            self.solver.update_live_parameters(&self.project);
            self.clear_settle_state();
            if self.auto_paused_on_settle && !out.pause_sim {
                self.is_running = true;
                self.auto_paused_on_settle = false;
            }
            if !self.is_running {
                let vis = self.visual_params();
                if let ActiveSolver::Gpu(g) = &mut self.solver {
                    g.refresh_render_buffers(vis);
                }
            }
            ctx.request_repaint();
        }

        let mut any_valve = false;
        for &(cid, action) in &out.valve_commands {
            if action != ValveAction::Closed {
                any_valve = true;
            }
            self.solver.set_chamber_valve(cid, action);
        }
        if any_valve {
            self.clear_settle_state();
            if self.auto_paused_on_settle && !out.pause_sim {
                self.is_running = true;
                self.auto_paused_on_settle = false;
            }
            ctx.request_repaint();
        }

        if let Some(msg) = out.status {
            self.status_log.push(msg);
        }
    }

    fn update_window_title(&mut self, ctx: &egui::Context) {
        let title = self.file_state.window_title(&self.project.name);
        if title != self.last_window_title {
            ctx.send_viewport_cmd(egui::ViewportCommand::Title(title.clone()));
            self.last_window_title = title;
        }
    }

    fn handle_shortcuts(&mut self, ctx: &egui::Context) {
        // File shortcuts work even while a text field has focus (B8)
        if ctx.input_mut(|i| {
            i.consume_shortcut(&KeyboardShortcut::new(
                Modifiers::COMMAND | Modifiers::SHIFT,
                egui::Key::S,
            ))
        }) {
            self.save_as_dialog();
            return;
        }
        if ctx.input_mut(|i| {
            i.consume_shortcut(&KeyboardShortcut::new(Modifiers::COMMAND, egui::Key::S))
        }) {
            self.save_current_or_as();
            return;
        }
        if ctx.input_mut(|i| {
            i.consume_shortcut(&KeyboardShortcut::new(Modifiers::COMMAND, egui::Key::O))
        }) {
            self.request_action(PendingAction::OpenDialog, ctx);
            return;
        }
        if ctx.input_mut(|i| {
            i.consume_shortcut(&KeyboardShortcut::new(Modifiers::COMMAND, egui::Key::N))
        }) {
            self.request_action(PendingAction::New, ctx);
            return;
        }
        if ctx.input_mut(|i| i.consume_key(Modifiers::NONE, egui::Key::F1)) {
            self.shortcuts_window_open = !self.shortcuts_window_open;
            return;
        }
        // Workspace presets: Ctrl+1 / Ctrl+2 / Ctrl+3 (L3)
        if ctx.input_mut(|i| {
            i.consume_shortcut(&KeyboardShortcut::new(Modifiers::COMMAND, egui::Key::Num1))
        }) {
            self.set_workspace(Workspace::Pattern);
            return;
        }
        if ctx.input_mut(|i| {
            i.consume_shortcut(&KeyboardShortcut::new(Modifiers::COMMAND, egui::Key::Num2))
        }) {
            self.set_workspace(Workspace::Simulate);
            return;
        }
        if ctx.input_mut(|i| {
            i.consume_shortcut(&KeyboardShortcut::new(Modifiers::COMMAND, egui::Key::Num3))
        }) {
            self.set_workspace(Workspace::Split);
            return;
        }

        if ctx.egui_wants_keyboard_input() {
            return;
        }

        // Undo / Redo
        if ctx.input_mut(|i| {
            i.consume_shortcut(&KeyboardShortcut::new(
                Modifiers::COMMAND | Modifiers::SHIFT,
                egui::Key::Z,
            )) || i.consume_shortcut(&KeyboardShortcut::new(Modifiers::COMMAND, egui::Key::Y))
        }) {
            self.redo();
        } else if ctx.input_mut(|i| {
            i.consume_shortcut(&KeyboardShortcut::new(Modifiers::COMMAND, egui::Key::Z))
        }) {
            self.undo();
        }

        // Space: consume_key and skip if any widget has keyboard focus (fixes B9!)
        let any_widget_focused = ctx.memory(|m| m.focused().is_some());
        if !any_widget_focused
            && ctx.input_mut(|i| i.consume_key(Modifiers::NONE, egui::Key::Space))
        {
            self.is_running = !self.is_running;
        }

        // Two-stage Esc (E6): first cancels pending operations/drags, second returns to Select
        if ctx.input_mut(|i| i.consume_key(Modifiers::NONE, egui::Key::Escape)) {
            if self.pending_action.is_some() {
                self.pending_action = None;
            } else if self.editor2d.cancel_pending(&mut self.project) {
                self.bump_revision();
                self.status_log
                    .push(StatusMsg::info("Cancelled active operation."));
            } else if self.editor2d.tool != EditorTool::Select {
                self.editor2d.reset_tool();
            } else {
                self.inspector.expanded_seam_id = None;
            }
        }

        // 2D Tool keys 1–8 scoped strictly to when 2D panel is visible AND not over 3D/Sim (B9)
        let editor_visible = matches!(self.prefs.workspace, Workspace::Pattern | Workspace::Split)
            && self.prefs.show_2d_panel;
        let allow_2d_keys = editor_visible
            && !matches!(
                self.last_hovered,
                HoveredRegion::Viewport3D | HoveredRegion::SimPanel
            );
        if allow_2d_keys {
            let tool_keys = [
                (egui::Key::Num1, EditorTool::Select),
                (egui::Key::Num2, EditorTool::Vertex),
                (egui::Key::Num3, EditorTool::SplitEdge),
                (egui::Key::Num4, EditorTool::AddCurvePoint),
                (egui::Key::Num5, EditorTool::DrawInternalLine),
                (egui::Key::Num6, EditorTool::Sew),
                (egui::Key::Num7, EditorTool::MountWeight),
                (egui::Key::Num8, EditorTool::ReinforcementPatch),
            ];
            for (k, t) in tool_keys {
                if ctx.input_mut(|i| i.consume_key(Modifiers::NONE, k)) && self.editor2d.tool != t {
                    self.editor2d.tool = t;
                    if !self.editor2d.pending_sew_members.is_empty() {
                        self.editor2d.pending_sew_members.clear();
                        self.status_log.push(StatusMsg::info("Sew queue cleared."));
                    }
                    if !self.editor2d.drawing_internal_points.is_empty() {
                        self.editor2d.drawing_internal_points.clear();
                        self.editor2d.drawing_internal_piece_id = None;
                        self.status_log
                            .push(StatusMsg::info("In-progress sew line cleared."));
                    }
                }
            }
        }

        // Cycle active keyboard-valve chamber with [ / ] when 3D or Sim hovered (A5)
        if matches!(
            self.last_hovered,
            HoveredRegion::Viewport3D | HoveredRegion::SimPanel
        ) && !self.project.chambers.is_empty()
        {
            let n = self.project.chambers.len();
            if ctx.input_mut(|i| i.consume_key(Modifiers::NONE, egui::Key::OpenBracket)) {
                self.inspector.active_valve_chamber_idx =
                    (self.inspector.active_valve_chamber_idx + n - 1) % n;
            }
            if ctx.input_mut(|i| i.consume_key(Modifiers::NONE, egui::Key::CloseBracket)) {
                self.inspector.active_valve_chamber_idx =
                    (self.inspector.active_valve_chamber_idx + 1) % n;
            }
        }
    }

    fn compute_keyboard_valve(&self, ctx: &egui::Context) -> Option<(i32, ValveAction)> {
        if ctx.egui_wants_keyboard_input()
            || self.project.chambers.is_empty()
            || !matches!(
                self.last_hovered,
                HoveredRegion::Viewport3D | HoveredRegion::SimPanel
            )
        {
            return None;
        }
        let idx = self
            .inspector
            .active_valve_chamber_idx
            .min(self.project.chambers.len() - 1);
        let cid = self.project.chambers[idx].id;
        let (q_down, a_down) = ctx.input(|i| {
            let no_mod = !i.modifiers.command && !i.modifiers.ctrl && !i.modifiers.alt;
            (
                no_mod && i.key_down(egui::Key::Q),
                no_mod && i.key_down(egui::Key::A),
            )
        });
        if q_down {
            Some((cid, ValveAction::Inflate))
        } else if a_down {
            Some((cid, ValveAction::Vent))
        } else {
            None
        }
    }

    fn render_top_bar(&mut self, ui: &mut egui::Ui, telemetry: &SimTelemetry, ctx: &egui::Context) {
        let pal = theme::palette(ui);

        // Row 1: Proper MenuBar (L1)
        egui::MenuBar::new().ui(ui, |ui| {
            ui.label(
                RichText::new("Pressure Pattern Lab")
                    .strong()
                    .size(14.5)
                    .color(pal.accent),
            );
            ui.separator();

            // File Menu
            ui.menu_button("File", |ui| {
                if ui
                    .add(egui::Button::new("New Blank Project").shortcut_text("Ctrl+N"))
                    .clicked()
                {
                    ui.close();
                    self.request_action(PendingAction::New, ctx);
                }
                if ui
                    .add(egui::Button::new("Open Project…").shortcut_text("Ctrl+O"))
                    .clicked()
                {
                    ui.close();
                    self.request_action(PendingAction::OpenDialog, ctx);
                }
                let recent = self.prefs.recent_files.clone();
                ui.menu_button("Open Recent", |ui| {
                    if recent.is_empty() {
                        ui.label(RichText::new("(No recent files)").small().color(pal.text_muted));
                    } else {
                        for path in &recent {
                            let lbl = path
                                .file_name()
                                .and_then(|s| s.to_str())
                                .unwrap_or("project.json");
                            if ui
                                .button(lbl)
                                .on_hover_text(path.display().to_string())
                                .clicked()
                            {
                                ui.close();
                                self.request_action(PendingAction::OpenPath(path.clone()), ctx);
                            }
                        }
                    }
                });
                ui.separator();
                if ui
                    .add(egui::Button::new("Save").shortcut_text("Ctrl+S"))
                    .clicked()
                {
                    ui.close();
                    self.save_current_or_as();
                }
                if ui
                    .add(egui::Button::new("Save As…").shortcut_text("Ctrl+Shift+S"))
                    .clicked()
                {
                    ui.close();
                    self.save_as_dialog();
                }
                ui.separator();
                if ui
                    .button("Export 1:1 SVG Plotter File (*.svg)…")
                    .on_hover_text(
                        "Export 1:1 physical-scale SVG (mm): automatically merges Joined/Fold seams, adds FOLD_LINES, and labels [TS] Top-Stitched vs [REV] Reversed seams",
                    )
                    .clicked()
                {
                    ui.close();
                    self.export_plotter_dialog("svg", "SVG 1:1 Plotter File");
                }
                if ui
                    .button("Export 1:1 DXF Cutter/CAD File (*.dxf)…")
                    .on_hover_text(
                        "Export AutoCAD R12 1:1 metric DXF (mm): automatically merges Joined/Fold seams, adds FOLD_LINES layer, and tags [TS] vs [REV] seams",
                    )
                    .clicked()
                {
                    ui.close();
                    self.export_plotter_dialog("dxf", "AutoCAD DXF 1:1 Cutter/CAD");
                }
                ui.separator();
                if ui.button("Quit").clicked() {
                    ui.close();
                    self.request_action(PendingAction::Quit, ctx);
                }
            });

            // Edit Menu
            ui.menu_button("Edit", |ui| {
                if ui
                    .add_enabled(
                        !self.history_past.is_empty(),
                        egui::Button::new("Undo").shortcut_text("Ctrl+Z"),
                    )
                    .clicked()
                {
                    ui.close();
                    self.undo();
                }
                if ui
                    .add_enabled(
                        !self.history_future.is_empty(),
                        egui::Button::new("Redo").shortcut_text("Ctrl+Shift+Z"),
                    )
                    .clicked()
                {
                    ui.close();
                    self.redo();
                }
                ui.separator();
                if ui
                    .add_enabled(
                        !self.selection.is_empty(),
                        egui::Button::new("Delete Selected Piece(s)").shortcut_text("Del"),
                    )
                    .on_disabled_hover_text("Select one or more pieces first")
                    .clicked()
                {
                    ui.close();
                    self.delete_selected_pieces();
                }
            });

            // View Menu
            ui.menu_button("View", |ui| {
                ui.menu_button("Workspace", |ui| {
                    for (ws, sc) in [
                        (Workspace::Pattern, "Ctrl+1"),
                        (Workspace::Simulate, "Ctrl+2"),
                        (Workspace::Split, "Ctrl+3"),
                    ] {
                        let sel = self.prefs.workspace == ws;
                        if ui
                            .add(
                                egui::Button::new(format!(
                                    "{}{}",
                                    if sel { "* " } else { "  " },
                                    ws.label()
                                ))
                                .selected(sel)
                                .shortcut_text(sc),
                            )
                            .clicked()
                        {
                            self.set_workspace(ws);
                            ui.close();
                        }
                    }
                });
                ui.separator();
                let mut changed = false;
                if self.prefs.workspace != Workspace::Simulate {
                    changed |= ui
                        .checkbox(&mut self.prefs.show_2d_panel, "2D Pattern Canvas")
                        .changed();
                    changed |= ui
                        .checkbox(&mut self.prefs.show_pattern_inspector, "Pattern Inspector")
                        .changed();
                }
                if self.prefs.workspace == Workspace::Pattern {
                    changed |= ui
                        .checkbox(&mut self.prefs.show_pattern_3d_preview, "3D Preview (Bottom)")
                        .changed();
                }
                if self.prefs.workspace != Workspace::Pattern {
                    changed |= ui
                        .checkbox(&mut self.prefs.show_sim_panel, "Simulation Inspector")
                        .changed();
                }
                if changed {
                    self.sync_prefs_from_state();
                }
                ui.separator();
                ui.menu_button("Theme", |ui| {
                    if ui.selectable_label(self.prefs.theme_dark, "Dark").clicked() {
                        self.prefs.theme_dark = true;
                        theme::apply(ctx, true);
                        self.sync_prefs_from_state();
                        ui.close();
                    }
                    if ui.selectable_label(!self.prefs.theme_dark, "Light").clicked() {
                        self.prefs.theme_dark = false;
                        theme::apply(ctx, false);
                        self.sync_prefs_from_state();
                        ui.close();
                    }
                });
                ui.separator();
                if ui.button("Reset Layout").clicked() {
                    self.prefs.workspace = Workspace::Split;
                    self.prefs.show_2d_panel = true;
                    self.prefs.show_pattern_inspector = true;
                    self.prefs.show_sim_panel = true;
                    self.prefs.show_pattern_3d_preview = true;
                    self.editor2d.fitted_once = false;
                    self.sync_prefs_from_state();
                    ui.close();
                }
            });

            // Presets Menu (New Blank Project moved to File — L1!)
            type PresetItem = (&'static str, fn() -> InflatableProject);
            ui.menu_button("Presets", |ui| {
                let presets: &[PresetItem] = &[
                    ("Knee Actuator (T1)", create_knee_actuator_preset),
                    (
                        "Reference Bending Actuator (T2)",
                        create_reference_actuator_preset,
                    ),
                    ("Simple Inflatable Pillow", create_simple_pillow_preset),
                    (
                        "Horizontal Cantilever Tube",
                        create_horizontal_cantilever_tube_preset,
                    ),
                    (
                        "1.2m 2-Chamber Lifting Arm (2 kg)",
                        create_lifting_arm_120cm_preset,
                    ),
                ];
                for &(label, make_fn) in presets {
                    if ui.button(label).clicked() {
                        ui.close();
                        self.request_action(PendingAction::LoadPreset(make_fn), ctx);
                    }
                }
            });

            // Help Menu
            ui.menu_button("Help", |ui| {
                if ui
                    .add(egui::Button::new("Keyboard Shortcuts").shortcut_text("F1"))
                    .clicked()
                {
                    self.shortcuts_window_open = true;
                    ui.close();
                }
                if ui.button("Message Log").clicked() {
                    self.status_log.log_open = true;
                    ui.close();
                }
                ui.separator();
                if ui.button("About Pressure Pattern Lab").clicked() {
                    self.about_window_open = true;
                    ui.close();
                }
            });
        });

        ui.separator();

        // Row 2: Slim Toolbar (Workspace switcher, Project name, Undo/Redo, Play/Step/Reset, Quality, GPU/CPU, Short Telemetry — L1 + L2 + L3)
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 5.0;

            // Segmented Workspace pill group (L3)
            egui::Frame::new()
                .fill(ui.visuals().faint_bg_color)
                .stroke(egui::Stroke::new(1.0, pal.vp_hud_border))
                .corner_radius(6.0)
                .inner_margin(egui::Margin::symmetric(3, 2))
                .show(ui, |ui| {
                    ui.spacing_mut().item_spacing.x = 2.0;
                    for (ws, tip) in [
                        (
                            Workspace::Pattern,
                            "Pattern workspace: large 2D editor + pattern inspector (Ctrl+1)",
                        ),
                        (
                            Workspace::Simulate,
                            "Simulate workspace: full-width 3D viewport + sim inspector (Ctrl+2)",
                        ),
                        (
                            Workspace::Split,
                            "Split workspace: 2D + stacked inspector + 3D + sim (Ctrl+3)",
                        ),
                    ] {
                        let active = self.prefs.workspace == ws;
                        if ui
                            .add(egui::Button::selectable(active, ws.label()).corner_radius(4.0))
                            .on_hover_text(tip)
                            .clicked()
                        {
                            self.set_workspace(ws);
                        }
                    }
                });

            ui.separator();

            let name_edit = ui.add(
                egui::TextEdit::singleline(&mut self.project.name)
                    .desired_width(145.0)
                    .hint_text("Project Name"),
            );
            if name_edit.changed() {
                self.file_state.mark_dirty();
            }
            if self.file_state.is_dirty {
                ui.label(RichText::new("*").strong().color(pal.warn))
                    .on_hover_text("Unsaved changes (Ctrl+S to save)");
            }

            ui.separator();
            let can_undo = !self.history_past.is_empty();
            if ui
                .add_enabled_ui(can_undo, |ui| {
                    icons::icon_button(ui, IconKind::Undo, egui::vec2(26.0, 24.0))
                })
                .inner
                .on_hover_text("Undo (Ctrl+Z)")
                .on_disabled_hover_text("Nothing to undo")
                .clicked()
            {
                self.undo();
            }
            let can_redo = !self.history_future.is_empty();
            if ui
                .add_enabled_ui(can_redo, |ui| {
                    icons::icon_button(ui, IconKind::Redo, egui::vec2(26.0, 24.0))
                })
                .inner
                .on_hover_text("Redo (Ctrl+Shift+Z)")
                .on_disabled_hover_text("Nothing to redo")
                .clicked()
            {
                self.redo();
            }

            ui.separator();
            if icons::icon_text_button(
                ui,
                if self.is_running {
                    IconKind::Pause
                } else {
                    IconKind::Play
                },
                if self.is_running { "Pause" } else { "Play" },
                self.is_running,
            )
            .on_hover_text("Toggle simulation playback (Space)")
            .clicked()
            {
                self.is_running = !self.is_running;
                self.auto_paused_on_settle = false;
                if self.is_running {
                    self.clear_settle_state();
                }
            }
            if icons::icon_text_button(ui, IconKind::Step, "Step", false)
                .on_hover_text("Advance one 16.7 ms frame")
                .clicked()
            {
                let (sub, iter) = self.prefs.sim_quality.params();
                let vis = self.visual_params();
                match &mut self.solver {
                    ActiveSolver::Gpu(g) => g.step_sync(1.0 / 60.0, sub, iter, vis),
                    ActiveSolver::Cpu(c) => c.step(1.0 / 60.0, sub, iter),
                }
                self.clear_settle_state();
            }
            if icons::icon_text_button(ui, IconKind::Reset, "Reset", false)
                .on_hover_text("Restore the initial (flat/posed) state; keeps the design")
                .clicked()
            {
                self.solver.reset();
                self.field_snapshot = None;
                self.clear_settle_state();
                self.auto_paused_on_settle = false;
            }
            if ui
                .add(egui::Button::selectable(
                    self.prefs.auto_pause_on_settle,
                    "Auto-settle",
                ))
                .on_hover_text(
                    "Automatically pause once equilibrium is reached; wakes automatically when pressure, loads, or valves change",
                )
                .clicked()
            {
                self.prefs.auto_pause_on_settle = !self.prefs.auto_pause_on_settle;
                self.sync_prefs_from_state();
            }

            // Quality combo: plain labels in list, substep×iter details in tooltip (L2)
            let prev_q = self.prefs.sim_quality;
            egui::ComboBox::from_id_salt("sim_quality")
                .selected_text(self.prefs.sim_quality.label())
                .width(74.0)
                .show_ui(ui, |ui| {
                    for q in [
                        SimQuality::Fast,
                        SimQuality::Balanced,
                        SimQuality::Accurate,
                        SimQuality::Ultra,
                        SimQuality::Validation,
                    ] {
                        ui.selectable_value(&mut self.prefs.sim_quality, q, q.label())
                            .on_hover_text(q.detail_label());
                    }
                })
                .response
                .on_hover_text(
                    "Substeps × solver iterations per frame. Higher = stiffer & more accurate, slower.",
                );
            if self.prefs.sim_quality != prev_q {
                let stab = self.prefs.sim_quality.stabilization_enabled();
                if stab != prev_q.stabilization_enabled() {
                    self.solver.set_stabilization_modes(stab);
                }
                self.sync_prefs_from_state();
            }

            let prev_m = self.prefs.solver_method;
            egui::ComboBox::from_id_salt("solver_method")
                .selected_text(self.prefs.solver_method.label())
                .width(84.0)
                .show_ui(ui, |ui| {
                    for m in SolverMethod::ALL.into_iter().filter(|m| m.is_available()) {
                        ui.selectable_value(&mut self.prefs.solver_method, m, m.label())
                            .on_hover_text(m.detail_label());
                    }
                })
                .response
                .on_hover_text("Solver method. Newton-IPC runs on the CPU.\nSwitching restarts the simulation.");
            if self.prefs.solver_method != prev_m {
                let m = self.prefs.solver_method;
                if m == SolverMethod::Vbd && !self.use_gpu {
                    self.use_gpu = true;
                }
                self.rebuild_solver(false);
                self.sync_prefs_from_state();
                self.status_log.push(if m.is_available() {
                    StatusMsg::info(format!("Switched to {} solver — simulation reset.", m.label()))
                } else {
                    StatusMsg::warn(format!(
                        "{} solver is not implemented yet — falling back to XPBD on CPU.",
                        m.label()
                    ))
                });
            }

            // GPU / CPU backend toggle with explicit reset warning tooltip (L2)
            let backend_lbl = if self.use_gpu { "GPU" } else { "CPU" };
            let backend_tip = format!(
                "Toggle physics compute backend.\nSwitching restarts the simulation.\nActive adapter: {} ({})",
                self.gpu_ctx.adapter_name, self.gpu_ctx.backend_name
            );
            let gpu_ok = self.prefs.solver_method.supports_gpu();
            if ui
                .add_enabled(gpu_ok, egui::Button::selectable(self.use_gpu && gpu_ok, backend_lbl))
                .on_hover_text(backend_tip)
                .on_disabled_hover_text("GPU backend supports XPBD and VBD solvers.")
                .clicked()
            {
                self.use_gpu = !self.use_gpu;
                self.rebuild_solver(false);
                self.status_log.push(StatusMsg::info(if self.use_gpu {
                    format!(
                        "Switched to GPU Compute ({} / {}) — simulation reset.",
                        self.gpu_ctx.backend_name, self.gpu_ctx.adapter_name
                    )
                } else {
                    "Switched to CPU Rayon XPBD solver — simulation reset.".into()
                }));
            }

            // Compact right-aligned telemetry (fits on single row at 960 px — L2!)
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                let tag = if self.solver.is_gpu() { "GPU" } else { "CPU" };
                let compute_rtf = if telemetry.last_step_ms > 0.05 {
                    Some((1000.0 / 60.0) / telemetry.last_step_ms)
                } else {
                    None
                };
                let short_str = if self.is_settled && !self.is_running {
                    format!("{tag} · Settled")
                } else if !self.is_running {
                    format!("{tag} · Paused")
                } else if self.is_settled {
                    format!("{tag} · Settled · {:.1} ms", telemetry.last_step_ms)
                } else if let Some(c_rtf) = compute_rtf {
                    let shown = self.live_rtf.min(c_rtf);
                    format!("{tag} · {shown:.2}× · {:.1} ms", telemetry.last_step_ms)
                } else {
                    format!("{tag} · —")
                };
                let detail_tip = format!(
                    "Compute Backend: {} ({})\n\
                     Real-Time Factor: {} (max {})\n\
                     Step Time: {:.2} ms · {} triangles\n\
                     Simulated Time: {:.2} s (step #{})",
                    self.gpu_ctx.adapter_name,
                    self.gpu_ctx.backend_name,
                    if self.is_running {
                        compute_rtf
                            .map(|c| format!("{:.2}× RT", self.live_rtf.min(c)))
                            .unwrap_or_else(|| "—".into())
                    } else {
                        "Paused".into()
                    },
                    compute_rtf
                        .map(|c| format!("{c:.1}×"))
                        .unwrap_or_else(|| "—".into()),
                    telemetry.last_step_ms,
                    telemetry.triangle_count,
                    telemetry.sim_time_s,
                    telemetry.step_count
                );
                let tel_col = if self.solver.is_gpu() { pal.accent } else { pal.ok };
                ui.label(
                    RichText::new(short_str)
                        .monospace()
                        .small()
                        .color(tel_col),
                )
                .on_hover_text(detail_tip);
                if self.is_settled {
                    icons::icon_inline(ui, IconKind::Success, 12.0, pal.ok);
                }
            });
        });
    }

    fn render_status_bar(&mut self, ui: &mut egui::Ui) {
        let pal = theme::palette(ui);
        ui.horizontal(|ui| {
            // Colored clickable status line opening Message Log (F3)
            if let Some(latest) = self.status_log.latest() {
                let col = latest.severity.color(pal);
                let icon_resp = icons::icon_inline(ui, latest.severity.icon_kind(), 13.0, col);
                let text_resp = ui
                    .add(
                        egui::Label::new(RichText::new(&latest.text).small().color(col))
                            .sense(egui::Sense::click()),
                    )
                    .on_hover_text("Click to open Message Log");
                if icon_resp.clicked() || text_resp.clicked() {
                    self.status_log.log_open = !self.status_log.log_open;
                }
            }

            // Validation issues button (L9)
            if !self.validation_issues.is_empty() {
                ui.separator();
                let has_err = self
                    .validation_issues
                    .iter()
                    .any(|i| i.severity == IssueSeverity::Error);
                let col = if has_err { pal.err } else { pal.warn };
                let n = self.validation_issues.len();
                let lbl = format!("{n} {}", if n == 1 { "issue" } else { "issues" });
                let ic = if has_err {
                    IconKind::Error
                } else {
                    IconKind::Warning
                };
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 3.0;
                    icons::icon_inline(ui, ic, 12.5, col);
                    if ui
                        .button(RichText::new(lbl).small().strong().color(col))
                        .on_hover_text(
                            "Click to inspect validation warnings and jump to affected elements",
                        )
                        .clicked()
                    {
                        self.issues_window_open = !self.issues_window_open;
                    }
                });
            }

            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.label(
                    RichText::new(
                        "F1: Shortcuts · Space: Play/Pause · 1–8: 2D Tools · Ctrl+S: Save · Esc: Cancel",
                    )
                    .small()
                    .color(pal.text_weak),
                );
            });
        });
    }

    fn render_modals(&mut self, ctx: &egui::Context) {
        let pal = theme::palette_for_mode(ctx.theme() == egui::Theme::Dark);

        // 1. Unsaved-changes confirmation modal (B8)
        if let Some(action) = self.pending_action.clone() {
            let mut clear = false;
            let mut execute_after = false;
            egui::Window::new("Unsaved Changes")
                .collapsible(false)
                .resizable(false)
                .anchor(egui::Align2::CENTER_CENTER, egui::vec2(0.0, 0.0))
                .show(ctx, |ui| {
                    ui.label(format!(
                        "'{}' has unsaved changes. Save before continuing?",
                        self.project.name
                    ));
                    ui.add_space(10.0);
                    ui.horizontal(|ui| {
                        if ui.button("Save").clicked() && self.save_current_or_as() {
                            clear = true;
                            execute_after = true;
                        }
                        if ui
                            .button(RichText::new("Don't Save").color(pal.err))
                            .clicked()
                        {
                            clear = true;
                            execute_after = true;
                        }
                        if ui.button("Cancel").clicked() {
                            clear = true;
                        }
                    });
                });
            if clear {
                self.pending_action = None;
            }
            if execute_after {
                self.execute_action(action, ctx);
            }
        }

        // 2. Validation issues window (L9)
        if self.issues_window_open {
            let mut open = self.issues_window_open;
            let issues_snap = self.validation_issues.clone();
            egui::Window::new("Project Validation Issues")
                .open(&mut open)
                .default_size([420.0, 240.0])
                .resizable(true)
                .show(ctx, |ui| {
                    if issues_snap.is_empty() {
                        ui.horizontal(|ui| {
                            icons::icon_inline(ui, IconKind::Success, 14.0, pal.ok);
                            ui.label(RichText::new("No validation issues detected.").color(pal.ok));
                        });
                    } else {
                        egui::ScrollArea::vertical().show(ui, |ui| {
                            for iss in &issues_snap {
                                let (ic, col) = match iss.severity {
                                    IssueSeverity::Error => (IconKind::Error, pal.err),
                                    IssueSeverity::Warn => (IconKind::Warning, pal.warn),
                                };
                                let clicked = ui
                                    .horizontal(|ui| {
                                        icons::icon_inline(ui, ic, 13.0, col);
                                        ui.button(RichText::new(&iss.message).color(col))
                                            .on_hover_text("Click to select affected element")
                                            .clicked()
                                    })
                                    .inner;
                                if clicked {
                                    match &iss.target {
                                        IssueTarget::Piece(pid) => {
                                            self.selection.select_single(Some(pid.clone()));
                                        }
                                        IssueTarget::Seam(sid) => {
                                            self.inspector.expanded_seam_id = Some(sid.clone());
                                            self.highlighted_seam_id = Some(sid.clone());
                                        }
                                        IssueTarget::Chamber(cid) => {
                                            if let Some(pos) = self
                                                .project
                                                .chambers
                                                .iter()
                                                .position(|c| c.id == *cid)
                                            {
                                                self.inspector.active_valve_chamber_idx = pos;
                                            }
                                        }
                                        IssueTarget::Weight(wid) => {
                                            self.selection.weight_id = Some(wid.clone());
                                        }
                                    }
                                }
                            }
                        });
                    }
                });
            self.issues_window_open = open;
        }

        // 3. Keyboard Shortcuts window (L1 + B9)
        if self.shortcuts_window_open {
            let mut open = self.shortcuts_window_open;
            egui::Window::new("Keyboard Shortcuts")
                .open(&mut open)
                .default_size([460.0, 360.0])
                .resizable(true)
                .show(ctx, |ui| {
                    egui::ScrollArea::vertical().show(ui, |ui| {
                        egui::Grid::new("shortcuts_help_grid")
                            .num_columns(2)
                            .striped(true)
                            .spacing([16.0, 6.0])
                            .show(ui, |ui| {
                                for &(keys, desc) in SHORTCUTS {
                                    ui.label(
                                        RichText::new(keys).monospace().strong().color(pal.accent),
                                    );
                                    ui.label(desc);
                                    ui.end_row();
                                }
                            });
                    });
                });
            self.shortcuts_window_open = open;
        }

        // 4. About window (L1)
        if self.about_window_open {
            let mut open = self.about_window_open;
            egui::Window::new("About Pressure Pattern Lab")
                .open(&mut open)
                .collapsible(false)
                .resizable(false)
                .show(ctx, |ui| {
                    ui.label(
                        RichText::new(format!(
                            "Pressure Pattern Lab v{}",
                            env!("CARGO_PKG_VERSION")
                        ))
                        .strong()
                        .size(18.0)
                        .color(pal.accent),
                    );
                    ui.label("2D Pattern CAD & 3D Pneumatic Woven-Cloth Physics Simulator");
                    ui.add_space(4.0);
                    ui.label(
                        RichText::new(format!(
                            "GPU Adapter: {} ({})",
                            self.gpu_ctx.adapter_name, self.gpu_ctx.backend_name
                        ))
                        .small()
                        .color(pal.text_muted),
                    );
                    ui.add_space(6.0);
                    ui.label(
                        RichText::new(
                            "Licensed under GNU AGPL v3.0 or later (AGPL-3.0-or-later).\n\
                             This program comes with ABSOLUTELY NO WARRANTY; see LICENSE for details.",
                        )
                        .small()
                        .color(pal.text_weak),
                    );
                });
            self.about_window_open = open;
        }

        // 5. Message log window (F3)
        self.status_log.render_log_window(ctx);
    }
}

impl eframe::App for PressurePatternLabApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();

        // Intercept window close if project has unsaved changes (B8)
        if ctx.input(|i| i.viewport().close_requested()) && !self.allow_close_now {
            if self.file_state.is_dirty {
                ctx.send_viewport_cmd(egui::ViewportCommand::CancelClose);
                self.pending_action = Some(PendingAction::Quit);
            } else {
                self.sync_prefs_from_state();
            }
        }

        self.update_window_title(&ctx);
        self.handle_shortcuts(&ctx);

        // Recompute project validation issues only when revision changes (L9 + C2)
        if self.validation_rev != self.revision {
            self.validation_issues = validate_project(&self.project);
            self.validation_rev = self.revision;
        }

        let visual = self.visual_params();
        if self.is_running {
            let now = std::time::Instant::now();
            if let Some(prev) = self.last_step_wall {
                let wall_dt = now.duration_since(prev).as_secs_f64();
                if wall_dt > 1e-4 && wall_dt < 1.0 {
                    let inst_rtf = (1.0 / 60.0) / wall_dt;
                    self.live_rtf = self.live_rtf * 0.85 + inst_rtf * 0.15;
                }
            }
            self.last_step_wall = Some(now);
            let (sub, iter) = self.prefs.sim_quality.params();
            match &mut self.solver {
                ActiveSolver::Gpu(g) => g.step_async(1.0 / 60.0, sub, iter, visual),
                ActiveSolver::Cpu(c) => c.step(1.0 / 60.0, sub, iter),
            }
            ctx.request_repaint();
        } else {
            self.last_step_wall = None;
        }

        let telemetry = self.solver.get_telemetry();
        let kbd_valve = self.compute_keyboard_valve(&ctx);
        self.update_settle_detection(&telemetry, kbd_valve.is_some());
        self.refresh_field_snapshot_if_needed(telemetry.step_count, false);

        // Top MenuBar + Slim Toolbar
        egui::Panel::top("top_bar").show(ui, |ui| {
            self.render_top_bar(ui, &telemetry, &ctx);
        });

        // Bottom Status Bar
        egui::Panel::bottom("status_bar").show(ui, |ui| {
            self.render_status_bar(ui);
        });

        let prev_hl_seam = self.highlighted_seam_id.clone();
        let prev_color_mode = self.prefs.color_mode;
        let prev_colormap = self.prefs.colormap;
        let prev_show_seams = self.prefs.show_seams;
        let prev_wire = self.prefs.show_wireframe;
        let prev_xray = self.prefs.xray_mode;
        let prev_stress_2d = self.editor2d.show_stress_overlay;
        let prev_p_min = self.inspector.pressure_slider_min_kpa;
        let prev_p_max = self.inspector.pressure_slider_max_kpa;
        let prev_p_log = self.inspector.pressure_slider_log;

        let mut frame_outcome = UiOutcome::default();
        let toast_anchor;
        let ws = self.prefs.workspace;

        // Per-workspace panel layout with distinct panel IDs (L3!)
        match ws {
            Workspace::Pattern => {
                if self.prefs.show_pattern_inspector {
                    let resp = egui::Panel::right("ws_pattern_inspector")
                        .default_size(300.0)
                        .min_size(240.0)
                        .show(ui, |ui| {
                            let res = render_pattern_inspector_panel(
                                ui,
                                &mut self.project,
                                &mut self.selection,
                                &self.validation_issues,
                                &mut self.inspector,
                                self.field_snapshot.as_ref(),
                            );
                            frame_outcome.merge(res);
                        });
                    if resp.response.hovered() {
                        self.last_hovered = HoveredRegion::PatternInspector;
                    }
                }
                if self.prefs.show_pattern_3d_preview {
                    let resp = egui::Panel::bottom("ws_pattern_3d_preview")
                        .default_size(220.0)
                        .min_size(140.0)
                        .resizable(true)
                        .show(ui, |ui| {
                            let hl_idx = self.highlighted_seam_id.as_deref().and_then(|sid| {
                                self.project.seams.iter().position(|s| s.id == sid)
                            });
                            let source = match &self.solver {
                                ActiveSolver::Gpu(g) => ViewportSolverRef::Gpu(g),
                                ActiveSolver::Cpu(c) => ViewportSolverRef::Cpu(c),
                            };
                            let vp = render_viewport_3d(
                                ui,
                                &mut self.viewport_cache,
                                self.mesh_gen,
                                source,
                                &mut self.project,
                                &mut self.selection,
                                &mut self.camera,
                                &mut self.prefs.color_mode,
                                &mut self.prefs.colormap,
                                &mut self.prefs.show_wireframe,
                                &mut self.prefs.show_seams,
                                &mut self.prefs.xray_mode,
                                &self.hidden_piece_ids,
                                &self.hidden_chamber_ids,
                                hl_idx,
                                &telemetry,
                                self.field_snapshot.as_ref(),
                            );
                            frame_outcome.merge(vp);
                        });
                    if resp.response.hovered() {
                        self.last_hovered = HoveredRegion::Viewport3D;
                    }
                }
                let central = egui::CentralPanel::default().show(ui, |ui| {
                    let stress_ov = self
                        .field_snapshot
                        .as_ref()
                        .map(|snap| PatternStressOverlay {
                            mesh: self.solver.mesh(),
                            snapshot: snap,
                            color_mode: self.prefs.color_mode,
                            colormap: self.prefs.colormap,
                            high_strain_pct: self.project.material.high_strain_pct,
                            cloth_break_n_per_cm: self
                                .project
                                .material
                                .cloth_break_strength_n_per_cm,
                        });
                    let res = render_pattern_editor_2d(
                        ui,
                        &mut self.project,
                        self.revision,
                        &mut self.selection,
                        self.highlighted_seam_id.as_deref(),
                        &mut self.editor2d,
                        self.last_hovered == HoveredRegion::Editor2D,
                        stress_ov,
                    );
                    frame_outcome.merge(res);
                });
                toast_anchor = central.response.rect;
                if central.response.hovered() {
                    self.last_hovered = HoveredRegion::Editor2D;
                }
            }
            Workspace::Simulate => {
                if self.prefs.show_sim_panel {
                    let resp = egui::Panel::right("ws_sim_inspector")
                        .default_size(310.0)
                        .min_size(260.0)
                        .max_size(900.0)
                        .show(ui, |ui| {
                            let res = render_sim_inspector_panel(
                                ui,
                                &mut self.project,
                                &mut self.selection,
                                self.solver.mesh(),
                                &mut self.inspector,
                                &mut self.hidden_piece_ids,
                                &mut self.hidden_chamber_ids,
                                &telemetry,
                                self.field_snapshot.as_ref(),
                                self.is_settled,
                                &self.validation_issues,
                                self.viewport_cache.pose_edit_enabled,
                                true,
                                kbd_valve,
                            );
                            frame_outcome.merge(res);
                        });
                    if resp.response.hovered() {
                        self.last_hovered = HoveredRegion::SimPanel;
                    }
                }
                let central =
                    egui::CentralPanel::default()
                        .frame(egui::Frame::NONE)
                        .show(ui, |ui| {
                            let hl_idx = self.highlighted_seam_id.as_deref().and_then(|sid| {
                                self.project.seams.iter().position(|s| s.id == sid)
                            });
                            let source = match &self.solver {
                                ActiveSolver::Gpu(g) => ViewportSolverRef::Gpu(g),
                                ActiveSolver::Cpu(c) => ViewportSolverRef::Cpu(c),
                            };
                            let vp = render_viewport_3d(
                                ui,
                                &mut self.viewport_cache,
                                self.mesh_gen,
                                source,
                                &mut self.project,
                                &mut self.selection,
                                &mut self.camera,
                                &mut self.prefs.color_mode,
                                &mut self.prefs.colormap,
                                &mut self.prefs.show_wireframe,
                                &mut self.prefs.show_seams,
                                &mut self.prefs.xray_mode,
                                &self.hidden_piece_ids,
                                &self.hidden_chamber_ids,
                                hl_idx,
                                &telemetry,
                                self.field_snapshot.as_ref(),
                            );
                            frame_outcome.merge(vp);
                        });
                toast_anchor = central.response.rect;
                if central.response.hovered() {
                    self.last_hovered = HoveredRegion::Viewport3D;
                }
            }
            Workspace::Split => {
                // Split workspace: Pattern Inspector stacked UNDER 2D canvas inside ONE left panel (L3!)
                if self.prefs.show_2d_panel {
                    let left_resp = egui::Panel::left("ws_split_left_col")
                        .default_size(460.0)
                        .min_size(280.0)
                        .show(ui, |ui| {
                            if self.prefs.show_pattern_inspector {
                                let bot_resp = egui::Panel::bottom("ws_split_pattern_inspector")
                                    .default_size(260.0)
                                    .min_size(140.0)
                                    .resizable(true)
                                    .show(ui, |ui| {
                                        let res = render_pattern_inspector_panel(
                                            ui,
                                            &mut self.project,
                                            &mut self.selection,
                                            &self.validation_issues,
                                            &mut self.inspector,
                                            self.field_snapshot.as_ref(),
                                        );
                                        frame_outcome.merge(res);
                                    });
                                if bot_resp.response.hovered() {
                                    self.last_hovered = HoveredRegion::PatternInspector;
                                }
                            }
                            let top_resp = egui::CentralPanel::default()
                                .frame(egui::Frame::NONE)
                                .show(ui, |ui| {
                                    let stress_ov = self.field_snapshot.as_ref().map(|snap| {
                                        PatternStressOverlay {
                                            mesh: self.solver.mesh(),
                                            snapshot: snap,
                                            color_mode: self.prefs.color_mode,
                                            colormap: self.prefs.colormap,
                                            high_strain_pct: self.project.material.high_strain_pct,
                                            cloth_break_n_per_cm: self
                                                .project
                                                .material
                                                .cloth_break_strength_n_per_cm,
                                        }
                                    });
                                    let res = render_pattern_editor_2d(
                                        ui,
                                        &mut self.project,
                                        self.revision,
                                        &mut self.selection,
                                        self.highlighted_seam_id.as_deref(),
                                        &mut self.editor2d,
                                        self.last_hovered == HoveredRegion::Editor2D,
                                        stress_ov,
                                    );
                                    frame_outcome.merge(res);
                                });
                            if top_resp.response.hovered() {
                                self.last_hovered = HoveredRegion::Editor2D;
                            }
                        });
                    let _ = left_resp;
                }

                if self.prefs.show_sim_panel {
                    let resp = egui::Panel::right("ws_split_sim_inspector")
                        .default_size(310.0)
                        .min_size(260.0)
                        .max_size(900.0)
                        .show(ui, |ui| {
                            let res = render_sim_inspector_panel(
                                ui,
                                &mut self.project,
                                &mut self.selection,
                                self.solver.mesh(),
                                &mut self.inspector,
                                &mut self.hidden_piece_ids,
                                &mut self.hidden_chamber_ids,
                                &telemetry,
                                self.field_snapshot.as_ref(),
                                self.is_settled,
                                &self.validation_issues,
                                self.viewport_cache.pose_edit_enabled,
                                false,
                                kbd_valve,
                            );
                            frame_outcome.merge(res);
                        });
                    if resp.response.hovered() {
                        self.last_hovered = HoveredRegion::SimPanel;
                    }
                }

                let central =
                    egui::CentralPanel::default()
                        .frame(egui::Frame::NONE)
                        .show(ui, |ui| {
                            let hl_idx = self.highlighted_seam_id.as_deref().and_then(|sid| {
                                self.project.seams.iter().position(|s| s.id == sid)
                            });
                            let source = match &self.solver {
                                ActiveSolver::Gpu(g) => ViewportSolverRef::Gpu(g),
                                ActiveSolver::Cpu(c) => ViewportSolverRef::Cpu(c),
                            };
                            let vp = render_viewport_3d(
                                ui,
                                &mut self.viewport_cache,
                                self.mesh_gen,
                                source,
                                &mut self.project,
                                &mut self.selection,
                                &mut self.camera,
                                &mut self.prefs.color_mode,
                                &mut self.prefs.colormap,
                                &mut self.prefs.show_wireframe,
                                &mut self.prefs.show_seams,
                                &mut self.prefs.xray_mode,
                                &self.hidden_piece_ids,
                                &self.hidden_chamber_ids,
                                hl_idx,
                                &telemetry,
                                self.field_snapshot.as_ref(),
                            );
                            frame_outcome.merge(vp);
                        });
                toast_anchor = central.response.rect;
                if central.response.hovered() {
                    self.last_hovered = HoveredRegion::Viewport3D;
                }
            }
        }

        // Apply keyboard valve directly if Sim panel wasn't rendered (e.g., Pattern mode)
        if let Some((cid, action)) = kbd_valve
            && !frame_outcome.valve_commands.iter().any(|&(c, _)| c == cid)
        {
            frame_outcome.valve_commands.push((cid, action));
        }

        // Single unified outcome application (F1 + C1 — ZERO per-frame project clone!)
        // B7: NO live pressure write-back into project.chambers[].pressure_kpa!
        self.apply_outcome(frame_outcome, &ctx);

        let visual_changed = self.highlighted_seam_id != prev_hl_seam
            || self.prefs.color_mode != prev_color_mode
            || self.prefs.colormap != prev_colormap
            || self.prefs.show_seams != prev_show_seams;
        if visual_changed {
            if !self.is_running {
                let vis = self.visual_params();
                if let ActiveSolver::Gpu(g) = &mut self.solver {
                    g.refresh_render_buffers(vis);
                }
            }
            ctx.request_repaint();
        }
        if self.prefs.color_mode != prev_color_mode
            || self.prefs.colormap != prev_colormap
            || self.prefs.show_seams != prev_show_seams
            || self.prefs.show_wireframe != prev_wire
            || self.prefs.xray_mode != prev_xray
            || self.editor2d.show_stress_overlay != prev_stress_2d
            || (self.inspector.pressure_slider_min_kpa - prev_p_min).abs() > 1e-9
            || (self.inspector.pressure_slider_max_kpa - prev_p_max).abs() > 1e-9
            || self.inspector.pressure_slider_log != prev_p_log
        {
            self.sync_prefs_from_state();
        }

        // Floating warning/error toast & modal windows (F3, B8, L1, L9)
        self.status_log.render_toast(&ctx, toast_anchor);
        self.render_modals(&ctx);
    }
}
