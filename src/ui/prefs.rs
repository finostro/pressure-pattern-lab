use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::sim::SolverMethod;
use crate::ui::colormap::ColormapKind;
use crate::ui::viewport3d::ColorMode3D;

pub const MAX_RECENT_FILES: usize = 10;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum Workspace {
    Pattern,
    Simulate,
    #[default]
    Split,
}

impl Workspace {
    pub fn label(self) -> &'static str {
        match self {
            Workspace::Pattern => "Pattern",
            Workspace::Simulate => "Simulate",
            Workspace::Split => "Split",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum SimQuality {
    Fast,
    #[default]
    Balanced,
    Accurate,
    Ultra,
    Validation,
}

impl SimQuality {
    pub fn params(self) -> (usize, usize) {
        match self {
            SimQuality::Fast => (18, 2),
            SimQuality::Balanced => (36, 2),
            SimQuality::Accurate => (48, 3),
            SimQuality::Ultra => (60, 4),
            SimQuality::Validation => (96, 6),
        }
    }

    /// Startup envelope and adaptive backtracking are disabled only in Validation mode.
    pub fn stabilization_enabled(self) -> bool {
        self != SimQuality::Validation
    }

    pub fn label(self) -> &'static str {
        match self {
            SimQuality::Fast => "Fast",
            SimQuality::Balanced => "Balanced",
            SimQuality::Accurate => "Accurate",
            SimQuality::Ultra => "Ultra",
            SimQuality::Validation => "Validation",
        }
    }

    pub fn detail_label(self) -> &'static str {
        match self {
            SimQuality::Fast => "Fast — 18 substeps × 2 iterations (fastest)",
            SimQuality::Balanced => "Balanced — 36 substeps × 2 iterations",
            SimQuality::Accurate => "Accurate — 48 substeps × 3 iterations",
            SimQuality::Ultra => "Ultra — 60 substeps × 4 iterations (stiffest)",
            SimQuality::Validation => {
                "Validation — 96 substeps × 6 iterations, no startup ramp or backtracking (slowest; may diverge)"
            }
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct UiPrefs {
    pub workspace: Workspace,
    pub show_2d_panel: bool,
    pub show_pattern_inspector: bool,
    pub show_sim_panel: bool,
    pub show_pattern_3d_preview: bool,
    pub sim_quality: SimQuality,
    pub solver_method: SolverMethod,
    pub color_mode: ColorMode3D,
    pub show_wireframe: bool,
    pub show_seams: bool,
    pub xray_mode: bool,
    pub theme_dark: bool,
    pub colormap: ColormapKind,
    pub recent_files: Vec<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_project_dir: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_export_dir: Option<PathBuf>,
    pub editor_snap_to_center: bool,
    pub editor_snap_to_vertices: bool,
    pub show_stitch_links: bool,
    pub show_2d_stress_overlay: bool,
    pub auto_pause_on_settle: bool,
    pub pressure_slider_log: bool,
    pub pressure_slider_min_kpa: f64,
    pub pressure_slider_max_kpa: f64,
}

impl Default for UiPrefs {
    fn default() -> Self {
        Self {
            workspace: Workspace::Split,
            show_2d_panel: true,
            show_pattern_inspector: true,
            show_sim_panel: true,
            show_pattern_3d_preview: true,
            sim_quality: SimQuality::Balanced,
            solver_method: SolverMethod::Xpbd,
            color_mode: ColorMode3D::Chamber,
            show_wireframe: false,
            show_seams: true,
            xray_mode: false,
            theme_dark: true,
            colormap: ColormapKind::Turbo,
            recent_files: Vec::new(),
            last_project_dir: None,
            last_export_dir: None,
            editor_snap_to_center: true,
            editor_snap_to_vertices: true,
            show_stitch_links: true,
            show_2d_stress_overlay: false,
            auto_pause_on_settle: false,
            pressure_slider_log: false,
            pressure_slider_min_kpa: 0.0,
            pressure_slider_max_kpa: 50.0,
        }
    }
}

impl UiPrefs {
    fn config_path_for_dir(dir: &str) -> Option<PathBuf> {
        if let Ok(xdg) = std::env::var("XDG_CONFIG_HOME")
            && !xdg.is_empty()
        {
            return Some(PathBuf::from(xdg).join(dir).join("prefs.json"));
        }
        if let Ok(home) = std::env::var("HOME")
            && !home.is_empty()
        {
            return Some(
                PathBuf::from(home)
                    .join(".config")
                    .join(dir)
                    .join("prefs.json"),
            );
        }
        if let Ok(appdata) = std::env::var("APPDATA")
            && !appdata.is_empty()
        {
            return Some(PathBuf::from(appdata).join(dir).join("prefs.json"));
        }
        None
    }

    pub fn config_path() -> Option<PathBuf> {
        Self::config_path_for_dir("pressure-pattern-lab")
    }

    pub fn load() -> Self {
        let raw = Self::config_path()
            .and_then(|p| std::fs::read_to_string(&p).ok())
            .or_else(|| {
                Self::config_path_for_dir("inflatacad")
                    .and_then(|p| std::fs::read_to_string(&p).ok())
            });
        let Some(raw) = raw else {
            return Self::default();
        };
        let mut prefs: Self = serde_json::from_str(&raw).unwrap_or_default();
        if !prefs.solver_method.is_available() {
            prefs.solver_method = SolverMethod::Xpbd;
        }
        prefs.prune_missing_recent();
        prefs
    }

    pub fn save(&self) {
        let Some(path) = Self::config_path() else {
            return;
        };
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        if let Ok(json) = serde_json::to_string_pretty(self) {
            let _ = crate::model::storage::write_file_atomic(&path, json.as_bytes());
        }
    }

    pub fn record_recent(&mut self, path: &Path) {
        let canonical = path.to_path_buf();
        self.recent_files.retain(|p| p != &canonical);
        self.recent_files.insert(0, canonical);
        self.recent_files.truncate(MAX_RECENT_FILES);
    }

    pub fn record_project_dir(&mut self, file_path: &Path) {
        if let Some(parent) = file_path.parent()
            && !parent.as_os_str().is_empty()
        {
            self.last_project_dir = Some(parent.to_path_buf());
        }
    }

    pub fn record_export_dir(&mut self, file_path: &Path) {
        if let Some(parent) = file_path.parent()
            && !parent.as_os_str().is_empty()
        {
            self.last_export_dir = Some(parent.to_path_buf());
        }
    }

    pub fn effective_project_dir(&self, current_path: Option<&Path>) -> Option<PathBuf> {
        if let Some(dir) = &self.last_project_dir
            && dir.is_dir()
        {
            return Some(dir.clone());
        }
        if let Some(parent) = current_path.and_then(Path::parent)
            && !parent.as_os_str().is_empty()
            && parent.is_dir()
        {
            return Some(parent.to_path_buf());
        }
        for recent in &self.recent_files {
            if let Some(parent) = recent.parent()
                && !parent.as_os_str().is_empty()
                && parent.is_dir()
            {
                return Some(parent.to_path_buf());
            }
        }
        None
    }

    pub fn effective_export_dir(&self, current_path: Option<&Path>) -> Option<PathBuf> {
        if let Some(dir) = &self.last_export_dir
            && dir.is_dir()
        {
            return Some(dir.clone());
        }
        self.effective_project_dir(current_path)
    }

    pub fn prune_missing_recent(&mut self) {
        self.recent_files.retain(|p| p.exists());
    }
}
