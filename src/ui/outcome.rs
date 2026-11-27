use crate::model::types::InflatableProject;
use crate::sim::ValveAction;
use crate::ui::status::StatusMsg;

/// Multi-piece selection model shared across 2D editor, inspector, and 3D viewport.
#[derive(Debug, Clone, Default)]
pub struct Selection {
    pub pieces: Vec<String>,
    pub primary: Option<String>,
    pub weight_id: Option<String>,
}

impl Selection {
    pub fn primary(&self) -> Option<&str> {
        self.primary.as_deref()
    }

    pub fn primary_owned(&self) -> Option<String> {
        self.primary.clone()
    }

    pub fn is_selected(&self, piece_id: &str) -> bool {
        self.pieces.iter().any(|p| p == piece_id)
    }

    pub fn select_single(&mut self, piece_id: Option<String>) {
        self.pieces.clear();
        if let Some(ref id) = piece_id {
            self.pieces.push(id.clone());
        }
        self.primary = piece_id;
        self.weight_id = None;
    }

    pub fn toggle_piece(&mut self, piece_id: &str) {
        if let Some(pos) = self.pieces.iter().position(|p| p == piece_id) {
            self.pieces.remove(pos);
            if self.primary.as_deref() == Some(piece_id) {
                self.primary = self.pieces.last().cloned();
            }
        } else {
            self.pieces.push(piece_id.to_string());
            self.primary = Some(piece_id.to_string());
        }
        self.weight_id = None;
    }

    pub fn set_pieces(&mut self, ids: Vec<String>) {
        self.pieces = ids;
        self.primary = self.pieces.first().cloned();
        self.weight_id = None;
    }

    pub fn clear(&mut self) {
        self.pieces.clear();
        self.primary = None;
        self.weight_id = None;
    }

    pub fn prune(&mut self, project: &InflatableProject) {
        self.pieces
            .retain(|id| project.pieces.iter().any(|p| &p.id == id));
        if let Some(ref pid) = self.primary
            && !self.pieces.iter().any(|p| p == pid)
        {
            self.primary = self.pieces.first().cloned();
        }
        if let Some(ref wid) = self.weight_id
            && !project.weights.iter().any(|w| &w.id == wid)
        {
            self.weight_id = None;
        }
    }

    pub fn len(&self) -> usize {
        self.pieces.len()
    }

    pub fn is_empty(&self) -> bool {
        self.pieces.is_empty()
    }
}

/// Lazy undo snapshot helper so still frames never clone `InflatableProject`.
#[derive(Default)]
pub struct EditCtx {
    snapshot: Option<InflatableProject>,
}

impl EditCtx {
    /// Capture the project state before the first mutation in the current frame.
    #[inline]
    pub fn begin_edit(&mut self, project: &InflatableProject) {
        if self.snapshot.is_none() {
            self.snapshot = Some(project.clone());
        }
    }

    #[inline]
    pub fn take_snapshot(&mut self) -> Option<InflatableProject> {
        self.snapshot.take()
    }
}

/// Unified outcome returned by all UI panels (`editor2d`, `inspector`, `viewport3d`).
#[derive(Default)]
pub struct UiOutcome {
    pub project_changed: bool,
    pub commit_history: bool,
    pub history_snapshot: Option<InflatableProject>,
    pub rebuild_mesh: bool,
    pub live_sim_update: bool,
    pub reset_sim: bool,
    pub pause_sim: bool,
    pub status: Option<StatusMsg>,
    pub valve_commands: Vec<(i32, ValveAction)>,
    /// `Some(x)` requests setting `highlighted_seam_id = x`; `None` leaves it unchanged.
    pub highlighted_seam_id: Option<Option<String>>,
    /// Requests opening the 3D viewport fit camera.
    pub fit_camera: bool,
}

impl UiOutcome {
    /// Merge another panel's outcome into `self`:
    /// OR booleans, keep the FIRST `history_snapshot`, append valve commands, last status & highlight win.
    pub fn merge(&mut self, other: UiOutcome) {
        self.project_changed |= other.project_changed;
        self.commit_history |= other.commit_history;
        if self.history_snapshot.is_none() {
            self.history_snapshot = other.history_snapshot;
        }
        self.rebuild_mesh |= other.rebuild_mesh;
        self.live_sim_update |= other.live_sim_update;
        self.reset_sim |= other.reset_sim;
        self.pause_sim |= other.pause_sim;
        if other.status.is_some() {
            self.status = other.status;
        }
        self.valve_commands.extend(other.valve_commands);
        if other.highlighted_seam_id.is_some() {
            self.highlighted_seam_id = other.highlighted_seam_id;
        }
        self.fit_camera |= other.fit_camera;
    }

    pub fn set_status(&mut self, msg: StatusMsg) {
        self.status = Some(msg);
    }
}
