//! Option C: static Newton energy minimization with IPC barrier contact.
//! See `docs/solver_plans/PLAN_C_NEWTON_IPC.md`.

use super::InflatableSolver;

pub const NEWTON_IPC_AVAILABLE: bool = false;

impl InflatableSolver {
    /// Advances one frame with Newton-IPC. Returns false when not implemented so `step` falls back to XPBD.
    pub(super) fn step_newton_ipc(
        &mut self,
        _frame_dt: f64,
        _substeps: usize,
        _iterations: usize,
    ) -> bool {
        false
    }
}
