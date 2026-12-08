//! Option B: Vertex Block Descent + Offset Geometric Contact.
//! See `docs/solver_plans/PLAN_B_VBD_OGC.md`.

use super::InflatableSolver;

pub const VBD_AVAILABLE: bool = false;

impl InflatableSolver {
    /// Advances one frame with VBD. Returns false when not implemented so `step` falls back to XPBD.
    pub(super) fn step_vbd(
        &mut self,
        _frame_dt: f64,
        _substeps: usize,
        _iterations: usize,
    ) -> bool {
        false
    }
}
