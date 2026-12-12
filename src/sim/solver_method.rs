use serde::{Deserialize, Serialize};

/// Time-integration / constraint-solve method used by InflataCAD.
/// `Xpbd` and `Vbd` run on the GPU backend; `NewtonIpc` runs on CPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum SolverMethod {
    #[default]
    Xpbd,
    Vbd,
    NewtonIpc,
}

impl SolverMethod {
    pub const ALL: [SolverMethod; 3] = [
        SolverMethod::Xpbd,
        SolverMethod::Vbd,
        SolverMethod::NewtonIpc,
    ];

    pub fn label(self) -> &'static str {
        match self {
            SolverMethod::Xpbd => "XPBD",
            SolverMethod::Vbd => "VBD",
            SolverMethod::NewtonIpc => "Newton-IPC",
        }
    }

    pub fn detail_label(self) -> &'static str {
        match self {
            SolverMethod::Xpbd => "XPBD — position-based substeps (default, CPU or GPU)",
            SolverMethod::Vbd => {
                "VBD — pure-GPU Vertex Block Descent with exact 3×3/6×6 seam-coupled Hessians (~1.7–2× faster than GPU XPBD)"
            }
            SolverMethod::NewtonIpc => {
                "Newton-IPC — static energy minimization with barrier contact (CPU, offline/validation)"
            }
        }
    }

    pub fn supports_gpu(self) -> bool {
        matches!(self, SolverMethod::Xpbd | SolverMethod::Vbd)
    }

    /// False while the method is a scaffold that falls back to XPBD.
    pub fn is_available(self) -> bool {
        match self {
            SolverMethod::Xpbd | SolverMethod::Vbd => true,
            SolverMethod::NewtonIpc => crate::sim::solver::NEWTON_IPC_AVAILABLE,
        }
    }
}
