use serde::{Deserialize, Serialize};

/// Time-integration / constraint-solve method used by the CPU `InflatableSolver`.
/// Only `Xpbd` runs on the GPU backend.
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
                "VBD — Vertex Block Descent on the implicit-Euler energy with offset geometric contact (CPU)"
            }
            SolverMethod::NewtonIpc => {
                "Newton-IPC — static energy minimization with barrier contact (CPU, offline/validation)"
            }
        }
    }

    pub fn supports_gpu(self) -> bool {
        self == SolverMethod::Xpbd
    }

    /// False while the method is a scaffold that falls back to XPBD.
    pub fn is_available(self) -> bool {
        match self {
            SolverMethod::Xpbd => true,
            SolverMethod::Vbd => crate::sim::solver::VBD_AVAILABLE,
            SolverMethod::NewtonIpc => crate::sim::solver::NEWTON_IPC_AVAILABLE,
        }
    }
}
