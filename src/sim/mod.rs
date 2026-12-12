pub mod contact;
pub mod gpu_solver;
pub mod gpu_vbd;
pub mod materials;
pub mod mesher;
pub mod pneumatics;
pub mod solver;
pub mod solver_method;
pub mod triangulate;

pub use gpu_solver::{GpuContext, GpuInflatableSolver, RenderVisualParams};
pub use gpu_vbd::VbdGpuConfig;
pub use mesher::{
    Init3DKind, SimMesh, build_sim_mesh, default_init3d_hint_for_kind, euler_deg_to_plane_axes,
    infer_piece_init3d_hint, init3d_kind, piece_init_centroid_cm, plane_axes_to_euler_deg,
    plane_center_cm, plane_origin_from_center_cm, rotate_init3d_hint, set_lens_rotation_in_place,
    translate_init3d_hint,
};
pub use pneumatics::{ChamberGasState, ValveAction};
pub use solver::{
    InflatableSolver, SeamLoadSummary, SimFieldSnapshot, SimTelemetry,
    compute_chamber_overlap_liters_for_positions,
};
pub use solver_method::SolverMethod;
