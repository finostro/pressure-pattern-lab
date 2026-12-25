use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};
use std::time::Instant;

use rayon::prelude::*;

use crate::model::types::*;
use crate::sim::contact::{
    CONTACT_COMPLIANCE, ContactCandidate, ContactConstraint, ContactSideMemory, FlatSpatialHash,
    OGC_GAMMA, OGC_MAX_SUBSTEP_DT, OgcState, apply_ogc_clamp_reaction,
    apply_substep_contact_friction, capture_radius_m, check_ogc_saturation, clamp_ogc_displacement,
    contact_cell_size_m, count_mesh_intersections_with_hash, detect_candidates_and_ogc_bounds,
    enforcement_thickness_m, mesh_intersection_pairs_with_hash, project_contacts_xpbd,
    refresh_substep_constraints, untangle_initial_intersections, v3_add, v3_cross, v3_dot,
    v3_scale, v3_sub,
};
use crate::sim::materials::{FailureAvgKernel, MaterialTable};
use crate::sim::mesher::{DomainPartition, SimMesh, build_sim_mesh};
use crate::sim::pneumatics::{
    ChamberGasState, MIN_GAUGE_PA, P_ATM_PA, R_AIR, RT_AIR, ReservoirState, T_AIR_K, ValveAction,
    air_mass_from_pv, step_chamber_gas_substeps,
};
use crate::sim::solver_method::SolverMethod;

pub(crate) mod newton_ipc;
mod vbd;

pub use newton_ipc::{NEWTON_IPC_AVAILABLE, NewtonIpcTelemetry};
pub use vbd::VBD_AVAILABLE;

/// Raw mutable slice pointer wrapper for race-free spatial-domain parallel XPBD sweeps.
/// Every domain in `DomainPartition::domains` is vertex-disjoint, so parallel threads touch
/// strictly disjoint indices in `positions`, `velocities`, `forces`, and per-element lambdas.
#[derive(Clone, Copy)]
struct SyncMutPtr<T>(*mut T);
unsafe impl<T: Send> Send for SyncMutPtr<T> {}
unsafe impl<T: Send> Sync for SyncMutPtr<T> {}

impl<T: Copy> SyncMutPtr<T> {
    #[inline(always)]
    unsafe fn get(self, idx: usize) -> T {
        unsafe { *self.0.add(idx) }
    }
    #[inline(always)]
    unsafe fn set(self, idx: usize, val: T) {
        unsafe {
            *self.0.add(idx) = val;
        }
    }
}

#[inline]
fn run_sep<F: Fn(usize) + Sync>(buckets: &[Vec<usize>], reverse: bool, f: &F) {
    if buckets.is_empty() {
        return;
    }
    let total: usize = buckets.iter().map(Vec::len).sum();
    if buckets.len() >= 2 && total >= 400 {
        if reverse {
            buckets.par_iter().for_each(|b| {
                for &idx in b.iter().rev() {
                    f(idx);
                }
            });
        } else {
            buckets.par_iter().for_each(|b| {
                for &idx in b {
                    f(idx);
                }
            });
        }
    } else if reverse {
        for b in buckets.iter().rev() {
            for &idx in b.iter().rev() {
                f(idx);
            }
        }
    } else {
        for b in buckets {
            for &idx in b {
                f(idx);
            }
        }
    }
}

#[inline]
fn run_partition<F: Fn(usize) + Sync>(part: &DomainPartition, reverse: bool, f: F) {
    if part.domains.len() <= 1 {
        if let Some(dom) = part.domains.first() {
            if reverse {
                for &idx in dom.iter().rev() {
                    f(idx);
                }
            } else {
                for &idx in dom {
                    f(idx);
                }
            }
        }
        return;
    }
    if reverse {
        for &idx in part.sep_tail.iter().rev() {
            f(idx);
        }
        run_sep(&part.sep_odd, true, &f);
        run_sep(&part.sep_even, true, &f);
        part.domains.par_iter().for_each(|dom| {
            for &idx in dom.iter().rev() {
                f(idx);
            }
        });
    } else {
        part.domains.par_iter().for_each(|dom| {
            for &idx in dom {
                f(idx);
            }
        });
        run_sep(&part.sep_even, false, &f);
        run_sep(&part.sep_odd, false, &f);
        for &idx in &part.sep_tail {
            f(idx);
        }
    }
}

#[derive(Debug, Clone)]
pub struct ChamberVolumeInfo {
    pub chamber_id: i32,
    pub volume_liters: f64,
    pub pressure_kpa: f64,
    pub air_mass_g: f64,
    pub flow_rate_g_per_s: f64,
    pub sealed: bool,
}

#[derive(Debug, Clone)]
pub struct BoundWeight {
    pub id: String,
    pub name: String,
    pub mass_kg: f64,
    pub radius_m: f64,
    pub enabled: bool,
    /// (vertex_idx, normalized_weight) with sum(weights) == 1.0
    pub bindings: Vec<(usize, f64)>,
    /// Initial 3D weighted centroid (meters) for live ΔY lift/sag telemetry
    pub init_pos_m: [f64; 3],
}

#[derive(Debug, Clone)]
pub struct WeightTelemetry {
    pub id: String,
    pub name: String,
    pub mass_kg: f64,
    pub force_n: f64,
    pub enabled: bool,
    pub pos_m: [f64; 3],
    pub lift_cm: f64,
}

#[derive(Debug, Clone)]
pub struct SimTelemetry {
    pub step_count: usize,
    pub sim_time_s: f64,
    pub last_step_ms: f64,
    pub vertex_count: usize,
    pub triangle_count: usize,
    pub bend_angle_deg: f64,
    pub max_cloth_strain_pct: f64,
    /// Characteristic-length (~1.5 cm) area-averaged design cloth tension (N/cm).
    pub max_cloth_tension_n_per_cm: f64,
    /// Characteristic-length (~1.5 cm) length-averaged design seam tension (N/cm).
    pub max_seam_tension_n_per_cm: f64,
    /// Raw single-node peak cloth tension (N/cm) before characteristic-length averaging.
    pub peak_nodal_cloth_tension_n_per_cm: f64,
    /// Raw single-stitch peak seam tension (N/cm) before characteristic-length averaging.
    pub peak_nodal_seam_tension_n_per_cm: f64,
    /// Raw unaveraged single-node safety factor (compare with `overall_safety_factor` for convergence spread).
    pub peak_nodal_safety_factor: f64,
    pub cloth_safety_factor: f64,
    pub seam_safety_factor: f64,
    pub overall_safety_factor: f64,
    pub will_break: bool,
    pub failure_mode: String,
    pub volumes: Vec<ChamberVolumeInfo>,
    pub weights: Vec<WeightTelemetry>,
    pub overlap_liters: f64,
    pub contact_count: usize,
    pub total_contact_force_n: f64,
    pub max_contact_pressure_kpa: f64,
    pub max_penetration_mm: f64,
    pub floor_y: f64,
    pub press_plate_y: f64,
    pub plate_force_n: f64,
    pub plate_contact_area_cm2: f64,
    pub plate_unloaded_height_cm: f64,
    pub plate_center_xz: [f64; 2],
    pub effective_resolution_cm: f64,
    pub was_resolution_clamped: bool,
    pub backtrack_count: usize,
    pub last_step_backtracked: bool,
    pub intersection_count: usize,
    /// Bitmask of `STAB_*` flags: stabilizers that altered the physics during the last frame.
    pub stabilization_flags: u32,
    /// Max position correction in the final constraint iteration of the frame, relative to the
    /// average edge length. NaN when not measured (GPU).
    pub convergence_residual: f64,
    /// Effective inertial fabric mass / real fabric mass (mass scaling, floor and pressure scaling).
    pub effective_mass_ratio: f64,
    /// Newton-IPC solve progress; `None` for other solver methods.
    pub newton_ipc: Option<NewtonIpcTelemetry>,
}

/// Per-seam live load telemetry aggregated over all stitches belonging to a seam.
#[derive(Debug, Clone, Default)]
pub struct SeamLoadSummary {
    pub seam_idx: usize,
    pub peak_n_per_cm: f64,
    pub mean_n_per_cm: f64,
    pub break_n_per_cm: f64,
    pub max_util: f64,
    pub is_joined_fold: bool,
}

/// Unified CPU/GPU snapshot of live 3D vertex positions, per-vertex strain/tension/utilization,
/// 99th-percentile scale statistics, and per-seam load breakdowns for 2D overlay, 3D hover
/// inspection, and inspector utilization bars.
#[derive(Debug, Clone, Default)]
pub struct SimFieldSnapshot {
    pub mesh_gen: u64,
    pub step_count: usize,
    /// Live 3D vertex positions `[x0, y0, z0, ...]` (meters).
    pub positions: Vec<f64>,
    /// Per-vertex max principal strain (%).
    pub vert_strain_pct: Vec<f32>,
    /// Per-vertex principal membrane tension (N/cm).
    pub vert_tension_n_per_cm: Vec<f32>,
    /// Per-vertex structural utilization (`1.0 / SF`; `>= 1.0` predicts cloth tear).
    pub vert_util: Vec<f32>,
    /// Per-seam live load summaries (indexed by `project.seams`).
    pub seam_loads: Vec<SeamLoadSummary>,
    /// 99th-percentile cloth strain (%) across all mesh vertices.
    pub strain_p99_pct: f64,
    /// 99th-percentile cloth tension (N/cm) across all mesh vertices.
    pub tension_p99_n_per_cm: f64,
    /// Human-readable weakest structural element (e.g. `"Seam 2 (Reversed)"` or `"Cloth in Tube"`).
    pub weakest_point: String,
    /// Per-vertex flag: part of a non-adjacent edge-triangle self-intersection.
    pub vert_isect: Vec<bool>,
}

pub(crate) fn percentile_99_f32(vals: &[f32]) -> f64 {
    if vals.is_empty() {
        return 0.0;
    }
    let mut buf: Vec<f32> = vals
        .iter()
        .copied()
        .map(|v| if v.is_finite() { v.max(0.0) } else { 0.0 })
        .collect();
    let idx = (((buf.len() - 1) as f64) * 0.99).floor() as usize;
    let (_, nth, _) = buf.select_nth_unstable_by(idx, |a, b| a.total_cmp(b));
    *nth as f64
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_field_snapshot(
    mesh: &SimMesh,
    project: &InflatableProject,
    mesh_gen: u64,
    step_count: usize,
    positions: Vec<f64>,
    vert_strain_pct: Vec<f32>,
    vert_tension_n_per_cm: Vec<f32>,
    vert_util: Vec<f32>,
    stitch_tensions: &[f32],
    stitch_seam_breaks: &[f64],
    stitch_cloth_breaks: &[f64],
) -> SimFieldSnapshot {
    let strain_p99_pct = percentile_99_f32(&vert_strain_pct);
    let tension_p99_n_per_cm = percentile_99_f32(&vert_tension_n_per_cm);

    let n_seams = project.seams.len().max(mesh.seam_names.len());
    let mut seam_loads: Vec<SeamLoadSummary> = (0..n_seams)
        .map(|seam_idx| SeamLoadSummary {
            seam_idx,
            ..Default::default()
        })
        .collect();
    let mut seam_sums = vec![0.0_f64; n_seams];
    let mut seam_counts = vec![0usize; n_seams];

    for (s_idx, st) in mesh.seam_stitches.iter().enumerate() {
        let si = st.seam_idx;
        if si >= n_seams {
            continue;
        }
        let t = stitch_tensions.get(s_idx).copied().unwrap_or(0.0).max(0.0) as f64;
        let brk = stitch_seam_breaks.get(s_idx).copied().unwrap_or(0.0);
        let cbrk = stitch_cloth_breaks
            .get(s_idx)
            .copied()
            .unwrap_or(project.material.cloth_break_strength_n_per_cm)
            .max(1.0);
        let entry = &mut seam_loads[si];
        if t > entry.peak_n_per_cm {
            entry.peak_n_per_cm = t;
        }
        seam_sums[si] += t;
        seam_counts[si] += 1;
        if brk <= 0.0 {
            entry.is_joined_fold = true;
            entry.break_n_per_cm = cbrk;
        } else {
            entry.is_joined_fold = false;
            entry.break_n_per_cm = brk;
        }
    }
    for (si, entry) in seam_loads.iter_mut().enumerate() {
        if seam_counts[si] > 0 {
            entry.mean_n_per_cm = seam_sums[si] / seam_counts[si] as f64;
            let eff_break = entry.break_n_per_cm.max(1.0);
            entry.max_util = entry.peak_n_per_cm / eff_break;
        }
    }

    // Identify weakest point across cloth pieces and sewn seams
    let mut best_cloth_util = 0.0_f64;
    let mut best_cloth_piece: Option<&str> = None;
    for r in &mesh.piece_ranges {
        let mut p_max = 0.0_f64;
        for &u in vert_util.get(r.vert_start..r.vert_end).unwrap_or(&[]) {
            let uf = u as f64;
            if uf.is_finite() && uf > p_max {
                p_max = uf;
            }
        }
        if p_max > best_cloth_util {
            best_cloth_util = p_max;
            best_cloth_piece = Some(r.piece_name.as_str());
        }
    }

    let mut best_seam_util = 0.0_f64;
    let mut best_seam_idx: Option<usize> = None;
    for sl in &seam_loads {
        if sl.is_joined_fold {
            continue;
        }
        if sl.max_util > best_seam_util {
            best_seam_util = sl.max_util;
            best_seam_idx = Some(sl.seam_idx);
        }
    }

    let weakest_point = if best_seam_util >= best_cloth_util && best_seam_util > 1e-4 {
        if let Some(si) = best_seam_idx {
            let name = project
                .seams
                .get(si)
                .map(|s| s.name.as_str())
                .or_else(|| mesh.seam_names.get(si).map(|s| s.as_str()))
                .unwrap_or("Seam");
            let tag = project
                .seams
                .get(si)
                .map(|s| {
                    crate::model::fabrication::resolve_seam_construction(project, s).short_label()
                })
                .unwrap_or("Sewn");
            format!("{name} ({tag})")
        } else {
            "—".into()
        }
    } else if let Some(pname) = best_cloth_piece
        && best_cloth_util > 1e-4
    {
        format!("Cloth in {pname}")
    } else {
        "—".into()
    };

    let vert_isect =
        InflatableSolver::mesh_intersection_vertex_flags(mesh, &project.material, &positions);
    SimFieldSnapshot {
        vert_isect,
        mesh_gen,
        step_count,
        positions,
        vert_strain_pct,
        vert_tension_n_per_cm,
        vert_util,
        seam_loads,
        strain_p99_pct,
        tension_p99_n_per_cm,
        weakest_point,
    }
}

pub const STAB_STARTUP: u32 = 1;
pub const STAB_BACKTRACK: u32 = 2;
pub const STAB_COOLDOWN: u32 = 4;
pub const STAB_DISP_CLAMP: u32 = 8;
pub const STAB_SPEED_CLAMP: u32 = 16;

impl SimTelemetry {
    pub fn stabilization_reasons(&self) -> Vec<&'static str> {
        [
            (STAB_STARTUP, "startup damping ramp"),
            (STAB_BACKTRACK, "backtrack retry"),
            (STAB_COOLDOWN, "recovery cooldown"),
            (STAB_DISP_CLAMP, "displacement clamp"),
            (STAB_SPEED_CLAMP, "speed clamp"),
        ]
        .into_iter()
        .filter(|(f, _)| self.stabilization_flags & f != 0)
        .map(|(_, r)| r)
        .collect()
    }
}

#[derive(Debug, Clone, Copy)]
struct StepStabilizationOverrides {
    pressure_ramp_scale: f64,
    damping_cap: f64,
    rayleigh_extra: f64,
    bend_boost: f64,
    disp_scale: f64,
    seam_gap_scale: f64,
}

impl Default for StepStabilizationOverrides {
    fn default() -> Self {
        Self {
            pressure_ramp_scale: 1.0,
            damping_cap: 1.0,
            rayleigh_extra: 0.0,
            bend_boost: 1.0,
            disp_scale: 1.0,
            seam_gap_scale: 1.0,
        }
    }
}

#[derive(Debug, Clone)]
struct StepHealthMetrics {
    is_finite: bool,
    max_strain_pct: f64,
    intersection_count: usize,
    /// (chamber_id, volume_liters, effective_pressure_pa)
    chamber_vols: Vec<(i32, f64, f64)>,
}

impl StepHealthMetrics {
    fn crumple_score(&self) -> f64 {
        if !self.is_finite {
            return 1e9;
        }
        (self.intersection_count as f64) * 1.0 + (self.max_strain_pct - 25.0).max(0.0) * 0.05
    }
}

#[derive(Clone)]
struct SolverCheckpoint {
    positions: Vec<f64>,
    prev_positions: Vec<f64>,
    contact_detect_positions: Vec<f64>,
    ogc_state: OgcState,
    contact_side_memory: ContactSideMemory,
    contact_candidates: Vec<ContactCandidate>,
    velocities: Vec<f64>,
    tri_tension_n_per_cm: Vec<f64>,
    tri_util: Vec<f64>,
    stitch_tension_n_per_cm: Vec<f64>,
    edge_tension_n_per_cm: Vec<f64>,
    effective_pressures_pa: Vec<(i32, f64)>,
    chamber_gas: Vec<(i32, ChamberGasState)>,
    reservoir: ReservoirState,
    press_plate_y: f64,
    press_plate_vel: f64,
    step_count: usize,
    sim_time_s: f64,
    had_contacts_last_step: bool,
    contact_was_allowed: bool,
    ogc_saturated_last_frame: bool,
    ogc_redetect_count: usize,
}

pub struct InflatableSolver {
    method: SolverMethod,
    pub mesh: SimMesh,
    pub material: FabricMaterial,
    pub(crate) mat_table: MaterialTable,
    pub vert_util: Vec<f64>,
    tri_util: Vec<f64>,
    pub settings: SimSettings,
    pub positions: Vec<f64>,
    pub prev_positions: Vec<f64>,
    pressure_positions: Vec<f64>,
    multi_weld_groups: Vec<Vec<usize>>,
    pub velocities: Vec<f64>,
    pub forces: Vec<f64>,
    pub vert_normals: Vec<f64>,
    pub true_mass: Vec<f64>,
    base_inv_mass: Vec<f64>,
    pub inv_mass: Vec<f64>,
    pub bound_weights: Vec<BoundWeight>,
    pub base_target_positions: Vec<f64>,
    pub target_pressures_pa: HashMap<i32, f64>,
    pub effective_pressures_pa: HashMap<i32, f64>,
    pub chamber_gas: HashMap<i32, ChamberGasState>,
    pub reservoir: ReservoirState,
    last_setpoint_pa: HashMap<i32, f64>,

    // Isotropic fallback edge XPBD buffers
    edge_stiffness: Vec<f64>,
    edge_lambda: Vec<f64>,
    edge_comp_lambda: Vec<f64>,
    pub edge_tension_n_per_cm: Vec<f64>,

    // Woven orthotropic per-triangle XPBD buffers packed per triangle:
    // [lambda_u, comp_u, lambda_v, comp_v, lambda_s, lock_s]
    pub(crate) tri_lambdas: Vec<[f64; 6]>,
    pub tri_tension_n_per_cm: Vec<f64>,

    // Seam stitch XPBD buffers
    stitch_lambda: Vec<f64>,
    pub stitch_tension_n_per_cm: Vec<f64>,

    // Strain & visualization buffers
    pub vert_strain: Vec<f64>,
    pub vert_tension_n_per_cm: Vec<f64>,

    // Spatial hash, XPBD Signorini contacts, persistent side memory & OGC bounds
    contact_detect_positions: Vec<f64>,
    ogc_state: OgcState,
    ogc_mom: Vec<[f64; 3]>,
    ogc_react: Vec<[f64; 3]>,
    contact_side_memory: ContactSideMemory,
    contact_candidates: Vec<ContactCandidate>,
    contacts: Vec<ContactConstraint>,
    contact_vert_deg: Vec<f64>,
    contact_deltas: Vec<[f64; 3]>,
    contact_touched: Vec<usize>,
    pub vert_contact_force: Vec<[f64; 3]>,
    vert_contact_pressure_scratch: Vec<f64>,
    pub last_total_contact_force_n: f64,
    pub last_max_contact_pressure_kpa: f64,
    pub last_max_penetration_mm: f64,
    pub last_active_contact_count: usize,
    pub ogc_bounds_enabled: bool,
    pub global_clamps_enabled: bool,
    pub ogc_redetect_count: usize,
    contact_was_allowed: bool,
    ogc_saturated_last_frame: bool,
    tri_aabb: Vec<f64>,
    spatial_hash: FlatSpatialHash,
    edge_aabb: Vec<f64>,
    edge_spatial_hash: FlatSpatialHash,
    had_contacts_last_step: bool,

    // Floor & press plate
    pub floor_y: f64,
    pub press_plate_y: f64,
    press_plate_vel: f64,
    pub plate_cx: f64,
    pub plate_cz: f64,
    pub plate_unloaded_height_m: f64,
    pub last_plate_force_n: f64,
    pub last_plate_contact_area_m2: f64,

    // Reference bend axis
    init_upper_axis: [f64; 3],
    init_lower_axis: [f64; 3],

    pub step_count: usize,
    seam_close_steps: usize,
    init_max_seam_gap: f64,
    has_holes: bool,
    pub sim_time_s: f64,
    pub last_step_ms: f64,
    cached_overlap_liters: f64,

    // Startup over-damping / smooth ramp stabilization (Option A)
    pub startup_stabilization_enabled: bool,
    // Crumple detection & adaptive checkpoint backtracking (Option B)
    pub adaptive_backtracking_enabled: bool,
    // Include live spatial-hash mesh self/inter-piece intersection detection in backtracking
    pub intersection_backtracking_enabled: bool,
    pub backtrack_count: usize,
    pub last_step_backtracked: bool,
    recovery_cooldown_steps: usize,
    stab_flags: u32,
    attempt_clamp_flags: u32,
    residual_scratch: Vec<f64>,
    last_convergence_residual: f64,
    last_inv_mass_scale: f64,
    last_health: StepHealthMetrics,
    chamber_ids_scratch: Vec<i32>,
    plate_touched_scratch: Vec<bool>,
    floor_pen_scratch: Vec<f64>,
    stitch_mw_nodes: Vec<(usize, usize)>,
    num_multiway_nodes: usize,
    failure_kernel: FailureAvgKernel,
    last_sub_tri_hash_valid: bool,
    checkpoint_scratch: SolverCheckpoint,
    newton_state: Option<newton_ipc::NewtonState>,
}

impl InflatableSolver {
    pub fn new(project: &InflatableProject) -> Self {
        let mesh = build_sim_mesh(project);
        let n_v = mesh.num_vertices;
        let n_t = mesh.num_triangles;
        let n_e = mesh.cloth_edges.len();
        let n_s = mesh.seam_stitches.len();

        let positions = mesh.init_positions.clone();
        let prev_positions = positions.clone();
        let contact_detect_positions = positions.clone();
        let avg_edge_init = mesh.avg_edge_length_m.max(1e-5);
        let d_init = enforcement_thickness_m(&project.material, avg_edge_init);
        let rq_init = capture_radius_m(d_init, avg_edge_init);
        let ogc_state = OgcState::new(n_v, OGC_GAMMA * rq_init);
        let mut base_target_positions = positions.clone();
        for (&v, t) in mesh
            .base_stabilize_vertices
            .iter()
            .zip(mesh.base_pin_targets())
        {
            base_target_positions[v * 3..v * 3 + 3].copy_from_slice(&t);
        }
        let velocities = vec![0.0; n_v * 3];
        let forces = vec![0.0; n_v * 3];
        let vert_normals = vec![0.0; n_v * 3];

        // Scale-invariant effective nodal mass:
        // - Quasi-static CAD mode (default): 120× inertial scaling for fast, stable static convergence
        // - True-Time Dynamics mode (toggleable): 30× inertial scaling (4× lighter -> 2× wave speed,
        //   paired with 2× substeps to preserve exact XPBD convergence N_sub * sqrt(m) = const)
        let mat_table = MaterialTable::build(project, &mesh);
        let scale_ref = (mesh.avg_edge_length_m / 0.03).clamp(0.01, 1.0);
        let (mass_mult, min_eff_mass) = if project.sim_settings.true_time_dynamics {
            (30.0, (0.0085 * scale_ref).max(0.0012))
        } else {
            (120.0, (0.035 * scale_ref).max(0.005))
        };
        let true_mass = mat_table.vert_true_mass.clone();
        let inv_mass: Vec<f64> = true_mass
            .iter()
            .map(|&tm| 1.0 / (tm * mass_mult).max(min_eff_mass))
            .collect();

        let edge_stiffness = isotropic_edge_stiffness(&mesh, &project.material, &mat_table);

        // Detect large initially open dart/cutout seams (> 3 cm) so stitches zip closed for a few
        // zero-pressure steps before pressure ramps up (prevents open-hole thrust jets & frame-1 shock).
        let mut init_max_seam_gap = 0.0_f64;
        for st in &mesh.seam_stitches {
            let (a, b) = (st.v_a * 3, st.v_b * 3);
            let d = ((positions[b] - positions[a]).powi(2)
                + (positions[b + 1] - positions[a + 1]).powi(2)
                + (positions[b + 2] - positions[a + 2]).powi(2))
            .sqrt();
            init_max_seam_gap = init_max_seam_gap.max(d);
        }
        let has_holes = project
            .pieces
            .iter()
            .any(|p| p.holes.as_ref().is_some_and(|h| !h.is_empty()));
        let startup_stabilization_enabled = true;
        let adaptive_backtracking_enabled = true;
        let step_close_m = (mesh.avg_edge_length_m * 0.9).clamp(0.008, 0.022);
        let seam_close_steps: usize =
            if (has_holes && init_max_seam_gap > 0.03) || init_max_seam_gap > 0.05 {
                ((init_max_seam_gap / step_close_m).ceil() as usize).clamp(6, 24)
            } else {
                0
            };

        let mut target_pressures_pa = HashMap::new();
        let mut effective_pressures_pa = HashMap::new();
        let mut chamber_gas = HashMap::new();
        let mut last_setpoint_pa = HashMap::new();
        let reservoir = ReservoirState::from_settings(
            project.sim_settings.reservoir_pressure_kpa * 1000.0,
            project.sim_settings.reservoir_volume_l,
            project.sim_settings.compressor_flow_lpm,
        );
        let valve_tau_s = project
            .sim_settings
            .valve_response_ms
            .unwrap_or(0.0)
            .max(0.0)
            * 1e-3;
        let reg_flow_lim = project.sim_settings.regulated_flow_limited;
        for ch in &project.chambers {
            let pa = ch.pressure_kpa.clamp(-95.0, 2000.0) * 1000.0;
            target_pressures_pa.insert(ch.id, pa);
            last_setpoint_pa.insert(ch.id, pa);
            let init_p = if seam_close_steps > 0 || (reg_flow_lim && !ch.sealed) {
                0.0
            } else if startup_stabilization_enabled {
                pa * 0.08
            } else {
                pa * 0.25
            };
            effective_pressures_pa.insert(ch.id, init_p);
            let mut gas = ChamberGasState::from_chamber(
                ch.sealed,
                ch.valve_orifice_mm,
                ch.hose_inner_diam_mm,
                ch.hose_length_m,
            );
            gas.leak_diam_m = mat_table.chamber_leak_diam_m(project, &mesh, ch.id);
            gas.surface_area_m2 = MaterialTable::chamber_surface_area_m2(&mesh, ch.id);
            gas.valve_tau_s = valve_tau_s;
            gas.regulated_flow_limited = reg_flow_lim;
            gas.reg_setpoint_pa = pa;
            chamber_gas.insert(ch.id, gas);
        }

        let mut min_y = f64::INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        let mut sum_x = 0.0;
        let mut sum_z = 0.0;
        for i in 0..n_v {
            sum_x += positions[i * 3];
            let y = positions[i * 3 + 1];
            sum_z += positions[i * 3 + 2];
            min_y = min_y.min(y);
            max_y = max_y.max(y);
        }
        let (plate_cx, plate_cz) = if n_v > 0 {
            (sum_x / n_v as f64, sum_z / n_v as f64)
        } else {
            (0.0, 0.0)
        };
        let floor_y = if min_y.is_finite() {
            min_y - 0.004 - project.sim_settings.floor_offset_cm.max(0.0) * 0.01
        } else {
            -0.1
        };
        let press_plate_y = if max_y.is_finite() {
            max_y + 0.012
        } else {
            0.2
        };
        let plate_unloaded_height_m = if max_y.is_finite() && min_y.is_finite() {
            (max_y - floor_y).max(0.0)
        } else {
            0.0
        };

        let init_upper_axis = compute_role_axis(&mesh, &positions, BendRole::Upper);
        let init_lower_axis = compute_role_axis(&mesh, &positions, BendRole::Lower);

        // Precompute multi-vertex seam weld groups (2+ stitched vertices) so Step 1 can evaluate
        // watertight pressure normals without any sub-mm XPBD seam-slit force leak.
        let mut group_map: HashMap<usize, Vec<usize>> = HashMap::new();
        for (vi, &gid) in mesh.weld_group.iter().enumerate() {
            group_map.entry(gid).or_default().push(vi);
        }
        let mut multi_weld_groups: Vec<Vec<usize>> =
            group_map.into_values().filter(|g| g.len() >= 2).collect();
        multi_weld_groups.sort_unstable_by_key(|g| g[0]);
        let pressure_positions = positions.clone();

        let checkpoint_scratch = SolverCheckpoint {
            positions: positions.clone(),
            prev_positions: prev_positions.clone(),
            contact_detect_positions: contact_detect_positions.clone(),
            ogc_state: ogc_state.clone(),
            contact_side_memory: ContactSideMemory::new(),
            contact_candidates: Vec::new(),
            velocities: velocities.clone(),
            tri_tension_n_per_cm: vec![0.0; n_t],
            tri_util: vec![0.0; n_t],
            stitch_tension_n_per_cm: vec![0.0; n_s],
            edge_tension_n_per_cm: vec![0.0; n_e],
            effective_pressures_pa: effective_pressures_pa
                .iter()
                .map(|(&k, &v)| (k, v))
                .collect(),
            chamber_gas: chamber_gas.iter().map(|(&k, &v)| (k, v)).collect(),
            reservoir,
            press_plate_y,
            press_plate_vel: 0.0,
            step_count: 0,
            sim_time_s: 0.0,
            had_contacts_last_step: false,
            contact_was_allowed: false,
            ogc_saturated_last_frame: false,
            ogc_redetect_count: 0,
        };
        let last_health = StepHealthMetrics {
            is_finite: true,
            max_strain_pct: 0.0,
            intersection_count: 0,
            chamber_vols: Vec::with_capacity(mesh.chamber_surfaces.len()),
        };
        let mut chamber_ids_scratch: Vec<i32> = target_pressures_pa.keys().copied().collect();
        chamber_ids_scratch.sort_unstable();

        // Map each multi-way (3+ piece) stitch endpoint to a per-(seam_idx, vertex) force node
        // so resultant seam force sums only sibling stitches within the SAME seam (never double-
        // counting lens tips where two distinct 3-way seams share a corner vertex).
        let mut mw_map: HashMap<(usize, usize), usize> = HashMap::new();
        let mut stitch_mw_nodes: Vec<(usize, usize)> = Vec::with_capacity(n_s);
        for st in &mesh.seam_stitches {
            if st.stiffness_scale < 0.99 {
                let next_a = mw_map.len();
                let na = *mw_map.entry((st.seam_idx, st.v_a)).or_insert(next_a);
                let next_b = mw_map.len();
                let nb = *mw_map.entry((st.seam_idx, st.v_b)).or_insert(next_b);
                stitch_mw_nodes.push((na, nb));
            } else {
                stitch_mw_nodes.push((0, 0));
            }
        }
        let num_multiway_nodes = mw_map.len();
        let failure_kernel = FailureAvgKernel::build(&mesh);

        let mut solver = Self {
            mesh,
            material: project.material.clone(),
            mat_table,
            vert_util: vec![0.0; n_v],
            tri_util: vec![0.0; n_t],
            settings: project.sim_settings.clone(),
            positions,
            prev_positions,
            pressure_positions,
            multi_weld_groups,
            velocities,
            forces,
            vert_normals,
            true_mass,
            base_inv_mass: inv_mass.clone(),
            inv_mass,
            bound_weights: Vec::new(),
            base_target_positions,
            target_pressures_pa,
            effective_pressures_pa,
            chamber_gas,
            reservoir,
            last_setpoint_pa,
            edge_stiffness,
            edge_lambda: vec![0.0; n_e],
            edge_comp_lambda: vec![0.0; n_e],
            edge_tension_n_per_cm: vec![0.0; n_e],
            tri_lambdas: vec![[0.0; 6]; n_t],
            tri_tension_n_per_cm: vec![0.0; n_t],
            stitch_lambda: vec![0.0; n_s],
            stitch_tension_n_per_cm: vec![0.0; n_s],
            vert_strain: vec![0.0; n_v],
            vert_tension_n_per_cm: vec![0.0; n_v],
            tri_aabb: vec![0.0; n_t * 6],
            contact_detect_positions,
            ogc_state,
            ogc_mom: vec![[0.0; 3]; n_v],
            ogc_react: vec![[0.0; 3]; n_v],
            contact_side_memory: ContactSideMemory::new(),
            contact_candidates: Vec::with_capacity(n_v),
            contacts: Vec::with_capacity(n_v),
            contact_vert_deg: vec![0.0; n_v],
            contact_deltas: vec![[0.0; 3]; n_v],
            contact_touched: Vec::with_capacity(n_v),
            vert_contact_force: vec![[0.0; 3]; n_v],
            vert_contact_pressure_scratch: vec![0.0; n_v],
            last_total_contact_force_n: 0.0,
            last_max_contact_pressure_kpa: 0.0,
            last_max_penetration_mm: 0.0,
            last_active_contact_count: 0,
            ogc_bounds_enabled: true,
            global_clamps_enabled: false,
            ogc_redetect_count: 0,
            contact_was_allowed: false,
            ogc_saturated_last_frame: false,
            spatial_hash: FlatSpatialHash::new(n_t),
            edge_aabb: vec![0.0; n_e * 6],
            edge_spatial_hash: FlatSpatialHash::new(n_e),
            had_contacts_last_step: false,
            floor_y,
            press_plate_y,
            press_plate_vel: 0.0,
            plate_cx,
            plate_cz,
            plate_unloaded_height_m,
            last_plate_force_n: 0.0,
            last_plate_contact_area_m2: 0.0,
            init_upper_axis,
            init_lower_axis,
            step_count: 0,
            seam_close_steps,
            init_max_seam_gap,
            has_holes,
            sim_time_s: 0.0,
            last_step_ms: 0.0,
            cached_overlap_liters: 0.0,
            startup_stabilization_enabled,
            adaptive_backtracking_enabled,
            intersection_backtracking_enabled: true,
            backtrack_count: 0,
            last_step_backtracked: false,
            recovery_cooldown_steps: 0,
            stab_flags: 0,
            attempt_clamp_flags: 0,
            residual_scratch: vec![0.0; n_v * 3],
            last_convergence_residual: 0.0,
            last_inv_mass_scale: 1.0,
            method: SolverMethod::Xpbd,
            last_health,
            chamber_ids_scratch,
            plate_touched_scratch: vec![false; n_v],
            floor_pen_scratch: vec![0.0; n_v],
            stitch_mw_nodes,
            num_multiway_nodes,
            failure_kernel,
            last_sub_tri_hash_valid: false,
            checkpoint_scratch,
            newton_state: None,
        };
        solver.rebuild_bound_weights(&project.weights);
        solver.compute_vertex_normals();
        solver.cached_overlap_liters = solver.compute_chamber_overlap_liters();
        solver.last_health = solver.evaluate_health(false);
        solver
    }

    pub fn rebuild_bound_weights(&mut self, weights: &[MountedWeight]) {
        self.bound_weights.clear();
        for w in weights {
            let Some(range) = self
                .mesh
                .piece_ranges
                .iter()
                .find(|r| r.piece_id == w.piece_id)
            else {
                continue;
            };
            if range.vert_start >= range.vert_end {
                continue;
            }
            let u_t = w.x * 0.01;
            let v_t = w.y * 0.01;
            let r_m = w.radius_cm.clamp(0.2, 30.0) * 0.01;
            let r_sq = r_m * r_m;

            let mut bindings: Vec<(usize, f64)> = Vec::new();
            let mut best_v = range.vert_start;
            let mut best_d2 = f64::INFINITY;
            for vi in range.vert_start..range.vert_end {
                let du = self.mesh.rest_uv[vi * 2] - u_t;
                let dv = self.mesh.rest_uv[vi * 2 + 1] - v_t;
                let d2 = du * du + dv * dv;
                if d2 < best_d2 {
                    best_d2 = d2;
                    best_v = vi;
                }
                if d2 <= r_sq {
                    let wt = 0.25 + 0.75 * (1.0 - d2 / r_sq);
                    bindings.push((vi, wt));
                }
            }
            if bindings.is_empty() {
                bindings.push((best_v, 1.0));
            } else {
                let sum: f64 = bindings.iter().map(|&(_, wt)| wt).sum();
                if sum > 1e-12 {
                    for (_, wt) in &mut bindings {
                        *wt /= sum;
                    }
                }
            }

            let mut init_pos_m = [0.0; 3];
            for &(vi, wt) in &bindings {
                init_pos_m[0] += self.mesh.init_positions[vi * 3] * wt;
                init_pos_m[1] += self.mesh.init_positions[vi * 3 + 1] * wt;
                init_pos_m[2] += self.mesh.init_positions[vi * 3 + 2] * wt;
            }
            self.bound_weights.push(BoundWeight {
                id: w.id.clone(),
                name: w.name.clone(),
                mass_kg: w.mass_kg.max(0.0),
                radius_m: r_m,
                enabled: w.enabled,
                bindings,
                init_pos_m,
            });
        }

        // Recompute effective inverse masses including mounted payload inertia
        let n_v = self.mesh.num_vertices;
        let mut extra_mass = vec![0.0_f64; n_v];
        for bw in &self.bound_weights {
            if !bw.enabled || bw.mass_kg <= 0.0 {
                continue;
            }
            for &(vi, wt) in &bw.bindings {
                extra_mass[vi] += bw.mass_kg * wt;
            }
        }
        for (i, &em) in extra_mass.iter().enumerate().take(n_v) {
            let base_im = self.base_inv_mass[i];
            if base_im <= 0.0 {
                self.inv_mass[i] = 0.0;
            } else {
                let base_m = 1.0 / base_im;
                self.inv_mass[i] = 1.0 / (base_m + em);
            }
        }
    }

    pub fn weight_centroid_3d(&self, bw: &BoundWeight) -> [f64; 3] {
        let mut c = [0.0; 3];
        for &(vi, wt) in &bw.bindings {
            c[0] += self.positions[vi * 3] * wt;
            c[1] += self.positions[vi * 3 + 1] * wt;
            c[2] += self.positions[vi * 3 + 2] * wt;
        }
        c
    }

    pub fn compute_chamber_volume_m3(&self, cid: i32) -> f64 {
        let pos = &self.positions;
        for surf in &self.mesh.chamber_surfaces {
            if surf.chamber_id != cid {
                continue;
            }
            let mut vol_m3 = 0.0;
            for tri in surf.triangles.as_chunks::<3>().0 {
                let (a, b, c) = (tri[0] * 3, tri[1] * 3, tri[2] * 3);
                let (ax, ay, az) = (pos[a], pos[a + 1], pos[a + 2]);
                let (bx, by, bz) = (pos[b], pos[b + 1], pos[b + 2]);
                let (cx, cy, cz) = (pos[c], pos[c + 1], pos[c + 2]);
                vol_m3 += (ax * (by * cz - bz * cy)
                    + ay * (bz * cx - bx * cz)
                    + az * (bx * cy - by * cx))
                    / 6.0;
            }
            return vol_m3.abs();
        }
        0.0
    }

    pub fn set_chamber_sealed(&mut self, cid: i32, sealed: bool) {
        let vol_m3 = self.compute_chamber_volume_m3(cid);
        let eff_pa = self
            .effective_pressures_pa
            .get(&cid)
            .copied()
            .unwrap_or(0.0);
        let gas = self
            .chamber_gas
            .entry(cid)
            .or_insert_with(|| ChamberGasState::from_chamber(sealed, 2.0, 4.0, 1.0));
        if sealed && (!gas.sealed || !gas.mass_initialized) && vol_m3 > 1e-6 {
            gas.air_mass_kg = air_mass_from_pv(eff_pa, vol_m3);
            gas.temp_k = T_AIR_K;
            gas.last_volume_m3 = vol_m3;
            gas.mass_initialized = true;
        }
        gas.sealed = sealed;
        if !sealed {
            gas.valve = ValveAction::Closed;
            gas.last_flow_kg_s = 0.0;
        }
    }

    pub fn set_chamber_valve(&mut self, cid: i32, action: ValveAction) {
        let vol_m3 = self.compute_chamber_volume_m3(cid);
        let eff_pa = self
            .effective_pressures_pa
            .get(&cid)
            .copied()
            .unwrap_or(0.0);
        let gas = self
            .chamber_gas
            .entry(cid)
            .or_insert_with(|| ChamberGasState::from_chamber(false, 2.0, 4.0, 1.0));
        if action != ValveAction::Closed {
            if (!gas.sealed || !gas.mass_initialized) && vol_m3 > 1e-6 {
                gas.air_mass_kg = air_mass_from_pv(eff_pa, vol_m3);
                gas.temp_k = T_AIR_K;
                gas.last_volume_m3 = vol_m3;
                gas.mass_initialized = true;
            }
            gas.sealed = true;
        }
        gas.valve = action;
    }

    fn recompute_base_masses(&mut self) {
        let n_v = self.mesh.num_vertices;
        let scale_ref = (self.mesh.avg_edge_length_m / 0.03).clamp(0.01, 1.0);
        let (mass_mult, min_eff_mass) = if self.settings.true_time_dynamics {
            (30.0, (0.0085 * scale_ref).max(0.0012))
        } else {
            (120.0, (0.035 * scale_ref).max(0.005))
        };
        for i in 0..n_v {
            let tm = self.mat_table.vert_true_mass[i];
            self.true_mass[i] = tm;
            let eff_m = (tm * mass_mult).max(min_eff_mass);
            self.base_inv_mass[i] = 1.0 / eff_m;
        }
    }

    pub fn update_live_parameters(&mut self, project: &InflatableProject) {
        let new_table = MaterialTable::build(project, &self.mesh);
        let dyn_changed = self.settings.true_time_dynamics
            != project.sim_settings.true_time_dynamics
            || new_table
                .vert_true_mass
                .iter()
                .zip(&self.mat_table.vert_true_mass)
                .any(|(a, b)| (a - b).abs() > 1e-12);
        let prev_plate_enabled = self.settings.press_plate_enabled;
        self.mat_table = new_table;
        self.material = project.material.clone();
        self.settings = project.sim_settings.clone();
        if self.settings.press_plate_enabled && !prev_plate_enabled && self.mesh.num_vertices > 0 {
            let n_v = self.mesh.num_vertices;
            let mut sx = 0.0;
            let mut sz = 0.0;
            let mut max_y = f64::NEG_INFINITY;
            for i in 0..n_v {
                sx += self.positions[i * 3];
                max_y = max_y.max(self.positions[i * 3 + 1]);
                sz += self.positions[i * 3 + 2];
            }
            self.plate_cx = sx / n_v as f64;
            self.plate_cz = sz / n_v as f64;
            if max_y.is_finite() {
                self.plate_unloaded_height_m = (max_y - self.floor_y).max(0.0);
                self.press_plate_y = max_y + 0.004;
                self.press_plate_vel = 0.0;
            }
        }
        self.reservoir.sync_settings(
            project.sim_settings.reservoir_pressure_kpa * 1000.0,
            project.sim_settings.reservoir_volume_l,
            project.sim_settings.compressor_flow_lpm,
        );
        let valve_tau_s = project
            .sim_settings
            .valve_response_ms
            .unwrap_or(0.0)
            .max(0.0)
            * 1e-3;
        let reg_flow_lim = project.sim_settings.regulated_flow_limited;
        if dyn_changed {
            self.recompute_base_masses();
        }
        for ch in &project.chambers {
            let pa = ch.pressure_kpa.clamp(-95.0, 2000.0) * 1000.0;
            let vol_m3 = self.compute_chamber_volume_m3(ch.id);
            let cur_eff = self
                .effective_pressures_pa
                .get(&ch.id)
                .copied()
                .unwrap_or(0.0);
            let leak_diam_m = self
                .mat_table
                .chamber_leak_diam_m(project, &self.mesh, ch.id);
            let surf_area_m2 = MaterialTable::chamber_surface_area_m2(&self.mesh, ch.id);
            let gas = self.chamber_gas.entry(ch.id).or_insert_with(|| {
                ChamberGasState::from_chamber(
                    ch.sealed,
                    ch.valve_orifice_mm,
                    ch.hose_inner_diam_mm,
                    ch.hose_length_m,
                )
            });
            gas.orifice_diam_m = (ch.valve_orifice_mm * 1e-3).clamp(1e-4, 0.05);
            gas.hose_diam_m = (ch.hose_inner_diam_mm * 1e-3).clamp(2e-4, 0.10);
            gas.hose_len_m = ch.hose_length_m.clamp(0.01, 50.0);
            gas.leak_diam_m = leak_diam_m;
            gas.surface_area_m2 = surf_area_m2;
            gas.valve_tau_s = valve_tau_s;
            gas.regulated_flow_limited = reg_flow_lim;
            gas.reg_setpoint_pa = pa;
            let prev_sp = self.last_setpoint_pa.insert(ch.id, pa).unwrap_or(pa);
            if ch.sealed && !gas.sealed {
                if vol_m3 > 1e-6 {
                    gas.air_mass_kg = air_mass_from_pv(cur_eff, vol_m3);
                    gas.temp_k = T_AIR_K;
                    gas.last_volume_m3 = vol_m3;
                    gas.mass_initialized = true;
                }
                gas.sealed = true;
            } else if !ch.sealed && gas.sealed {
                gas.sealed = false;
                gas.valve = ValveAction::Closed;
                gas.last_flow_kg_s = 0.0;
                self.target_pressures_pa.insert(ch.id, pa);
            } else if ch.sealed {
                // Only adjust trapped air mass when the user explicitly changes the setpoint
                // (not when live sealed pressure drifts from compression or valve hold).
                if gas.valve == ValveAction::Closed && (pa - prev_sp).abs() > 1.0 && vol_m3 > 1e-6 {
                    gas.air_mass_kg = air_mass_from_pv(pa, vol_m3);
                    gas.temp_k = T_AIR_K;
                    gas.last_volume_m3 = vol_m3;
                    gas.mass_initialized = true;
                    self.effective_pressures_pa.insert(ch.id, pa);
                    self.target_pressures_pa.insert(ch.id, pa);
                }
            } else {
                self.target_pressures_pa.insert(ch.id, pa);
            }
            self.effective_pressures_pa.entry(ch.id).or_insert(0.0);
        }
        self.edge_stiffness = isotropic_edge_stiffness(&self.mesh, &self.material, &self.mat_table);
        self.chamber_ids_scratch.clear();
        self.chamber_ids_scratch
            .extend(self.target_pressures_pa.keys().copied());
        self.chamber_ids_scratch.sort_unstable();
        self.rebuild_bound_weights(&project.weights);
    }

    pub fn method(&self) -> SolverMethod {
        self.method
    }

    pub fn set_method(&mut self, method: SolverMethod) {
        self.method = method;
    }

    pub fn set_stabilization_modes(
        &mut self,
        startup_stabilization: bool,
        adaptive_backtracking: bool,
    ) {
        self.startup_stabilization_enabled = startup_stabilization;
        self.adaptive_backtracking_enabled = adaptive_backtracking;
        let step_close_m = (self.mesh.avg_edge_length_m * 0.9).clamp(0.008, 0.022);
        self.seam_close_steps =
            if (self.has_holes && self.init_max_seam_gap > 0.03) || self.init_max_seam_gap > 0.05 {
                ((self.init_max_seam_gap / step_close_m).ceil() as usize).clamp(6, 24)
            } else {
                0
            };
        if self.step_count == 0 {
            for (&cid, &tgt) in &self.target_pressures_pa {
                let init_p = if self.seam_close_steps > 0 {
                    0.0
                } else if self.startup_stabilization_enabled {
                    tgt * 0.08
                } else {
                    tgt * 0.25
                };
                self.effective_pressures_pa.insert(cid, init_p);
            }
            self.last_health = self.evaluate_health(false);
        }
    }

    pub fn set_ogc_bounds_enabled(&mut self, enabled: bool) {
        self.ogc_bounds_enabled = enabled;
        self.global_clamps_enabled = !enabled;
    }

    fn save_checkpoint(&mut self) {
        self.checkpoint_scratch
            .positions
            .copy_from_slice(&self.positions);
        self.checkpoint_scratch
            .prev_positions
            .copy_from_slice(&self.prev_positions);
        self.checkpoint_scratch
            .contact_detect_positions
            .copy_from_slice(&self.contact_detect_positions);
        self.checkpoint_scratch.ogc_state.copy_from(&self.ogc_state);
        self.checkpoint_scratch.contact_side_memory = self.contact_side_memory.clone();
        self.checkpoint_scratch.contact_candidates.clear();
        self.checkpoint_scratch
            .contact_candidates
            .extend_from_slice(&self.contact_candidates);
        self.checkpoint_scratch
            .velocities
            .copy_from_slice(&self.velocities);
        self.checkpoint_scratch
            .tri_tension_n_per_cm
            .copy_from_slice(&self.tri_tension_n_per_cm);
        self.checkpoint_scratch
            .tri_util
            .copy_from_slice(&self.tri_util);
        self.checkpoint_scratch
            .stitch_tension_n_per_cm
            .copy_from_slice(&self.stitch_tension_n_per_cm);
        self.checkpoint_scratch
            .edge_tension_n_per_cm
            .copy_from_slice(&self.edge_tension_n_per_cm);
        self.checkpoint_scratch.effective_pressures_pa.clear();
        self.checkpoint_scratch
            .effective_pressures_pa
            .extend(self.effective_pressures_pa.iter().map(|(&k, &v)| (k, v)));
        self.checkpoint_scratch.chamber_gas.clear();
        self.checkpoint_scratch
            .chamber_gas
            .extend(self.chamber_gas.iter().map(|(&k, &v)| (k, v)));
        self.checkpoint_scratch.reservoir = self.reservoir;
        self.checkpoint_scratch.press_plate_y = self.press_plate_y;
        self.checkpoint_scratch.press_plate_vel = self.press_plate_vel;
        self.checkpoint_scratch.step_count = self.step_count;
        self.checkpoint_scratch.sim_time_s = self.sim_time_s;
        self.checkpoint_scratch.had_contacts_last_step = self.had_contacts_last_step;
        self.checkpoint_scratch.contact_was_allowed = self.contact_was_allowed;
        self.checkpoint_scratch.ogc_saturated_last_frame = self.ogc_saturated_last_frame;
        self.checkpoint_scratch.ogc_redetect_count = self.ogc_redetect_count;
    }

    fn restore_checkpoint(&mut self) {
        self.positions
            .copy_from_slice(&self.checkpoint_scratch.positions);
        self.prev_positions
            .copy_from_slice(&self.checkpoint_scratch.prev_positions);
        self.contact_detect_positions
            .copy_from_slice(&self.checkpoint_scratch.contact_detect_positions);
        self.ogc_state.copy_from(&self.checkpoint_scratch.ogc_state);
        self.ogc_mom.fill([0.0; 3]);
        self.ogc_react.fill([0.0; 3]);
        self.contact_side_memory = self.checkpoint_scratch.contact_side_memory.clone();
        self.contact_candidates.clear();
        self.contact_candidates
            .extend_from_slice(&self.checkpoint_scratch.contact_candidates);
        self.velocities
            .copy_from_slice(&self.checkpoint_scratch.velocities);
        self.tri_tension_n_per_cm
            .copy_from_slice(&self.checkpoint_scratch.tri_tension_n_per_cm);
        self.tri_util
            .copy_from_slice(&self.checkpoint_scratch.tri_util);
        self.stitch_tension_n_per_cm
            .copy_from_slice(&self.checkpoint_scratch.stitch_tension_n_per_cm);
        self.edge_tension_n_per_cm
            .copy_from_slice(&self.checkpoint_scratch.edge_tension_n_per_cm);
        self.effective_pressures_pa.clear();
        for &(k, v) in &self.checkpoint_scratch.effective_pressures_pa {
            self.effective_pressures_pa.insert(k, v);
        }
        self.chamber_gas.clear();
        for &(k, v) in &self.checkpoint_scratch.chamber_gas {
            self.chamber_gas.insert(k, v);
        }
        self.reservoir = self.checkpoint_scratch.reservoir;
        self.press_plate_y = self.checkpoint_scratch.press_plate_y;
        self.press_plate_vel = self.checkpoint_scratch.press_plate_vel;
        self.step_count = self.checkpoint_scratch.step_count;
        self.sim_time_s = self.checkpoint_scratch.sim_time_s;
        self.had_contacts_last_step = self.checkpoint_scratch.had_contacts_last_step;
        self.contact_was_allowed = self.checkpoint_scratch.contact_was_allowed;
        self.ogc_saturated_last_frame = self.checkpoint_scratch.ogc_saturated_last_frame;
        self.ogc_redetect_count = self.checkpoint_scratch.ogc_redetect_count;
    }

    /// Fast O(E) spatial-hash edge-pierces-triangle intersection counter (skips shared/seam weld groups).
    pub fn count_mesh_intersections_fast(&mut self) -> usize {
        self.count_mesh_intersections_internal(false)
    }

    pub(crate) fn count_mesh_intersections_for_mesh_material(
        mesh: &SimMesh,
        material: &FabricMaterial,
        pos: &[f64],
    ) -> usize {
        let n_t = mesh.num_triangles;
        let n_e = mesh.cloth_edges.len();
        if n_t == 0 || n_e == 0 {
            return 0;
        }
        let avg_edge = mesh.avg_edge_length_m.max(1e-5);
        let d_contact = enforcement_thickness_m(material, avg_edge);
        let cell = (avg_edge * 1.5).max(d_contact * 4.0);
        let mut sh = FlatSpatialHash::new(n_t);
        let mut tri_aabb = vec![0.0_f64; n_t * 6];
        sh.build_tris(
            pos,
            &mesh.triangles,
            &mut tri_aabb,
            cell,
            d_contact * 0.5 + 1e-4,
        );
        count_mesh_intersections_with_hash(mesh, pos, &tri_aabb, &sh, cell)
    }

    /// Per-vertex flags: vertex belongs to an edge or triangle in a non-adjacent edge-triangle intersection.
    pub fn mesh_intersection_vertex_flags(
        mesh: &SimMesh,
        material: &FabricMaterial,
        pos: &[f64],
    ) -> Vec<bool> {
        let n_t = mesh.num_triangles;
        let mut flags = vec![false; mesh.num_vertices];
        if n_t == 0 || mesh.cloth_edges.is_empty() {
            return flags;
        }
        let avg_edge = mesh.avg_edge_length_m.max(1e-5);
        let d_contact = enforcement_thickness_m(material, avg_edge);
        let cell = (avg_edge * 1.5).max(d_contact * 4.0);
        let mut sh = FlatSpatialHash::new(n_t);
        let mut tri_aabb = vec![0.0_f64; n_t * 6];
        sh.build_tris(
            pos,
            &mesh.triangles,
            &mut tri_aabb,
            cell,
            d_contact * 0.5 + 1e-4,
        );
        for (e, t) in mesh_intersection_pairs_with_hash(mesh, pos, &tri_aabb, &sh, cell) {
            let ed = &mesh.cloth_edges[e];
            for v in [
                ed.v0,
                ed.v1,
                mesh.triangles[3 * t],
                mesh.triangles[3 * t + 1],
                mesh.triangles[3 * t + 2],
            ] {
                flags[v] = true;
            }
        }
        flags
    }

    fn count_mesh_intersections_internal(&mut self, reuse_existing_tri_hash: bool) -> usize {
        let n_t = self.mesh.num_triangles;
        let n_e = self.mesh.cloth_edges.len();
        if n_t == 0 || n_e == 0 {
            return 0;
        }
        let avg_edge = self.mesh.avg_edge_length_m.max(1e-5);
        let d_contact = enforcement_thickness_m(&self.material, avg_edge);
        let cell = (avg_edge * 1.5).max(d_contact * 4.0);
        if !reuse_existing_tri_hash {
            self.spatial_hash.build_tris(
                &self.positions,
                &self.mesh.triangles,
                &mut self.tri_aabb,
                cell,
                d_contact * 0.5 + 1e-4,
            );
        }
        count_mesh_intersections_with_hash(
            &self.mesh,
            &self.positions,
            &self.tri_aabb,
            &self.spatial_hash,
            cell,
        )
    }

    fn evaluate_health(&mut self, reuse_existing_tri_hash: bool) -> StepHealthMetrics {
        let mut is_finite = true;
        for &v in &self.positions {
            if !v.is_finite() {
                is_finite = false;
                break;
            }
        }
        if !is_finite {
            return StepHealthMetrics {
                is_finite: false,
                max_strain_pct: 999.0,
                intersection_count: usize::MAX / 2,
                chamber_vols: Vec::new(),
            };
        }

        // `vert_strain` is already stored in percent (0..100).
        let max_strain_pct = self.vert_strain.iter().copied().fold(0.0_f64, f64::max);

        let mut chamber_vols = Vec::with_capacity(self.mesh.chamber_surfaces.len());
        for surf in &self.mesh.chamber_surfaces {
            let cid = surf.chamber_id;
            let vol_l = self.compute_chamber_volume_m3(cid) * 1000.0;
            let eff_p = self
                .effective_pressures_pa
                .get(&cid)
                .copied()
                .unwrap_or(0.0);
            chamber_vols.push((cid, vol_l, eff_p));
        }

        let intersection_count = self.count_mesh_intersections_internal(reuse_existing_tri_hash);

        StepHealthMetrics {
            is_finite: true,
            max_strain_pct,
            intersection_count,
            chamber_vols,
        }
    }

    fn detect_crumple_reason(
        before: &StepHealthMetrics,
        after: &StepHealthMetrics,
        use_intersections: bool,
    ) -> Option<&'static str> {
        if !after.is_finite {
            return Some("non_finite");
        }
        // 1. Sudden severe elastic strain explosion (dynamic blow-up; ignore normal 1-sliver corner stretch)
        if after.max_strain_pct > 85.0 && after.max_strain_pct > before.max_strain_pct * 2.0 + 30.0
        {
            return Some("strain_spike");
        }
        // 2. Sudden newly created mesh-to-mesh / self intersections (tunneling / wall punch-through):
        //    - First breach out of a clean state (< 4 -> >= 4) catches gradual 0->2->4 creep;
        //    - Once grazing exists (>= 4), require a >= +50% surge (min +3) so +/-3 seam jitter
        //      never thrashes backtracking.
        let isect_delta_req = (before.intersection_count / 2).max(3);
        let first_breach = (before.intersection_count < 4 && after.intersection_count >= 4)
            || (before.intersection_count == 0 && after.intersection_count >= 3);
        let major_surge = after.intersection_count
            >= before.intersection_count.saturating_add(isect_delta_req)
            && after.intersection_count >= 4;
        if use_intersections && (first_breach || major_surge) {
            return Some("mesh_intersection");
        }
        // 3. Sudden volume collapse (>12% drop in one frame) in an already-inflated pressurized chamber
        for &(cid, v_after, p_after) in &after.chamber_vols {
            if p_after < 2000.0 {
                continue;
            }
            if let Some(&(_, v_before, p_before)) =
                before.chamber_vols.iter().find(|&&(id, _, _)| id == cid)
                && v_before > 0.10
                && p_after >= p_before * 0.90
                && v_after < v_before * 0.88
            {
                return Some("volume_collapse");
            }
        }
        None
    }

    fn is_crumple_or_instability(
        before: &StepHealthMetrics,
        after: &StepHealthMetrics,
        use_intersections: bool,
    ) -> bool {
        Self::detect_crumple_reason(before, after, use_intersections).is_some()
    }

    pub fn reset(&mut self) {
        self.positions.copy_from_slice(&self.mesh.init_positions);
        self.prev_positions
            .copy_from_slice(&self.mesh.init_positions);
        self.contact_detect_positions
            .copy_from_slice(&self.mesh.init_positions);
        let avg_edge = self.mesh.avg_edge_length_m.max(1e-5);
        let d_init = enforcement_thickness_m(&self.material, avg_edge);
        let rq_init = capture_radius_m(d_init, avg_edge);
        self.ogc_state.reset(OGC_GAMMA * rq_init);
        self.ogc_mom.fill([0.0; 3]);
        self.ogc_react.fill([0.0; 3]);
        self.contact_side_memory.clear();
        self.contact_candidates.clear();
        self.contacts.clear();
        self.vert_contact_force.fill([0.0; 3]);
        self.last_total_contact_force_n = 0.0;
        self.last_max_contact_pressure_kpa = 0.0;
        self.last_max_penetration_mm = 0.0;
        self.last_active_contact_count = 0;
        self.ogc_redetect_count = 0;
        self.contact_was_allowed = false;
        self.ogc_saturated_last_frame = false;
        self.velocities.fill(0.0);
        self.forces.fill(0.0);
        self.vert_strain.fill(0.0);
        self.vert_tension_n_per_cm.fill(0.0);
        self.edge_tension_n_per_cm.fill(0.0);
        self.tri_tension_n_per_cm.fill(0.0);
        self.tri_util.fill(0.0);
        self.stitch_tension_n_per_cm.fill(0.0);
        for (&cid, &tgt) in &self.target_pressures_pa {
            let init_p = if self.seam_close_steps > 0 {
                0.0
            } else if self.startup_stabilization_enabled {
                tgt * 0.08
            } else {
                tgt * 0.25
            };
            self.effective_pressures_pa.insert(cid, init_p);
        }
        for gas in self.chamber_gas.values_mut() {
            gas.air_mass_kg = 0.0;
            gas.temp_k = T_AIR_K;
            gas.last_volume_m3 = 0.0;
            gas.mass_initialized = false;
            gas.spool_pos = 0.0;
            gas.last_res_draw_kg = 0.0;
            gas.valve = ValveAction::Closed;
            gas.last_flow_kg_s = 0.0;
        }
        self.reservoir = ReservoirState::from_settings(
            self.settings.reservoir_pressure_kpa * 1000.0,
            self.settings.reservoir_volume_l,
            self.settings.compressor_flow_lpm,
        );
        self.step_count = 0;
        self.had_contacts_last_step = false;
        self.sim_time_s = 0.0;
        self.press_plate_vel = 0.0;
        self.last_plate_force_n = 0.0;
        self.last_plate_contact_area_m2 = 0.0;
        self.backtrack_count = 0;
        self.last_step_backtracked = false;
        self.recovery_cooldown_steps = 0;
        self.stab_flags = 0;
        self.last_convergence_residual = 0.0;
        let mut max_y = f64::NEG_INFINITY;
        let mut sum_x = 0.0;
        let mut sum_z = 0.0;
        for i in 0..self.mesh.num_vertices {
            sum_x += self.positions[i * 3];
            max_y = max_y.max(self.positions[i * 3 + 1]);
            sum_z += self.positions[i * 3 + 2];
        }
        if self.mesh.num_vertices > 0 {
            self.plate_cx = sum_x / self.mesh.num_vertices as f64;
            self.plate_cz = sum_z / self.mesh.num_vertices as f64;
        }
        if max_y.is_finite() {
            self.press_plate_y = max_y + 0.012;
            self.plate_unloaded_height_m = (max_y - self.floor_y).max(0.0);
        }
        self.compute_vertex_normals();
        self.cached_overlap_liters = self.compute_chamber_overlap_liters();
        self.last_sub_tri_hash_valid = false;
        self.last_health = self.evaluate_health(false);
    }

    pub fn step(&mut self, frame_dt: f64, substeps: usize, iterations: usize) {
        let handled = match self.method {
            SolverMethod::Xpbd => false,
            SolverMethod::Vbd => self.step_vbd(frame_dt, substeps, iterations),
            SolverMethod::NewtonIpc => self.step_newton_ipc(frame_dt, substeps, iterations),
        };
        if handled {
            return;
        }
        let t0 = Instant::now();
        self.last_step_backtracked = false;
        self.stab_flags = 0;

        // In True-Time Dynamics mode (30× effective mass = 4× lighter than quasi-static 120×),
        // elastic waves travel 2× faster -> automatically double substeps for XPBD convergence & CCD capture.
        let base_substeps = if self.settings.true_time_dynamics {
            (substeps.max(1) * 2).min(96)
        } else {
            substeps.max(1)
        };
        let base_damp_ref = if self.settings.true_time_dynamics {
            0.985
        } else {
            0.85
        };

        // Compute base stabilization overrides from Option A (startup envelope) + cooldown
        let mut base_ov = StepStabilizationOverrides::default();
        if self.startup_stabilization_enabled && self.step_count < 24 {
            self.stab_flags |= STAB_STARTUP;
            let u = 1.0 - (self.step_count as f64) / 24.0;
            let w = u * u;
            // Viscous startup damping + Rayleigh anti-wrinkle damping + temporary bending guard
            // without starving initial inflation pressure
            base_ov.damping_cap = base_ov.damping_cap.min(base_damp_ref - 0.33 * w);
            base_ov.rayleigh_extra = base_ov.rayleigh_extra.max(0.28 * w);
            base_ov.bend_boost = base_ov.bend_boost.max(1.0 + 3.0 * w);
            base_ov.disp_scale = base_ov.disp_scale.min(1.0 - 0.30 * w);
        }
        let mut sub_eff = base_substeps;
        let in_cooldown = self.recovery_cooldown_steps > 0;
        if self.recovery_cooldown_steps > 0 {
            self.stab_flags |= STAB_COOLDOWN;
            let cw = (self.recovery_cooldown_steps as f64) / 6.0;
            base_ov.damping_cap = base_ov.damping_cap.min(base_damp_ref - 0.22 * cw);
            base_ov.rayleigh_extra = base_ov.rayleigh_extra.max(0.20 * cw);
            base_ov.bend_boost = base_ov.bend_boost.max(1.0 + 2.0 * cw);
            sub_eff = ((sub_eff as f64) * 1.5).round() as usize;
            self.recovery_cooldown_steps -= 1;
        }

        if !self.adaptive_backtracking_enabled {
            self.execute_step_attempt(frame_dt, sub_eff, iterations.max(1), base_ov);
            self.stab_flags |= self.attempt_clamp_flags;
            let reuse = self.last_sub_tri_hash_valid;
            self.last_health = self.evaluate_health(reuse);
            self.last_step_ms = t0.elapsed().as_secs_f64() * 1000.0;
            return;
        }

        // Option B: Save clean pre-frame checkpoint, run step, detect instability/intersections,
        // and backtrack with 2x / 4x finer substeps + recovery damping if triggered.
        self.save_checkpoint();
        let h_before = self.last_health.clone();

        self.execute_step_attempt(frame_dt, sub_eff, iterations.max(1), base_ov);
        let reuse0 = self.last_sub_tri_hash_valid;
        let h0 = self.evaluate_health(reuse0);

        let contact_allowed_now = self.settings.contact_enabled
            && (!self.settings.settle_before_contact
                || self.step_count >= self.settings.settle_steps);
        let use_isect = self.intersection_backtracking_enabled && contact_allowed_now;
        // Rate-limit minor grazing retries during cooldown, but NEVER ignore a severe
        // intersection surge, volume collapse, strain explosion, or non-finite state.
        let severe_isect_surge =
            use_isect && h0.intersection_count >= h_before.intersection_count.saturating_add(16);
        let triggered = if !h0.is_finite {
            true
        } else if in_cooldown && self.recovery_cooldown_steps > 3 {
            severe_isect_surge || Self::is_crumple_or_instability(&h_before, &h0, false)
        } else {
            Self::is_crumple_or_instability(&h_before, &h0, use_isect)
        };
        if !triggered {
            self.stab_flags |= self.attempt_clamp_flags;
            self.last_health = h0;
            self.last_step_ms = t0.elapsed().as_secs_f64() * 1000.0;
            return;
        }

        // Backtrack & retry with finer timestep + stronger damping + anti-wrinkle guard
        let mut best_score = h0.crumple_score();
        let mut best_health = h0;
        let mut best_pos = self.positions.clone();
        let mut best_prev = self.prev_positions.clone();
        let mut best_cdet = self.contact_detect_positions.clone();
        let mut best_ogc_b = self.ogc_state.clone();
        let mut best_side_mem = self.contact_side_memory.clone();
        let mut best_cands = self.contact_candidates.clone();
        let mut best_c_allowed = self.contact_was_allowed;
        let mut best_ogc_sat = self.ogc_saturated_last_frame;
        let mut best_ogc_redet = self.ogc_redetect_count;
        let mut best_vcf = self.vert_contact_force.clone();
        let mut best_tcf = self.last_total_contact_force_n;
        let mut best_mcp = self.last_max_contact_pressure_kpa;
        let mut best_mpen = self.last_max_penetration_mm;
        let mut best_acc = self.last_active_contact_count;
        let mut best_vel = self.velocities.clone();
        let mut best_tri_t = self.tri_tension_n_per_cm.clone();
        let mut best_tri_u = self.tri_util.clone();
        let mut best_stitch_t = self.stitch_tension_n_per_cm.clone();
        let mut best_edge_t = self.edge_tension_n_per_cm.clone();
        let mut best_eff_p = self.effective_pressures_pa.clone();
        let mut best_gas = self.chamber_gas.clone();
        let mut best_plate_y = self.press_plate_y;
        let mut best_plate_v = self.press_plate_vel;
        let mut best_had_contacts = self.had_contacts_last_step;

        let retry_configs = [
            (
                (base_substeps * 2).min(144),
                iterations.max(1) + 1,
                StepStabilizationOverrides {
                    pressure_ramp_scale: 0.65,
                    damping_cap: base_ov.damping_cap.min(0.55),
                    rayleigh_extra: base_ov.rayleigh_extra.max(0.28),
                    bend_boost: base_ov.bend_boost.max(3.5),
                    disp_scale: base_ov.disp_scale.min(0.60),
                    seam_gap_scale: 0.35,
                },
            ),
            (
                (base_substeps * 4).min(240),
                iterations.max(1) + 2,
                StepStabilizationOverrides {
                    pressure_ramp_scale: 0.40,
                    damping_cap: base_ov.damping_cap.min(0.42),
                    rayleigh_extra: base_ov.rayleigh_extra.max(0.38),
                    bend_boost: base_ov.bend_boost.max(6.0),
                    disp_scale: base_ov.disp_scale.min(0.45),
                    seam_gap_scale: 0.15,
                },
            ),
            (
                (base_substeps * 6).min(300),
                iterations.max(1) + 2,
                StepStabilizationOverrides {
                    pressure_ramp_scale: 0.20,
                    damping_cap: base_ov.damping_cap.min(0.35),
                    rayleigh_extra: base_ov.rayleigh_extra.max(0.45),
                    bend_boost: base_ov.bend_boost.max(8.0),
                    disp_scale: base_ov.disp_scale.min(0.30),
                    seam_gap_scale: 0.05,
                },
            ),
        ];

        let mut recovered_cleanly = false;
        for (r_sub, r_iter, r_ov) in retry_configs {
            self.restore_checkpoint();
            self.execute_step_attempt(frame_dt, r_sub, r_iter, r_ov);
            let reuse_try = self.last_sub_tri_hash_valid;
            let h_try = self.evaluate_health(reuse_try);
            let s_try = h_try.crumple_score();
            if !Self::is_crumple_or_instability(&h_before, &h_try, use_isect) {
                self.last_health = h_try;
                recovered_cleanly = true;
                break;
            }
            if s_try < best_score {
                best_score = s_try;
                best_health = h_try;
                best_pos.copy_from_slice(&self.positions);
                best_prev.copy_from_slice(&self.prev_positions);
                best_cdet.copy_from_slice(&self.contact_detect_positions);
                best_ogc_b.copy_from(&self.ogc_state);
                best_side_mem = self.contact_side_memory.clone();
                best_cands.clear();
                best_cands.extend_from_slice(&self.contact_candidates);
                best_c_allowed = self.contact_was_allowed;
                best_ogc_sat = self.ogc_saturated_last_frame;
                best_ogc_redet = self.ogc_redetect_count;
                best_vcf.copy_from_slice(&self.vert_contact_force);
                best_tcf = self.last_total_contact_force_n;
                best_mcp = self.last_max_contact_pressure_kpa;
                best_mpen = self.last_max_penetration_mm;
                best_acc = self.last_active_contact_count;
                best_vel.copy_from_slice(&self.velocities);
                best_tri_t.copy_from_slice(&self.tri_tension_n_per_cm);
                best_tri_u.copy_from_slice(&self.tri_util);
                best_stitch_t.copy_from_slice(&self.stitch_tension_n_per_cm);
                best_edge_t.copy_from_slice(&self.edge_tension_n_per_cm);
                best_eff_p = self.effective_pressures_pa.clone();
                best_gas = self.chamber_gas.clone();
                best_plate_y = self.press_plate_y;
                best_plate_v = self.press_plate_vel;
                best_had_contacts = self.had_contacts_last_step;
            }
        }

        if !recovered_cleanly {
            // Keep the lowest-crumple attempt so backtracking never worsens the state
            self.positions.copy_from_slice(&best_pos);
            self.prev_positions.copy_from_slice(&best_prev);
            self.contact_detect_positions.copy_from_slice(&best_cdet);
            self.ogc_state.copy_from(&best_ogc_b);
            self.contact_side_memory = best_side_mem;
            self.contact_candidates = best_cands;
            self.contact_was_allowed = best_c_allowed;
            self.ogc_saturated_last_frame = best_ogc_sat;
            self.ogc_redetect_count = best_ogc_redet;
            self.vert_contact_force.copy_from_slice(&best_vcf);
            self.last_total_contact_force_n = best_tcf;
            self.last_max_contact_pressure_kpa = best_mcp;
            self.last_max_penetration_mm = best_mpen;
            self.last_active_contact_count = best_acc;
            self.velocities.copy_from_slice(&best_vel);
            self.tri_tension_n_per_cm.copy_from_slice(&best_tri_t);
            self.tri_util.copy_from_slice(&best_tri_u);
            self.stitch_tension_n_per_cm.copy_from_slice(&best_stitch_t);
            self.edge_tension_n_per_cm.copy_from_slice(&best_edge_t);
            self.effective_pressures_pa = best_eff_p;
            self.chamber_gas = best_gas;
            self.press_plate_y = best_plate_y;
            self.press_plate_vel = best_plate_v;
            self.had_contacts_last_step = best_had_contacts;
            self.compute_vertex_normals();
            self.last_health = best_health;
        }
        self.backtrack_count += 1;
        self.last_step_backtracked = true;
        self.stab_flags |= STAB_BACKTRACK | self.attempt_clamp_flags;
        self.recovery_cooldown_steps = 6;
        self.last_step_ms = t0.elapsed().as_secs_f64() * 1000.0;
    }

    fn execute_step_attempt(
        &mut self,
        frame_dt: f64,
        substeps: usize,
        iterations: usize,
        ov: StepStabilizationOverrides,
    ) {
        let substeps = substeps.max(1);
        let iterations = iterations.max(1);
        let dt = frame_dt / (substeps as f64);
        let dt_sq = dt * dt;

        // Smooth chamber pressure ramp for regulated chambers (waits `seam_close_steps` for large open
        // seams to zip shut) + prepare per-substep polytropic gas coupling for sealed/valve chambers.
        let mut live_res_pa = self.reservoir.pressure_pa;
        let res_cap_ref_pa = self.settings.reservoir_pressure_kpa.clamp(-95.0, 2000.0) * 1000.0;
        let mut has_sealed_chambers = false;
        // Dynamically sized chamber pressure table (supports any chamber ID >= 0 with no 32-chamber cap)
        let max_cid = self
            .effective_pressures_pa
            .keys()
            .chain(self.target_pressures_pa.keys())
            .chain(self.chamber_ids_scratch.iter())
            .copied()
            .filter(|&cid| cid >= 0)
            .max()
            .unwrap_or(0) as usize;
        let p_table_len = (max_cid + 1).max(32);
        let mut sealed_flow_accum = vec![0.0_f64; p_table_len];
        if self.step_count >= self.seam_close_steps {
            let s_step = self.step_count.saturating_sub(self.seam_close_steps);
            for idx_c in 0..self.chamber_ids_scratch.len() {
                let cid = self.chamber_ids_scratch[idx_c];
                let vol_m3 = self.compute_chamber_volume_m3(cid);
                let tgt = self.target_pressures_pa.get(&cid).copied().unwrap_or(0.0);
                let cur_eff = self
                    .effective_pressures_pa
                    .get(&cid)
                    .copied()
                    .unwrap_or(0.0);
                let has_surface = self
                    .mesh
                    .chamber_surfaces
                    .iter()
                    .any(|s| s.chamber_id == cid && !s.triangles.is_empty());
                let v_eff = vol_m3.max(1e-6);
                let gas = self
                    .chamber_gas
                    .entry(cid)
                    .or_insert_with(|| ChamberGasState::from_chamber(false, 2.0, 4.0, 1.0));
                let sealed_startup_ramp = gas.sealed
                    && gas.valve == ValveAction::Closed
                    && self.startup_stabilization_enabled
                    && s_step < 20;
                let use_gas_physics =
                    (gas.sealed || gas.valve != ValveAction::Closed || gas.regulated_flow_limited)
                        && !sealed_startup_ramp;
                if use_gas_physics {
                    gas.reg_setpoint_pa = tgt;
                    if !gas.mass_initialized && has_surface {
                        let init_p =
                            if (gas.regulated_flow_limited && !gas.sealed) || cur_eff.abs() > 1.0 {
                                cur_eff
                            } else {
                                tgt
                            };
                        gas.air_mass_kg = air_mass_from_pv(init_p, v_eff);
                        gas.temp_k = T_AIR_K;
                        gas.last_volume_m3 = v_eff;
                        gas.mass_initialized = true;
                    }
                    if gas.mass_initialized && has_surface {
                        has_sealed_chambers = true;
                    }
                } else {
                    let mut next_p = if self.startup_stabilization_enabled && s_step < 20 {
                        let t_r = ((s_step + 1) as f64 / 20.0).clamp(0.0, 1.0);
                        let smooth = 0.08 + 0.92 * t_r * t_r * (3.0 - 2.0 * t_r);
                        let desired = tgt * smooth;
                        cur_eff + (desired - cur_eff) * (0.45 * ov.pressure_ramp_scale)
                    } else {
                        cur_eff + (tgt - cur_eff) * (0.16 * ov.pressure_ramp_scale)
                    };
                    if (tgt - next_p).abs() < 2.0
                        && (!self.startup_stabilization_enabled || s_step >= 20)
                    {
                        next_p = tgt;
                    }
                    self.effective_pressures_pa.insert(cid, next_p);
                    if has_surface {
                        gas.air_mass_kg = air_mass_from_pv(next_p, v_eff);
                        gas.temp_k = T_AIR_K;
                        gas.last_volume_m3 = v_eff;
                        gas.mass_initialized = true;
                    }
                    gas.last_flow_kg_s = 0.0;
                }
            }
        }

        let mut max_p = 20_000.0_f64;
        for &p in self.effective_pressures_pa.values() {
            max_p = max_p.max(p.abs());
        }
        let avg_edge = self.mesh.avg_edge_length_m.max(1e-5);
        let cfl_base = if self.settings.true_time_dynamics {
            48.0
        } else {
            24.0
        };
        let fine_inertia_restore =
            if (substeps as f64) > cfl_base && avg_edge < 0.025 && ov.seam_gap_scale >= 0.99 {
                let linear_headroom = (substeps as f64) / cfl_base;
                (0.025 / avg_edge).min(2.5).min(linear_headroom)
            } else {
                1.0
            };
        let inv_mass_scale = fine_inertia_restore / (max_p / 20_000.0).max(1.0);

        let contact_allowed = self.settings.contact_enabled
            && (!self.settings.settle_before_contact
                || self.step_count >= self.settings.settle_steps);

        let avg_edge = self.mesh.avg_edge_length_m.max(1e-5);
        let d_contact = enforcement_thickness_m(&self.material, avg_edge);
        let r_query = capture_radius_m(d_contact, avg_edge);
        let contact_cell = contact_cell_size_m(d_contact, r_query, avg_edge);
        let use_ogc = self.ogc_bounds_enabled && contact_allowed && dt <= OGC_MAX_SUBSTEP_DT;
        let ogc_sphere_mode = self.step_count < self.seam_close_steps;
        let use_global_clamps = if use_ogc {
            self.global_clamps_enabled
        } else {
            true
        };

        let post_seam_zip_init = contact_allowed
            && ((self.seam_close_steps > 0 && self.step_count == self.seam_close_steps)
                || (self.seam_close_steps == 0
                    && self.init_max_seam_gap > d_contact * 2.0
                    && self.step_count == 1));
        if (contact_allowed && !self.contact_was_allowed) || post_seam_zip_init {
            self.contact_side_memory.clear();
            self.contact_candidates.clear();
            if self.count_mesh_intersections_internal(false) > 0 {
                untangle_initial_intersections(
                    &self.mesh,
                    &mut self.positions,
                    &self.inv_mass,
                    d_contact,
                    &mut self.tri_aabb,
                    &mut self.spatial_hash,
                );
                self.prev_positions.copy_from_slice(&self.positions);
            }
            self.contact_detect_positions
                .copy_from_slice(&self.positions);
            self.ogc_state.reset(OGC_GAMMA * r_query);
            self.ogc_mom.fill([0.0; 3]);
            self.ogc_react.fill([0.0; 3]);
        } else if !contact_allowed {
            self.contact_side_memory.clear();
            self.contact_candidates.clear();
            self.contacts.clear();
        }
        self.contact_was_allowed = contact_allowed;
        let max_step_disp = ((avg_edge * 0.24).min(0.01)) * ov.disp_scale;
        let zip_cap = (max_step_disp * 0.5).max(d_contact * 0.75);
        let post_zip_cap = if !self.settings.contact_enabled || self.settings.true_time_dynamics {
            (avg_edge * 0.8).max(0.012)
        } else if avg_edge < 0.013 {
            // On fine meshes (<= 1.2 cm), `zip_cap = max_step_disp * 0.5` shrinks below 1.5 mm
            // and cannot hold pressurized seams watertight once initial gaps finish closing.
            zip_cap.max(0.003)
        } else {
            zip_cap
        };
        let max_seam_gap = if self.init_max_seam_gap > 0.03 {
            let zip_hold = self.seam_close_steps
                + ((6.0 * (24.0 / (substeps as f64)).max(1.0)).ceil() as usize);
            if self.step_count < zip_hold {
                zip_cap * ov.seam_gap_scale
            } else if ov.seam_gap_scale < 0.99 {
                // Once seams have zipped closed under pressure, never crush max_seam_gap to 5%
                // (~0.06-0.13 mm) during Tier-2/3 backtrack retries or pressurized walls rip open.
                zip_cap
            } else {
                let t = ((self.step_count - zip_hold) as f64 / 16.0).clamp(0.0, 1.0);
                zip_cap + (post_zip_cap - zip_cap) * t
            }
        } else if ov.seam_gap_scale < 0.99 {
            zip_cap.max(((avg_edge * 0.8).max(0.012)) * ov.seam_gap_scale)
        } else {
            (avg_edge * 0.8).max(0.012)
        };
        let max_speed = (avg_edge * 40.0).max(2.5);
        let max_speed_sq = max_speed * max_speed;
        let disp_clamped = AtomicBool::new(false);
        let speed_clamped = AtomicBool::new(false);

        // When mounted payload weights are present on a pressurized inflatable, smoothly ramp
        // downward loads during initial chamber inflation so payloads act on a pressurized shell
        // instead of crushing an unpressurized start.
        let has_pressurized = self.target_pressures_pa.values().any(|&p| p.abs() > 50.0);
        let has_weights = self
            .bound_weights
            .iter()
            .any(|w| w.enabled && w.mass_kg > 0.0);
        let ext_load_scale = if has_pressurized && has_weights {
            if self.step_count < self.seam_close_steps {
                0.0
            } else {
                let s_step = self.step_count - self.seam_close_steps;
                if s_step < 24 {
                    let t = ((s_step as f64) / 20.0).clamp(0.0, 1.0);
                    t * t * (3.0 - 2.0 * t)
                } else {
                    1.0
                }
            }
        } else {
            1.0
        };

        let seam_inv_dt_sq = 1.0 / dt_sq;
        // Physically calibrated Kirchhoff-Love shell flexural rigidity B = E*t^3 / (12*(1-nu^2))
        // scaled by woven yarn mobility (`bending_factor`, N·m).
        // Run bending unstrided every substep (`dt²` compliance) so velocity updates `(x - prev)/dt`
        // stay unconditionally stable without strided impulse overshooting on fine/stiff meshes.
        let use_ortho = self.material.is_orthotropic();
        let e_warp = (self.material.tensile_stiffness_n_per_mm * 1000.0).max(15_000.0);
        let t_m = (self.material.thickness_mm * 1e-3).clamp(3e-5, 5e-3);
        let b_phys = (e_warp * t_m * t_m / 11.0 * 0.20 * self.material.bending_factor)
            .max(2.0e-6 * self.material.bending_factor);
        let bend_k = (b_phys * ov.bend_boost).max(0.0);
        let bend_alpha = if bend_k > 1e-12 {
            1.0 / (bend_k * dt_sq)
        } else {
            1e30
        };
        let friction_mu = self.material.friction_mu();
        let base_frame_damp = if self.settings.true_time_dynamics {
            0.985_f64
        } else {
            0.85_f64
        };
        let frame_damp = base_frame_damp.min(ov.damping_cap).clamp(0.25, 0.995);
        let damping = frame_damp.powf(1.0 / (substeps as f64));
        let damp_stride = (substeps / 6).max(1);
        let rayleigh_beta =
            ((0.16 + ov.rayleigh_extra) * (damp_stride as f64) / (substeps as f64)).min(0.55);
        let plate_mass_eff = 1.5;

        // Woven orthotropic continuum compliances per material
        let mat_solve: Vec<MatSolve> = self
            .mat_table
            .mats
            .iter()
            .map(|m| MatSolve::new(m, dt_sq))
            .collect();

        let n_v = self.mesh.num_vertices;
        let _n_t = self.mesh.num_triangles;

        // Pre-index chamber pressures & temperatures into dense Vecs (eliminates HashMap lookups
        // in triangle loop while supporting arbitrary chamber IDs with no hardcoded 32-chamber limit)
        let mut p_table = vec![0.0_f64; p_table_len];
        let mut t_table = vec![T_AIR_K; p_table_len];
        for (&cid, &pa) in &self.effective_pressures_pa {
            if cid >= 0 && (cid as usize) < p_table.len() {
                p_table[cid as usize] = pa;
            }
        }
        for (&cid, gas) in &self.chamber_gas {
            if cid >= 0 && (cid as usize) < t_table.len() && gas.temp_k > 100.0 {
                t_table[cid as usize] = gas.temp_k;
            }
        }

        let res_contact_boost = (0.025 / avg_edge).clamp(1.0, 2.0);
        let bt_contact_boost = if ov.seam_gap_scale < 0.99 { 2.0 } else { 1.0 };
        let base_contacts = if use_ogc { 6.0 } else { 9.0 };
        let target_contacts =
            (base_contacts * res_contact_boost * bt_contact_boost).round() as usize;
        let active_contact_stride = (substeps / target_contacts.max(6)).max(1);
        let mut contact_stride = if self.ogc_saturated_last_frame {
            (active_contact_stride / 2).max(1)
        } else if self.had_contacts_last_step || self.step_count < 24 {
            active_contact_stride
        } else {
            (substeps / 6).max(1)
        };
        let mut force_redetect = self.ogc_saturated_last_frame;
        let mut frame_ogc_saturated = false;
        let mut frame_had_contacts = false;
        let last_sub_tri_hash_valid = false;
        let alpha_contact = CONTACT_COMPLIANCE / dt_sq;
        self.vert_contact_force.fill([0.0; 3]);
        let mut accum_total_contact_force_n = 0.0_f64;
        let weld_tol_sq = (avg_edge * 0.5).powi(2);
        let max_step_disp_sq = max_step_disp * max_step_disp;
        let mut plate_impulse_sum = 0.0;
        if self.plate_touched_scratch.len() != n_v {
            self.plate_touched_scratch.resize(n_v, false);
        } else if self.settings.press_plate_enabled {
            self.plate_touched_scratch.fill(false);
        }
        if self.floor_pen_scratch.len() != n_v {
            self.floor_pen_scratch.resize(n_v, 0.0);
        } else if self.settings.floor_enabled {
            self.floor_pen_scratch.fill(0.0);
        }

        for sub in 0..substeps {
            let mut ogc_any_clamped = false;
            // 0. Per-substep polytropic sealed/flow-limited gas + finite reservoir coupling
            if has_sealed_chambers && self.step_count >= self.seam_close_steps {
                let p_cap = res_cap_ref_pa.max(350_000.0);
                let mut sub_res_draw = 0.0_f64;
                for idx_c in 0..self.chamber_ids_scratch.len() {
                    let cid = self.chamber_ids_scratch[idx_c];
                    let is_active_gas = self.chamber_gas.get(&cid).is_some_and(|g| {
                        (g.sealed || g.valve != ValveAction::Closed || g.regulated_flow_limited)
                            && g.mass_initialized
                    });
                    if !is_active_gas {
                        continue;
                    }
                    let has_surface = self
                        .mesh
                        .chamber_surfaces
                        .iter()
                        .any(|s| s.chamber_id == cid && !s.triangles.is_empty());
                    let vol_m3 = self.compute_chamber_volume_m3(cid).max(1e-6);
                    if has_surface && let Some(gas) = self.chamber_gas.get_mut(&cid) {
                        let (new_p, flow_sub) =
                            step_chamber_gas_substeps(gas, vol_m3, live_res_pa, dt, 1);
                        sub_res_draw += gas.last_res_draw_kg;
                        let p_clamped = new_p.clamp(MIN_GAUGE_PA, p_cap);
                        if cid >= 0 && (cid as usize) < p_table.len() {
                            p_table[cid as usize] = p_clamped;
                            t_table[cid as usize] = gas.temp_k.max(100.0);
                            sealed_flow_accum[cid as usize] += flow_sub;
                        }
                    }
                }
                live_res_pa = self.reservoir.step(sub_res_draw, dt);
            }

            // 1. Pressure, normal-aligned aerodynamic drag, & optional gravity forces
            // Evaluate pressure on seam-welded positions for closed stitch groups so sub-mm XPBD
            // stitch compliance never leaks phantom net thrust across a closed chamber's seams.
            if n_v >= 1536 {
                let pos = &self.positions;
                self.pressure_positions
                    .par_chunks_mut(1024)
                    .zip(self.forces.par_chunks_mut(1024))
                    .enumerate()
                    .for_each(|(ci, (pp, ff))| {
                        let base = ci * 1024;
                        pp.copy_from_slice(&pos[base..base + pp.len()]);
                        ff.fill(0.0);
                    });
            } else {
                self.pressure_positions.copy_from_slice(&self.positions);
                self.forces.fill(0.0);
            }
            for grp in &self.multi_weld_groups {
                let inv_k = 1.0 / (grp.len() as f64);
                let (mut mx, mut my, mut mz) = (0.0, 0.0, 0.0);
                for &vi in grp {
                    let i3 = vi * 3;
                    mx += self.positions[i3];
                    my += self.positions[i3 + 1];
                    mz += self.positions[i3 + 2];
                }
                mx *= inv_k;
                my *= inv_k;
                mz *= inv_k;
                let mut closed = true;
                for &vi in grp {
                    let i3 = vi * 3;
                    let dx = self.positions[i3] - mx;
                    let dy = self.positions[i3 + 1] - my;
                    let dz = self.positions[i3 + 2] - mz;
                    if dx * dx + dy * dy + dz * dz > weld_tol_sq {
                        closed = false;
                        break;
                    }
                }
                if closed {
                    for &vi in grp {
                        let i3 = vi * 3;
                        self.pressure_positions[i3] = mx;
                        self.pressure_positions[i3 + 1] = my;
                        self.pressure_positions[i3 + 2] = mz;
                    }
                }
            }
            {
                let p_pos = &self.pressure_positions;
                let vels = &self.velocities;
                let inv_m = &self.inv_mass;
                let tris = &self.mesh.triangles;
                let t_cin = &self.mesh.tri_chamber_in;
                let t_cout = &self.mesh.tri_chamber_out;
                let f_ptr = SyncMutPtr(self.forces.as_mut_ptr());
                // Quadratic normal aerodynamic pressure drag: 0.5 * rho_air (1.204) * Cd (1.28) = 0.77056
                let aero_n_coeff = 0.77056;
                let aero_t_coeff = 0.012;
                let grav_hydro = self.settings.gravity_enabled && ext_load_scale > 0.0;
                let g_hydro = 9.81 * ext_load_scale;
                let floor_y_ref = self.floor_y;
                const RHO_ATM: f64 = P_ATM_PA / RT_AIR;
                let accum_tri = |t: usize| {
                    let c_in = t_cin[t];
                    let c_out = t_cout[t];
                    let p_in = if c_in >= 0 && (c_in as usize) < p_table.len() {
                        p_table[c_in as usize]
                    } else {
                        0.0
                    };
                    let p_out = if c_out >= 0 && (c_out as usize) < p_table.len() {
                        p_table[c_out as usize]
                    } else {
                        0.0
                    };
                    let mut net_p = p_in - p_out;
                    let v0 = tris[t * 3];
                    let v1 = tris[t * 3 + 1];
                    let v2 = tris[t * 3 + 2];
                    let (i0, i1, i2) = (v0 * 3, v1 * 3, v2 * 3);
                    // Hydrostatic internal gas weight & ambient air displacement buoyancy under gravity:
                    // By divergence theorem, integral(-(rho_in - rho_out)*g*y * n dA) = -(rho_in - rho_out)*g*V y_hat.
                    if grav_hydro {
                        let rho_in = if c_in >= 0 && (c_in as usize) < p_table.len() {
                            (p_in + P_ATM_PA).max(P_ATM_PA * 0.05)
                                / (R_AIR * t_table[c_in as usize])
                        } else {
                            RHO_ATM
                        };
                        let rho_out = if c_out >= 0 && (c_out as usize) < p_table.len() {
                            (p_out + P_ATM_PA).max(P_ATM_PA * 0.05)
                                / (R_AIR * t_table[c_out as usize])
                        } else {
                            RHO_ATM
                        };
                        let y_tri =
                            (p_pos[i0 + 1] + p_pos[i1 + 1] + p_pos[i2 + 1]) / 3.0 - floor_y_ref;
                        net_p -= (rho_in - rho_out) * g_hydro * y_tri;
                    }
                    let e1x = p_pos[i1] - p_pos[i0];
                    let e1y = p_pos[i1 + 1] - p_pos[i0 + 1];
                    let e1z = p_pos[i1 + 2] - p_pos[i0 + 2];
                    let e2x = p_pos[i2] - p_pos[i0];
                    let e2y = p_pos[i2 + 1] - p_pos[i0 + 1];
                    let e2z = p_pos[i2 + 2] - p_pos[i0 + 2];

                    let cx = e1y * e2z - e1z * e2y;
                    let cy = e1z * e2x - e1x * e2z;
                    let cz = e1x * e2y - e1y * e2x;

                    let factor = net_p / 6.0;
                    let mut fx = cx * factor;
                    let mut fy = cy * factor;
                    let mut fz = cz * factor;

                    // Fused normal-aligned aerodynamic drag + light tangential skin friction
                    let twice_area_sq = cx * cx + cy * cy + cz * cz;
                    if twice_area_sq > 1e-18 {
                        let vcx = (vels[i0] + vels[i1] + vels[i2]) * (1.0 / 3.0);
                        let vcy = (vels[i0 + 1] + vels[i1 + 1] + vels[i2 + 1]) * (1.0 / 3.0);
                        let vcz = (vels[i0 + 2] + vels[i1 + 2] + vels[i2 + 2]) * (1.0 / 3.0);
                        let spd_sq = vcx * vcx + vcy * vcy + vcz * vcz;
                        if spd_sq > 1e-10 {
                            let twice_area = twice_area_sq.sqrt();
                            let inv_2a = 1.0 / twice_area;
                            let nx = cx * inv_2a;
                            let ny = cy * inv_2a;
                            let nz = cz * inv_2a;
                            let area = 0.5 * twice_area;
                            let vn = vcx * nx + vcy * ny + vcz * nz;
                            let vtx = vcx - vn * nx;
                            let vty = vcy - vn * ny;
                            let vtz = vcz - vn * nz;
                            let vt_len = (vtx * vtx + vty * vty + vtz * vtz).sqrt();

                            // Clamp per-vertex drag impulse so explicit Euler never reverses velocity
                            let im_avg = ((inv_m[v0] + inv_m[v1] + inv_m[v2]) * (1.0 / 3.0))
                                * inv_mass_scale;
                            let max_dv_over_dt = if im_avg > 1e-12 {
                                0.35 / (im_avg * dt)
                            } else {
                                0.0
                            };
                            let raw_fn_v = (aero_n_coeff * area * vn.abs() * vn) * (1.0 / 3.0);
                            let fn_lim = max_dv_over_dt * vn.abs();
                            let fn_v = raw_fn_v.clamp(-fn_lim, fn_lim);

                            let raw_ft_scale = (aero_t_coeff * area * vt_len) * (1.0 / 3.0);
                            let ft_scale = raw_ft_scale.min(max_dv_over_dt * 0.25);

                            fx -= fn_v * nx + ft_scale * vtx;
                            fy -= fn_v * ny + ft_scale * vty;
                            fz -= fn_v * nz + ft_scale * vtz;
                        }
                    }

                    // SAFETY: triangles in each color bucket are vertex-disjoint.
                    unsafe {
                        f_ptr.set(i0, f_ptr.get(i0) + fx);
                        f_ptr.set(i0 + 1, f_ptr.get(i0 + 1) + fy);
                        f_ptr.set(i0 + 2, f_ptr.get(i0 + 2) + fz);
                        f_ptr.set(i1, f_ptr.get(i1) + fx);
                        f_ptr.set(i1 + 1, f_ptr.get(i1 + 1) + fy);
                        f_ptr.set(i1 + 2, f_ptr.get(i1 + 2) + fz);
                        f_ptr.set(i2, f_ptr.get(i2) + fx);
                        f_ptr.set(i2 + 1, f_ptr.get(i2 + 1) + fy);
                        f_ptr.set(i2 + 2, f_ptr.get(i2 + 2) + fz);
                    }
                };
                run_partition(&self.mesh.tri_partition, false, accum_tri);
            }

            if self.settings.gravity_enabled && ext_load_scale > 0.0 {
                let g_eff = 9.81 * ext_load_scale;
                for i in 0..n_v {
                    self.forces[i * 3 + 1] -= self.true_mass[i] * g_eff;
                }
            }

            // Mounted payload weights (smoothly ramped during initial inflation, exact mass_kg * 9.81 N thereafter)
            if ext_load_scale > 0.0 {
                for bw in &self.bound_weights {
                    if !bw.enabled || bw.mass_kg <= 0.0 {
                        continue;
                    }
                    let f_total = bw.mass_kg * 9.81 * ext_load_scale;
                    for &(vi, wt) in &bw.bindings {
                        self.forces[vi * 3 + 1] -= f_total * wt;
                    }
                }
            }

            if contact_allowed {
                let scheduled = sub == 0 || sub % contact_stride == 0 || sub + 1 == substeps;
                if scheduled || force_redetect {
                    if force_redetect && !scheduled {
                        self.ogc_redetect_count += 1;
                    }
                    force_redetect = false;
                    self.contact_detect_positions
                        .copy_from_slice(&self.positions);
                    detect_candidates_and_ogc_bounds(
                        &self.mesh,
                        &self.positions,
                        d_contact,
                        r_query,
                        contact_cell,
                        &mut self.tri_aabb,
                        &mut self.spatial_hash,
                        &mut self.edge_aabb,
                        &mut self.edge_spatial_hash,
                        &mut self.contact_side_memory,
                        &mut self.contact_candidates,
                        &mut self.ogc_state,
                        use_ogc,
                    );
                    if !self.contact_candidates.is_empty() {
                        contact_stride = contact_stride.min(active_contact_stride);
                    }
                }
            }

            // 2. Symplectic Euler prediction (parallel for large meshes)
            if n_v >= 1536 {
                let inv_m = &self.inv_mass;
                let vels = &self.velocities;
                let forces = &self.forces;
                self.positions
                    .par_chunks_exact_mut(3)
                    .zip(self.prev_positions.par_chunks_exact_mut(3))
                    .enumerate()
                    .with_min_len(256)
                    .for_each(|(i, (p, prev))| {
                        let i3 = i * 3;
                        let im = inv_m[i] * inv_mass_scale;
                        prev[0] = p[0];
                        prev[1] = p[1];
                        prev[2] = p[2];
                        let mut dx = (vels[i3] + forces[i3] * im * dt) * dt;
                        let mut dy = (vels[i3 + 1] + forces[i3 + 1] * im * dt) * dt;
                        let mut dz = (vels[i3 + 2] + forces[i3 + 2] * im * dt) * dt;
                        if use_global_clamps {
                            let len_sq = dx * dx + dy * dy + dz * dz;
                            if len_sq > max_step_disp_sq {
                                let s = max_step_disp / len_sq.sqrt();
                                dx *= s;
                                dy *= s;
                                dz *= s;
                                disp_clamped.store(true, AtomicOrdering::Relaxed);
                            }
                        }
                        p[0] += dx;
                        p[1] += dy;
                        p[2] += dz;
                    });
            } else {
                for i in 0..n_v {
                    let i3 = i * 3;
                    let im = self.inv_mass[i] * inv_mass_scale;
                    self.prev_positions[i3] = self.positions[i3];
                    self.prev_positions[i3 + 1] = self.positions[i3 + 1];
                    self.prev_positions[i3 + 2] = self.positions[i3 + 2];

                    let mut dx = (self.velocities[i3] + self.forces[i3] * im * dt) * dt;
                    let mut dy = (self.velocities[i3 + 1] + self.forces[i3 + 1] * im * dt) * dt;
                    let mut dz = (self.velocities[i3 + 2] + self.forces[i3 + 2] * im * dt) * dt;
                    if use_global_clamps {
                        let len_sq = dx * dx + dy * dy + dz * dz;
                        if len_sq > max_step_disp_sq {
                            let s = max_step_disp / len_sq.sqrt();
                            dx *= s;
                            dy *= s;
                            dz *= s;
                            disp_clamped.store(true, AtomicOrdering::Relaxed);
                        }
                    }
                    self.positions[i3] += dx;
                    self.positions[i3 + 1] += dy;
                    self.positions[i3 + 2] += dz;
                }
            }

            let prev_plate_y = self.press_plate_y;
            if self.settings.press_plate_enabled {
                let acc = -self.settings.press_plate_load_n / plate_mass_eff;
                let dp =
                    ((self.press_plate_vel + acc * dt) * dt).clamp(-max_step_disp, max_step_disp);
                self.press_plate_y += dp;
                let min_clearance = d_contact.max(0.001);
                if self.settings.floor_enabled && self.press_plate_y < self.floor_y + min_clearance
                {
                    self.press_plate_y = self.floor_y + min_clearance;
                }
            }

            self.stitch_lambda.fill(0.0);
            if !use_ortho {
                self.edge_lambda.fill(0.0);
                self.edge_comp_lambda.fill(0.0);
            }
            if contact_allowed {
                refresh_substep_constraints(
                    &self.mesh,
                    &self.positions,
                    r_query,
                    &self.contact_candidates,
                    &mut self.contacts,
                );
            } else {
                self.contacts.clear();
            }

            // 3. Symmetric Gauss-Seidel XPBD Constraint Projection
            for it in 0..iterations {
                let measure_residual = sub + 1 == substeps && it + 1 == iterations;
                if measure_residual {
                    self.residual_scratch.copy_from_slice(&self.positions);
                }
                let rev = ((sub + it) & 1) == 1;
                self.project_stitches(rev, inv_mass_scale, seam_inv_dt_sq, max_seam_gap);

                if use_ortho {
                    self.project_woven_triangles(rev, it == 0, inv_mass_scale, &mat_solve);
                } else {
                    self.project_cloth_edges(rev, inv_mass_scale, dt_sq);
                }

                // Isometric bending resistance (every substep, graph-colored parallel)
                if it == 0 {
                    self.project_bending_pairs(inv_mass_scale, bend_alpha);
                }

                // XPBD Signorini inequality contact projection inside every GS iteration
                if contact_allowed && !self.contacts.is_empty() {
                    project_contacts_xpbd(
                        &mut self.positions,
                        &self.inv_mass,
                        inv_mass_scale,
                        alpha_contact,
                        &mut self.contacts,
                        &mut self.contact_vert_deg,
                        &mut self.contact_deltas,
                        &mut self.contact_touched,
                    );
                }

                // Stabilize base (remains active even when Weighted Press Plate or Floor Plane is enabled!)
                let bs = &self.mesh.base_stabilize_vertices;
                if self.settings.stabilize_base
                    && self.settings.base_vertical_slider
                    && !bs.is_empty()
                {
                    let m = |vi: usize| 1.0 / self.inv_mass[vi].max(1e-9);
                    let dy = bs
                        .iter()
                        .map(|&vi| {
                            m(vi)
                                * (self.positions[vi * 3 + 1]
                                    - self.base_target_positions[vi * 3 + 1])
                        })
                        .sum::<f64>()
                        / bs.iter().map(|&vi| m(vi)).sum::<f64>();
                    for &vi in bs {
                        let i3 = vi * 3;
                        self.positions[i3] +=
                            (self.base_target_positions[i3] - self.positions[i3]) * 0.75;
                        self.positions[i3 + 1] = self.base_target_positions[i3 + 1] + dy;
                        self.positions[i3 + 2] +=
                            (self.base_target_positions[i3 + 2] - self.positions[i3 + 2]) * 0.75;
                    }
                } else if self.settings.stabilize_base {
                    for &vi in &self.mesh.base_stabilize_vertices {
                        let i3 = vi * 3;
                        self.positions[i3] +=
                            (self.base_target_positions[i3] - self.positions[i3]) * 0.75;
                        self.positions[i3 + 1] +=
                            (self.base_target_positions[i3 + 1] - self.positions[i3 + 1]) * 0.95;
                        self.positions[i3 + 2] +=
                            (self.base_target_positions[i3 + 2] - self.positions[i3 + 2]) * 0.75;
                    }
                }

                // Floor plane: accumulate total substep normal penetration across all iterations;
                // Coulomb tangential friction is applied ONCE per substep after the iteration loop
                // using per-vertex friction `mat_table.vert_friction_mu[i]`.
                if self.settings.floor_enabled {
                    let fy = self.floor_y;
                    for i in 0..n_v {
                        let i3 = i * 3;
                        if self.positions[i3 + 1] < fy {
                            self.floor_pen_scratch[i] += fy - self.positions[i3 + 1];
                            self.positions[i3 + 1] = fy;
                        }
                    }
                }

                // Weighted press plate with physical Coulomb tangential friction applied ONCE per substep (it == 0)
                if self.settings.press_plate_enabled {
                    let w_plate = 1.0 / plate_mass_eff;
                    let mut py = self.press_plate_y;
                    let apply_fric = it == 0;
                    let plate_half = (self.settings.press_plate_size_cm * 0.005).max(0.0);
                    let pcx = self.plate_cx;
                    let pcz = self.plate_cz;
                    for (i, touched) in self.plate_touched_scratch.iter_mut().enumerate().take(n_v)
                    {
                        let i3 = i * 3;
                        let in_fp = plate_half <= 1e-6
                            || ((self.positions[i3] - pcx).abs() <= plate_half
                                && (self.positions[i3 + 2] - pcz).abs() <= plate_half);
                        if self.positions[i3 + 1] > py && in_fp {
                            let pen = self.positions[i3 + 1] - py;
                            let wv = self.inv_mass[i] * inv_mass_scale;
                            let denom = wv + w_plate;
                            if denom > 1e-12 {
                                let corr = pen / denom;
                                let dp_n = corr * wv;
                                self.positions[i3 + 1] -= dp_n;
                                py += corr * w_plate;
                                plate_impulse_sum += corr;
                                let vert_mu = self.mat_table.vert_friction_mu[i];
                                if apply_fric && vert_mu > 1e-4 {
                                    let dtx = self.positions[i3] - self.prev_positions[i3];
                                    let dtz = self.positions[i3 + 2] - self.prev_positions[i3 + 2];
                                    let dt_len = (dtx * dtx + dtz * dtz).sqrt();
                                    let max_fric = vert_mu * dp_n;
                                    if dt_len <= max_fric {
                                        self.positions[i3] = self.prev_positions[i3];
                                        self.positions[i3 + 2] = self.prev_positions[i3 + 2];
                                    } else if dt_len > 1e-12 {
                                        let s = (dt_len - max_fric) / dt_len;
                                        self.positions[i3] = self.prev_positions[i3] + dtx * s;
                                        self.positions[i3 + 2] =
                                            self.prev_positions[i3 + 2] + dtz * s;
                                    }
                                }
                                if sub + 1 == substeps {
                                    *touched = true;
                                }
                            }
                        }
                    }
                    self.press_plate_y = py;
                }

                if use_ogc {
                    let clamped = clamp_ogc_displacement(
                        &mut self.positions,
                        &self.contact_detect_positions,
                        &self.ogc_state,
                        ogc_sphere_mode,
                        &mut self.ogc_mom,
                        &mut ogc_any_clamped,
                    );
                    if clamped && self.settings.press_plate_enabled {
                        let plate_half = (self.settings.press_plate_size_cm * 0.005).max(0.0);
                        let pcx = self.plate_cx;
                        let pcz = self.plate_cz;
                        let mut max_vy = self.press_plate_y;
                        for i in 0..n_v {
                            let in_fp = plate_half <= 1e-6
                                || ((self.positions[i * 3] - pcx).abs() <= plate_half
                                    && (self.positions[i * 3 + 2] - pcz).abs() <= plate_half);
                            if in_fp {
                                max_vy = max_vy.max(self.positions[i * 3 + 1]);
                            }
                        }
                        self.press_plate_y = max_vy;
                    }
                }

                if measure_residual {
                    let max_sq = self
                        .positions
                        .as_chunks::<3>()
                        .0
                        .iter()
                        .zip(self.residual_scratch.as_chunks::<3>().0)
                        .map(|(p, q)| {
                            let (dx, dy, dz) = (p[0] - q[0], p[1] - q[1], p[2] - q[2]);
                            dx * dx + dy * dy + dz * dz
                        })
                        .fold(0.0_f64, f64::max);
                    self.last_convergence_residual = max_sq.sqrt() / avg_edge;
                }
            }

            // 3g. Once-per-substep Coulomb tangential friction from accumulated lambda_n + OGC saturation check
            if contact_allowed && !self.contacts.is_empty() {
                apply_substep_contact_friction(
                    &mut self.positions,
                    &self.prev_positions,
                    &self.inv_mass,
                    inv_mass_scale,
                    friction_mu,
                    &self.contacts,
                    &mut self.contact_vert_deg,
                    &mut self.contact_deltas,
                    &mut self.contact_touched,
                );
                if use_ogc {
                    clamp_ogc_displacement(
                        &mut self.positions,
                        &self.contact_detect_positions,
                        &self.ogc_state,
                        ogc_sphere_mode,
                        &mut self.ogc_mom,
                        &mut ogc_any_clamped,
                    );
                }
                let inv_dt_sq_sub = 1.0 / dt_sq;
                let mut sub_active = 0usize;
                for c in &self.contacts {
                    if c.lambda_n > 0.0 {
                        sub_active += 1;
                        let fn_c = c.lambda_n * inv_dt_sq_sub;
                        accum_total_contact_force_n += fn_c;
                        let (fx, fy, fz) = (c.snx * fn_c, c.sny * fn_c, c.snz * fn_c);
                        for (v, w) in [(c.v0, c.w0), (c.v1, c.w1), (c.v2, c.w2), (c.v3, c.w3)] {
                            self.vert_contact_force[v][0] += fx * w;
                            self.vert_contact_force[v][1] += fy * w;
                            self.vert_contact_force[v][2] += fz * w;
                        }
                    }
                }
                if sub_active > 0 {
                    frame_had_contacts = true;
                    contact_stride = contact_stride.min(active_contact_stride);
                }
            }
            // 3h. Once-per-substep per-vertex Coulomb floor friction using total accumulated normal
            //     penetration across all constraint iterations (prevents frictionless slip on it >= 1).
            if self.settings.floor_enabled {
                let fy = self.floor_y;
                let mut any_floor_moved = false;
                for i in 0..n_v {
                    let pen = self.floor_pen_scratch[i];
                    if pen > 0.0 {
                        self.floor_pen_scratch[i] = 0.0;
                        let i3 = i * 3;
                        if self.positions[i3 + 1] < fy {
                            self.positions[i3 + 1] = fy;
                            any_floor_moved = true;
                        }
                        let vert_mu = self.mat_table.vert_friction_mu[i];
                        if vert_mu > 1e-4 {
                            let dtx = self.positions[i3] - self.prev_positions[i3];
                            let dtz = self.positions[i3 + 2] - self.prev_positions[i3 + 2];
                            let dt_len = (dtx * dtx + dtz * dtz).sqrt();
                            let max_fric = vert_mu * pen;
                            if dt_len <= max_fric {
                                self.positions[i3] = self.prev_positions[i3];
                                self.positions[i3 + 2] = self.prev_positions[i3 + 2];
                                any_floor_moved = true;
                            } else if dt_len > 1e-12 {
                                let s = (dt_len - max_fric) / dt_len;
                                self.positions[i3] = self.prev_positions[i3] + dtx * s;
                                self.positions[i3 + 2] = self.prev_positions[i3 + 2] + dtz * s;
                                any_floor_moved = true;
                            }
                        }
                    }
                }
                if any_floor_moved && use_ogc {
                    clamp_ogc_displacement(
                        &mut self.positions,
                        &self.contact_detect_positions,
                        &self.ogc_state,
                        ogc_sphere_mode,
                        &mut self.ogc_mom,
                        &mut ogc_any_clamped,
                    );
                }
            }
            if use_ogc
                && check_ogc_saturation(
                    &self.positions,
                    &self.contact_detect_positions,
                    &self.ogc_state,
                    ogc_sphere_mode,
                )
            {
                force_redetect = true;
                frame_ogc_saturated = true;
                contact_stride = (contact_stride / 2).max(1);
            }

            // 4. Velocity update (parallel for large meshes)
            let inv_dt = 1.0 / dt;
            let inv_dt_damp = inv_dt * damping;
            if n_v >= 1536 {
                let pos = &self.positions;
                let prev = &self.prev_positions;
                self.velocities
                    .par_chunks_exact_mut(3)
                    .enumerate()
                    .with_min_len(256)
                    .for_each(|(i, v)| {
                        let i3 = i * 3;
                        let mut vx = (pos[i3] - prev[i3]) * inv_dt_damp;
                        let mut vy = (pos[i3 + 1] - prev[i3 + 1]) * inv_dt_damp;
                        let mut vz = (pos[i3 + 2] - prev[i3 + 2]) * inv_dt_damp;
                        if use_global_clamps {
                            let spd_sq = vx * vx + vy * vy + vz * vz;
                            if spd_sq > max_speed_sq {
                                let s = max_speed / spd_sq.sqrt();
                                vx *= s;
                                vy *= s;
                                vz *= s;
                                speed_clamped.store(true, AtomicOrdering::Relaxed);
                            }
                        }
                        v[0] = vx;
                        v[1] = vy;
                        v[2] = vz;
                    });
            } else {
                for i in 0..n_v {
                    let i3 = i * 3;
                    let mut vx = (self.positions[i3] - self.prev_positions[i3]) * inv_dt_damp;
                    let mut vy =
                        (self.positions[i3 + 1] - self.prev_positions[i3 + 1]) * inv_dt_damp;
                    let mut vz =
                        (self.positions[i3 + 2] - self.prev_positions[i3 + 2]) * inv_dt_damp;
                    if use_global_clamps {
                        let spd_sq = vx * vx + vy * vy + vz * vz;
                        if spd_sq > max_speed_sq {
                            let s = max_speed / spd_sq.sqrt();
                            vx *= s;
                            vy *= s;
                            vz *= s;
                            speed_clamped.store(true, AtomicOrdering::Relaxed);
                        }
                    }
                    self.velocities[i3] = vx;
                    self.velocities[i3 + 1] = vy;
                    self.velocities[i3 + 2] = vz;
                }
            }
            if self.settings.press_plate_enabled {
                self.press_plate_vel = ((self.press_plate_y - prev_plate_y) * inv_dt_damp)
                    .clamp(-max_speed, max_speed);
            }

            if use_ogc && !ogc_sphere_mode && ogc_any_clamped {
                apply_ogc_clamp_reaction(
                    &self.mesh,
                    &self.contact_detect_positions,
                    &self.inv_mass,
                    &mut self.velocities,
                    &self.ogc_state,
                    &mut self.ogc_mom,
                    &mut self.ogc_react,
                    &mut ogc_any_clamped,
                    inv_dt_damp,
                    max_speed,
                );
            }

            // 4a. Galilean-invariant pairwise inelastic normal contact damping on active contacts
            for c in &self.contacts {
                if c.lambda_n <= 0.0 {
                    continue;
                }
                let (i0, i1, i2, i3) = (c.v0 * 3, c.v1 * 3, c.v2 * 3, c.v3 * 3);
                let rvx = c.w0 * self.velocities[i0]
                    + c.w1 * self.velocities[i1]
                    + c.w2 * self.velocities[i2]
                    + c.w3 * self.velocities[i3];
                let rvy = c.w0 * self.velocities[i0 + 1]
                    + c.w1 * self.velocities[i1 + 1]
                    + c.w2 * self.velocities[i2 + 1]
                    + c.w3 * self.velocities[i3 + 1];
                let rvz = c.w0 * self.velocities[i0 + 2]
                    + c.w1 * self.velocities[i1 + 2]
                    + c.w2 * self.velocities[i2 + 2]
                    + c.w3 * self.velocities[i3 + 2];
                let rel_vn = rvx * c.snx + rvy * c.sny + rvz * c.snz;
                if rel_vn >= -1e-9 {
                    continue;
                }
                let im0 = self.inv_mass[c.v0];
                let im1 = self.inv_mass[c.v1];
                let im2 = self.inv_mass[c.v2];
                let im3 = self.inv_mass[c.v3];
                let denom =
                    c.w0 * c.w0 * im0 + c.w1 * c.w1 * im1 + c.w2 * c.w2 * im2 + c.w3 * c.w3 * im3;
                if denom < 1e-12 {
                    continue;
                }
                let j_n = (rel_vn * 0.75) / denom;
                let ix = c.snx * j_n;
                let iy = c.sny * j_n;
                let iz = c.snz * j_n;
                let (k0, k1, k2, k3) = (c.w0 * im0, c.w1 * im1, c.w2 * im2, c.w3 * im3);
                self.velocities[i0] -= ix * k0;
                self.velocities[i0 + 1] -= iy * k0;
                self.velocities[i0 + 2] -= iz * k0;
                self.velocities[i1] -= ix * k1;
                self.velocities[i1 + 1] -= iy * k1;
                self.velocities[i1 + 2] -= iz * k1;
                self.velocities[i2] -= ix * k2;
                self.velocities[i2 + 1] -= iy * k2;
                self.velocities[i2 + 2] -= iz * k2;
                self.velocities[i3] -= ix * k3;
                self.velocities[i3 + 1] -= iy * k3;
                self.velocities[i3 + 2] -= iz * k3;
            }

            // 4b. Internal Rayleigh edge damping (strided to ~6/frame & graph-colored parallel)
            if sub % damp_stride == 0 || sub + 1 == substeps {
                self.apply_rayleigh_damping(rayleigh_beta);
            }
        }
        // Sync final per-substep sealed/flow-limited pressures & frame-averaged valve flow back to chamber maps
        if has_sealed_chambers && self.step_count >= self.seam_close_steps {
            let inv_subs = 1.0 / (substeps as f64);
            for idx_c in 0..self.chamber_ids_scratch.len() {
                let cid = self.chamber_ids_scratch[idx_c];
                if let Some(gas) = self.chamber_gas.get_mut(&cid)
                    && (gas.sealed
                        || gas.valve != ValveAction::Closed
                        || gas.regulated_flow_limited)
                    && gas.mass_initialized
                    && cid >= 0
                    && (cid as usize) < p_table.len()
                {
                    let p_final = p_table[cid as usize];
                    self.effective_pressures_pa.insert(cid, p_final);
                    if gas.sealed || gas.valve != ValveAction::Closed {
                        self.target_pressures_pa.insert(cid, p_final);
                    }
                    gas.last_flow_kg_s = sealed_flow_accum[cid as usize] * inv_subs;
                }
            }
        } else {
            // Still allow compressor to recharge a finite reservoir when no chambers are active
            self.reservoir.step(0.0, frame_dt);
        }
        let inv_subs_f = 1.0 / (substeps as f64);
        if contact_allowed {
            for i in 0..n_v {
                self.vert_contact_force[i][0] *= inv_subs_f;
                self.vert_contact_force[i][1] *= inv_subs_f;
                self.vert_contact_force[i][2] *= inv_subs_f;
                let f = self.vert_contact_force[i];
                let f_mag = (f[0] * f[0] + f[1] * f[1] + f[2] * f[2]).sqrt();
                let area = self.mesh.vert_area[i].max(1e-8);
                self.vert_contact_pressure_scratch[i] = (f_mag / area) * 1e-3;
            }
            let (avg_p_kpa, _) = self.failure_kernel.max_cloth_averaged(
                &self.vert_contact_pressure_scratch,
                &self.vert_contact_pressure_scratch,
            );
            let mut active_cnt = 0usize;
            let mut max_pen_mm = 0.0_f64;
            for c in &self.contacts {
                let (i0, i1, i2, i3) = (c.v0 * 3, c.v1 * 3, c.v2 * 3, c.v3 * 3);
                let rx = c.w0 * self.positions[i0]
                    + c.w1 * self.positions[i1]
                    + c.w2 * self.positions[i2]
                    + c.w3 * self.positions[i3];
                let ry = c.w0 * self.positions[i0 + 1]
                    + c.w1 * self.positions[i1 + 1]
                    + c.w2 * self.positions[i2 + 1]
                    + c.w3 * self.positions[i3 + 1];
                let rz = c.w0 * self.positions[i0 + 2]
                    + c.w1 * self.positions[i1 + 2]
                    + c.w2 * self.positions[i2 + 2]
                    + c.w3 * self.positions[i3 + 2];
                let sep = rx * c.snx + ry * c.sny + rz * c.snz;
                let pen_mm = (c.d_target - sep).max(0.0) * 1000.0;
                max_pen_mm = max_pen_mm.max(pen_mm);
                if c.lambda_n > 0.0 || sep < c.d_target {
                    active_cnt += 1;
                }
            }
            self.last_total_contact_force_n = accum_total_contact_force_n * inv_subs_f;
            self.last_max_contact_pressure_kpa = avg_p_kpa;
            self.last_max_penetration_mm = max_pen_mm;
            self.last_active_contact_count = active_cnt;
        } else {
            self.last_total_contact_force_n = 0.0;
            self.last_max_contact_pressure_kpa = 0.0;
            self.last_max_penetration_mm = 0.0;
            self.last_active_contact_count = 0;
        }
        self.ogc_saturated_last_frame = frame_ogc_saturated;
        self.had_contacts_last_step = frame_had_contacts;
        self.last_sub_tri_hash_valid = last_sub_tri_hash_valid;
        self.last_inv_mass_scale = inv_mass_scale;
        self.attempt_clamp_flags = 0;
        if disp_clamped.load(AtomicOrdering::Relaxed) {
            self.attempt_clamp_flags |= STAB_DISP_CLAMP;
        }
        if speed_clamped.load(AtomicOrdering::Relaxed) {
            self.attempt_clamp_flags |= STAB_SPEED_CLAMP;
        }

        // Update physical seam stitch tension readouts (N/cm) & press plate equilibrium metrics
        let inv_dt_sq = 1.0 / dt_sq;
        if self.settings.press_plate_enabled {
            let f_plate = (plate_impulse_sum / (substeps as f64)) * inv_dt_sq;
            self.last_plate_force_n = self.last_plate_force_n * 0.75 + f_plate * 0.25;
            let mut area = 0.0;
            for (&touched, &va) in self.plate_touched_scratch.iter().zip(&self.mesh.vert_area) {
                if touched {
                    area += va;
                }
            }
            self.last_plate_contact_area_m2 = area;
        } else {
            self.last_plate_force_n = 0.0;
            self.last_plate_contact_area_m2 = 0.0;
        }
        // For multi-way (3+ piece) T-junction seams, accumulate resultant vector stitch force per
        // (seam_idx, vertex) node so baffle seam forces split across sibling stitches are never
        // under-reported, while distinct seams sharing a corner vertex never double-count.
        let mut node_multiway_f: Vec<[f64; 3]> = if self.num_multiway_nodes > 0 {
            vec![[0.0; 3]; self.num_multiway_nodes]
        } else {
            Vec::new()
        };
        if self.num_multiway_nodes > 0 {
            for (s, st) in self.mesh.seam_stitches.iter().enumerate() {
                if st.stiffness_scale >= 0.99 {
                    continue;
                }
                let a3 = st.v_a * 3;
                let b3 = st.v_b * 3;
                let dx = self.positions[b3] - self.positions[a3];
                let dy = self.positions[b3 + 1] - self.positions[a3 + 1];
                let dz = self.positions[b3 + 2] - self.positions[a3 + 2];
                let dist = (dx * dx + dy * dy + dz * dz).sqrt();
                if dist < 1e-10 {
                    continue;
                }
                let scale = (-self.stitch_lambda[s] * inv_dt_sq) / dist;
                let fx = dx * scale;
                let fy = dy * scale;
                let fz = dz * scale;
                let (na, nb) = self.stitch_mw_nodes[s];
                node_multiway_f[na][0] += fx;
                node_multiway_f[na][1] += fy;
                node_multiway_f[na][2] += fz;
                node_multiway_f[nb][0] -= fx;
                node_multiway_f[nb][1] -= fy;
                node_multiway_f[nb][2] -= fz;
            }
        }
        for (s, st) in self.mesh.seam_stitches.iter().enumerate() {
            let f_n = if st.stiffness_scale < 0.99 {
                let (na, nb) = self.stitch_mw_nodes[s];
                let fa = node_multiway_f[na];
                let fb = node_multiway_f[nb];
                let ma = (fa[0] * fa[0] + fa[1] * fa[1] + fa[2] * fa[2]).sqrt();
                let mb = (fb[0] * fb[0] + fb[1] * fb[1] + fb[2] * fb[2]).sqrt();
                ma.max(mb)
            } else {
                self.stitch_lambda[s].abs() * inv_dt_sq
            };
            let n_per_cm = f_n / (st.spacing_m * 100.0).max(0.1);
            self.stitch_tension_n_per_cm[s] =
                self.stitch_tension_n_per_cm[s] * 0.75 + n_per_cm * 0.25;
        }
        if !use_ortho {
            for (e, ed) in self.mesh.cloth_edges.iter().enumerate() {
                let f_n = (-self.edge_lambda[e]).max(0.0) * inv_dt_sq;
                let n_per_cm = f_n / (ed.rest_len_m * 100.0).max(0.1);
                self.edge_tension_n_per_cm[e] =
                    self.edge_tension_n_per_cm[e] * 0.75 + n_per_cm * 0.25;
            }
        }

        self.step_count += 1;
        self.sim_time_s += frame_dt;
        self.compute_vertex_normals();
        self.compute_cloth_strain_and_tension(use_ortho, inv_dt_sq);
        if !self.mesh.chamber_surfaces.is_empty()
            && (self.step_count == 1 || self.step_count.is_multiple_of(15))
        {
            self.cached_overlap_liters = self.compute_chamber_overlap_liters();
        }
    }

    fn project_stitches(
        &mut self,
        reverse: bool,
        inv_mass_scale: f64,
        inv_dt_sq: f64,
        max_gap: f64,
    ) {
        const INV_SLIP_RATIO: f64 = 1.0 / 0.15;
        let n_s = self.mesh.seam_stitches.len();
        for idx in 0..n_s {
            let s = if reverse { n_s - 1 - idx } else { idx };
            let st = &self.mesh.seam_stitches[s];
            let a3 = st.v_a * 3;
            let b3 = st.v_b * 3;
            let dx = self.positions[b3] - self.positions[a3];
            let dy = self.positions[b3 + 1] - self.positions[a3 + 1];
            let dz = self.positions[b3 + 2] - self.positions[a3 + 2];
            let dist = (dx * dx + dy * dy + dz * dz).sqrt();
            if dist < 1e-10 {
                continue;
            }
            let wa = self.inv_mass[st.v_a] * inv_mass_scale;
            let wb = self.inv_mass[st.v_b] * inv_mass_scale;
            let eff_dist = dist.min(max_gap);
            let k_st = self.mat_table.stitch_k[s].max(1.0);
            let alpha_lin = inv_dt_sq / k_st;
            let d_slip = self.mat_table.stitch_slip_gap[s];
            let (c_eff, eff_alpha) = if d_slip > 0.0 && eff_dist > d_slip {
                (
                    eff_dist + (INV_SLIP_RATIO - 1.0) * d_slip,
                    alpha_lin * INV_SLIP_RATIO,
                )
            } else {
                (eff_dist, alpha_lin)
            };
            let dl = (-c_eff - eff_alpha * self.stitch_lambda[s]) / (wa + wb + eff_alpha);
            self.stitch_lambda[s] += dl;
            let corr = -dl / dist;
            let cx = dx * corr;
            let cy = dy * corr;
            let cz = dz * corr;
            self.positions[a3] += cx * wa;
            self.positions[a3 + 1] += cy * wa;
            self.positions[a3 + 2] += cz * wa;
            self.positions[b3] -= cx * wb;
            self.positions[b3 + 1] -= cy * wb;
            self.positions[b3 + 2] -= cz * wb;
        }
    }

    /// True 4-vertex XPBD discrete-shell signed dihedral bending (Bridson 2003 / Grinspun 2003).
    /// Uses `theta = atan2((n2 × n1)·e_hat, n1·n2)` so flat cloth (`theta = 0`) has zero `acos`
    /// singularity, exact translational/rotational invariance, and physically calibrated flexural rigidity.
    fn project_bending_pairs(&mut self, inv_mass_scale: f64, bend_alpha_base: f64) {
        if bend_alpha_base >= 1e29 {
            return;
        }
        let pairs = &self.mesh.bending_pairs;
        let hinge_scale = &self.mat_table.hinge_scale;
        let inv_m = &self.inv_mass;
        let pos_ptr = SyncMutPtr(self.positions.as_mut_ptr());
        let solve_bp = |b_idx: usize| {
            let bp = &pairs[b_idx];
            let (ie0, ie1, io0, io1) = (bp.e0 * 3, bp.e1 * 3, bp.opp0 * 3, bp.opp1 * 3);
            let seam_e0 = bp.e0_b != bp.e0;
            let seam_e1 = bp.e1_b != bp.e1;
            let ie0_b = bp.e0_b * 3;
            let ie1_b = bp.e1_b * 3;
            // SAFETY: bending hinges (including welded seam partners e0_b, e1_b) in each
            // domain/separator bucket are vertex-disjoint.
            unsafe {
                let pa0 = [pos_ptr.get(ie0), pos_ptr.get(ie0 + 1), pos_ptr.get(ie0 + 2)];
                let pa1 = [pos_ptr.get(ie1), pos_ptr.get(ie1 + 1), pos_ptr.get(ie1 + 2)];
                let pb0 = if seam_e0 {
                    [
                        pos_ptr.get(ie0_b),
                        pos_ptr.get(ie0_b + 1),
                        pos_ptr.get(ie0_b + 2),
                    ]
                } else {
                    pa0
                };
                let pb1 = if seam_e1 {
                    [
                        pos_ptr.get(ie1_b),
                        pos_ptr.get(ie1_b + 1),
                        pos_ptr.get(ie1_b + 2),
                    ]
                } else {
                    pa1
                };
                let pe0 = if seam_e0 {
                    v3_scale(v3_add(pa0, pb0), 0.5)
                } else {
                    pa0
                };
                let pe1 = if seam_e1 {
                    v3_scale(v3_add(pa1, pb1), 0.5)
                } else {
                    pa1
                };
                let po0 = [pos_ptr.get(io0), pos_ptr.get(io0 + 1), pos_ptr.get(io0 + 2)];
                let po1 = [pos_ptr.get(io1), pos_ptr.get(io1 + 1), pos_ptr.get(io1 + 2)];

                let e = v3_sub(pe1, pe0);
                let e_len_sq = v3_dot(e, e);
                if e_len_sq < 1e-14 {
                    return;
                }
                let e_len = e_len_sq.sqrt();
                let inv_e_len = 1.0 / e_len;
                let e_hat = v3_scale(e, inv_e_len);

                let n1_raw = v3_cross(e, v3_sub(po0, pe0));
                let n2_raw = v3_cross(v3_sub(po1, pe0), e);
                let a1_sq = v3_dot(n1_raw, n1_raw);
                let a2_sq = v3_dot(n2_raw, n2_raw);
                if a1_sq < 1e-16 || a2_sq < 1e-16 {
                    return;
                }
                let a1 = a1_sq.sqrt();
                let a2 = a2_sq.sqrt();
                let n1 = v3_scale(n1_raw, 1.0 / a1);
                let n2 = v3_scale(n2_raw, 1.0 / a2);

                let cos_th = v3_dot(n1, n2).clamp(-1.0, 1.0);
                let sin_th = v3_dot(v3_cross(n2, n1), e_hat);
                let theta = sin_th.atan2(cos_th);
                let c = (theta - bp.rest_angle).clamp(-0.6, 0.6);
                if c.abs() < 1e-6 {
                    return;
                }

                // Exact 4-vertex gradients of signed dihedral angle `theta`
                let inv_e_sq = 1.0 / e_len_sq;
                let s1 = e_len / a1;
                let s2 = e_len / a2;
                let qo0 = v3_scale(n1, s1);
                let qo1 = v3_scale(n2, s2);

                let c01 = v3_dot(v3_sub(po0, pe1), e) * inv_e_sq;
                let c00 = v3_dot(v3_sub(pe0, po0), e) * inv_e_sq;
                let c11 = v3_dot(v3_sub(po1, pe1), e) * inv_e_sq;
                let c10 = v3_dot(v3_sub(pe0, po1), e) * inv_e_sq;

                let qe0 = v3_add(v3_scale(qo0, c01), v3_scale(qo1, c11));
                let qe1 = v3_add(v3_scale(qo0, c00), v3_scale(qo1, c10));

                let wa0 = inv_m[bp.e0] * inv_mass_scale;
                let we0 = if seam_e0 {
                    let wb0 = inv_m[bp.e0_b] * inv_mass_scale;
                    let s = wa0 + wb0;
                    if s > 0.0 { (wa0 * wb0) / s } else { 0.0 }
                } else {
                    wa0
                };
                let wa1 = inv_m[bp.e1] * inv_mass_scale;
                let we1 = if seam_e1 {
                    let wb1 = inv_m[bp.e1_b] * inv_mass_scale;
                    let s = wa1 + wb1;
                    if s > 0.0 { (wa1 * wb1) / s } else { 0.0 }
                } else {
                    wa1
                };
                let wo0 = inv_m[bp.opp0] * inv_mass_scale;
                let wo1 = inv_m[bp.opp1] * inv_mass_scale;

                let denom = we0 * v3_dot(qe0, qe0)
                    + we1 * v3_dot(qe1, qe1)
                    + wo0 * v3_dot(qo0, qo0)
                    + wo1 * v3_dot(qo1, qo1);
                let alpha =
                    bend_alpha_base / (bp.geom_weight.max(0.5) * hinge_scale[b_idx]).max(1e-6);
                if denom + alpha < 1e-18 {
                    return;
                }
                let lam = -c / (denom + alpha);

                let (ke0, ke1, ko0, ko1) = (lam * we0, lam * we1, lam * wo0, lam * wo1);
                let dx0 = [qe0[0] * ke0, qe0[1] * ke0, qe0[2] * ke0];
                let dx1 = [qe1[0] * ke1, qe1[1] * ke1, qe1[2] * ke1];
                pos_ptr.set(ie0, pa0[0] + dx0[0]);
                pos_ptr.set(ie0 + 1, pa0[1] + dx0[1]);
                pos_ptr.set(ie0 + 2, pa0[2] + dx0[2]);
                if seam_e0 {
                    pos_ptr.set(ie0_b, pb0[0] + dx0[0]);
                    pos_ptr.set(ie0_b + 1, pb0[1] + dx0[1]);
                    pos_ptr.set(ie0_b + 2, pb0[2] + dx0[2]);
                }
                pos_ptr.set(ie1, pa1[0] + dx1[0]);
                pos_ptr.set(ie1 + 1, pa1[1] + dx1[1]);
                pos_ptr.set(ie1 + 2, pa1[2] + dx1[2]);
                if seam_e1 {
                    pos_ptr.set(ie1_b, pb1[0] + dx1[0]);
                    pos_ptr.set(ie1_b + 1, pb1[1] + dx1[1]);
                    pos_ptr.set(ie1_b + 2, pb1[2] + dx1[2]);
                }
                pos_ptr.set(io0, po0[0] + qo0[0] * ko0);
                pos_ptr.set(io0 + 1, po0[1] + qo0[1] * ko0);
                pos_ptr.set(io0 + 2, po0[2] + qo0[2] * ko0);
                pos_ptr.set(io1, po1[0] + qo1[0] * ko1);
                pos_ptr.set(io1 + 1, po1[1] + qo1[1] * ko1);
                pos_ptr.set(io1 + 2, po1[2] + qo1[2] * ko1);
            }
        };
        run_partition(&self.mesh.bend_partition, false, solve_bp);
    }

    fn apply_rayleigh_damping(&mut self, rayleigh_beta: f64) {
        let edges = &self.mesh.cloth_edges;
        let pos = &self.positions;
        let inv_m = &self.inv_mass;
        let vel_ptr = SyncMutPtr(self.velocities.as_mut_ptr());
        let damp_edge = |e: usize| {
            let ed = &edges[e];
            let a3 = ed.v0 * 3;
            let b3 = ed.v1 * 3;
            let dx = pos[b3] - pos[a3];
            let dy = pos[b3 + 1] - pos[a3 + 1];
            let dz = pos[b3 + 2] - pos[a3 + 2];
            let d_sq = dx * dx + dy * dy + dz * dz;
            if d_sq < 1e-12 {
                return;
            }
            let wa = inv_m[ed.v0];
            let wb = inv_m[ed.v1];
            let w_sum = wa + wb;
            if w_sum < 1e-12 {
                return;
            }
            // SAFETY: cloth edges in each color bucket are vertex-disjoint.
            unsafe {
                let (vax, vay, vaz) = (vel_ptr.get(a3), vel_ptr.get(a3 + 1), vel_ptr.get(a3 + 2));
                let (vbx, vby, vbz) = (vel_ptr.get(b3), vel_ptr.get(b3 + 1), vel_ptr.get(b3 + 2));
                let proj = ((vbx - vax) * dx + (vby - vay) * dy + (vbz - vaz) * dz) / d_sq;
                let k = (proj * rayleigh_beta) / w_sum;
                let jx = dx * k;
                let jy = dy * k;
                let jz = dz * k;
                vel_ptr.set(a3, vax + jx * wa);
                vel_ptr.set(a3 + 1, vay + jy * wa);
                vel_ptr.set(a3 + 2, vaz + jz * wa);
                vel_ptr.set(b3, vbx - jx * wb);
                vel_ptr.set(b3 + 1, vby - jy * wb);
                vel_ptr.set(b3 + 2, vbz - jz * wb);
            }
        };
        run_partition(&self.mesh.edge_partition, false, damp_edge);
    }

    fn project_cloth_edges(&mut self, reverse: bool, inv_mass_scale: f64, dt_sq: f64) {
        let edges = &self.mesh.cloth_edges;
        let inv_m = &self.inv_mass;
        let stiffness = &self.edge_stiffness;
        let pos_ptr = SyncMutPtr(self.positions.as_mut_ptr());
        let lam_ptr = SyncMutPtr(self.edge_lambda.as_mut_ptr());
        let clam_ptr = SyncMutPtr(self.edge_comp_lambda.as_mut_ptr());

        let solve_edge = |e: usize| {
            let ed = &edges[e];
            let a3 = ed.v0 * 3;
            let b3 = ed.v1 * 3;
            // SAFETY: cloth edges in each color bucket are vertex-disjoint and have unique indices `e`.
            unsafe {
                let (ax, ay, az) = (pos_ptr.get(a3), pos_ptr.get(a3 + 1), pos_ptr.get(a3 + 2));
                let (bx, by, bz) = (pos_ptr.get(b3), pos_ptr.get(b3 + 1), pos_ptr.get(b3 + 2));
                let dx = bx - ax;
                let dy = by - ay;
                let dz = bz - az;
                let dist = (dx * dx + dy * dy + dz * dz).sqrt();
                if dist < 1e-10 {
                    return;
                }
                let c = dist - ed.rest_len_m;
                let wa = inv_m[ed.v0] * inv_mass_scale;
                let wb = inv_m[ed.v1] * inv_mass_scale;
                let mut dl = 0.0;
                let el = lam_ptr.get(e);
                let ecl = clam_ptr.get(e);
                if c > 0.0 || el < 0.0 {
                    let alpha = 1.0 / (stiffness[e] * dt_sq);
                    let raw = (-c - alpha * el) / (wa + wb + alpha);
                    let nxt = (el + raw).min(0.0);
                    dl = nxt - el;
                    lam_ptr.set(e, nxt);
                } else if c < 0.0 || ecl > 0.0 {
                    let alpha = 1.0 / (stiffness[e] * newton_ipc::elements::COMP_RATIO * dt_sq);
                    let raw = (-c - alpha * ecl) / (wa + wb + alpha);
                    let nxt = (ecl + raw).max(0.0);
                    dl = nxt - ecl;
                    clam_ptr.set(e, nxt);
                }
                if dl.abs() < 1e-14 {
                    return;
                }
                let corr = -dl / dist;
                let cx = dx * corr;
                let cy = dy * corr;
                let cz = dz * corr;
                pos_ptr.set(a3, ax + cx * wa);
                pos_ptr.set(a3 + 1, ay + cy * wa);
                pos_ptr.set(a3 + 2, az + cz * wa);
                pos_ptr.set(b3, bx - cx * wb);
                pos_ptr.set(b3 + 1, by - cy * wb);
                pos_ptr.set(b3 + 2, bz - cz * wb);
            }
        };

        run_partition(&self.mesh.edge_partition, reverse, solve_edge);
    }

    #[allow(clippy::too_many_arguments)]
    fn project_woven_triangles(
        &mut self,
        reverse: bool,
        reset_lambdas: bool,
        inv_mass_scale: f64,
        mat_solve: &[MatSolve],
    ) {
        let woven_tris = &self.mesh.woven_tris;
        let tri_mat = &self.mat_table.tri_mat;
        let inv_m = &self.inv_mass;

        let pos_ptr = SyncMutPtr(self.positions.as_mut_ptr());
        let lam_ptr = SyncMutPtr(self.tri_lambdas.as_mut_ptr());

        let solve_tri = |t: usize| {
            let wt = woven_tris[t];
            let inv_area = wt.inv_area;
            if inv_area == 0.0 {
                if reset_lambdas {
                    unsafe {
                        lam_ptr.set(t, [0.0; 6]);
                    }
                }
                return;
            }

            let i0 = wt.i0;
            let i1 = wt.i1;
            let i2 = wt.i2;
            let p0 = i0 * 3;
            let p1 = i1 * 3;
            let p2 = i2 * 3;
            let ms = &mat_solve[tri_mat[t] as usize];

            // SAFETY: every domain in `tri_partition` is vertex-disjoint and has unique `t`.
            unsafe {
                let mut lam = if reset_lambdas {
                    [0.0; 6]
                } else {
                    lam_ptr.get(t)
                };
                let (mut x0, mut y0, mut z0) =
                    (pos_ptr.get(p0), pos_ptr.get(p0 + 1), pos_ptr.get(p0 + 2));
                let (mut x1, mut y1, mut z1) =
                    (pos_ptr.get(p1), pos_ptr.get(p1 + 1), pos_ptr.get(p1 + 2));
                let (mut x2, mut y2, mut z2) =
                    (pos_ptr.get(p2), pos_ptr.get(p2 + 1), pos_ptr.get(p2 + 2));

                let w0 = inv_m[i0] * inv_mass_scale;
                let w1 = inv_m[i1] * inv_mass_scale;
                let w2 = inv_m[i2] * inv_mass_scale;

                let (a0, a1, a2) = (wt.a0, wt.a1, wt.a2);
                let (b0, b1, b2) = (wt.b0, wt.b1, wt.b2);

                let (wa0, wa1, wa2) = (w0 * a0, w1 * a1, w2 * a2);
                let (wb0, wb1, wb2) = (w0 * b0, w1 * b1, w2 * b2);

                // 1. Weft yarn stretch: C_u = ||w_u|| - 1
                {
                    let wux = a0 * x0 + a1 * x1 + a2 * x2;
                    let wuy = a0 * y0 + a1 * y1 + a2 * y2;
                    let wuz = a0 * z0 + a1 * z1 + a2 * z2;
                    let len_u = (wux * wux + wuy * wuy + wuz * wuz).sqrt();
                    if len_u > 1e-9 {
                        let cu = len_u - 1.0;
                        let denom_u = wa0 * a0 + wa1 * a1 + wa2 * a2;
                        let mut dl = 0.0;
                        if cu > 0.0 || lam[0] < 0.0 {
                            let (c, inv_e) = ms.weft_branch(cu);
                            let alpha = inv_e * inv_area;
                            let raw = (-c - alpha * lam[0]) / (denom_u + alpha);
                            let nxt = (lam[0] + raw).min(0.0);
                            dl = nxt - lam[0];
                            lam[0] = nxt;
                        } else if cu < 0.0 || lam[1] > 0.0 {
                            let alpha = ms.inv_e_weft_comp * inv_area;
                            let raw = (-cu - alpha * lam[1]) / (denom_u + alpha);
                            let nxt = (lam[1] + raw).max(0.0);
                            dl = nxt - lam[1];
                            lam[1] = nxt;
                        }
                        if dl != 0.0 {
                            let s = dl / len_u;
                            let (ux, uy, uz) = (wux * s, wuy * s, wuz * s);
                            x0 += ux * wa0;
                            y0 += uy * wa0;
                            z0 += uz * wa0;
                            x1 += ux * wa1;
                            y1 += uy * wa1;
                            z1 += uz * wa1;
                            x2 += ux * wa2;
                            y2 += uy * wa2;
                            z2 += uz * wa2;
                        }
                    }
                }

                // 2. Warp yarn stretch: C_v = ||w_v|| - 1
                {
                    let wvx = b0 * x0 + b1 * x1 + b2 * x2;
                    let wvy = b0 * y0 + b1 * y1 + b2 * y2;
                    let wvz = b0 * z0 + b1 * z1 + b2 * z2;
                    let len_v = (wvx * wvx + wvy * wvy + wvz * wvz).sqrt();
                    if len_v > 1e-9 {
                        let cv = len_v - 1.0;
                        let denom_v = wb0 * b0 + wb1 * b1 + wb2 * b2;
                        let mut dl = 0.0;
                        if cv > 0.0 || lam[2] < 0.0 {
                            let (c, inv_e) = ms.warp_branch(cv);
                            let alpha = inv_e * inv_area;
                            let raw = (-c - alpha * lam[2]) / (denom_v + alpha);
                            let nxt = (lam[2] + raw).min(0.0);
                            dl = nxt - lam[2];
                            lam[2] = nxt;
                        } else if cv < 0.0 || lam[3] > 0.0 {
                            let alpha = ms.inv_e_warp_comp * inv_area;
                            let raw = (-cv - alpha * lam[3]) / (denom_v + alpha);
                            let nxt = (lam[3] + raw).max(0.0);
                            dl = nxt - lam[3];
                            lam[3] = nxt;
                        }
                        if dl != 0.0 {
                            let s = dl / len_v;
                            let (vx, vy, vz) = (wvx * s, wvy * s, wvz * s);
                            x0 += vx * wb0;
                            y0 += vy * wb0;
                            z0 += vz * wb0;
                            x1 += vx * wb1;
                            y1 += vy * wb1;
                            z1 += vz * wb1;
                            x2 += vx * wb2;
                            y2 += vy * wb2;
                            z2 += vz * wb2;
                        }
                    }
                }

                // 3. Diagonal Bias / Trellis Shear + Weave Shear-Locking: C_s = w_u · w_v
                {
                    let wux = a0 * x0 + a1 * x1 + a2 * x2;
                    let wuy = a0 * y0 + a1 * y1 + a2 * y2;
                    let wuz = a0 * z0 + a1 * z1 + a2 * z2;
                    let wvx = b0 * x0 + b1 * x1 + b2 * x2;
                    let wvy = b0 * y0 + b1 * y1 + b2 * y2;
                    let wvz = b0 * z0 + b1 * z1 + b2 * z2;

                    let cs = wux * wvx + wuy * wvy + wuz * wvz;
                    let g0x = a0 * wvx + b0 * wux;
                    let g0y = a0 * wvy + b0 * wuy;
                    let g0z = a0 * wvz + b0 * wuz;
                    let g1x = a1 * wvx + b1 * wux;
                    let g1y = a1 * wvy + b1 * wuy;
                    let g1z = a1 * wvz + b1 * wuz;
                    let g2x = a2 * wvx + b2 * wux;
                    let g2y = a2 * wvy + b2 * wuy;
                    let g2z = a2 * wvz + b2 * wuz;

                    let denom_s = w0 * (g0x * g0x + g0y * g0y + g0z * g0z)
                        + w1 * (g1x * g1x + g1y * g1y + g1z * g1z)
                        + w2 * (g2x * g2x + g2y * g2y + g2z * g2z);

                    if denom_s > 1e-12 {
                        let alpha_s = ms.inv_g_bias * inv_area;
                        let sin_lock = ms.sin_lock;
                        let d_ls = (-cs - alpha_s * lam[4]) / (denom_s + alpha_s);
                        lam[4] += d_ls;

                        let mut d_lock = 0.0;
                        if cs > sin_lock || lam[5] < 0.0 {
                            let alpha_l = ms.inv_g_lock * inv_area;
                            let raw = (-(cs - sin_lock) - alpha_l * lam[5]) / (denom_s + alpha_l);
                            let nxt = (lam[5] + raw).min(0.0);
                            d_lock = nxt - lam[5];
                            lam[5] = nxt;
                        } else if cs < -sin_lock || lam[5] > 0.0 {
                            let alpha_l = ms.inv_g_lock * inv_area;
                            let raw = (-(cs + sin_lock) - alpha_l * lam[5]) / (denom_s + alpha_l);
                            let nxt = (lam[5] + raw).max(0.0);
                            d_lock = nxt - lam[5];
                            lam[5] = nxt;
                        }

                        let d_tot = d_ls + d_lock;
                        if d_tot != 0.0 {
                            let (k0, k1, k2) = (w0 * d_tot, w1 * d_tot, w2 * d_tot);
                            x0 += g0x * k0;
                            y0 += g0y * k0;
                            z0 += g0z * k0;
                            x1 += g1x * k1;
                            y1 += g1y * k1;
                            z1 += g1z * k1;
                            x2 += g2x * k2;
                            y2 += g2y * k2;
                            z2 += g2z * k2;
                        }
                    }
                }

                lam_ptr.set(t, lam);
                pos_ptr.set(p0, x0);
                pos_ptr.set(p0 + 1, y0);
                pos_ptr.set(p0 + 2, z0);
                pos_ptr.set(p1, x1);
                pos_ptr.set(p1 + 1, y1);
                pos_ptr.set(p1 + 2, z1);
                pos_ptr.set(p2, x2);
                pos_ptr.set(p2 + 1, y2);
                pos_ptr.set(p2 + 2, z2);
            }
        };

        run_partition(&self.mesh.tri_partition, reverse, solve_tri);
    }

    pub fn compute_vertex_normals(&mut self) {
        self.vert_normals.fill(0.0);
        let pos = &self.positions;
        let tris = &self.mesh.triangles;
        let vn_ptr = SyncMutPtr(self.vert_normals.as_mut_ptr());
        let accum_norm = |t: usize| {
            let a3 = tris[t * 3] * 3;
            let b3 = tris[t * 3 + 1] * 3;
            let c3 = tris[t * 3 + 2] * 3;
            let e1x = pos[b3] - pos[a3];
            let e1y = pos[b3 + 1] - pos[a3 + 1];
            let e1z = pos[b3 + 2] - pos[a3 + 2];
            let e2x = pos[c3] - pos[a3];
            let e2y = pos[c3 + 1] - pos[a3 + 1];
            let e2z = pos[c3 + 2] - pos[a3 + 2];
            let nx = e1y * e2z - e1z * e2y;
            let ny = e1z * e2x - e1x * e2z;
            let nz = e1x * e2y - e1y * e2x;
            // SAFETY: triangles in each color bucket are vertex-disjoint.
            unsafe {
                vn_ptr.set(a3, vn_ptr.get(a3) + nx);
                vn_ptr.set(a3 + 1, vn_ptr.get(a3 + 1) + ny);
                vn_ptr.set(a3 + 2, vn_ptr.get(a3 + 2) + nz);
                vn_ptr.set(b3, vn_ptr.get(b3) + nx);
                vn_ptr.set(b3 + 1, vn_ptr.get(b3 + 1) + ny);
                vn_ptr.set(b3 + 2, vn_ptr.get(b3 + 2) + nz);
                vn_ptr.set(c3, vn_ptr.get(c3) + nx);
                vn_ptr.set(c3 + 1, vn_ptr.get(c3 + 1) + ny);
                vn_ptr.set(c3 + 2, vn_ptr.get(c3 + 2) + nz);
            }
        };
        run_partition(&self.mesh.tri_partition, false, accum_norm);
        if self.mesh.num_vertices >= 1536 {
            self.vert_normals
                .par_chunks_exact_mut(3)
                .with_min_len(256)
                .for_each(|n| {
                    let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
                    if l > 1e-12 {
                        let inv_l = 1.0 / l;
                        n[0] *= inv_l;
                        n[1] *= inv_l;
                        n[2] *= inv_l;
                    } else {
                        n[1] = 1.0;
                    }
                });
        } else {
            for i in 0..self.mesh.num_vertices {
                let i3 = i * 3;
                let l = (self.vert_normals[i3].powi(2)
                    + self.vert_normals[i3 + 1].powi(2)
                    + self.vert_normals[i3 + 2].powi(2))
                .sqrt();
                if l > 1e-12 {
                    let inv_l = 1.0 / l;
                    self.vert_normals[i3] *= inv_l;
                    self.vert_normals[i3 + 1] *= inv_l;
                    self.vert_normals[i3 + 2] *= inv_l;
                } else {
                    self.vert_normals[i3 + 1] = 1.0;
                }
            }
        }
    }

    fn compute_cloth_strain_and_tension(&mut self, use_ortho: bool, inv_dt_sq: f64) {
        self.vert_strain.fill(0.0);
        self.vert_tension_n_per_cm.fill(0.0);
        let pos = &self.positions;
        let tris = &self.mesh.triangles;
        let inv_dm = &self.mesh.tri_inv_dm;
        let tri_area = &self.mesh.tri_rest_area;
        let tri_lambdas = &self.tri_lambdas;

        self.vert_util.fill(0.0);
        let mats = &self.mat_table.mats;
        let tri_mat = &self.mat_table.tri_mat;
        let vs_ptr = SyncMutPtr(self.vert_strain.as_mut_ptr());
        let vt_ptr = SyncMutPtr(self.vert_tension_n_per_cm.as_mut_ptr());
        let tt_ptr = SyncMutPtr(self.tri_tension_n_per_cm.as_mut_ptr());
        let vu_ptr = SyncMutPtr(self.vert_util.as_mut_ptr());
        let tu_ptr = SyncMutPtr(self.tri_util.as_mut_ptr());

        let eval_tri = |t: usize| {
            let i0 = tris[t * 3];
            let i1 = tris[t * 3 + 1];
            let i2 = tris[t * 3 + 2];
            let (p0, p1, p2) = (i0 * 3, i1 * 3, i2 * 3);
            let e1x = pos[p1] - pos[p0];
            let e1y = pos[p1 + 1] - pos[p0 + 1];
            let e1z = pos[p1 + 2] - pos[p0 + 2];
            let e2x = pos[p2] - pos[p0];
            let e2y = pos[p2 + 1] - pos[p0 + 1];
            let e2z = pos[p2 + 2] - pos[p0 + 2];

            let t4 = t * 4;
            let (m00, m01, m10, m11) = (inv_dm[t4], inv_dm[t4 + 1], inv_dm[t4 + 2], inv_dm[t4 + 3]);
            let f0x = e1x * m00 + e2x * m10;
            let f0y = e1y * m00 + e2y * m10;
            let f0z = e1z * m00 + e2z * m10;
            let f1x = e1x * m01 + e2x * m11;
            let f1y = e1y * m01 + e2y * m11;
            let f1z = e1z * m01 + e2z * m11;

            let c00 = f0x * f0x + f0y * f0y + f0z * f0z;
            let c01 = f0x * f1x + f0y * f1y + f0z * f1z;
            let c11 = f1x * f1x + f1y * f1y + f1z * f1z;
            let trace = c00 + c11;
            let disc = ((c00 - c11) * (c00 - c11) + 4.0 * c01 * c01).sqrt();
            let lam_max = (0.5 * (trace + disc)).max(0.0);
            let strain_pct = ((lam_max.sqrt() - 1.0).max(0.0) * 100.0).min(100.0);

            // SAFETY: domains in `tri_partition` are vertex-disjoint and have unique `t`.
            unsafe {
                vs_ptr.set(i0, vs_ptr.get(i0).max(strain_pct));
                vs_ptr.set(i1, vs_ptr.get(i1).max(strain_pct));
                vs_ptr.set(i2, vs_ptr.get(i2).max(strain_pct));

                if use_ortho {
                    // Exact force-equilibrium principal membrane tension via XPBD Lagrange
                    // multipliers + Mohr's circle (N/cm): matches constitutive E*eps at
                    // convergence AND remains resolution-independent (matches seam lambda
                    // equilibrium) on fine meshes without artificial strain blow-up.
                    let area = tri_area[t].max(1e-10);
                    let inv_a = inv_dt_sq / area;
                    let lam = tri_lambdas[t];
                    let n_u = (-lam[0]).max(0.0) * inv_a;
                    let n_v = (-lam[2]).max(0.0) * inv_a;
                    let n_s = -(lam[4] + lam[5]) * inv_a;
                    let n_principal_n_per_cm =
                        (0.5 * (n_u + n_v) + (0.5 * (n_u - n_v)).hypot(n_s)) / 100.0;
                    let tn = tt_ptr.get(t) * 0.75 + n_principal_n_per_cm * 0.25;
                    tt_ptr.set(t, tn);
                    let util = mats[tri_mat[t] as usize].utilization(
                        n_u / 100.0,
                        n_v / 100.0,
                        n_principal_n_per_cm,
                    );
                    let tu = tu_ptr.get(t) * 0.75 + util * 0.25;
                    tu_ptr.set(t, tu);
                    // Area-weighted FEM nodal stress recovery (smooths 1-triangle corner slivers
                    // while preserving exact uniform fields and real multi-triangle tear zones).
                    let w_tri = area / 3.0;
                    let tw = tn * w_tri;
                    vt_ptr.set(i0, vt_ptr.get(i0) + tw);
                    vt_ptr.set(i1, vt_ptr.get(i1) + tw);
                    vt_ptr.set(i2, vt_ptr.get(i2) + tw);
                    let uw = tu * w_tri;
                    vu_ptr.set(i0, vu_ptr.get(i0) + uw);
                    vu_ptr.set(i1, vu_ptr.get(i1) + uw);
                    vu_ptr.set(i2, vu_ptr.get(i2) + uw);
                }
            }
        };

        run_partition(&self.mesh.tri_partition, false, eval_tri);

        if use_ortho {
            for i in 0..self.mesh.num_vertices {
                let va = self.mesh.vert_area[i];
                if va > 1e-10 {
                    self.vert_tension_n_per_cm[i] /= va;
                    self.vert_util[i] /= va;
                }
            }
        } else {
            for (e, ed) in self.mesh.cloth_edges.iter().enumerate() {
                let tn = self.edge_tension_n_per_cm[e];
                let m = &self.mat_table.mats[self.mat_table.edge_mat[e] as usize];
                let un = tn / m.s_warp.min(m.s_weft);
                self.vert_tension_n_per_cm[ed.v0] = self.vert_tension_n_per_cm[ed.v0].max(tn);
                self.vert_tension_n_per_cm[ed.v1] = self.vert_tension_n_per_cm[ed.v1].max(tn);
                self.vert_util[ed.v0] = self.vert_util[ed.v0].max(un);
                self.vert_util[ed.v1] = self.vert_util[ed.v1].max(un);
            }
        }
    }

    pub fn get_telemetry(&self) -> SimTelemetry {
        let pos = &self.positions;
        let mut volumes = Vec::with_capacity(self.mesh.chamber_surfaces.len());
        for surf in &self.mesh.chamber_surfaces {
            let mut vol_m3 = 0.0;
            for tri in surf.triangles.as_chunks::<3>().0 {
                let (a, b, c) = (tri[0] * 3, tri[1] * 3, tri[2] * 3);
                let (ax, ay, az) = (pos[a], pos[a + 1], pos[a + 2]);
                let (bx, by, bz) = (pos[b], pos[b + 1], pos[b + 2]);
                let (cx, cy, cz) = (pos[c], pos[c + 1], pos[c + 2]);
                vol_m3 += (ax * (by * cz - bz * cy)
                    + ay * (bz * cx - bx * cz)
                    + az * (bx * cy - by * cx))
                    / 6.0;
            }
            let eff_kpa = self
                .effective_pressures_pa
                .get(&surf.chamber_id)
                .copied()
                .unwrap_or(0.0)
                * 1e-3;
            let (air_mass_g, flow_rate_g_per_s, sealed) = self
                .chamber_gas
                .get(&surf.chamber_id)
                .map(|g| (g.air_mass_kg * 1000.0, g.last_flow_kg_s * 1000.0, g.sealed))
                .unwrap_or((0.0, 0.0, false));
            volumes.push(ChamberVolumeInfo {
                chamber_id: surf.chamber_id,
                volume_liters: vol_m3.abs() * 1000.0,
                pressure_kpa: eff_kpa,
                air_mass_g,
                flow_rate_g_per_s,
                sealed,
            });
        }

        // Exact bend angle between upper & lower bendRole axes relative to initial rest angle
        let cur_u = compute_role_axis(&self.mesh, pos, BendRole::Upper);
        let cur_l = compute_role_axis(&self.mesh, pos, BendRole::Lower);
        let dot_cur =
            (cur_u[0] * cur_l[0] + cur_u[1] * cur_l[1] + cur_u[2] * cur_l[2]).clamp(-1.0, 1.0);
        let dot_init = (self.init_upper_axis[0] * self.init_lower_axis[0]
            + self.init_upper_axis[1] * self.init_lower_axis[1]
            + self.init_upper_axis[2] * self.init_lower_axis[2])
            .clamp(-1.0, 1.0);
        let bend_angle_deg = (dot_cur.acos().to_degrees() - dot_init.acos().to_degrees()).abs();

        let max_cloth_strain_pct = self.vert_strain.iter().copied().fold(0.0_f64, f64::max);
        let peak_nodal_cloth_tension = if self.material.is_orthotropic() {
            self.vert_tension_n_per_cm
                .iter()
                .copied()
                .fold(0.0_f64, f64::max)
        } else {
            self.edge_tension_n_per_cm
                .iter()
                .copied()
                .fold(0.0_f64, f64::max)
        };
        let peak_nodal_cloth_util = self.vert_util.iter().copied().fold(0.0_f64, f64::max);

        // Characteristic-length (~1.5 cm) area/length-averaged failure metrics for mesh-independent SF
        let (max_cloth_tension, max_cloth_util) = self
            .failure_kernel
            .max_cloth_averaged(&self.vert_tension_n_per_cm, &self.vert_util);
        let (max_seam_tension, max_seam_util, peak_nodal_seam_tension, peak_nodal_seam_util) =
            self.failure_kernel.max_seam_averaged_with_util(
                &self.stitch_tension_n_per_cm,
                &self.mat_table.stitch_break_n_per_cm,
            );

        let cloth_sf = if max_cloth_util > 1e-6 {
            (1.0 / max_cloth_util).min(99.9)
        } else {
            99.9
        };
        let seam_sf = if max_seam_util > 1e-6 {
            (1.0 / max_seam_util).min(99.9)
        } else {
            99.9
        };
        let overall_sf = cloth_sf.min(seam_sf);
        let peak_cloth_sf = if peak_nodal_cloth_util > 1e-6 {
            (1.0 / peak_nodal_cloth_util).min(99.9)
        } else {
            99.9
        };
        let peak_seam_sf = if peak_nodal_seam_util > 1e-6 {
            (1.0 / peak_nodal_seam_util).min(99.9)
        } else {
            99.9
        };
        let peak_nodal_sf = peak_cloth_sf.min(peak_seam_sf);
        let will_break = overall_sf < 1.0;
        let failure_mode = if will_break {
            if seam_sf <= cloth_sf {
                "Seam Rip".into()
            } else {
                "Cloth Tear".into()
            }
        } else if overall_sf < 1.5 {
            "Marginal".into()
        } else {
            "Safe".into()
        };

        let weights = self
            .bound_weights
            .iter()
            .map(|bw| {
                let pos_m = self.weight_centroid_3d(bw);
                let lift_cm = (pos_m[1] - bw.init_pos_m[1]) * 100.0;
                WeightTelemetry {
                    id: bw.id.clone(),
                    name: bw.name.clone(),
                    mass_kg: bw.mass_kg,
                    force_n: if bw.enabled { bw.mass_kg * 9.81 } else { 0.0 },
                    enabled: bw.enabled,
                    pos_m,
                    lift_cm,
                }
            })
            .collect();

        SimTelemetry {
            step_count: self.step_count,
            sim_time_s: self.sim_time_s,
            last_step_ms: self.last_step_ms,
            vertex_count: self.mesh.num_vertices,
            triangle_count: self.mesh.num_triangles,
            bend_angle_deg,
            max_cloth_strain_pct,
            max_cloth_tension_n_per_cm: max_cloth_tension,
            max_seam_tension_n_per_cm: max_seam_tension,
            peak_nodal_cloth_tension_n_per_cm: peak_nodal_cloth_tension,
            peak_nodal_seam_tension_n_per_cm: peak_nodal_seam_tension,
            peak_nodal_safety_factor: peak_nodal_sf,
            cloth_safety_factor: cloth_sf,
            seam_safety_factor: seam_sf,
            overall_safety_factor: overall_sf,
            will_break,
            failure_mode,
            volumes,
            weights,
            overlap_liters: self.cached_overlap_liters,
            contact_count: self.last_active_contact_count,
            total_contact_force_n: self.last_total_contact_force_n,
            max_contact_pressure_kpa: self.last_max_contact_pressure_kpa,
            max_penetration_mm: self.last_max_penetration_mm,
            floor_y: self.floor_y,
            press_plate_y: self.press_plate_y,
            plate_force_n: self.last_plate_force_n,
            plate_contact_area_cm2: self.last_plate_contact_area_m2 * 1e4,
            plate_unloaded_height_cm: self.plate_unloaded_height_m * 100.0,
            plate_center_xz: [self.plate_cx, self.plate_cz],
            effective_resolution_cm: self.mesh.effective_resolution_cm,
            was_resolution_clamped: self.mesh.was_resolution_clamped,
            backtrack_count: self.backtrack_count,
            last_step_backtracked: self.last_step_backtracked,
            intersection_count: self.last_health.intersection_count,
            stabilization_flags: self.stab_flags,
            convergence_residual: self.last_convergence_residual,
            effective_mass_ratio: self.effective_mass_ratio(),
            newton_ipc: self.newton_ipc_telemetry(),
        }
    }

    pub fn capture_field_snapshot(
        &self,
        project: &InflatableProject,
        mesh_gen: u64,
    ) -> SimFieldSnapshot {
        let vert_strain_pct: Vec<f32> = self.vert_strain.iter().map(|&v| v as f32).collect();
        let vert_tension_n_per_cm: Vec<f32> = self
            .vert_tension_n_per_cm
            .iter()
            .map(|&v| v as f32)
            .collect();
        let vert_util: Vec<f32> = self.vert_util.iter().map(|&v| v as f32).collect();
        let stitch_tensions: Vec<f32> = self
            .stitch_tension_n_per_cm
            .iter()
            .map(|&v| v as f32)
            .collect();
        build_field_snapshot(
            &self.mesh,
            project,
            mesh_gen,
            self.step_count,
            self.positions.clone(),
            vert_strain_pct,
            vert_tension_n_per_cm,
            vert_util,
            &stitch_tensions,
            &self.mat_table.stitch_break_n_per_cm,
            &self.mat_table.stitch_cloth_break_n_per_cm,
        )
    }

    fn effective_mass_ratio(&self) -> f64 {
        let s = self.last_inv_mass_scale.max(1e-9);
        let (eff, real) = self
            .base_inv_mass
            .iter()
            .zip(&self.true_mass)
            .filter(|(im, _)| **im > 0.0)
            .fold((0.0, 0.0), |(e, r), (im, tm)| (e + 1.0 / (im * s), r + tm));
        if real > 0.0 { eff / real } else { 1.0 }
    }

    /// Measure both single-chamber self-overlap/inversion (via signed winding number W >= 2 or W < 0)
    /// and pairwise inter-chamber overlap (R3 / K3) in liters using analytical Z-ray intervals.
    pub fn compute_chamber_overlap_liters(&self) -> f64 {
        compute_chamber_overlap_liters_for_positions(&self.mesh, &self.positions)
    }
}

pub fn compute_chamber_overlap_liters_for_positions(mesh: &SimMesh, pos: &[f64]) -> f64 {
    let n_ch = mesh.chamber_surfaces.len();
    if n_ch == 0 {
        return 0.0;
    }

    struct TriProj {
        ax: f64,
        ay: f64,
        az: f64,
        bx: f64,
        by: f64,
        bz: f64,
        cx: f64,
        cy: f64,
        cz: f64,
        min_x: f64,
        max_x: f64,
        min_y: f64,
        max_y: f64,
    }
    let mut chamber_tris: Vec<Vec<TriProj>> = Vec::with_capacity(n_ch);
    let mut chamber_aabb: Vec<[f64; 6]> = Vec::with_capacity(n_ch);
    let mut chamber_sign: Vec<i32> = Vec::with_capacity(n_ch);

    for surf in &mesh.chamber_surfaces {
        let mut aabb = [
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ];
        let mut cx_sum = 0.0;
        let mut cy_sum = 0.0;
        let mut cz_sum = 0.0;
        let mut v_cnt = 0usize;
        let mut tlist = Vec::with_capacity(surf.triangles.len() / 3);
        for tri in surf.triangles.as_chunks::<3>().0 {
            let (a, b, c) = (tri[0] * 3, tri[1] * 3, tri[2] * 3);
            let (ax, ay, az) = (pos[a], pos[a + 1], pos[a + 2]);
            let (bx, by, bz) = (pos[b], pos[b + 1], pos[b + 2]);
            let (cx, cy, cz) = (pos[c], pos[c + 1], pos[c + 2]);
            cx_sum += ax + bx + cx;
            cy_sum += ay + by + cy;
            cz_sum += az + bz + cz;
            v_cnt += 3;
            let min_x = ax.min(bx).min(cx);
            let max_x = ax.max(bx).max(cx);
            let min_y = ay.min(by).min(cy);
            let max_y = ay.max(by).max(cy);
            let min_z = az.min(bz).min(cz);
            let max_z = az.max(bz).max(cz);
            aabb[0] = aabb[0].min(min_x);
            aabb[1] = aabb[1].max(max_x);
            aabb[2] = aabb[2].min(min_y);
            aabb[3] = aabb[3].max(max_y);
            aabb[4] = aabb[4].min(min_z);
            aabb[5] = aabb[5].max(max_z);
            tlist.push(TriProj {
                ax,
                ay,
                az,
                bx,
                by,
                bz,
                cx,
                cy,
                cz,
                min_x,
                max_x,
                min_y,
                max_y,
            });
        }
        // Compute signed volume relative to the chamber's own centroid so open seam gaps on
        // un-inflated initial meshes (far from the world origin) never invert `chamber_sign`.
        let inv_n = if v_cnt > 0 { 1.0 / (v_cnt as f64) } else { 0.0 };
        let (ox, oy, oz) = (cx_sum * inv_n, cy_sum * inv_n, cz_sum * inv_n);
        let mut vol_m3 = 0.0;
        for t in &tlist {
            let (ax, ay, az) = (t.ax - ox, t.ay - oy, t.az - oz);
            let (bx, by, bz) = (t.bx - ox, t.by - oy, t.bz - oz);
            let (cx, cy, cz) = (t.cx - ox, t.cy - oy, t.cz - oz);
            vol_m3 +=
                (ax * (by * cz - bz * cy) + ay * (bz * cx - bx * cz) + az * (bx * cy - by * cx))
                    / 6.0;
        }
        chamber_tris.push(tlist);
        chamber_aabb.push(aabb);
        chamber_sign.push(if vol_m3 >= 0.0 { 1 } else { -1 });
    }

    let ray_z_signed_hits =
        |tris: &[TriProj], orient: i32, rx: f64, ry: f64, out: &mut Vec<(f64, i32)>| {
            out.clear();
            for t in tris {
                if rx < t.min_x || rx > t.max_x || ry < t.min_y || ry > t.max_y {
                    continue;
                }
                let e1x = t.bx - t.ax;
                let e1y = t.by - t.ay;
                let e2x = t.cx - t.ax;
                let e2y = t.cy - t.ay;
                let det = e1x * e2y - e1y * e2x;
                if det.abs() < 1e-14 {
                    continue;
                }
                let dx = rx - t.ax;
                let dy = ry - t.ay;
                let inv_det = 1.0 / det;
                let u = (dx * e2y - dy * e2x) * inv_det;
                if !(0.0..=1.0).contains(&u) {
                    continue;
                }
                let v = (e1x * dy - e1y * dx) * inv_det;
                if v < 0.0 || u + v > 1.0 {
                    continue;
                }
                let z = t.az + u * (t.bz - t.az) + v * (t.cz - t.az);
                // Outward-oriented chamber: entering in +z hits a face with nz < 0 (+1), exiting hits nz > 0 (-1).
                let delta = if det < 0.0 { orient } else { -orient };
                out.push((z, delta));
            }
            out.sort_by(|a, b| a.0.total_cmp(&b.0));
        };

    let mut total_m3 = 0.0;
    let grid_n = 14usize;
    let mut hits_a: Vec<(f64, i32)> = Vec::with_capacity(16);
    let mut hits_b: Vec<(f64, i32)> = Vec::with_capacity(16);

    // 1. Single-chamber signed-winding self-overlap (W >= 2) and local inversion (W < 0)
    for i in 0..n_ch {
        if chamber_tris[i].is_empty() {
            continue;
        }
        let a = chamber_aabb[i];
        let (min_x, max_x) = (a[0], a[1]);
        let (min_y, max_y) = (a[2], a[3]);
        let (min_z, max_z) = (a[4], a[5]);
        if max_x - min_x < 1e-5 || max_y - min_y < 1e-5 || max_z - min_z < 1e-5 {
            continue;
        }
        let dx = (max_x - min_x) / (grid_n as f64);
        let dy = (max_y - min_y) / (grid_n as f64);
        let cell_area = dx * dy;
        for ix in 0..grid_n {
            let rx = min_x + ((ix as f64) + 0.371) * dx;
            for iy in 0..grid_n {
                let ry = min_y + ((iy as f64) + 0.613) * dy;
                ray_z_signed_hits(&chamber_tris[i], chamber_sign[i], rx, ry, &mut hits_a);
                if hits_a.len() < 2 {
                    continue;
                }
                let final_w: i32 = hits_a.iter().map(|&(_, d)| d).sum();
                if final_w != 0 {
                    // Ray clipped an open seam slit — ignore to avoid false positives
                    continue;
                }
                let mut w = 0i32;
                let mut z_self = 0.0;
                for k in 0..(hits_a.len() - 1) {
                    w += hits_a[k].1;
                    let dz = hits_a[k + 1].0 - hits_a[k].0;
                    if dz > 0.0 {
                        if w >= 2 {
                            z_self += ((w - 1) as f64) * dz;
                        } else if w < 0 {
                            z_self += ((-w) as f64) * dz;
                        }
                    }
                }
                total_m3 += z_self * cell_area;
            }
        }
    }

    // 2. Pairwise inter-chamber overlap (R3 / K3)
    for i in 0..n_ch {
        if chamber_tris[i].is_empty() {
            continue;
        }
        for j in (i + 1)..n_ch {
            if chamber_tris[j].is_empty() {
                continue;
            }
            let a = chamber_aabb[i];
            let b = chamber_aabb[j];
            let min_x = a[0].max(b[0]);
            let max_x = a[1].min(b[1]);
            let min_y = a[2].max(b[2]);
            let max_y = a[3].min(b[3]);
            let min_z = a[4].max(b[4]);
            let max_z = a[5].min(b[5]);
            if max_x - min_x < 1e-5 || max_y - min_y < 1e-5 || max_z - min_z < 1e-5 {
                continue;
            }
            let dx = (max_x - min_x) / (grid_n as f64);
            let dy = (max_y - min_y) / (grid_n as f64);
            let cell_area = dx * dy;
            for ix in 0..grid_n {
                let rx = min_x + ((ix as f64) + 0.371) * dx;
                for iy in 0..grid_n {
                    let ry = min_y + ((iy as f64) + 0.613) * dy;
                    ray_z_signed_hits(&chamber_tris[i], chamber_sign[i], rx, ry, &mut hits_a);
                    if hits_a.len() < 2 || hits_a.iter().map(|&(_, d)| d).sum::<i32>() != 0 {
                        continue;
                    }
                    ray_z_signed_hits(&chamber_tris[j], chamber_sign[j], rx, ry, &mut hits_b);
                    if hits_b.len() < 2 || hits_b.iter().map(|&(_, d)| d).sum::<i32>() != 0 {
                        continue;
                    }
                    let mut z_overlap = 0.0;
                    let mut wa = 0i32;
                    for ka in 0..(hits_a.len() - 1) {
                        wa += hits_a[ka].1;
                        if wa <= 0 {
                            continue;
                        }
                        let a0 = hits_a[ka].0;
                        let a1 = hits_a[ka + 1].0;
                        if a1 <= a0 {
                            continue;
                        }
                        let mut wb = 0i32;
                        for kb in 0..(hits_b.len() - 1) {
                            wb += hits_b[kb].1;
                            if wb <= 0 {
                                continue;
                            }
                            let lo = a0.max(hits_b[kb].0);
                            let hi = a1.min(hits_b[kb + 1].0);
                            if hi > lo {
                                z_overlap += hi - lo;
                            }
                        }
                    }
                    total_m3 += z_overlap * cell_area;
                }
            }
        }
    }
    total_m3 * 1000.0
}

fn compute_role_axis(mesh: &SimMesh, pos: &[f64], role: BendRole) -> [f64; 3] {
    let mut top_sum = [0.0; 3];
    let mut bot_sum = [0.0; 3];
    let mut top_cnt = 0usize;
    let mut bot_cnt = 0usize;
    for r in &mesh.piece_ranges {
        if r.bend_role != Some(role) {
            continue;
        }
        let mut min_v = f64::INFINITY;
        let mut max_v = f64::NEG_INFINITY;
        for i in r.vert_start..r.vert_end {
            let v = mesh.rest_uv[i * 2 + 1];
            min_v = min_v.min(v);
            max_v = max_v.max(v);
        }
        let span = (max_v - min_v).max(1e-5);
        for i in r.vert_start..r.vert_end {
            let v = mesh.rest_uv[i * 2 + 1];
            if v >= max_v - span * 0.25 {
                top_sum[0] += pos[i * 3];
                top_sum[1] += pos[i * 3 + 1];
                top_sum[2] += pos[i * 3 + 2];
                top_cnt += 1;
            } else if v <= min_v + span * 0.25 {
                bot_sum[0] += pos[i * 3];
                bot_sum[1] += pos[i * 3 + 1];
                bot_sum[2] += pos[i * 3 + 2];
                bot_cnt += 1;
            }
        }
    }
    if top_cnt == 0 || bot_cnt == 0 {
        return [0.0, 1.0, 0.0];
    }
    let dx = top_sum[0] / (top_cnt as f64) - bot_sum[0] / (bot_cnt as f64);
    let dy = top_sum[1] / (top_cnt as f64) - bot_sum[1] / (bot_cnt as f64);
    let dz = top_sum[2] / (top_cnt as f64) - bot_sum[2] / (bot_cnt as f64);
    let l = (dx * dx + dy * dy + dz * dz).sqrt();
    if l > 1e-9 {
        [dx / l, dy / l, dz / l]
    } else {
        [0.0, 1.0, 0.0]
    }
}

/// Isotropic-mode edge stiffness: project modulus × per-piece material ratio × length factor.
pub(crate) fn isotropic_edge_stiffness(
    mesh: &SimMesh,
    material: &FabricMaterial,
    table: &MaterialTable,
) -> Vec<f64> {
    let e_iso = crate::sim::materials::e_warp_of(material);
    mesh.cloth_edges
        .iter()
        .zip(&table.edge_scale)
        .map(|(ed, &sc)| {
            let area_factor = (mesh.avg_edge_length_m * 0.85) / ed.rest_len_m.max(1e-5);
            e_iso * sc * area_factor.clamp(0.35, 3.0)
        })
        .collect()
}

/// Per-material XPBD compliances (already divided by dt²) for one substep size.
pub(crate) struct MatSolve {
    inv_e_warp: f64,
    inv_e_weft: f64,
    inv_e_warp_comp: f64,
    inv_e_weft_comp: f64,
    inv_g_bias: f64,
    inv_g_lock: f64,
    sin_lock: f64,
    warp_crimp: f64,
    weft_crimp: f64,
    toe: f64,
}

impl MatSolve {
    fn new(m: &crate::sim::materials::MatParams, dt_sq: f64) -> Self {
        let cr = newton_ipc::elements::COMP_RATIO;
        Self {
            inv_e_warp: 1.0 / (m.e_warp * dt_sq),
            inv_e_weft: 1.0 / (m.e_weft * dt_sq),
            inv_e_warp_comp: 1.0 / (m.e_warp * cr * dt_sq),
            inv_e_weft_comp: 1.0 / (m.e_weft * cr * dt_sq),
            inv_g_bias: 1.0 / (m.g_bias * dt_sq),
            inv_g_lock: 1.0 / (m.g_lock * dt_sq),
            sin_lock: m.sin_lock,
            warp_crimp: m.warp_crimp,
            weft_crimp: m.weft_crimp,
            toe: m.toe_ratio,
        }
    }

    /// Bilinear J-curve: toe modulus `toe·E` up to the crimp strain, then `E` with a rest offset
    /// so the force (λ) is continuous at the knee. Returns `(constraint, compliance)`.
    #[inline]
    fn branch(eps: f64, crimp: f64, toe: f64, inv_e: f64) -> (f64, f64) {
        if toe < 1.0 && eps < crimp {
            (eps, inv_e / toe)
        } else {
            (eps - crimp * (1.0 - toe), inv_e)
        }
    }

    #[inline]
    fn warp_branch(&self, eps: f64) -> (f64, f64) {
        Self::branch(eps, self.warp_crimp, self.toe, self.inv_e_warp)
    }

    #[inline]
    fn weft_branch(&self, eps: f64) -> (f64, f64) {
        Self::branch(eps, self.weft_crimp, self.toe, self.inv_e_weft)
    }
}
