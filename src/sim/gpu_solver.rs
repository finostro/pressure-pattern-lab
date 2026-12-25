use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use bytemuck::{Pod, Zeroable};
use eframe::wgpu;
use eframe::wgpu::util::DeviceExt;

use crate::model::types::*;
use crate::sim::contact::{
    CONTACT_COMPLIANCE, FlatSpatialHash, OGC_GAMMA, OGC_MAX_SUBSTEP_DT, capture_radius_m,
    contact_cell_size_m, enforcement_thickness_m, untangle_initial_intersections,
};
use crate::sim::materials::{FailureAvgKernel, MaterialTable};
use crate::sim::mesher::{SimMesh, build_sim_mesh};
use crate::sim::pneumatics::{
    ChamberGasState, P_ATM_PA, ReservoirState, T_AIR_K, ValveAction, air_mass_from_pv,
};
use crate::sim::solver::{
    BoundWeight, ChamberVolumeInfo, STAB_BACKTRACK, STAB_COOLDOWN, STAB_DISP_CLAMP,
    STAB_SPEED_CLAMP, STAB_STARTUP, SimFieldSnapshot, SimTelemetry, WeightTelemetry,
    build_field_snapshot, isotropic_edge_stiffness,
};
use crate::ui::colormap::parse_hex_rgb;

const OGC_STATE_HEADER_U32S: usize = 5; // [0]=contact_cnt, [1]=cand_cnt, [2]=ogc_saturated, [3]=redet_active, [4]=any_clamped, [5..5+n_v]=bounds, [5+n_v..5+2*n_v]=partners
const VT_SIDE_SLOTS: usize = 32;
const EE_SIDE_SLOTS: usize = 32;
const STATE_F32_COUNT: usize = 136; // [0..8] plate state, [8..40] live sealed P (Pa), [40..72] live sealed T (K), [72..104] live sealed m (kg), [104..136] live sealed flow_accum (kg/frame)
const STATE_ATOMIC_COUNT: usize = 144; // [128..144] failure, seam util & contact telemetry
const DISPATCH_ALIGN: usize = 256;

const VOL_FIXED_SCALE: f64 = 1_000_000.0;
const AXIS_FIXED_SCALE: f64 = 100_000.0;
const WEIGHT_FIXED_SCALE: f64 = 1_000_000.0;

#[derive(Clone)]
pub struct GpuContext {
    pub device: Arc<wgpu::Device>,
    pub queue: Arc<wgpu::Queue>,
    pub adapter_name: String,
    pub backend_name: String,
    pub is_hardware_gpu: bool,
}

impl GpuContext {
    pub fn from_render_state(rs: &eframe::egui_wgpu::RenderState) -> Self {
        let info = rs.adapter.get_info();
        Self {
            device: Arc::new(rs.device.clone()),
            queue: Arc::new(rs.queue.clone()),
            adapter_name: info.name.clone(),
            backend_name: format!("{:?}", info.backend),
            is_hardware_gpu: matches!(
                info.device_type,
                wgpu::DeviceType::DiscreteGpu | wgpu::DeviceType::IntegratedGpu
            ),
        }
    }

    /// Request expanded compute limits (48 KB SMEM, 1024 threads/WG, 24 storage buffers)
    /// clamped cleanly to what the adapter supports so SMEM mega-kernels activate automatically.
    pub fn preferred_limits(adapter: &wgpu::Adapter) -> wgpu::Limits {
        let al = adapter.limits();
        let mut l = wgpu::Limits::default();
        l.max_storage_buffers_per_shader_stage = l
            .max_storage_buffers_per_shader_stage
            .max(al.max_storage_buffers_per_shader_stage.min(24));
        l.max_compute_workgroup_storage_size = l
            .max_compute_workgroup_storage_size
            .max(al.max_compute_workgroup_storage_size.min(49152));
        l.max_compute_invocations_per_workgroup = l
            .max_compute_invocations_per_workgroup
            .max(al.max_compute_invocations_per_workgroup.min(1024));
        l.max_compute_workgroup_size_x = l
            .max_compute_workgroup_size_x
            .max(al.max_compute_workgroup_size_x.min(1024));
        l
    }

    /// Create (or reuse) a standalone headless `wgpu` device (Vulkan/Metal/DX12) for tests and benchmarks.
    pub fn new_headless() -> Option<Self> {
        use std::sync::OnceLock;
        static SHARED: OnceLock<Option<GpuContext>> = OnceLock::new();
        SHARED
            .get_or_init(|| {
                let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
                    backends: wgpu::Backends::VULKAN | wgpu::Backends::METAL | wgpu::Backends::DX12,
                    ..wgpu::InstanceDescriptor::new_without_display_handle()
                });
                let adapter =
                    pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                        power_preference: wgpu::PowerPreference::HighPerformance,
                        compatible_surface: None,
                        force_fallback_adapter: false,
                        apply_limit_buckets: false,
                    }))
                    .ok()?;
                let info = adapter.get_info();
                let req_limits = Self::preferred_limits(&adapter);
                let (device, queue) =
                    pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
                        label: Some("inflatacad_headless_gpu"),
                        required_features: wgpu::Features::empty(),
                        required_limits: req_limits,
                        ..Default::default()
                    }))
                    .ok()?;
                Some(Self {
                    device: Arc::new(device),
                    queue: Arc::new(queue),
                    adapter_name: info.name,
                    backend_name: format!("{:?}", info.backend),
                    is_hardware_gpu: matches!(
                        info.device_type,
                        wgpu::DeviceType::DiscreteGpu | wgpu::DeviceType::IntegratedGpu
                    ),
                })
            })
            .clone()
    }
}

#[derive(Debug, Clone, Copy)]
pub struct RenderVisualParams {
    pub color_mode: u32, // 0 = Chamber, 1 = Strain, 2 = Tension
    pub show_seams: bool,
    pub highlighted_seam_idx: i32,
}

impl Default for RenderVisualParams {
    fn default() -> Self {
        Self {
            color_mode: 0,
            show_seams: true,
            highlighted_seam_idx: -1,
        }
    }
}

// ============================================================================
// GPU Structs (16-byte aligned, exact WGSL layout match)
// ============================================================================

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SimUniforms {
    num_verts: u32,
    num_tris: u32,
    num_stitches: u32,
    num_edges: u32,

    num_bends: u32,
    num_weld_groups: u32,
    num_base_stab: u32,
    num_chamber_tris: u32,

    num_seam_edges: u32,
    num_weight_bindings: u32,
    max_hash_entries: u32,
    max_contacts: u32,

    dt: f32,
    dt_sq: f32,
    inv_dt_sq: f32,
    inv_dt_damp: f32,

    inv_mass_scale: f32,
    inv_e_warp: f32,
    inv_e_weft: f32,
    inv_e_warp_comp: f32,

    inv_e_weft_comp: f32,
    inv_g_bias: f32,
    inv_g_lock: f32,
    sin_lock: f32,

    seam_alpha: f32,
    max_seam_gap: f32,
    bend_alpha: f32,
    rayleigh_beta: f32,

    floor_y: f32,
    d_contact: f32,
    contact_cell: f32,
    max_step_disp: f32,

    max_speed: f32,
    weld_tol_sq: f32,
    press_plate_load_n: f32,
    plate_mass_eff: f32,

    flags: u32,
    color_mode: u32,
    highlighted_seam_idx: i32,
    contact_friction: f32,

    high_strain: f32,
    cloth_break: f32,
    seam_break: f32,
    ext_load_scale: f32,

    r_query: f32,
    alpha_contact: f32,
    inv_substeps: f32,
    ogc_flags: u32,

    plate_half_size_m: f32,
    plate_cx: f32,
    plate_cz: f32,
    _plate_pad: f32,

    p_table: [[f32; 4]; 8],
    ch_colors: [[f32; 4]; 32],

    lbvh_qmin: [f32; 4],
    lbvh_qscale: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct DispatchArg {
    start: u32,
    count: u32,
    flags: u32,
    extra: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct WovenTriGpu {
    i0: u32,
    i1: u32,
    i2: u32,
    inv_area: f32,
    a0: f32,
    a1: f32,
    a2: f32,
    area: f32,
    b0: f32,
    b1: f32,
    b2: f32,
    mat: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct MatGpu {
    k_warp: f32,
    k_weft: f32,
    k_bias: f32,
    k_lock: f32,
    sin_lock: f32,
    warp_crimp: f32,
    weft_crimp: f32,
    toe: f32,
    s_warp: f32,
    s_weft: f32,
    _p0: f32,
    _p1: f32,
}

fn mat_gpu_table(table: &MaterialTable) -> Vec<MatGpu> {
    let r = &table.mats[0];
    table
        .mats
        .iter()
        .map(|m| MatGpu {
            k_warp: (m.e_warp / r.e_warp) as f32,
            k_weft: (m.e_weft / r.e_weft) as f32,
            k_bias: (m.g_bias / r.g_bias) as f32,
            k_lock: (m.g_lock / r.g_lock) as f32,
            sin_lock: m.sin_lock as f32,
            warp_crimp: m.warp_crimp as f32,
            weft_crimp: m.weft_crimp as f32,
            toe: m.toe_ratio as f32,
            s_warp: m.s_warp as f32,
            s_weft: m.s_weft as f32,
            _p0: 0.0,
            _p1: 0.0,
        })
        .collect()
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct TriLambdaGpu {
    lam_u: f32,
    comp_u: f32,
    lam_v: f32,
    comp_v: f32,
    lam_s: f32,
    lock_s: f32,
    tri_tension: f32,
    tri_strain: f32,
    tri_util: f32,
    _u0: f32,
    _u1: f32,
    _u2: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct StitchGpu {
    v_a: u32,
    v_b: u32,
    spacing_m: f32,
    lambda: f32,
    tension_n_per_cm: f32,
    stiffness_scale: f32,
    node_a: u32,
    node_b: u32,
    k_stitch: f32,
    slip_gap_m: f32,
    seam_break_n_per_cm: f32,
    cloth_break_n_per_cm: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct EdgeGpu {
    v0: u32,
    v1: u32,
    rest_len_m: f32,
    stiffness: f32,
    lambda: f32,
    comp_lambda: f32,
    tension_n_per_cm: f32,
    _pad: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct BendGpu {
    e0: u32,
    e1: u32,
    opp0: u32,
    opp1: u32,
    rest_angle: f32,
    geom_weight: f32,
    e0_b: u32,
    e1_b: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct LiveGasGpu {
    p_gauge_pa: f32,
    air_mass_kg: f32,
    temp_k: f32,
    last_vol_m3: f32,
    flow_accum_kg: f32,
    _p0: f32,
    _p1: f32,
    _p2: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GasCtrlGpu {
    p_regulated_pa: f32,
    init_air_mass_kg: f32,
    init_temp_k: f32,
    init_last_vol_m3: f32,
    orifice_diam_m: f32,
    hose_diam_m: f32,
    hose_len_m: f32,
    p_res_abs_pa: f32,
    p_cap_pa: f32,
    vol_slot: u32,
    valve_dir: i32,
    flags: u32,
    leak_diam_m: f32,
    surface_area_m2: f32,
    valve_open_frac: f32,
    _gpad: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct BaseStabGpu {
    tx: f32,
    ty: f32,
    tz: f32,
    vert_idx: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct TriContactGeomGpu {
    i0: u32,
    i1: u32,
    i2: u32,
    _pad0: u32,
    cin: i32,
    cout: i32,
    piece_idx: i32,
    _pad1: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct EdgeContactGeomGpu {
    v0: u32,
    v1: u32,
    wg0: u32,
    wg1: u32,
    u0: f32,
    rv0: f32,
    u1: f32,
    rv1: f32,
    piece_idx: i32,
    is_internal: i32,
    _p1: i32,
    _p2: i32,
}

fn lbvh_node_count(n: usize) -> usize {
    if n == 0 { 0 } else { 2 * n - 1 }
}

struct KarrasPreorderLbvh {
    prim_order: Vec<u32>,
    /// Pre-initialized `lbvh_nodes` (`[0, 0, 0, miss_or_leaf_prim]`).
    nodes_init: Vec<[u32; 4]>,
    /// Packed topology: `[0..n)` = `leaf_node[m]`, `[n..n + 2*total)` = `(parent[u], right_child[u])`.
    topo: Vec<u32>,
}

fn build_karras_preorder_lbvh(pts: &[[f32; 3]]) -> KarrasPreorderLbvh {
    let n = pts.len();
    if n == 0 {
        return KarrasPreorderLbvh {
            prim_order: Vec::new(),
            nodes_init: Vec::new(),
            topo: Vec::new(),
        };
    }
    let mut mn = [f32::INFINITY; 3];
    let mut mx = [f32::NEG_INFINITY; 3];
    for p in pts {
        for a in 0..3 {
            mn[a] = mn[a].min(p[a]);
            mx[a] = mx[a].max(p[a]);
        }
    }
    let inv_ext = [
        1.0 / (mx[0] - mn[0]).max(1e-4),
        1.0 / (mx[1] - mn[1]).max(1e-4),
        1.0 / (mx[2] - mn[2]).max(1e-4),
    ];
    let mut order: Vec<(u32, u32)> = pts
        .iter()
        .enumerate()
        .map(|(i, &p)| (morton_code_30(p, mn, inv_ext), i as u32))
        .collect();
    order.sort_unstable();
    let prim_order: Vec<u32> = order.iter().map(|&(_, idx)| idx).collect();
    if n == 1 {
        return KarrasPreorderLbvh {
            prim_order,
            nodes_init: vec![[0, 0, 0, 0x8000_0000]],
            topo: vec![0, 0xFFFF_FFFF, 0xFFFF_FFFF],
        };
    }

    let keys: Vec<u32> = order.iter().map(|&(k, _)| k).collect();
    let n_i32 = n as i32;
    let clz_pair = |i: i32, j: i32| -> i32 {
        if j < 0 || j >= n_i32 {
            return -1;
        }
        let ki = keys[i as usize];
        let kj = keys[j as usize];
        if ki == kj {
            32 + ((i as u32) ^ (j as u32)).leading_zeros() as i32
        } else {
            (ki ^ kj).leading_zeros() as i32
        }
    };

    let mut k_left = vec![0usize; n - 1];
    let mut k_right = vec![0usize; n - 1];
    for i in 0..(n - 1) {
        let ii = i as i32;
        let d = if clz_pair(ii, ii + 1) > clz_pair(ii, ii - 1) {
            1
        } else {
            -1
        };
        let d_min = clz_pair(ii, ii - d);
        let mut l_max = 2i32;
        while clz_pair(ii, ii + l_max * d) > d_min {
            l_max <<= 1;
        }
        let mut l = 0i32;
        let mut t = l_max >> 1;
        while t >= 1 {
            if clz_pair(ii, ii + (l + t) * d) > d_min {
                l += t;
            }
            t >>= 1;
        }
        let j = ii + l * d;
        let d_node = clz_pair(ii, j);
        let mut s = 0i32;
        let mut step = (l + 1) >> 1;
        loop {
            if clz_pair(ii, ii + (s + step) * d) > d_node {
                s += step;
            }
            if step <= 1 {
                break;
            }
            step = (step + 1) >> 1;
        }
        let gamma = ii + s * d + d.min(0);
        let lc = if ii.min(j) == gamma {
            (n - 1) + gamma as usize
        } else {
            gamma as usize
        };
        let rc = if ii.max(j) == gamma + 1 {
            (n - 1) + (gamma + 1) as usize
        } else {
            (gamma + 1) as usize
        };
        k_left[i] = lc;
        k_right[i] = rc;
    }

    let total_nodes = 2 * n - 1;
    let mut nodes_init = vec![[0u32; 4]; total_nodes];
    let mut pre_parent = vec![0xFFFF_FFFFu32; total_nodes];
    let mut pre_right = vec![0xFFFF_FFFFu32; total_nodes];
    let mut leaf_node = vec![0u32; n];

    enum DfsOp {
        Enter(usize, u32, bool),
        Exit(u32),
    }
    let mut stack = Vec::with_capacity(64);
    stack.push(DfsOp::Enter(0, 0xFFFF_FFFF, false));
    let mut next_pre = 0u32;
    while let Some(op) = stack.pop() {
        match op {
            DfsOp::Enter(kn, parent_pre, is_right) => {
                let pid = next_pre;
                next_pre += 1;
                pre_parent[pid as usize] = parent_pre;
                if is_right {
                    pre_right[parent_pre as usize] = pid;
                }
                if kn >= n - 1 {
                    let m = (kn - (n - 1)) as u32;
                    leaf_node[m as usize] = pid;
                    nodes_init[pid as usize][3] = m | 0x8000_0000;
                } else {
                    stack.push(DfsOp::Exit(pid));
                    stack.push(DfsOp::Enter(k_right[kn], pid, true));
                    stack.push(DfsOp::Enter(k_left[kn], pid, false));
                }
            }
            DfsOp::Exit(pid) => {
                nodes_init[pid as usize][3] = next_pre;
            }
        }
    }
    debug_assert_eq!(next_pre as usize, total_nodes);

    let mut topo = Vec::with_capacity(n + 2 * total_nodes);
    topo.extend_from_slice(&leaf_node);
    for u in 0..total_nodes {
        topo.push(pre_parent[u]);
        topo.push(pre_right[u]);
    }
    KarrasPreorderLbvh {
        prim_order,
        nodes_init,
        topo,
    }
}

fn expand_bits_10(mut v: u32) -> u32 {
    v &= 0x3FF;
    v = (v.wrapping_mul(0x0001_0001)) & 0xFF00_00FF;
    v = (v.wrapping_mul(0x0000_0101)) & 0x0F00_F00F;
    v = (v.wrapping_mul(0x0000_0011)) & 0xC30C_30C3;
    v = (v.wrapping_mul(0x0000_0005)) & 0x4924_9249;
    v
}

fn morton_code_30(c: [f32; 3], mn: [f32; 3], inv_ext: [f32; 3]) -> u32 {
    let x = (((c[0] - mn[0]) * inv_ext[0]).clamp(0.0, 1.0) * 1024.0).min(1023.0) as u32;
    let y = (((c[1] - mn[1]) * inv_ext[1]).clamp(0.0, 1.0) * 1024.0).min(1023.0) as u32;
    let z = (((c[2] - mn[2]) * inv_ext[2]).clamp(0.0, 1.0) * 1024.0).min(1023.0) as u32;
    (expand_bits_10(x) << 2) | (expand_bits_10(y) << 1) | expand_bits_10(z)
}

fn morton_order_points(pts: &[[f32; 3]]) -> Vec<u32> {
    if pts.is_empty() {
        return Vec::new();
    }
    let mut mn = [f32::INFINITY; 3];
    let mut mx = [f32::NEG_INFINITY; 3];
    for p in pts {
        for a in 0..3 {
            mn[a] = mn[a].min(p[a]);
            mx[a] = mx[a].max(p[a]);
        }
    }
    let inv_ext = [
        1.0 / (mx[0] - mn[0]).max(1e-4),
        1.0 / (mx[1] - mn[1]).max(1e-4),
        1.0 / (mx[2] - mn[2]).max(1e-4),
    ];
    let mut order: Vec<(u32, u32)> = pts
        .iter()
        .enumerate()
        .map(|(i, &p)| (morton_code_30(p, mn, inv_ext), i as u32))
        .collect();
    order.sort_unstable();
    order.into_iter().map(|(_, i)| i).collect()
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ContactCandidateGpu {
    v0: u32,
    v1: u32,
    v2: u32,
    v3: u32,
    key_hi: u32,
    key_lo: u32,
    kind: u32,
    side_i32: i32,
    snx: f32,
    sny: f32,
    snz: f32,
    d_target: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ContactConstraintGpu {
    v0: u32,
    v1: u32,
    v2: u32,
    v3: u32,
    w0: f32,
    w1: f32,
    w2: f32,
    w3: f32,
    snx: f32,
    sny: f32,
    snz: f32,
    d_target: f32,
    lambda_n: f32,
    step_ix: f32,
    step_iy: f32,
    step_iz: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct RenderVertexGpu {
    pub px: f32,
    pub py: f32,
    pub pz: f32,
    pub nx: f32,
    pub ny: f32,
    pub nz: f32,
    pub r: f32,
    pub g: f32,
    pub b: f32,
    pub _pad: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SeamEdgeMetaGpu {
    v0: u32,
    v1: u32,
    stitch0: u32,
    stitch1: u32,
    seam_idx: u32,
    r: f32,
    g: f32,
    b: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct LineVertexGpu {
    pub px: f32,
    pub py: f32,
    pub pz: f32,
    pub r: f32,
    pub g: f32,
    pub b: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct WeightBindGpu {
    weight_slot: u32,
    vert_idx: u32,
    wt: f32,
    _pad: f32,
}

/// Fast greedy vertex-disjoint graph coloring for GPU Gauss-Seidel constraint passes.
/// Returns `(flat_order, color_ranges)` where each `(start, count)` slice is 100% vertex-disjoint.
fn greedy_color_elements(
    num_verts: usize,
    elem_verts: &[Vec<usize>],
) -> (Vec<u32>, Vec<(u32, u32)>) {
    let n = elem_verts.len();
    if n == 0 {
        return (Vec::new(), Vec::new());
    }
    // Welsh-Powell largest-degree-first ordering packs elements into ~30-40% fewer color buckets,
    // reducing per-substep GPU compute barriers without changing Gauss-Seidel constraint accuracy.
    let mut vert_deg = vec![0u32; num_verts];
    for verts in elem_verts {
        for &v in verts {
            if v < num_verts {
                vert_deg[v] += 1;
            }
        }
    }
    let mut elem_order: Vec<usize> = (0..n).collect();
    elem_order.sort_unstable_by(|&a, &b| {
        let da: u32 = elem_verts[a]
            .iter()
            .map(|&v| vert_deg.get(v).copied().unwrap_or(0))
            .sum();
        let db: u32 = elem_verts[b]
            .iter()
            .map(|&v| vert_deg.get(v).copied().unwrap_or(0))
            .sum();
        db.cmp(&da).then_with(|| a.cmp(&b))
    });

    let mut vert_used_mask: Vec<u64> = vec![0; num_verts];
    let mut vert_overflow: Vec<Vec<usize>> = Vec::new();
    let mut colors: Vec<Vec<u32>> = Vec::new();

    for idx in elem_order {
        let verts = &elem_verts[idx];
        let mut combined: u64 = 0;
        for &v in verts {
            if v < num_verts {
                combined |= vert_used_mask[v];
            }
        }
        let mut c = (!combined).trailing_zeros() as usize;
        if c >= 64 {
            if vert_overflow.is_empty() {
                vert_overflow.resize(num_verts, Vec::new());
            }
            c = 64;
            while verts
                .iter()
                .any(|&v| v < num_verts && vert_overflow[v].contains(&c))
            {
                c += 1;
            }
            for &v in verts {
                if v < num_verts {
                    vert_overflow[v].push(c);
                }
            }
        } else {
            let bit = 1u64 << c;
            for &v in verts {
                if v < num_verts {
                    vert_used_mask[v] |= bit;
                }
            }
        }
        if c >= colors.len() {
            colors.resize_with(c + 1, Vec::new);
        }
        colors[c].push(idx as u32);
    }

    let mut order = Vec::with_capacity(n);
    let mut ranges = Vec::with_capacity(colors.len());
    for bucket in colors {
        if bucket.is_empty() {
            continue;
        }
        let start = order.len() as u32;
        let count = bucket.len() as u32;
        order.extend_from_slice(&bucket);
        ranges.push((start, count));
    }
    (order, ranges)
}

#[derive(Clone, Copy)]
enum ColorDispatchStep {
    MultiWg {
        slot_offset: u32,
        reset_offset: u32,
        count: u32,
    },
    Fused {
        fwd_slot: u32,
        fwd_reset_slot: u32,
        rev_slot: u32,
        rev_reset_slot: u32,
    },
}

/// GPU timestamp profiler output: query set, recorded `(label, begin, end)` slots, next free slot.
type ProfilerSink<'a> = (
    &'a wgpu::QuerySet,
    &'a mut Vec<(&'static str, u32, u32)>,
    &'a mut u32,
);

struct ColorPlan {
    steps: Vec<ColorDispatchStep>,
    /// Per-color work-item counts; only read by test diagnostics.
    #[cfg_attr(not(test), allow(dead_code))]
    color_counts: Vec<u32>,
}

const FUSE_COLOR_MAX: u32 = 256;
const FUSE_COLOR_MAX_BENDS: u32 = 640;

fn gcd_u32(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

fn build_color_plan(
    base: u32,
    ranges: &[(u32, u32)],
    fuse_max: u32,
    color_order_all: &mut Vec<u32>,
    push_arg: &mut impl FnMut(DispatchArg) -> u32,
) -> ColorPlan {
    let color_counts: Vec<u32> = ranges.iter().map(|&(_, c)| c).collect();
    let mut steps = Vec::new();
    let mut i = 0usize;
    while i < ranges.len() {
        let mut j = i;
        while j < ranges.len() && ranges[j].1 <= fuse_max {
            j += 1;
        }
        if j - i >= 2 {
            let meta_start = color_order_all.len() as u32;
            for &(s, c) in &ranges[i..j] {
                color_order_all.push(base + s);
                color_order_all.push(c);
            }
            let n_col = (j - i) as u32;
            let fwd_slot = push_arg(DispatchArg {
                start: meta_start,
                count: n_col,
                flags: 0,
                extra: 0,
            });
            let fwd_reset_slot = push_arg(DispatchArg {
                start: meta_start,
                count: n_col,
                flags: 1,
                extra: 0,
            });
            let rev_slot = push_arg(DispatchArg {
                start: meta_start,
                count: n_col,
                flags: 2,
                extra: 0,
            });
            let rev_reset_slot = push_arg(DispatchArg {
                start: meta_start,
                count: n_col,
                flags: 3,
                extra: 0,
            });
            steps.push(ColorDispatchStep::Fused {
                fwd_slot,
                fwd_reset_slot,
                rev_slot,
                rev_reset_slot,
            });
            i = j;
        } else {
            let (s, c) = ranges[i];
            let slot_offset = push_arg(DispatchArg {
                start: base + s,
                count: c,
                flags: 0,
                extra: 0,
            });
            let reset_offset = push_arg(DispatchArg {
                start: base + s,
                count: c,
                flags: 1,
                extra: 0,
            });
            steps.push(ColorDispatchStep::MultiWg {
                slot_offset,
                reset_offset,
                count: c,
            });
            i += 1;
        }
    }
    ColorPlan {
        steps,
        color_counts,
    }
}

fn dispatch_color_plan<'a>(
    pass: &mut wgpu::ComputePass<'a>,
    plan: &ColorPlan,
    multi_pipe: &'a wgpu::ComputePipeline,
    fused_pipe: &'a wgpu::ComputePipeline,
    bg_dispatch: &'a wgpu::BindGroup,
    rev: bool,
    reset_lam: bool,
) {
    let mut active_pipe: u8 = 0; // 1 = multi, 2 = fused
    let run_step = |pass: &mut wgpu::ComputePass<'a>,
                    step: &ColorDispatchStep,
                    active_pipe: &mut u8| match *step {
        ColorDispatchStep::MultiWg {
            slot_offset,
            reset_offset,
            count,
        } => {
            if *active_pipe != 1 {
                pass.set_pipeline(multi_pipe);
                *active_pipe = 1;
            }
            let off = if reset_lam { reset_offset } else { slot_offset };
            pass.set_bind_group(1, bg_dispatch, &[off]);
            pass.dispatch_workgroups(count.div_ceil(64), 1, 1);
        }
        ColorDispatchStep::Fused {
            fwd_slot,
            fwd_reset_slot,
            rev_slot,
            rev_reset_slot,
        } => {
            if *active_pipe != 2 {
                pass.set_pipeline(fused_pipe);
                *active_pipe = 2;
            }
            let off = match (rev, reset_lam) {
                (false, false) => fwd_slot,
                (false, true) => fwd_reset_slot,
                (true, false) => rev_slot,
                (true, true) => rev_reset_slot,
            };
            pass.set_bind_group(1, bg_dispatch, &[off]);
            pass.dispatch_workgroups(1, 1, 1);
        }
    };
    if rev {
        for step in plan.steps.iter().rev() {
            run_step(pass, step, &mut active_pipe);
        }
    } else {
        for step in &plan.steps {
            run_step(pass, step, &mut active_pipe);
        }
    }
}

struct SmemFastPipes {
    contact_proj: wgpu::ComputePipeline,
    contact_fric: wgpu::ComputePipeline,
    contact_damp: wgpu::ComputePipeline,
    bends: wgpu::ComputePipeline,
}

struct ReadbackSlot {
    buf_f32: wgpu::Buffer,
    buf_atomic: wgpu::Buffer,
    f32_ready: Arc<AtomicBool>,
    atomic_ready: Arc<AtomicBool>,
    in_flight: bool,
    generation: u64,
    frame_seq: u64,
    frame_dt: f64,
    frame_substeps: usize,
}

struct ComputePipelines {
    copy_and_weld_pressure_pos: wgpu::ComputePipeline,
    compute_pressure_tris: wgpu::ComputePipeline,
    euler_predict: wgpu::ComputePipeline,
    project_stitches: wgpu::ComputePipeline,
    project_stitches_fused: wgpu::ComputePipeline,
    clear_seam_force_accum: wgpu::ComputePipeline,
    accum_multiway_seam_forces: wgpu::ComputePipeline,
    update_stitch_tensions: wgpu::ComputePipeline,
    project_woven_tris: wgpu::ComputePipeline,
    project_woven_tris_fused: wgpu::ComputePipeline,
    eval_tri_strain_tension: wgpu::ComputePipeline,
    project_cloth_edges: wgpu::ComputePipeline,
    project_cloth_edges_fused: wgpu::ComputePipeline,
    apply_rayleigh_damping: wgpu::ComputePipeline,
    apply_rayleigh_damping_fused: wgpu::ComputePipeline,
    update_edge_tensions: wgpu::ComputePipeline,
    project_bending_pairs: wgpu::ComputePipeline,
    project_bending_pairs_fused: wgpu::ComputePipeline,
    frame_reset_telemetry: wgpu::ComputePipeline,
    plate_predict: wgpu::ComputePipeline,
    stabilize_base: wgpu::ComputePipeline,
    stabilize_base_slider: wgpu::ComputePipeline,
    plate_clear_iter: wgpu::ComputePipeline,
    plate_accum: wgpu::ComputePipeline,
    plate_resolve: wgpu::ComputePipeline,
    plate_clamp_verts: wgpu::ComputePipeline,
    finalize_plate_metrics: wgpu::ComputePipeline,
    compute_tri_normals: wgpu::ComputePipeline,
    compute_vert_normals: wgpu::ComputePipeline,
    clamp_ogc_pos: wgpu::ComputePipeline,
    prepare_ogc_redetect_indirect: wgpu::ComputePipeline,
    project_floor_and_ogc_clamp: wgpu::ComputePipeline,
    ogc_post_fric_and_update_vel: wgpu::ComputePipeline,
    ogc_react_distribute: wgpu::ComputePipeline,
    ogc_react_apply: wgpu::ComputePipeline,
    ogc_react_clear_flag: wgpu::ComputePipeline,
    lbvh_prep_clear: wgpu::ComputePipeline,
    lbvh_refit_karras: wgpu::ComputePipeline,
    contact_detect_all_lbvh: wgpu::ComputePipeline,
    ogc_compute_asym_bounds: wgpu::ComputePipeline,
    csr_count_cands: wgpu::ComputePipeline,
    csr_scan_1wg: wgpu::ComputePipeline,
    csr_scatter_cands: wgpu::ComputePipeline,
    build_csr_from_cands_wg: wgpu::ComputePipeline,
    csr_sort_active_verts: wgpu::ComputePipeline,
    refresh_contacts_substep: wgpu::ComputePipeline,
    clear_vert_contact_force: wgpu::ComputePipeline,
    contact_proj_2sweeps_wg: wgpu::ComputePipeline,
    contact_fric_force_wg: wgpu::ComputePipeline,
    contact_damp_vel_wg: wgpu::ComputePipeline,
    contact_eval_active: wgpu::ComputePipeline,
    contact_eval_vert_deg: wgpu::ComputePipeline,
    contact_eval_dl: wgpu::ComputePipeline,
    contact_gather_pos: wgpu::ComputePipeline,
    contact_friction_eval: wgpu::ComputePipeline,
    contact_gather_fric_and_force: wgpu::ComputePipeline,
    contact_damp_vel_eval: wgpu::ComputePipeline,
    contact_gather_vel: wgpu::ComputePipeline,
    finalize_vert_contact_force: wgpu::ComputePipeline,
    gather_vert_strain_tension: wgpu::ComputePipeline,
    smooth_cloth_failure_metric: wgpu::ComputePipeline,
    smooth_seam_failure_metric: wgpu::ComputePipeline,
    build_render_verts: wgpu::ComputePipeline,
    reduce_chamber_volumes: wgpu::ComputePipeline,
    reduce_weight_centroids: wgpu::ComputePipeline,
    build_seam_lines: wgpu::ComputePipeline,
    detect_mesh_intersections: wgpu::ComputePipeline,
    clear_isect_flags: wgpu::ComputePipeline,
    frame_init_sealed_gas: wgpu::ComputePipeline,
    clear_substep_chamber_vols: wgpu::ComputePipeline,
    update_sealed_gas_substep: wgpu::ComputePipeline,
}

fn make_pipeline(
    device: &wgpu::Device,
    module: &wgpu::ShaderModule,
    entry: &str,
    bgls: &[&wgpu::BindGroupLayout],
) -> wgpu::ComputePipeline {
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(entry),
        bind_group_layouts: &bgls.iter().map(|l| Some(*l)).collect::<Vec<_>>(),
        immediate_size: 0,
    });
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(entry),
        layout: Some(&layout),
        module,
        entry_point: Some(entry),
        compilation_options: Default::default(),
        cache: None,
    })
}

fn bgl_uniform(binding: u32, has_dynamic_offset: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset,
            min_binding_size: None,
        },
        count: None,
    }
}

fn bgl_storage(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn create_nonempty_buf<T: Pod>(
    device: &wgpu::Device,
    label: &str,
    data: &[T],
    usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    if data.is_empty() {
        let dummy = [0u8; 64];
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents: &dummy,
            usage,
        })
    } else {
        device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents: bytemuck::cast_slice(data),
            usage,
        })
    }
}

#[derive(Debug, Clone, Copy)]
struct GpuStepOverrides {
    pressure_ramp_scale: f64,
    damping_cap: f64,
    rayleigh_extra: f64,
    bend_boost: f64,
    disp_scale: f64,
    seam_gap_scale: f64,
}

impl Default for GpuStepOverrides {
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

pub struct GpuInflatableSolver {
    pub ctx: GpuContext,
    pub mesh: SimMesh,
    pub material: FabricMaterial,
    pub settings: SimSettings,

    // Live CPU-side parameter tracking
    pub true_mass: Vec<f64>,
    base_inv_mass: Vec<f64>,
    pub inv_mass: Vec<f64>,
    pub bound_weights: Vec<BoundWeight>,
    pub target_pressures_pa: HashMap<i32, f64>,
    pub effective_pressures_pa: HashMap<i32, f64>,
    pub chamber_gas: HashMap<i32, ChamberGasState>,
    pub reservoir: ReservoirState,
    last_setpoint_pa: HashMap<i32, f64>,
    pub cached_aabb: ([f32; 3], [f32; 3]),
    ch_colors: [[f32; 4]; 32],

    pub floor_y: f64,
    pub press_plate_y: f64,
    init_press_plate_y: f64,
    pub plate_cx: f64,
    pub plate_cz: f64,
    pub plate_unloaded_height_m: f64,
    init_plate_cx: f64,
    init_plate_cz: f64,
    init_plate_unloaded_height_m: f64,
    pub last_plate_force_n: f64,
    pub last_plate_contact_area_m2: f64,

    init_upper_axis: [f64; 3],
    init_lower_axis: [f64; 3],

    pub step_count: usize,
    seam_close_steps: usize,
    init_max_seam_gap: f64,
    pub sim_time_s: f64,
    pub last_step_ms: f64,
    had_contacts_last_step: bool,
    contact_was_allowed: bool,
    ogc_saturated_last_frame: bool,
    pub ogc_bounds_enabled: bool,
    pub global_clamps_enabled: bool,
    pub ogc_redetect_count: usize,
    last_contact_count: usize,
    pub last_total_contact_force_n: f64,
    pub last_max_contact_pressure_kpa: f64,
    pub last_max_penetration_mm: f64,
    last_step_disp_clamped: bool,
    last_step_speed_clamped: bool,
    last_max_strain: f64,
    last_max_cloth_tension: f64,
    last_max_cloth_util: f64,
    last_peak_cloth_tension: f64,
    last_peak_cloth_util: f64,
    mat_table: MaterialTable,
    mat_buf: wgpu::Buffer,
    last_max_seam_tension: f64,
    last_peak_seam_tension: f64,
    last_max_seam_util: f64,
    last_peak_seam_util: f64,
    last_bend_angle_deg: f64,
    last_volumes: Vec<ChamberVolumeInfo>,
    last_weight_centroids: Vec<[f64; 3]>,

    // Counts & capacities
    num_weld_groups: u32,
    num_chamber_tris: u32,
    num_weight_bindings: u32,
    max_hash_entries: u32,
    max_contacts: u32,
    e_wg_stride: u32,

    // Graph-colored dispatch schedules (with automatic single-WG color fusion)
    tri_color_plan: ColorPlan,
    stitch_color_plan: ColorPlan,
    bend_color_plan: ColorPlan,
    edge_color_plan: ColorPlan,
    slot_flags: [u32; 16],

    // Core GPU Buffers
    sim_uniform_buf: wgpu::Buffer,
    #[allow(dead_code)]
    dispatch_arg_buf: wgpu::Buffer,
    pos_buf: wgpu::Buffer,
    prev_pos_buf: wgpu::Buffer,
    contact_detect_pos_buf: wgpu::Buffer,
    side_mem_all_buf: wgpu::Buffer,
    side_mem_active_bytes: u64,
    csr_data_buf: wgpu::Buffer,
    vert_contact_force_buf: wgpu::Buffer,
    ogc_state_buf: wgpu::Buffer,
    ogc_mom_buf: wgpu::Buffer,
    ogc_react_buf: wgpu::Buffer,
    vel_buf: wgpu::Buffer,
    tri_aux_buf: wgpu::Buffer,
    vert_tri_csr_buf: wgpu::Buffer,
    tri_woven_buf: wgpu::Buffer,
    tri_lambdas_buf: wgpu::Buffer,
    stitches_buf: wgpu::Buffer,
    edges_buf: wgpu::Buffer,
    bends_buf: wgpu::Buffer,
    vert_normal_buf: wgpu::Buffer,
    weight_binds_buf: wgpu::Buffer,
    state_f32_buf: wgpu::Buffer,
    state_atomic_buf: wgpu::Buffer,

    // Zero-copy rendered buffers (STORAGE | VERTEX)
    render_verts_buf: wgpu::Buffer,
    seam_line_verts_buf: wgpu::Buffer,
    highlight_line_verts_buf: wgpu::Buffer,

    // Bind groups
    bg_dispatch_arg: wgpu::BindGroup,
    bg_weld: wgpu::BindGroup,
    bg_ptri: wgpu::BindGroup,
    bg_euler: wgpu::BindGroup,
    bg_stitches: wgpu::BindGroup,
    bg_woven: wgpu::BindGroup,
    bg_edges: wgpu::BindGroup,
    bg_bends: wgpu::BindGroup,
    bg_constraints: wgpu::BindGroup,
    bg_normals_tris: wgpu::BindGroup,
    bg_normals_verts: wgpu::BindGroup,
    bg_ogc: wgpu::BindGroup,
    bg_ogc_post: wgpu::BindGroup,
    bg_lbvh_refit: wgpu::BindGroup,
    bg_contact_detect: wgpu::BindGroup,
    bg_csr_build: wgpu::BindGroup,
    bg_csr_sort: wgpu::BindGroup,
    bg_contact_refresh: wgpu::BindGroup,
    bg_contact_solve: wgpu::BindGroup,
    bg_contact_gather: wgpu::BindGroup,
    bg_gather_strain: wgpu::BindGroup,
    bg_failure_avg: wgpu::BindGroup,
    bg_build_render: wgpu::BindGroup,
    bg_telemetry: wgpu::BindGroup,
    bg_seam_lines: wgpu::BindGroup,
    bg_isect: wgpu::BindGroup,
    bg_ogc_react: wgpu::BindGroup,
    bg_gas: wgpu::BindGroup,
    live_gas_buf: wgpu::Buffer,
    gas_ctrl_buf: wgpu::Buffer,
    gas_sync_pending: [bool; 32],
    chamber_slot_map: HashMap<i32, i32>,
    stitch_mw_nodes: Vec<(u32, u32)>,
    delta_fixed_slots: u32,

    pipelines: ComputePipelines,
    smem_pipes: Option<SmemFastPipes>,
    pub use_vbd: bool,
    pub vbd_config: crate::sim::gpu_vbd::VbdGpuConfig,
    vbd: Option<crate::sim::gpu_vbd::GpuVbdState>,

    // Double-buffered async telemetry readback
    readback_slots: [ReadbackSlot; 2],
    readback_cursor: usize,
    readback_generation: u64,
    next_readback_seq: u64,
    last_harvested_seq: u64,
    last_non_finite: bool,
    bgl_telemetry: wgpu::BindGroupLayout,
    chamber_tris_buf: wgpu::Buffer,

    // Startup over-damping (Option A) & VRAM checkpoint backtracking (Option B)
    pub startup_stabilization_enabled: bool,
    pub adaptive_backtracking_enabled: bool,
    pub intersection_backtracking_enabled: bool,
    pub backtrack_count: usize,
    pub last_step_backtracked: bool,
    init_intersection_count: usize,
    last_intersection_count: usize,
    ckpt_intersection_count: usize,
    recovery_cooldown_steps: usize,
    last_inv_mass_scale: std::cell::Cell<f64>,
    consecutive_backtracks: usize,
    ckpt_pending_verify: bool,
    ckpt_pos_buf: wgpu::Buffer,
    ckpt_prev_pos_buf: wgpu::Buffer,
    ckpt_side_mem_all_buf: wgpu::Buffer,
    ckpt_vel_buf: wgpu::Buffer,
    ckpt_state_f32_buf: wgpu::Buffer,
    ckpt_live_gas_buf: wgpu::Buffer,
    ckpt_tri_lambdas_buf: wgpu::Buffer,
    ckpt_stitches_buf: wgpu::Buffer,
    ckpt_edges_buf: wgpu::Buffer,
    ckpt_effective_pressures_pa: Vec<(i32, f64)>,
    ckpt_chamber_gas: Vec<(i32, ChamberGasState)>,
    chamber_ids_scratch: Vec<i32>,
    ckpt_step_count: usize,
    ckpt_sim_time_s: f64,
    ckpt_had_contacts: bool,
    ckpt_contact_was_allowed: bool,
    ckpt_ogc_saturated: bool,
    ckpt_max_strain: f64,
    ckpt_volumes: Vec<(i32, f64, f64)>,
    ckpt_valid: bool,
}

impl GpuInflatableSolver {
    pub fn new(ctx: GpuContext, project: &InflatableProject) -> Self {
        let mesh = build_sim_mesh(project);
        let n_v = mesh.num_vertices;
        let n_t = mesh.num_triangles;
        let n_e = mesh.cloth_edges.len();

        // Scale-invariant effective nodal mass (exact parity with CPU InflatableSolver)
        let mat_table = MaterialTable::build(project, &mesh);
        let scale_ref = (mesh.avg_edge_length_m / 0.03).clamp(0.01, 1.0);
        let (mass_mult, min_eff_mass) = if project.sim_settings.true_time_dynamics {
            (30.0, (0.0085 * scale_ref).max(0.0012))
        } else {
            (120.0, (0.035 * scale_ref).max(0.005))
        };
        let mut true_mass = vec![0.0_f64; n_v];
        let mut base_inv_mass = vec![0.0_f64; n_v];
        for i in 0..n_v {
            let tm = mat_table.vert_true_mass[i];
            true_mass[i] = tm;
            let eff_m = (tm * mass_mult).max(min_eff_mass);
            base_inv_mass[i] = 1.0 / eff_m;
        }
        let inv_mass = base_inv_mass.clone();

        let mut init_max_seam_gap = 0.0_f64;
        for st in &mesh.seam_stitches {
            let (a, b) = (st.v_a * 3, st.v_b * 3);
            let d = ((mesh.init_positions[b] - mesh.init_positions[a]).powi(2)
                + (mesh.init_positions[b + 1] - mesh.init_positions[a + 1]).powi(2)
                + (mesh.init_positions[b + 2] - mesh.init_positions[a + 2]).powi(2))
            .sqrt();
            init_max_seam_gap = init_max_seam_gap.max(d);
        }
        let has_holes = project
            .pieces
            .iter()
            .any(|p| p.holes.as_ref().is_some_and(|h| !h.is_empty()));
        let step_close_m = (mesh.avg_edge_length_m * 0.9).clamp(0.008, 0.022);
        let seam_close_steps: usize =
            if (has_holes && init_max_seam_gap > 0.03) || init_max_seam_gap > 0.05 {
                ((init_max_seam_gap / step_close_m).ceil() as usize).clamp(6, 24)
            } else {
                0
            };

        let init_intersection_count =
            crate::sim::solver::InflatableSolver::count_mesh_intersections_for_mesh_material(
                &mesh,
                &project.material,
                &mesh.init_positions,
            );
        let startup_stabilization_enabled = true;
        let adaptive_backtracking_enabled = true;
        let mut target_pressures_pa = HashMap::new();
        let mut effective_pressures_pa = HashMap::new();
        let mut chamber_gas = HashMap::new();
        let mut last_setpoint_pa = HashMap::new();
        let mut all_cids: Vec<i32> = Vec::new();
        for ch in &project.chambers {
            if ch.id >= 0 && !all_cids.contains(&ch.id) {
                all_cids.push(ch.id);
            }
        }
        for surf in &mesh.chamber_surfaces {
            if surf.chamber_id >= 0 && !all_cids.contains(&surf.chamber_id) {
                all_cids.push(surf.chamber_id);
            }
        }
        for &cid in mesh
            .tri_chamber_in
            .iter()
            .chain(mesh.tri_chamber_out.iter())
            .chain(mesh.vert_chamber_in.iter())
            .chain(mesh.vert_chamber_out.iter())
        {
            if cid >= 0 && !all_cids.contains(&cid) {
                all_cids.push(cid);
            }
        }
        all_cids.sort_unstable();
        let mut chamber_slot_map: HashMap<i32, i32> = HashMap::with_capacity(all_cids.len());
        for (slot, &cid) in all_cids.iter().enumerate() {
            if slot < 32 {
                chamber_slot_map.insert(cid, slot as i32);
            }
        }
        let map_cid = |cid: i32| -> i32 {
            if cid < 0 {
                -1
            } else {
                chamber_slot_map.get(&cid).copied().unwrap_or(-1)
            }
        };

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
        let mut ch_colors = [[0.55_f32, 0.60, 0.68, 1.0]; 32];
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
            let cslot = map_cid(ch.id);
            if cslot >= 0 && (cslot as usize) < 32 {
                let rgb = parse_hex_rgb(&ch.color);
                ch_colors[cslot as usize] = [rgb[0], rgb[1], rgb[2], 1.0];
            }
        }

        let mut min_y = f64::INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        for i in 0..n_v {
            let y = mesh.init_positions[i * 3 + 1];
            min_y = min_y.min(y);
            max_y = max_y.max(y);
        }
        let floor_y = if min_y.is_finite() {
            min_y - 0.004 - project.sim_settings.floor_offset_cm.max(0.0) * 0.01
        } else {
            -0.1
        };
        let init_press_plate_y = if max_y.is_finite() {
            max_y + 0.012
        } else {
            0.2
        };

        let (bend_role_flags, init_upper_axis, init_lower_axis) =
            build_bend_role_flags(&mesh, &mesh.init_positions);

        // All vertex weld groups (including singletons) packed as [offsets[n_wg+1], verts[n_v]]
        // so copy + seam-weld pressure positions run in a single fused dispatch!
        let mut group_map: HashMap<usize, Vec<usize>> = HashMap::new();
        for (vi, &gid) in mesh.weld_group.iter().enumerate() {
            group_map.entry(gid).or_default().push(vi);
        }
        let mut all_weld_groups: Vec<Vec<usize>> = group_map.into_values().collect();
        all_weld_groups.sort_unstable_by_key(|g| g[0]);
        let num_weld_groups = all_weld_groups.len() as u32;
        let mut weld_groups_packed: Vec<u32> = Vec::with_capacity(all_weld_groups.len() + 1 + n_v);
        let mut wg_acc = 0u32;
        for grp in &all_weld_groups {
            weld_groups_packed.push(wg_acc);
            wg_acc += grp.len() as u32;
        }
        weld_groups_packed.push(wg_acc);
        for grp in &all_weld_groups {
            for &vi in grp {
                weld_groups_packed.push(vi as u32);
            }
        }

        // Vertex-to-triangle CSR packed as [offsets[n_v+1], tri_indices[n_t*3]]
        let mut vt_counts = vec![0u32; n_v];
        for t in 0..n_t {
            vt_counts[mesh.triangles[t * 3]] += 1;
            vt_counts[mesh.triangles[t * 3 + 1]] += 1;
            vt_counts[mesh.triangles[t * 3 + 2]] += 1;
        }
        let mut vert_tri_csr = vec![0u32; n_v + 1 + n_t * 3];
        let mut acc = 0u32;
        for v in 0..n_v {
            vert_tri_csr[v] = acc;
            acc += vt_counts[v];
        }
        vert_tri_csr[n_v] = acc;
        let mut vt_cursor = vert_tri_csr[0..n_v].to_vec();
        let vt_base = n_v + 1;
        for t in 0..n_t {
            for k in 0..3 {
                let v = mesh.triangles[t * 3 + k];
                let dst = vt_cursor[v] as usize;
                vert_tri_csr[vt_base + dst] = t as u32;
                vt_cursor[v] += 1;
            }
        }

        // Greedy graph colorings for GPU Gauss-Seidel passes
        let tri_verts: Vec<Vec<usize>> = (0..n_t)
            .map(|t| {
                vec![
                    mesh.triangles[t * 3],
                    mesh.triangles[t * 3 + 1],
                    mesh.triangles[t * 3 + 2],
                ]
            })
            .collect();
        let (tri_order, tri_ranges) = greedy_color_elements(n_v, &tri_verts);

        let stitch_verts: Vec<Vec<usize>> = mesh
            .seam_stitches
            .iter()
            .map(|st| vec![st.v_a, st.v_b])
            .collect();
        let (stitch_order, stitch_ranges) = greedy_color_elements(n_v, &stitch_verts);

        let bend_verts: Vec<Vec<usize>> = mesh
            .bending_pairs
            .iter()
            .map(|bp| {
                let mut v = vec![bp.e0, bp.e1, bp.opp0, bp.opp1];
                if bp.e0_b != bp.e0 {
                    v.push(bp.e0_b);
                }
                if bp.e1_b != bp.e1 {
                    v.push(bp.e1_b);
                }
                v
            })
            .collect();
        let (bend_order, bend_ranges) = greedy_color_elements(n_v, &bend_verts);

        let edge_verts: Vec<Vec<usize>> = mesh
            .cloth_edges
            .iter()
            .map(|ed| vec![ed.v0, ed.v1])
            .collect();
        let (edge_order, edge_ranges) = greedy_color_elements(n_v, &edge_verts);

        // Pack all color orders into one buffer + pre-build 256-byte-aligned DispatchArg slots
        let mut color_order_all: Vec<u32> = Vec::with_capacity(
            tri_order.len() + stitch_order.len() + bend_order.len() + edge_order.len(),
        );
        let mut dispatch_bytes: Vec<u8> = Vec::new();
        let mut push_arg = |arg: DispatchArg| -> u32 {
            let offset = dispatch_bytes.len() as u32;
            dispatch_bytes.extend_from_slice(bytemuck::bytes_of(&arg));
            let pad = DISPATCH_ALIGN - std::mem::size_of::<DispatchArg>();
            dispatch_bytes.resize(dispatch_bytes.len() + pad, 0);
            offset
        };

        let mut slot_flags = [0u32; 16];
        for (f, dst) in slot_flags.iter_mut().enumerate() {
            *dst = push_arg(DispatchArg {
                start: 0,
                count: 0,
                flags: f as u32,
                extra: 0,
            });
        }

        let dev_limits = ctx.device.limits();
        let has_smem_fast = n_v <= 2048
            && dev_limits.max_compute_workgroup_storage_size >= 44032
            && dev_limits.max_compute_invocations_per_workgroup >= 512
            && dev_limits.max_compute_workgroup_size_x >= 512;

        let tri_base = color_order_all.len() as u32;
        color_order_all.extend_from_slice(&tri_order);
        let tri_color_plan = build_color_plan(
            tri_base,
            &tri_ranges,
            FUSE_COLOR_MAX,
            &mut color_order_all,
            &mut push_arg,
        );

        let stitch_base = color_order_all.len() as u32;
        color_order_all.extend_from_slice(&stitch_order);
        let stitch_color_plan = build_color_plan(
            stitch_base,
            &stitch_ranges,
            FUSE_COLOR_MAX_BENDS,
            &mut color_order_all,
            &mut push_arg,
        );

        let bend_base = color_order_all.len() as u32;
        color_order_all.extend_from_slice(&bend_order);
        let bend_color_plan = build_color_plan(
            bend_base,
            &bend_ranges,
            if has_smem_fast {
                u32::MAX
            } else {
                FUSE_COLOR_MAX_BENDS
            },
            &mut color_order_all,
            &mut push_arg,
        );

        let edge_base = color_order_all.len() as u32;
        color_order_all.extend_from_slice(&edge_order);
        let edge_color_plan = build_color_plan(
            edge_base,
            &edge_ranges,
            FUSE_COLOR_MAX,
            &mut color_order_all,
            &mut push_arg,
        );

        // Build per-vertex and per-triangle GPU arrays
        let mut pos_init: Vec<[f32; 4]> = Vec::with_capacity(n_v);
        let mut prev_pos_init: Vec<[f32; 4]> = Vec::with_capacity(n_v);
        let vel_init: Vec<[f32; 4]> = vec![[0.0; 4]; n_v];
        for (i, &im) in inv_mass.iter().enumerate().take(n_v) {
            let p = [
                mesh.init_positions[i * 3] as f32,
                mesh.init_positions[i * 3 + 1] as f32,
                mesh.init_positions[i * 3 + 2] as f32,
            ];
            pos_init.push([p[0], p[1], p[2], im as f32]);
            prev_pos_init.push([p[0], p[1], p[2], mesh.vert_area[i] as f32]);
        }

        let tri_woven_init: Vec<WovenTriGpu> = (0..n_t)
            .map(|t| {
                let wt = mesh.woven_tris[t];
                WovenTriGpu {
                    i0: wt.i0 as u32,
                    i1: wt.i1 as u32,
                    i2: wt.i2 as u32,
                    inv_area: wt.inv_area as f32,
                    a0: wt.a0 as f32,
                    a1: wt.a1 as f32,
                    a2: wt.a2 as f32,
                    area: mesh.tri_rest_area[t] as f32,
                    b0: wt.b0 as f32,
                    b1: wt.b1 as f32,
                    b2: wt.b2 as f32,
                    mat: mat_table.tri_mat[t],
                }
            })
            .collect();

        let tri_meta_init: Vec<[i32; 4]> = (0..n_t)
            .map(|t| {
                [
                    map_cid(mesh.tri_chamber_in[t]),
                    map_cid(mesh.tri_chamber_out[t]),
                    mesh.tri_piece_idx[t] as i32,
                    0,
                ]
            })
            .collect();

        // Static rest-pose Morton-ordered LBVH topologies (Karras 2012 + stackless miss ropes)
        let tri_centroids: Vec<[f32; 3]> = (0..n_t)
            .map(|t| {
                let (i0, i1, i2) = (
                    mesh.triangles[t * 3],
                    mesh.triangles[t * 3 + 1],
                    mesh.triangles[t * 3 + 2],
                );
                [
                    ((mesh.init_positions[i0 * 3]
                        + mesh.init_positions[i1 * 3]
                        + mesh.init_positions[i2 * 3])
                        / 3.0) as f32,
                    ((mesh.init_positions[i0 * 3 + 1]
                        + mesh.init_positions[i1 * 3 + 1]
                        + mesh.init_positions[i2 * 3 + 1])
                        / 3.0) as f32,
                    ((mesh.init_positions[i0 * 3 + 2]
                        + mesh.init_positions[i1 * 3 + 2]
                        + mesh.init_positions[i2 * 3 + 2])
                        / 3.0) as f32,
                ]
            })
            .collect();
        let edge_centroids: Vec<[f32; 3]> = mesh
            .cloth_edges
            .iter()
            .map(|ed| {
                [
                    ((mesh.init_positions[ed.v0 * 3] + mesh.init_positions[ed.v1 * 3]) * 0.5)
                        as f32,
                    ((mesh.init_positions[ed.v0 * 3 + 1] + mesh.init_positions[ed.v1 * 3 + 1])
                        * 0.5) as f32,
                    ((mesh.init_positions[ed.v0 * 3 + 2] + mesh.init_positions[ed.v1 * 3 + 2])
                        * 0.5) as f32,
                ]
            })
            .collect();
        let vert_pts: Vec<[f32; 3]> = (0..n_v)
            .map(|i| {
                [
                    mesh.init_positions[i * 3] as f32,
                    mesh.init_positions[i * 3 + 1] as f32,
                    mesh.init_positions[i * 3 + 2] as f32,
                ]
            })
            .collect();
        let mut vert_morton_order = morton_order_points(&vert_pts);
        // Van der Corput permutation of 32-vertex Morton warps so dense fold/crease warps
        // spread uniformly across early GPU waves instead of clumping at the tail.
        let full_v_warps = vert_morton_order.len() / 32;
        if full_v_warps > 2 {
            let mut warp_perm: Vec<usize> = (0..full_v_warps).collect();
            warp_perm.sort_unstable_by_key(|&w| w.reverse_bits());
            let mut reordered = Vec::with_capacity(vert_morton_order.len());
            for w in warp_perm {
                reordered.extend_from_slice(&vert_morton_order[w * 32..(w + 1) * 32]);
            }
            reordered.extend_from_slice(&vert_morton_order[full_v_warps * 32..]);
            vert_morton_order = reordered;
        }
        let tri_lbvh = build_karras_preorder_lbvh(&tri_centroids);
        let edge_lbvh = build_karras_preorder_lbvh(&edge_centroids);
        let tri_morton_order = tri_lbvh.prim_order;
        let edge_morton_order = edge_lbvh.prim_order;
        let e_wgs_u32 = (n_e as u32).div_ceil(32);
        let mut e_wg_stride = 1u32;
        if e_wgs_u32 > 2 && n_e <= 20_000 {
            let mut s = ((e_wgs_u32 as f64) * 0.618_033_988_75).round() as u32;
            s = s.clamp(1, e_wgs_u32 - 1);
            while gcd_u32(s, e_wgs_u32) != 1 {
                s += 1;
                if s >= e_wgs_u32 {
                    s = 1;
                }
            }
            e_wg_stride = s;
        }
        let lbvh_total_nodes = (lbvh_node_count(n_t) + lbvh_node_count(n_e)).max(1);
        let mut lbvh_nodes_init: Vec<[u32; 4]> = Vec::with_capacity(lbvh_total_nodes);
        lbvh_nodes_init.extend_from_slice(&tri_lbvh.nodes_init);
        lbvh_nodes_init.extend_from_slice(&edge_lbvh.nodes_init);
        let mut lbvh_topo_init: Vec<u32> =
            Vec::with_capacity(tri_lbvh.topo.len() + edge_lbvh.topo.len());
        lbvh_topo_init.extend_from_slice(&tri_lbvh.topo);
        lbvh_topo_init.extend_from_slice(&edge_lbvh.topo);

        // Packed Morton-ordered primitive contact geometry (exact 32B sectors for triangles!):
        // [0 .. n_t*8): triangles in Morton order [i0, i1, i2, piece_idx, wg0, wg1, wg2, orig_t]
        // [n_t*8 .. n_t*8 + n_e*12): edges in Morton order [v0, v1, wg0, wg1, bits(u0), bits(rv0), bits(u1), bits(rv1), piece_idx, orig_e, 0, 0]
        let mut prim_geom_init: Vec<u32> = Vec::with_capacity(n_t * 8 + n_e * 12);
        for &t_u32 in &tri_morton_order {
            let t = t_u32 as usize;
            let i0 = mesh.triangles[t * 3];
            let i1 = mesh.triangles[t * 3 + 1];
            let i2 = mesh.triangles[t * 3 + 2];
            prim_geom_init.push(i0 as u32);
            prim_geom_init.push(i1 as u32);
            prim_geom_init.push(i2 as u32);
            prim_geom_init.push((mesh.tri_piece_idx[t] as i32) as u32);
            prim_geom_init.push((mesh.weld_group[i0] as i32) as u32);
            prim_geom_init.push((mesh.weld_group[i1] as i32) as u32);
            prim_geom_init.push((mesh.weld_group[i2] as i32) as u32);
            prim_geom_init.push(t_u32);
        }
        for &e_u32 in &edge_morton_order {
            let ed = &mesh.cloth_edges[e_u32 as usize];
            prim_geom_init.push(ed.v0 as u32);
            prim_geom_init.push(ed.v1 as u32);
            prim_geom_init.push(mesh.weld_group[ed.v0] as u32);
            prim_geom_init.push(mesh.weld_group[ed.v1] as u32);
            prim_geom_init.push((mesh.rest_uv[ed.v0 * 2] as f32).to_bits());
            prim_geom_init.push((mesh.rest_uv[ed.v0 * 2 + 1] as f32).to_bits());
            prim_geom_init.push((mesh.rest_uv[ed.v1 * 2] as f32).to_bits());
            prim_geom_init.push((mesh.rest_uv[ed.v1 * 2 + 1] as f32).to_bits());
            prim_geom_init.push((ed.piece_idx as i32) as u32);
            prim_geom_init.push(e_u32);
            prim_geom_init.push(0);
            prim_geom_init.push(0);
        }

        // Packed vertex contact metadata:
        // [0 .. n_v*4): [cin, cout, piece_idx, weld_group]
        // [n_v*4 .. n_v*6): [bitcast<i32>(rest_u), bitcast<i32>(rest_v)]
        // [n_v*6 .. n_v*7 + 1): excl_offsets
        // [n_v*7 + 1 .. vert_morton_off): sorted excl weld groups
        // [vert_morton_off .. vert_morton_off + n_v): Morton-ordered vertex query indices
        let mut vert_cmeta_init: Vec<i32> =
            Vec::with_capacity(n_v * 8 + 1 + mesh.contact_excl_groups.len());
        for i in 0..n_v {
            vert_cmeta_init.push(map_cid(mesh.vert_chamber_in[i]));
            vert_cmeta_init.push(map_cid(mesh.vert_chamber_out[i]));
            vert_cmeta_init.push(mesh.vert_piece_idx[i] as i32);
            vert_cmeta_init.push(mesh.weld_group[i] as i32);
        }
        for i in 0..n_v {
            vert_cmeta_init.push((mesh.rest_uv[i * 2] as f32).to_bits() as i32);
            vert_cmeta_init.push((mesh.rest_uv[i * 2 + 1] as f32).to_bits() as i32);
        }
        for &off in &mesh.contact_excl_offsets {
            vert_cmeta_init.push(off as i32);
        }
        for &g in &mesh.contact_excl_groups {
            vert_cmeta_init.push(g as i32);
        }
        let vert_morton_off = vert_cmeta_init.len() as u32;
        for &vi in &vert_morton_order {
            vert_cmeta_init.push(vi as i32);
        }

        let mut mw_map: HashMap<(usize, usize), u32> = HashMap::new();
        let mut stitch_mw_nodes: Vec<(u32, u32)> = Vec::with_capacity(mesh.seam_stitches.len());
        for st in &mesh.seam_stitches {
            if st.stiffness_scale < 0.99 {
                let next_a = mw_map.len() as u32;
                let na = *mw_map.entry((st.seam_idx, st.v_a)).or_insert(next_a);
                let next_b = mw_map.len() as u32;
                let nb = *mw_map.entry((st.seam_idx, st.v_b)).or_insert(next_b);
                stitch_mw_nodes.push((na, nb));
            } else {
                stitch_mw_nodes.push((0, 0));
            }
        }
        let delta_fixed_slots = n_v.max(mw_map.len()).max(1) as u32;

        let stitches_init: Vec<StitchGpu> = mesh
            .seam_stitches
            .iter()
            .zip(stitch_mw_nodes.iter())
            .enumerate()
            .map(|(s, (st, &(na, nb)))| StitchGpu {
                v_a: st.v_a as u32,
                v_b: st.v_b as u32,
                spacing_m: st.spacing_m as f32,
                lambda: 0.0,
                tension_n_per_cm: 0.0,
                stiffness_scale: st.stiffness_scale as f32,
                node_a: na,
                node_b: nb,
                k_stitch: mat_table.stitch_k[s] as f32,
                slip_gap_m: mat_table.stitch_slip_gap[s] as f32,
                seam_break_n_per_cm: mat_table.stitch_break_n_per_cm[s] as f32,
                cloth_break_n_per_cm: mat_table.stitch_cloth_break_n_per_cm[s] as f32,
            })
            .collect();

        let edge_k = isotropic_edge_stiffness(&mesh, &project.material, &mat_table);
        let edges_init: Vec<EdgeGpu> = mesh
            .cloth_edges
            .iter()
            .zip(&edge_k)
            .map(|(ed, &k)| EdgeGpu {
                v0: ed.v0 as u32,
                v1: ed.v1 as u32,
                rest_len_m: ed.rest_len_m as f32,
                stiffness: k as f32,
                lambda: 0.0,
                comp_lambda: 0.0,
                tension_n_per_cm: 0.0,
                _pad: 0.0,
            })
            .collect();

        let bends_init: Vec<BendGpu> = mesh
            .bending_pairs
            .iter()
            .zip(&mat_table.hinge_scale)
            .map(|(bp, &hs)| BendGpu {
                e0: bp.e0 as u32,
                e1: bp.e1 as u32,
                opp0: bp.opp0 as u32,
                opp1: bp.opp1 as u32,
                rest_angle: bp.rest_angle as f32,
                geom_weight: (bp.geom_weight.max(0.5) * hs).max(1e-6) as f32,
                e0_b: bp.e0_b as u32,
                e1_b: bp.e1_b as u32,
            })
            .collect();

        let base_stab_init: Vec<BaseStabGpu> = mesh
            .base_stabilize_vertices
            .iter()
            .map(|&vi| BaseStabGpu {
                tx: mesh.init_positions[vi * 3] as f32,
                ty: mesh.init_positions[vi * 3 + 1] as f32,
                tz: mesh.init_positions[vi * 3 + 2] as f32,
                vert_idx: vi as u32,
            })
            .collect();

        // Chamber volume triangles: [i0, i1, i2, chamber_slot]
        let mut chamber_id_order: Vec<i32> = Vec::with_capacity(mesh.chamber_surfaces.len());
        let mut chamber_tris_init: Vec<[u32; 4]> = Vec::new();
        for (slot, surf) in mesh.chamber_surfaces.iter().enumerate() {
            chamber_id_order.push(surf.chamber_id);
            for tri in surf.triangles.as_chunks::<3>().0 {
                chamber_tris_init.push([tri[0] as u32, tri[1] as u32, tri[2] as u32, slot as u32]);
            }
        }
        let num_chamber_tris = chamber_tris_init.len() as u32;

        // Seam render edges metadata
        let seam_edges_init: Vec<SeamEdgeMetaGpu> = mesh
            .seam_render_edges
            .iter()
            .map(|se| {
                let rgb = mesh
                    .seam_colors
                    .get(se.seam_idx)
                    .map(|h| parse_hex_rgb(h))
                    .unwrap_or([0.95, 0.35, 0.2]);
                SeamEdgeMetaGpu {
                    v0: se.v0 as u32,
                    v1: se.v1 as u32,
                    stitch0: se.stitch_idx0 as u32,
                    stitch1: se.stitch_idx1 as u32,
                    seam_idx: se.seam_idx as u32,
                    r: rgb[0],
                    g: rgb[1],
                    b: rgb[2],
                }
            })
            .collect();

        // Reuse `max_hash_entries` uniform field to pass `vert_morton_off` into WGSL
        let max_hash_entries = vert_morton_off;
        let max_contacts = (n_v * 16).max(4096) as u32;

        let device = &ctx.device;
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("inflatacad_gpu_physics_wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("gpu_shaders.wgsl").into()),
        });

        let rw_storage = wgpu::BufferUsages::STORAGE
            | wgpu::BufferUsages::COPY_DST
            | wgpu::BufferUsages::COPY_SRC;
        let ro_storage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;

        let sim_uniform_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("sim_uniform_buf"),
            contents: bytemuck::bytes_of(&SimUniforms::zeroed()),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let dispatch_arg_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("dispatch_arg_buf"),
            contents: &dispatch_bytes,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        let pos_buf = create_nonempty_buf(device, "pos_buf", &pos_init, rw_storage);
        let prev_pos_buf = create_nonempty_buf(device, "prev_pos_buf", &prev_pos_init, rw_storage);
        let contact_detect_pos_buf =
            create_nonempty_buf(device, "contact_detect_pos_buf", &pos_init, rw_storage);
        let pressure_pos_buf =
            create_nonempty_buf(device, "pressure_pos_buf", &pos_init, rw_storage);
        let vel_buf = create_nonempty_buf(device, "vel_buf", &vel_init, rw_storage);
        let ckpt_usage = wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC;
        let ckpt_pos_buf = create_nonempty_buf(device, "ckpt_pos_buf", &pos_init, ckpt_usage);
        let ckpt_prev_pos_buf =
            create_nonempty_buf(device, "ckpt_prev_pos_buf", &prev_pos_init, ckpt_usage);
        let ckpt_vel_buf = create_nonempty_buf(device, "ckpt_vel_buf", &vel_init, ckpt_usage);
        let n_v32 = n_v.div_ceil(32) * 32;
        let n_e32 = n_e.div_ceil(32) * 32;
        let side_mem_active_u32s = (n_v32 * VT_SIDE_SLOTS + n_e32 * EE_SIDE_SLOTS * 2).max(1);
        let side_mem_scratch_u32s = n_v * VT_SIDE_SLOTS * 2 + n_e * EE_SIDE_SLOTS * 3;
        let side_mem_active_bytes = (side_mem_active_u32s * 4) as u64;
        let side_mem_all_buf = create_nonempty_buf(
            device,
            "side_mem_all_buf",
            &vec![0_u32; (side_mem_active_u32s + side_mem_scratch_u32s).max(16)],
            rw_storage,
        );
        let ckpt_side_mem_all_buf = create_nonempty_buf(
            device,
            "ckpt_side_mem_all_buf",
            &vec![0_u32; side_mem_active_u32s],
            ckpt_usage,
        );
        let ckpt_state_f32_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ckpt_state_f32_buf"),
            size: (STATE_F32_COUNT * 4) as u64,
            usage: ckpt_usage,
            mapped_at_creation: false,
        });
        let tri_aux_buf = create_nonempty_buf(
            device,
            "tri_aux_buf",
            &vec![[0.0_f32; 4]; n_t.max(1)],
            rw_storage,
        );
        let tri_woven_buf =
            create_nonempty_buf(device, "tri_woven_buf", &tri_woven_init, ro_storage);
        let mat_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("mat_buf"),
            contents: bytemuck::cast_slice(&mat_gpu_table(&mat_table)),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let tri_meta_buf = create_nonempty_buf(device, "tri_meta_buf", &tri_meta_init, ro_storage);
        let tri_lambdas_buf = create_nonempty_buf(
            device,
            "tri_lambdas_buf",
            &vec![TriLambdaGpu::zeroed(); n_t.max(1)],
            rw_storage,
        );
        let vert_tri_csr_buf =
            create_nonempty_buf(device, "vert_tri_csr_buf", &vert_tri_csr, ro_storage);
        let weld_groups_buf =
            create_nonempty_buf(device, "weld_groups_buf", &weld_groups_packed, ro_storage);
        let color_order_buf =
            create_nonempty_buf(device, "color_order_buf", &color_order_all, ro_storage);
        let stitches_buf = create_nonempty_buf(device, "stitches_buf", &stitches_init, rw_storage);
        let edges_buf = create_nonempty_buf(device, "edges_buf", &edges_init, rw_storage);
        let ckpt_tri_lambdas_buf = create_nonempty_buf(
            device,
            "ckpt_tri_lambdas_buf",
            &vec![TriLambdaGpu::zeroed(); n_t.max(1)],
            ckpt_usage,
        );
        let ckpt_stitches_buf =
            create_nonempty_buf(device, "ckpt_stitches_buf", &stitches_init, ckpt_usage);
        let ckpt_edges_buf = create_nonempty_buf(device, "ckpt_edges_buf", &edges_init, ckpt_usage);
        let bends_buf = create_nonempty_buf(device, "bends_buf", &bends_init, ro_storage);
        let base_stab_buf =
            create_nonempty_buf(device, "base_stab_buf", &base_stab_init, ro_storage);
        let vert_normal_buf = create_nonempty_buf(
            device,
            "vert_normal_buf",
            &vec![[0.0_f32, 1.0, 0.0, 0.0]; n_v.max(1)],
            rw_storage,
        );
        let isect_flags_buf = create_nonempty_buf(
            device,
            "isect_flags_buf",
            &vec![0u32; n_v.max(1)],
            rw_storage,
        );
        let prim_geom_buf =
            create_nonempty_buf(device, "prim_geom_buf", &prim_geom_init, ro_storage);
        let lbvh_nodes_buf =
            create_nonempty_buf(device, "lbvh_nodes_buf", &lbvh_nodes_init, rw_storage);
        let lbvh_topo_buf =
            create_nonempty_buf(device, "lbvh_topo_buf", &lbvh_topo_init, ro_storage);
        let lbvh_flags_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("lbvh_flags_buf"),
            size: (lbvh_total_nodes * 4) as u64,
            usage: rw_storage,
            mapped_at_creation: false,
        });
        let avg_edge_init = mesh.avg_edge_length_m.max(1e-5);
        let d_init = enforcement_thickness_m(&project.material, avg_edge_init);
        let rq_init = capture_radius_m(d_init, avg_edge_init);
        let init_ogc_b = ((OGC_GAMMA * rq_init).max(1e-5) as f32).to_bits();
        let ogc_n_v = n_v.max(1);
        let mut ogc_state_init = vec![0_u32; OGC_STATE_HEADER_U32S + 6 * ogc_n_v];
        for b in &mut ogc_state_init[OGC_STATE_HEADER_U32S..OGC_STATE_HEADER_U32S + ogc_n_v] {
            *b = init_ogc_b;
        }
        for p in &mut ogc_state_init
            [OGC_STATE_HEADER_U32S + ogc_n_v..OGC_STATE_HEADER_U32S + 3 * ogc_n_v]
        {
            *p = u32::MAX;
        }
        for b in &mut ogc_state_init
            [OGC_STATE_HEADER_U32S + 3 * ogc_n_v..OGC_STATE_HEADER_U32S + 5 * ogc_n_v]
        {
            *b = init_ogc_b;
        }
        let default_mu_bits = (project.material.friction_mu() as f32).to_bits();
        for (i, slot) in ogc_state_init
            [OGC_STATE_HEADER_U32S + 5 * ogc_n_v..OGC_STATE_HEADER_U32S + 6 * ogc_n_v]
            .iter_mut()
            .enumerate()
        {
            *slot = mat_table
                .vert_friction_mu
                .get(i)
                .map_or(default_mu_bits, |&mu| (mu as f32).to_bits());
        }
        let ogc_state_buf =
            create_nonempty_buf(device, "ogc_state_buf", &ogc_state_init, rw_storage);
        let ogc_mom_buf = create_nonempty_buf(
            device,
            "ogc_mom_buf",
            &vec![[0.0_f32; 4]; ogc_n_v],
            rw_storage,
        );
        let ogc_react_buf = create_nonempty_buf(
            device,
            "ogc_react_buf",
            &vec![0_i32; 4 * ogc_n_v],
            rw_storage,
        );
        let vert_cmeta_buf =
            create_nonempty_buf(device, "vert_cmeta_buf", &vert_cmeta_init, ro_storage);
        let candidates_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("candidates_buf"),
            size: (max_contacts as usize * std::mem::size_of::<ContactCandidateGpu>()) as u64,
            usage: rw_storage,
            mapped_at_creation: false,
        });
        let contacts_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("contacts_buf"),
            size: (max_contacts as usize * std::mem::size_of::<ContactConstraintGpu>()) as u64,
            usage: rw_storage,
            mapped_at_creation: false,
        });
        let n_pad_csr = n_v.max(1).next_multiple_of(256).max(256);
        let csr_total_u32s = 4 * n_pad_csr + 3 + (max_contacts as usize) * 4;
        let csr_data_buf = create_nonempty_buf(
            device,
            "csr_data_buf",
            &vec![0_u32; csr_total_u32s],
            rw_storage,
        );
        let vert_contact_force_buf = create_nonempty_buf(
            device,
            "vert_contact_force_buf",
            &vec![[0.0_f32; 4]; n_v.max(1)],
            rw_storage,
        );
        let delta_fixed_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("delta_fixed_buf"),
            contents: bytemuck::cast_slice(&vec![0_i32; (delta_fixed_slots as usize) * 4]),
            usage: rw_storage,
        });
        let contact_bits_u32s = (max_contacts as usize).div_ceil(32).max(1) * 2;
        let contact_bits_buf = create_nonempty_buf(
            device,
            "contact_bits_buf",
            &vec![0_u32; contact_bits_u32s],
            rw_storage,
        );
        let bend_role_flags_buf =
            create_nonempty_buf(device, "bend_role_flags_buf", &bend_role_flags, ro_storage);
        let chamber_tris_buf =
            create_nonempty_buf(device, "chamber_tris_buf", &chamber_tris_init, ro_storage);
        let seam_edges_buf =
            create_nonempty_buf(device, "seam_edges_buf", &seam_edges_init, ro_storage);
        let weight_binds_buf = create_nonempty_buf(
            device,
            "weight_binds_buf",
            &[WeightBindGpu::zeroed()],
            ro_storage,
        );

        let mut init_state_f32 = [0.0_f32; STATE_F32_COUNT];
        init_state_f32[0] = init_press_plate_y as f32;
        init_state_f32[2] = init_press_plate_y as f32;
        let state_f32_buf =
            create_nonempty_buf(device, "state_f32_buf", &init_state_f32, rw_storage);
        let state_atomic_buf = create_nonempty_buf(
            device,
            "state_atomic_buf",
            &[0_i32; STATE_ATOMIC_COUNT],
            rw_storage,
        );

        // Zero-copy render buffers (STORAGE | VERTEX | COPY_SRC for throttled UI inspection readback)
        let render_verts_buf = create_nonempty_buf(
            device,
            "render_verts_buf",
            &vec![RenderVertexGpu::zeroed(); n_v.max(1)],
            wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::VERTEX
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
        );
        let n_seam_verts = (mesh.seam_render_edges.len() * 2).max(2);
        let seam_line_verts_buf = create_nonempty_buf(
            device,
            "seam_line_verts_buf",
            &vec![LineVertexGpu::zeroed(); n_seam_verts],
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        );
        let highlight_line_verts_buf = create_nonempty_buf(
            device,
            "highlight_line_verts_buf",
            &vec![LineVertexGpu::zeroed(); n_seam_verts],
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        );

        // Create Bind Group Layouts & Bind Groups
        let bgl_dispatch = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bgl_dispatch"),
            entries: &[bgl_uniform(0, true)],
        });
        let bg_dispatch_arg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bg_dispatch_arg"),
            layout: &bgl_dispatch,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &dispatch_arg_buf,
                    offset: 0,
                    size: wgpu::BufferSize::new(std::mem::size_of::<DispatchArg>() as u64),
                }),
            }],
        });

        let make_bg = |label: &str,
                       entries_layout: &[wgpu::BindGroupLayoutEntry],
                       buffers: &[&wgpu::Buffer]|
         -> (wgpu::BindGroupLayout, wgpu::BindGroup) {
            let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some(label),
                entries: entries_layout,
            });
            let bg_entries: Vec<wgpu::BindGroupEntry<'_>> = buffers
                .iter()
                .enumerate()
                .map(|(i, b)| wgpu::BindGroupEntry {
                    binding: i as u32,
                    resource: b.as_entire_binding(),
                })
                .collect();
            let bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout: &layout,
                entries: &bg_entries,
            });
            (layout, bg)
        };

        let (bgl_weld, bg_weld) = make_bg(
            "weld",
            &[
                bgl_uniform(0, false),
                bgl_storage(1, true),
                bgl_storage(2, false),
                bgl_storage(3, true),
            ],
            &[
                &sim_uniform_buf,
                &pos_buf,
                &pressure_pos_buf,
                &weld_groups_buf,
            ],
        );
        let live_gas_init = vec![
            LiveGasGpu {
                p_gauge_pa: 0.0,
                air_mass_kg: 0.0,
                temp_k: T_AIR_K as f32,
                last_vol_m3: 0.0,
                flow_accum_kg: 0.0,
                _p0: 0.0,
                _p1: 0.0,
                _p2: 0.0,
            };
            32
        ];
        let live_gas_buf = create_nonempty_buf(device, "live_gas_buf", &live_gas_init, rw_storage);
        let ckpt_live_gas_buf =
            create_nonempty_buf(device, "ckpt_live_gas_buf", &live_gas_init, ckpt_usage);
        let gas_ctrl_init = vec![
            GasCtrlGpu {
                p_regulated_pa: 0.0,
                init_air_mass_kg: 0.0,
                init_temp_k: T_AIR_K as f32,
                init_last_vol_m3: 0.0,
                orifice_diam_m: 0.002,
                hose_diam_m: 0.004,
                hose_len_m: 1.0,
                p_res_abs_pa: (P_ATM_PA + 200_000.0) as f32,
                p_cap_pa: 350_000.0,
                vol_slot: u32::MAX,
                valve_dir: 0,
                flags: 0,
                leak_diam_m: 0.0,
                surface_area_m2: 0.1,
                valve_open_frac: 1.0,
                _gpad: 0.0,
            };
            32
        ];
        let gas_ctrl_buf = create_nonempty_buf(device, "gas_ctrl_buf", &gas_ctrl_init, ro_storage);

        let (bgl_ptri, bg_ptri) = make_bg(
            "ptri",
            &[
                bgl_uniform(0, false),
                bgl_storage(1, true),
                bgl_storage(2, true),
                bgl_storage(3, true),
                bgl_storage(4, false),
                bgl_storage(5, true),
                bgl_storage(6, true),
            ],
            &[
                &sim_uniform_buf,
                &pressure_pos_buf,
                &tri_woven_buf,
                &tri_meta_buf,
                &tri_aux_buf,
                &vel_buf,
                &live_gas_buf,
            ],
        );
        let (bgl_euler, bg_euler) = make_bg(
            "euler",
            &[
                bgl_uniform(0, false),
                bgl_storage(1, false),
                bgl_storage(2, false),
                bgl_storage(3, true),
                bgl_storage(4, true),
                bgl_storage(5, true),
                bgl_storage(6, false),
            ],
            &[
                &sim_uniform_buf,
                &pos_buf,
                &prev_pos_buf,
                &vel_buf,
                &tri_aux_buf,
                &vert_tri_csr_buf,
                &state_atomic_buf,
            ],
        );
        let (bgl_stitches, bg_stitches) = make_bg(
            "stitches",
            &[
                bgl_uniform(0, false),
                bgl_storage(1, false),
                bgl_storage(2, false),
                bgl_storage(3, true),
                bgl_storage(4, false),
            ],
            &[
                &sim_uniform_buf,
                &pos_buf,
                &stitches_buf,
                &color_order_buf,
                &delta_fixed_buf,
            ],
        );
        let (bgl_woven, bg_woven) = make_bg(
            "woven",
            &[
                bgl_uniform(0, false),
                bgl_storage(1, false),
                bgl_storage(2, true),
                bgl_storage(3, false),
                bgl_storage(4, true),
                bgl_storage(5, true),
            ],
            &[
                &sim_uniform_buf,
                &pos_buf,
                &tri_woven_buf,
                &tri_lambdas_buf,
                &color_order_buf,
                &mat_buf,
            ],
        );
        let (bgl_edges, bg_edges) = make_bg(
            "edges",
            &[
                bgl_uniform(0, false),
                bgl_storage(1, false),
                bgl_storage(2, false),
                bgl_storage(3, false),
                bgl_storage(4, true),
            ],
            &[
                &sim_uniform_buf,
                &pos_buf,
                &vel_buf,
                &edges_buf,
                &color_order_buf,
            ],
        );
        let (bgl_bends, bg_bends) = make_bg(
            "bends",
            &[
                bgl_uniform(0, false),
                bgl_storage(1, false),
                bgl_storage(2, true),
                bgl_storage(3, true),
            ],
            &[&sim_uniform_buf, &pos_buf, &bends_buf, &color_order_buf],
        );
        let (bgl_constraints, bg_constraints) = make_bg(
            "constraints",
            &[
                bgl_uniform(0, false),
                bgl_storage(1, false),
                bgl_storage(2, true),
                bgl_storage(3, false),
                bgl_storage(4, true),
                bgl_storage(5, false),
                bgl_storage(6, false),
                bgl_storage(7, true),
            ],
            &[
                &sim_uniform_buf,
                &pos_buf,
                &prev_pos_buf,
                &vel_buf,
                &base_stab_buf,
                &state_f32_buf,
                &state_atomic_buf,
                &ogc_state_buf,
            ],
        );
        let (bgl_normals_tris, bg_normals_tris) = make_bg(
            "normals_tris",
            &[
                bgl_uniform(0, false),
                bgl_storage(1, true),
                bgl_storage(2, true),
                bgl_storage(3, false),
            ],
            &[&sim_uniform_buf, &pos_buf, &tri_woven_buf, &tri_aux_buf],
        );
        let (bgl_normals_verts, bg_normals_verts) = make_bg(
            "normals_verts",
            &[
                bgl_uniform(0, false),
                bgl_storage(1, true),
                bgl_storage(2, true),
                bgl_storage(3, false),
            ],
            &[
                &sim_uniform_buf,
                &tri_aux_buf,
                &vert_tri_csr_buf,
                &vert_normal_buf,
            ],
        );
        let (bgl_ogc, bg_ogc) = make_bg(
            "ogc",
            &[
                bgl_uniform(0, false),
                bgl_storage(1, false),
                bgl_storage(2, false),
                bgl_storage(3, false),
                bgl_storage(4, false),
                bgl_storage(5, false),
            ],
            &[
                &sim_uniform_buf,
                &pos_buf,
                &contact_detect_pos_buf,
                &ogc_state_buf,
                &state_atomic_buf,
                &ogc_mom_buf,
            ],
        );
        let (bgl_ogc_post, bg_ogc_post) = make_bg(
            "ogc_post",
            &[
                bgl_uniform(0, false),
                bgl_storage(1, false),
                bgl_storage(2, true),
                bgl_storage(3, false),
                bgl_storage(4, true),
                bgl_storage(5, false),
                bgl_storage(6, false),
                bgl_storage(7, false),
                bgl_storage(8, false),
            ],
            &[
                &sim_uniform_buf,
                &pos_buf,
                &prev_pos_buf,
                &vel_buf,
                &contact_detect_pos_buf,
                &ogc_state_buf,
                &state_f32_buf,
                &state_atomic_buf,
                &ogc_mom_buf,
            ],
        );
        let (bgl_ogc_react, bg_ogc_react) = make_bg(
            "ogc_react",
            &[
                bgl_uniform(0, false),
                bgl_storage(1, true),
                bgl_storage(2, true),
                bgl_storage(3, false),
                bgl_storage(4, false),
                bgl_storage(5, false),
                bgl_storage(6, true),
                bgl_storage(7, false),
            ],
            &[
                &sim_uniform_buf,
                &pos_buf,
                &contact_detect_pos_buf,
                &vel_buf,
                &ogc_mom_buf,
                &ogc_react_buf,
                &prim_geom_buf,
                &ogc_state_buf,
            ],
        );
        let (bgl_lbvh_refit, bg_lbvh_refit) = make_bg(
            "lbvh_refit",
            &[
                bgl_uniform(0, false),
                bgl_storage(1, true),
                bgl_storage(2, false),
                bgl_storage(3, false),
                bgl_storage(4, true),
                bgl_storage(5, false),
                bgl_storage(6, false),
                bgl_storage(7, true),
                bgl_storage(8, false),
            ],
            &[
                &sim_uniform_buf,
                &pos_buf,
                &contact_detect_pos_buf,
                &ogc_state_buf,
                &prim_geom_buf,
                &lbvh_nodes_buf,
                &csr_data_buf,
                &lbvh_topo_buf,
                &lbvh_flags_buf,
            ],
        );
        let (bgl_contact_detect, bg_contact_detect) = make_bg(
            "contact_detect_lbvh",
            &[
                bgl_uniform(0, false),
                bgl_storage(1, true),
                bgl_storage(2, true),
                bgl_storage(3, true),
                bgl_storage(4, true),
                bgl_storage(5, false),
                bgl_storage(6, false),
                bgl_storage(7, false),
            ],
            &[
                &sim_uniform_buf,
                &pos_buf,
                &prim_geom_buf,
                &lbvh_nodes_buf,
                &vert_cmeta_buf,
                &ogc_state_buf,
                &side_mem_all_buf,
                &candidates_buf,
            ],
        );
        let (bgl_csr_build, bg_csr_build) = make_bg(
            "csr_build",
            &[
                bgl_uniform(0, false),
                bgl_storage(1, true),
                bgl_storage(2, false),
                bgl_storage(3, true),
            ],
            &[
                &sim_uniform_buf,
                &candidates_buf,
                &csr_data_buf,
                &ogc_state_buf,
            ],
        );
        let (bgl_csr_sort, bg_csr_sort) = make_bg(
            "csr_sort",
            &[
                bgl_uniform(0, false),
                bgl_storage(1, true),
                bgl_storage(2, false),
                bgl_storage(3, true),
            ],
            &[
                &sim_uniform_buf,
                &candidates_buf,
                &csr_data_buf,
                &ogc_state_buf,
            ],
        );
        let (bgl_contact_refresh, bg_contact_refresh) = make_bg(
            "contact_refresh",
            &[
                bgl_uniform(0, false),
                bgl_storage(1, true),
                bgl_storage(2, true),
                bgl_storage(3, true),
                bgl_storage(4, false),
            ],
            &[
                &sim_uniform_buf,
                &pos_buf,
                &candidates_buf,
                &csr_data_buf,
                &contacts_buf,
            ],
        );
        let (bgl_contact_solve, bg_contact_solve) = make_bg(
            "contact_solve",
            &[
                bgl_uniform(0, false),
                bgl_storage(1, false),
                bgl_storage(2, true),
                bgl_storage(3, false),
                bgl_storage(4, false),
                bgl_storage(5, true),
                bgl_storage(6, false),
                bgl_storage(7, false),
                bgl_storage(8, false),
            ],
            &[
                &sim_uniform_buf,
                &pos_buf,
                &prev_pos_buf,
                &vel_buf,
                &contacts_buf,
                &csr_data_buf,
                &vert_contact_force_buf,
                &state_atomic_buf,
                &contact_bits_buf,
            ],
        );
        let (bgl_contact_gather, bg_contact_gather) = make_bg(
            "contact_gather",
            &[
                bgl_uniform(0, false),
                bgl_storage(1, false),
                bgl_storage(2, false),
                bgl_storage(3, true),
                bgl_storage(4, true),
                bgl_storage(5, false),
                bgl_storage(6, true),
            ],
            &[
                &sim_uniform_buf,
                &pos_buf,
                &vel_buf,
                &contacts_buf,
                &csr_data_buf,
                &vert_contact_force_buf,
                &contact_bits_buf,
            ],
        );
        let (bgl_gather_strain, bg_gather_strain) = make_bg(
            "gather_strain",
            &[
                bgl_uniform(0, false),
                bgl_storage(1, true),
                bgl_storage(2, true),
                bgl_storage(3, false),
                bgl_storage(4, true),
                bgl_storage(5, true),
                bgl_storage(6, true),
                bgl_storage(7, false),
                bgl_storage(8, false),
            ],
            &[
                &sim_uniform_buf,
                &pos_buf,
                &prev_pos_buf,
                &vert_normal_buf,
                &tri_lambdas_buf,
                &tri_aux_buf,
                &vert_tri_csr_buf,
                &render_verts_buf,
                &state_atomic_buf,
            ],
        );
        let (bgl_build_render, bg_build_render) = make_bg(
            "build_render",
            &[
                bgl_uniform(0, false),
                bgl_storage(1, true),
                bgl_storage(2, true),
                bgl_storage(3, true),
                bgl_storage(4, true),
                bgl_storage(5, false),
                bgl_storage(6, false),
                bgl_storage(7, true),
            ],
            &[
                &sim_uniform_buf,
                &pos_buf,
                &vert_normal_buf,
                &vert_cmeta_buf,
                &bend_role_flags_buf,
                &render_verts_buf,
                &state_atomic_buf,
                &isect_flags_buf,
            ],
        );
        let (bgl_telemetry, bg_telemetry) = make_bg(
            "telemetry",
            &[
                bgl_uniform(0, false),
                bgl_storage(1, true),
                bgl_storage(2, true),
                bgl_storage(3, true),
                bgl_storage(4, true),
                bgl_storage(5, false),
            ],
            &[
                &sim_uniform_buf,
                &pos_buf,
                &chamber_tris_buf,
                &stitches_buf,
                &weight_binds_buf,
                &state_atomic_buf,
            ],
        );
        let (bgl_seam_lines, bg_seam_lines) = make_bg(
            "seam_lines",
            &[
                bgl_uniform(0, false),
                bgl_storage(1, true),
                bgl_storage(2, true),
                bgl_storage(3, true),
                bgl_storage(4, false),
                bgl_storage(5, false),
            ],
            &[
                &sim_uniform_buf,
                &pos_buf,
                &stitches_buf,
                &seam_edges_buf,
                &seam_line_verts_buf,
                &highlight_line_verts_buf,
            ],
        );
        let (bgl_isect, bg_isect) = make_bg(
            "mesh_intersections",
            &[
                bgl_uniform(0, false),
                bgl_storage(1, true),
                bgl_storage(2, true),
                bgl_storage(3, true),
                bgl_storage(4, true),
                bgl_storage(5, false),
                bgl_storage(6, false),
            ],
            &[
                &sim_uniform_buf,
                &pos_buf,
                &prim_geom_buf,
                &lbvh_nodes_buf,
                &vert_cmeta_buf,
                &state_atomic_buf,
                &isect_flags_buf,
            ],
        );
        let failure_kernel = FailureAvgKernel::build(&mesh);
        let cloth_avg_buf = create_nonempty_buf(
            device,
            "cloth_avg_buf",
            &failure_kernel.pack_cloth_u32(),
            ro_storage,
        );
        let seam_avg_buf = create_nonempty_buf(
            device,
            "seam_avg_buf",
            &failure_kernel.pack_seam_u32(),
            ro_storage,
        );
        let (bgl_failure_avg, bg_failure_avg) = make_bg(
            "failure_avg",
            &[
                bgl_uniform(0, false),
                bgl_storage(1, true),
                bgl_storage(2, true),
                bgl_storage(3, true),
                bgl_storage(4, true),
                bgl_storage(5, false),
                bgl_storage(6, true),
            ],
            &[
                &sim_uniform_buf,
                &cloth_avg_buf,
                &seam_avg_buf,
                &render_verts_buf,
                &stitches_buf,
                &state_atomic_buf,
                &vert_contact_force_buf,
            ],
        );

        let (bgl_gas, bg_gas) = make_bg(
            "sealed_gas_substep",
            &[
                bgl_uniform(0, false),
                bgl_storage(1, false),
                bgl_storage(2, false),
                bgl_storage(3, false),
                bgl_storage(4, true),
            ],
            &[
                &sim_uniform_buf,
                &state_atomic_buf,
                &live_gas_buf,
                &state_f32_buf,
                &gas_ctrl_buf,
            ],
        );

        let pipelines = ComputePipelines {
            copy_and_weld_pressure_pos: make_pipeline(
                device,
                &shader,
                "copy_and_weld_pressure_pos",
                &[&bgl_weld],
            ),
            compute_pressure_tris: make_pipeline(
                device,
                &shader,
                "compute_pressure_tris",
                &[&bgl_ptri],
            ),
            euler_predict: make_pipeline(device, &shader, "euler_predict", &[&bgl_euler]),
            project_stitches: make_pipeline(
                device,
                &shader,
                "project_stitches",
                &[&bgl_stitches, &bgl_dispatch],
            ),
            project_stitches_fused: make_pipeline(
                device,
                &shader,
                "project_stitches_fused",
                &[&bgl_stitches, &bgl_dispatch],
            ),
            clear_seam_force_accum: make_pipeline(
                device,
                &shader,
                "clear_seam_force_accum",
                &[&bgl_stitches],
            ),
            accum_multiway_seam_forces: make_pipeline(
                device,
                &shader,
                "accum_multiway_seam_forces",
                &[&bgl_stitches],
            ),
            update_stitch_tensions: make_pipeline(
                device,
                &shader,
                "update_stitch_tensions",
                &[&bgl_stitches],
            ),
            project_woven_tris: make_pipeline(
                device,
                &shader,
                "project_woven_tris",
                &[&bgl_woven, &bgl_dispatch],
            ),
            project_woven_tris_fused: make_pipeline(
                device,
                &shader,
                "project_woven_tris_fused",
                &[&bgl_woven, &bgl_dispatch],
            ),
            eval_tri_strain_tension: make_pipeline(
                device,
                &shader,
                "eval_tri_strain_tension",
                &[&bgl_woven],
            ),
            project_cloth_edges: make_pipeline(
                device,
                &shader,
                "project_cloth_edges",
                &[&bgl_edges, &bgl_dispatch],
            ),
            project_cloth_edges_fused: make_pipeline(
                device,
                &shader,
                "project_cloth_edges_fused",
                &[&bgl_edges, &bgl_dispatch],
            ),
            apply_rayleigh_damping: make_pipeline(
                device,
                &shader,
                "apply_rayleigh_damping",
                &[&bgl_edges, &bgl_dispatch],
            ),
            apply_rayleigh_damping_fused: make_pipeline(
                device,
                &shader,
                "apply_rayleigh_damping_fused",
                &[&bgl_edges, &bgl_dispatch],
            ),
            update_edge_tensions: make_pipeline(
                device,
                &shader,
                "update_edge_tensions",
                &[&bgl_edges],
            ),
            project_bending_pairs: make_pipeline(
                device,
                &shader,
                "project_bending_pairs",
                &[&bgl_bends, &bgl_dispatch],
            ),
            project_bending_pairs_fused: make_pipeline(
                device,
                &shader,
                "project_bending_pairs_fused",
                &[&bgl_bends, &bgl_dispatch],
            ),
            frame_reset_telemetry: make_pipeline(
                device,
                &shader,
                "frame_reset_telemetry",
                &[&bgl_constraints],
            ),
            plate_predict: make_pipeline(device, &shader, "plate_predict", &[&bgl_constraints]),
            stabilize_base: make_pipeline(device, &shader, "stabilize_base", &[&bgl_constraints]),
            stabilize_base_slider: make_pipeline(
                device,
                &shader,
                "stabilize_base_slider",
                &[&bgl_constraints],
            ),
            plate_clear_iter: make_pipeline(
                device,
                &shader,
                "plate_clear_iter",
                &[&bgl_constraints],
            ),
            plate_accum: make_pipeline(device, &shader, "plate_accum", &[&bgl_constraints]),
            plate_resolve: make_pipeline(
                device,
                &shader,
                "plate_resolve",
                &[&bgl_constraints, &bgl_dispatch],
            ),
            plate_clamp_verts: make_pipeline(
                device,
                &shader,
                "plate_clamp_verts",
                &[&bgl_constraints, &bgl_dispatch],
            ),
            finalize_plate_metrics: make_pipeline(
                device,
                &shader,
                "finalize_plate_metrics",
                &[&bgl_constraints],
            ),
            compute_tri_normals: make_pipeline(
                device,
                &shader,
                "compute_tri_normals",
                &[&bgl_normals_tris],
            ),
            compute_vert_normals: make_pipeline(
                device,
                &shader,
                "compute_vert_normals",
                &[&bgl_normals_verts],
            ),
            clamp_ogc_pos: make_pipeline(
                device,
                &shader,
                "clamp_ogc_pos",
                &[&bgl_ogc, &bgl_dispatch],
            ),
            prepare_ogc_redetect_indirect: make_pipeline(
                device,
                &shader,
                "prepare_ogc_redetect_indirect",
                &[&bgl_ogc],
            ),
            project_floor_and_ogc_clamp: make_pipeline(
                device,
                &shader,
                "project_floor_and_ogc_clamp",
                &[&bgl_ogc_post, &bgl_dispatch],
            ),
            ogc_post_fric_and_update_vel: make_pipeline(
                device,
                &shader,
                "ogc_post_fric_and_update_vel",
                &[&bgl_ogc_post, &bgl_dispatch],
            ),
            ogc_react_distribute: make_pipeline(
                device,
                &shader,
                "ogc_react_distribute",
                &[&bgl_ogc_react],
            ),
            ogc_react_apply: make_pipeline(device, &shader, "ogc_react_apply", &[&bgl_ogc_react]),
            ogc_react_clear_flag: make_pipeline(
                device,
                &shader,
                "ogc_react_clear_flag",
                &[&bgl_ogc_react],
            ),
            lbvh_prep_clear: make_pipeline(
                device,
                &shader,
                "lbvh_prep_clear",
                &[&bgl_lbvh_refit, &bgl_dispatch],
            ),
            lbvh_refit_karras: make_pipeline(
                device,
                &shader,
                "lbvh_refit_karras",
                &[&bgl_lbvh_refit, &bgl_dispatch],
            ),
            contact_detect_all_lbvh: make_pipeline(
                device,
                &shader,
                "contact_detect_all_lbvh",
                &[&bgl_contact_detect, &bgl_dispatch],
            ),
            ogc_compute_asym_bounds: make_pipeline(
                device,
                &shader,
                "ogc_compute_asym_bounds",
                &[&bgl_contact_detect, &bgl_dispatch],
            ),
            csr_count_cands: make_pipeline(
                device,
                &shader,
                "csr_count_cands",
                &[&bgl_csr_build, &bgl_dispatch],
            ),
            csr_scan_1wg: make_pipeline(
                device,
                &shader,
                "csr_scan_1wg",
                &[&bgl_csr_build, &bgl_dispatch],
            ),
            csr_scatter_cands: make_pipeline(
                device,
                &shader,
                "csr_scatter_cands",
                &[&bgl_csr_build, &bgl_dispatch],
            ),
            build_csr_from_cands_wg: make_pipeline(
                device,
                &shader,
                "build_csr_from_cands_wg",
                &[&bgl_csr_build, &bgl_dispatch],
            ),
            csr_sort_active_verts: make_pipeline(
                device,
                &shader,
                "csr_sort_active_verts",
                &[&bgl_csr_sort, &bgl_dispatch],
            ),
            refresh_contacts_substep: make_pipeline(
                device,
                &shader,
                "refresh_contacts_substep",
                &[&bgl_contact_refresh],
            ),
            clear_vert_contact_force: make_pipeline(
                device,
                &shader,
                "clear_vert_contact_force",
                &[&bgl_contact_solve],
            ),
            contact_proj_2sweeps_wg: make_pipeline(
                device,
                &shader,
                "contact_proj_2sweeps_wg",
                &[&bgl_contact_solve],
            ),
            contact_fric_force_wg: make_pipeline(
                device,
                &shader,
                "contact_fric_force_wg",
                &[&bgl_contact_solve, &bgl_dispatch],
            ),
            contact_damp_vel_wg: make_pipeline(
                device,
                &shader,
                "contact_damp_vel_wg",
                &[&bgl_contact_solve, &bgl_dispatch],
            ),
            contact_eval_active: make_pipeline(
                device,
                &shader,
                "contact_eval_active",
                &[&bgl_contact_solve],
            ),
            contact_eval_vert_deg: make_pipeline(
                device,
                &shader,
                "contact_eval_vert_deg",
                &[&bgl_contact_gather, &bgl_dispatch],
            ),
            contact_eval_dl: make_pipeline(
                device,
                &shader,
                "contact_eval_dl",
                &[&bgl_contact_solve, &bgl_dispatch],
            ),
            contact_gather_pos: make_pipeline(
                device,
                &shader,
                "contact_gather_pos",
                &[&bgl_contact_gather],
            ),
            contact_friction_eval: make_pipeline(
                device,
                &shader,
                "contact_friction_eval",
                &[&bgl_contact_solve],
            ),
            contact_gather_fric_and_force: make_pipeline(
                device,
                &shader,
                "contact_gather_fric_and_force",
                &[&bgl_contact_gather, &bgl_dispatch],
            ),
            contact_damp_vel_eval: make_pipeline(
                device,
                &shader,
                "contact_damp_vel_eval",
                &[&bgl_contact_solve, &bgl_dispatch],
            ),
            contact_gather_vel: make_pipeline(
                device,
                &shader,
                "contact_gather_vel",
                &[&bgl_contact_gather],
            ),
            finalize_vert_contact_force: make_pipeline(
                device,
                &shader,
                "finalize_vert_contact_force",
                &[&bgl_contact_solve],
            ),
            gather_vert_strain_tension: make_pipeline(
                device,
                &shader,
                "gather_vert_strain_tension",
                &[&bgl_gather_strain],
            ),
            smooth_cloth_failure_metric: make_pipeline(
                device,
                &shader,
                "smooth_cloth_failure_metric",
                &[&bgl_failure_avg],
            ),
            smooth_seam_failure_metric: make_pipeline(
                device,
                &shader,
                "smooth_seam_failure_metric",
                &[&bgl_failure_avg],
            ),
            build_render_verts: make_pipeline(
                device,
                &shader,
                "build_render_verts",
                &[&bgl_build_render],
            ),
            reduce_chamber_volumes: make_pipeline(
                device,
                &shader,
                "reduce_chamber_volumes",
                &[&bgl_telemetry],
            ),
            reduce_weight_centroids: make_pipeline(
                device,
                &shader,
                "reduce_weight_centroids",
                &[&bgl_telemetry],
            ),
            build_seam_lines: make_pipeline(
                device,
                &shader,
                "build_seam_lines",
                &[&bgl_seam_lines],
            ),
            detect_mesh_intersections: make_pipeline(
                device,
                &shader,
                "detect_mesh_intersections",
                &[&bgl_isect],
            ),
            clear_isect_flags: make_pipeline(device, &shader, "clear_isect_flags", &[&bgl_isect]),
            frame_init_sealed_gas: make_pipeline(
                device,
                &shader,
                "frame_init_sealed_gas",
                &[&bgl_gas],
            ),
            clear_substep_chamber_vols: make_pipeline(
                device,
                &shader,
                "clear_substep_chamber_vols",
                &[&bgl_gas],
            ),
            update_sealed_gas_substep: make_pipeline(
                device,
                &shader,
                "update_sealed_gas_substep",
                &[&bgl_gas],
            ),
        };

        let smem_pipes = if has_smem_fast {
            let smem_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("inflatacad_gpu_smem_fast_wgsl"),
                source: wgpu::ShaderSource::Wgsl(include_str!("gpu_mega_substep.wgsl").into()),
            });
            Some(SmemFastPipes {
                contact_proj: make_pipeline(
                    device,
                    &smem_shader,
                    "contact_proj_2sweeps_smem",
                    &[&bgl_contact_solve],
                ),
                contact_fric: make_pipeline(
                    device,
                    &smem_shader,
                    "contact_fric_force_smem",
                    &[&bgl_contact_solve, &bgl_dispatch],
                ),
                contact_damp: make_pipeline(
                    device,
                    &smem_shader,
                    "contact_damp_vel_smem",
                    &[&bgl_contact_solve, &bgl_dispatch],
                ),
                bends: make_pipeline(
                    device,
                    &smem_shader,
                    "project_bending_pairs_smem",
                    &[&bgl_bends, &bgl_dispatch],
                ),
            })
        } else {
            None
        };

        let make_slot = |idx: usize| ReadbackSlot {
            buf_f32: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("readback_f32_{idx}")),
                size: (STATE_F32_COUNT * 4) as u64,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            }),
            buf_atomic: device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("readback_atomic_{idx}")),
                size: (STATE_ATOMIC_COUNT * 4) as u64,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            }),
            f32_ready: Arc::new(AtomicBool::new(false)),
            atomic_ready: Arc::new(AtomicBool::new(false)),
            in_flight: false,
            generation: 0,
            frame_seq: 0,
            frame_dt: 1.0 / 60.0,
            frame_substeps: 36,
        };
        let readback_slots = [make_slot(0), make_slot(1)];

        let last_volumes: Vec<ChamberVolumeInfo> = chamber_id_order
            .iter()
            .map(|&cid| {
                let mut vol_m3 = 0.0;
                if let Some(surf) = mesh.chamber_surfaces.iter().find(|s| s.chamber_id == cid) {
                    let pos = &mesh.init_positions;
                    for tri in surf.triangles.as_chunks::<3>().0 {
                        let (a, b, c) = (tri[0] * 3, tri[1] * 3, tri[2] * 3);
                        vol_m3 += (pos[a] * (pos[b + 1] * pos[c + 2] - pos[b + 2] * pos[c + 1])
                            + pos[a + 1] * (pos[b + 2] * pos[c] - pos[b] * pos[c + 2])
                            + pos[a + 2] * (pos[b] * pos[c + 1] - pos[b + 1] * pos[c]))
                            / 6.0;
                    }
                }
                let eff_kpa = effective_pressures_pa.get(&cid).copied().unwrap_or(0.0) * 1e-3;
                let sealed = chamber_gas.get(&cid).map(|g| g.sealed).unwrap_or(false);
                ChamberVolumeInfo {
                    chamber_id: cid,
                    volume_liters: vol_m3.abs() * 1000.0,
                    pressure_kpa: eff_kpa,
                    air_mass_g: 0.0,
                    flow_rate_g_per_s: 0.0,
                    sealed,
                }
            })
            .collect();

        let ckpt_effective_pressures_pa: Vec<(i32, f64)> = effective_pressures_pa
            .iter()
            .map(|(&k, &v)| (k, v))
            .collect();
        let ckpt_chamber_gas: Vec<(i32, ChamberGasState)> =
            chamber_gas.iter().map(|(&k, &v)| (k, v)).collect();
        let mut chamber_ids_scratch: Vec<i32> = target_pressures_pa.keys().copied().collect();
        chamber_ids_scratch.sort_unstable();
        let ckpt_volumes: Vec<(i32, f64, f64)> = last_volumes
            .iter()
            .map(|v| {
                let ep = effective_pressures_pa
                    .get(&v.chamber_id)
                    .copied()
                    .unwrap_or(0.0);
                (v.chamber_id, v.volume_liters, ep)
            })
            .collect();

        let mut init_aabb_min = [f32::INFINITY; 3];
        let mut init_aabb_max = [f32::NEG_INFINITY; 3];
        for c in mesh.init_positions.as_chunks::<3>().0 {
            for k in 0..3 {
                let v = c[k] as f32;
                init_aabb_min[k] = init_aabb_min[k].min(v);
                init_aabb_max[k] = init_aabb_max[k].max(v);
            }
        }
        let cached_aabb = if init_aabb_min[0].is_finite() {
            (init_aabb_min, init_aabb_max)
        } else {
            ([-0.2; 3], [0.2; 3])
        };

        let init_plate_cx = ((cached_aabb.0[0] + cached_aabb.1[0]) * 0.5) as f64;
        let init_plate_cz = ((cached_aabb.0[2] + cached_aabb.1[2]) * 0.5) as f64;
        let init_plate_unloaded_height_m = (cached_aabb.1[1] as f64 - floor_y).max(0.0);
        let mut solver = Self {
            ctx,
            mesh,
            material: project.material.clone(),
            settings: project.sim_settings.clone(),
            true_mass,
            base_inv_mass,
            inv_mass,
            bound_weights: Vec::new(),
            target_pressures_pa,
            effective_pressures_pa,
            chamber_gas,
            reservoir,
            last_setpoint_pa,
            cached_aabb,
            ch_colors,
            floor_y,
            press_plate_y: init_press_plate_y,
            init_press_plate_y,
            plate_cx: init_plate_cx,
            plate_cz: init_plate_cz,
            plate_unloaded_height_m: init_plate_unloaded_height_m,
            init_plate_cx,
            init_plate_cz,
            init_plate_unloaded_height_m,
            last_plate_force_n: 0.0,
            last_plate_contact_area_m2: 0.0,
            init_upper_axis,
            init_lower_axis,
            step_count: 0,
            seam_close_steps,
            init_max_seam_gap,
            sim_time_s: 0.0,
            last_step_ms: 0.0,
            had_contacts_last_step: false,
            contact_was_allowed: false,
            ogc_saturated_last_frame: false,
            ogc_bounds_enabled: true,
            global_clamps_enabled: false,
            ogc_redetect_count: 0,
            last_contact_count: 0,
            last_total_contact_force_n: 0.0,
            last_max_contact_pressure_kpa: 0.0,
            last_max_penetration_mm: 0.0,
            last_step_disp_clamped: false,
            last_step_speed_clamped: false,
            last_max_strain: 0.0,
            last_max_cloth_tension: 0.0,
            last_max_cloth_util: 0.0,
            last_peak_cloth_tension: 0.0,
            last_peak_cloth_util: 0.0,
            mat_table,
            mat_buf,
            last_max_seam_tension: 0.0,
            last_peak_seam_tension: 0.0,
            last_max_seam_util: 0.0,
            last_peak_seam_util: 0.0,
            last_bend_angle_deg: 0.0,
            last_volumes,
            last_weight_centroids: Vec::new(),
            num_weld_groups,
            num_chamber_tris,
            num_weight_bindings: 0,
            max_hash_entries,
            max_contacts,
            e_wg_stride,
            tri_color_plan,
            stitch_color_plan,
            bend_color_plan,
            edge_color_plan,
            slot_flags,
            sim_uniform_buf,
            dispatch_arg_buf,
            pos_buf,
            prev_pos_buf,
            contact_detect_pos_buf,
            side_mem_all_buf,
            side_mem_active_bytes,
            csr_data_buf,
            vert_contact_force_buf,
            ogc_state_buf,
            ogc_mom_buf,
            ogc_react_buf,
            vel_buf,
            tri_aux_buf,
            vert_tri_csr_buf,
            tri_woven_buf,
            tri_lambdas_buf,
            stitches_buf,
            edges_buf,
            bends_buf,
            vert_normal_buf,
            weight_binds_buf,
            state_f32_buf,
            state_atomic_buf,
            render_verts_buf,
            seam_line_verts_buf,
            highlight_line_verts_buf,
            bg_dispatch_arg,
            bg_weld,
            bg_ptri,
            bg_euler,
            bg_stitches,
            bg_woven,
            bg_edges,
            bg_bends,
            bg_constraints,
            bg_normals_tris,
            bg_normals_verts,
            bg_ogc,
            bg_ogc_post,
            bg_lbvh_refit,
            bg_contact_detect,
            bg_csr_build,
            bg_csr_sort,
            bg_contact_refresh,
            bg_contact_solve,
            bg_contact_gather,
            bg_gather_strain,
            bg_failure_avg,
            bg_build_render,
            bg_telemetry,
            bg_seam_lines,
            bg_isect,
            bg_ogc_react,
            bg_gas,
            live_gas_buf,
            gas_ctrl_buf,
            gas_sync_pending: [true; 32],
            chamber_slot_map,
            stitch_mw_nodes,
            delta_fixed_slots,
            pipelines,
            smem_pipes,
            use_vbd: false,
            vbd_config: crate::sim::gpu_vbd::VbdGpuConfig::default(),
            vbd: None,
            readback_slots,
            readback_cursor: 0,
            readback_generation: 0,
            next_readback_seq: 1,
            last_harvested_seq: 0,
            last_non_finite: false,
            bgl_telemetry,
            chamber_tris_buf,
            startup_stabilization_enabled,
            adaptive_backtracking_enabled,
            intersection_backtracking_enabled: true,
            backtrack_count: 0,
            last_step_backtracked: false,
            init_intersection_count,
            last_intersection_count: init_intersection_count,
            ckpt_intersection_count: init_intersection_count,
            recovery_cooldown_steps: 0,
            last_inv_mass_scale: std::cell::Cell::new(1.0),
            consecutive_backtracks: 0,
            ckpt_pending_verify: false,
            ckpt_pos_buf,
            ckpt_prev_pos_buf,
            ckpt_side_mem_all_buf,
            ckpt_vel_buf,
            ckpt_state_f32_buf,
            ckpt_live_gas_buf,
            ckpt_tri_lambdas_buf,
            ckpt_stitches_buf,
            ckpt_edges_buf,
            ckpt_effective_pressures_pa,
            ckpt_chamber_gas,
            chamber_ids_scratch,
            ckpt_step_count: 0,
            ckpt_sim_time_s: 0.0,
            ckpt_had_contacts: false,
            ckpt_contact_was_allowed: false,
            ckpt_ogc_saturated: false,
            ckpt_max_strain: 0.0,
            ckpt_volumes,
            ckpt_valid: false,
        };

        solver.rebuild_bound_weights(&project.weights);
        solver.upload_vertex_forces_and_masses(false);
        solver.refresh_render_buffers(RenderVisualParams::default());
        solver
    }

    pub fn render_verts_buffer(&self) -> &wgpu::Buffer {
        &self.render_verts_buf
    }

    pub fn seam_line_verts_buffer(&self) -> &wgpu::Buffer {
        &self.seam_line_verts_buf
    }

    pub fn highlight_line_verts_buffer(&self) -> &wgpu::Buffer {
        &self.highlight_line_verts_buf
    }

    pub fn weight_centroids_3d(&self) -> &[[f64; 3]] {
        &self.last_weight_centroids
    }

    pub fn rebuild_bound_weights(&mut self, weights: &[MountedWeight]) {
        self.bound_weights.clear();
        let mut gpu_binds: Vec<WeightBindGpu> = Vec::new();
        for (slot, w) in weights.iter().enumerate() {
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
                if slot < 16 {
                    gpu_binds.push(WeightBindGpu {
                        weight_slot: slot as u32,
                        vert_idx: vi as u32,
                        wt: wt as f32,
                        _pad: 0.0,
                    });
                }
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

        // Update effective inverse masses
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
            self.inv_mass[i] = if base_im <= 0.0 {
                0.0
            } else {
                1.0 / (1.0 / base_im + em)
            };
        }

        self.last_weight_centroids = self.bound_weights.iter().map(|bw| bw.init_pos_m).collect();
        self.num_weight_bindings = gpu_binds.len() as u32;
        self.weight_binds_buf = create_nonempty_buf(
            &self.ctx.device,
            "weight_binds_buf",
            &gpu_binds,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        );
        self.bg_telemetry = self
            .ctx
            .device
            .create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("telemetry"),
                layout: &self.bgl_telemetry,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.sim_uniform_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: self.pos_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: self.chamber_tris_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: self.stitches_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: self.weight_binds_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: self.state_atomic_buf.as_entire_binding(),
                    },
                ],
            });
    }

    /// Updates `pos.w` (inv_mass) and `vel.w` (gravity + mounted weight vertical force) on GPU.
    /// If `preserve_live_state` is true, reads back current `pos`/`vel` first so live motion is untouched.
    fn upload_vertex_forces_and_masses(&self, preserve_live_state: bool) {
        let n_v = self.mesh.num_vertices;
        if n_v == 0 {
            return;
        }
        let mut extra_fy = vec![0.0_f64; n_v];
        if self.settings.gravity_enabled {
            for (fy, &m) in extra_fy.iter_mut().zip(&self.true_mass) {
                *fy -= m * 9.81;
            }
        }
        for bw in &self.bound_weights {
            if !bw.enabled || bw.mass_kg <= 0.0 {
                continue;
            }
            let f_total = bw.mass_kg * 9.81;
            for &(vi, wt) in &bw.bindings {
                extra_fy[vi] -= f_total * wt;
            }
        }

        if preserve_live_state {
            // Read back current pos/vel briefly (only runs when user edits gravity or mounted weights)
            let mut cur_pos = self.readback_vec4_buffer(&self.pos_buf, n_v);
            let mut cur_vel = self.readback_vec4_buffer(&self.vel_buf, n_v);
            for i in 0..n_v {
                cur_pos[i][3] = self.inv_mass[i] as f32;
                cur_vel[i][3] = extra_fy[i] as f32;
            }
            self.ctx
                .queue
                .write_buffer(&self.pos_buf, 0, bytemuck::cast_slice(&cur_pos));
            self.ctx
                .queue
                .write_buffer(&self.vel_buf, 0, bytemuck::cast_slice(&cur_vel));
        } else {
            let mut pos_data = Vec::with_capacity(n_v);
            let mut vel_data = Vec::with_capacity(n_v);
            for (i, &fy) in extra_fy.iter().enumerate().take(n_v) {
                pos_data.push([
                    self.mesh.init_positions[i * 3] as f32,
                    self.mesh.init_positions[i * 3 + 1] as f32,
                    self.mesh.init_positions[i * 3 + 2] as f32,
                    self.inv_mass[i] as f32,
                ]);
                vel_data.push([0.0, 0.0, 0.0, fy as f32]);
            }
            self.ctx
                .queue
                .write_buffer(&self.pos_buf, 0, bytemuck::cast_slice(&pos_data));
            self.ctx
                .queue
                .write_buffer(&self.vel_buf, 0, bytemuck::cast_slice(&vel_data));
        }
    }

    fn last_volume_m3(&self, cid: i32) -> f64 {
        self.last_volumes
            .iter()
            .find(|v| v.chamber_id == cid)
            .map(|v| v.volume_liters * 1e-3)
            .unwrap_or(0.0)
    }

    fn chamber_slot(&self, cid: i32) -> Option<usize> {
        self.chamber_slot_map.get(&cid).copied().and_then(|s| {
            if (0..32).contains(&s) {
                Some(s as usize)
            } else {
                None
            }
        })
    }

    pub fn set_chamber_sealed(&mut self, cid: i32, sealed: bool) {
        let vol_m3 = self.last_volume_m3(cid);
        let eff_pa = self
            .effective_pressures_pa
            .get(&cid)
            .copied()
            .unwrap_or(0.0);
        let slot = self.chamber_slot(cid);
        let gas = self
            .chamber_gas
            .entry(cid)
            .or_insert_with(|| ChamberGasState::from_chamber(sealed, 2.0, 4.0, 1.0));
        let mut need_sync = false;
        if sealed && (!gas.sealed || !gas.mass_initialized) && vol_m3 > 1e-6 {
            gas.air_mass_kg = air_mass_from_pv(eff_pa, vol_m3);
            gas.temp_k = T_AIR_K;
            gas.last_volume_m3 = vol_m3;
            gas.mass_initialized = true;
            need_sync = true;
        }
        gas.sealed = sealed;
        if !sealed {
            gas.valve = ValveAction::Closed;
            gas.last_flow_kg_s = 0.0;
            need_sync = true;
        }
        if need_sync && let Some(s) = slot {
            self.gas_sync_pending[s] = true;
        }
    }

    pub fn set_chamber_valve(&mut self, cid: i32, action: ValveAction) {
        let vol_m3 = self.last_volume_m3(cid);
        let eff_pa = self
            .effective_pressures_pa
            .get(&cid)
            .copied()
            .unwrap_or(0.0);
        let slot = self.chamber_slot(cid);
        let gas = self
            .chamber_gas
            .entry(cid)
            .or_insert_with(|| ChamberGasState::from_chamber(false, 2.0, 4.0, 1.0));
        let mut need_sync = false;
        if action != ValveAction::Closed {
            if (!gas.sealed || !gas.mass_initialized) && vol_m3 > 1e-6 {
                gas.air_mass_kg = air_mass_from_pv(eff_pa, vol_m3);
                gas.temp_k = T_AIR_K;
                gas.last_volume_m3 = vol_m3;
                gas.mass_initialized = true;
                need_sync = true;
            }
            gas.sealed = true;
        }
        gas.valve = action;
        if need_sync && let Some(s) = slot {
            self.gas_sync_pending[s] = true;
        }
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
        let prev_grav = self.settings.gravity_enabled;
        let new_table = MaterialTable::build(project, &self.mesh);
        let dyn_changed = self.settings.true_time_dynamics
            != project.sim_settings.true_time_dynamics
            || new_table
                .vert_true_mass
                .iter()
                .zip(&self.mat_table.vert_true_mass)
                .any(|(a, b)| (a - b).abs() > 1e-12);
        let stitches_changed = new_table
            .stitch_k
            .iter()
            .zip(&self.mat_table.stitch_k)
            .any(|(a, b)| (a - b).abs() > 1e-6)
            || new_table
                .stitch_slip_gap
                .iter()
                .zip(&self.mat_table.stitch_slip_gap)
                .any(|(a, b)| (a - b).abs() > 1e-9)
            || new_table
                .stitch_break_n_per_cm
                .iter()
                .zip(&self.mat_table.stitch_break_n_per_cm)
                .any(|(a, b)| (a - b).abs() > 1e-6)
            || new_table
                .stitch_cloth_break_n_per_cm
                .iter()
                .zip(&self.mat_table.stitch_cloth_break_n_per_cm)
                .any(|(a, b)| (a - b).abs() > 1e-6);
        let fric_changed = new_table
            .vert_friction_mu
            .iter()
            .zip(&self.mat_table.vert_friction_mu)
            .any(|(a, b)| (a - b).abs() > 1e-6);
        self.mat_table = new_table;
        if fric_changed && !self.mat_table.vert_friction_mu.is_empty() {
            let ogc_n_v = self.mesh.num_vertices.max(1);
            let mu_bits: Vec<u32> = self
                .mat_table
                .vert_friction_mu
                .iter()
                .map(|&mu| (mu as f32).to_bits())
                .collect();
            let byte_off = ((OGC_STATE_HEADER_U32S + 5 * ogc_n_v) * 4) as u64;
            self.ctx.queue.write_buffer(
                &self.ogc_state_buf,
                byte_off,
                bytemuck::cast_slice(&mu_bits),
            );
        }
        if stitches_changed && !self.mesh.seam_stitches.is_empty() {
            let stitches_up: Vec<StitchGpu> = self
                .mesh
                .seam_stitches
                .iter()
                .zip(self.stitch_mw_nodes.iter())
                .enumerate()
                .map(|(s, (st, &(na, nb)))| StitchGpu {
                    v_a: st.v_a as u32,
                    v_b: st.v_b as u32,
                    spacing_m: st.spacing_m as f32,
                    lambda: 0.0,
                    tension_n_per_cm: 0.0,
                    stiffness_scale: st.stiffness_scale as f32,
                    node_a: na,
                    node_b: nb,
                    k_stitch: self.mat_table.stitch_k[s] as f32,
                    slip_gap_m: self.mat_table.stitch_slip_gap[s] as f32,
                    seam_break_n_per_cm: self.mat_table.stitch_break_n_per_cm[s] as f32,
                    cloth_break_n_per_cm: self.mat_table.stitch_cloth_break_n_per_cm[s] as f32,
                })
                .collect();
            self.ctx
                .queue
                .write_buffer(&self.stitches_buf, 0, bytemuck::cast_slice(&stitches_up));
        }
        self.ctx.queue.write_buffer(
            &self.mat_buf,
            0,
            bytemuck::cast_slice(&mat_gpu_table(&self.mat_table)),
        );
        if !self.mesh.bending_pairs.is_empty() {
            let bends_up: Vec<BendGpu> = self
                .mesh
                .bending_pairs
                .iter()
                .zip(&self.mat_table.hinge_scale)
                .map(|(bp, &hs)| BendGpu {
                    e0: bp.e0 as u32,
                    e1: bp.e1 as u32,
                    opp0: bp.opp0 as u32,
                    opp1: bp.opp1 as u32,
                    rest_angle: bp.rest_angle as f32,
                    geom_weight: (bp.geom_weight.max(0.5) * hs).max(1e-6) as f32,
                    e0_b: bp.e0_b as u32,
                    e1_b: bp.e1_b as u32,
                })
                .collect();
            self.ctx
                .queue
                .write_buffer(&self.bends_buf, 0, bytemuck::cast_slice(&bends_up));
        }
        let prev_weights_sig: Vec<(String, String, i64, i64, i64, i64, bool)> = self
            .bound_weights
            .iter()
            .map(|w| {
                (
                    w.id.clone(),
                    w.name.clone(),
                    (w.mass_kg * 1e4) as i64,
                    (w.radius_m * 1e4) as i64,
                    (w.init_pos_m[0] * 1e4) as i64,
                    (w.init_pos_m[1] * 1e4) as i64,
                    w.enabled,
                )
            })
            .collect();

        let prev_plate_enabled = self.settings.press_plate_enabled;
        self.material = project.material.clone();
        self.settings = project.sim_settings.clone();
        if self.settings.press_plate_enabled && !prev_plate_enabled {
            self.plate_cx = ((self.cached_aabb.0[0] + self.cached_aabb.1[0]) * 0.5) as f64;
            self.plate_cz = ((self.cached_aabb.0[2] + self.cached_aabb.1[2]) * 0.5) as f64;
            let top_y = self.cached_aabb.1[1] as f64;
            if top_y.is_finite() && top_y > self.floor_y {
                self.plate_unloaded_height_m = (top_y - self.floor_y).max(0.0);
                self.press_plate_y = top_y + 0.004;
                let init_plate = [
                    self.press_plate_y as f32,
                    0.0_f32,
                    self.press_plate_y as f32,
                ];
                self.ctx.queue.write_buffer(
                    &self.state_f32_buf,
                    0,
                    bytemuck::cast_slice(&init_plate),
                );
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
            let vol_m3 = self.last_volume_m3(ch.id);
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
                if let Some(s) = self.chamber_slot_map.get(&ch.id).copied()
                    && (0..32).contains(&s)
                {
                    self.gas_sync_pending[s as usize] = true;
                }
            } else if !ch.sealed && gas.sealed {
                gas.sealed = false;
                gas.valve = ValveAction::Closed;
                gas.last_flow_kg_s = 0.0;
                self.target_pressures_pa.insert(ch.id, pa);
                if let Some(s) = self.chamber_slot_map.get(&ch.id).copied()
                    && (0..32).contains(&s)
                {
                    self.gas_sync_pending[s as usize] = true;
                }
            } else if ch.sealed {
                if gas.valve == ValveAction::Closed && (pa - prev_sp).abs() > 1.0 && vol_m3 > 1e-6 {
                    gas.air_mass_kg = air_mass_from_pv(pa, vol_m3);
                    gas.temp_k = T_AIR_K;
                    gas.last_volume_m3 = vol_m3;
                    gas.mass_initialized = true;
                    self.effective_pressures_pa.insert(ch.id, pa);
                    self.target_pressures_pa.insert(ch.id, pa);
                    if let Some(s) = self.chamber_slot_map.get(&ch.id).copied()
                        && (0..32).contains(&s)
                    {
                        self.gas_sync_pending[s as usize] = true;
                    }
                }
            } else {
                self.target_pressures_pa.insert(ch.id, pa);
            }
            self.effective_pressures_pa.entry(ch.id).or_insert(0.0);
            if let Some(cslot) = self.chamber_slot(ch.id) {
                let rgb = parse_hex_rgb(&ch.color);
                self.ch_colors[cslot] = [rgb[0], rgb[1], rgb[2], 1.0];
            }
        }

        // Update isotropic edge stiffnesses if needed
        if !self.material.is_orthotropic() && !self.mesh.cloth_edges.is_empty() {
            let edge_k = isotropic_edge_stiffness(&self.mesh, &self.material, &self.mat_table);
            let edges_up: Vec<EdgeGpu> = self
                .mesh
                .cloth_edges
                .iter()
                .zip(&edge_k)
                .map(|(ed, &k)| EdgeGpu {
                    v0: ed.v0 as u32,
                    v1: ed.v1 as u32,
                    rest_len_m: ed.rest_len_m as f32,
                    stiffness: k as f32,
                    lambda: 0.0,
                    comp_lambda: 0.0,
                    tension_n_per_cm: 0.0,
                    _pad: 0.0,
                })
                .collect();
            self.ctx
                .queue
                .write_buffer(&self.edges_buf, 0, bytemuck::cast_slice(&edges_up));
        }

        self.chamber_ids_scratch.clear();
        self.chamber_ids_scratch
            .extend(self.target_pressures_pa.keys().copied());
        self.chamber_ids_scratch.sort_unstable();
        self.rebuild_bound_weights(&project.weights);
        let new_weights_sig: Vec<(String, String, i64, i64, i64, i64, bool)> = self
            .bound_weights
            .iter()
            .map(|w| {
                (
                    w.id.clone(),
                    w.name.clone(),
                    (w.mass_kg * 1e4) as i64,
                    (w.radius_m * 1e4) as i64,
                    (w.init_pos_m[0] * 1e4) as i64,
                    (w.init_pos_m[1] * 1e4) as i64,
                    w.enabled,
                )
            })
            .collect();

        if dyn_changed
            || prev_grav != self.settings.gravity_enabled
            || prev_weights_sig != new_weights_sig
        {
            self.upload_vertex_forces_and_masses(true);
        }
    }

    fn stabilization_flags(&self) -> u32 {
        let mut f = 0;
        if self.startup_stabilization_enabled && self.step_count <= 24 {
            f |= STAB_STARTUP;
        }
        if self.last_step_backtracked {
            f |= STAB_BACKTRACK;
        }
        if self.recovery_cooldown_steps > 0 {
            f |= STAB_COOLDOWN;
        }
        if self.last_step_disp_clamped {
            f |= STAB_DISP_CLAMP;
        }
        if self.last_step_speed_clamped {
            f |= STAB_SPEED_CLAMP;
        }
        f
    }

    pub fn set_ogc_bounds_enabled(&mut self, enabled: bool) {
        self.ogc_bounds_enabled = enabled;
        self.global_clamps_enabled = !enabled;
    }

    pub fn set_use_vbd(&mut self, enabled: bool) {
        self.use_vbd = enabled;
        if enabled && self.vbd.is_none() {
            let vbd = crate::sim::gpu_vbd::build_gpu_vbd_state(
                &self.ctx.device,
                self.ctx.is_hardware_gpu,
                &self.mesh,
                &self.sim_uniform_buf,
                &self.pos_buf,
                &self.prev_pos_buf,
                &self.vel_buf,
                &self.tri_aux_buf,
                &self.vert_tri_csr_buf,
                &self.tri_woven_buf,
                &self.tri_lambdas_buf,
                &self.mat_buf,
                &self.bends_buf,
                &self.stitches_buf,
            );
            self.vbd = Some(vbd);
        }
        self.sync_vbd_masses();
    }

    pub fn set_vbd_config(&mut self, cfg: crate::sim::gpu_vbd::VbdGpuConfig) {
        self.vbd_config = cfg;
        self.sync_vbd_masses();
    }

    pub fn vbd_color_stats(&self) -> Option<(u32, usize, u32, usize)> {
        self.vbd
            .as_ref()
            .map(|v| (v.num_nodes, v.num_colors, v.num_hubs, v.num_hub_colors))
    }

    pub fn vbd_debug_summary(&self) -> Option<&str> {
        self.vbd.as_ref().map(|v| v.debug_summary.as_str())
    }

    /// Estimate per-frame elastic constraint compute dispatches (XPBD vs VBD) for RTX barrier analysis.
    pub fn elastic_dispatches_per_frame(
        &self,
        substeps: usize,
        iterations: usize,
    ) -> (usize, usize) {
        let xpbd_per_it = self.stitch_color_plan.steps.len()
            + if self.material.is_orthotropic() {
                self.tri_color_plan.steps.len()
            } else {
                self.edge_color_plan.steps.len()
            };
        let xpbd_bends = self.bend_color_plan.steps.len();
        let xpbd_total = substeps * (iterations * xpbd_per_it + xpbd_bends);
        let vbd_total = if let Some(ref vbd) = self.vbd {
            let (vs, vi) = self.vbd_config.resolve_budget(substeps, iterations);
            vs * vbd.node_dispatches_per_substep(vi)
        } else {
            0
        };
        (xpbd_total, vbd_total)
    }

    fn sync_vbd_masses(&mut self) {
        if self.use_vbd && self.vbd_config.real_mass {
            for i in 0..self.mesh.num_vertices {
                if self.base_inv_mass[i] <= 0.0 {
                    self.inv_mass[i] = 0.0;
                } else {
                    let mut m = self.true_mass[i].max(1e-7);
                    for bw in &self.bound_weights {
                        if bw.enabled && bw.mass_kg > 0.0 {
                            for &(vi, wt) in &bw.bindings {
                                if vi == i {
                                    m += bw.mass_kg * wt;
                                }
                            }
                        }
                    }
                    self.inv_mass[i] = 1.0 / m;
                }
            }
            self.upload_vertex_forces_and_masses(self.step_count > 0);
        } else if !self.use_vbd || !self.vbd_config.real_mass {
            // Recompute standard effective inv_mass with bound weights
            self.inv_mass.copy_from_slice(&self.base_inv_mass);
            for bw in &self.bound_weights {
                if !bw.enabled || bw.mass_kg <= 0.0 {
                    continue;
                }
                for &(vi, wt) in &bw.bindings {
                    if vi < self.inv_mass.len() && self.inv_mass[vi] > 0.0 {
                        let m_eff = 1.0 / self.inv_mass[vi] + bw.mass_kg * wt;
                        self.inv_mass[vi] = 1.0 / m_eff;
                    }
                }
            }
            self.upload_vertex_forces_and_masses(self.step_count > 0);
        }
    }

    fn effective_mass_ratio(&self) -> f64 {
        let s = self.last_inv_mass_scale.get().max(1e-9);
        let (eff, real) = self
            .base_inv_mass
            .iter()
            .zip(&self.true_mass)
            .filter(|(im, _)| **im > 0.0)
            .fold((0.0, 0.0), |(e, r), (im, tm)| (e + 1.0 / (im * s), r + tm));
        if real > 0.0 { eff / real } else { 1.0 }
    }

    pub fn set_stabilization_modes(
        &mut self,
        startup_stabilization: bool,
        adaptive_backtracking: bool,
    ) {
        self.startup_stabilization_enabled = startup_stabilization;
        self.adaptive_backtracking_enabled = adaptive_backtracking;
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
        }
    }

    pub fn reset(&mut self) {
        let n_v = self.mesh.num_vertices;
        let n_t = self.mesh.num_triangles;
        let mut prev_pos_data = Vec::with_capacity(n_v);
        for i in 0..n_v {
            prev_pos_data.push([
                self.mesh.init_positions[i * 3] as f32,
                self.mesh.init_positions[i * 3 + 1] as f32,
                self.mesh.init_positions[i * 3 + 2] as f32,
                self.mesh.vert_area[i] as f32,
            ]);
        }
        self.upload_vertex_forces_and_masses(false);
        if n_v > 0 {
            self.ctx.queue.write_buffer(
                &self.prev_pos_buf,
                0,
                bytemuck::cast_slice(&prev_pos_data),
            );
            let avg_edge = self.mesh.avg_edge_length_m.max(1e-5);
            let d_contact = enforcement_thickness_m(&self.material, avg_edge);
            let r_query = capture_radius_m(d_contact, avg_edge);
            let init_ogc_b = ((OGC_GAMMA * r_query).max(1e-5) as f32).to_bits();
            let nv1 = n_v.max(1);
            let mut ogc_reset = vec![u32::MAX; 5 * nv1];
            for b in &mut ogc_reset[..nv1] {
                *b = init_ogc_b;
            }
            for b in &mut ogc_reset[3 * nv1..] {
                *b = init_ogc_b;
            }
            let ogc_byte_off = (OGC_STATE_HEADER_U32S * 4) as u64;
            self.ctx.queue.write_buffer(
                &self.ogc_state_buf,
                ogc_byte_off,
                bytemuck::cast_slice(&ogc_reset),
            );
        }
        {
            let mut enc = self
                .ctx
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("inflatacad_reset_contact"),
                });
            let v_bytes = (n_v.max(1) * 16) as u64;
            enc.copy_buffer_to_buffer(&self.pos_buf, 0, &self.contact_detect_pos_buf, 0, v_bytes);
            enc.clear_buffer(&self.side_mem_all_buf, 0, Some(self.side_mem_active_bytes));
            enc.clear_buffer(&self.csr_data_buf, 0, None);
            enc.clear_buffer(&self.vert_contact_force_buf, 0, None);
            enc.clear_buffer(
                &self.ogc_state_buf,
                0,
                Some((OGC_STATE_HEADER_U32S * 4) as u64),
            );
            enc.clear_buffer(&self.ogc_mom_buf, 0, None);
            enc.clear_buffer(&self.ogc_react_buf, 0, None);
            self.ctx.queue.submit(Some(enc.finish()));
        }
        if n_t > 0 {
            let zero_lam = vec![TriLambdaGpu::zeroed(); n_t];
            self.ctx
                .queue
                .write_buffer(&self.tri_lambdas_buf, 0, bytemuck::cast_slice(&zero_lam));
        }
        if !self.mesh.seam_stitches.is_empty() {
            let stitches_reset: Vec<StitchGpu> = self
                .mesh
                .seam_stitches
                .iter()
                .zip(self.stitch_mw_nodes.iter())
                .enumerate()
                .map(|(s, (st, &(na, nb)))| StitchGpu {
                    v_a: st.v_a as u32,
                    v_b: st.v_b as u32,
                    spacing_m: st.spacing_m as f32,
                    lambda: 0.0,
                    tension_n_per_cm: 0.0,
                    stiffness_scale: st.stiffness_scale as f32,
                    node_a: na,
                    node_b: nb,
                    k_stitch: self.mat_table.stitch_k[s] as f32,
                    slip_gap_m: self.mat_table.stitch_slip_gap[s] as f32,
                    seam_break_n_per_cm: self.mat_table.stitch_break_n_per_cm[s] as f32,
                    cloth_break_n_per_cm: self.mat_table.stitch_cloth_break_n_per_cm[s] as f32,
                })
                .collect();
            self.ctx.queue.write_buffer(
                &self.stitches_buf,
                0,
                bytemuck::cast_slice(&stitches_reset),
            );
        }
        if !self.mesh.cloth_edges.is_empty() {
            let edge_k = isotropic_edge_stiffness(&self.mesh, &self.material, &self.mat_table);
            let edges_reset: Vec<EdgeGpu> = self
                .mesh
                .cloth_edges
                .iter()
                .zip(&edge_k)
                .map(|(ed, &k)| EdgeGpu {
                    v0: ed.v0 as u32,
                    v1: ed.v1 as u32,
                    rest_len_m: ed.rest_len_m as f32,
                    stiffness: k as f32,
                    lambda: 0.0,
                    comp_lambda: 0.0,
                    tension_n_per_cm: 0.0,
                    _pad: 0.0,
                })
                .collect();
            self.ctx
                .queue
                .write_buffer(&self.edges_buf, 0, bytemuck::cast_slice(&edges_reset));
        }

        let mut init_state_f32 = [0.0_f32; STATE_F32_COUNT];
        init_state_f32[0] = self.init_press_plate_y as f32;
        init_state_f32[2] = self.init_press_plate_y as f32;
        self.ctx.queue.write_buffer(
            &self.state_f32_buf,
            0,
            bytemuck::cast_slice(&init_state_f32),
        );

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
        self.sim_time_s = 0.0;
        self.press_plate_y = self.init_press_plate_y;
        self.plate_cx = self.init_plate_cx;
        self.plate_cz = self.init_plate_cz;
        self.plate_unloaded_height_m = self.init_plate_unloaded_height_m;
        self.last_plate_force_n = 0.0;
        self.last_plate_contact_area_m2 = 0.0;
        self.had_contacts_last_step = false;
        self.contact_was_allowed = false;
        self.ogc_saturated_last_frame = false;
        self.ogc_redetect_count = 0;
        self.last_contact_count = 0;
        self.last_total_contact_force_n = 0.0;
        self.last_max_contact_pressure_kpa = 0.0;
        self.last_max_penetration_mm = 0.0;
        self.last_step_disp_clamped = false;
        self.last_step_speed_clamped = false;
        self.last_max_strain = 0.0;
        self.last_max_cloth_tension = 0.0;
        self.last_max_cloth_util = 0.0;
        self.last_peak_cloth_tension = 0.0;
        self.last_peak_cloth_util = 0.0;
        self.last_max_seam_tension = 0.0;
        self.last_peak_seam_tension = 0.0;
        self.last_max_seam_util = 0.0;
        self.last_peak_seam_util = 0.0;
        self.last_bend_angle_deg = 0.0;
        self.backtrack_count = 0;
        self.last_step_backtracked = false;
        self.last_intersection_count = self.init_intersection_count;
        self.ckpt_intersection_count = self.init_intersection_count;
        self.recovery_cooldown_steps = 0;
        self.consecutive_backtracks = 0;
        self.ckpt_pending_verify = false;
        self.readback_generation = self.readback_generation.wrapping_add(1);
        self.last_harvested_seq = self.next_readback_seq;
        self.last_non_finite = false;
        self.gas_sync_pending = [true; 32];
        self.ckpt_valid = false;
        for v in &mut self.last_volumes {
            let mut vol_m3 = 0.0;
            if let Some(surf) = self
                .mesh
                .chamber_surfaces
                .iter()
                .find(|s| s.chamber_id == v.chamber_id)
            {
                let pos = &self.mesh.init_positions;
                for tri in surf.triangles.as_chunks::<3>().0 {
                    let (a, b, c) = (tri[0] * 3, tri[1] * 3, tri[2] * 3);
                    vol_m3 += (pos[a] * (pos[b + 1] * pos[c + 2] - pos[b + 2] * pos[c + 1])
                        + pos[a + 1] * (pos[b + 2] * pos[c] - pos[b] * pos[c + 2])
                        + pos[a + 2] * (pos[b] * pos[c + 1] - pos[b + 1] * pos[c]))
                        / 6.0;
                }
            }
            v.volume_liters = vol_m3.abs() * 1000.0;
            v.pressure_kpa = 0.0;
            v.air_mass_g = 0.0;
            v.flow_rate_g_per_s = 0.0;
        }
        self.last_weight_centroids = self.bound_weights.iter().map(|bw| bw.init_pos_m).collect();
        self.refresh_render_buffers(RenderVisualParams::default());
    }

    fn compute_base_overrides(
        &mut self,
        substeps: usize,
    ) -> (usize, usize, GpuStepOverrides, bool) {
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
        let mut ov = GpuStepOverrides::default();
        if self.startup_stabilization_enabled && self.step_count < 24 {
            let u = 1.0 - (self.step_count as f64) / 24.0;
            let w = u * u;
            ov.damping_cap = ov.damping_cap.min(base_damp_ref - 0.33 * w);
            ov.rayleigh_extra = ov.rayleigh_extra.max(0.28 * w);
            ov.bend_boost = ov.bend_boost.max(1.0 + 3.0 * w);
            ov.disp_scale = ov.disp_scale.min(1.0 - 0.30 * w);
        }
        let mut sub_eff = base_substeps;
        let in_cooldown = self.recovery_cooldown_steps > 0;
        if self.recovery_cooldown_steps > 0 {
            let cw = (self.recovery_cooldown_steps as f64) / 6.0;
            ov.damping_cap = ov.damping_cap.min(base_damp_ref - 0.22 * cw);
            ov.rayleigh_extra = ov.rayleigh_extra.max(0.20 * cw);
            ov.bend_boost = ov.bend_boost.max(1.0 + 2.0 * cw);
            sub_eff = ((sub_eff as f64) * 1.5).round() as usize;
            self.recovery_cooldown_steps -= 1;
        }
        (base_substeps, sub_eff, ov, in_cooldown)
    }

    fn retry_tier_config(
        base_substeps: usize,
        iterations: usize,
        base_ov: GpuStepOverrides,
        tier: usize,
    ) -> (usize, usize, GpuStepOverrides) {
        match tier {
            1 => (
                (base_substeps * 2).min(144),
                iterations.max(1) + 1,
                GpuStepOverrides {
                    pressure_ramp_scale: 0.65,
                    damping_cap: base_ov.damping_cap.min(0.55),
                    rayleigh_extra: base_ov.rayleigh_extra.max(0.28),
                    bend_boost: base_ov.bend_boost.max(3.5),
                    disp_scale: base_ov.disp_scale.min(0.60),
                    seam_gap_scale: 0.35,
                },
            ),
            2 => (
                (base_substeps * 4).min(240),
                iterations.max(1) + 2,
                GpuStepOverrides {
                    pressure_ramp_scale: 0.40,
                    damping_cap: base_ov.damping_cap.min(0.42),
                    rayleigh_extra: base_ov.rayleigh_extra.max(0.38),
                    bend_boost: base_ov.bend_boost.max(6.0),
                    disp_scale: base_ov.disp_scale.min(0.45),
                    seam_gap_scale: 0.15,
                },
            ),
            _ => (
                (base_substeps * 6).min(300),
                iterations.max(1) + 2,
                GpuStepOverrides {
                    pressure_ramp_scale: 0.20,
                    damping_cap: base_ov.damping_cap.min(0.35),
                    rayleigh_extra: base_ov.rayleigh_extra.max(0.45),
                    bend_boost: base_ov.bend_boost.max(8.0),
                    disp_scale: base_ov.disp_scale.min(0.30),
                    seam_gap_scale: 0.05,
                },
            ),
        }
    }

    fn record_save_vram_checkpoint(&mut self, encoder: &mut wgpu::CommandEncoder) {
        let n_v = self.mesh.num_vertices.max(1);
        let n_t = self.mesh.num_triangles.max(1);
        let n_s = self.mesh.seam_stitches.len().max(1);
        let n_e = self.mesh.cloth_edges.len().max(1);
        let v_bytes = (n_v * 16) as u64;
        encoder.copy_buffer_to_buffer(&self.pos_buf, 0, &self.ckpt_pos_buf, 0, v_bytes);
        encoder.copy_buffer_to_buffer(&self.prev_pos_buf, 0, &self.ckpt_prev_pos_buf, 0, v_bytes);
        encoder.copy_buffer_to_buffer(
            &self.side_mem_all_buf,
            0,
            &self.ckpt_side_mem_all_buf,
            0,
            self.side_mem_active_bytes,
        );
        encoder.copy_buffer_to_buffer(&self.vel_buf, 0, &self.ckpt_vel_buf, 0, v_bytes);
        encoder.copy_buffer_to_buffer(
            &self.state_f32_buf,
            0,
            &self.ckpt_state_f32_buf,
            0,
            (STATE_F32_COUNT * 4) as u64,
        );
        encoder.copy_buffer_to_buffer(
            &self.live_gas_buf,
            0,
            &self.ckpt_live_gas_buf,
            0,
            (32 * std::mem::size_of::<LiveGasGpu>()) as u64,
        );
        encoder.copy_buffer_to_buffer(
            &self.tri_lambdas_buf,
            0,
            &self.ckpt_tri_lambdas_buf,
            0,
            (n_t * std::mem::size_of::<TriLambdaGpu>()) as u64,
        );
        encoder.copy_buffer_to_buffer(
            &self.stitches_buf,
            0,
            &self.ckpt_stitches_buf,
            0,
            (n_s * std::mem::size_of::<StitchGpu>()) as u64,
        );
        encoder.copy_buffer_to_buffer(
            &self.edges_buf,
            0,
            &self.ckpt_edges_buf,
            0,
            (n_e * std::mem::size_of::<EdgeGpu>()) as u64,
        );
        self.ckpt_effective_pressures_pa.clear();
        self.ckpt_effective_pressures_pa
            .extend(self.effective_pressures_pa.iter().map(|(&k, &v)| (k, v)));
        self.ckpt_chamber_gas.clear();
        self.ckpt_chamber_gas
            .extend(self.chamber_gas.iter().map(|(&k, &v)| (k, v)));
        self.ckpt_step_count = self.step_count;
        self.ckpt_sim_time_s = self.sim_time_s;
        self.ckpt_had_contacts = self.had_contacts_last_step;
        self.ckpt_contact_was_allowed = self.contact_was_allowed;
        self.ckpt_ogc_saturated = self.ogc_saturated_last_frame;
        self.ckpt_max_strain = self.last_max_strain;
        self.ckpt_intersection_count = self.last_intersection_count;
        self.ckpt_volumes.clear();
        for v in &self.last_volumes {
            let ep = self
                .effective_pressures_pa
                .get(&v.chamber_id)
                .copied()
                .unwrap_or(0.0);
            self.ckpt_volumes.push((v.chamber_id, v.volume_liters, ep));
        }
        self.ckpt_valid = true;
    }

    fn record_restore_vram_checkpoint(&mut self, encoder: &mut wgpu::CommandEncoder) {
        let n_v = self.mesh.num_vertices.max(1);
        let n_t = self.mesh.num_triangles.max(1);
        let n_s = self.mesh.seam_stitches.len().max(1);
        let n_e = self.mesh.cloth_edges.len().max(1);
        let v_bytes = (n_v * 16) as u64;
        encoder.copy_buffer_to_buffer(&self.ckpt_pos_buf, 0, &self.pos_buf, 0, v_bytes);
        encoder.copy_buffer_to_buffer(&self.ckpt_prev_pos_buf, 0, &self.prev_pos_buf, 0, v_bytes);
        encoder.copy_buffer_to_buffer(
            &self.ckpt_side_mem_all_buf,
            0,
            &self.side_mem_all_buf,
            0,
            self.side_mem_active_bytes,
        );
        encoder.copy_buffer_to_buffer(&self.ckpt_vel_buf, 0, &self.vel_buf, 0, v_bytes);
        encoder.copy_buffer_to_buffer(
            &self.ckpt_state_f32_buf,
            0,
            &self.state_f32_buf,
            0,
            (STATE_F32_COUNT * 4) as u64,
        );
        encoder.copy_buffer_to_buffer(
            &self.ckpt_live_gas_buf,
            0,
            &self.live_gas_buf,
            0,
            (32 * std::mem::size_of::<LiveGasGpu>()) as u64,
        );
        encoder.copy_buffer_to_buffer(
            &self.ckpt_tri_lambdas_buf,
            0,
            &self.tri_lambdas_buf,
            0,
            (n_t * std::mem::size_of::<TriLambdaGpu>()) as u64,
        );
        encoder.copy_buffer_to_buffer(
            &self.ckpt_stitches_buf,
            0,
            &self.stitches_buf,
            0,
            (n_s * std::mem::size_of::<StitchGpu>()) as u64,
        );
        encoder.copy_buffer_to_buffer(
            &self.ckpt_edges_buf,
            0,
            &self.edges_buf,
            0,
            (n_e * std::mem::size_of::<EdgeGpu>()) as u64,
        );
        self.effective_pressures_pa.clear();
        for &(k, v) in &self.ckpt_effective_pressures_pa {
            self.effective_pressures_pa.insert(k, v);
        }
        self.chamber_gas.clear();
        for &(k, v) in &self.ckpt_chamber_gas {
            self.chamber_gas.insert(k, v);
        }
        // Restore CPU-cached volumes so retry never sees a collapsed attempt's volume
        for v in &mut self.last_volumes {
            if let Some(&(_, vol_l, ep)) = self
                .ckpt_volumes
                .iter()
                .find(|&&(cid, _, _)| cid == v.chamber_id)
            {
                v.volume_liters = vol_l;
                v.pressure_kpa = ep * 1e-3;
            }
        }
        self.gas_sync_pending = [false; 32];
        self.last_intersection_count = self.ckpt_intersection_count;
        self.last_max_strain = self.ckpt_max_strain;
        self.step_count = self.ckpt_step_count;
        self.sim_time_s = self.ckpt_sim_time_s;
        self.had_contacts_last_step = self.ckpt_had_contacts;
        self.contact_was_allowed = self.ckpt_contact_was_allowed;
        self.ogc_saturated_last_frame = self.ckpt_ogc_saturated;
        self.last_non_finite = false;
    }

    fn is_gpu_instability_detected(&self, severe_only: bool) -> bool {
        if !self.ckpt_valid {
            return false;
        }
        if self.last_non_finite || !self.last_max_strain.is_finite() {
            return true;
        }
        if self.last_max_strain > 85.0 && self.last_max_strain > self.ckpt_max_strain * 2.0 + 30.0 {
            return true;
        }
        let contact_allowed_now = self.settings.contact_enabled
            && (!self.settings.settle_before_contact
                || self.step_count >= self.settings.settle_steps);
        if self.intersection_backtracking_enabled && contact_allowed_now {
            if severe_only {
                if self.last_intersection_count >= self.ckpt_intersection_count.saturating_add(16) {
                    return true;
                }
            } else {
                let isect_delta_req = (self.ckpt_intersection_count / 2).max(3);
                let first_breach = (self.ckpt_intersection_count < 4
                    && self.last_intersection_count >= 4)
                    || (self.ckpt_intersection_count == 0 && self.last_intersection_count >= 3);
                let major_surge = self.last_intersection_count
                    >= self.ckpt_intersection_count.saturating_add(isect_delta_req)
                    && self.last_intersection_count >= 4;
                if first_breach || major_surge {
                    return true;
                }
            }
        }
        for vol in &self.last_volumes {
            let p_after = self
                .effective_pressures_pa
                .get(&vol.chamber_id)
                .copied()
                .unwrap_or(0.0);
            if p_after < 2000.0 {
                continue;
            }
            if let Some(&(_, v_before, p_before)) = self
                .ckpt_volumes
                .iter()
                .find(|&&(id, _, _)| id == vol.chamber_id)
                && v_before > 0.10
                && p_after >= p_before * 0.90
                && vol.volume_liters < v_before * 0.88
            {
                return true;
            }
        }
        false
    }

    fn build_uniforms(
        &self,
        dt: f64,
        substeps: usize,
        _iterations: usize,
        visual: RenderVisualParams,
        ov: GpuStepOverrides,
    ) -> SimUniforms {
        let dt_sq = dt * dt;
        let mut max_p = 20_000.0_f64;
        for &p in self.effective_pressures_pa.values() {
            max_p = max_p.max(p.abs());
        }
        let avg_edge = self.mesh.avg_edge_length_m.max(1e-5);
        // `min_eff_mass` scales linearly with `h` for CFL stability at the mode baseline
        // (24 substeps quasi-static, 48 substeps true-time). When the user selects higher
        // quality substeps beyond the mode baseline on a fine mesh, restore inertia only
        // linearly with substep headroom (never double-counting true-time's 2x substeps
        // and never jumping mass discontinuously during backtrack retries).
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
        let inv_mass_scale = if self.use_vbd && self.vbd_config.real_mass {
            1.0
        } else if self.use_vbd {
            // VBD's exact 3x3 Hessian handles high pressure with gentler sqrt mass scaling
            // (exact 1.0x at <= 20 kPa, ~1.58x more responsive at 50 kPa than XPBD's linear floor).
            let p_scale = (max_p / 20_000.0).max(1.0).sqrt();
            let base = fine_inertia_restore / p_scale;
            if self.settings.true_time_dynamics {
                fine_inertia_restore / (max_p / 20_000.0).max(1.0)
            } else {
                base * (self.vbd_config.inv_mass_boost.clamp(0.5, 16.0) as f64)
            }
        } else {
            fine_inertia_restore / (max_p / 20_000.0).max(1.0)
        };
        self.last_inv_mass_scale.set(inv_mass_scale);
        let d_contact = enforcement_thickness_m(&self.material, avg_edge);
        let r_query = capture_radius_m(d_contact, avg_edge);
        let contact_cell = contact_cell_size_m(d_contact, r_query, avg_edge);
        let contact_allowed = self.settings.contact_enabled
            && (!self.settings.settle_before_contact
                || self.step_count >= self.settings.settle_steps);
        let use_ogc = self.ogc_bounds_enabled && contact_allowed && dt <= OGC_MAX_SUBSTEP_DT;
        let use_global_clamps = if use_ogc {
            self.global_clamps_enabled
        } else {
            true
        };
        let mut ogc_flags = 0u32;
        if use_ogc {
            ogc_flags |= 1;
        }
        if use_global_clamps {
            ogc_flags |= 2;
        }
        if contact_allowed {
            ogc_flags |= 4;
        }
        if self.step_count < self.seam_close_steps {
            ogc_flags |= 8;
        }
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

        let seam_k = 1.2e6;
        let seam_alpha = 1.0 / (seam_k * dt_sq);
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

        let e_weft = e_warp * self.material.weft_ratio();
        let g_bias = e_warp * self.material.bias_ratio();
        let g_lock = e_warp * 0.65;
        let sin_lock = self.material.shear_lock().to_radians().sin();

        let mut p_table = [[0.0_f32; 4]; 8];
        for (&cid, &pa) in &self.effective_pressures_pa {
            if let Some(idx) = self.chamber_slot(cid) {
                p_table[idx >> 2][idx & 3] = pa as f32;
            }
        }

        let mut flags = 0u32;
        if use_ortho {
            flags |= 1;
        }
        if self.settings.floor_enabled {
            flags |= 2;
        }
        if self.settings.press_plate_enabled {
            flags |= 4;
        }
        if self.settings.stabilize_base {
            flags |= 8;
        }
        if visual.show_seams {
            flags |= 16;
        }
        if self.settings.gravity_enabled {
            flags |= 32;
        }

        SimUniforms {
            num_verts: self.mesh.num_vertices as u32,
            num_tris: self.mesh.num_triangles as u32,
            num_stitches: self.mesh.seam_stitches.len() as u32,
            num_edges: self.mesh.cloth_edges.len() as u32,
            num_bends: self.mesh.bending_pairs.len() as u32,
            num_weld_groups: self.num_weld_groups,
            num_base_stab: self.mesh.base_stabilize_vertices.len() as u32,
            num_chamber_tris: self.num_chamber_tris,
            num_seam_edges: self.mesh.seam_render_edges.len() as u32,
            num_weight_bindings: self.num_weight_bindings,
            max_hash_entries: self.max_hash_entries,
            max_contacts: self.max_contacts,
            dt: dt as f32,
            dt_sq: dt_sq as f32,
            inv_dt_sq: (1.0 / dt_sq) as f32,
            inv_dt_damp: (damping / dt) as f32,
            inv_mass_scale: inv_mass_scale as f32,
            inv_e_warp: (1.0 / (e_warp * dt_sq)) as f32,
            inv_e_weft: (1.0 / (e_weft * dt_sq)) as f32,
            inv_e_warp_comp: (1.0
                / (e_warp * crate::sim::solver::newton_ipc::elements::COMP_RATIO * dt_sq))
                as f32,
            inv_e_weft_comp: (1.0
                / (e_weft * crate::sim::solver::newton_ipc::elements::COMP_RATIO * dt_sq))
                as f32,
            inv_g_bias: (1.0 / (g_bias * dt_sq)) as f32,
            inv_g_lock: (1.0 / (g_lock * dt_sq)) as f32,
            sin_lock: sin_lock as f32,
            seam_alpha: seam_alpha as f32,
            max_seam_gap: max_seam_gap as f32,
            bend_alpha: bend_alpha as f32,
            rayleigh_beta: rayleigh_beta as f32,
            floor_y: self.floor_y as f32,
            d_contact: d_contact as f32,
            contact_cell: contact_cell as f32,
            max_step_disp: max_step_disp as f32,
            max_speed: max_speed as f32,
            weld_tol_sq: (avg_edge * 0.5).powi(2) as f32,
            press_plate_load_n: self.settings.press_plate_load_n as f32,
            plate_mass_eff: 1.5,
            flags,
            color_mode: visual.color_mode,
            highlighted_seam_idx: visual.highlighted_seam_idx,
            contact_friction: self.material.friction_mu() as f32,
            high_strain: self.material.high_strain_pct.max(1.0) as f32,
            cloth_break: self.material.cloth_break_strength_n_per_cm.max(10.0) as f32,
            seam_break: self.material.seam_break_strength_n_per_cm.max(10.0) as f32,
            ext_load_scale: ext_load_scale as f32,
            r_query: r_query as f32,
            alpha_contact: (CONTACT_COMPLIANCE / dt_sq) as f32,
            inv_substeps: (1.0 / (substeps.max(1) as f64)) as f32,
            ogc_flags,
            plate_half_size_m: (self.settings.press_plate_size_cm * 0.005).max(0.0) as f32,
            plate_cx: self.plate_cx as f32,
            plate_cz: self.plate_cz as f32,
            _plate_pad: 0.0,
            p_table,
            ch_colors: self.ch_colors,
            lbvh_qmin: [
                self.cached_aabb.0[0] - 0.5,
                self.cached_aabb.0[1] - 0.5,
                self.cached_aabb.0[2] - 0.5,
                0.0,
            ],
            lbvh_qscale: [
                65535.0 / (self.cached_aabb.1[0] - self.cached_aabb.0[0] + 1.0).max(0.1),
                65535.0 / (self.cached_aabb.1[1] - self.cached_aabb.0[1] + 1.0).max(0.1),
                65535.0 / (self.cached_aabb.1[2] - self.cached_aabb.0[2] + 1.0).max(0.1),
                f32::from_bits(self.e_wg_stride),
            ],
        }
    }

    fn record_step_commands(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        frame_dt: f64,
        substeps: usize,
        iterations: usize,
        visual: RenderVisualParams,
        ov: GpuStepOverrides,
    ) {
        self.record_step_commands_inner(encoder, frame_dt, substeps, iterations, visual, ov, None);
    }

    #[allow(clippy::too_many_arguments)]
    fn record_step_commands_inner(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        frame_dt: f64,
        substeps: usize,
        iterations: usize,
        visual: RenderVisualParams,
        ov: GpuStepOverrides,
        mut profiler: Option<ProfilerSink<'_>>,
    ) {
        let vbd_active = self.use_vbd && self.vbd.is_some();
        let (substeps, iterations) = if vbd_active {
            self.vbd_config.resolve_budget(substeps, iterations)
        } else {
            (substeps.max(1), iterations.max(1))
        };
        let dt = frame_dt / (substeps as f64);

        // Smooth chamber pressure ramp (waits `seam_close_steps` for large open dart seams to zip shut)
        // + prepare GPU-resident per-substep polytropic sealed gas + valve/hose control state
        // (GPU owns evolving air_mass_kg / temp_k / last_vol_m3 across async pipelined frames!).
        let res_pa = self.reservoir.pressure_pa;
        let p_res_abs_pa = (P_ATM_PA + res_pa).max(P_ATM_PA * 0.05);
        let p_cap_pa =
            (self.settings.reservoir_pressure_kpa.clamp(-95.0, 2000.0) * 1000.0).max(350_000.0);
        let mut gas_ctrl_arr = [GasCtrlGpu {
            p_regulated_pa: 0.0,
            init_air_mass_kg: 0.0,
            init_temp_k: T_AIR_K as f32,
            init_last_vol_m3: 0.0,
            orifice_diam_m: 0.002,
            hose_diam_m: 0.004,
            hose_len_m: 1.0,
            p_res_abs_pa: p_res_abs_pa as f32,
            p_cap_pa: p_cap_pa as f32,
            vol_slot: u32::MAX,
            valve_dir: 0,
            flags: 0,
            leak_diam_m: 0.0,
            surface_area_m2: 0.1,
            valve_open_frac: 1.0,
            _gpad: 0.0,
        }; 32];
        let mut has_sealed_chambers = false;
        if self.step_count >= self.seam_close_steps {
            let s_step = self.step_count.saturating_sub(self.seam_close_steps);
            for idx_c in 0..self.chamber_ids_scratch.len() {
                let cid = self.chamber_ids_scratch[idx_c];
                let Some(cslot) = self.chamber_slot(cid) else {
                    continue;
                };
                let vol_m3 = self.last_volume_m3(cid);
                let tgt = self.target_pressures_pa.get(&cid).copied().unwrap_or(0.0);
                let cur_eff = self
                    .effective_pressures_pa
                    .get(&cid)
                    .copied()
                    .unwrap_or(0.0);
                let vol_slot = self
                    .last_volumes
                    .iter()
                    .position(|v| v.chamber_id == cid)
                    .map(|i| i as u32)
                    .unwrap_or(u32::MAX);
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
                    let mut force_init = self.gas_sync_pending[cslot];
                    if !gas.mass_initialized && vol_slot < 32 {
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
                        force_init = true;
                    }
                    if gas.mass_initialized && vol_slot < 32 {
                        let valve_dir = match gas.valve {
                            ValveAction::Inflate => 1,
                            ValveAction::Vent => -1,
                            ValveAction::Closed => 0,
                        };
                        let last_v_start = if gas.last_volume_m3 > 1e-6 {
                            gas.last_volume_m3
                        } else {
                            v_eff
                        };
                        has_sealed_chambers = true;
                        let mut cflags = 1u32; // bit 0: sealed_active / gas physics active
                        if force_init {
                            cflags |= 2u32; // bit 1: force_init_from_cpu
                        }
                        if gas.regulated_flow_limited && !gas.sealed {
                            cflags |= 4u32; // bit 2: proportional flow-limited regulator
                        }
                        self.gas_sync_pending[cslot] = false;
                        gas_ctrl_arr[cslot] = GasCtrlGpu {
                            p_regulated_pa: if (cflags & 4u32) != 0 {
                                tgt as f32
                            } else {
                                cur_eff as f32
                            },
                            init_air_mass_kg: gas.air_mass_kg as f32,
                            init_temp_k: gas.temp_k as f32,
                            init_last_vol_m3: last_v_start as f32,
                            orifice_diam_m: gas.orifice_diam_m as f32,
                            hose_diam_m: gas.hose_diam_m as f32,
                            hose_len_m: gas.hose_len_m as f32,
                            p_res_abs_pa: p_res_abs_pa as f32,
                            p_cap_pa: p_cap_pa as f32,
                            vol_slot,
                            valve_dir,
                            flags: cflags,
                            leak_diam_m: gas.leak_diam_m as f32,
                            surface_area_m2: gas.surface_area_m2 as f32,
                            valve_open_frac: gas.valve_tau_s as f32,
                            _gpad: gas.spool_pos as f32,
                        };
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
                    if vol_slot < 32 {
                        gas.air_mass_kg = air_mass_from_pv(next_p, v_eff);
                        gas.temp_k = T_AIR_K;
                        gas.last_volume_m3 = v_eff;
                        gas.mass_initialized = true;
                    }
                    gas.last_flow_kg_s = 0.0;
                    self.gas_sync_pending[cslot] = false;
                    gas_ctrl_arr[cslot] = GasCtrlGpu {
                        p_regulated_pa: next_p as f32,
                        init_air_mass_kg: gas.air_mass_kg as f32,
                        init_temp_k: T_AIR_K as f32,
                        init_last_vol_m3: v_eff as f32,
                        orifice_diam_m: gas.orifice_diam_m as f32,
                        hose_diam_m: gas.hose_diam_m as f32,
                        hose_len_m: gas.hose_len_m as f32,
                        p_res_abs_pa: p_res_abs_pa as f32,
                        p_cap_pa: p_cap_pa as f32,
                        vol_slot,
                        valve_dir: 0,
                        flags: 0,
                        leak_diam_m: gas.leak_diam_m as f32,
                        surface_area_m2: gas.surface_area_m2 as f32,
                        valve_open_frac: 1.0,
                        _gpad: 0.0,
                    };
                }
            }
        } else {
            for (&cid, &pa) in &self.effective_pressures_pa {
                if let Some(cslot) = self.chamber_slot(cid) {
                    gas_ctrl_arr[cslot].p_regulated_pa = pa as f32;
                }
            }
        }
        self.ctx
            .queue
            .write_buffer(&self.gas_ctrl_buf, 0, bytemuck::cast_slice(&gas_ctrl_arr));

        let uniforms = self.build_uniforms(dt, substeps, iterations, visual, ov);
        self.ctx
            .queue
            .write_buffer(&self.sim_uniform_buf, 0, bytemuck::bytes_of(&uniforms));

        if let Some(ref mut vbd) = self.vbd
            && self.use_vbd
        {
            let mut vu = vbd.base_uniforms;
            let mut vf = 0u32;
            if self.material.is_orthotropic() {
                vf |= 1;
            }
            if self.settings.stabilize_base && !self.mesh.base_stabilize_vertices.is_empty() {
                vf |= 4;
                if self.settings.base_vertical_slider {
                    vf |= 8;
                }
            }
            if !self.mesh.bending_pairs.is_empty() && uniforms.bend_alpha < 1e25 {
                vf |= 2;
            }
            if self.vbd_config.chebyshev_rho > 1e-4 {
                vf |= 4;
            }
            vu.flags = vf;
            vu.sor_omega = self.vbd_config.sor_omega.clamp(1.0, 1.75);
            vu.max_sweep_step =
                ((self.mesh.avg_edge_length_m * 0.5).max(0.005) * ov.disp_scale) as f32;
            vu.e_warp_0 = if uniforms.inv_e_warp > 1e-24 {
                uniforms.inv_dt_sq / uniforms.inv_e_warp
            } else {
                0.0
            };
            vu.e_weft_0 = if uniforms.inv_e_weft > 1e-24 {
                uniforms.inv_dt_sq / uniforms.inv_e_weft
            } else {
                0.0
            };
            vu.e_warp_c0 = if uniforms.inv_e_warp_comp > 1e-24 {
                uniforms.inv_dt_sq / uniforms.inv_e_warp_comp
            } else {
                0.0
            };
            vu.e_weft_c0 = if uniforms.inv_e_weft_comp > 1e-24 {
                uniforms.inv_dt_sq / uniforms.inv_e_weft_comp
            } else {
                0.0
            };
            vu.g_bias_0 = if uniforms.inv_g_bias > 1e-24 {
                uniforms.inv_dt_sq / uniforms.inv_g_bias
            } else {
                0.0
            };
            vu.g_lock_0 = if uniforms.inv_g_lock > 1e-24 {
                uniforms.inv_dt_sq / uniforms.inv_g_lock
            } else {
                0.0
            };
            let b_ref = if uniforms.bend_alpha < 1e25 {
                uniforms.inv_dt_sq / uniforms.bend_alpha
            } else {
                0.0
            };
            vu.b_ref_bits = b_ref.to_bits();
            self.ctx
                .queue
                .write_buffer(&vbd.uniform_buf, 0, bytemuck::bytes_of(&vu));
            vbd.sync_cheb_omegas(&self.ctx.queue, self.vbd_config.chebyshev_rho);
        }

        let n_v = self.mesh.num_vertices as u32;
        let n_t = self.mesh.num_triangles as u32;
        let n_s = self.mesh.seam_stitches.len() as u32;
        let n_e = self.mesh.cloth_edges.len() as u32;
        let n_wg = self.num_weld_groups;
        let n_bs = self.mesh.base_stabilize_vertices.len() as u32;
        let n_se = self.mesh.seam_render_edges.len() as u32;
        let wg_v = n_v.div_ceil(64).max(1);
        let wg_t = n_t.div_ceil(64).max(1);
        let wg_s = n_s.div_ceil(64);
        let wg_e = n_e.div_ceil(64);

        let use_ortho = self.material.is_orthotropic();
        let damp_stride = (substeps / 6).max(1);
        let contact_allowed = self.settings.contact_enabled
            && (!self.settings.settle_before_contact
                || self.step_count >= self.settings.settle_steps);
        let use_ogc = self.ogc_bounds_enabled && contact_allowed && dt <= OGC_MAX_SUBSTEP_DT;
        let avg_edge_c = self.mesh.avg_edge_length_m.max(1e-5);
        let d_contact_c = enforcement_thickness_m(&self.material, avg_edge_c);
        let post_seam_zip_init = contact_allowed
            && ((self.seam_close_steps > 0 && self.step_count == self.seam_close_steps)
                || (self.seam_close_steps == 0
                    && self.init_max_seam_gap > d_contact_c * 2.0
                    && self.step_count == 1));
        if (contact_allowed != self.contact_was_allowed) || post_seam_zip_init {
            encoder.clear_buffer(&self.side_mem_all_buf, 0, Some(self.side_mem_active_bytes));
            encoder.clear_buffer(
                &self.ogc_state_buf,
                0,
                Some((OGC_STATE_HEADER_U32S * 4) as u64),
            );
            encoder.clear_buffer(&self.ogc_mom_buf, 0, None);
            encoder.clear_buffer(&self.ogc_react_buf, 0, None);
        }
        self.contact_was_allowed = contact_allowed;

        let contact_warmup_until = if self.settings.settle_before_contact {
            self.settings.settle_steps + 24
        } else {
            24
        };
        let res_contact_boost = if vbd_active {
            1.0
        } else {
            (0.025 / avg_edge_c).clamp(1.0, 2.0)
        };
        let bt_contact_boost = if ov.seam_gap_scale < 0.99 { 2.0 } else { 1.0 };
        let base_contacts = if vbd_active {
            4.0
        } else if use_ogc {
            6.0
        } else {
            9.0
        };
        let target_contacts =
            (base_contacts * res_contact_boost * bt_contact_boost).round() as usize;
        let min_targets = if vbd_active { 4 } else { 6 };
        let active_contact_stride = if vbd_active {
            substeps.div_ceil(target_contacts.max(min_targets)).max(1)
        } else {
            (substeps / target_contacts.max(min_targets)).max(1)
        };
        let contact_stride = if self.ogc_saturated_last_frame {
            (active_contact_stride / 2).max(1)
        } else if self.had_contacts_last_step || self.step_count < contact_warmup_until {
            active_contact_stride
        } else if vbd_active {
            substeps.div_ceil(min_targets).max(1)
        } else {
            (substeps / min_targets).max(1)
        };
        let has_friction = uniforms.contact_friction > 1e-4;

        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("inflatacad_xpbd_frame"),
                timestamp_writes: None,
            });
            macro_rules! ts_mark {
                ($label:expr, $body:block) => {{
                    let q0 = if let Some((qs, _, next_q)) = profiler.as_mut() {
                        if **next_q + 2 <= 4096 {
                            let id = **next_q;
                            **next_q += 1;
                            pass.write_timestamp(qs, id);
                            Some(id)
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    $body
                    if let (Some(start_id), Some((qs, spans, next_q))) = (q0, profiler.as_mut()) {
                        let end_id = **next_q;
                        **next_q += 1;
                        pass.write_timestamp(qs, end_id);
                        spans.push(($label, start_id, end_id));
                    }
                }};
            }

            // Reset per-frame telemetry accumulators & sync regulated/freshly-initialized gas
            ts_mark!("frame_init", {
                pass.set_pipeline(&self.pipelines.frame_reset_telemetry);
                pass.set_bind_group(0, &self.bg_constraints, &[]);
                pass.dispatch_workgroups(1, 1, 1);

                pass.set_pipeline(&self.pipelines.frame_init_sealed_gas);
                pass.set_bind_group(0, &self.bg_gas, &[]);
                pass.dispatch_workgroups(1, 1, 1);

                pass.set_pipeline(&self.pipelines.clear_vert_contact_force);
                pass.set_bind_group(0, &self.bg_contact_solve, &[]);
                pass.dispatch_workgroups(wg_v, 1, 1);
            });

            let vbd_pressure_stride = if vbd_active {
                self.vbd_config.pressure_stride.max(1)
            } else {
                1
            };
            let vbd_use_cheb =
                vbd_active && self.vbd_config.chebyshev_rho > 1e-4 && iterations >= 2;

            for sub in 0..substeps {
                let is_last_sub = sub + 1 == substeps;

                // 0. GPU-resident per-substep polytropic sealed gas coupling (zero CPU readbacks!)
                if has_sealed_chambers && self.num_chamber_tris > 0 {
                    ts_mark!("gas_substep", {
                        pass.set_pipeline(&self.pipelines.clear_substep_chamber_vols);
                        pass.set_bind_group(0, &self.bg_gas, &[]);
                        pass.dispatch_workgroups(1, 1, 1);

                        pass.set_pipeline(&self.pipelines.reduce_chamber_volumes);
                        pass.set_bind_group(0, &self.bg_telemetry, &[]);
                        pass.dispatch_workgroups(self.num_chamber_tris.div_ceil(64), 1, 1);

                        pass.set_pipeline(&self.pipelines.update_sealed_gas_substep);
                        pass.set_bind_group(0, &self.bg_gas, &[]);
                        pass.dispatch_workgroups(1, 1, 1);
                    });
                }

                // 1. Copy & seam-weld positions for watertight Step-1 pressure (single fused pass)
                if sub == 0 || sub % vbd_pressure_stride == 0 || is_last_sub {
                    ts_mark!("pressure", {
                        if n_wg > 0 {
                            pass.set_pipeline(&self.pipelines.copy_and_weld_pressure_pos);
                            pass.set_bind_group(0, &self.bg_weld, &[]);
                            pass.dispatch_workgroups(n_wg.div_ceil(64), 1, 1);
                        }

                        // 1b. Per-triangle pressure forces
                        if n_t > 0 {
                            pass.set_pipeline(&self.pipelines.compute_pressure_tris);
                            pass.set_bind_group(0, &self.bg_ptri, &[]);
                            pass.dispatch_workgroups(wg_t, 1, 1);
                        }
                    });
                }

                // 1c. Contact candidate detection, OGC bounds & detection-only CSR build via 1-Prim Morton LBVH
                let use_1wg_contact = n_v <= 3000;
                if contact_allowed && n_t > 0 {
                    let scheduled = sub == 0 || sub % contact_stride == 0 || is_last_sub;
                    let wg_sort = wg_v.clamp(1, 128);
                    if scheduled || use_ogc {
                        let t_nodes = lbvh_node_count(n_t as usize) as u32;
                        let e_nodes = lbvh_node_count(n_e as usize) as u32;
                        let prep_wgs = n_v.max(t_nodes + e_nodes).div_ceil(64).max(1);
                        let refit_wgs = (wg_t + wg_e).max(1);
                        let cd_wgs = (n_v.div_ceil(32) + n_e.div_ceil(32)).max(1);
                        if scheduled {
                            pass.set_bind_group(1, &self.bg_dispatch_arg, &[self.slot_flags[0]]);
                            ts_mark!("cd_sched_lbvh_refit", {
                                pass.set_bind_group(0, &self.bg_lbvh_refit, &[]);
                                pass.set_pipeline(&self.pipelines.lbvh_prep_clear);
                                pass.dispatch_workgroups(prep_wgs, 1, 1);

                                pass.set_pipeline(&self.pipelines.lbvh_refit_karras);
                                pass.dispatch_workgroups(refit_wgs, 1, 1);
                            });

                            pass.set_bind_group(0, &self.bg_contact_detect, &[]);
                            ts_mark!("cd_sched_lbvh_query", {
                                pass.set_pipeline(&self.pipelines.contact_detect_all_lbvh);
                                pass.dispatch_workgroups(cd_wgs, 1, 1);
                                if use_ogc {
                                    pass.set_pipeline(&self.pipelines.ogc_compute_asym_bounds);
                                    pass.dispatch_workgroups(wg_sort, 1, 1);
                                }
                            });

                            ts_mark!("cd_sched_csr_build", {
                                pass.set_bind_group(0, &self.bg_csr_build, &[]);
                                if use_1wg_contact {
                                    pass.set_pipeline(&self.pipelines.build_csr_from_cands_wg);
                                    pass.dispatch_workgroups(1, 1, 1);
                                } else {
                                    pass.set_pipeline(&self.pipelines.csr_count_cands);
                                    pass.dispatch_workgroups(wg_sort, 1, 1);

                                    pass.set_pipeline(&self.pipelines.csr_scan_1wg);
                                    pass.dispatch_workgroups(1, 1, 1);

                                    pass.set_pipeline(&self.pipelines.csr_scatter_cands);
                                    pass.dispatch_workgroups(wg_sort, 1, 1);
                                }
                                pass.set_pipeline(&self.pipelines.csr_sort_active_verts);
                                pass.set_bind_group(0, &self.bg_csr_sort, &[]);
                                pass.dispatch_workgroups(wg_sort, 1, 1);
                            });
                        } else {
                            // Zero-indirect OGC conditional redetection (direct dispatches with early-out flag = 1)
                            ts_mark!("cd_ogc_cond", {
                                pass.set_bind_group(0, &self.bg_ogc, &[]);
                                pass.set_pipeline(&self.pipelines.prepare_ogc_redetect_indirect);
                                pass.dispatch_workgroups(1, 1, 1);

                                pass.set_bind_group(
                                    1,
                                    &self.bg_dispatch_arg,
                                    &[self.slot_flags[1]],
                                );
                                pass.set_bind_group(0, &self.bg_lbvh_refit, &[]);
                                pass.set_pipeline(&self.pipelines.lbvh_prep_clear);
                                pass.dispatch_workgroups(prep_wgs, 1, 1);

                                pass.set_pipeline(&self.pipelines.lbvh_refit_karras);
                                pass.dispatch_workgroups(refit_wgs, 1, 1);

                                pass.set_bind_group(0, &self.bg_contact_detect, &[]);
                                pass.set_pipeline(&self.pipelines.contact_detect_all_lbvh);
                                pass.dispatch_workgroups(cd_wgs, 1, 1);
                                pass.set_pipeline(&self.pipelines.ogc_compute_asym_bounds);
                                pass.dispatch_workgroups(wg_sort, 1, 1);

                                pass.set_bind_group(0, &self.bg_csr_build, &[]);
                                if use_1wg_contact {
                                    pass.set_pipeline(&self.pipelines.build_csr_from_cands_wg);
                                    pass.dispatch_workgroups(1, 1, 1);
                                } else {
                                    pass.set_pipeline(&self.pipelines.csr_count_cands);
                                    pass.dispatch_workgroups(wg_sort, 1, 1);

                                    pass.set_pipeline(&self.pipelines.csr_scan_1wg);
                                    pass.dispatch_workgroups(1, 1, 1);

                                    pass.set_pipeline(&self.pipelines.csr_scatter_cands);
                                    pass.dispatch_workgroups(wg_sort, 1, 1);
                                }

                                pass.set_pipeline(&self.pipelines.csr_sort_active_verts);
                                pass.set_bind_group(0, &self.bg_csr_sort, &[]);
                                pass.dispatch_workgroups(wg_sort, 1, 1);
                            });
                        }
                    }
                }

                // 2. Gather forces + gravity + mounted weights & Symplectic Euler predict
                ts_mark!("euler_reset", {
                    if let Some(ref vbd) = self.vbd
                        && vbd_active
                    {
                        let wg_b = (self.mesh.bending_pairs.len() as u32).div_ceil(64);
                        vbd.dispatch_init_substep(&mut pass, wg_v, wg_b);
                    }
                    if !vbd_active {
                        pass.set_pipeline(&self.pipelines.euler_predict);
                        pass.set_bind_group(0, &self.bg_euler, &[]);
                        pass.dispatch_workgroups(wg_v, 1, 1);
                    }

                    if self.settings.press_plate_enabled {
                        pass.set_pipeline(&self.pipelines.plate_predict);
                        pass.set_bind_group(0, &self.bg_constraints, &[]);
                        pass.dispatch_workgroups(1, 1, 1);
                    }
                });

                // Refresh substep contact geometry in-place (direct grid-stride, zero atomics, zero indirect!)
                if contact_allowed && n_t > 0 {
                    let wg_refresh = (n_v / 128).clamp(4, 32);
                    ts_mark!("contact_refresh", {
                        pass.set_pipeline(&self.pipelines.refresh_contacts_substep);
                        pass.set_bind_group(0, &self.bg_contact_refresh, &[]);
                        pass.dispatch_workgroups(wg_refresh, 1, 1);
                    });
                }

                // 3. Symmetric Graph-Colored Gauss-Seidel (XPBD or Pure-GPU VBD) iterations
                for it in 0..iterations {
                    let rev = ((sub + it) & 1) == 1;
                    let is_final_iter = it + 1 == iterations;

                    if let Some(ref vbd) = self.vbd
                        && vbd_active
                    {
                        let track_cheb = vbd_use_cheb && iterations >= 3;
                        vbd.bind_solve_group(&mut pass);
                        if track_cheb {
                            vbd.dispatch_cheb_pre(&mut pass, wg_v);
                        }
                        let use_sor = !is_final_iter && self.vbd_config.sor_omega > 1.001;
                        // Run warp-parallel multi-way hub common-mode BEFORE vbd_single on every sweep
                        // so vbd_single immediately relaxes hub vertices' stitch gaps in parallel!
                        ts_mark!("vbd_hubs", {
                            vbd.dispatch_hubs(&mut pass, use_sor);
                        });
                        ts_mark!("vbd_single", {
                            vbd.dispatch_single_sweep(&mut pass, rev, use_sor);
                        });
                        ts_mark!("vbd_pair", {
                            vbd.dispatch_pair_sweep(&mut pass, rev, use_sor);
                        });
                        if track_cheb {
                            vbd.dispatch_cheb_update(&mut pass, wg_v, it, !is_final_iter);
                        }
                        if is_final_iter {
                            vbd.dispatch_rigid_com_project(&mut pass);
                        }
                        if is_last_sub && is_final_iter {
                            ts_mark!("vbd_tensions", {
                                vbd.dispatch_write_tensions(
                                    &mut pass,
                                    wg_t,
                                    wg_s,
                                    n_t > 0,
                                    n_s > 0,
                                );
                            });
                        }
                    }
                    if !vbd_active {
                        // 3a. Seam stitches (fuses lambda reset on it == 0 + multi-color single-WG fusion!)
                        if !self.stitch_color_plan.steps.is_empty() {
                            ts_mark!("stitches", {
                                pass.set_bind_group(0, &self.bg_stitches, &[]);
                                dispatch_color_plan(
                                    &mut pass,
                                    &self.stitch_color_plan,
                                    &self.pipelines.project_stitches,
                                    &self.pipelines.project_stitches_fused,
                                    &self.bg_dispatch_arg,
                                    rev,
                                    it == 0,
                                );
                            });
                        }

                        // 3b. Woven orthotropic triangles OR isotropic cloth edges
                        ts_mark!("woven_tris", {
                            if use_ortho {
                                if !self.tri_color_plan.steps.is_empty() {
                                    pass.set_bind_group(0, &self.bg_woven, &[]);
                                    dispatch_color_plan(
                                        &mut pass,
                                        &self.tri_color_plan,
                                        &self.pipelines.project_woven_tris,
                                        &self.pipelines.project_woven_tris_fused,
                                        &self.bg_dispatch_arg,
                                        rev,
                                        it == 0,
                                    );
                                }
                            } else if !self.edge_color_plan.steps.is_empty() {
                                pass.set_bind_group(0, &self.bg_edges, &[]);
                                dispatch_color_plan(
                                    &mut pass,
                                    &self.edge_color_plan,
                                    &self.pipelines.project_cloth_edges,
                                    &self.pipelines.project_cloth_edges_fused,
                                    &self.bg_dispatch_arg,
                                    rev,
                                    it == 0,
                                );
                            }
                        });

                        // 3c. Isometric bending resistance (once per substep via 32 KB SMEM kernel, ~35 us!)
                        if it == 0 && !self.bend_color_plan.steps.is_empty() {
                            ts_mark!("bends", {
                                let fused_pipe = self
                                    .smem_pipes
                                    .as_ref()
                                    .map_or(&self.pipelines.project_bending_pairs_fused, |s| {
                                        &s.bends
                                    });
                                pass.set_bind_group(0, &self.bg_bends, &[]);
                                dispatch_color_plan(
                                    &mut pass,
                                    &self.bend_color_plan,
                                    &self.pipelines.project_bending_pairs,
                                    fused_pipe,
                                    &self.bg_dispatch_arg,
                                    false,
                                    false,
                                );
                            });
                        }
                    }

                    // 3c2. XPBD Signorini unilateral contact projection
                    // In VBD mode, run once per substep (final sweep) since contact_proj_2sweeps_wg
                    // already executes 2 Signorini sweeps per dispatch!
                    if contact_allowed && n_t > 0 && (!vbd_active || is_final_iter) {
                        ts_mark!("contact_proj", {
                            if use_1wg_contact {
                                let pipe = self
                                    .smem_pipes
                                    .as_ref()
                                    .map_or(&self.pipelines.contact_proj_2sweeps_wg, |s| {
                                        &s.contact_proj
                                    });
                                pass.set_pipeline(pipe);
                                pass.set_bind_group(0, &self.bg_contact_solve, &[]);
                                pass.dispatch_workgroups(1, 1, 1);
                            } else {
                                let wg_c_scan = wg_v.clamp(16, 128);
                                for sweep in 0..2u32 {
                                    pass.set_bind_group(0, &self.bg_contact_solve, &[]);
                                    pass.set_pipeline(&self.pipelines.contact_eval_active);
                                    pass.dispatch_workgroups(wg_c_scan, 1, 1);

                                    pass.set_bind_group(0, &self.bg_contact_gather, &[]);
                                    pass.set_pipeline(&self.pipelines.contact_eval_vert_deg);
                                    pass.set_bind_group(
                                        1,
                                        &self.bg_dispatch_arg,
                                        &[self.slot_flags[0]],
                                    );
                                    pass.dispatch_workgroups(wg_c_scan, 1, 1);

                                    pass.set_bind_group(0, &self.bg_contact_solve, &[]);
                                    pass.set_pipeline(&self.pipelines.contact_eval_dl);
                                    pass.set_bind_group(
                                        1,
                                        &self.bg_dispatch_arg,
                                        &[self.slot_flags[usize::from(sweep == 1)]],
                                    );
                                    pass.dispatch_workgroups(wg_c_scan, 1, 1);

                                    pass.set_bind_group(0, &self.bg_contact_gather, &[]);
                                    pass.set_pipeline(&self.pipelines.contact_gather_pos);
                                    pass.dispatch_workgroups(wg_c_scan, 1, 1);
                                }
                            }
                        });
                    }

                    // 3d-3f. Stabilize base, floor, plate, ogc clamp
                    // Keep OGC clamp active on every sweep (~7 us) so intermediate sweeps never breach safe spheres,
                    // while stabilize_base runs ONLY once per substep (final sweep, AFTER vbd_write_tensions) so
                    // it never pulls one side of a base seam apart mid-sweep!
                    {
                        ts_mark!("floor_plate_ogc", {
                            if self.settings.stabilize_base
                                && n_bs > 0
                                && (!vbd_active || is_final_iter)
                            {
                                if self.settings.base_vertical_slider {
                                    pass.set_pipeline(&self.pipelines.stabilize_base_slider);
                                    pass.set_bind_group(0, &self.bg_constraints, &[]);
                                    pass.dispatch_workgroups(1, 1, 1);
                                } else {
                                    pass.set_pipeline(&self.pipelines.stabilize_base);
                                    pass.set_bind_group(0, &self.bg_constraints, &[]);
                                    pass.dispatch_workgroups(n_bs.div_ceil(64), 1, 1);
                                }
                            }

                            let do_ogc_iter = use_ogc && (!vbd_active || is_final_iter);
                            if !self.settings.press_plate_enabled {
                                if self.settings.floor_enabled || do_ogc_iter {
                                    let f_flag = (usize::from(self.settings.floor_enabled) << 1)
                                        | (usize::from(do_ogc_iter) << 2)
                                        | (usize::from(do_ogc_iter) << 3);
                                    pass.set_pipeline(&self.pipelines.project_floor_and_ogc_clamp);
                                    pass.set_bind_group(0, &self.bg_ogc_post, &[]);
                                    pass.set_bind_group(
                                        1,
                                        &self.bg_dispatch_arg,
                                        &[self.slot_flags[f_flag]],
                                    );
                                    pass.dispatch_workgroups(wg_v, 1, 1);
                                }
                            } else {
                                // 3e. Floor plane (accumulates total substep penetration in ogc_mom.w;
                                //     once-per-substep per-vertex Coulomb friction runs in ogc_post_fric_and_update_vel)
                                if self.settings.floor_enabled {
                                    pass.set_pipeline(&self.pipelines.project_floor_and_ogc_clamp);
                                    pass.set_bind_group(0, &self.bg_ogc_post, &[]);
                                    pass.set_bind_group(
                                        1,
                                        &self.bg_dispatch_arg,
                                        &[self.slot_flags[2]],
                                    );
                                    pass.dispatch_workgroups(wg_v, 1, 1);
                                }

                                // 3f. Coupled rigid-body weighted press plate (Coulomb friction once per substep: it == 0)
                                let imp_flag = self.slot_flags[usize::from(is_last_sub)];
                                let clamp_flag = self.slot_flags[usize::from(
                                    is_last_sub && (it + 1 == iterations),
                                ) | (usize::from(it == 0) << 1)];
                                pass.set_bind_group(0, &self.bg_constraints, &[]);
                                pass.set_pipeline(&self.pipelines.plate_clear_iter);
                                pass.dispatch_workgroups(1, 1, 1);
                                pass.set_pipeline(&self.pipelines.plate_accum);
                                pass.dispatch_workgroups(wg_v, 1, 1);
                                pass.set_pipeline(&self.pipelines.plate_resolve);
                                pass.set_bind_group(1, &self.bg_dispatch_arg, &[imp_flag]);
                                pass.dispatch_workgroups(1, 1, 1);
                                pass.set_pipeline(&self.pipelines.plate_clamp_verts);
                                pass.set_bind_group(1, &self.bg_dispatch_arg, &[clamp_flag]);
                                pass.dispatch_workgroups(wg_v, 1, 1);

                                if do_ogc_iter {
                                    pass.set_pipeline(&self.pipelines.clamp_ogc_pos);
                                    pass.set_bind_group(0, &self.bg_ogc, &[]);
                                    pass.set_bind_group(
                                        1,
                                        &self.bg_dispatch_arg,
                                        &[self.slot_flags[1]],
                                    );
                                    pass.dispatch_workgroups(wg_v, 1, 1);
                                }
                            }
                        });
                    }
                }

                // 3g. Once-per-substep Coulomb tangential friction & contact force accumulation
                if contact_allowed && n_t > 0 {
                    ts_mark!("contact_fric_sat", {
                        if use_1wg_contact {
                            let pipe = self
                                .smem_pipes
                                .as_ref()
                                .map_or(&self.pipelines.contact_fric_force_wg, |s| &s.contact_fric);
                            pass.set_pipeline(pipe);
                            pass.set_bind_group(0, &self.bg_contact_solve, &[]);
                            pass.set_bind_group(
                                1,
                                &self.bg_dispatch_arg,
                                &[self.slot_flags[usize::from(has_friction)]],
                            );
                            pass.dispatch_workgroups(1, 1, 1);
                        } else {
                            let wg_c_scan = wg_v.clamp(16, 128);
                            pass.set_bind_group(0, &self.bg_contact_gather, &[]);
                            pass.set_pipeline(&self.pipelines.contact_eval_vert_deg);
                            pass.set_bind_group(1, &self.bg_dispatch_arg, &[self.slot_flags[1]]);
                            pass.dispatch_workgroups(wg_c_scan, 1, 1);

                            pass.set_bind_group(0, &self.bg_contact_solve, &[]);
                            pass.set_pipeline(&self.pipelines.contact_friction_eval);
                            pass.dispatch_workgroups(wg_c_scan, 1, 1);

                            pass.set_bind_group(0, &self.bg_contact_gather, &[]);
                            pass.set_pipeline(&self.pipelines.contact_gather_fric_and_force);
                            pass.set_bind_group(
                                1,
                                &self.bg_dispatch_arg,
                                &[self.slot_flags[usize::from(has_friction)]],
                            );
                            pass.dispatch_workgroups(wg_c_scan, 1, 1);
                        }
                    });
                }

                // 4. Fused post-friction OGC clamp + saturation + velocity update + argmin-partner momentum reaction + contact damping
                ts_mark!("vel_and_damp", {
                    let post_flags =
                        usize::from(use_ogc && contact_allowed && n_t > 0 && has_friction)
                            | (usize::from(use_ogc) << 1);
                    pass.set_pipeline(&self.pipelines.ogc_post_fric_and_update_vel);
                    pass.set_bind_group(0, &self.bg_ogc_post, &[]);
                    pass.set_bind_group(1, &self.bg_dispatch_arg, &[self.slot_flags[post_flags]]);
                    pass.dispatch_workgroups(wg_v, 1, 1);

                    if use_ogc && n_t > 0 && self.step_count >= self.seam_close_steps {
                        pass.set_bind_group(0, &self.bg_ogc_react, &[]);
                        pass.set_pipeline(&self.pipelines.ogc_react_distribute);
                        pass.dispatch_workgroups(wg_v, 1, 1);
                        pass.set_pipeline(&self.pipelines.ogc_react_apply);
                        pass.dispatch_workgroups(wg_v, 1, 1);
                        pass.set_pipeline(&self.pipelines.ogc_react_clear_flag);
                        pass.dispatch_workgroups(1, 1, 1);
                    }

                    // 4a. Galilean-invariant pairwise contact damping + last-substep telemetry (reuses vcf.w!)
                    if contact_allowed && n_t > 0 {
                        if use_1wg_contact {
                            let pipe = self
                                .smem_pipes
                                .as_ref()
                                .map_or(&self.pipelines.contact_damp_vel_wg, |s| &s.contact_damp);
                            pass.set_pipeline(pipe);
                            pass.set_bind_group(0, &self.bg_contact_solve, &[]);
                            pass.set_bind_group(
                                1,
                                &self.bg_dispatch_arg,
                                &[self.slot_flags[usize::from(is_last_sub)]],
                            );
                            pass.dispatch_workgroups(1, 1, 1);
                        } else {
                            let wg_c_scan = wg_v.clamp(16, 128);
                            pass.set_bind_group(0, &self.bg_contact_solve, &[]);
                            pass.set_pipeline(&self.pipelines.contact_damp_vel_eval);
                            pass.set_bind_group(
                                1,
                                &self.bg_dispatch_arg,
                                &[self.slot_flags[usize::from(is_last_sub)]],
                            );
                            pass.dispatch_workgroups(wg_c_scan, 1, 1);
                            pass.set_bind_group(0, &self.bg_contact_gather, &[]);
                            pass.set_pipeline(&self.pipelines.contact_gather_vel);
                            pass.dispatch_workgroups(wg_c_scan, 1, 1);
                        }
                    }

                    // 4b. Rayleigh edge damping (strided ~6/frame; VBD integrates strain-rate Rayleigh implicitly!)
                    if !vbd_active
                        && (sub % damp_stride == 0 || is_last_sub)
                        && !self.edge_color_plan.steps.is_empty()
                    {
                        pass.set_bind_group(0, &self.bg_edges, &[]);
                        dispatch_color_plan(
                            &mut pass,
                            &self.edge_color_plan,
                            &self.pipelines.apply_rayleigh_damping,
                            &self.pipelines.apply_rayleigh_damping_fused,
                            &self.bg_dispatch_arg,
                            false,
                            false,
                        );
                    }
                });
            }

            // 5. Post-frame tension readouts, normals, zero-copy VBOs & telemetry reductions
            ts_mark!("post_frame_render_tel", {
                pass.set_pipeline(&self.pipelines.finalize_plate_metrics);
                pass.set_bind_group(0, &self.bg_constraints, &[]);
                pass.dispatch_workgroups(1, 1, 1);

                if n_s > 0 {
                    let has_multiway = self
                        .mesh
                        .seam_stitches
                        .iter()
                        .any(|st| st.stiffness_scale < 0.99);
                    pass.set_bind_group(0, &self.bg_stitches, &[]);
                    let wg_df = self.delta_fixed_slots.div_ceil(64).max(1);
                    if has_multiway {
                        pass.set_pipeline(&self.pipelines.clear_seam_force_accum);
                        pass.dispatch_workgroups(wg_df, 1, 1);
                        pass.set_pipeline(&self.pipelines.accum_multiway_seam_forces);
                        pass.dispatch_workgroups(wg_s, 1, 1);
                    }
                    pass.set_pipeline(&self.pipelines.update_stitch_tensions);
                    pass.dispatch_workgroups(wg_s, 1, 1);
                }
                if !use_ortho && n_e > 0 {
                    pass.set_pipeline(&self.pipelines.update_edge_tensions);
                    pass.set_bind_group(0, &self.bg_edges, &[]);
                    pass.dispatch_workgroups(wg_e, 1, 1);
                }

                // Final normals
                if n_t > 0 {
                    pass.set_pipeline(&self.pipelines.compute_tri_normals);
                    pass.set_bind_group(0, &self.bg_normals_tris, &[]);
                    pass.dispatch_workgroups(wg_t, 1, 1);
                }
                pass.set_pipeline(&self.pipelines.compute_vert_normals);
                pass.set_bind_group(0, &self.bg_normals_verts, &[]);
                pass.dispatch_workgroups(wg_v, 1, 1);

                // Strain, principal membrane tension, & per-vertex contact force/pressure
                if n_t > 0 {
                    pass.set_pipeline(&self.pipelines.eval_tri_strain_tension);
                    pass.set_bind_group(0, &self.bg_woven, &[]);
                    pass.dispatch_workgroups(wg_t, 1, 1);
                }
                pass.set_pipeline(&self.pipelines.gather_vert_strain_tension);
                pass.set_bind_group(0, &self.bg_gather_strain, &[]);
                pass.dispatch_workgroups(wg_v, 1, 1);

                pass.set_pipeline(&self.pipelines.finalize_vert_contact_force);
                pass.set_bind_group(0, &self.bg_contact_solve, &[]);
                pass.dispatch_workgroups(wg_v, 1, 1);

                pass.set_pipeline(&self.pipelines.smooth_cloth_failure_metric);
                pass.set_bind_group(0, &self.bg_failure_avg, &[]);
                pass.dispatch_workgroups(wg_v, 1, 1);

                pass.set_pipeline(&self.pipelines.build_render_verts);
                pass.set_bind_group(0, &self.bg_build_render, &[]);
                pass.dispatch_workgroups(wg_v, 1, 1);

                // Telemetry reductions (volumes, seam max tension, mounted weights)
                if has_sealed_chambers && self.num_chamber_tris > 0 {
                    // Clear last substep's volume accumulators before final post-frame reduction
                    pass.set_pipeline(&self.pipelines.clear_substep_chamber_vols);
                    pass.set_bind_group(0, &self.bg_gas, &[]);
                    pass.dispatch_workgroups(1, 1, 1);
                }
                pass.set_bind_group(0, &self.bg_telemetry, &[]);
                if self.num_chamber_tris > 0 {
                    pass.set_pipeline(&self.pipelines.reduce_chamber_volumes);
                    pass.dispatch_workgroups(self.num_chamber_tris.div_ceil(64), 1, 1);
                }
                if n_s > 0 {
                    pass.set_pipeline(&self.pipelines.smooth_seam_failure_metric);
                    pass.set_bind_group(0, &self.bg_failure_avg, &[]);
                    pass.dispatch_workgroups(wg_s, 1, 1);
                    pass.set_bind_group(0, &self.bg_telemetry, &[]);
                }
                if self.num_weight_bindings > 0 {
                    pass.set_pipeline(&self.pipelines.reduce_weight_centroids);
                    pass.dispatch_workgroups(self.num_weight_bindings.div_ceil(64), 1, 1);
                }

                // Zero-copy seam & highlight line VBOs
                if n_se > 0 {
                    pass.set_pipeline(&self.pipelines.build_seam_lines);
                    pass.set_bind_group(0, &self.bg_seam_lines, &[]);
                    pass.dispatch_workgroups(n_se.div_ceil(64), 1, 1);
                }
            });

            // Post-frame non-adjacent edge-triangle intersection count via tight triangle LBVH
            if n_t > 0 && n_e > 0 {
                let t_nodes = lbvh_node_count(n_t as usize) as u32;
                ts_mark!("post_frame_isect", {
                    pass.set_bind_group(0, &self.bg_lbvh_refit, &[]);
                    pass.set_bind_group(1, &self.bg_dispatch_arg, &[self.slot_flags[2]]);
                    pass.set_pipeline(&self.pipelines.lbvh_prep_clear);
                    pass.dispatch_workgroups(t_nodes.div_ceil(64).max(1), 1, 1);

                    pass.set_pipeline(&self.pipelines.lbvh_refit_karras);
                    pass.dispatch_workgroups(wg_t, 1, 1);

                    pass.set_pipeline(&self.pipelines.clear_isect_flags);
                    pass.set_bind_group(0, &self.bg_isect, &[]);
                    pass.dispatch_workgroups(wg_v, 1, 1);

                    pass.set_pipeline(&self.pipelines.detect_mesh_intersections);
                    pass.dispatch_workgroups(wg_e, 1, 1);
                });
            }
        }

        self.step_count += 1;
        self.sim_time_s += frame_dt;
    }

    /// Refresh zero-copy render VBOs & seam lines without advancing physics (e.g. while paused).
    pub fn refresh_render_buffers(&mut self, visual: RenderVisualParams) {
        let uniforms = self.build_uniforms(
            1.0 / (60.0 * 18.0),
            18,
            1,
            visual,
            GpuStepOverrides::default(),
        );
        self.ctx
            .queue
            .write_buffer(&self.sim_uniform_buf, 0, bytemuck::bytes_of(&uniforms));

        let n_v = self.mesh.num_vertices as u32;
        let n_t = self.mesh.num_triangles as u32;
        let n_se = self.mesh.seam_render_edges.len() as u32;
        let wg_v = n_v.div_ceil(64).max(1);
        let wg_t = n_t.div_ceil(64).max(1);

        let mut encoder = self
            .ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("inflatacad_refresh_render"),
            });
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("refresh_render_pass"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipelines.frame_reset_telemetry);
            pass.set_bind_group(0, &self.bg_constraints, &[]);
            pass.dispatch_workgroups(1, 1, 1);

            if n_t > 0 {
                pass.set_pipeline(&self.pipelines.compute_tri_normals);
                pass.set_bind_group(0, &self.bg_normals_tris, &[]);
                pass.dispatch_workgroups(wg_t, 1, 1);
            }
            pass.set_pipeline(&self.pipelines.compute_vert_normals);
            pass.set_bind_group(0, &self.bg_normals_verts, &[]);
            pass.dispatch_workgroups(wg_v, 1, 1);

            pass.set_pipeline(&self.pipelines.gather_vert_strain_tension);
            pass.set_bind_group(0, &self.bg_gather_strain, &[]);
            pass.dispatch_workgroups(wg_v, 1, 1);

            pass.set_pipeline(&self.pipelines.build_render_verts);
            pass.set_bind_group(0, &self.bg_build_render, &[]);
            pass.dispatch_workgroups(wg_v, 1, 1);

            if n_se > 0 {
                pass.set_pipeline(&self.pipelines.build_seam_lines);
                pass.set_bind_group(0, &self.bg_seam_lines, &[]);
                pass.dispatch_workgroups(n_se.div_ceil(64), 1, 1);
            }
        }
        self.ctx.queue.submit(Some(encoder.finish()));
    }

    fn harvest_readback_slot(&mut self, slot_idx: usize) -> bool {
        let slot = &mut self.readback_slots[slot_idx];
        if !slot.in_flight
            || !slot.f32_ready.load(Ordering::Acquire)
            || !slot.atomic_ready.load(Ordering::Acquire)
        {
            return false;
        }
        let f32_vals: [f32; STATE_F32_COUNT] = {
            let view = slot.buf_f32.slice(..).get_mapped_range().unwrap();
            let slice: &[f32] = bytemuck::cast_slice(&view);
            let mut arr = [0.0_f32; STATE_F32_COUNT];
            arr.copy_from_slice(slice);
            arr
        };
        let atomic_vals: [i32; STATE_ATOMIC_COUNT] = {
            let view = slot.buf_atomic.slice(..).get_mapped_range().unwrap();
            let slice: &[i32] = bytemuck::cast_slice(&view);
            let mut arr = [0_i32; STATE_ATOMIC_COUNT];
            arr.copy_from_slice(slice);
            arr
        };
        slot.buf_f32.unmap();
        slot.buf_atomic.unmap();
        slot.f32_ready.store(false, Ordering::Release);
        slot.atomic_ready.store(false, Ordering::Release);
        slot.in_flight = false;
        let slot_gen = slot.generation;
        let slot_seq = slot.frame_seq;
        let slot_dt = slot.frame_dt;
        let slot_sub = slot.frame_substeps;

        if slot_gen != self.readback_generation || slot_seq <= self.last_harvested_seq {
            return false;
        }
        self.last_harvested_seq = slot_seq;

        self.apply_telemetry_snapshot(&f32_vals, &atomic_vals, slot_dt, slot_sub);
        true
    }

    /// Harvest all completed readback slots strictly in ascending `frame_seq` order
    /// (oldest first, newest last) so an older completed frame can never overwrite newer telemetry.
    fn harvest_ready_slots_in_order(&mut self) -> bool {
        let s0 = self.readback_slots[0].frame_seq;
        let s1 = self.readback_slots[1].frame_seq;
        let (first, second) = if s0 <= s1 { (0, 1) } else { (1, 0) };
        let h0 = self.harvest_readback_slot(first);
        let h1 = self.harvest_readback_slot(second);
        h0 || h1
    }

    fn apply_telemetry_snapshot(
        &mut self,
        f32_vals: &[f32; STATE_F32_COUNT],
        atomic_vals: &[i32; STATE_ATOMIC_COUNT],
        frame_dt: f64,
        frame_substeps: usize,
    ) {
        self.press_plate_y = f32_vals[0] as f64;
        self.last_plate_force_n = f32_vals[3] as f64;
        self.last_plate_contact_area_m2 = f32_vals[4] as f64;

        let contact_cnt = atomic_vals[4].max(0) as usize;
        self.last_contact_count = contact_cnt;
        self.had_contacts_last_step = contact_cnt > 0;
        self.last_intersection_count = atomic_vals[120].max(0) as usize;
        self.last_non_finite = atomic_vals[127] != 0;

        self.last_max_strain = f32::from_bits(atomic_vals[5] as u32) as f64;
        self.last_max_cloth_tension = f32::from_bits(atomic_vals[6] as u32) as f64;
        self.last_max_cloth_util = f32::from_bits(atomic_vals[128] as u32) as f64;
        self.last_max_seam_tension = f32::from_bits(atomic_vals[7] as u32) as f64;
        self.last_peak_cloth_tension = f32::from_bits(atomic_vals[129] as u32) as f64;
        self.last_peak_seam_tension = f32::from_bits(atomic_vals[130] as u32) as f64;
        self.last_peak_cloth_util = f32::from_bits(atomic_vals[131] as u32) as f64;
        self.last_max_seam_util = f32::from_bits(atomic_vals[139] as u32) as f64;
        self.last_peak_seam_util = f32::from_bits(atomic_vals[140] as u32) as f64;
        self.last_total_contact_force_n =
            (atomic_vals[132].max(0) as f64) / (1000.0 * (frame_substeps.max(1) as f64));
        self.last_max_contact_pressure_kpa = f32::from_bits(atomic_vals[133].max(0) as u32) as f64;
        self.last_max_penetration_mm = f32::from_bits(atomic_vals[134].max(0) as u32) as f64;
        self.last_step_disp_clamped = atomic_vals[135] != 0;
        self.last_step_speed_clamped = atomic_vals[136] != 0;
        let redets = atomic_vals[138].max(0) as usize;
        self.ogc_redetect_count += redets;
        self.ogc_saturated_last_frame = redets > 0;

        if atomic_vals[121] <= atomic_vals[124]
            && atomic_vals[122] <= atomic_vals[125]
            && atomic_vals[123] <= atomic_vals[126]
        {
            self.cached_aabb = (
                [
                    atomic_vals[121] as f32 * 1e-3,
                    atomic_vals[122] as f32 * 1e-3,
                    atomic_vals[123] as f32 * 1e-3,
                ],
                [
                    atomic_vals[124] as f32 * 1e-3,
                    atomic_vals[125] as f32 * 1e-3,
                    atomic_vals[126] as f32 * 1e-3,
                ],
            );
        }

        let mut total_res_draw_kg = 0.0_f64;
        for (slot, vol) in self.last_volumes.iter_mut().enumerate() {
            if slot < 32 {
                vol.volume_liters = (atomic_vals[8 + slot] as f64 / VOL_FIXED_SCALE).abs();
                if let Some(g) = self.chamber_gas.get_mut(&vol.chamber_id) {
                    if (g.sealed || g.valve != ValveAction::Closed || g.regulated_flow_limited)
                        && g.mass_initialized
                    {
                        let t_gpu = f32_vals[40 + slot] as f64;
                        let p_gpu = f32_vals[8 + slot] as f64;
                        let m_gpu = f32_vals[72 + slot] as f64;
                        let dm_frame_gpu = f32_vals[104 + slot] as f64;
                        if t_gpu > 50.0 && p_gpu.is_finite() {
                            g.temp_k = t_gpu;
                            if m_gpu > 1e-9 && m_gpu.is_finite() {
                                g.air_mass_kg = m_gpu;
                            }
                            if dm_frame_gpu.is_finite() && frame_dt > 1e-9 {
                                g.last_flow_kg_s = dm_frame_gpu / frame_dt;
                                if g.valve == ValveAction::Inflate
                                    || (g.regulated_flow_limited
                                        && !g.sealed
                                        && g.valve == ValveAction::Closed
                                        && dm_frame_gpu > 0.0)
                                {
                                    total_res_draw_kg += dm_frame_gpu;
                                }
                            }
                            g.last_volume_m3 = (vol.volume_liters * 1e-3).max(1e-6);
                            self.effective_pressures_pa.insert(vol.chamber_id, p_gpu);
                            if g.sealed || g.valve != ValveAction::Closed {
                                self.target_pressures_pa.insert(vol.chamber_id, p_gpu);
                            }
                        }
                    }
                    vol.air_mass_g = g.air_mass_kg * 1000.0;
                    vol.flow_rate_g_per_s = g.last_flow_kg_s * 1000.0;
                    vol.sealed = g.sealed;
                }
                vol.pressure_kpa = self
                    .effective_pressures_pa
                    .get(&vol.chamber_id)
                    .copied()
                    .unwrap_or(0.0)
                    * 1e-3;
            }
        }
        self.reservoir.step(total_res_draw_kg, frame_dt);

        // Bend angle from GPU-reduced upper/lower top/bot centroids
        let extract_axis = |top_base: usize, bot_base: usize| -> [f64; 3] {
            let tc = atomic_vals[top_base + 3];
            let bc = atomic_vals[bot_base + 3];
            if tc <= 0 || bc <= 0 {
                return [0.0, 1.0, 0.0];
            }
            let it = 1.0 / (tc as f64 * AXIS_FIXED_SCALE);
            let ib = 1.0 / (bc as f64 * AXIS_FIXED_SCALE);
            let dx = atomic_vals[top_base] as f64 * it - atomic_vals[bot_base] as f64 * ib;
            let dy = atomic_vals[top_base + 1] as f64 * it - atomic_vals[bot_base + 1] as f64 * ib;
            let dz = atomic_vals[top_base + 2] as f64 * it - atomic_vals[bot_base + 2] as f64 * ib;
            let l = (dx * dx + dy * dy + dz * dz).sqrt();
            if l > 1e-9 {
                [dx / l, dy / l, dz / l]
            } else {
                [0.0, 1.0, 0.0]
            }
        };
        let cur_u = extract_axis(40, 44);
        let cur_l = extract_axis(48, 52);
        let dot_cur =
            (cur_u[0] * cur_l[0] + cur_u[1] * cur_l[1] + cur_u[2] * cur_l[2]).clamp(-1.0, 1.0);
        let dot_init = (self.init_upper_axis[0] * self.init_lower_axis[0]
            + self.init_upper_axis[1] * self.init_lower_axis[1]
            + self.init_upper_axis[2] * self.init_lower_axis[2])
            .clamp(-1.0, 1.0);
        self.last_bend_angle_deg =
            (dot_cur.acos().to_degrees() - dot_init.acos().to_degrees()).abs();

        // Mounted weight live 3D centroids
        self.last_weight_centroids
            .resize(self.bound_weights.len(), [0.0; 3]);
        for (slot, c) in self.last_weight_centroids.iter_mut().enumerate() {
            if slot < 16 {
                let b = 56 + slot * 4;
                *c = [
                    atomic_vals[b] as f64 / WEIGHT_FIXED_SCALE,
                    atomic_vals[b + 1] as f64 / WEIGHT_FIXED_SCALE,
                    atomic_vals[b + 2] as f64 / WEIGHT_FIXED_SCALE,
                ];
            }
        }
    }

    /// Non-blocking GPU simulation step for interactive 60-240 FPS rendering.
    /// Submits one single Vulkan command buffer (physics + zero-copy VBOs + telemetry copy)
    /// and harvests the previous frame's 512-byte telemetry without stalling the GPU pipeline.
    pub fn step_async(
        &mut self,
        frame_dt: f64,
        substeps: usize,
        iterations: usize,
        visual: RenderVisualParams,
    ) {
        let t0 = Instant::now();
        self.last_step_backtracked = false;
        // During critical startup frames, active backtrack escalation, or when both async
        // readback slots are already in flight (heavy high-res mesh), wait for telemetry
        // before advancing so GPU work never piles up unverified ahead of backtracking.
        let both_slots_busy = self.readback_slots[0].in_flight && self.readback_slots[1].in_flight;
        if both_slots_busy
            || (self.adaptive_backtracking_enabled
                && self.ckpt_pending_verify
                && (self.step_count < 24 || self.consecutive_backtracks > 0))
        {
            let _ = self.ctx.device.poll(wgpu::PollType::wait_indefinitely());
        } else {
            let _ = self.ctx.device.poll(wgpu::PollType::Poll);
        }

        // Harvest any completed async telemetry readback in ascending frame_seq order
        let prev = self.readback_cursor ^ 1;
        let cur = self.readback_cursor;
        let harvested = self.harvest_ready_slots_in_order();

        let (base_substeps, mut sub_eff, mut ov, in_cooldown) =
            self.compute_base_overrides(substeps);
        let mut iter_eff = iterations.max(1);

        self.maybe_untangle_on_contact_init();
        let mut encoder = self
            .ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("inflatacad_gpu_step"),
            });

        // GPU Option B: if freshly harvested telemetry shows a sudden instability/collapse,
        // roll back to the verified-clean on-device VRAM checkpoint and escalate retries.
        // Never overwrite the clean VRAM checkpoint while a previous frame's telemetry is still unverified!
        let severe_only =
            in_cooldown && self.recovery_cooldown_steps > 3 && self.consecutive_backtracks == 0;
        let instability = self.adaptive_backtracking_enabled
            && harvested
            && self.ckpt_valid
            && self.is_gpu_instability_detected(severe_only);

        if instability && self.consecutive_backtracks < 3 {
            self.record_restore_vram_checkpoint(&mut encoder);
            self.readback_generation = self.readback_generation.wrapping_add(1);
            self.consecutive_backtracks += 1;
            let (r_sub, r_iter, r_ov) =
                Self::retry_tier_config(base_substeps, iterations, ov, self.consecutive_backtracks);
            sub_eff = r_sub;
            iter_eff = r_iter;
            ov = r_ov;
            self.backtrack_count += 1;
            self.last_step_backtracked = true;
            self.recovery_cooldown_steps = 6;
            self.ckpt_pending_verify = true;
        } else if self.adaptive_backtracking_enabled
            && (!self.ckpt_valid || harvested || !self.ckpt_pending_verify)
        {
            if harvested {
                self.consecutive_backtracks = 0;
            }
            self.record_save_vram_checkpoint(&mut encoder);
            self.ckpt_pending_verify = true;
        }

        self.record_step_commands(&mut encoder, frame_dt, sub_eff, iter_eff, visual, ov);

        let copy_slot = if !self.readback_slots[cur].in_flight {
            Some(cur)
        } else if !self.readback_slots[prev].in_flight {
            Some(prev)
        } else {
            None
        };

        if let Some(si) = copy_slot {
            encoder.copy_buffer_to_buffer(
                &self.state_f32_buf,
                0,
                &self.readback_slots[si].buf_f32,
                0,
                (STATE_F32_COUNT * 4) as u64,
            );
            encoder.copy_buffer_to_buffer(
                &self.state_atomic_buf,
                0,
                &self.readback_slots[si].buf_atomic,
                0,
                (STATE_ATOMIC_COUNT * 4) as u64,
            );
        }

        self.ctx.queue.submit(Some(encoder.finish()));

        if let Some(si) = copy_slot {
            let rb_gen = self.readback_generation;
            let rb_seq = self.next_readback_seq;
            self.next_readback_seq = self.next_readback_seq.wrapping_add(1);
            let slot = &mut self.readback_slots[si];
            slot.in_flight = true;
            slot.generation = rb_gen;
            slot.frame_seq = rb_seq;
            slot.frame_dt = frame_dt;
            slot.frame_substeps = sub_eff;
            let f_flag = Arc::clone(&slot.f32_ready);
            slot.buf_f32
                .slice(..)
                .map_async(wgpu::MapMode::Read, move |res| {
                    if res.is_ok() {
                        f_flag.store(true, Ordering::Release);
                    }
                });
            let a_flag = Arc::clone(&slot.atomic_ready);
            slot.buf_atomic
                .slice(..)
                .map_async(wgpu::MapMode::Read, move |res| {
                    if res.is_ok() {
                        a_flag.store(true, Ordering::Release);
                    }
                });
            self.readback_cursor = si ^ 1;
        }

        let dt_ms = t0.elapsed().as_secs_f64() * 1000.0;
        self.last_step_ms = if self.step_count <= 1 {
            dt_ms
        } else {
            self.last_step_ms * 0.8 + dt_ms * 0.2
        };
    }

    /// Synchronous GPU simulation step (waits for GPU completion + telemetry readback).
    /// Ideal for deterministic tests, benchmarks, and single-step UI debugging.
    pub fn step_sync(
        &mut self,
        frame_dt: f64,
        substeps: usize,
        iterations: usize,
        visual: RenderVisualParams,
    ) {
        let t0 = Instant::now();
        self.last_step_backtracked = false;
        // Drain any pending async slots completely in ascending frame_seq order
        for si in 0..2 {
            while self.readback_slots[si].in_flight
                && (!self.readback_slots[si].f32_ready.load(Ordering::Acquire)
                    || !self.readback_slots[si].atomic_ready.load(Ordering::Acquire))
            {
                let _ = self.ctx.device.poll(wgpu::PollType::wait_indefinitely());
            }
        }
        let _ = self.harvest_ready_slots_in_order();
        self.ckpt_pending_verify = false;
        self.consecutive_backtracks = 0;

        let (base_substeps, sub_eff, ov, in_cooldown) = self.compute_base_overrides(substeps);
        let submit_and_harvest = |solver: &mut Self,
                                  save_ckpt: bool,
                                  restore_ckpt: bool,
                                  s_sub: usize,
                                  s_iter: usize,
                                  s_ov: GpuStepOverrides| {
            if !restore_ckpt {
                solver.maybe_untangle_on_contact_init();
            }
            let mut encoder =
                solver
                    .ctx
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("inflatacad_gpu_step_sync"),
                    });
            if restore_ckpt {
                solver.record_restore_vram_checkpoint(&mut encoder);
            } else if save_ckpt {
                solver.record_save_vram_checkpoint(&mut encoder);
            }
            solver.record_step_commands(&mut encoder, frame_dt, s_sub, s_iter, visual, s_ov);
            encoder.copy_buffer_to_buffer(
                &solver.state_f32_buf,
                0,
                &solver.readback_slots[0].buf_f32,
                0,
                (STATE_F32_COUNT * 4) as u64,
            );
            encoder.copy_buffer_to_buffer(
                &solver.state_atomic_buf,
                0,
                &solver.readback_slots[0].buf_atomic,
                0,
                (STATE_ATOMIC_COUNT * 4) as u64,
            );
            solver.ctx.queue.submit(Some(encoder.finish()));

            let rb_gen = solver.readback_generation;
            let rb_seq = solver.next_readback_seq;
            solver.next_readback_seq = solver.next_readback_seq.wrapping_add(1);
            let slot = &mut solver.readback_slots[0];
            slot.in_flight = true;
            slot.generation = rb_gen;
            slot.frame_seq = rb_seq;
            slot.frame_dt = frame_dt;
            slot.frame_substeps = s_sub;
            let f_flag = Arc::clone(&slot.f32_ready);
            slot.buf_f32
                .slice(..)
                .map_async(wgpu::MapMode::Read, move |res| {
                    if res.is_ok() {
                        f_flag.store(true, Ordering::Release);
                    }
                });
            let a_flag = Arc::clone(&slot.atomic_ready);
            slot.buf_atomic
                .slice(..)
                .map_async(wgpu::MapMode::Read, move |res| {
                    if res.is_ok() {
                        a_flag.store(true, Ordering::Release);
                    }
                });
            while !solver.readback_slots[0].f32_ready.load(Ordering::Acquire)
                || !solver.readback_slots[0]
                    .atomic_ready
                    .load(Ordering::Acquire)
            {
                let _ = solver.ctx.device.poll(wgpu::PollType::wait_indefinitely());
            }
            let _ = solver.harvest_readback_slot(0);
        };

        submit_and_harvest(
            self,
            self.adaptive_backtracking_enabled,
            false,
            sub_eff,
            iterations.max(1),
            ov,
        );

        let gpu_crumple_score = |s: &Self| -> f64 {
            if s.last_non_finite {
                1e9
            } else {
                (s.last_intersection_count as f64) + (s.last_max_strain - 25.0).max(0.0) * 0.05
            }
        };
        let severe_only = in_cooldown && self.recovery_cooldown_steps > 3;
        if self.adaptive_backtracking_enabled && self.is_gpu_instability_detected(severe_only) {
            let mut best_tier: usize = 0;
            let mut best_score = gpu_crumple_score(self);
            let mut recovered_cleanly = false;
            for tier in 1..=3 {
                let (r_sub, r_iter, r_ov) =
                    Self::retry_tier_config(base_substeps, iterations, ov, tier);
                submit_and_harvest(self, false, true, r_sub, r_iter, r_ov);
                if !self.is_gpu_instability_detected(false) {
                    recovered_cleanly = true;
                    break;
                }
                let s_try = gpu_crumple_score(self);
                if s_try < best_score {
                    best_score = s_try;
                    best_tier = tier;
                }
            }
            if !recovered_cleanly && best_tier != 3 {
                if best_tier == 0 {
                    submit_and_harvest(self, false, true, sub_eff, iterations.max(1), ov);
                } else {
                    let (r_sub, r_iter, r_ov) =
                        Self::retry_tier_config(base_substeps, iterations, ov, best_tier);
                    submit_and_harvest(self, false, true, r_sub, r_iter, r_ov);
                }
            }
            self.backtrack_count += 1;
            self.last_step_backtracked = true;
            self.recovery_cooldown_steps = 6;
        }
        self.last_step_ms = t0.elapsed().as_secs_f64() * 1000.0;
    }

    /// CPU-side Baraff flood-fill untangling when contact first activates (or right after
    /// seams zip closed) with existing intersections, mirroring the CPU solver.
    fn maybe_untangle_on_contact_init(&mut self) {
        let n_v = self.mesh.num_vertices;
        let n_t = self.mesh.num_triangles;
        if n_v == 0 || n_t == 0 {
            return;
        }
        let contact_allowed = self.settings.contact_enabled
            && (!self.settings.settle_before_contact
                || self.step_count >= self.settings.settle_steps);
        let avg_edge = self.mesh.avg_edge_length_m.max(1e-5);
        let d_contact = enforcement_thickness_m(&self.material, avg_edge);
        let post_seam_zip_init = contact_allowed
            && ((self.seam_close_steps > 0 && self.step_count == self.seam_close_steps)
                || (self.seam_close_steps == 0
                    && self.init_max_seam_gap > d_contact * 2.0
                    && self.step_count == 1));
        let first_contact =
            contact_allowed && !self.contact_was_allowed && self.init_intersection_count > 0;
        if !(first_contact || (post_seam_zip_init && self.last_intersection_count > 0)) {
            return;
        }
        let vec4s = self.readback_vec4_buffer(&self.pos_buf, n_v);
        let mut pos64 = Vec::with_capacity(n_v * 3);
        for v in &vec4s {
            pos64.extend_from_slice(&[v[0] as f64, v[1] as f64, v[2] as f64]);
        }
        let mut tri_aabb = vec![0.0_f64; n_t * 6];
        let mut sh = FlatSpatialHash::new(n_t);
        let _ = untangle_initial_intersections(
            &self.mesh,
            &mut pos64,
            &self.inv_mass,
            d_contact,
            &mut tri_aabb,
            &mut sh,
        );
        let mut pos_data = Vec::with_capacity(n_v);
        let mut prev_data = Vec::with_capacity(n_v);
        for i in 0..n_v {
            let (x, y, z) = (
                pos64[i * 3] as f32,
                pos64[i * 3 + 1] as f32,
                pos64[i * 3 + 2] as f32,
            );
            pos_data.push([x, y, z, vec4s[i][3]]);
            prev_data.push([x, y, z, self.mesh.vert_area[i] as f32]);
        }
        let q = &self.ctx.queue;
        q.write_buffer(&self.pos_buf, 0, bytemuck::cast_slice(&pos_data));
        q.write_buffer(&self.prev_pos_buf, 0, bytemuck::cast_slice(&prev_data));
        q.write_buffer(
            &self.contact_detect_pos_buf,
            0,
            bytemuck::cast_slice(&pos_data),
        );
    }

    pub fn readback_vert_contact_forces(&self) -> Vec<[f64; 3]> {
        self.readback_vec4_buffer(&self.vert_contact_force_buf, self.mesh.num_vertices)
            .into_iter()
            .map(|v| [v[0] as f64, v[1] as f64, v[2] as f64])
            .collect()
    }

    /// Per-vertex render colors from the zero-copy VBO (diagnostics/tests).
    pub fn readback_render_colors(&self) -> Vec<[f32; 3]> {
        let n_v = self.mesh.num_vertices;
        if n_v == 0 {
            return Vec::new();
        }
        let byte_size = (n_v * std::mem::size_of::<RenderVertexGpu>()) as u64;
        let staging = self.ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("render_colors_readback"),
            size: byte_size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = self
            .ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("render_colors_copy"),
            });
        encoder.copy_buffer_to_buffer(&self.render_verts_buf, 0, &staging, 0, byte_size);
        self.ctx.queue.submit(Some(encoder.finish()));
        staging.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        let _ = self.ctx.device.poll(wgpu::PollType::wait_indefinitely());
        let view = staging.slice(..).get_mapped_range().unwrap();
        let verts: Vec<RenderVertexGpu> = bytemuck::cast_slice(&view).to_vec();
        drop(view);
        staging.unmap();
        verts.iter().map(|v| [v.r, v.g, v.b]).collect()
    }

    fn readback_vec4_buffer(&self, src: &wgpu::Buffer, count: usize) -> Vec<[f32; 4]> {
        if count == 0 {
            return Vec::new();
        }
        let byte_size = (count * 16) as u64;
        let staging = self.ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("temp_vec4_readback"),
            size: byte_size,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = self
            .ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("temp_vec4_copy"),
            });
        encoder.copy_buffer_to_buffer(src, 0, &staging, 0, byte_size);
        self.ctx.queue.submit(Some(encoder.finish()));

        let ready = Arc::new(AtomicBool::new(false));
        let flag = Arc::clone(&ready);
        staging
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |res| {
                if res.is_ok() {
                    flag.store(true, Ordering::Release);
                }
            });
        let _ = self.ctx.device.poll(wgpu::PollType::wait_indefinitely());
        let view = staging.slice(..).get_mapped_range().unwrap();
        let out: Vec<[f32; 4]> = bytemuck::cast_slice(&view).to_vec();
        drop(view);
        staging.unmap();
        out
    }

    /// Read back live 3D vertex positions `[x0, y0, z0, ...]` from GPU (for tests / camera fit).
    pub fn readback_positions(&self) -> Vec<f64> {
        let vec4s = self.readback_vec4_buffer(&self.pos_buf, self.mesh.num_vertices);
        let mut out = Vec::with_capacity(self.mesh.num_vertices * 3);
        for v in vec4s {
            out.push(v[0] as f64);
            out.push(v[1] as f64);
            out.push(v[2] as f64);
        }
        out
    }

    pub fn get_telemetry(&self) -> SimTelemetry {
        let cloth_sf = if self.last_max_cloth_util > 1e-6 {
            (1.0 / self.last_max_cloth_util).min(99.9)
        } else {
            99.9
        };
        let seam_sf = if self.last_max_seam_util > 1e-6 {
            (1.0 / self.last_max_seam_util).min(99.9)
        } else {
            99.9
        };
        let overall_sf = cloth_sf.min(seam_sf);
        let peak_cloth_sf = if self.last_peak_cloth_util > 1e-6 {
            (1.0 / self.last_peak_cloth_util).min(99.9)
        } else {
            99.9
        };
        let peak_seam_sf = if self.last_peak_seam_util > 1e-6 {
            (1.0 / self.last_peak_seam_util).min(99.9)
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
            .enumerate()
            .map(|(i, bw)| {
                let pos_m = self
                    .last_weight_centroids
                    .get(i)
                    .copied()
                    .unwrap_or(bw.init_pos_m);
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
            bend_angle_deg: self.last_bend_angle_deg,
            max_cloth_strain_pct: self.last_max_strain,
            max_cloth_tension_n_per_cm: self.last_max_cloth_tension,
            max_seam_tension_n_per_cm: self.last_max_seam_tension,
            peak_nodal_cloth_tension_n_per_cm: self.last_peak_cloth_tension,
            peak_nodal_seam_tension_n_per_cm: self.last_peak_seam_tension,
            cloth_safety_factor: cloth_sf,
            seam_safety_factor: seam_sf,
            overall_safety_factor: overall_sf,
            peak_nodal_safety_factor: peak_nodal_sf,
            will_break,
            failure_mode,
            volumes: self.last_volumes.clone(),
            weights,
            overlap_liters: 0.0,
            contact_count: self.last_contact_count,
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
            intersection_count: self.last_intersection_count,
            stabilization_flags: self.stabilization_flags(),
            convergence_residual: f64::NAN,
            effective_mass_ratio: self.effective_mass_ratio(),
            newton_ipc: None,
        }
    }

    /// Read back live 3D positions, per-vertex strain/tension/utilization, and per-stitch
    /// tensions in a single GPU submit + wait for 2D stress overlay, 3D hover inspection,
    /// 99th-percentile scaling, and per-seam utilization bars.
    pub fn capture_field_snapshot(
        &self,
        project: &InflatableProject,
        mesh_gen: u64,
    ) -> SimFieldSnapshot {
        let n_v = self.mesh.num_vertices;
        let n_s = self.mesh.seam_stitches.len();
        if n_v == 0 {
            return SimFieldSnapshot {
                mesh_gen,
                step_count: self.step_count,
                ..Default::default()
            };
        }

        let rv_bytes = (n_v * std::mem::size_of::<RenderVertexGpu>()) as u64;
        let vn_bytes = (n_v * 16) as u64;
        let st_bytes = (n_s.max(1) * std::mem::size_of::<StitchGpu>()) as u64;

        let mk_staging = |label: &str, size: u64| {
            self.ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            })
        };
        let rv_staging = mk_staging("field_snap_rv", rv_bytes);
        let vn_staging = mk_staging("field_snap_vn", vn_bytes);
        let st_staging = mk_staging("field_snap_st", st_bytes);

        let mut encoder = self
            .ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("field_snap_copy"),
            });
        encoder.copy_buffer_to_buffer(&self.render_verts_buf, 0, &rv_staging, 0, rv_bytes);
        encoder.copy_buffer_to_buffer(&self.vert_normal_buf, 0, &vn_staging, 0, vn_bytes);
        if n_s > 0 {
            encoder.copy_buffer_to_buffer(&self.stitches_buf, 0, &st_staging, 0, st_bytes);
        }
        self.ctx.queue.submit(Some(encoder.finish()));

        let rv_ready = Arc::new(AtomicBool::new(false));
        let vn_ready = Arc::new(AtomicBool::new(false));
        let st_ready = Arc::new(AtomicBool::new(false));
        {
            let f = Arc::clone(&rv_ready);
            rv_staging
                .slice(..)
                .map_async(wgpu::MapMode::Read, move |r| {
                    if r.is_ok() {
                        f.store(true, Ordering::Release);
                    }
                });
            let f = Arc::clone(&vn_ready);
            vn_staging
                .slice(..)
                .map_async(wgpu::MapMode::Read, move |r| {
                    if r.is_ok() {
                        f.store(true, Ordering::Release);
                    }
                });
            if n_s > 0 {
                let f = Arc::clone(&st_ready);
                st_staging
                    .slice(..)
                    .map_async(wgpu::MapMode::Read, move |r| {
                        if r.is_ok() {
                            f.store(true, Ordering::Release);
                        }
                    });
            }
        }
        let _ = self.ctx.device.poll(wgpu::PollType::wait_indefinitely());

        let mut positions = Vec::with_capacity(n_v * 3);
        let mut vert_tension = Vec::with_capacity(n_v);
        let mut vert_util = Vec::with_capacity(n_v);
        let mut vert_strain = Vec::with_capacity(n_v);
        let mut stitch_tensions = Vec::with_capacity(n_s);

        if rv_ready.load(Ordering::Acquire) {
            let view = rv_staging.slice(..).get_mapped_range().unwrap();
            let rvs: &[RenderVertexGpu] = bytemuck::cast_slice(&view);
            for (i, rv) in rvs.iter().take(n_v).enumerate() {
                positions.push(rv.px as f64);
                positions.push(rv.py as f64);
                positions.push(rv.pz as f64);
                let tn = rv._pad.max(0.0);
                vert_tension.push(tn);
                let pi = self.mesh.vert_piece_idx.get(i).copied().unwrap_or(0);
                let mi = self.mat_table.range_mat.get(pi).copied().unwrap_or(0) as usize;
                let mat = &self.mat_table.mats[mi.min(self.mat_table.mats.len() - 1)];
                let eff_break = mat.s_warp.min(mat.s_weft).max(1.0) as f32;
                vert_util.push(tn / eff_break);
            }
            drop(view);
            rv_staging.unmap();
        } else {
            positions.extend_from_slice(&self.mesh.init_positions);
            vert_tension.resize(n_v, 0.0);
            vert_util.resize(n_v, 0.0);
        }

        if vn_ready.load(Ordering::Acquire) {
            let view = vn_staging.slice(..).get_mapped_range().unwrap();
            let vns: &[[f32; 4]] = bytemuck::cast_slice(&view);
            for vn in vns.iter().take(n_v) {
                vert_strain.push(vn[3].max(0.0));
            }
            drop(view);
            vn_staging.unmap();
        } else {
            vert_strain.resize(n_v, 0.0);
        }

        if n_s > 0 && st_ready.load(Ordering::Acquire) {
            let view = st_staging.slice(..).get_mapped_range().unwrap();
            let sts: &[StitchGpu] = bytemuck::cast_slice(&view);
            for st in sts.iter().take(n_s) {
                stitch_tensions.push(st.tension_n_per_cm.max(0.0));
            }
            drop(view);
            st_staging.unmap();
        } else {
            stitch_tensions.resize(n_s, 0.0);
        }

        build_field_snapshot(
            &self.mesh,
            project,
            mesh_gen,
            self.step_count,
            positions,
            vert_strain,
            vert_tension,
            vert_util,
            &stitch_tensions,
            &self.mat_table.stitch_break_n_per_cm,
            &self.mat_table.stitch_cloth_break_n_per_cm,
        )
    }

    #[cfg(test)]
    pub fn print_color_bucket_sizes(&self, label: &str) {
        let tc = &self.tri_color_plan.color_counts;
        let sc = &self.stitch_color_plan.color_counts;
        let bc = &self.bend_color_plan.color_counts;
        let ec = &self.edge_color_plan.color_counts;
        println!("  [Colors {label}] tri={tc:?} stitch={sc:?} bend={bc:?} edge={ec:?}");
    }

    #[cfg(test)]
    pub fn print_frame_timestamp_profile(
        &mut self,
        frame_dt: f64,
        substeps: usize,
        iterations: usize,
        visual: RenderVisualParams,
        label: &str,
    ) {
        let qs = self.ctx.device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("perf_ts_qs"),
            ty: wgpu::QueryType::Timestamp,
            count: 4096,
        });
        let resolve_buf = self.ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("perf_ts_resolve"),
            size: 4096 * 8,
            usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let read_buf = self.ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("perf_ts_read"),
            size: 4096 * 8,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        let (_, sub_eff, ov, _) = self.compute_base_overrides(substeps);
        let t_enc0 = Instant::now();
        let mut encoder = self
            .ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("perf_ts_enc"),
            });
        let mut spans: Vec<(&'static str, u32, u32)> = Vec::new();
        let mut next_q = 0u32;
        self.record_step_commands_inner(
            &mut encoder,
            frame_dt,
            sub_eff,
            iterations,
            visual,
            ov,
            Some((&qs, &mut spans, &mut next_q)),
        );
        let n_pad_csr = self.mesh.num_vertices.max(1).next_multiple_of(256).max(256);
        let csr_hdr_words = 3 * n_pad_csr + 3;
        let csr_read_buf = self.ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("perf_csr_read"),
            size: (csr_hdr_words * 4) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        encoder.resolve_query_set(&qs, 0..next_q, &resolve_buf, 0);
        encoder.copy_buffer_to_buffer(&resolve_buf, 0, &read_buf, 0, (next_q as u64) * 8);
        encoder.copy_buffer_to_buffer(
            &self.csr_data_buf,
            0,
            &csr_read_buf,
            0,
            (csr_hdr_words * 4) as u64,
        );
        let cmd = encoder.finish();
        let enc_ms = t_enc0.elapsed().as_secs_f64() * 1000.0;

        let t_sub0 = Instant::now();
        self.ctx.queue.submit(Some(cmd));
        let ready = Arc::new(AtomicBool::new(false));
        let f = Arc::clone(&ready);
        read_buf.slice(..).map_async(wgpu::MapMode::Read, move |r| {
            if r.is_ok() {
                f.store(true, Ordering::Release);
            }
        });
        csr_read_buf
            .slice(..)
            .map_async(wgpu::MapMode::Read, |_| {});
        let _ = self.ctx.device.poll(wgpu::PollType::wait_indefinitely());
        let gpu_wall_ms = t_sub0.elapsed().as_secs_f64() * 1000.0;

        let csr_view = csr_read_buf.slice(..).get_mapped_range().unwrap();
        let csr_u32: &[u32] = bytemuck::cast_slice(&csr_view);
        let n_cand = csr_u32[3 * n_pad_csr + 1];
        let n_act_v = csr_u32[3 * n_pad_csr + 2];
        let mut max_deg = 0u32;
        let mut sum_deg = 0u64;
        for v in 0..self.mesh.num_vertices {
            let d = csr_u32[n_pad_csr + v + 1].saturating_sub(csr_u32[n_pad_csr + v]);
            max_deg = max_deg.max(d);
            sum_deg += d as u64;
        }
        drop(csr_view);
        csr_read_buf.unmap();

        let view = read_buf.slice(..).get_mapped_range().unwrap();
        let ticks: &[u64] = bytemuck::cast_slice(&view);
        let period_ns = self.ctx.queue.get_timestamp_period() as f64;
        let mut by_cat: std::collections::BTreeMap<&'static str, (f64, usize)> =
            std::collections::BTreeMap::new();
        let mut total_cat_ms = 0.0;
        for &(cat, q0, q1) in &spans {
            let t0 = ticks[q0 as usize];
            let t1 = ticks[q1 as usize];
            let ms = (t1.saturating_sub(t0) as f64) * period_ns * 1e-6;
            let entry = by_cat.entry(cat).or_insert((0.0, 0));
            entry.0 += ms;
            entry.1 += 1;
            total_cat_ms += ms;
        }
        let span_total_ms = if next_q >= 2 {
            (ticks[(next_q - 1) as usize].saturating_sub(ticks[0]) as f64) * period_ns * 1e-6
        } else {
            0.0
        };
        drop(view);
        read_buf.unmap();

        println!(
            "  [Profile {label}] CPU_encode={enc_ms:.3}ms GPU_wall={gpu_wall_ms:.3}ms GPU_ts_span={span_total_ms:.3}ms sum_cats={total_cat_ms:.3}ms | n_cand={n_cand} act_v={n_act_v} sum_deg={sum_deg} max_deg={max_deg} | steps: tri={}/{} stitch={}/{} bend={}/{} edge={}/{} | queries={next_q}",
            self.tri_color_plan.steps.len(),
            self.tri_color_plan.color_counts.len(),
            self.stitch_color_plan.steps.len(),
            self.stitch_color_plan.color_counts.len(),
            self.bend_color_plan.steps.len(),
            self.bend_color_plan.color_counts.len(),
            self.edge_color_plan.steps.len(),
            self.edge_color_plan.color_counts.len(),
        );
        let mut sorted: Vec<_> = by_cat.into_iter().collect();
        sorted.sort_by(|a, b| b.1.0.partial_cmp(&a.1.0).unwrap());
        for (cat, (ms, cnt)) in sorted {
            let pct = if span_total_ms > 0.0 {
                ms / span_total_ms * 100.0
            } else {
                0.0
            };
            println!(
                "    {cat:<24} {ms:8.3} ms ({pct:5.1}%)  [{cnt:3} spans, {:.3} ms/span]",
                ms / (cnt.max(1) as f64)
            );
        }
    }
}

fn build_bend_role_flags(mesh: &SimMesh, init_pos: &[f64]) -> (Vec<u32>, [f64; 3], [f64; 3]) {
    let mut flags = vec![0u32; mesh.num_vertices];
    let mut sums = [[0.0_f64; 3]; 4];
    let mut cnts = [0usize; 4];

    for r in &mesh.piece_ranges {
        let Some(role) = r.bend_role else {
            continue;
        };
        let (top_flag, bot_flag) = match role {
            BendRole::Upper => (1u32, 2u32),
            BendRole::Lower => (3u32, 4u32),
        };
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
            let f = if v >= max_v - span * 0.25 {
                top_flag
            } else if v <= min_v + span * 0.25 {
                bot_flag
            } else {
                0
            };
            if f > 0 {
                flags[i] = f;
                let s = (f - 1) as usize;
                sums[s][0] += init_pos[i * 3];
                sums[s][1] += init_pos[i * 3 + 1];
                sums[s][2] += init_pos[i * 3 + 2];
                cnts[s] += 1;
            }
        }
    }

    let make_axis = |top_i: usize, bot_i: usize| -> [f64; 3] {
        if cnts[top_i] == 0 || cnts[bot_i] == 0 {
            return [0.0, 1.0, 0.0];
        }
        let dx = sums[top_i][0] / cnts[top_i] as f64 - sums[bot_i][0] / cnts[bot_i] as f64;
        let dy = sums[top_i][1] / cnts[top_i] as f64 - sums[bot_i][1] / cnts[bot_i] as f64;
        let dz = sums[top_i][2] / cnts[top_i] as f64 - sums[bot_i][2] / cnts[bot_i] as f64;
        let l = (dx * dx + dy * dy + dz * dz).sqrt();
        if l > 1e-9 {
            [dx / l, dy / l, dz / l]
        } else {
            [0.0, 1.0, 0.0]
        }
    };

    (flags, make_axis(0, 1), make_axis(2, 3))
}
