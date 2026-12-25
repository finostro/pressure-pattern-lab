// ============================================================================
// InflataCAD — wgpu / Vulkan WGSL Compute Physics + Zero-Copy Render Shaders
// ============================================================================
// 100% standard WGSL (<= 7 storage buffers per entry point, no extensions).
// Implements full parity with the verified CPU InflatableSolver:
//   - Watertight seam-welded Step-1 pressure forces
//   - Symplectic Euler prediction with mounted weights & gravity
//   - Graph-colored Gauss-Seidel XPBD for stitches, orthotropic woven cloth
//     (warp, weft, bias trellis shear, weave shear-locking, buckling),
//     isotropic fallback edges, and isometric bending pairs
//   - Stabilize base, floor plane, and coupled rigid-body weighted press plate
//   - GPU 16,384-bucket counting-sort spatial hash + narrow-phase cloth &
//     inter-chamber contacts + Galilean pairwise contact damping
//   - Rayleigh edge damping
//   - Zero-copy vertex normal, strain/tension heatmap, render VBO & seam VBO
//   - Parallel GPU telemetry reductions (volumes, max stress/strain, bend
//     angle axes, mounted weight centroids)
// ============================================================================

// Layout offsets inside unified `ogc_state: array<atomic<u32>>`:
const OGC_OFF_CONTACT_CNT: u32 = 0u;
const OGC_OFF_CAND_CNT: u32 = 1u;
const OGC_OFF_SATURATED: u32 = 2u;
const OGC_OFF_REDET_ACTIVE: u32 = 3u;
const OGC_OFF_ANY_CLAMPED: u32 = 4u;
const OGC_OFF_BOUNDS: u32 = 5u; // [0..n) bv_neg, [n..2n) partner, [2n..3n) n0, [3n..4n) bv_pos, [4n..5n) bv_tan, [5n..6n) vert_friction_mu

// Quantized 16-byte Pre-Order Karras 2012 Stackless Rope LBVH node (`vec4<u32>`):
//   x = mn_x | (mn_y << 16), y = mn_z | (mx_x << 16), z = mx_y | (mx_z << 16)
//   w = miss_next (internal, bit 31 = 0) OR (prim_idx | 0x80000000u) (leaf, bit 31 = 1)
// Pre-order DFS numbering guarantees:
//   - internal node hit  -> node + 1 (left child is always adjacent!)
//   - internal node miss -> nd.w (miss rope)
//   - leaf hit or miss   -> node + 1 (next sibling/uncle, or exit at total_nodes)
fn lbvh_quant_lo(p: vec3<f32>, qmin: vec3<f32>, qscale: vec3<f32>) -> vec3<u32> {
    return vec3<u32>(clamp(floor((p - qmin) * qscale), vec3<f32>(0.0), vec3<f32>(65535.0)));
}

fn lbvh_quant_hi(p: vec3<f32>, qmin: vec3<f32>, qscale: vec3<f32>) -> vec3<u32> {
    return vec3<u32>(clamp(ceil((p - qmin) * qscale), vec3<f32>(0.0), vec3<f32>(65535.0)));
}

fn lbvh_node_count(n: u32) -> u32 {
    return select(0u, 2u * n - 1u, n > 0u);
}

const VT_SIDE_SLOTS: u32 = 32u;
const EE_SIDE_SLOTS: u32 = 32u;
const OGC_GAMMA_F32: f32 = 0.4;

const PLATE_NUM_SCALE: f32 = 1000000000.0; // 1e9 -> exact sub-mg*mm impulse numerator
const PLATE_DEN_SCALE: f32 = 100000.0;     // 1e5 -> 10 ug mass denominator precision
const VOL_FIXED_SCALE: f32 = 1000000.0;    // 1e6 -> 1 uL precision, +/- 2,147 L range
const AXIS_FIXED_SCALE: f32 = 100000.0;    // 1e5 -> 10 um precision
const WEIGHT_FIXED_SCALE: f32 = 1000000.0;
const CONTACT_FORCE_MN_SCALE: f32 = 1000.0; // 1 mN resolution

// Layout offsets inside `sim_state_atomic: array<atomic<i32>>` (140 ints = 560 bytes):
const ST_PLATE_NUM: u32 = 0u;
const ST_PLATE_DEN: u32 = 1u;
const ST_PLATE_IMP: u32 = 2u;
const ST_PLATE_AREA: u32 = 3u;
const ST_CONTACT_CNT: u32 = 4u;
const ST_MAX_STRAIN: u32 = 5u;
const ST_MAX_CLOTH_TENS: u32 = 6u;
const ST_MAX_SEAM_TENS: u32 = 7u;
const ST_CHAMBER_VOLS: u32 = 8u;   // 32 slots: [8 .. 40)
const ST_BEND_AXES: u32 = 40u;     // 16 slots: [40 .. 56)
const ST_WEIGHTS: u32 = 56u;       // 64 slots: [56 .. 120)
const ST_INTERSECT_CNT: u32 = 120u;
const ISECT_BASE_RGB: vec3<f32> = vec3<f32>(0.62, 0.65, 0.70);
const ISECT_HIT_RGB: vec3<f32> = vec3<f32>(1.0, 0.0, 0.85);
const ST_AABB_MIN_X: u32 = 121u;
const ST_AABB_MIN_Y: u32 = 122u;
const ST_AABB_MIN_Z: u32 = 123u;
const ST_AABB_MAX_X: u32 = 124u;
const ST_AABB_MAX_Y: u32 = 125u;
const ST_AABB_MAX_Z: u32 = 126u;
const ST_NON_FINITE: u32 = 127u;
const ST_MAX_CLOTH_UTIL: u32 = 128u;
const ST_PEAK_CLOTH_TENS: u32 = 129u;
const ST_PEAK_SEAM_TENS: u32 = 130u;
const ST_PEAK_CLOTH_UTIL: u32 = 131u;
const ST_CONTACT_FORCE_MN: u32 = 132u;
const ST_MAX_CONTACT_PRESSURE: u32 = 133u;
const ST_MAX_PEN_BITS: u32 = 134u;
const ST_DISP_CLAMPED: u32 = 135u;
const ST_SPEED_CLAMPED: u32 = 136u;
const ST_OGC_SATURATED: u32 = 137u;
const ST_OGC_REDETECT_CNT: u32 = 138u;
const ST_MAX_SEAM_UTIL: u32 = 139u;
const ST_PEAK_SEAM_UTIL: u32 = 140u;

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
    ogc_flags: u32, // bit 0: use_ogc, bit 1: use_global_clamps, bit 2: contact_allowed

    plate_half_size_m: f32,
    plate_cx: f32,
    plate_cz: f32,
    _plate_pad: f32,

    p_table: array<vec4<f32>, 8>,
    ch_colors: array<vec4<f32>, 32>,

    lbvh_qmin: vec4<f32>,
    lbvh_qscale: vec4<f32>,
};

struct DispatchArg {
    start: u32,
    count: u32,
    flags: u32, // bit 0: reset_lambdas / is_last_substep / reverse
    extra: u32,
};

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
};

// Per-material ratios relative to the project material (index 0), J-curve and strengths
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
};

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
};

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
};

struct EdgeGpu {
    v0: u32,
    v1: u32,
    rest_len_m: f32,
    stiffness: f32,
    lambda: f32,
    comp_lambda: f32,
    tension_n_per_cm: f32,
    _pad: f32,
};

struct BendGpu {
    e0: u32,
    e1: u32,
    opp0: u32,
    opp1: u32,
    rest_angle: f32,
    geom_weight: f32,
    e0_b: u32,
    e1_b: u32,
};

struct LiveGasGpu {
    p_gauge_pa: f32,
    air_mass_kg: f32,
    temp_k: f32,
    last_vol_m3: f32,
    flow_accum_kg: f32,
    spool_pos: f32,
    _p1: f32,
    _p2: f32,
};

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
    vol_slot: u32, // 0..31 if chamber has volume surface, 0xFFFFFFFF otherwise
    valve_dir: i32, // 0 = closed, +1 = inflate, -1 = vent
    flags: u32, // bit 0: sealed_active, bit 1: force_init_from_cpu
    leak_diam_m: f32,
    surface_area_m2: f32,
    valve_open_frac: f32,
    _gpad: f32,
};

struct BaseStabGpu {
    tx: f32,
    ty: f32,
    tz: f32,
    vert_idx: u32,
};

struct TriContactGeomGpu {
    i0: u32,
    i1: u32,
    i2: u32,
    _pad0: u32,
    cin: i32,
    cout: i32,
    piece_idx: i32,
    _pad1: i32,
};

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
};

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
};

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
    d_target: f32, // <= 0.0 means inactive/invalid contact

    lambda_n: f32,
    step_ix: f32,
    step_iy: f32,
    step_iz: f32,
};

struct RenderVertexGpu {
    px: f32,
    py: f32,
    pz: f32,
    nx: f32,
    ny: f32,
    nz: f32,
    r: f32,
    g: f32,
    b: f32,
    _pad: f32,
};

struct SeamEdgeMetaGpu {
    v0: u32,
    v1: u32,
    stitch0: u32,
    stitch1: u32,
    seam_idx: u32,
    r: f32,
    g: f32,
    b: f32,
};

struct LineVertexGpu {
    px: f32,
    py: f32,
    pz: f32,
    r: f32,
    g: f32,
    b: f32,
};

struct WeightBindGpu {
    weight_slot: u32,
    vert_idx: u32,
    wt: f32,
    _pad: f32,
};

fn get_chamber_pressure(u: SimUniforms, cid: i32) -> f32 {
    if (cid < 0 || cid >= 32) {
        return 0.0;
    }
    let idx = u32(cid);
    let vec_idx = idx >> 2u;
    let lane = idx & 3u;
    let v = u.p_table[vec_idx];
    if (lane == 0u) { return v.x; }
    if (lane == 1u) { return v.y; }
    if (lane == 2u) { return v.z; }
    return v.w;
}

fn poly5(x: f32, c0: f32, c1: f32, c2: f32, c3: f32, c4: f32, c5: f32) -> f32 {
    return clamp((((((c5 * x + c4) * x + c3) * x + c2) * x + c1) * x + c0), 0.0, 1.0);
}

// Reserved "will rip" color (load >= break strength); matches RIP_RGB in src/ui/colormap.rs
const RIP_RGB: vec3<f32> = vec3<f32>(1.0, 0.0, 1.0);

fn heat_rgb_cmap(t: f32, cmap: u32) -> vec3<f32> {
    return select(scalar_to_rgb_cmap(t, cmap), RIP_RGB, t >= 1.0);
}

// Engineering Safety Factor colormap from local utilization `util = 1.0 / SF`.
// Matches `safety_factor_rgb` in `src/ui/colormap.rs` bit-for-bit.
fn safety_factor_rgb(util: f32) -> vec3<f32> {
    if (util >= 1.0) { return RIP_RGB; }
    let u = max(util, 0.0);
    let deep_blue = vec3<f32>(0.10, 0.34, 0.64);
    let teal_blue = vec3<f32>(0.12, 0.54, 0.78);
    let green = vec3<f32>(0.16, 0.78, 0.35);
    let yellow = vec3<f32>(0.95, 0.85, 0.16);
    let orange = vec3<f32>(0.97, 0.55, 0.10);
    let red = vec3<f32>(0.90, 0.14, 0.14);
    if (u < 0.20) {
        return mix(deep_blue, teal_blue, clamp(u / 0.20, 0.0, 1.0));
    } else if (u < 0.33333334) {
        return mix(teal_blue, green, clamp((u - 0.20) / (0.33333334 - 0.20), 0.0, 1.0));
    } else if (u < 0.50) {
        return mix(green, yellow, clamp((u - 0.33333334) / (0.50 - 0.33333334), 0.0, 1.0));
    } else if (u < 0.6666667) {
        return mix(yellow, orange, clamp((u - 0.50) / (0.6666667 - 0.50), 0.0, 1.0));
    } else {
        return mix(orange, red, clamp((u - 0.6666667) / (1.0 - 0.6666667), 0.0, 1.0));
    }
}

fn scalar_to_rgb_cmap(t_in: f32, cmap: u32) -> vec3<f32> {
    let x = clamp(t_in, 0.0, 1.0);
    if (cmap == 1u) {
        // Viridis (matches src/ui/colormap.rs)
        return vec3<f32>(
            poly5(x, 0.277727327, 0.105093043, -0.330861829, -4.634230499, 6.228269936, -0.663042900),
            poly5(x, 0.005407345, 1.404613530, 0.214847559, -5.799100973, 14.179933367, -9.092849907),
            poly5(x, 0.334099805, 1.384590163, 0.095095163, -19.332440956, 56.690552601, -39.000596776)
        );
    } else if (cmap == 2u) {
        // Cividis (matches src/ui/colormap.rs)
        return vec3<f32>(
            poly5(x, -0.025216, 0.562135, 0.996401, -0.822959, 0.514231, -0.231438),
            poly5(x, 0.130417, 0.654032, 0.123027, 0.014933, 0.020964, -0.024189),
            poly5(x, 0.305525, 0.946529, -2.999935, 4.101146, -2.536434, 0.422757)
        );
    }
    // Default (0): Turbo (matches src/ui/colormap.rs)
    return vec3<f32>(
        poly5(x, 0.13572138, 4.61539260, -42.66032258, 132.13108234, -152.94239396, 59.28637943),
        poly5(x, 0.09140261, 2.19418839, 4.84296658, -14.18503333, 4.27729857, 2.82956604),
        poly5(x, 0.10667330, 12.64194608, -60.58204836, 110.36276771, -89.90310912, 27.34824973)
    );
}

fn closest_point_on_triangle(p: vec3<f32>, a: vec3<f32>, b: vec3<f32>, c: vec3<f32>) -> array<vec3<f32>, 2> {
    // Returns [closest_point, vec3(u, v, w)]
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = dot(ab, ap);
    let d2 = dot(ac, ap);
    if (d1 <= 0.0 && d2 <= 0.0) {
        return array<vec3<f32>, 2>(a, vec3<f32>(1.0, 0.0, 0.0));
    }
    let bp = p - b;
    let d3 = dot(ab, bp);
    let d4 = dot(ac, bp);
    if (d3 >= 0.0 && d4 <= d3) {
        return array<vec3<f32>, 2>(b, vec3<f32>(0.0, 1.0, 0.0));
    }
    let vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0) {
        let v = d1 / (d1 - d3);
        return array<vec3<f32>, 2>(a + v * ab, vec3<f32>(1.0 - v, v, 0.0));
    }
    let cp = p - c;
    let d5 = dot(ab, cp);
    let d6 = dot(ac, cp);
    if (d6 >= 0.0 && d5 <= d6) {
        return array<vec3<f32>, 2>(c, vec3<f32>(0.0, 0.0, 1.0));
    }
    let vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0) {
        let w = d2 / (d2 - d6);
        return array<vec3<f32>, 2>(a + w * ac, vec3<f32>(1.0 - w, 0.0, w));
    }
    let va = d3 * d6 - d5 * d4;
    if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0) {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return array<vec3<f32>, 2>(b + w * (c - b), vec3<f32>(0.0, 1.0 - w, w));
    }
    let denom = 1.0 / (va + vb + vc);
    let v = vb * denom;
    let w = vc * denom;
    let u = 1.0 - v - w;
    return array<vec3<f32>, 2>(a + ab * v + ac * w, vec3<f32>(u, v, w));
}

struct SegSegRes {
    s: f32,
    r: f32,
    ca: vec3<f32>,
    cb: vec3<f32>,
};

fn closest_points_segments(p0: vec3<f32>, p1: vec3<f32>, q0: vec3<f32>, q1: vec3<f32>) -> SegSegRes {
    let d1 = p1 - p0;
    let d2 = q1 - q0;
    let r_vec = p0 - q0;
    let a = dot(d1, d1);
    let e = dot(d2, d2);
    let f = dot(d2, r_vec);
    var s = 0.0;
    var t = 0.0;
    if (a <= 1e-12 && e <= 1e-12) {
        s = 0.0;
        t = 0.0;
    } else if (a <= 1e-12) {
        s = 0.0;
        t = clamp(f / e, 0.0, 1.0);
    } else {
        let c = dot(d1, r_vec);
        if (e <= 1e-12) {
            t = 0.0;
            s = clamp(-c / a, 0.0, 1.0);
        } else {
            let b = dot(d1, d2);
            let denom = a * e - b * b;
            if (denom > 1e-12) {
                s = clamp((b * f - c * e) / denom, 0.0, 1.0);
            } else {
                s = 0.0;
            }
            t = (b * s + f) / e;
            if (t < 0.0) {
                t = 0.0;
                s = clamp(-c / a, 0.0, 1.0);
            } else if (t > 1.0) {
                t = 1.0;
                s = clamp((b - c) / a, 0.0, 1.0);
            }
        }
    }
    return SegSegRes(s, t, p0 + d1 * s, q0 + d2 * t);
}

fn dist_sq_point_tri_2d(p: vec2<f32>, a: vec2<f32>, b: vec2<f32>, c: vec2<f32>) -> f32 {
    let res = closest_point_on_triangle(
        vec3<f32>(p, 0.0),
        vec3<f32>(a, 0.0),
        vec3<f32>(b, 0.0),
        vec3<f32>(c, 0.0),
    );
    let d = vec3<f32>(p, 0.0) - res[0];
    return dot(d, d);
}

fn dist_sq_seg_seg_2d(p0: vec2<f32>, p1: vec2<f32>, q0: vec2<f32>, q1: vec2<f32>) -> f32 {
    let res = closest_points_segments(
        vec3<f32>(p0, 0.0),
        vec3<f32>(p1, 0.0),
        vec3<f32>(q0, 0.0),
        vec3<f32>(q1, 0.0),
    );
    let d = res.ca - res.cb;
    return dot(d, d);
}

struct VtSignedRes {
    valid: bool,
    dist: f32,
    signed_sep: f32,
    bary: vec3<f32>,
    sn: vec3<f32>,
};

fn vt_signed_distance_gpu(
    p: vec3<f32>,
    a: vec3<f32>,
    b: vec3<f32>,
    c: vec3<f32>,
    side_sign: f32,
    d_target: f32,
) -> VtSignedRes {
    let n_raw = cross(b - a, c - a);
    let n_len = length(n_raw);
    if (n_len < 1e-11) {
        return VtSignedRes(false, 0.0, 0.0, vec3<f32>(0.0), vec3<f32>(0.0));
    }
    let n_s = n_raw * (side_sign / n_len);
    let cp = closest_point_on_triangle(p, a, b, c);
    let r = p - cp[0];
    let bary = cp[1];
    let dist_sq = dot(r, r);
    let dist = sqrt(dist_sq);
    let plane_sep = dot(r, n_s);
    if (plane_sep >= 0.0) {
        let sn = select(n_s, r / dist, dist > 1e-11);
        return VtSignedRes(true, dist, dist, bary, sn);
    } else {
        let tan_sq = max(dist_sq - plane_sep * plane_sep, 0.0);
        let tan_lim = d_target * 1.5;
        if (tan_sq <= tan_lim * tan_lim) {
            return VtSignedRes(true, dist, plane_sep, bary, n_s);
        }
        return VtSignedRes(false, 0.0, 0.0, vec3<f32>(0.0), vec3<f32>(0.0));
    }
}

struct EeSignedRes {
    valid: bool,
    dist: f32,
    signed_sep: f32,
    s: f32,
    r: f32,
    sn: vec3<f32>,
};

fn ee_signed_distance_from_ss(
    ss: SegSegRes,
    p0: vec3<f32>,
    p1: vec3<f32>,
    q0: vec3<f32>,
    q1: vec3<f32>,
    prev_sn: vec3<f32>,
) -> EeSignedRes {
    let diff = ss.ca - ss.cb;
    let dist_sq = dot(diff, diff);
    let dist = sqrt(dist_sq);
    let has_prev = dot(prev_sn, prev_sn) > 0.25;
    if (dist > 1e-11) {
        let u_dir = diff / dist;
        if (!has_prev || dot(u_dir, prev_sn) >= 0.0) {
            return EeSignedRes(true, dist, dist, ss.s, ss.r, u_dir);
        } else {
            let m = cross(p1 - p0, q1 - q0);
            let m_len = length(m);
            var sn = prev_sn;
            if (m_len > 1e-9) {
                let mh = m / m_len;
                sn = select(-mh, mh, dot(mh, prev_sn) >= 0.0);
            }
            return EeSignedRes(true, dist, dot(diff, sn), ss.s, ss.r, sn);
        }
    } else if (has_prev) {
        return EeSignedRes(true, 0.0, 0.0, ss.s, ss.r, prev_sn);
    }
    return EeSignedRes(false, 0.0, 0.0, 0.0, 0.0, vec3<f32>(0.0));
}

fn ee_signed_distance_gpu(
    p0: vec3<f32>,
    p1: vec3<f32>,
    q0: vec3<f32>,
    q1: vec3<f32>,
    prev_sn: vec3<f32>,
) -> EeSignedRes {
    let ss = closest_points_segments(p0, p1, q0, q1);
    if (ss.s <= 0.01 || ss.s >= 0.99 || ss.r <= 0.01 || ss.r >= 0.99) {
        return EeSignedRes(false, 0.0, 0.0, 0.0, 0.0, vec3<f32>(0.0));
    }
    return ee_signed_distance_from_ss(ss, p0, p1, q0, q1, prev_sn);
}

// ============================================================================
// GROUP 1: Shared Dynamic Dispatch Argument
// ============================================================================
@group(1) @binding(0) var<uniform> d_arg: DispatchArg;

// ============================================================================
// PASS 1A: Copy & Seam-Weld Pressure Positions
// ============================================================================
@group(0) @binding(0) var<uniform> u_weld: SimUniforms;
@group(0) @binding(1) var<storage, read> pos_r_weld: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> ppos_rw_weld: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> weld_groups_buf: array<u32>;

@compute @workgroup_size(64)
fn copy_and_weld_pressure_pos(@builtin(global_invocation_id) gid: vec3<u32>) {
    let g = gid.x;
    if (g >= u_weld.num_weld_groups) { return; }
    let off_base = u_weld.num_weld_groups + 1u;
    let s = weld_groups_buf[g];
    let e = weld_groups_buf[g + 1u];
    let cnt = e - s;
    if (cnt == 1u) {
        let vi = weld_groups_buf[off_base + s];
        ppos_rw_weld[vi] = pos_r_weld[vi];
        return;
    }
    var mean = vec3<f32>(0.0);
    for (var k = s; k < e; k = k + 1u) {
        let vi = weld_groups_buf[off_base + k];
        mean = mean + pos_r_weld[vi].xyz;
    }
    mean = mean / f32(cnt);
    var within_tol = true;
    for (var k = s; k < e; k = k + 1u) {
        let vi = weld_groups_buf[off_base + k];
        let d = pos_r_weld[vi].xyz - mean;
        if (dot(d, d) > u_weld.weld_tol_sq) {
            within_tol = false;
            break;
        }
    }
    if (within_tol) {
        for (var k = s; k < e; k = k + 1u) {
            let vi = weld_groups_buf[off_base + k];
            ppos_rw_weld[vi] = vec4<f32>(mean, pos_r_weld[vi].w);
        }
    } else {
        for (var k = s; k < e; k = k + 1u) {
            let vi = weld_groups_buf[off_base + k];
            ppos_rw_weld[vi] = pos_r_weld[vi];
        }
    }
}

// ============================================================================
// PASS 1B: Per-Triangle Pressure Forces + Fused Normal-Aligned Aerodynamic Drag
// (6 storage buffers <= 7)
// ============================================================================
@group(0) @binding(0) var<uniform> u_ptri: SimUniforms;
@group(0) @binding(1) var<storage, read> ppos_r_ptri: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> tri_woven_r_ptri: array<WovenTriGpu>;
@group(0) @binding(3) var<storage, read> tri_meta_r_ptri: array<vec4<i32>>;
@group(0) @binding(4) var<storage, read_write> tri_aux_rw_ptri: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> vel_r_ptri: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read> live_gas_r_ptri: array<LiveGasGpu>;

@compute @workgroup_size(64)
fn compute_pressure_tris(@builtin(global_invocation_id) gid: vec3<u32>) {
    let t = gid.x;
    if (t >= u_ptri.num_tris) { return; }
    let tmeta = tri_meta_r_ptri[t];
    var p_in = 0.0;
    if (tmeta.x >= 0 && tmeta.x < 32) {
        p_in = live_gas_r_ptri[u32(tmeta.x)].p_gauge_pa;
    }
    var p_out = 0.0;
    if (tmeta.y >= 0 && tmeta.y < 32) {
        p_out = live_gas_r_ptri[u32(tmeta.y)].p_gauge_pa;
    }
    var net_p = p_in - p_out;
    let wt = tri_woven_r_ptri[t];
    let p0_4 = ppos_r_ptri[wt.i0];
    let p1_4 = ppos_r_ptri[wt.i1];
    let p2_4 = ppos_r_ptri[wt.i2];
    // Hydrostatic internal gas weight & ambient air displacement buoyancy under gravity (flag bit 5)
    if ((u_ptri.flags & 32u) != 0u && u_ptri.ext_load_scale > 0.0) {
        let rho_atm = GAS_P_ATM / (GAS_R_AIR * GAS_T_AIR);
        var rho_in = rho_atm;
        if (tmeta.x >= 0 && tmeta.x < 32) {
            let ti = max(live_gas_r_ptri[u32(tmeta.x)].temp_k, 100.0);
            rho_in = max(p_in + GAS_P_ATM, GAS_P_ATM * 0.05) / (GAS_R_AIR * ti);
        }
        var rho_out = rho_atm;
        if (tmeta.y >= 0 && tmeta.y < 32) {
            let to = max(live_gas_r_ptri[u32(tmeta.y)].temp_k, 100.0);
            rho_out = max(p_out + GAS_P_ATM, GAS_P_ATM * 0.05) / (GAS_R_AIR * to);
        }
        let y_tri = (p0_4.y + p1_4.y + p2_4.y) * (1.0 / 3.0) - u_ptri.floor_y;
        net_p = net_p - (rho_in - rho_out) * 9.81 * u_ptri.ext_load_scale * y_tri;
    }
    let cvec = cross(p1_4.xyz - p0_4.xyz, p2_4.xyz - p0_4.xyz);
    var f = cvec * (net_p / 6.0);

    // Fused quadratic normal-aligned aerodynamic drag + light tangential skin friction
    let twice_area_sq = dot(cvec, cvec);
    if (twice_area_sq > 1e-14) {
        let vc = (vel_r_ptri[wt.i0].xyz + vel_r_ptri[wt.i1].xyz + vel_r_ptri[wt.i2].xyz) * (1.0 / 3.0);
        if (dot(vc, vc) > 1e-10) {
            let twice_area = sqrt(twice_area_sq);
            let n = cvec / twice_area;
            let area = 0.5 * twice_area;
            let vn = dot(vc, n);
            let vt = vc - vn * n;
            let vt_len = length(vt);

            let im_avg = ((p0_4.w + p1_4.w + p2_4.w) * (1.0 / 3.0)) * u_ptri.inv_mass_scale;
            let max_dv_over_dt = select(0.0, 0.35 / (im_avg * u_ptri.dt), im_avg > 1e-10);
            let raw_fn_v = (0.77056 * area * abs(vn) * vn) * (1.0 / 3.0);
            let fn_lim = max_dv_over_dt * abs(vn);
            let fn_v = clamp(raw_fn_v, -fn_lim, fn_lim);

            let raw_ft_scale = (0.012 * area * vt_len) * (1.0 / 3.0);
            let ft_scale = min(raw_ft_scale, max_dv_over_dt * 0.25);

            f = f - (fn_v * n + ft_scale * vt);
        }
    }
    tri_aux_rw_ptri[t] = vec4<f32>(f, wt.area);
}

// ============================================================================
// PASS 2: Gather Pressure + Gravity + Weights & Symplectic Euler Prediction
// ============================================================================
@group(0) @binding(0) var<uniform> u_euler: SimUniforms;
@group(0) @binding(1) var<storage, read_write> pos_rw_euler: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> prev_pos_rw_euler: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> vel_r_euler: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> tri_aux_r_euler: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> vert_tri_csr_euler: array<u32>;
@group(0) @binding(6) var<storage, read_write> state_atomic_euler: array<atomic<i32>>;

@compute @workgroup_size(64)
fn euler_predict(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= u_euler.num_verts) { return; }
    let off_base = u_euler.num_verts + 1u;
    let s = vert_tri_csr_euler[i];
    let e = vert_tri_csr_euler[i + 1u];
    var f = vec3<f32>(0.0);
    for (var k = s; k < e; k = k + 1u) {
        let t = vert_tri_csr_euler[off_base + k];
        f = f + tri_aux_r_euler[t].xyz;
    }
    let v4 = vel_r_euler[i];
    f.y = f.y + v4.w * u_euler.ext_load_scale;

    let p4 = pos_rw_euler[i];
    let prev_area = prev_pos_rw_euler[i].w;
    prev_pos_rw_euler[i] = vec4<f32>(p4.xyz, prev_area);

    let im = p4.w * u_euler.inv_mass_scale;
    var disp = (v4.xyz + f * (im * u_euler.dt)) * u_euler.dt;
    if ((u_euler.ogc_flags & 2u) != 0u) {
        let len_sq = dot(disp, disp);
        let max_d = u_euler.max_step_disp;
        if (len_sq > max_d * max_d) {
            disp = disp * (max_d * inverseSqrt(len_sq));
            atomicStore(&state_atomic_euler[ST_DISP_CLAMPED], 1);
        }
    }
    pos_rw_euler[i] = vec4<f32>(p4.xyz + disp, p4.w);
}

// ============================================================================
// PASS 3A: Seam Stitches (Graph-Colored Gauss-Seidel XPBD)
// ============================================================================
@group(0) @binding(0) var<uniform> u_st: SimUniforms;
@group(0) @binding(1) var<storage, read_write> pos_rw_st: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> stitches_rw: array<StitchGpu>;
@group(0) @binding(3) var<storage, read> color_order_st: array<u32>;
@group(0) @binding(4) var<storage, read_write> seam_f_accum_st: array<atomic<i32>>;

const SEAM_FORCE_FIXED_SCALE: f32 = 1000.0; // mN precision, +/- 2.14e6 N range

@compute @workgroup_size(64)
fn reset_stitches(@builtin(global_invocation_id) gid: vec3<u32>) {
    let s = gid.x;
    if (s >= u_st.num_stitches) { return; }
    stitches_rw[s].lambda = 0.0;
}

fn solve_one_stitch(s: u32, reset_lam: bool) {
    var st = stitches_rw[s];
    if (reset_lam) {
        st.lambda = 0.0;
    }
    let pa4 = pos_rw_st[st.v_a];
    let pb4 = pos_rw_st[st.v_b];
    let d = pb4.xyz - pa4.xyz;
    let dist = length(d);
    if (dist < 1e-9) {
        if (reset_lam) {
            stitches_rw[s].lambda = 0.0;
        }
        return;
    }
    let wa = pa4.w * u_st.inv_mass_scale;
    let wb = pb4.w * u_st.inv_mass_scale;
    let eff_dist = min(dist, u_st.max_seam_gap);
    let k_st = max(st.k_stitch, 1.0);
    let alpha_lin = u_st.inv_dt_sq / k_st;
    let inv_slip = 1.0 / 0.15;
    var c_eff = eff_dist;
    var eff_alpha = alpha_lin;
    if (st.slip_gap_m > 0.0 && eff_dist > st.slip_gap_m) {
        c_eff = eff_dist + (inv_slip - 1.0) * st.slip_gap_m;
        eff_alpha = alpha_lin * inv_slip;
    }
    let dl = (-c_eff - eff_alpha * st.lambda) / (wa + wb + eff_alpha);
    st.lambda = st.lambda + dl;
    stitches_rw[s].lambda = st.lambda;
    let corr = -dl / dist;
    let cvec = d * corr;
    pos_rw_st[st.v_a] = vec4<f32>(pa4.xyz + cvec * wa, pa4.w);
    pos_rw_st[st.v_b] = vec4<f32>(pb4.xyz - cvec * wb, pb4.w);
}

@compute @workgroup_size(64)
fn project_stitches(@builtin(global_invocation_id) gid: vec3<u32>) {
    let local_idx = gid.x;
    if (local_idx >= d_arg.count) { return; }
    let s = color_order_st[d_arg.start + local_idx];
    solve_one_stitch(s, (d_arg.flags & 1u) != 0u);
}

@compute @workgroup_size(256)
fn project_stitches_fused(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let reset_lam = (d_arg.flags & 1u) != 0u;
    let rev = (d_arg.flags & 2u) != 0u;
    let n_colors = d_arg.count;
    for (var ci = 0u; ci < n_colors; ci = ci + 1u) {
        let c_idx = select(ci, n_colors - 1u - ci, rev);
        let c_start = color_order_st[d_arg.start + c_idx * 2u];
        let c_count = color_order_st[d_arg.start + c_idx * 2u + 1u];
        for (var k = tid; k < c_count; k = k + 256u) {
            solve_one_stitch(color_order_st[c_start + k], reset_lam);
        }
        storageBarrier();
    }
}

@compute @workgroup_size(64)
fn clear_seam_force_accum(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let n_slots = arrayLength(&seam_f_accum_st) / 4u;
    if (i >= n_slots) { return; }
    let b = i * 4u;
    atomicStore(&seam_f_accum_st[b], 0);
    atomicStore(&seam_f_accum_st[b + 1u], 0);
    atomicStore(&seam_f_accum_st[b + 2u], 0);
    atomicStore(&seam_f_accum_st[b + 3u], 0);
}

@compute @workgroup_size(64)
fn accum_multiway_seam_forces(@builtin(global_invocation_id) gid: vec3<u32>) {
    let s = gid.x;
    if (s >= u_st.num_stitches) { return; }
    let st = stitches_rw[s];
    if (st.stiffness_scale >= 0.99) { return; }
    let pa = pos_rw_st[st.v_a].xyz;
    let pb = pos_rw_st[st.v_b].xyz;
    let d = pb - pa;
    let dist = length(d);
    if (dist < 1e-9) { return; }
    let fvec = d * ((-st.lambda * u_st.inv_dt_sq) / dist);
    let fx = i32(clamp(fvec.x * SEAM_FORCE_FIXED_SCALE, -2e8, 2e8));
    let fy = i32(clamp(fvec.y * SEAM_FORCE_FIXED_SCALE, -2e8, 2e8));
    let fz = i32(clamp(fvec.z * SEAM_FORCE_FIXED_SCALE, -2e8, 2e8));
    let ba = st.node_a * 4u;
    let bb = st.node_b * 4u;
    atomicAdd(&seam_f_accum_st[ba], fx);
    atomicAdd(&seam_f_accum_st[ba + 1u], fy);
    atomicAdd(&seam_f_accum_st[ba + 2u], fz);
    atomicAdd(&seam_f_accum_st[bb], -fx);
    atomicAdd(&seam_f_accum_st[bb + 1u], -fy);
    atomicAdd(&seam_f_accum_st[bb + 2u], -fz);
}

@compute @workgroup_size(64)
fn update_stitch_tensions(@builtin(global_invocation_id) gid: vec3<u32>) {
    let s = gid.x;
    if (s >= u_st.num_stitches) { return; }
    let st = stitches_rw[s];
    var f_n = abs(st.lambda) * u_st.inv_dt_sq;
    if (st.stiffness_scale < 0.99) {
        let ba = st.node_a * 4u;
        let bb = st.node_b * 4u;
        let fa = vec3<f32>(
            f32(atomicLoad(&seam_f_accum_st[ba])),
            f32(atomicLoad(&seam_f_accum_st[ba + 1u])),
            f32(atomicLoad(&seam_f_accum_st[ba + 2u])),
        ) / SEAM_FORCE_FIXED_SCALE;
        let fb = vec3<f32>(
            f32(atomicLoad(&seam_f_accum_st[bb])),
            f32(atomicLoad(&seam_f_accum_st[bb + 1u])),
            f32(atomicLoad(&seam_f_accum_st[bb + 2u])),
        ) / SEAM_FORCE_FIXED_SCALE;
        f_n = max(length(fa), length(fb));
    }
    let n_per_cm = f_n / max(st.spacing_m * 100.0, 0.1);
    stitches_rw[s].tension_n_per_cm = st.tension_n_per_cm * 0.75 + n_per_cm * 0.25;
}

// ============================================================================
// PASS 3B: Woven Orthotropic Continuum Triangles (Graph-Colored Gauss-Seidel)
// ============================================================================
@group(0) @binding(0) var<uniform> u_wv: SimUniforms;
@group(0) @binding(1) var<storage, read_write> pos_rw_wv: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> tri_woven_r_wv: array<WovenTriGpu>;
@group(0) @binding(3) var<storage, read_write> tri_lam_rw_wv: array<TriLambdaGpu>;
@group(0) @binding(4) var<storage, read> color_order_wv: array<u32>;
@group(0) @binding(5) var<storage, read> mats_wv: array<MatGpu>;

// Bilinear J-curve: toe modulus up to the crimp strain, then full modulus with a rest offset
// so force is continuous at the knee. Returns (constraint, compliance).
fn jcurve_branch(eps: f32, crimp: f32, toe: f32, inv_e: f32) -> vec2<f32> {
    if (toe < 1.0 && eps < crimp) {
        return vec2<f32>(eps, inv_e / toe);
    }
    return vec2<f32>(eps - crimp * (1.0 - toe), inv_e);
}

fn solve_one_woven_tri(t: u32, reset_lam: bool) {
    let wt = tri_woven_r_wv[t];
    var lam = tri_lam_rw_wv[t];
    if (reset_lam) {
        lam.lam_u = 0.0;
        lam.comp_u = 0.0;
        lam.lam_v = 0.0;
        lam.comp_v = 0.0;
        lam.lam_s = 0.0;
        lam.lock_s = 0.0;
    }
    if (wt.inv_area == 0.0) {
        if (reset_lam) {
            tri_lam_rw_wv[t] = lam;
        }
        return;
    }

    let p0_4 = pos_rw_wv[wt.i0];
    let p1_4 = pos_rw_wv[wt.i1];
    let p2_4 = pos_rw_wv[wt.i2];
    var p0 = p0_4.xyz;
    var p1 = p1_4.xyz;
    var p2 = p2_4.xyz;

    let w0 = p0_4.w * u_wv.inv_mass_scale;
    let w1 = p1_4.w * u_wv.inv_mass_scale;
    let w2 = p2_4.w * u_wv.inv_mass_scale;

    let mt = mats_wv[wt.mat];
    let a0 = wt.a0; let a1 = wt.a1; let a2 = wt.a2;
    let b0 = wt.b0; let b1 = wt.b1; let b2 = wt.b2;
    let wa0 = w0 * a0; let wa1 = w1 * a1; let wa2 = w2 * a2;
    let wb0 = w0 * b0; let wb1 = w1 * b1; let wb2 = w2 * b2;

    // 1. Weft yarn stretch: C_u = ||w_u|| - 1  (relative edges avoid FP32 cancellation!)
    {
        let e1 = p1 - p0;
        let e2 = p2 - p0;
        let wu = a1 * e1 + a2 * e2;
        let len_u = length(wu);
        if (len_u > 1e-7) {
            let cu = len_u - 1.0;
            let denom_u = wa0 * a0 + wa1 * a1 + wa2 * a2;
            var dl = 0.0;
            if (cu > 0.0 || lam.lam_u < 0.0) {
                let br = jcurve_branch(cu, mt.weft_crimp, mt.toe, u_wv.inv_e_weft / mt.k_weft);
                let alpha = br.y * wt.inv_area;
                let raw = (-br.x - alpha * lam.lam_u) / (denom_u + alpha);
                let nxt = min(lam.lam_u + raw, 0.0);
                dl = nxt - lam.lam_u;
                lam.lam_u = nxt;
            } else if (cu < 0.0 || lam.comp_u > 0.0) {
                let alpha = u_wv.inv_e_weft_comp / mt.k_weft * wt.inv_area;
                let raw = (-cu - alpha * lam.comp_u) / (denom_u + alpha);
                let nxt = max(lam.comp_u + raw, 0.0);
                dl = nxt - lam.comp_u;
                lam.comp_u = nxt;
            }
            if (dl != 0.0) {
                let uvec = wu * (dl / len_u);
                p0 = p0 + uvec * wa0;
                p1 = p1 + uvec * wa1;
                p2 = p2 + uvec * wa2;
            }
        }
    }

    // 2. Warp yarn stretch: C_v = ||w_v|| - 1
    {
        let e1 = p1 - p0;
        let e2 = p2 - p0;
        let wv = b1 * e1 + b2 * e2;
        let len_v = length(wv);
        if (len_v > 1e-7) {
            let cv = len_v - 1.0;
            let denom_v = wb0 * b0 + wb1 * b1 + wb2 * b2;
            var dl = 0.0;
            if (cv > 0.0 || lam.lam_v < 0.0) {
                let br = jcurve_branch(cv, mt.warp_crimp, mt.toe, u_wv.inv_e_warp / mt.k_warp);
                let alpha = br.y * wt.inv_area;
                let raw = (-br.x - alpha * lam.lam_v) / (denom_v + alpha);
                let nxt = min(lam.lam_v + raw, 0.0);
                dl = nxt - lam.lam_v;
                lam.lam_v = nxt;
            } else if (cv < 0.0 || lam.comp_v > 0.0) {
                let alpha = u_wv.inv_e_warp_comp / mt.k_warp * wt.inv_area;
                let raw = (-cv - alpha * lam.comp_v) / (denom_v + alpha);
                let nxt = max(lam.comp_v + raw, 0.0);
                dl = nxt - lam.comp_v;
                lam.comp_v = nxt;
            }
            if (dl != 0.0) {
                let vvec = wv * (dl / len_v);
                p0 = p0 + vvec * wb0;
                p1 = p1 + vvec * wb1;
                p2 = p2 + vvec * wb2;
            }
        }
    }

    // 3. Diagonal Bias / Trellis Shear + Weave Shear-Locking: C_s = w_u · w_v
    {
        let e1 = p1 - p0;
        let e2 = p2 - p0;
        let wu = a1 * e1 + a2 * e2;
        let wv = b1 * e1 + b2 * e2;
        let cs = dot(wu, wv);
        let g0 = a0 * wv + b0 * wu;
        let g1 = a1 * wv + b1 * wu;
        let g2 = a2 * wv + b2 * wu;
        let denom_s = w0 * dot(g0, g0) + w1 * dot(g1, g1) + w2 * dot(g2, g2);
        if (denom_s > 1e-10) {
            let alpha_s = u_wv.inv_g_bias / mt.k_bias * wt.inv_area;
            let d_ls = (-cs - alpha_s * lam.lam_s) / (denom_s + alpha_s);
            lam.lam_s = lam.lam_s + d_ls;

            var d_lock = 0.0;
            let sl = mt.sin_lock;
            if (cs > sl || lam.lock_s < 0.0) {
                let alpha_l = u_wv.inv_g_lock / mt.k_lock * wt.inv_area;
                let raw = (-(cs - sl) - alpha_l * lam.lock_s) / (denom_s + alpha_l);
                let nxt = min(lam.lock_s + raw, 0.0);
                d_lock = nxt - lam.lock_s;
                lam.lock_s = nxt;
            } else if (cs < -sl || lam.lock_s > 0.0) {
                let alpha_l = u_wv.inv_g_lock / mt.k_lock * wt.inv_area;
                let raw = (-(cs + sl) - alpha_l * lam.lock_s) / (denom_s + alpha_l);
                let nxt = max(lam.lock_s + raw, 0.0);
                d_lock = nxt - lam.lock_s;
                lam.lock_s = nxt;
            }

            let d_tot = d_ls + d_lock;
            if (d_tot != 0.0) {
                p0 = p0 + g0 * (w0 * d_tot);
                p1 = p1 + g1 * (w1 * d_tot);
                p2 = p2 + g2 * (w2 * d_tot);
            }
        }
    }

    tri_lam_rw_wv[t] = lam;
    pos_rw_wv[wt.i0] = vec4<f32>(p0, p0_4.w);
    pos_rw_wv[wt.i1] = vec4<f32>(p1, p1_4.w);
    pos_rw_wv[wt.i2] = vec4<f32>(p2, p2_4.w);
}

@compute @workgroup_size(64)
fn project_woven_tris(@builtin(global_invocation_id) gid: vec3<u32>) {
    let local_idx = gid.x;
    if (local_idx >= d_arg.count) { return; }
    let t = color_order_wv[d_arg.start + local_idx];
    solve_one_woven_tri(t, (d_arg.flags & 1u) != 0u);
}

@compute @workgroup_size(256)
fn project_woven_tris_fused(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let reset_lam = (d_arg.flags & 1u) != 0u;
    let rev = (d_arg.flags & 2u) != 0u;
    let n_colors = d_arg.count;
    for (var ci = 0u; ci < n_colors; ci = ci + 1u) {
        let c_idx = select(ci, n_colors - 1u - ci, rev);
        let c_start = color_order_wv[d_arg.start + c_idx * 2u];
        let c_count = color_order_wv[d_arg.start + c_idx * 2u + 1u];
        for (var k = tid; k < c_count; k = k + 256u) {
            solve_one_woven_tri(color_order_wv[c_start + k], reset_lam);
        }
        storageBarrier();
    }
}

// Evaluate triangle strain & exact XPBD Lagrange-multiplier principal tension (N/cm)
@compute @workgroup_size(64)
fn eval_tri_strain_tension(@builtin(global_invocation_id) gid: vec3<u32>) {
    let t = gid.x;
    if (t >= u_wv.num_tris) { return; }
    let wt = tri_woven_r_wv[t];
    let p0 = pos_rw_wv[wt.i0].xyz;
    let p1 = pos_rw_wv[wt.i1].xyz;
    let p2 = pos_rw_wv[wt.i2].xyz;
    let e1 = p1 - p0;
    let e2 = p2 - p0;
    let f0 = wt.a1 * e1 + wt.a2 * e2;
    let f1 = wt.b1 * e1 + wt.b2 * e2;
    let c00 = dot(f0, f0);
    let c01 = dot(f0, f1);
    let c11 = dot(f1, f1);
    let trace = c00 + c11;
    let diff = c00 - c11;
    let disc = sqrt(diff * diff + 4.0 * c01 * c01);
    let lam_max = max(0.5 * (trace + disc), 0.0);
    let strain_pct = min(max(sqrt(lam_max) - 1.0, 0.0) * 100.0, 100.0);

    var lam = tri_lam_rw_wv[t];
    lam.tri_strain = strain_pct;
    if ((u_wv.flags & 1u) != 0u) {
        let area = max(wt.area, 1e-10);
        let inv_a = u_wv.inv_dt_sq / area;
        let n_u = max(-lam.lam_u, 0.0) * inv_a;
        let n_v = max(-lam.lam_v, 0.0) * inv_a;
        let n_s = -(lam.lam_s + lam.lock_s) * inv_a;
        let half_diff = 0.5 * (n_u - n_v);
        let n_principal_n_per_cm = (0.5 * (n_u + n_v) + sqrt(half_diff * half_diff + n_s * n_s)) / 100.0;
        lam.tri_tension = lam.tri_tension * 0.75 + n_principal_n_per_cm * 0.25;
        let mt = mats_wv[wt.mat];
        let util = max(max((n_v / 100.0) / mt.s_warp, (n_u / 100.0) / mt.s_weft),
                       n_principal_n_per_cm / max(mt.s_warp, mt.s_weft));
        lam.tri_util = lam.tri_util * 0.75 + util * 0.25;
    } else {
        // Isotropic fallback: compute principal membrane tension (N/cm) from E_iso * principal strain
        // so isotropic mode reports real tension & safety factor instead of 0.0 / SF=99.9.
        let e_iso = select(0.0, u_wv.inv_dt_sq / u_wv.inv_e_warp, u_wv.inv_e_warp > 1e-18);
        let eps_max = max(sqrt(lam_max) - 1.0, 0.0);
        let n_principal_n_per_cm = (e_iso * mats_wv[wt.mat].k_warp * eps_max) / 100.0;
        lam.tri_tension = lam.tri_tension * 0.75 + n_principal_n_per_cm * 0.25;
        let mt = mats_wv[wt.mat];
        lam.tri_util = lam.tri_util * 0.75 + n_principal_n_per_cm / min(mt.s_warp, mt.s_weft) * 0.25;
    }
    tri_lam_rw_wv[t] = lam;
}

// ============================================================================
// PASS 3C: Cloth Edges (Isotropic Fallback) & Rayleigh Edge Damping
// ============================================================================
@group(0) @binding(0) var<uniform> u_ed: SimUniforms;
@group(0) @binding(1) var<storage, read_write> pos_rw_ed: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> vel_rw_ed: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> edges_rw: array<EdgeGpu>;
@group(0) @binding(4) var<storage, read> color_order_ed: array<u32>;

@compute @workgroup_size(64)
fn reset_edges(@builtin(global_invocation_id) gid: vec3<u32>) {
    let e = gid.x;
    if (e >= u_ed.num_edges) { return; }
    edges_rw[e].lambda = 0.0;
    edges_rw[e].comp_lambda = 0.0;
}

fn solve_one_cloth_edge(e: u32, reset_lam: bool) {
    var ed = edges_rw[e];
    if (reset_lam) {
        ed.lambda = 0.0;
        ed.comp_lambda = 0.0;
    }
    let pa4 = pos_rw_ed[ed.v0];
    let pb4 = pos_rw_ed[ed.v1];
    let d = pb4.xyz - pa4.xyz;
    let dist = length(d);
    if (dist < 1e-9) {
        if (reset_lam) {
            edges_rw[e].lambda = 0.0;
            edges_rw[e].comp_lambda = 0.0;
        }
        return;
    }
    let c = dist - ed.rest_len_m;
    let wa = pa4.w * u_ed.inv_mass_scale;
    let wb = pb4.w * u_ed.inv_mass_scale;
    var dl = 0.0;
    if (c > 0.0 || ed.lambda < 0.0) {
        let alpha = 1.0 / (ed.stiffness * u_ed.dt_sq);
        let raw = (-c - alpha * ed.lambda) / (wa + wb + alpha);
        let nxt = min(ed.lambda + raw, 0.0);
        dl = nxt - ed.lambda;
        ed.lambda = nxt;
    } else if (c < 0.0 || ed.comp_lambda > 0.0) {
        let alpha = 1.0 / (ed.stiffness * 0.0005 * u_ed.dt_sq);
        let raw = (-c - alpha * ed.comp_lambda) / (wa + wb + alpha);
        let nxt = max(ed.comp_lambda + raw, 0.0);
        dl = nxt - ed.comp_lambda;
        ed.comp_lambda = nxt;
    }
    edges_rw[e] = ed;
    if (abs(dl) < 1e-13) { return; }
    let cvec = d * (-dl / dist);
    pos_rw_ed[ed.v0] = vec4<f32>(pa4.xyz + cvec * wa, pa4.w);
    pos_rw_ed[ed.v1] = vec4<f32>(pb4.xyz - cvec * wb, pb4.w);
}

@compute @workgroup_size(64)
fn project_cloth_edges(@builtin(global_invocation_id) gid: vec3<u32>) {
    let local_idx = gid.x;
    if (local_idx >= d_arg.count) { return; }
    let e = color_order_ed[d_arg.start + local_idx];
    solve_one_cloth_edge(e, (d_arg.flags & 1u) != 0u);
}

@compute @workgroup_size(256)
fn project_cloth_edges_fused(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let reset_lam = (d_arg.flags & 1u) != 0u;
    let rev = (d_arg.flags & 2u) != 0u;
    let n_colors = d_arg.count;
    for (var ci = 0u; ci < n_colors; ci = ci + 1u) {
        let c_idx = select(ci, n_colors - 1u - ci, rev);
        let c_start = color_order_ed[d_arg.start + c_idx * 2u];
        let c_count = color_order_ed[d_arg.start + c_idx * 2u + 1u];
        for (var k = tid; k < c_count; k = k + 256u) {
            solve_one_cloth_edge(color_order_ed[c_start + k], reset_lam);
        }
        storageBarrier();
    }
}

fn solve_one_rayleigh_edge(e: u32) {
    let ed = edges_rw[e];
    let pa4 = pos_rw_ed[ed.v0];
    let pb4 = pos_rw_ed[ed.v1];
    let d = pb4.xyz - pa4.xyz;
    let d_sq = dot(d, d);
    if (d_sq < 1e-12) { return; }
    let wa = pa4.w;
    let wb = pb4.w;
    let w_sum = wa + wb;
    if (w_sum < 1e-12) { return; }
    let va4 = vel_rw_ed[ed.v0];
    let vb4 = vel_rw_ed[ed.v1];
    let proj = dot(vb4.xyz - va4.xyz, d) / d_sq;
    let k = (proj * u_ed.rayleigh_beta) / w_sum;
    let j = d * k;
    vel_rw_ed[ed.v0] = vec4<f32>(va4.xyz + j * wa, va4.w);
    vel_rw_ed[ed.v1] = vec4<f32>(vb4.xyz - j * wb, vb4.w);
}

@compute @workgroup_size(64)
fn apply_rayleigh_damping(@builtin(global_invocation_id) gid: vec3<u32>) {
    let local_idx = gid.x;
    if (local_idx >= d_arg.count) { return; }
    solve_one_rayleigh_edge(color_order_ed[d_arg.start + local_idx]);
}

@compute @workgroup_size(256)
fn apply_rayleigh_damping_fused(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let n_colors = d_arg.count;
    for (var ci = 0u; ci < n_colors; ci = ci + 1u) {
        let c_start = color_order_ed[d_arg.start + ci * 2u];
        let c_count = color_order_ed[d_arg.start + ci * 2u + 1u];
        for (var k = tid; k < c_count; k = k + 256u) {
            solve_one_rayleigh_edge(color_order_ed[c_start + k]);
        }
        storageBarrier();
    }
}

@compute @workgroup_size(64)
fn update_edge_tensions(@builtin(global_invocation_id) gid: vec3<u32>) {
    let e = gid.x;
    if (e >= u_ed.num_edges) { return; }
    let ed = edges_rw[e];
    let f_n = max(-ed.lambda, 0.0) * u_ed.inv_dt_sq;
    let n_per_cm = f_n / max(ed.rest_len_m * 100.0, 0.1);
    edges_rw[e].tension_n_per_cm = ed.tension_n_per_cm * 0.75 + n_per_cm * 0.25;
}

// ============================================================================
// PASS 3D: True 4-Vertex XPBD Signed Dihedral Shell Bending (Graph-Colored Gauss-Seidel)
// ============================================================================
@group(0) @binding(0) var<uniform> u_bd: SimUniforms;
@group(0) @binding(1) var<storage, read_write> pos_rw_bd: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> bends_r: array<BendGpu>;
@group(0) @binding(3) var<storage, read> color_order_bd: array<u32>;

fn solve_one_bend(b: u32) {
    let bp = bends_r[b];

    let seam_e0 = bp.e0_b != bp.e0;
    let seam_e1 = bp.e1_b != bp.e1;

    let pa0_4 = pos_rw_bd[bp.e0];
    let pa1_4 = pos_rw_bd[bp.e1];
    let pb0_4 = select(pa0_4, pos_rw_bd[bp.e0_b], seam_e0);
    let pb1_4 = select(pa1_4, pos_rw_bd[bp.e1_b], seam_e1);
    let po0_4 = pos_rw_bd[bp.opp0];
    let po1_4 = pos_rw_bd[bp.opp1];

    let pe0 = select(pa0_4.xyz, 0.5 * (pa0_4.xyz + pb0_4.xyz), seam_e0);
    let pe1 = select(pa1_4.xyz, 0.5 * (pa1_4.xyz + pb1_4.xyz), seam_e1);
    let po0 = po0_4.xyz;
    let po1 = po1_4.xyz;

    let e = pe1 - pe0;
    let e_len_sq = dot(e, e);
    if (e_len_sq < 1e-12) { return; }
    let e_len = sqrt(e_len_sq);
    let e_hat = e / e_len;

    let n1_raw = cross(e, po0 - pe0);
    let n2_raw = cross(po1 - pe0, e);
    let a1_sq = dot(n1_raw, n1_raw);
    let a2_sq = dot(n2_raw, n2_raw);
    if (a1_sq < 1e-14 || a2_sq < 1e-14) { return; }
    let a1 = sqrt(a1_sq);
    let a2 = sqrt(a2_sq);
    let n1 = n1_raw / a1;
    let n2 = n2_raw / a2;

    let cos_th = clamp(dot(n1, n2), -1.0, 1.0);
    let sin_th = dot(cross(n2, n1), e_hat);
    let theta = atan2(sin_th, cos_th);
    let c = clamp(theta - bp.rest_angle, -0.6, 0.6);
    if (abs(c) < 1e-5) { return; }

    let inv_e_sq = 1.0 / e_len_sq;
    let qo0 = n1 * (e_len / a1);
    let qo1 = n2 * (e_len / a2);

    let c01 = dot(po0 - pe1, e) * inv_e_sq;
    let c00 = dot(pe0 - po0, e) * inv_e_sq;
    let c11 = dot(po1 - pe1, e) * inv_e_sq;
    let c10 = dot(pe0 - po1, e) * inv_e_sq;

    let qe0 = qo0 * c01 + qo1 * c11;
    let qe1 = qo0 * c00 + qo1 * c10;

    let wa0 = pa0_4.w * u_bd.inv_mass_scale;
    var we0 = wa0;
    if (seam_e0) {
        let wb0 = pb0_4.w * u_bd.inv_mass_scale;
        let s = wa0 + wb0;
        we0 = select(0.0, (wa0 * wb0) / s, s > 0.0);
    }
    let wa1 = pa1_4.w * u_bd.inv_mass_scale;
    var we1 = wa1;
    if (seam_e1) {
        let wb1 = pb1_4.w * u_bd.inv_mass_scale;
        let s = wa1 + wb1;
        we1 = select(0.0, (wa1 * wb1) / s, s > 0.0);
    }
    let wo0 = po0_4.w * u_bd.inv_mass_scale;
    let wo1 = po1_4.w * u_bd.inv_mass_scale;

    let denom = we0 * dot(qe0, qe0) + we1 * dot(qe1, qe1) + wo0 * dot(qo0, qo0) + wo1 * dot(qo1, qo1);
    let alpha = u_bd.bend_alpha / max(bp.geom_weight, 1e-6);
    if (denom + alpha < 1e-14) { return; }
    let lam = -c / (denom + alpha);

    let dx0 = qe0 * (lam * we0);
    let dx1 = qe1 * (lam * we1);
    pos_rw_bd[bp.e0] = vec4<f32>(pa0_4.xyz + dx0, pa0_4.w);
    if (seam_e0) {
        pos_rw_bd[bp.e0_b] = vec4<f32>(pb0_4.xyz + dx0, pb0_4.w);
    }
    pos_rw_bd[bp.e1] = vec4<f32>(pa1_4.xyz + dx1, pa1_4.w);
    if (seam_e1) {
        pos_rw_bd[bp.e1_b] = vec4<f32>(pb1_4.xyz + dx1, pb1_4.w);
    }
    pos_rw_bd[bp.opp0] = vec4<f32>(po0 + qo0 * (lam * wo0), po0_4.w);
    pos_rw_bd[bp.opp1] = vec4<f32>(po1 + qo1 * (lam * wo1), po1_4.w);
}

@compute @workgroup_size(64)
fn project_bending_pairs(@builtin(global_invocation_id) gid: vec3<u32>) {
    let local_idx = gid.x;
    if (local_idx >= d_arg.count || u_bd.bend_alpha >= 1e29) { return; }
    solve_one_bend(color_order_bd[d_arg.start + local_idx]);
}

@compute @workgroup_size(256)
fn project_bending_pairs_fused(@builtin(local_invocation_id) lid: vec3<u32>) {
    if (u_bd.bend_alpha >= 1e29) { return; }
    let tid = lid.x;
    let n_colors = d_arg.count;
    for (var ci = 0u; ci < n_colors; ci = ci + 1u) {
        let c_start = color_order_bd[d_arg.start + ci * 2u];
        let c_count = color_order_bd[d_arg.start + ci * 2u + 1u];
        for (var k = tid; k < c_count; k = k + 256u) {
            solve_one_bend(color_order_bd[c_start + k]);
        }
        storageBarrier();
    }
}

// ============================================================================
// PASS 3E & 4: Base Stabilize, Floor, Press Plate, Velocity Update
// ============================================================================
@group(0) @binding(0) var<uniform> u_con: SimUniforms;
@group(0) @binding(1) var<storage, read_write> pos_rw_con: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> prev_pos_r_con: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> vel_rw_con: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> base_stab_r: array<BaseStabGpu>;
@group(0) @binding(5) var<storage, read_write> state_f32: array<f32>; // [plate_y, plate_vel, prev_plate_y, last_plate_force, last_plate_area, ...]
@group(0) @binding(6) var<storage, read_write> state_atomic: array<atomic<i32>>;
@group(0) @binding(7) var<storage, read> ogc_state_r_con: array<u32>;

@compute @workgroup_size(1)
fn frame_reset_telemetry() {
    atomicStore(&state_atomic[ST_PLATE_IMP], 0);
    atomicStore(&state_atomic[ST_PLATE_AREA], 0);
    atomicStore(&state_atomic[ST_CONTACT_CNT], 0);
    atomicStore(&state_atomic[ST_MAX_STRAIN], 0);
    atomicStore(&state_atomic[ST_MAX_CLOTH_TENS], 0);
    atomicStore(&state_atomic[ST_MAX_SEAM_TENS], 0);
    atomicStore(&state_atomic[ST_MAX_CLOTH_UTIL], 0);
    atomicStore(&state_atomic[ST_PEAK_CLOTH_TENS], 0);
    atomicStore(&state_atomic[ST_PEAK_SEAM_TENS], 0);
    atomicStore(&state_atomic[ST_PEAK_CLOTH_UTIL], 0);
    for (var i = 8u; i < 121u; i = i + 1u) {
        atomicStore(&state_atomic[i], 0);
    }
    for (var j = 132u; j < 144u; j = j + 1u) {
        atomicStore(&state_atomic[j], 0);
    }
    atomicStore(&state_atomic[ST_AABB_MIN_X], 100000000);
    atomicStore(&state_atomic[ST_AABB_MIN_Y], 100000000);
    atomicStore(&state_atomic[ST_AABB_MIN_Z], 100000000);
    atomicStore(&state_atomic[ST_AABB_MAX_X], -100000000);
    atomicStore(&state_atomic[ST_AABB_MAX_Y], -100000000);
    atomicStore(&state_atomic[ST_AABB_MAX_Z], -100000000);
    atomicStore(&state_atomic[ST_NON_FINITE], 0);
}

@compute @workgroup_size(1)
fn plate_predict() {
    let py = state_f32[0];
    state_f32[2] = py; // prev_plate_y
    if ((u_con.flags & 4u) != 0u) {
        let acc = -u_con.press_plate_load_n / u_con.plate_mass_eff;
        let dp = clamp((state_f32[1] + acc * u_con.dt) * u_con.dt, -u_con.max_step_disp, u_con.max_step_disp);
        var next_y = py + dp;
        let min_clear = max(u_con.d_contact, 0.001);
        if ((u_con.flags & 2u) != 0u && next_y < u_con.floor_y + min_clear) {
            next_y = u_con.floor_y + min_clear;
        }
        state_f32[0] = next_y;
    }
}

@compute @workgroup_size(64)
fn stabilize_base(@builtin(global_invocation_id) gid: vec3<u32>) {
    let k = gid.x;
    if (k >= u_con.num_base_stab) { return; }
    let bs = base_stab_r[k];
    let p4 = pos_rw_con[bs.vert_idx];
    let nx = p4.x + (bs.tx - p4.x) * 0.75;
    let ny = p4.y + (bs.ty - p4.y) * 0.95;
    let nz = p4.z + (bs.tz - p4.z) * 0.75;
    pos_rw_con[bs.vert_idx] = vec4<f32>(nx, ny, nz, p4.w);
}

var<workgroup> wg_slider_dy: array<f32, 256>;
var<workgroup> wg_slider_m: array<f32, 256>;

// Rigid vertical slider: all base vertices share one mass-weighted vertical offset; x/z pulled to target.
@compute @workgroup_size(256)
fn stabilize_base_slider(@builtin(local_invocation_id) lid: vec3<u32>) {
    let n = u_con.num_base_stab;
    var acc = 0.0;
    var macc = 0.0;
    for (var k = lid.x; k < n; k += 256u) {
        let bs = base_stab_r[k];
        let p4 = pos_rw_con[bs.vert_idx];
        let m = 1.0 / max(p4.w, 1e-6);
        acc += m * (p4.y - bs.ty);
        macc += m;
    }
    wg_slider_dy[lid.x] = acc;
    wg_slider_m[lid.x] = macc;
    workgroupBarrier();
    for (var s = 128u; s > 0u; s >>= 1u) {
        if (lid.x < s) {
            wg_slider_dy[lid.x] += wg_slider_dy[lid.x + s];
            wg_slider_m[lid.x] += wg_slider_m[lid.x + s];
        }
        workgroupBarrier();
    }
    let dy = wg_slider_dy[0] / max(wg_slider_m[0], 1e-12);
    for (var k = lid.x; k < n; k += 256u) {
        let bs = base_stab_r[k];
        let p4 = pos_rw_con[bs.vert_idx];
        pos_rw_con[bs.vert_idx] = vec4<f32>(p4.x + (bs.tx - p4.x) * 0.75, bs.ty + dy, p4.z + (bs.tz - p4.z) * 0.75, p4.w);
    }
}

@compute @workgroup_size(64)
fn project_floor(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= u_con.num_verts) { return; }
    let p4 = pos_rw_con[i];
    if (p4.y < u_con.floor_y) {
        let pen = u_con.floor_y - p4.y;
        var nx = p4.x;
        var nz = p4.z;
        // Physical Coulomb friction applied ONCE per substep (d_arg.flags bit 0)
        let vert_mu = bitcast<f32>(ogc_state_r_con[OGC_OFF_BOUNDS + 5u * u_con.num_verts + i]);
        if ((d_arg.flags & 1u) != 0u && vert_mu > 1e-4) {
            let prev = prev_pos_r_con[i].xyz;
            let dtx = p4.x - prev.x;
            let dtz = p4.z - prev.z;
            let dt_len = sqrt(dtx * dtx + dtz * dtz);
            let max_fric = vert_mu * pen;
            if (dt_len <= max_fric) {
                nx = prev.x;
                nz = prev.z;
            } else if (dt_len > 1e-10) {
                let s = (dt_len - max_fric) / dt_len;
                nx = prev.x + dtx * s;
                nz = prev.z + dtz * s;
            }
        }
        pos_rw_con[i] = vec4<f32>(nx, u_con.floor_y, nz, p4.w);
    }
}

@compute @workgroup_size(1)
fn plate_clear_iter() {
    atomicStore(&state_atomic[ST_PLATE_NUM], 0);
    atomicStore(&state_atomic[ST_PLATE_DEN], 0);
}

@compute @workgroup_size(64)
fn plate_accum(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= u_con.num_verts) { return; }
    let p4 = pos_rw_con[i];
    let py = state_f32[0];
    let half = u_con.plate_half_size_m;
    let in_fp = (half <= 1e-6) || (abs(p4.x - u_con.plate_cx) <= half && abs(p4.z - u_con.plate_cz) <= half);
    if (p4.y > py && in_fp) {
        let pen = p4.y - py;
        let wv = p4.w * u_con.inv_mass_scale;
        if (wv > 1e-10) {
            let mv = 1.0 / wv;
            let num_i = i32(clamp(pen * mv * PLATE_NUM_SCALE, -1e8, 1e8));
            let den_i = i32(clamp(mv * PLATE_DEN_SCALE, 0.0, 1e8));
            atomicAdd(&state_atomic[ST_PLATE_NUM], num_i);
            atomicAdd(&state_atomic[ST_PLATE_DEN], den_i);
        }
    }
}

@compute @workgroup_size(1)
fn plate_resolve() {
    let num = f32(atomicLoad(&state_atomic[ST_PLATE_NUM])) / PLATE_NUM_SCALE;
    let den = f32(atomicLoad(&state_atomic[ST_PLATE_DEN])) / PLATE_DEN_SCALE;
    if (den > 1e-9 && num > 0.0) {
        let dy = num / (u_con.plate_mass_eff + den);
        state_f32[0] = state_f32[0] + dy;
        if ((d_arg.flags & 1u) != 0u) {
            let imp = dy * u_con.plate_mass_eff;
            atomicAdd(&state_atomic[ST_PLATE_IMP], i32(clamp(imp * 1e8, 0.0, 1e8)));
        }
    }
}

@compute @workgroup_size(64)
fn plate_clamp_verts(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= u_con.num_verts) { return; }
    let p4 = pos_rw_con[i];
    let py = state_f32[0];
    let half = u_con.plate_half_size_m;
    let in_fp = (half <= 1e-6) || (abs(p4.x - u_con.plate_cx) <= half && abs(p4.z - u_con.plate_cz) <= half);
    if (p4.y > py && in_fp) {
        let dp_n = p4.y - py;
        var nx = p4.x;
        var nz = p4.z;
        // Physical Coulomb friction applied ONCE per substep (d_arg.flags bit 1)
        let vert_mu = bitcast<f32>(ogc_state_r_con[OGC_OFF_BOUNDS + 5u * u_con.num_verts + i]);
        if ((d_arg.flags & 2u) != 0u && vert_mu > 1e-4) {
            let prev = prev_pos_r_con[i].xyz;
            let dtx = p4.x - prev.x;
            let dtz = p4.z - prev.z;
            let dt_len = sqrt(dtx * dtx + dtz * dtz);
            let max_fric = vert_mu * dp_n;
            if (dt_len <= max_fric) {
                nx = prev.x;
                nz = prev.z;
            } else if (dt_len > 1e-10) {
                let s = (dt_len - max_fric) / dt_len;
                nx = prev.x + dtx * s;
                nz = prev.z + dtz * s;
            }
        }
        pos_rw_con[i] = vec4<f32>(nx, py, nz, p4.w);
        if ((d_arg.flags & 1u) != 0u) {
            let area = prev_pos_r_con[i].w;
            atomicAdd(&state_atomic[ST_PLATE_AREA], i32(clamp(area * 1e8, 0.0, 1e7)));
        }
    }
}

@compute @workgroup_size(64)
fn update_velocities(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= u_con.num_verts) { return; }
    let p = pos_rw_con[i].xyz;
    let prev = prev_pos_r_con[i].xyz;
    var v = (p - prev) * u_con.inv_dt_damp;
    let ms = u_con.max_speed;
    if ((u_con.ogc_flags & 2u) != 0u) {
        let spd_sq = dot(v, v);
        if (spd_sq > ms * ms) {
            v = v * (ms * inverseSqrt(spd_sq));
            atomicStore(&state_atomic[ST_SPEED_CLAMPED], 1);
        }
    }
    vel_rw_con[i] = vec4<f32>(v, vel_rw_con[i].w);
    if (i == 0u && (u_con.flags & 4u) != 0u) {
        let pv = (state_f32[0] - state_f32[2]) * u_con.inv_dt_damp;
        state_f32[1] = clamp(pv, -ms, ms);
    }
}

@compute @workgroup_size(1)
fn finalize_plate_metrics() {
    if ((u_con.flags & 4u) != 0u) {
        let imp = f32(atomicLoad(&state_atomic[ST_PLATE_IMP])) / 1e8;
        let f_plate = imp * u_con.inv_dt_sq;
        state_f32[3] = state_f32[3] * 0.75 + f_plate * 0.25;
        state_f32[4] = f32(atomicLoad(&state_atomic[ST_PLATE_AREA])) / 1e8;
    } else {
        state_f32[3] = 0.0;
        state_f32[4] = 0.0;
    }
}

// ============================================================================
// PASS 5: Vertex Normals (Zero-Atomic Triangle + Gather)
// ============================================================================
@group(0) @binding(0) var<uniform> u_nt: SimUniforms;
@group(0) @binding(1) var<storage, read> pos_r_nt: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> tri_woven_r_nt: array<WovenTriGpu>;
@group(0) @binding(3) var<storage, read_write> tri_aux_rw_nt: array<vec4<f32>>;

@compute @workgroup_size(64)
fn compute_tri_normals(@builtin(global_invocation_id) gid: vec3<u32>) {
    let t = gid.x;
    if (t >= u_nt.num_tris) { return; }
    let wt = tri_woven_r_nt[t];
    let p0 = pos_r_nt[wt.i0].xyz;
    let p1 = pos_r_nt[wt.i1].xyz;
    let p2 = pos_r_nt[wt.i2].xyz;
    let n = cross(p1 - p0, p2 - p0);
    tri_aux_rw_nt[t] = vec4<f32>(n, wt.area);
}

fn pack_oct_normal_f32(n: vec3<f32>) -> f32 {
    let l1 = abs(n.x) + abs(n.y) + abs(n.z);
    var p = n.xy / max(l1, 1e-8);
    if (n.z < 0.0) {
        let sx = select(-1.0, 1.0, p.x >= 0.0);
        let sy = select(-1.0, 1.0, p.y >= 0.0);
        p = vec2<f32>((1.0 - abs(p.y)) * sx, (1.0 - abs(p.x)) * sy);
    }
    let ix = u32(clamp(p.x * 0.5 + 0.5, 0.0, 1.0) * 2047.0 + 0.5);
    let iy = u32(clamp(p.y * 0.5 + 0.5, 0.0, 1.0) * 2047.0 + 0.5);
    // Stored inside [1.0, 2.0) mantissa bits: guaranteed finite normal f32 on all GPUs
    return bitcast<f32>(0x3f800000u | (ix << 11u) | iy);
}

fn unpack_oct_normal_f32(val: f32) -> vec3<f32> {
    let bits = bitcast<u32>(val);
    let ix = (bits >> 11u) & 2047u;
    let iy = bits & 2047u;
    let p = vec2<f32>(f32(ix) / 2047.0 * 2.0 - 1.0, f32(iy) / 2047.0 * 2.0 - 1.0);
    var n = vec3<f32>(p.x, p.y, 1.0 - abs(p.x) - abs(p.y));
    if (n.z < 0.0) {
        let sx = select(-1.0, 1.0, n.x >= 0.0);
        let sy = select(-1.0, 1.0, n.y >= 0.0);
        n = vec3<f32>((1.0 - abs(n.y)) * sx, (1.0 - abs(n.x)) * sy, n.z);
    }
    return normalize(n);
}

@group(0) @binding(0) var<uniform> u_nv: SimUniforms;
@group(0) @binding(1) var<storage, read> tri_aux_r_nv: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> vert_tri_csr_nv: array<u32>;
@group(0) @binding(3) var<storage, read_write> vert_norm_rw_nv: array<vec4<f32>>;

@compute @workgroup_size(64)
fn compute_vert_normals(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= u_nv.num_verts) { return; }
    let off_base = u_nv.num_verts + 1u;
    let s = vert_tri_csr_nv[i];
    let e = vert_tri_csr_nv[i + 1u];
    var n = vec3<f32>(0.0);
    for (var k = s; k < e; k = k + 1u) {
        let t = vert_tri_csr_nv[off_base + k];
        n = n + tri_aux_r_nv[t].xyz;
    }
    let l = length(n);
    if (l > 1e-10) {
        n = n / l;
    } else {
        n = vec3<f32>(0.0, 1.0, 0.0);
    }
    vert_norm_rw_nv[i] = vec4<f32>(n, vert_norm_rw_nv[i].w);
}

// ============================================================================
// PASS 6: OGC Displacement Bounds, Static-Topology Stackless Rope LBVH Refit
//         & Fused Zero-Spill VT+EE Narrow-Phase Detection
// ============================================================================
@group(0) @binding(0) var<uniform> u_ogc: SimUniforms;
@group(0) @binding(1) var<storage, read_write> pos_rw_ogc: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> detect_pos_rw_ogc: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> ogc_state_rw: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> state_atomic_ogc: array<atomic<i32>>;
@group(0) @binding(5) var<storage, read_write> ogc_mom_rw_ogc: array<vec4<f32>>;

fn ogc_pack_normal(b: f32, r_q: f32, n: vec3<f32>) -> u32 {
    let scale = 4094.0 / max(OGC_GAMMA_F32 * r_q, 1e-5);
    let q = u32(clamp(floor(b * scale), 0.0, 4094.0));
    let l1 = abs(n.x) + abs(n.y) + abs(n.z);
    var p = n.xy / max(l1, 1e-8);
    if (n.z < 0.0) {
        let sx = select(-1.0, 1.0, p.x >= 0.0);
        let sy = select(-1.0, 1.0, p.y >= 0.0);
        p = vec2<f32>((1.0 - abs(p.y)) * sx, (1.0 - abs(p.x)) * sy);
    }
    let ix = u32(clamp(p.x * 0.5 + 0.5, 0.0, 1.0) * 1023.0 + 0.5);
    let iy = u32(clamp(p.y * 0.5 + 0.5, 0.0, 1.0) * 1023.0 + 0.5);
    return (q << 20u) | (ix << 10u) | iy;
}

fn ogc_unpack_normal(packed: u32) -> vec3<f32> {
    let ix = (packed >> 10u) & 1023u;
    let iy = packed & 1023u;
    let p = vec2<f32>(f32(ix) / 1023.0 * 2.0 - 1.0, f32(iy) / 1023.0 * 2.0 - 1.0);
    var n = vec3<f32>(p.x, p.y, 1.0 - abs(p.x) - abs(p.y));
    if (n.z < 0.0) {
        let sx = select(-1.0, 1.0, n.x >= 0.0);
        let sy = select(-1.0, 1.0, n.y >= 0.0);
        n = vec3<f32>((1.0 - abs(n.y)) * sx, (1.0 - abs(n.x)) * sy, n.z);
    }
    return normalize(n);
}

fn ogc_clamp_disp(
    d_in: vec3<f32>,
    bv_neg: f32,
    bv_pos: f32,
    bv_tan: f32,
    b_outer: f32,
    packed_n: u32,
    sphere_mode: bool,
) -> vec3<f32> {
    if (sphere_mode) {
        let len_sq = dot(d_in, d_in);
        if (len_sq > bv_neg * bv_neg) {
            return d_in * (bv_neg * inverseSqrt(len_sq));
        }
        return d_in;
    }
    var d = d_in;
    if (packed_n != 0xFFFFFFFFu) {
        let n0 = ogc_unpack_normal(packed_n);
        let dn = dot(d, n0);
        var d_t = d - n0 * dn;
        let dn_c = clamp(dn, -bv_neg, bv_pos);
        let dt_sq = dot(d_t, d_t);
        if (dt_sq > bv_tan * bv_tan) {
            d_t = d_t * (bv_tan * inverseSqrt(dt_sq));
        }
        d = n0 * dn_c + d_t;
    }
    let len_sq = dot(d, d);
    if (len_sq > b_outer * b_outer) {
        d = d * (b_outer * inverseSqrt(len_sq));
    }
    return d;
}

fn ogc_is_saturated(
    d: vec3<f32>,
    bv_neg: f32,
    bv_pos: f32,
    bv_tan: f32,
    b_outer: f32,
    packed_n: u32,
    sphere_mode: bool,
) -> bool {
    if (sphere_mode) {
        return dot(d, d) >= (0.98 * 0.98) * bv_neg * bv_neg;
    }
    if (packed_n != 0xFFFFFFFFu) {
        let n0 = ogc_unpack_normal(packed_n);
        let dn = dot(d, n0);
        if (dn <= -0.98 * bv_neg || dn >= 0.98 * bv_pos) {
            return true;
        }
        let d_t = d - n0 * dn;
        if (dot(d_t, d_t) >= (0.98 * 0.98) * bv_tan * bv_tan) {
            return true;
        }
    }
    return dot(d, d) >= (0.98 * 0.98) * b_outer * b_outer;
}

@compute @workgroup_size(64)
fn clamp_ogc_pos(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let n_v = u_ogc.num_verts;
    if (i >= n_v || (u_ogc.ogc_flags & 1u) == 0u) { return; }
    let p4 = pos_rw_ogc[i];
    let dp = detect_pos_rw_ogc[i].xyz;
    let d = p4.xyz - dp;
    let bv_neg = bitcast<f32>(atomicLoad(&ogc_state_rw[OGC_OFF_BOUNDS + i]));
    let packed_n = atomicLoad(&ogc_state_rw[OGC_OFF_BOUNDS + 2u * n_v + i]);
    let bv_pos = bitcast<f32>(atomicLoad(&ogc_state_rw[OGC_OFF_BOUNDS + 3u * n_v + i]));
    let bv_tan = bitcast<f32>(atomicLoad(&ogc_state_rw[OGC_OFF_BOUNDS + 4u * n_v + i]));
    let b_outer = max(OGC_GAMMA_F32 * u_ogc.r_query, 1e-5);
    let sphere_mode = (u_ogc.ogc_flags & 8u) != 0u;
    let dc = ogc_clamp_disp(d, bv_neg, bv_pos, bv_tan, b_outer, packed_n, sphere_mode);
    let delta = d - dc;
    if (dot(delta, delta) > 0.0) {
        if (!sphere_mode && (d_arg.flags & 1u) != 0u) {
            ogc_mom_rw_ogc[i] = ogc_mom_rw_ogc[i] + vec4<f32>(delta, 0.0);
            atomicStore(&ogc_state_rw[OGC_OFF_ANY_CLAMPED], 1u);
        }
        pos_rw_ogc[i] = vec4<f32>(dp + dc, p4.w);
    }
}

@compute @workgroup_size(64)
fn check_ogc_saturation(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let n_v = u_ogc.num_verts;
    if (i >= n_v || (u_ogc.ogc_flags & 1u) == 0u) { return; }
    let p = pos_rw_ogc[i].xyz;
    let dp = detect_pos_rw_ogc[i].xyz;
    let d = p - dp;
    let bv_neg = bitcast<f32>(atomicLoad(&ogc_state_rw[OGC_OFF_BOUNDS + i]));
    let packed_n = atomicLoad(&ogc_state_rw[OGC_OFF_BOUNDS + 2u * n_v + i]);
    let bv_pos = bitcast<f32>(atomicLoad(&ogc_state_rw[OGC_OFF_BOUNDS + 3u * n_v + i]));
    let bv_tan = bitcast<f32>(atomicLoad(&ogc_state_rw[OGC_OFF_BOUNDS + 4u * n_v + i]));
    let b_outer = max(OGC_GAMMA_F32 * u_ogc.r_query, 1e-5);
    let sphere_mode = (u_ogc.ogc_flags & 8u) != 0u;
    if (ogc_is_saturated(d, bv_neg, bv_pos, bv_tan, b_outer, packed_n, sphere_mode)) {
        atomicStore(&ogc_state_rw[OGC_OFF_SATURATED], 1u);
    }
}

@compute @workgroup_size(1)
fn prepare_ogc_redetect_indirect() {
    let sat = atomicExchange(&ogc_state_rw[OGC_OFF_SATURATED], 0u);
    let redet_on = (sat != 0u) && ((u_ogc.ogc_flags & 1u) != 0u) && (u_ogc.num_tris > 0u);
    atomicStore(&ogc_state_rw[OGC_OFF_REDET_ACTIVE], select(0u, 1u, redet_on));
    if (redet_on) {
        atomicAdd(&state_atomic_ogc[ST_OGC_REDETECT_CNT], 1);
    }
}

// ============================================================================
// PASS 6C: Fused Per-Vertex Floor + OGC Clamp & Post-Friction OGC + Velocity
//          (8 storage buffers <= 8)
// ============================================================================
@group(0) @binding(0) var<uniform> u_op: SimUniforms;
@group(0) @binding(1) var<storage, read_write> pos_rw_op: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> prev_pos_r_op: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> vel_rw_op: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> detect_pos_r_op: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> ogc_state_rw_op: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read_write> state_f32_rw_op: array<f32>;
@group(0) @binding(7) var<storage, read_write> state_atomic_rw_op: array<atomic<i32>>;
@group(0) @binding(8) var<storage, read_write> ogc_mom_rw_op: array<vec4<f32>>;

@compute @workgroup_size(64)
fn project_floor_and_ogc_clamp(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= u_op.num_verts) { return; }
    var p4 = pos_rw_op[i];
    var modified = false;

    // d_arg.flags: bit 1 = do_floor (accumulate total substep floor pen in ogc_mom.w),
    //              bit 2 = do_ogc_clamp, bit 3 = record OGC momentum reaction
    if ((d_arg.flags & 2u) != 0u && p4.y < u_op.floor_y) {
        let pen = u_op.floor_y - p4.y;
        ogc_mom_rw_op[i].w = ogc_mom_rw_op[i].w + pen;
        p4.y = u_op.floor_y;
        modified = true;
    }

    if ((d_arg.flags & 4u) != 0u && (u_op.ogc_flags & 1u) != 0u) {
        let n_v = u_op.num_verts;
        let dp = detect_pos_r_op[i].xyz;
        let d = p4.xyz - dp;
        let bv_neg = bitcast<f32>(atomicLoad(&ogc_state_rw_op[OGC_OFF_BOUNDS + i]));
        let packed_n = atomicLoad(&ogc_state_rw_op[OGC_OFF_BOUNDS + 2u * n_v + i]);
        let bv_pos = bitcast<f32>(atomicLoad(&ogc_state_rw_op[OGC_OFF_BOUNDS + 3u * n_v + i]));
        let bv_tan = bitcast<f32>(atomicLoad(&ogc_state_rw_op[OGC_OFF_BOUNDS + 4u * n_v + i]));
        let b_outer = max(OGC_GAMMA_F32 * u_op.r_query, 1e-5);
        let sphere_mode = (u_op.ogc_flags & 8u) != 0u;
        let dc = ogc_clamp_disp(d, bv_neg, bv_pos, bv_tan, b_outer, packed_n, sphere_mode);
        let delta = d - dc;
        if (dot(delta, delta) > 0.0) {
            if (!sphere_mode && (d_arg.flags & 8u) != 0u) {
                ogc_mom_rw_op[i] = ogc_mom_rw_op[i] + vec4<f32>(delta, 0.0);
                atomicStore(&ogc_state_rw_op[OGC_OFF_ANY_CLAMPED], 1u);
            }
            p4 = vec4<f32>(dp + dc, p4.w);
            modified = true;
        }
    }

    if (modified) {
        pos_rw_op[i] = p4;
    }
}

@compute @workgroup_size(64)
fn ogc_post_fric_and_update_vel(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let n_v = u_op.num_verts;
    if (i >= n_v) { return; }
    var p4 = pos_rw_op[i];
    let prev = prev_pos_r_op[i].xyz;

    // Once-per-substep per-vertex Coulomb floor friction from total accumulated floor penetration
    // across all constraint iterations (prevents frictionless slip on it >= 1).
    let floor_pen = ogc_mom_rw_op[i].w;
    var floor_moved = false;
    if (floor_pen > 0.0) {
        ogc_mom_rw_op[i].w = 0.0;
        if ((u_op.flags & 2u) != 0u && p4.y < u_op.floor_y) {
            p4.y = u_op.floor_y;
            floor_moved = true;
        }
        let vert_mu = bitcast<f32>(atomicLoad(&ogc_state_rw_op[OGC_OFF_BOUNDS + 5u * n_v + i]));
        if (vert_mu > 1e-4) {
            let dtx = p4.x - prev.x;
            let dtz = p4.z - prev.z;
            let dt_len = sqrt(dtx * dtx + dtz * dtz);
            let max_fric = vert_mu * floor_pen;
            if (dt_len <= max_fric) {
                p4.x = prev.x;
                p4.z = prev.z;
                floor_moved = true;
            } else if (dt_len > 1e-10) {
                let s = (dt_len - max_fric) / dt_len;
                p4.x = prev.x + dtx * s;
                p4.z = prev.z + dtz * s;
                floor_moved = true;
            }
        }
        if (floor_moved) {
            pos_rw_op[i] = p4;
        }
    }

    // d_arg.flags: bit 0 = do_ogc_clamp (contact friction ran), bit 1 = do_ogc_sat
    let do_clamp = ((d_arg.flags & 1u) != 0u) || floor_moved;
    let do_sat = (d_arg.flags & 2u) != 0u;
    if ((u_op.ogc_flags & 1u) != 0u && (do_clamp || do_sat)) {
        let dp = detect_pos_r_op[i].xyz;
        let bv_neg = bitcast<f32>(atomicLoad(&ogc_state_rw_op[OGC_OFF_BOUNDS + i]));
        let packed_n = atomicLoad(&ogc_state_rw_op[OGC_OFF_BOUNDS + 2u * n_v + i]);
        let bv_pos = bitcast<f32>(atomicLoad(&ogc_state_rw_op[OGC_OFF_BOUNDS + 3u * n_v + i]));
        let bv_tan = bitcast<f32>(atomicLoad(&ogc_state_rw_op[OGC_OFF_BOUNDS + 4u * n_v + i]));
        let b_outer = max(OGC_GAMMA_F32 * u_op.r_query, 1e-5);
        let sphere_mode = (u_op.ogc_flags & 8u) != 0u;
        if (do_clamp) {
            let d = p4.xyz - dp;
            let dc = ogc_clamp_disp(d, bv_neg, bv_pos, bv_tan, b_outer, packed_n, sphere_mode);
            let delta = d - dc;
            if (dot(delta, delta) > 0.0) {
                if (!sphere_mode) {
                    ogc_mom_rw_op[i] = ogc_mom_rw_op[i] + vec4<f32>(delta, 0.0);
                    atomicStore(&ogc_state_rw_op[OGC_OFF_ANY_CLAMPED], 1u);
                }
                p4 = vec4<f32>(dp + dc, p4.w);
                pos_rw_op[i] = p4;
            }
        }
        if (do_sat) {
            let d2 = p4.xyz - dp;
            if (ogc_is_saturated(d2, bv_neg, bv_pos, bv_tan, b_outer, packed_n, sphere_mode)) {
                atomicStore(&ogc_state_rw_op[OGC_OFF_SATURATED], 1u);
            }
        }
    }

    var v = (p4.xyz - prev) * u_op.inv_dt_damp;
    let ms = u_op.max_speed;
    if ((u_op.ogc_flags & 2u) != 0u) {
        let spd_sq = dot(v, v);
        if (spd_sq > ms * ms) {
            v = v * (ms * inverseSqrt(spd_sq));
            atomicStore(&state_atomic_rw_op[ST_SPEED_CLAMPED], 1);
        }
    }
    vel_rw_op[i] = vec4<f32>(v, vel_rw_op[i].w);
    if (i == 0u && (u_op.flags & 4u) != 0u) {
        let pv = (state_f32_rw_op[0] - state_f32_rw_op[2]) * u_op.inv_dt_damp;
        state_f32_rw_op[1] = clamp(pv, -ms, ms);
    }
}

// ============================================================================
// PASS 6C2: Argmin-Partner Momentum-Conserving OGC Clamp Reaction.
//   Each vertex whose OGC bound bv was tightened below 0.4*r_query records its exact argmin
//   closest non-adjacent partner in ogc_state[OGC_OFF_BOUNDS + n_v + i]:
//     bits 20..31: quantized bound (0..4094, 0xFFF = no partner)
//     bits 18..19: kind (0 = vertex, 1 = triangle Morton m, 2 = edge Morton m)
//     bits  0..17: partner index
//   When a vertex is clamped by delta, its removed momentum (m * delta) is returned ONLY to that
//   exact argmin partner (approach + tangential, split by exact closest-point weights) or back to
//   itself (separating normal, so the clamp never acts as glue).
//   Fast early-out via OGC_OFF_ANY_CLAMPED skips idle substeps (~1 us).
//   Fixed-point impulse sum == 0 bit-for-bit; reaction velocity respects max_speed.
//   (7 storage buffers <= 8)
// ============================================================================
@group(0) @binding(0) var<uniform> u_or: SimUniforms;
@group(0) @binding(1) var<storage, read> pos_r_or: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> detect_r_or: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> vel_rw_or: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> ogc_mom_rw_or: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> ogc_react_rw_or: array<atomic<i32>>; // per vertex: [jx, jy, jz, _]
@group(0) @binding(6) var<storage, read> prim_geom_r_or: array<u32>;
@group(0) @binding(7) var<storage, read_write> ogc_state_rw_or: array<atomic<u32>>;

const OGC_REACT_J_SCALE: f32 = 1e10; // 1e-10 kg*m resolution; per-add clamp +/-5e7 avoids i32 wrap

fn ogc_pack_partner(b: f32, r_q: f32, kind: u32, idx: u32) -> u32 {
    if (idx >= 0x40000u) { return 0xFFFFFFFFu; }
    let scale = 4094.0 / max(OGC_GAMMA_F32 * r_q, 1e-5);
    let q = u32(clamp(floor(b * scale), 0.0, 4094.0));
    return (q << 20u) | ((kind & 3u) << 18u) | (idx & 0x3FFFFu);
}

fn ogc_react_add_j(v: u32, j: vec3<i32>) {
    if (j.x != 0i) { atomicAdd(&ogc_react_rw_or[v * 4u], j.x); }
    if (j.y != 0i) { atomicAdd(&ogc_react_rw_or[v * 4u + 1u], j.y); }
    if (j.z != 0i) { atomicAdd(&ogc_react_rw_or[v * 4u + 2u], j.z); }
}

@compute @workgroup_size(64)
fn ogc_react_distribute(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (atomicLoad(&ogc_state_rw_or[OGC_OFF_ANY_CLAMPED]) == 0u) { return; }
    let i = gid.x;
    let n_v = u_or.num_verts;
    if (i >= n_v) { return; }
    let d = ogc_mom_rw_or[i].xyz;
    let w = pos_r_or[i].w;
    if (w <= 0.0 || dot(d, d) <= 0.0) { return; }
    let packed = atomicLoad(&ogc_state_rw_or[OGC_OFF_BOUNDS + n_v + i]);
    if (packed == 0xFFFFFFFFu) { return; }

    let kind = (packed >> 18u) & 3u;
    let pidx = packed & 0x3FFFFu;
    let dp_i = detect_r_or[i].xyz;
    let mom = d / w; // exact removed linear momentum m_i * delta_i (kg*m)

    var u0 = 0u;
    var u1 = 0u;
    var u2 = 0u;
    var w0 = 1.0;
    var w1 = 0.0;
    var w2 = 0.0;
    var dp_q = dp_i;

    if (kind == 0u) {
        if (pidx >= n_v) { return; }
        u0 = pidx;
        dp_q = detect_r_or[u0].xyz;
    } else if (kind == 1u) {
        if (pidx >= u_or.num_tris) { return; }
        let tb = pidx * 8u;
        u0 = prim_geom_r_or[tb + 0u];
        u1 = prim_geom_r_or[tb + 1u];
        u2 = prim_geom_r_or[tb + 2u];
        let cp = closest_point_on_triangle(dp_i, detect_r_or[u0].xyz, detect_r_or[u1].xyz, detect_r_or[u2].xyz);
        dp_q = cp[0];
        w0 = cp[1].x;
        w1 = cp[1].y;
        w2 = cp[1].z;
    } else if (kind == 2u) {
        if (pidx >= u_or.num_edges) { return; }
        let eb = u_or.num_tris * 8u + pidx * 12u;
        u0 = prim_geom_r_or[eb + 0u];
        u1 = prim_geom_r_or[eb + 1u];
        let a = detect_r_or[u0].xyz;
        let b = detect_r_or[u1].xyz;
        let ab = b - a;
        let ab_sq = dot(ab, ab);
        let s = select(0.5, clamp(dot(dp_i - a, ab) / ab_sq, 0.0, 1.0), ab_sq > 1e-18);
        dp_q = a + ab * s;
        w0 = 1.0 - s;
        w1 = s;
    } else {
        return;
    }

    let r0 = dp_i - dp_q;
    let r0_sq = dot(r0, r0);
    var sep = vec3<f32>(0.0);
    if (r0_sq > 1e-14) {
        let n0 = r0 * inverseSqrt(r0_sq);
        // Separating normal component is returned to i (never glue);
        // approaching & any crease-tangential clamp transfers to partner q.
        sep = n0 * max(dot(mom, n0), 0.0);
    }
    let trans = mom - sep;

    if (dot(sep, sep) > 0.0) {
        let j_sep = vec3<i32>(round(clamp(sep * OGC_REACT_J_SCALE, vec3<f32>(-5e7), vec3<f32>(5e7))));
        ogc_react_add_j(i, j_sep);
    }
    if (dot(trans, trans) > 0.0) {
        let j_tr = vec3<i32>(round(clamp(trans * OGC_REACT_J_SCALE, vec3<f32>(-5e7), vec3<f32>(5e7))));
        if (kind == 0u) {
            ogc_react_add_j(u0, j_tr);
        } else if (kind == 2u) {
            let j0 = vec3<i32>(round(vec3<f32>(j_tr) * w0));
            let j1 = j_tr - j0;
            ogc_react_add_j(u0, j0);
            ogc_react_add_j(u1, j1);
        } else {
            let j0 = vec3<i32>(round(vec3<f32>(j_tr) * w0));
            let j1 = vec3<i32>(round(vec3<f32>(j_tr) * w1));
            let j2 = j_tr - j0 - j1;
            ogc_react_add_j(u0, j0);
            ogc_react_add_j(u1, j1);
            ogc_react_add_j(u2, j2);
        }
    }
}

@compute @workgroup_size(64)
fn ogc_react_apply(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (atomicLoad(&ogc_state_rw_or[OGC_OFF_ANY_CLAMPED]) == 0u) { return; }
    let i = gid.x;
    if (i >= u_or.num_verts) { return; }
    ogc_mom_rw_or[i] = vec4<f32>(0.0);
    let jx = atomicExchange(&ogc_react_rw_or[i * 4u], 0i);
    let jy = atomicExchange(&ogc_react_rw_or[i * 4u + 1u], 0i);
    let jz = atomicExchange(&ogc_react_rw_or[i * 4u + 2u], 0i);
    let w = pos_r_or[i].w;
    if (w > 0.0 && (jx != 0i || jy != 0i || jz != 0i)) {
        let disp = (vec3<f32>(f32(jx), f32(jy), f32(jz)) / OGC_REACT_J_SCALE) * w;
        let v4 = vel_rw_or[i];
        var v = v4.xyz + disp * u_or.inv_dt_damp;
        let ms = u_or.max_speed;
        let spd_sq = dot(v, v);
        if (spd_sq > ms * ms) {
            v = v * (ms * inverseSqrt(spd_sq));
        }
        vel_rw_or[i] = vec4<f32>(v, v4.w);
    }
}

@compute @workgroup_size(1)
fn ogc_react_clear_flag() {
    atomicStore(&ogc_state_rw_or[OGC_OFF_ANY_CLAMPED], 0u);
}

// ============================================================================
// PASS 6B: 16-Byte Quantized Pre-Order Karras 2012 Stackless Rope LBVH Refit
//          (8 storage buffers <= 8, exact 2n-1 nodes -> fits inside 3 MB L2!)
//   d_arg.flags: bit 0 = OGC-conditional (exit immediately if OGC_OFF_REDET_ACTIVE == 0)
//                bit 1 = tight_mode (triangle tree only, for post-frame intersection test)
// ============================================================================
@group(0) @binding(0) var<uniform> u_rfb: SimUniforms;
@group(0) @binding(1) var<storage, read> pos_r_rfb: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> detect_pos_rw_rfb: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> ogc_state_rfb: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read> prim_geom_r_rfb: array<u32>;
@group(0) @binding(5) var<storage, read_write> lbvh_nodes_rw_rfb: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read_write> csr_counts_rw_rfb: array<atomic<u32>>;
@group(0) @binding(7) var<storage, read> lbvh_topo_r_rfb: array<u32>;
@group(0) @binding(8) var<storage, read_write> lbvh_flags_rw_rfb: array<atomic<u32>>;

@compute @workgroup_size(64)
fn lbvh_prep_clear(@builtin(global_invocation_id) gid: vec3<u32>) {
    if ((d_arg.flags & 1u) != 0u && atomicLoad(&ogc_state_rfb[OGC_OFF_REDET_ACTIVE]) == 0u) {
        return;
    }
    let i = gid.x;
    let t_nodes = lbvh_node_count(u_rfb.num_tris);
    if ((d_arg.flags & 2u) != 0u) {
        if (i < t_nodes) {
            atomicStore(&lbvh_flags_rw_rfb[i], 0u);
        }
        return;
    }
    let n_v = u_rfb.num_verts;
    let p_off = OGC_OFF_BOUNDS + n_v;
    let n_off = OGC_OFF_BOUNDS + 2u * n_v;
    if (i < n_v) {
        detect_pos_rw_rfb[i] = pos_r_rfb[i];
        let init_b = bitcast<u32>(max(OGC_GAMMA_F32 * u_rfb.r_query, 1e-5));
        atomicStore(&ogc_state_rfb[OGC_OFF_BOUNDS + i], init_b);
        atomicStore(&ogc_state_rfb[p_off + i], 0xFFFFFFFFu);
        atomicStore(&ogc_state_rfb[n_off + i], 0xFFFFFFFFu);
        atomicStore(&ogc_state_rfb[OGC_OFF_BOUNDS + 3u * n_v + i], init_b);
        atomicStore(&ogc_state_rfb[OGC_OFF_BOUNDS + 4u * n_v + i], init_b);
        atomicStore(&csr_counts_rw_rfb[i], 0u);
        if (i == 0u) {
            atomicStore(&ogc_state_rfb[OGC_OFF_CAND_CNT], 0u);
            atomicStore(&ogc_state_rfb[OGC_OFF_SATURATED], 0u);
        }
    }
    let total_nodes = t_nodes + lbvh_node_count(u_rfb.num_edges);
    if (i < total_nodes) {
        atomicStore(&lbvh_flags_rw_rfb[i], 0u);
    }
}

fn lbvh_refit_up_karras(node_base: u32, topo_pr_base: u32, leaf_node: u32, mn: vec3<u32>, mx: vec3<u32>) {
    let lbi = (node_base + leaf_node) * 4u;
    atomicStore(&lbvh_nodes_rw_rfb[lbi + 0u], mn.x | (mn.y << 16u));
    atomicStore(&lbvh_nodes_rw_rfb[lbi + 1u], mn.z | (mx.x << 16u));
    atomicStore(&lbvh_nodes_rw_rfb[lbi + 2u], mx.y | (mx.z << 16u));

    var cur = lbvh_topo_r_rfb[topo_pr_base + leaf_node * 2u];
    while (cur != 0xFFFFFFFFu) {
        if (atomicAdd(&lbvh_flags_rw_rfb[node_base + cur], 1u) == 0u) {
            return;
        }
        let lc = cur + 1u;
        let rc = lbvh_topo_r_rfb[topo_pr_base + cur * 2u + 1u];
        let lb = (node_base + lc) * 4u;
        let rb = (node_base + rc) * 4u;
        let lx = atomicLoad(&lbvh_nodes_rw_rfb[lb + 0u]);
        let ly = atomicLoad(&lbvh_nodes_rw_rfb[lb + 1u]);
        let lz = atomicLoad(&lbvh_nodes_rw_rfb[lb + 2u]);
        let rx = atomicLoad(&lbvh_nodes_rw_rfb[rb + 0u]);
        let ry = atomicLoad(&lbvh_nodes_rw_rfb[rb + 1u]);
        let rz = atomicLoad(&lbvh_nodes_rw_rfb[rb + 2u]);
        let cmn = min(
            vec3<u32>(lx & 0xFFFFu, lx >> 16u, ly & 0xFFFFu),
            vec3<u32>(rx & 0xFFFFu, rx >> 16u, ry & 0xFFFFu),
        );
        let cmx = max(
            vec3<u32>(ly >> 16u, lz & 0xFFFFu, lz >> 16u),
            vec3<u32>(ry >> 16u, rz & 0xFFFFu, rz >> 16u),
        );
        let cb = (node_base + cur) * 4u;
        atomicStore(&lbvh_nodes_rw_rfb[cb + 0u], cmn.x | (cmn.y << 16u));
        atomicStore(&lbvh_nodes_rw_rfb[cb + 1u], cmn.z | (cmx.x << 16u));
        atomicStore(&lbvh_nodes_rw_rfb[cb + 2u], cmx.y | (cmx.z << 16u));
        cur = lbvh_topo_r_rfb[topo_pr_base + cur * 2u];
    }
}

@compute @workgroup_size(64)
fn lbvh_refit_karras(
    @builtin(workgroup_id) wgid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    if ((d_arg.flags & 1u) != 0u && atomicLoad(&ogc_state_rfb[OGC_OFF_REDET_ACTIVE]) == 0u) {
        return;
    }
    let n_t = u_rfb.num_tris;
    let t_wgs = (n_t + 63u) / 64u;
    let qmin = u_rfb.lbvh_qmin.xyz;
    let qscale = u_rfb.lbvh_qscale.xyz;

    if (wgid.x < t_wgs) {
        let li = wgid.x * 64u + lid.x;
        if (li >= n_t) { return; }
        let tb = li * 8u;
        let pa = pos_r_rfb[prim_geom_r_rfb[tb + 0u]].xyz;
        let pb = pos_r_rfb[prim_geom_r_rfb[tb + 1u]].xyz;
        let pc = pos_r_rfb[prim_geom_r_rfb[tb + 2u]].xyz;
        let tight_mode = (d_arg.flags & 2u) != 0u;
        let pad = select(vec3<f32>(u_rfb.r_query * 1.0001 + 1e-6), vec3<f32>(1e-4), tight_mode);
        let mn = lbvh_quant_lo(min(min(pa, pb), pc) - pad, qmin, qscale);
        let mx = lbvh_quant_hi(max(max(pa, pb), pc) + pad, qmin, qscale);
        let leaf_node = lbvh_topo_r_rfb[li];
        lbvh_refit_up_karras(0u, n_t, leaf_node, mn, mx);
        return;
    }

    let n_e = u_rfb.num_edges;
    let li = (wgid.x - t_wgs) * 64u + lid.x;
    if (li >= n_e) { return; }
    let eb = n_t * 8u + li * 12u;
    let pa = pos_r_rfb[prim_geom_r_rfb[eb + 0u]].xyz;
    let pb = pos_r_rfb[prim_geom_r_rfb[eb + 1u]].xyz;
    let pad = vec3<f32>(0.5 * u_rfb.r_query * 1.0001 + 1e-6);
    let mn = lbvh_quant_lo(min(pa, pb) - pad, qmin, qscale);
    let mx = lbvh_quant_hi(max(pa, pb) + pad, qmin, qscale);
    let t_nodes = lbvh_node_count(n_t);
    let edge_topo_off = n_t + 2u * t_nodes;
    let leaf_node = lbvh_topo_r_rfb[edge_topo_off + li];
    lbvh_refit_up_karras(t_nodes, edge_topo_off + n_e, leaf_node, mn, mx);
}

// ============================================================================
// PASS 7A: Split VT & EE Proximity Detection via 4-Prim-Leaf Stackless Rope LBVH
//          SoA warp-coalesced side_mem, deferred register loads, zero indirect!
//          (7 storage buffers <= 8)
// ============================================================================
@group(0) @binding(0) var<uniform> u_cd: SimUniforms;
@group(0) @binding(1) var<storage, read> pos_r_cd: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> prim_geom_r_cd: array<u32>;
@group(0) @binding(3) var<storage, read> lbvh_nodes_r_cd: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read> vert_cmeta_cd: array<i32>;
@group(0) @binding(5) var<storage, read_write> ogc_state_cd: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read_write> side_mem_all_rw: array<u32>;
@group(0) @binding(7) var<storage, read_write> cands_rw_cd: array<ContactCandidateGpu>;

fn get_vert_rest_uv(vi: u32) -> vec2<f32> {
    let base = u_cd.num_verts * 4u + vi * 2u;
    return vec2<f32>(
        bitcast<f32>(vert_cmeta_cd[base]),
        bitcast<f32>(vert_cmeta_cd[base + 1u]),
    );
}

fn excl_contains_cd(off_base: u32, start: u32, end: u32, needle: i32) -> bool {
    var lo = start;
    var hi = end;
    while (lo < hi) {
        let mid = (lo + hi) >> 1u;
        let val = vert_cmeta_cd[off_base + mid];
        if (val == needle) {
            return true;
        } else if (val < needle) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    return false;
}

var<workgroup> wg_cd_prev: array<u32, 1024>; // 4 KB SMEM: 32 lanes (1 warp) x 32 prev side_mem keys

// Movement bound (never a contact force) on edge `e0-e1` against vertex `v` slipping over it.
fn ogc_bound_slip_edge(e0: u32, e1: u32, n_v: u32, v: u32, b: f32, r_q: f32, n: vec3<f32>) {
    let b_bits = bitcast<u32>(b);
    let partner = ogc_pack_partner(b, r_q, 0u, v);
    let normal = ogc_pack_normal(b, r_q, n);
    atomicMin(&ogc_state_cd[OGC_OFF_BOUNDS + e0], b_bits);
    atomicMin(&ogc_state_cd[OGC_OFF_BOUNDS + e1], b_bits);
    atomicMin(&ogc_state_cd[OGC_OFF_BOUNDS + n_v + e0], partner);
    atomicMin(&ogc_state_cd[OGC_OFF_BOUNDS + n_v + e1], partner);
    atomicMin(&ogc_state_cd[OGC_OFF_BOUNDS + 2u * n_v + e0], normal);
    atomicMin(&ogc_state_cd[OGC_OFF_BOUNDS + 2u * n_v + e1], normal);
}

@compute @workgroup_size(32)
fn contact_detect_all_lbvh(
    @builtin(workgroup_id) wgid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    if ((d_arg.flags & 1u) != 0u && atomicLoad(&ogc_state_cd[OGC_OFF_REDET_ACTIVE]) == 0u) {
        return;
    }
    let n_v = u_cd.num_verts;
    let n_t = u_cd.num_tris;
    let n_e = u_cd.num_edges;
    let v_wgs = (n_v + 31u) / 32u;
    let lane = lid.x;

    if (wgid.x < v_wgs) {
        let idx = wgid.x * 32u + lane;
        if (idx >= n_v || n_t == 0u) { return; }

        let d_contact = u_cd.d_contact;
        let r_q = u_cd.r_query;
        let r_q_sq = r_q * r_q;
        let r_q_plane_sq = r_q_sq * 1.001;
        let use_ogc_cd = (u_cd.ogc_flags & 1u) != 0u;
        let init_b_bits = bitcast<u32>(max(OGC_GAMMA_F32 * r_q, 1e-5));
        var v_min_b = init_b_bits;
        var v_min_p = 0xFFFFFFFFu;
        var v_min_n = 0xFFFFFFFFu;
        var v_min_nc = init_b_bits;

        let n_v32 = v_wgs * 32u;
        let n_e32 = ((n_e + 31u) / 32u) * 32u;
        let vt_tile = wgid.x * (VT_SIDE_SLOTS * 32u) + lane;
        let vt_scr_base = n_v32 * VT_SIDE_SLOTS + n_e32 * (EE_SIDE_SLOTS * 2u) + idx * (VT_SIDE_SLOTS * 2u);
        var prev_cnt = 0u;
        let slot0 = side_mem_all_rw[vt_tile];
        if (slot0 != 0u) {
            wg_cd_prev[lane] = slot0;
            prev_cnt = 1u;
            for (var ps = 1u; ps < VT_SIDE_SLOTS; ps = ps + 1u) {
                let entry = side_mem_all_rw[vt_tile + ps * 32u];
                if (entry == 0u) { break; }
                wg_cd_prev[ps * 32u + lane] = entry;
                prev_cnt = ps + 1u;
            }
        }
        let has_prev_any = prev_cnt > 0u;

        let v = bitcast<u32>(vert_cmeta_cd[u_cd.max_hash_entries + idx]);
        let p = pos_r_cd[v].xyz;
        let vp = vert_cmeta_cd[v * 4u + 2u];
        let vg = vert_cmeta_cd[v * 4u + 3u];
        let v_uv = get_vert_rest_uv(v);
        let excl_off_base = n_v * 6u;
        let excl_data_base = n_v * 7u + 1u;
        let excl_s = u32(vert_cmeta_cd[excl_off_base + v]);
        let excl_e = u32(vert_cmeta_cd[excl_off_base + v + 1u]);

        let t_total = lbvh_node_count(n_t);
        let qp_lo = lbvh_quant_lo(p, u_cd.lbvh_qmin.xyz, u_cd.lbvh_qscale.xyz);
        let qp_hi = lbvh_quant_hi(p, u_cd.lbvh_qmin.xyz, u_cd.lbvh_qscale.xyz);

        var n_next = 0u;
        var worst_k = 0u;
        var worst_d = -1.0;
        var worst_t = 0u;
        var node = 0u;
        while (node < t_total) {
            let nd = lbvh_nodes_r_cd[node];
            let hit = qp_hi.x >= (nd.x & 0xFFFFu) && qp_lo.x <= (nd.y >> 16u)
                && qp_hi.y >= (nd.x >> 16u) && qp_lo.y <= (nd.z & 0xFFFFu)
                && qp_hi.z >= (nd.y & 0xFFFFu) && qp_lo.z <= (nd.z >> 16u);
            let is_leaf = (nd.w & 0x80000000u) != 0u;
            if (!hit) {
                node = select(nd.w, node + 1u, is_leaf);
                continue;
            }
            node = node + 1u;
            if (!is_leaf) {
                continue;
            }
            let m = nd.w & 0x7FFFFFFFu;
            let tb = m * 8u;

            let wga = bitcast<i32>(prim_geom_r_cd[tb + 4u]);
            let wgb = bitcast<i32>(prim_geom_r_cd[tb + 5u]);
            let wgc = bitcast<i32>(prim_geom_r_cd[tb + 6u]);
            let ti0 = prim_geom_r_cd[tb + 0u];
            let ti1 = prim_geom_r_cd[tb + 1u];
            let ti2 = prim_geom_r_cd[tb + 2u];
            if (wga == vg || wgb == vg || wgc == vg) {
                // Own triangle: bound the vertex against its opposite edge so a squashed
                // triangle cannot turn inside out through it (CPU parity: `slip_edge`).
                let own = u32(wga == vg) + u32(wgb == vg) + u32(wgc == vg);
                if (use_ogc_cd && own == 1u) {
                    let se0 = select(ti0, ti1, wga == vg);
                    let se1 = select(ti2, ti1, wgc == vg);
                    let q0 = pos_r_cd[se0].xyz;
                    let e = pos_r_cd[se1].xyz - q0;
                    let es = dot(p - q0, e) / max(dot(e, e), 1e-24);
                    let sr = p - (q0 + e * es);
                    let sd_sq = dot(sr, sr);
                    if (es > 0.0 && es < 1.0 && sd_sq > 1e-14 && sd_sq < r_q_sq) {
                        let sd = sqrt(sd_sq);
                        let sb = max(OGC_GAMMA_F32 * sd, 1e-5);
                        let sn = sr / sd;
                        v_min_b = min(v_min_b, bitcast<u32>(sb));
                        v_min_p = min(v_min_p, ogc_pack_partner(sb, r_q, 0u, se0));
                        v_min_n = min(v_min_n, ogc_pack_normal(sb, r_q, sn));
                        ogc_bound_slip_edge(se0, se1, n_v, v, sb, r_q, -sn);
                    }
                }
                continue;
            }
            let a = pos_r_cd[ti0].xyz;
            let b = pos_r_cd[ti1].xyz;
            let c = pos_r_cd[ti2].xyz;

            let n_raw = cross(b - a, c - a);
            let n_len_sq = dot(n_raw, n_raw);
            if (n_len_sq < 1e-22) {
                continue;
            }
            let p_num = dot(p - a, n_raw);
            if (p_num * p_num > r_q_plane_sq * n_len_sq) {
                continue;
            }

            let cp_res = closest_point_on_triangle(p, a, b, c);
            let r = p - cp_res[0];
            let dist_sq = dot(r, r);
            if (dist_sq >= r_q_sq) {
                continue;
            }
            let bary = cp_res[1];

            var eff_d = d_contact;
            let t_piece = bitcast<i32>(prim_geom_r_cd[tb + 3u]);
            if (vp == t_piece) {
                let thresh = d_contact * 3.0;
                let uva = get_vert_rest_uv(ti0);
                let uvb = get_vert_rest_uv(ti1);
                let uvc = get_vert_rest_uv(ti2);
                let uv_min = min(min(uva, uvb), uvc) - vec2<f32>(thresh);
                let uv_max = max(max(uva, uvb), uvc) + vec2<f32>(thresh);
                if (v_uv.x >= uv_min.x && v_uv.x <= uv_max.x && v_uv.y >= uv_min.y && v_uv.y <= uv_max.y) {
                    let rd2 = dist_sq_point_tri_2d(v_uv, uva, uvb, uvc);
                    let min_rd = d_contact * 1.25;
                    if (rd2 <= min_rd * min_rd) {
                        continue;
                    }
                    if (rd2 < thresh * thresh) {
                        let t_r = (sqrt(rd2) - min_rd) / (thresh - min_rd);
                        eff_d = max(d_contact * t_r, 1e-4);
                    }
                }
            }

            var is_hinge = false;
            if (excl_s < excl_e) {
                let a_in_excl = excl_contains_cd(excl_data_base, excl_s, excl_e, wga);
                let b_in_excl = excl_contains_cd(excl_data_base, excl_s, excl_e, wgb);
                let c_in_excl = excl_contains_cd(excl_data_base, excl_s, excl_e, wgc);
                is_hinge = a_in_excl || b_in_excl || c_in_excl;
                if (is_hinge) {
                    if ((bary.x <= 1e-4 || a_in_excl)
                        && (bary.y <= 1e-4 || b_in_excl)
                        && (bary.z <= 1e-4 || c_in_excl))
                    {
                        // Closest point inside an edge whose two ends both neighbour the vertex.
                        let on = vec3<bool>(bary.x > 1e-4, bary.y > 1e-4, bary.z > 1e-4);
                        let sd_sq = dist_sq;
                        if (use_ogc_cd && u32(on.x) + u32(on.y) + u32(on.z) == 2u && sd_sq > 1e-14) {
                            let se0 = select(ti1, ti0, on.x);
                            let se1 = select(ti1, ti2, on.z);
                            let sr = r;
                            let sd = sqrt(sd_sq);
                            let sb = max(OGC_GAMMA_F32 * sd, 1e-5);
                            let sn = sr / sd;
                            v_min_b = min(v_min_b, bitcast<u32>(sb));
                            v_min_p = min(v_min_p, ogc_pack_partner(sb, r_q, 0u, se0));
                            v_min_n = min(v_min_n, ogc_pack_normal(sb, r_q, sn));
                            ogc_bound_slip_edge(se0, se1, n_v, v, sb, r_q, -sn);
                        }
                        continue;
                    }
                    var hd_sq = 1e30;
                    if (a_in_excl) { let d = p - a; hd_sq = min(hd_sq, dot(d, d)); }
                    if (b_in_excl) { let d = p - b; hd_sq = min(hd_sq, dot(d, d)); }
                    if (c_in_excl) { let d = p - c; hd_sq = min(hd_sq, dot(d, d)); }
                    let hd = sqrt(hd_sq);
                    if (hd < eff_d * 2.0) {
                        eff_d = min(eff_d, max(hd * 0.45, 2e-4));
                    }
                }
            }

            let n_unit = n_raw * inverseSqrt(n_len_sq);
            let plane_sep = dot(r, n_unit);
            let tan_sq = max(dist_sq - plane_sep * plane_sep, 0.0);

            let dist = sqrt(dist_sq);
            var vt_b_bits = init_b_bits;
            if (use_ogc_cd) {
                // Approach bound from the true distance; the other directions keep a floor
                // (see `OgcState::record_primary`).
                let b_val = max(OGC_GAMMA_F32 * dist, 1e-5);
                let b_bits = bitcast<u32>(b_val);
                vt_b_bits = bitcast<u32>(max(OGC_GAMMA_F32 * max(dist, d_contact * 0.25), 1e-5));
                let r_dir = select(select(-n_unit, n_unit, plane_sep >= 0.0), r / dist, dist > 1e-7);
                let rn_dot = dot(r_dir, n_unit);
                let n_pair = select(r_dir, select(-n_unit, n_unit, rn_dot >= 0.0), abs(rn_dot) > 0.90);
                let p_n_v = ogc_pack_normal(b_val, r_q, n_pair);
                let p_n_t = ogc_pack_normal(b_val, r_q, -n_pair);
                v_min_b = min(v_min_b, b_bits);
                v_min_p = min(v_min_p, ogc_pack_partner(b_val, r_q, 1u, m));
                v_min_n = min(v_min_n, p_n_v);
                let p_v = ogc_pack_partner(b_val, r_q, 0u, v);
                atomicMin(&ogc_state_cd[OGC_OFF_BOUNDS + ti0], b_bits);
                atomicMin(&ogc_state_cd[OGC_OFF_BOUNDS + ti1], b_bits);
                atomicMin(&ogc_state_cd[OGC_OFF_BOUNDS + ti2], b_bits);
                atomicMin(&ogc_state_cd[OGC_OFF_BOUNDS + n_v + ti0], p_v);
                atomicMin(&ogc_state_cd[OGC_OFF_BOUNDS + n_v + ti1], p_v);
                atomicMin(&ogc_state_cd[OGC_OFF_BOUNDS + n_v + ti2], p_v);
                atomicMin(&ogc_state_cd[OGC_OFF_BOUNDS + 2u * n_v + ti0], p_n_t);
                atomicMin(&ogc_state_cd[OGC_OFF_BOUNDS + 2u * n_v + ti1], p_n_t);
                atomicMin(&ogc_state_cd[OGC_OFF_BOUNDS + 2u * n_v + ti2], p_n_t);
            }

            let t = prim_geom_r_cd[tb + 7u];
            let tan_init_sq = (d_contact * 1.5) * (d_contact * 1.5);
            let tan_keep = max(d_contact * 3.0, r_q * 0.55);
            let tan_keep_sq = tan_keep * tan_keep;
            if (tan_sq > tan_keep_sq) {
                if (use_ogc_cd) {
                    v_min_nc = min(v_min_nc, vt_b_bits);
                    atomicMin(&ogc_state_cd[OGC_OFF_BOUNDS + 3u * n_v + ti0], vt_b_bits);
                    atomicMin(&ogc_state_cd[OGC_OFF_BOUNDS + 3u * n_v + ti1], vt_b_bits);
                    atomicMin(&ogc_state_cd[OGC_OFF_BOUNDS + 3u * n_v + ti2], vt_b_bits);
                    atomicMin(&ogc_state_cd[OGC_OFF_BOUNDS + 4u * n_v + ti0], vt_b_bits);
                    atomicMin(&ogc_state_cd[OGC_OFF_BOUNDS + 4u * n_v + ti1], vt_b_bits);
                    atomicMin(&ogc_state_cd[OGC_OFF_BOUNDS + 4u * n_v + ti2], vt_b_bits);
                }
                continue;
            }
            var prev_side = 0i;
            if (prev_cnt > 0u) {
                for (var ps = 0u; ps < prev_cnt; ps = ps + 1u) {
                    let entry = wg_cd_prev[ps * 32u + lane];
                    if ((entry >> 2u) == t) {
                        prev_side = select(-1i, 1i, (entry & 3u) == 2u);
                        break;
                    }
                }
            }
            var side = 0i;
            let geo_side = select(-1i, 1i, plane_sep >= 0.0);
            if (prev_side != 0i) {
                if (use_ogc_cd && prev_side != geo_side) {
                    if (tan_sq <= tan_init_sq) { side = geo_side; }
                } else {
                    side = prev_side;
                }
            } else if (tan_sq <= tan_init_sq) {
                side = geo_side;
            }
            if (side == 0i) {
                if (use_ogc_cd) {
                    v_min_nc = min(v_min_nc, vt_b_bits);
                    atomicMin(&ogc_state_cd[OGC_OFF_BOUNDS + 3u * n_v + ti0], vt_b_bits);
                    atomicMin(&ogc_state_cd[OGC_OFF_BOUNDS + 3u * n_v + ti1], vt_b_bits);
                    atomicMin(&ogc_state_cd[OGC_OFF_BOUNDS + 3u * n_v + ti2], vt_b_bits);
                    atomicMin(&ogc_state_cd[OGC_OFF_BOUNDS + 4u * n_v + ti0], vt_b_bits);
                    atomicMin(&ogc_state_cd[OGC_OFF_BOUNDS + 4u * n_v + ti1], vt_b_bits);
                    atomicMin(&ogc_state_cd[OGC_OFF_BOUNDS + 4u * n_v + ti2], vt_b_bits);
                }
                continue;
            }

            let packed = (t << 2u) | select(1u, 2u, side > 0i);
            if (n_next < VT_SIDE_SLOTS) {
                side_mem_all_rw[vt_scr_base + n_next * 2u] = packed;
                side_mem_all_rw[vt_scr_base + n_next * 2u + 1u] = bitcast<u32>(dist);
                if (dist > worst_d || (dist == worst_d && t > worst_t)) {
                    worst_k = n_next;
                    worst_d = dist;
                    worst_t = t;
                }
                n_next = n_next + 1u;
            } else if (dist < worst_d || (dist == worst_d && t < worst_t)) {
                side_mem_all_rw[vt_scr_base + worst_k * 2u] = packed;
                side_mem_all_rw[vt_scr_base + worst_k * 2u + 1u] = bitcast<u32>(dist);
                worst_k = 0u;
                worst_d = bitcast<f32>(side_mem_all_rw[vt_scr_base + 1u]);
                worst_t = side_mem_all_rw[vt_scr_base] >> 2u;
                for (var k = 1u; k < VT_SIDE_SLOTS; k = k + 1u) {
                    let kd = bitcast<f32>(side_mem_all_rw[vt_scr_base + k * 2u + 1u]);
                    let kt = side_mem_all_rw[vt_scr_base + k * 2u] >> 2u;
                    if (kd > worst_d || (kd == worst_d && kt > worst_t)) {
                        worst_k = k;
                        worst_d = kd;
                        worst_t = kt;
                    }
                }
            }

            if (dist <= eff_d * 5.2) {
                let slot = atomicAdd(&ogc_state_cd[OGC_OFF_CAND_CNT], 1u);
                if (slot < u_cd.max_contacts) {
                    cands_rw_cd[slot] = ContactCandidateGpu(
                        v, ti0, ti1, ti2,
                        v, t, 0u, side,
                        0.0, 0.0, 0.0, eff_d,
                    );
                }
            } else if (use_ogc_cd) {
                v_min_nc = min(v_min_nc, vt_b_bits);
                atomicMin(&ogc_state_cd[OGC_OFF_BOUNDS + 3u * n_v + ti0], vt_b_bits);
                atomicMin(&ogc_state_cd[OGC_OFF_BOUNDS + 3u * n_v + ti1], vt_b_bits);
                atomicMin(&ogc_state_cd[OGC_OFF_BOUNDS + 3u * n_v + ti2], vt_b_bits);
                atomicMin(&ogc_state_cd[OGC_OFF_BOUNDS + 4u * n_v + ti0], vt_b_bits);
                atomicMin(&ogc_state_cd[OGC_OFF_BOUNDS + 4u * n_v + ti1], vt_b_bits);
                atomicMin(&ogc_state_cd[OGC_OFF_BOUNDS + 4u * n_v + ti2], vt_b_bits);
            }
        }

        if (use_ogc_cd && v_min_b < init_b_bits) {
            atomicMin(&ogc_state_cd[OGC_OFF_BOUNDS + v], v_min_b);
            atomicMin(&ogc_state_cd[OGC_OFF_BOUNDS + n_v + v], v_min_p);
            atomicMin(&ogc_state_cd[OGC_OFF_BOUNDS + 2u * n_v + v], v_min_n);
            if (v_min_nc < init_b_bits) {
                atomicMin(&ogc_state_cd[OGC_OFF_BOUNDS + 3u * n_v + v], v_min_nc);
                atomicMin(&ogc_state_cd[OGC_OFF_BOUNDS + 4u * n_v + v], v_min_nc);
            }
        }

        if (n_next > 0u || has_prev_any) {
            for (var s = 0u; s < n_next; s = s + 1u) {
                side_mem_all_rw[vt_tile + s * 32u] = side_mem_all_rw[vt_scr_base + s * 2u];
            }
            if (n_next < VT_SIDE_SLOTS) {
                side_mem_all_rw[vt_tile + n_next * 32u] = 0u;
            }
        }
        return;
    }

    // Edge-Edge path (pure EE workgroups, 1 warp = 1 WG, golden-ratio strided across Morton warps!)
    let e_wgs = (n_e + 31u) / 32u;
    let e_wg_raw = wgid.x - v_wgs;
    if (e_wg_raw >= e_wgs) { return; }
    let e_stride = bitcast<u32>(u_cd.lbvh_qscale.w);
    let e_wg = (e_wg_raw * e_stride) % e_wgs;
    let e_li = e_wg * 32u + lane;
    if (e_li >= n_e) { return; }

    let edge_geom_base = n_t * 8u;
    let eba = edge_geom_base + e_li * 12u;
    let ea = prim_geom_r_cd[eba + 9u];
    let a_v0 = prim_geom_r_cd[eba + 0u];
    let a_v1 = prim_geom_r_cd[eba + 1u];
    let a_wg0 = prim_geom_r_cd[eba + 2u];
    let a_wg1 = prim_geom_r_cd[eba + 3u];
    let a_piece = bitcast<i32>(prim_geom_r_cd[eba + 8u]);

    let p0 = pos_r_cd[a_v0].xyz;
    let p1 = pos_r_cd[a_v1].xyz;
    let r_q = u_cd.r_query;
    let r_q_sq = r_q * r_q;
    let half_pad = vec3<f32>(0.5 * r_q * 1.0001 + 1e-6);
    let amn = min(p0, p1) - half_pad;
    let amx = max(p0, p1) + half_pad;
    let use_ogc_cd = (u_cd.ogc_flags & 1u) != 0u;
    let init_b_bits = bitcast<u32>(max(OGC_GAMMA_F32 * r_q, 1e-5));
    var a_min_b = init_b_bits;
    var a_min_p = 0xFFFFFFFFu;
    var a_min_n = 0xFFFFFFFFu;
    var a_min_nc = init_b_bits;

    let n_v32 = v_wgs * 32u;
    let n_e32 = ((n_e + 31u) / 32u) * 32u;
    let ee_tile = n_v32 * VT_SIDE_SLOTS + e_wg * (EE_SIDE_SLOTS * 64u) + lane;
    let ee_scr_base = n_v32 * VT_SIDE_SLOTS + n_e32 * (EE_SIDE_SLOTS * 2u) + n_v * (VT_SIDE_SLOTS * 2u) + e_li * (EE_SIDE_SLOTS * 3u);
    var prev_cnt = 0u;
    let ek0 = side_mem_all_rw[ee_tile];
    if (ek0 != 0u) {
        wg_cd_prev[lane] = ek0;
        prev_cnt = 1u;
        for (var ps = 1u; ps < EE_SIDE_SLOTS; ps = ps + 1u) {
            let ek = side_mem_all_rw[ee_tile + ps * 64u];
            if (ek == 0u) { break; }
            wg_cd_prev[ps * 32u + lane] = ek;
            prev_cnt = ps + 1u;
        }
    }
    let has_prev_any = prev_cnt > 0u;

    let d_contact = u_cd.d_contact;
    let tri_node_cnt = lbvh_node_count(n_t);
    let e_total = lbvh_node_count(n_e);
    let qa_lo = lbvh_quant_lo(amn, u_cd.lbvh_qmin.xyz, u_cd.lbvh_qscale.xyz);
    let qa_hi = lbvh_quant_hi(amx, u_cd.lbvh_qmin.xyz, u_cd.lbvh_qscale.xyz);

    var n_next = 0u;
    var worst_k = 0u;
    var worst_d = -1.0;
    var worst_key = 0u;
    var node = 0u;
    while (node < e_total) {
        let nd = lbvh_nodes_r_cd[tri_node_cnt + node];
        let hit = qa_hi.x >= (nd.x & 0xFFFFu) && qa_lo.x <= (nd.y >> 16u)
            && qa_hi.y >= (nd.x >> 16u) && qa_lo.y <= (nd.z & 0xFFFFu)
            && qa_hi.z >= (nd.y & 0xFFFFu) && qa_lo.z <= (nd.z >> 16u);
        let is_leaf = (nd.w & 0x80000000u) != 0u;
        if (!hit) {
            node = select(nd.w, node + 1u, is_leaf);
            continue;
        }
        node = node + 1u;
        if (!is_leaf) {
            continue;
        }
        let m = nd.w & 0x7FFFFFFFu;
        let ebb = edge_geom_base + m * 12u;
        let eb = prim_geom_r_cd[ebb + 9u];
        if (eb <= ea) { continue; }

        let b_wg0 = prim_geom_r_cd[ebb + 2u];
        let b_wg1 = prim_geom_r_cd[ebb + 3u];
        if (a_wg0 == b_wg0 || a_wg0 == b_wg1 || a_wg1 == b_wg0 || a_wg1 == b_wg1) {
            continue;
        }

        let b_v0 = prim_geom_r_cd[ebb + 0u];
        let b_v1 = prim_geom_r_cd[ebb + 1u];
        let q0 = pos_r_cd[b_v0].xyz;
        let q1 = pos_r_cd[b_v1].xyz;

        let ss = closest_points_segments(p0, p1, q0, q1);
        if (ss.s <= 0.01 || ss.s >= 0.99 || ss.r <= 0.01 || ss.r >= 0.99) {
            continue;
        }
        let diff = ss.ca - ss.cb;
        let dist_sq = dot(diff, diff);
        if (dist_sq >= r_q_sq) {
            continue;
        }

        var eff_d = d_contact;
        let b_piece = bitcast<i32>(prim_geom_r_cd[ebb + 8u]);
        if (a_piece == b_piece) {
            let a_u0 = bitcast<f32>(prim_geom_r_cd[eba + 4u]);
            let a_rv0 = bitcast<f32>(prim_geom_r_cd[eba + 5u]);
            let a_u1 = bitcast<f32>(prim_geom_r_cd[eba + 6u]);
            let a_rv1 = bitcast<f32>(prim_geom_r_cd[eba + 7u]);
            let b_u0 = bitcast<f32>(prim_geom_r_cd[ebb + 4u]);
            let b_rv0 = bitcast<f32>(prim_geom_r_cd[ebb + 5u]);
            let b_u1 = bitcast<f32>(prim_geom_r_cd[ebb + 6u]);
            let b_rv1 = bitcast<f32>(prim_geom_r_cd[ebb + 7u]);
            let thresh = d_contact * 3.0;
            let a_umin = min(a_u0, a_u1) - thresh;
            let a_umax = max(a_u0, a_u1) + thresh;
            let a_vmin = min(a_rv0, a_rv1) - thresh;
            let a_vmax = max(a_rv0, a_rv1) + thresh;
            let b_umin = min(b_u0, b_u1);
            let b_umax = max(b_u0, b_u1);
            let b_vmin = min(b_rv0, b_rv1);
            let b_vmax = max(b_rv0, b_rv1);
            if (a_umax >= b_umin && a_umin <= b_umax && a_vmax >= b_vmin && a_vmin <= b_vmax) {
                let rd2 = dist_sq_seg_seg_2d(
                    vec2<f32>(a_u0, a_rv0),
                    vec2<f32>(a_u1, a_rv1),
                    vec2<f32>(b_u0, b_rv0),
                    vec2<f32>(b_u1, b_rv1),
                );
                let min_rd = d_contact * 1.25;
                if (rd2 <= min_rd * min_rd) {
                    continue;
                }
                if (rd2 < thresh * thresh) {
                    let t_r = (sqrt(rd2) - min_rd) / (thresh - min_rd);
                    eff_d = max(d_contact * t_r, 1e-4);
                }
            }
        }

        let excl_off_base = n_v * 6u;
        let excl_data_base = n_v * 7u + 1u;
        let s0 = u32(vert_cmeta_cd[excl_off_base + a_v0]);
        let e0 = u32(vert_cmeta_cd[excl_off_base + a_v0 + 1u]);
        let s1 = u32(vert_cmeta_cd[excl_off_base + a_v1]);
        let e1 = u32(vert_cmeta_cd[excl_off_base + a_v1 + 1u]);
        let wgb0 = i32(b_wg0);
        let wgb1 = i32(b_wg1);
        let a0_b0 = excl_contains_cd(excl_data_base, s0, e0, wgb0);
        let a0_b1 = excl_contains_cd(excl_data_base, s0, e0, wgb1);
        let a1_b0 = excl_contains_cd(excl_data_base, s1, e1, wgb0);
        let a1_b1 = excl_contains_cd(excl_data_base, s1, e1, wgb1);
        let a0_excl = a0_b0 || a0_b1;
        let a1_excl = a1_b0 || a1_b1;
        let b0_excl = a0_b0 || a1_b0;
        let b1_excl = a0_b1 || a1_b1;
        let is_hinge = a0_excl || a1_excl;
        if (is_hinge) {
            var hd_sq = 1e30;
            if (a0_excl) { let d = ss.ca - p0; hd_sq = min(hd_sq, dot(d, d)); }
            if (a1_excl) { let d = ss.ca - p1; hd_sq = min(hd_sq, dot(d, d)); }
            if (b0_excl) { let d = ss.cb - q0; hd_sq = min(hd_sq, dot(d, d)); }
            if (b1_excl) { let d = ss.cb - q1; hd_sq = min(hd_sq, dot(d, d)); }
            let hd = sqrt(hd_sq);
            if (hd < eff_d * 2.0) {
                eff_d = min(eff_d, max(hd * 0.45, 2e-4));
            }
        }

        var has_prev = false;
        var prev_sn = vec3<f32>(0.0);
        let target_key = eb + 1u;
        if (prev_cnt > 0u) {
            for (var ps = 0u; ps < prev_cnt; ps = ps + 1u) {
                if (wg_cd_prev[ps * 32u + lane] == target_key) {
                    has_prev = true;
                    prev_sn = unpack_oct_normal_f32(bitcast<f32>(side_mem_all_rw[ee_tile + ps * 64u + 32u]));
                    break;
                }
            }
        }

        let cand_reach = eff_d * 5.2;
        var dist = 0.0;
        var sn = vec3<f32>(0.0);
        var has_sn = false;
        if (!has_prev && dist_sq > cand_reach * cand_reach) {
            dist = sqrt(dist_sq);
        } else {
            let ee_res = ee_signed_distance_gpu(p0, p1, q0, q1, prev_sn);
            if (!ee_res.valid) {
                continue;
            }
            dist = ee_res.dist;
            sn = ee_res.sn;
            has_sn = true;
        }

        var ee_b_bits = init_b_bits;
        if (use_ogc_cd) {
            // `dist` is signed: an already crossed pair keeps the floor so it can move back out.
            let b_floor = max(OGC_GAMMA_F32 * max(dist, d_contact * 0.25), 1e-5);
            let b_val = select(b_floor, max(OGC_GAMMA_F32 * dist, 1e-5), dist > 0.0);
            let b_bits = bitcast<u32>(b_val);
            ee_b_bits = bitcast<u32>(b_floor);
            let diff_len = sqrt(dist_sq);
            let n_pair = select(select(vec3<f32>(0.0, 1.0, 0.0), sn, has_sn), diff / diff_len, diff_len > 1e-7);
            let p_n_a = ogc_pack_normal(b_val, r_q, n_pair);
            let p_n_b = ogc_pack_normal(b_val, r_q, -n_pair);
            a_min_b = min(a_min_b, b_bits);
            a_min_p = min(a_min_p, ogc_pack_partner(b_val, r_q, 2u, m));
            a_min_n = min(a_min_n, p_n_a);
            let p_a = ogc_pack_partner(b_val, r_q, 2u, e_li);
            atomicMin(&ogc_state_cd[OGC_OFF_BOUNDS + b_v0], b_bits);
            atomicMin(&ogc_state_cd[OGC_OFF_BOUNDS + b_v1], b_bits);
            atomicMin(&ogc_state_cd[OGC_OFF_BOUNDS + n_v + b_v0], p_a);
            atomicMin(&ogc_state_cd[OGC_OFF_BOUNDS + n_v + b_v1], p_a);
            atomicMin(&ogc_state_cd[OGC_OFF_BOUNDS + 2u * n_v + b_v0], p_n_b);
            atomicMin(&ogc_state_cd[OGC_OFF_BOUNDS + 2u * n_v + b_v1], p_n_b);
        }

        if (!has_sn) {
            if (use_ogc_cd) {
                a_min_nc = min(a_min_nc, ee_b_bits);
                atomicMin(&ogc_state_cd[OGC_OFF_BOUNDS + 3u * n_v + b_v0], ee_b_bits);
                atomicMin(&ogc_state_cd[OGC_OFF_BOUNDS + 3u * n_v + b_v1], ee_b_bits);
                atomicMin(&ogc_state_cd[OGC_OFF_BOUNDS + 4u * n_v + b_v0], ee_b_bits);
                atomicMin(&ogc_state_cd[OGC_OFF_BOUNDS + 4u * n_v + b_v1], ee_b_bits);
            }
            continue;
        }

        let oct_bits = bitcast<u32>(pack_oct_normal_f32(sn));
        if (n_next < EE_SIDE_SLOTS) {
            side_mem_all_rw[ee_scr_base + n_next * 3u] = target_key;
            side_mem_all_rw[ee_scr_base + n_next * 3u + 1u] = oct_bits;
            side_mem_all_rw[ee_scr_base + n_next * 3u + 2u] = bitcast<u32>(dist);
            if (dist > worst_d || (dist == worst_d && target_key > worst_key)) {
                worst_k = n_next;
                worst_d = dist;
                worst_key = target_key;
            }
            n_next = n_next + 1u;
        } else if (dist < worst_d || (dist == worst_d && target_key < worst_key)) {
            side_mem_all_rw[ee_scr_base + worst_k * 3u] = target_key;
            side_mem_all_rw[ee_scr_base + worst_k * 3u + 1u] = oct_bits;
            side_mem_all_rw[ee_scr_base + worst_k * 3u + 2u] = bitcast<u32>(dist);
            worst_k = 0u;
            worst_d = bitcast<f32>(side_mem_all_rw[ee_scr_base + 2u]);
            worst_key = side_mem_all_rw[ee_scr_base];
            for (var k = 1u; k < EE_SIDE_SLOTS; k = k + 1u) {
                let kd = bitcast<f32>(side_mem_all_rw[ee_scr_base + k * 3u + 2u]);
                let kk = side_mem_all_rw[ee_scr_base + k * 3u];
                if (kd > worst_d || (kd == worst_d && kk > worst_key)) {
                    worst_k = k;
                    worst_d = kd;
                    worst_key = kk;
                }
            }
        }

        if (dist <= cand_reach) {
            let slot = atomicAdd(&ogc_state_cd[OGC_OFF_CAND_CNT], 1u);
            if (slot < u_cd.max_contacts) {
                cands_rw_cd[slot] = ContactCandidateGpu(
                    a_v0, a_v1, b_v0, b_v1,
                    0x80000000u | ea, eb, 1u, 0i,
                    sn.x, sn.y, sn.z, eff_d,
                );
            }
        } else if (use_ogc_cd) {
            a_min_nc = min(a_min_nc, ee_b_bits);
            atomicMin(&ogc_state_cd[OGC_OFF_BOUNDS + 3u * n_v + b_v0], ee_b_bits);
            atomicMin(&ogc_state_cd[OGC_OFF_BOUNDS + 3u * n_v + b_v1], ee_b_bits);
            atomicMin(&ogc_state_cd[OGC_OFF_BOUNDS + 4u * n_v + b_v0], ee_b_bits);
            atomicMin(&ogc_state_cd[OGC_OFF_BOUNDS + 4u * n_v + b_v1], ee_b_bits);
        }
    }

    if (use_ogc_cd && a_min_b < init_b_bits) {
        atomicMin(&ogc_state_cd[OGC_OFF_BOUNDS + a_v0], a_min_b);
        atomicMin(&ogc_state_cd[OGC_OFF_BOUNDS + a_v1], a_min_b);
        atomicMin(&ogc_state_cd[OGC_OFF_BOUNDS + n_v + a_v0], a_min_p);
        atomicMin(&ogc_state_cd[OGC_OFF_BOUNDS + n_v + a_v1], a_min_p);
        atomicMin(&ogc_state_cd[OGC_OFF_BOUNDS + 2u * n_v + a_v0], a_min_n);
        atomicMin(&ogc_state_cd[OGC_OFF_BOUNDS + 2u * n_v + a_v1], a_min_n);
        if (a_min_nc < init_b_bits) {
            atomicMin(&ogc_state_cd[OGC_OFF_BOUNDS + 3u * n_v + a_v0], a_min_nc);
            atomicMin(&ogc_state_cd[OGC_OFF_BOUNDS + 3u * n_v + a_v1], a_min_nc);
            atomicMin(&ogc_state_cd[OGC_OFF_BOUNDS + 4u * n_v + a_v0], a_min_nc);
            atomicMin(&ogc_state_cd[OGC_OFF_BOUNDS + 4u * n_v + a_v1], a_min_nc);
        }
    }

    if (n_next > 0u || has_prev_any) {
        for (var s = 0u; s < n_next; s = s + 1u) {
            side_mem_all_rw[ee_tile + s * 64u] = side_mem_all_rw[ee_scr_base + s * 3u];
            side_mem_all_rw[ee_tile + s * 64u + 32u] = side_mem_all_rw[ee_scr_base + s * 3u + 1u];
        }
        if (n_next < EE_SIDE_SLOTS) {
            side_mem_all_rw[ee_tile + n_next * 64u] = 0u;
        }
    }
}

fn ogc_update_asym_bound(u: u32, n_v: u32, n_safe: vec3<f32>, b_k: f32) {
    let packed_n = atomicLoad(&ogc_state_cd[OGC_OFF_BOUNDS + 2u * n_v + u]);
    if (packed_n == 0xFFFFFFFFu) { return; }
    let n0 = ogc_unpack_normal(packed_n);
    let b0 = bitcast<f32>(atomicLoad(&ogc_state_cd[OGC_OFF_BOUNDS + u]));
    let c = dot(n0, n_safe);
    let abs_c = abs(c);
    let sin_t = sqrt(max(1.0 - abs_c * abs_c, 0.0));
    if (c < -0.25) {
        let denom = abs_c + sin_t;
        let b_pos_k = max(b_k / denom, 0.70710678 * b0);
        atomicMin(&ogc_state_cd[OGC_OFF_BOUNDS + 3u * n_v + u], bitcast<u32>(b_pos_k));
        if (abs_c <= 0.94) {
            atomicMin(&ogc_state_cd[OGC_OFF_BOUNDS + 4u * n_v + u], bitcast<u32>(b_pos_k));
        }
    } else if (c < -0.05) {
        let b_pos_k = max((0.25 * b_k) / (-c), b0);
        let b_tan_k = max((0.75 * b_k) / max(sin_t, 1e-3), 0.70710678 * b0);
        atomicMin(&ogc_state_cd[OGC_OFF_BOUNDS + 3u * n_v + u], bitcast<u32>(b_pos_k));
        atomicMin(&ogc_state_cd[OGC_OFF_BOUNDS + 4u * n_v + u], bitcast<u32>(b_tan_k));
    } else if (abs_c <= 0.94) {
        let b_tan_k = max((b_k - b0 * max(c, 0.0)) / max(sin_t, 1e-3), 0.70710678 * b0);
        atomicMin(&ogc_state_cd[OGC_OFF_BOUNDS + 4u * n_v + u], bitcast<u32>(b_tan_k));
    }
}

@compute @workgroup_size(64)
fn ogc_compute_asym_bounds(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) num_wgs: vec3<u32>,
) {
    if ((u_cd.ogc_flags & 1u) == 0u) { return; }
    if ((d_arg.flags & 1u) != 0u && atomicLoad(&ogc_state_cd[OGC_OFF_REDET_ACTIVE]) == 0u) {
        return;
    }
    let n_v = u_cd.num_verts;
    let n_cand = min(atomicLoad(&ogc_state_cd[OGC_OFF_CAND_CNT]), u_cd.max_contacts);
    if (n_cand == 0u) { return; }
    let d_contact = u_cd.d_contact;
    let stride = num_wgs.x * 64u;

    for (var ci = gid.x; ci < n_cand; ci = ci + stride) {
        let cand = cands_rw_cd[ci];
        if (cand.kind == 0u) {
            let p = pos_r_cd[cand.v0].xyz;
            let a = pos_r_cd[cand.v1].xyz;
            let b = pos_r_cd[cand.v2].xyz;
            let c = pos_r_cd[cand.v3].xyz;
            let n_raw = cross(b - a, c - a);
            let n_len_sq = dot(n_raw, n_raw);
            if (n_len_sq < 1e-22) { continue; }
            let n_unit = n_raw * inverseSqrt(n_len_sq);
            let cp = closest_point_on_triangle(p, a, b, c);
            let r = p - cp[0];
            let dist = length(r);
            let b_k = max(OGC_GAMMA_F32 * max(dist, d_contact * 0.25), 1e-5);
            let r_dir = select(select(-n_unit, n_unit, dot(p - a, n_unit) >= 0.0), r / dist, dist > 1e-7);
            let rn_dot = dot(r_dir, n_unit);
            let n_k = select(r_dir, select(-n_unit, n_unit, rn_dot >= 0.0), abs(rn_dot) > 0.90);
            ogc_update_asym_bound(cand.v0, n_v, n_k, b_k);
            ogc_update_asym_bound(cand.v1, n_v, -n_k, b_k);
            ogc_update_asym_bound(cand.v2, n_v, -n_k, b_k);
            ogc_update_asym_bound(cand.v3, n_v, -n_k, b_k);
        } else {
            let p0 = pos_r_cd[cand.v0].xyz;
            let p1 = pos_r_cd[cand.v1].xyz;
            let q0 = pos_r_cd[cand.v2].xyz;
            let q1 = pos_r_cd[cand.v3].xyz;
            let ss = closest_points_segments(p0, p1, q0, q1);
            let diff = ss.ca - ss.cb;
            let dist = length(diff);
            let b_k = max(OGC_GAMMA_F32 * max(dist, d_contact * 0.25), 1e-5);
            let n_k = select(vec3<f32>(cand.snx, cand.sny, cand.snz), diff / dist, dist > 1e-7);
            ogc_update_asym_bound(cand.v0, n_v, n_k, b_k);
            ogc_update_asym_bound(cand.v1, n_v, n_k, b_k);
            ogc_update_asym_bound(cand.v2, n_v, -n_k, b_k);
            ogc_update_asym_bound(cand.v3, n_v, -n_k, b_k);
        }
    }
}

// ============================================================================
// PASS 7B: Multi-WG Detection-Only CSR Build + Non-Atomic Shell Sort + In-Place Refresh
//   CSR buffer layout (n_pad = align256(num_verts)):
//     [0 .. n_pad):                 counts[v] (zeroed in lbvh_refit_bottom!)
//     [n_pad .. 2*n_pad + 1):       starts[0..=n_pad]
//     [2*n_pad + 1 .. 3*n_pad + 1): cursor[v]
//     [3*n_pad + 1]:                n_cand = min(OGC_OFF_CAND_CNT, max_contacts)
//     [3*n_pad + 2]:                n_active_verts
//     [3*n_pad + 3 .. 4*n_pad + 3): active_verts[0..n_active_verts)
//     [4*n_pad + 3 .. ):            entries[0..4*n_cand) packed as (ci << 2) | k
// ============================================================================
@group(0) @binding(0) var<uniform> u_cb: SimUniforms;
@group(0) @binding(1) var<storage, read> cands_r_cb: array<ContactCandidateGpu>;
@group(0) @binding(2) var<storage, read_write> csr_rw_cb: array<atomic<u32>>;
@group(0) @binding(3) var<storage, read> ogc_state_r_cb: array<u32>;

@compute @workgroup_size(64)
fn csr_count_cands(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) num_wgs: vec3<u32>,
) {
    if ((d_arg.flags & 1u) != 0u && ogc_state_r_cb[OGC_OFF_REDET_ACTIVE] == 0u) { return; }
    let n_v = u_cb.num_verts;
    let n_pad = max(((n_v + 255u) / 256u) * 256u, 256u);
    let n_cand = min(ogc_state_r_cb[OGC_OFF_CAND_CNT], u_cb.max_contacts);
    if (gid.x == 0u) {
        atomicStore(&csr_rw_cb[3u * n_pad + 1u], n_cand);
        atomicStore(&csr_rw_cb[3u * n_pad + 2u], 0u);
    }
    if (n_cand == 0u) { return; }
    let stride = num_wgs.x * 64u;
    for (var ci = gid.x; ci < n_cand; ci = ci + stride) {
        let cand = cands_r_cb[ci];
        atomicAdd(&csr_rw_cb[cand.v0], 1u);
        atomicAdd(&csr_rw_cb[cand.v1], 1u);
        atomicAdd(&csr_rw_cb[cand.v2], 1u);
        atomicAdd(&csr_rw_cb[cand.v3], 1u);
    }
}

var<workgroup> wg_csr_scan: array<u32, 256>;
var<workgroup> wg_csr_act: array<u32, 256>;
var<workgroup> wg_csr_ncand: u32;

@compute @workgroup_size(256)
fn csr_scan_1wg(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let n_v = u_cb.num_verts;
    let n_pad = max(((n_v + 255u) / 256u) * 256u, 256u);
    let starts_off = n_pad;
    let cursor_off = 2u * n_pad + 1u;
    let off_n_cand = 3u * n_pad + 1u;
    let off_n_active = 3u * n_pad + 2u;
    let active_off = 3u * n_pad + 3u;

    if (tid == 0u) {
        let skip = (d_arg.flags & 1u) != 0u && ogc_state_r_cb[OGC_OFF_REDET_ACTIVE] == 0u;
        wg_csr_ncand = select(atomicLoad(&csr_rw_cb[off_n_cand]), 0u, skip);
    }
    let n_cand = workgroupUniformLoad(&wg_csr_ncand);
    if (n_cand == 0u) { return; }

    var deg_carry = 0u;
    var act_carry = 0u;
    for (var blk = 0u; blk < n_pad; blk = blk + 256u) {
        let v = blk + tid;
        let val = select(0u, atomicLoad(&csr_rw_cb[v]), v < n_v);
        let is_act = select(0u, 1u, val > 0u);
        wg_csr_scan[tid] = val;
        wg_csr_act[tid] = is_act;
        workgroupBarrier();

        var offset = 1u;
        for (var s = 0u; s < 8u; s = s + 1u) {
            var add_d = 0u;
            var add_a = 0u;
            if (tid >= offset) {
                add_d = wg_csr_scan[tid - offset];
                add_a = wg_csr_act[tid - offset];
            }
            workgroupBarrier();
            wg_csr_scan[tid] = wg_csr_scan[tid] + add_d;
            wg_csr_act[tid] = wg_csr_act[tid] + add_a;
            workgroupBarrier();
            offset = offset << 1u;
        }

        let excl_deg = deg_carry + (wg_csr_scan[tid] - val);
        let excl_act = act_carry + (wg_csr_act[tid] - is_act);
        atomicStore(&csr_rw_cb[starts_off + v], excl_deg);
        atomicStore(&csr_rw_cb[cursor_off + v], excl_deg);
        if (is_act != 0u) {
            atomicStore(&csr_rw_cb[active_off + excl_act], v);
        }
        deg_carry = deg_carry + wg_csr_scan[255];
        act_carry = act_carry + wg_csr_act[255];
        workgroupBarrier();
    }
    if (tid == 0u) {
        atomicStore(&csr_rw_cb[starts_off + n_pad], deg_carry);
        atomicStore(&csr_rw_cb[off_n_active], act_carry);
    }
}

@compute @workgroup_size(64)
fn csr_scatter_cands(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) num_wgs: vec3<u32>,
) {
    if ((d_arg.flags & 1u) != 0u && ogc_state_r_cb[OGC_OFF_REDET_ACTIVE] == 0u) { return; }
    let n_v = u_cb.num_verts;
    let n_pad = max(((n_v + 255u) / 256u) * 256u, 256u);
    let n_cand = atomicLoad(&csr_rw_cb[3u * n_pad + 1u]);
    if (n_cand == 0u) { return; }
    let cursor_off = 2u * n_pad + 1u;
    let entries_off = 4u * n_pad + 3u;
    let max_ent = u_cb.max_contacts * 4u;
    let stride = num_wgs.x * 64u;
    for (var ci = gid.x; ci < n_cand; ci = ci + stride) {
        let cand = cands_r_cb[ci];
        let d0 = atomicAdd(&csr_rw_cb[cursor_off + cand.v0], 1u);
        if (d0 < max_ent) { atomicStore(&csr_rw_cb[entries_off + d0], (ci << 2u) | 0u); }
        let d1 = atomicAdd(&csr_rw_cb[cursor_off + cand.v1], 1u);
        if (d1 < max_ent) { atomicStore(&csr_rw_cb[entries_off + d1], (ci << 2u) | 1u); }
        let d2 = atomicAdd(&csr_rw_cb[cursor_off + cand.v2], 1u);
        if (d2 < max_ent) { atomicStore(&csr_rw_cb[entries_off + d2], (ci << 2u) | 2u); }
        let d3 = atomicAdd(&csr_rw_cb[cursor_off + cand.v3], 1u);
        if (d3 < max_ent) { atomicStore(&csr_rw_cb[entries_off + d3], (ci << 2u) | 3u); }
    }
}

@compute @workgroup_size(256)
fn build_csr_from_cands_wg(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let n_v = u_cb.num_verts;
    let n_pad = max(((n_v + 255u) / 256u) * 256u, 256u);
    let starts_off = n_pad;
    let cursor_off = 2u * n_pad + 1u;
    let off_n_cand = 3u * n_pad + 1u;
    let off_n_active = 3u * n_pad + 2u;
    let active_off = 3u * n_pad + 3u;
    let entries_off = 4u * n_pad + 3u;

    if (tid == 0u) {
        let skip = (d_arg.flags & 1u) != 0u && ogc_state_r_cb[OGC_OFF_REDET_ACTIVE] == 0u;
        if (skip) {
            wg_csr_ncand = 0u;
        } else {
            let nc = min(ogc_state_r_cb[OGC_OFF_CAND_CNT], u_cb.max_contacts);
            wg_csr_ncand = nc;
            atomicStore(&csr_rw_cb[off_n_cand], nc);
            atomicStore(&csr_rw_cb[off_n_active], 0u);
        }
    }
    let n_cand = workgroupUniformLoad(&wg_csr_ncand);
    if (n_cand == 0u) { return; }

    for (var ci = tid; ci < n_cand; ci = ci + 256u) {
        let cand = cands_r_cb[ci];
        atomicAdd(&csr_rw_cb[cand.v0], 1u);
        atomicAdd(&csr_rw_cb[cand.v1], 1u);
        atomicAdd(&csr_rw_cb[cand.v2], 1u);
        atomicAdd(&csr_rw_cb[cand.v3], 1u);
    }
    storageBarrier();

    var deg_carry = 0u;
    var act_carry = 0u;
    for (var blk = 0u; blk < n_pad; blk = blk + 256u) {
        let v = blk + tid;
        let val = select(0u, atomicLoad(&csr_rw_cb[v]), v < n_v);
        let is_act = select(0u, 1u, val > 0u);
        wg_csr_scan[tid] = val;
        wg_csr_act[tid] = is_act;
        workgroupBarrier();

        var offset = 1u;
        for (var s = 0u; s < 8u; s = s + 1u) {
            var add_d = 0u;
            var add_a = 0u;
            if (tid >= offset) {
                add_d = wg_csr_scan[tid - offset];
                add_a = wg_csr_act[tid - offset];
            }
            workgroupBarrier();
            wg_csr_scan[tid] = wg_csr_scan[tid] + add_d;
            wg_csr_act[tid] = wg_csr_act[tid] + add_a;
            workgroupBarrier();
            offset = offset << 1u;
        }

        let excl_deg = deg_carry + (wg_csr_scan[tid] - val);
        let excl_act = act_carry + (wg_csr_act[tid] - is_act);
        atomicStore(&csr_rw_cb[starts_off + v], excl_deg);
        atomicStore(&csr_rw_cb[cursor_off + v], excl_deg);
        if (is_act != 0u) {
            atomicStore(&csr_rw_cb[active_off + excl_act], v);
        }
        deg_carry = deg_carry + wg_csr_scan[255];
        act_carry = act_carry + wg_csr_act[255];
        workgroupBarrier();
    }
    if (tid == 0u) {
        atomicStore(&csr_rw_cb[starts_off + n_pad], deg_carry);
        atomicStore(&csr_rw_cb[off_n_active], act_carry);
    }
    storageBarrier();

    let max_ent = u_cb.max_contacts * 4u;
    for (var ci = tid; ci < n_cand; ci = ci + 256u) {
        let cand = cands_r_cb[ci];
        let d0 = atomicAdd(&csr_rw_cb[cursor_off + cand.v0], 1u);
        if (d0 < max_ent) { atomicStore(&csr_rw_cb[entries_off + d0], (ci << 2u) | 0u); }
        let d1 = atomicAdd(&csr_rw_cb[cursor_off + cand.v1], 1u);
        if (d1 < max_ent) { atomicStore(&csr_rw_cb[entries_off + d1], (ci << 2u) | 1u); }
        let d2 = atomicAdd(&csr_rw_cb[cursor_off + cand.v2], 1u);
        if (d2 < max_ent) { atomicStore(&csr_rw_cb[entries_off + d2], (ci << 2u) | 2u); }
        let d3 = atomicAdd(&csr_rw_cb[cursor_off + cand.v3], 1u);
        if (d3 < max_ent) { atomicStore(&csr_rw_cb[entries_off + d3], (ci << 2u) | 3u); }
    }
}

// Parallel SMEM Bitonic Sort per active vertex (1 WG of 128 threads sorts len <= 256 in ~0.5 us!)
// Fallback to Knuth 3h+1 Shell sort if len > 256 (3 storage buffers)
@group(0) @binding(0) var<uniform> u_srt: SimUniforms;
@group(0) @binding(1) var<storage, read> cands_r_srt: array<ContactCandidateGpu>;
@group(0) @binding(2) var<storage, read_write> csr_rw_srt: array<u32>;
@group(0) @binding(3) var<storage, read> ogc_state_r_srt: array<u32>;

var<workgroup> sm_hi: array<u32, 256>;
var<workgroup> sm_lo: array<u32, 256>;
var<workgroup> sm_ent: array<u32, 256>;
var<workgroup> wg_srt_nact: u32;
var<workgroup> wg_srt_se: vec2<u32>;

@compute @workgroup_size(128)
fn csr_sort_active_verts(
    @builtin(workgroup_id) wgid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(num_workgroups) num_wgs: vec3<u32>,
) {
    let tid = lid.x;
    let n_pad = max(((u_srt.num_verts + 255u) / 256u) * 256u, 256u);
    let starts_off = n_pad;
    let active_off = 3u * n_pad + 3u;
    let entries_off = 4u * n_pad + 3u;
    let max_ent = u_srt.max_contacts * 4u;

    if (tid == 0u) {
        let skip = (d_arg.flags & 1u) != 0u && ogc_state_r_srt[OGC_OFF_REDET_ACTIVE] == 0u;
        wg_srt_nact = select(csr_rw_srt[3u * n_pad + 2u], 0u, skip);
    }
    let n_act = workgroupUniformLoad(&wg_srt_nact);
    if (n_act == 0u) { return; }

    for (var ai = wgid.x; ai < n_act; ai = ai + num_wgs.x) {
        if (tid == 0u) {
            let v = csr_rw_srt[active_off + ai];
            let s = csr_rw_srt[starts_off + v];
            let e = min(csr_rw_srt[starts_off + v + 1u], max_ent);
            wg_srt_se = vec2<u32>(s, e);
        }
        let se = workgroupUniformLoad(&wg_srt_se);
        let s = se.x;
        let e = se.y;
        if (e <= s + 1u) { continue; }
        let len = e - s;

        if (len <= 256u) {
            var m = 2u;
            while (m < len) {
                m = m << 1u;
            }
            for (var i = tid; i < m; i = i + 128u) {
                if (i < len) {
                    let ent = csr_rw_srt[entries_off + s + i];
                    let ci = ent >> 2u;
                    sm_hi[i] = cands_r_srt[ci].key_hi;
                    sm_lo[i] = cands_r_srt[ci].key_lo;
                    sm_ent[i] = ent;
                } else {
                    sm_hi[i] = 0xFFFFFFFFu;
                    sm_lo[i] = 0xFFFFFFFFu;
                    sm_ent[i] = 0xFFFFFFFFu;
                }
            }
            workgroupBarrier();

            let half_m = m >> 1u;
            var k = 2u;
            while (k <= m) {
                var j = k >> 1u;
                while (j >= 1u) {
                    if (tid < half_m) {
                        let blk = tid / j;
                        let rem = tid - blk * j;
                        let ix0 = blk * (j << 1u) + rem;
                        let ix1 = ix0 + j;
                        let asc = (ix0 & k) == 0u;
                        let hi0 = sm_hi[ix0];
                        let lo0 = sm_lo[ix0];
                        let en0 = sm_ent[ix0];
                        let hi1 = sm_hi[ix1];
                        let lo1 = sm_lo[ix1];
                        let en1 = sm_ent[ix1];
                        let gt = (hi0 > hi1)
                            || (hi0 == hi1 && lo0 > lo1)
                            || (hi0 == hi1 && lo0 == lo1 && (en0 & 3u) > (en1 & 3u));
                        if (gt == asc) {
                            sm_hi[ix0] = hi1;
                            sm_lo[ix0] = lo1;
                            sm_ent[ix0] = en1;
                            sm_hi[ix1] = hi0;
                            sm_lo[ix1] = lo0;
                            sm_ent[ix1] = en0;
                        }
                    }
                    workgroupBarrier();
                    j = j >> 1u;
                }
                k = k << 1u;
            }

            for (var i = tid; i < len; i = i + 128u) {
                csr_rw_srt[entries_off + s + i] = sm_ent[i];
            }
            workgroupBarrier();
        } else {
            if (tid == 0u) {
                var gap = 1u;
                while (gap < len / 3u) {
                    gap = gap * 3u + 1u;
                }
                while (gap >= 1u) {
                    for (var i = gap; i < len; i = i + 1u) {
                        let cur = csr_rw_srt[entries_off + s + i];
                        let cur_ci = cur >> 2u;
                        let cur_k = cur & 3u;
                        let cur_hi = cands_r_srt[cur_ci].key_hi;
                        let cur_lo = cands_r_srt[cur_ci].key_lo;
                        var j = i;
                        while (j >= gap) {
                            let prev = csr_rw_srt[entries_off + s + j - gap];
                            let p_ci = prev >> 2u;
                            let p_k = prev & 3u;
                            let p_hi = cands_r_srt[p_ci].key_hi;
                            let p_lo = cands_r_srt[p_ci].key_lo;
                            let gt = (p_hi > cur_hi)
                                || (p_hi == cur_hi && p_lo > cur_lo)
                                || (p_hi == cur_hi && p_lo == cur_lo && p_k > cur_k);
                            if (!gt) { break; }
                            csr_rw_srt[entries_off + s + j] = prev;
                            j = j - gap;
                        }
                        csr_rw_srt[entries_off + s + j] = cur;
                    }
                    gap = gap / 3u;
                }
            }
            workgroupBarrier();
        }
    }
}

// Per-substep direct grid-stride contact geometry refresh (ZERO atomics, ZERO indirect!)
@group(0) @binding(0) var<uniform> u_rf2: SimUniforms;
@group(0) @binding(1) var<storage, read> pos_r_rf2: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> cands_r_rf2: array<ContactCandidateGpu>;
@group(0) @binding(3) var<storage, read> csr_r_rf2: array<u32>;
@group(0) @binding(4) var<storage, read_write> contacts_rw_rf2: array<ContactConstraintGpu>;

@compute @workgroup_size(64)
fn refresh_contacts_substep(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) num_wgs: vec3<u32>,
) {
    let n_pad = max(((u_rf2.num_verts + 255u) / 256u) * 256u, 256u);
    let n_cand = csr_r_rf2[3u * n_pad + 1u];
    if (n_cand == 0u) { return; }
    let stride = num_wgs.x * 64u;
    let r_keep = u_rf2.r_query * 1.5;

    for (var ci = gid.x; ci < n_cand; ci = ci + stride) {
        let cand = cands_r_rf2[ci];
        var w0 = 0.0;
        var w1 = 0.0;
        var w2 = 0.0;
        var w3 = 0.0;
        var sn = vec3<f32>(0.0);
        var valid = false;

        if (cand.kind == 0u) {
            let p = pos_r_rf2[cand.v0].xyz;
            let a = pos_r_rf2[cand.v1].xyz;
            let b = pos_r_rf2[cand.v2].xyz;
            let c = pos_r_rf2[cand.v3].xyz;
            let res = vt_signed_distance_gpu(p, a, b, c, f32(cand.side_i32), cand.d_target);
            if (res.valid && res.dist <= r_keep) {
                w0 = 1.0;
                w1 = -res.bary.x;
                w2 = -res.bary.y;
                w3 = -res.bary.z;
                sn = res.sn;
                valid = true;
            }
        } else {
            let p0 = pos_r_rf2[cand.v0].xyz;
            let p1 = pos_r_rf2[cand.v1].xyz;
            let q0 = pos_r_rf2[cand.v2].xyz;
            let q1 = pos_r_rf2[cand.v3].xyz;
            let psn = vec3<f32>(cand.snx, cand.sny, cand.snz);
            let res = ee_signed_distance_gpu(p0, p1, q0, q1, psn);
            if (res.valid && res.dist <= r_keep) {
                w0 = 1.0 - res.s;
                w1 = res.s;
                w2 = -(1.0 - res.r);
                w3 = -res.r;
                sn = res.sn;
                valid = true;
            }
        }

        if (valid) {
            contacts_rw_rf2[ci] = ContactConstraintGpu(
                cand.v0, cand.v1, cand.v2, cand.v3,
                w0, w1, w2, w3,
                sn.x, sn.y, sn.z, cand.d_target,
                0.0, 0.0, 0.0, 0.0,
            );
        } else {
            contacts_rw_rf2[ci].d_target = -1.0;
            contacts_rw_rf2[ci].lambda_n = 0.0;
        }
    }
}

// ============================================================================
// PASS 7C: Bit-Deterministic XPBD Contact Projection, Friction, Force Gather & Damping
//   - Small/medium meshes (n_v <= 3000): Single-WG 256-thread fused kernels with 4096-bit
//     SMEM active/lambda bitmasks (ZERO global reads for 90% inactive contacts + 1 dispatch!)
//   - Large meshes (n_v > 3000): Multi-WG direct non-atomic kernels with field-only early-out
//     & RO L1-cached contacts_r_cg (ALL 30 SMs saturated!)
// ============================================================================
@group(0) @binding(0) var<uniform> u_cp: SimUniforms;
@group(0) @binding(1) var<storage, read_write> pos_rw_cp: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> prev_pos_r_cp: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> vel_rw_cp: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> contacts_rw_cp: array<ContactConstraintGpu>;
@group(0) @binding(5) var<storage, read> csr_r_cp: array<u32>;
@group(0) @binding(6) var<storage, read_write> vcf_rw_cp: array<vec4<f32>>; // .xyz = force accum, .w = vert_deg / pressure_kpa
@group(0) @binding(7) var<storage, read_write> state_atomic_cp: array<atomic<i32>>;
@group(0) @binding(8) var<storage, read_write> contact_bits_rw_cp: array<u32>; // [0..bits_stride): act_bits, [bits_stride..2*bits_stride): lam_bits

var<workgroup> wg_cp_hdr: vec2<u32>;
var<workgroup> wg_bitmask: array<atomic<u32>, 128>;
var<workgroup> wg_mask_ro: array<u32, 128>;
var<workgroup> wg_act_c: array<u32, 1024>;
var<workgroup> wg_act_cnt: atomic<u32>;
var<workgroup> wg_act_cnt_u: u32;
var<workgroup> wg_bits2: array<atomic<u32>, 2>;
var<workgroup> wg_bits8: array<atomic<u32>, 8>;

fn corner_weight_rw(ci: u32, k: u32) -> f32 {
    if (k == 0u) { return contacts_rw_cp[ci].w0; }
    if (k == 1u) { return contacts_rw_cp[ci].w1; }
    if (k == 2u) { return contacts_rw_cp[ci].w2; }
    return contacts_rw_cp[ci].w3;
}

@compute @workgroup_size(64)
fn clear_vert_contact_force(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= u_cp.num_verts) { return; }
    vcf_rw_cp[i] = vec4<f32>(0.0);
}

// --- Single-WG SMEM-Bitmask + Compacted Active-List Fused Kernels (used when n_v <= 3000) ---
@compute @workgroup_size(256)
fn contact_proj_2sweeps_wg(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let n_pad = max(((u_cp.num_verts + 255u) / 256u) * 256u, 256u);
    let starts_off = n_pad;
    let active_off = 3u * n_pad + 3u;
    let entries_off = 4u * n_pad + 3u;
    if (tid == 0u) {
        wg_cp_hdr = vec2<u32>(csr_r_cp[3u * n_pad + 1u], csr_r_cp[3u * n_pad + 2u]);
    }
    let hdr = workgroupUniformLoad(&wg_cp_hdr);
    let n_cand = hdr.x;
    let n_act = hdr.y;
    if (n_cand == 0u) { return; }
    let max_ent = u_cp.max_contacts * 4u;
    let bits_stride = (u_cp.max_contacts + 31u) / 32u;
    let use_mask = n_cand <= 4096u;

    for (var sweep = 0u; sweep < 2u; sweep = sweep + 1u) {
        if (use_mask && tid < 128u) {
            atomicStore(&wg_bitmask[tid], 0u);
        }
        if (tid == 0u) {
            atomicStore(&wg_act_cnt, 0u);
        }
        workgroupBarrier();

        // 1. Evaluate active set, stash c_val in step_ix, populate bitmask & compact active list
        if (use_mask) {
            for (var ci = tid; ci < n_cand; ci = ci + 256u) {
                let d_tgt = contacts_rw_cp[ci].d_target;
                if (d_tgt <= 0.0) { continue; }
                let c = contacts_rw_cp[ci];
                let p0 = pos_rw_cp[c.v0].xyz;
                let p1 = pos_rw_cp[c.v1].xyz;
                let p2 = pos_rw_cp[c.v2].xyz;
                let p3 = pos_rw_cp[c.v3].xyz;
                let r = c.w0 * p0 + c.w1 * p1 + c.w2 * p2 + c.w3 * p3;
                let sn = vec3<f32>(c.snx, c.sny, c.snz);
                let c_val = dot(r, sn) - d_tgt;
                if (c_val < 0.0 || c.lambda_n > 0.0) {
                    atomicOr(&wg_bitmask[ci >> 5u], 1u << (ci & 31u));
                    let s_idx = atomicAdd(&wg_act_cnt, 1u);
                    if (s_idx < 1024u) {
                        wg_act_c[s_idx] = ci;
                    }
                    contacts_rw_cp[ci].step_ix = c_val;
                }
            }
            workgroupBarrier();
            if (tid < 128u) {
                wg_mask_ro[tid] = atomicLoad(&wg_bitmask[tid]);
            }
        } else {
            for (var base = 0u; base < n_cand; base = base + 256u) {
                if (tid < 8u) { atomicStore(&wg_bits8[tid], 0u); }
                workgroupBarrier();
                let ci = base + tid;
                if (ci < n_cand) {
                    let d_tgt = contacts_rw_cp[ci].d_target;
                    if (d_tgt > 0.0) {
                        let c = contacts_rw_cp[ci];
                        let p0 = pos_rw_cp[c.v0].xyz;
                        let p1 = pos_rw_cp[c.v1].xyz;
                        let p2 = pos_rw_cp[c.v2].xyz;
                        let p3 = pos_rw_cp[c.v3].xyz;
                        let r = c.w0 * p0 + c.w1 * p1 + c.w2 * p2 + c.w3 * p3;
                        let sn = vec3<f32>(c.snx, c.sny, c.snz);
                        let c_val = dot(r, sn) - d_tgt;
                        if (c_val < 0.0 || c.lambda_n > 0.0) {
                            atomicOr(&wg_bits8[tid >> 5u], 1u << (tid & 31u));
                            let s_idx = atomicAdd(&wg_act_cnt, 1u);
                            if (s_idx < 1024u) {
                                wg_act_c[s_idx] = ci;
                            }
                            contacts_rw_cp[ci].step_ix = c_val;
                        }
                    }
                }
                workgroupBarrier();
                if (tid < 8u) {
                    let word = (base >> 5u) + tid;
                    if (word < bits_stride) {
                        contact_bits_rw_cp[word] = atomicLoad(&wg_bits8[tid]);
                    }
                }
                workgroupBarrier();
            }
        }
        if (tid == 0u) {
            wg_act_cnt_u = atomicLoad(&wg_act_cnt);
        }
        storageBarrier();
        let n_act_c = workgroupUniformLoad(&wg_act_cnt_u);
        if (n_act_c == 0u) { return; }

        // 2. Active-set per-vertex degree (non-atomic SMEM bitmask skips ~90% inactive contacts!)
        for (var ai = tid; ai < n_act; ai = ai + 256u) {
            let v = csr_r_cp[active_off + ai];
            let s = csr_r_cp[starts_off + v];
            let e = min(csr_r_cp[starts_off + v + 1u], max_ent);
            var deg = 0.0;
            for (var idx = s; idx < e; idx = idx + 1u) {
                let ent = csr_r_cp[entries_off + idx];
                let ci = ent >> 2u;
                let word = ci >> 5u;
                let bit = 1u << (ci & 31u);
                let is_on = select(
                    (contact_bits_rw_cp[word] & bit) != 0u,
                    (wg_mask_ro[word] & bit) != 0u,
                    use_mask,
                );
                if (is_on) {
                    let wk = abs(corner_weight_rw(ci, ent & 3u));
                    if (wk > 1e-8) {
                        deg = deg + wk;
                    }
                }
            }
            let cur = vcf_rw_cp[v];
            vcf_rw_cp[v] = vec4<f32>(cur.xyz, deg);
        }
        storageBarrier();

        // 3. Evaluate Signorini delta-lambda & impulse (iterates ONLY active contacts + reuses c_val!)
        let use_list = n_act_c <= 1024u;
        let loop_end = select(n_cand, n_act_c, use_list);
        for (var k = tid; k < loop_end; k = k + 256u) {
            var ci = k;
            if (use_list) {
                ci = wg_act_c[k];
            } else {
                let word = ci >> 5u;
                let bit = 1u << (ci & 31u);
                let is_on = select(
                    (contact_bits_rw_cp[word] & bit) != 0u,
                    (wg_mask_ro[word] & bit) != 0u,
                    use_mask,
                );
                if (!is_on) { continue; }
            }
            let c = contacts_rw_cp[ci];
            let c_val = c.step_ix;
            var imp = vec3<f32>(0.0);
            if (c_val < 0.0 || c.lambda_n > 0.0) {
                let im0 = pos_rw_cp[c.v0].w * u_cp.inv_mass_scale;
                let im1 = pos_rw_cp[c.v1].w * u_cp.inv_mass_scale;
                let im2 = pos_rw_cp[c.v2].w * u_cp.inv_mass_scale;
                let im3 = pos_rw_cp[c.v3].w * u_cp.inv_mass_scale;
                let w_sum = c.w0 * c.w0 * im0 + c.w1 * c.w1 * im1 + c.w2 * c.w2 * im2 + c.w3 * c.w3 * im3;
                if (w_sum >= 1e-12) {
                    let alpha_c = u_cp.alpha_contact;
                    let raw_dl = (-c_val - alpha_c * c.lambda_n) / (w_sum + alpha_c);
                    let target_l = max(c.lambda_n + raw_dl, 0.0);
                    let diff_l = target_l - c.lambda_n;
                    if (abs(diff_l) >= 1e-14) {
                        let maj_den = im0 * abs(c.w0) * vcf_rw_cp[c.v0].w
                            + im1 * abs(c.w1) * vcf_rw_cp[c.v1].w
                            + im2 * abs(c.w2) * vcf_rw_cp[c.v2].w
                            + im3 * abs(c.w3) * vcf_rw_cp[c.v3].w;
                        let omega = select(1.0, clamp(w_sum / maj_den, 0.0, 1.0), maj_den > 1e-12);
                        let dl = omega * diff_l;
                        let sn = vec3<f32>(c.snx, c.sny, c.snz);
                        imp = sn * dl;
                        contacts_rw_cp[ci].lambda_n = max(c.lambda_n + dl, 0.0);
                    }
                }
            }
            contacts_rw_cp[ci].step_ix = imp.x;
            contacts_rw_cp[ci].step_iy = imp.y;
            contacts_rw_cp[ci].step_iz = imp.z;
        }
        storageBarrier();

        // 4. Deterministic CSR position gather (non-atomic SMEM bitmask!)
        for (var ai = tid; ai < n_act; ai = ai + 256u) {
            let v = csr_r_cp[active_off + ai];
            let p4 = pos_rw_cp[v];
            let im = p4.w * u_cp.inv_mass_scale;
            if (im <= 0.0) { continue; }
            let s = csr_r_cp[starts_off + v];
            let e = min(csr_r_cp[starts_off + v + 1u], max_ent);
            var dp = vec3<f32>(0.0);
            var any_hit = false;
            for (var idx = s; idx < e; idx = idx + 1u) {
                let ent = csr_r_cp[entries_off + idx];
                let ci = ent >> 2u;
                let word = ci >> 5u;
                let bit = 1u << (ci & 31u);
                let is_on = select(
                    (contact_bits_rw_cp[word] & bit) != 0u,
                    (wg_mask_ro[word] & bit) != 0u,
                    use_mask,
                );
                if (!is_on) { continue; }
                let wk = corner_weight_rw(ci, ent & 3u);
                if (abs(wk) <= 1e-8) { continue; }
                let imp = vec3<f32>(contacts_rw_cp[ci].step_ix, contacts_rw_cp[ci].step_iy, contacts_rw_cp[ci].step_iz);
                dp = dp + imp * (wk * im);
                any_hit = true;
            }
            if (any_hit) {
                pos_rw_cp[v] = vec4<f32>(p4.xyz + dp, p4.w);
            }
        }
        storageBarrier();
    }
}

@compute @workgroup_size(256)
fn contact_fric_force_wg(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let n_pad = max(((u_cp.num_verts + 255u) / 256u) * 256u, 256u);
    let starts_off = n_pad;
    let active_off = 3u * n_pad + 3u;
    let entries_off = 4u * n_pad + 3u;
    if (tid == 0u) {
        wg_cp_hdr = vec2<u32>(csr_r_cp[3u * n_pad + 1u], csr_r_cp[3u * n_pad + 2u]);
        atomicStore(&wg_act_cnt, 0u);
    }
    let hdr = workgroupUniformLoad(&wg_cp_hdr);
    let n_cand = hdr.x;
    let n_act = hdr.y;
    if (n_cand == 0u) { return; }
    let max_ent = u_cp.max_contacts * 4u;
    let has_fric = (d_arg.flags & 1u) != 0u;
    let use_mask = n_cand <= 4096u;

    // 0. Build lambda_n > 0 SMEM bitmask & compacted active list in 1 fast 4-byte pass
    if (use_mask && tid < 128u) {
        atomicStore(&wg_bitmask[tid], 0u);
    }
    workgroupBarrier();
    for (var ci = tid; ci < n_cand; ci = ci + 256u) {
        if (contacts_rw_cp[ci].lambda_n > 0.0) {
            if (use_mask) {
                atomicOr(&wg_bitmask[ci >> 5u], 1u << (ci & 31u));
            }
            let s_idx = atomicAdd(&wg_act_cnt, 1u);
            if (s_idx < 1024u) {
                wg_act_c[s_idx] = ci;
            }
        }
    }
    workgroupBarrier();
    if (use_mask && tid < 128u) {
        wg_mask_ro[tid] = atomicLoad(&wg_bitmask[tid]);
    }
    if (tid == 0u) {
        wg_act_cnt_u = atomicLoad(&wg_act_cnt);
    }
    let n_lam = workgroupUniformLoad(&wg_act_cnt_u);
    if (n_lam == 0u) { return; }

    // 1. Compute lambda_n > 0 vertex degrees ONCE (reused by contact_damp_vel_wg!)
    for (var ai = tid; ai < n_act; ai = ai + 256u) {
        let v = csr_r_cp[active_off + ai];
        let s = csr_r_cp[starts_off + v];
        let e = min(csr_r_cp[starts_off + v + 1u], max_ent);
        var deg = 0.0;
        for (var idx = s; idx < e; idx = idx + 1u) {
            let ent = csr_r_cp[entries_off + idx];
            let ci = ent >> 2u;
            if (use_mask) {
                if ((wg_mask_ro[ci >> 5u] & (1u << (ci & 31u))) == 0u) { continue; }
            } else {
                if (contacts_rw_cp[ci].lambda_n <= 0.0) { continue; }
            }
            let wk = abs(corner_weight_rw(ci, ent & 3u));
            if (wk > 1e-8) {
                deg = deg + wk;
            }
        }
        let cur = vcf_rw_cp[v];
        vcf_rw_cp[v] = vec4<f32>(cur.xyz, deg);
    }
    storageBarrier();

    // 2. Evaluate Coulomb tangential friction & sum total normal contact force
    var force_mn_sum = 0i;
    let mu = u_cp.contact_friction;
    let use_list = n_lam <= 1024u;
    let loop_end = select(n_cand, n_lam, use_list);
    for (var k = tid; k < loop_end; k = k + 256u) {
        var ci = k;
        if (use_list) {
            ci = wg_act_c[k];
        } else if (use_mask) {
            if ((wg_mask_ro[ci >> 5u] & (1u << (ci & 31u))) == 0u) { continue; }
        } else {
            if (contacts_rw_cp[ci].lambda_n <= 0.0) { continue; }
        }
        let c = contacts_rw_cp[ci];
        let fn_c = c.lambda_n * u_cp.inv_dt_sq;
        force_mn_sum = force_mn_sum + i32(clamp(fn_c * CONTACT_FORCE_MN_SCALE, 0.0, 2e8));
        var imp_t = vec3<f32>(0.0);
        if (mu > 1e-4) {
            let p0 = pos_rw_cp[c.v0];
            let p1 = pos_rw_cp[c.v1];
            let p2 = pos_rw_cp[c.v2];
            let p3 = pos_rw_cp[c.v3];
            let dp = c.w0 * (p0.xyz - prev_pos_r_cp[c.v0].xyz)
                + c.w1 * (p1.xyz - prev_pos_r_cp[c.v1].xyz)
                + c.w2 * (p2.xyz - prev_pos_r_cp[c.v2].xyz)
                + c.w3 * (p3.xyz - prev_pos_r_cp[c.v3].xyz);
            let sn = vec3<f32>(c.snx, c.sny, c.snz);
            let t_vec = dp - dot(dp, sn) * sn;
            let t_len = length(t_vec);
            if (t_len > 1e-11) {
                let im0 = p0.w * u_cp.inv_mass_scale;
                let im1 = p1.w * u_cp.inv_mass_scale;
                let im2 = p2.w * u_cp.inv_mass_scale;
                let im3 = p3.w * u_cp.inv_mass_scale;
                let w_sum = c.w0 * c.w0 * im0 + c.w1 * c.w1 * im1 + c.w2 * c.w2 * im2 + c.w3 * c.w3 * im3;
                if (w_sum >= 1e-12) {
                    let maj_den = im0 * abs(c.w0) * vcf_rw_cp[c.v0].w
                        + im1 * abs(c.w1) * vcf_rw_cp[c.v1].w
                        + im2 * abs(c.w2) * vcf_rw_cp[c.v2].w
                        + im3 * abs(c.w3) * vcf_rw_cp[c.v3].w;
                    let omega = select(1.0, clamp(w_sum / maj_den, 0.0, 1.0), maj_den > 1e-12);
                    let dl_t = min(omega * t_len / w_sum, mu * c.lambda_n);
                    imp_t = t_vec * (-dl_t / t_len);
                }
            }
        }
        contacts_rw_cp[ci].step_ix = imp_t.x;
        contacts_rw_cp[ci].step_iy = imp_t.y;
        contacts_rw_cp[ci].step_iz = imp_t.z;
    }
    if (force_mn_sum != 0i) {
        atomicAdd(&state_atomic_cp[ST_CONTACT_FORCE_MN], force_mn_sum);
    }
    storageBarrier();

    // 3. Fused friction position gather + contact force accumulation
    for (var ai = tid; ai < n_act; ai = ai + 256u) {
        let v = csr_r_cp[active_off + ai];
        let s = csr_r_cp[starts_off + v];
        let e = min(csr_r_cp[starts_off + v + 1u], max_ent);
        let p4 = pos_rw_cp[v];
        let im = p4.w * u_cp.inv_mass_scale;
        let do_pos = has_fric && im > 0.0;
        var dp = vec3<f32>(0.0);
        var f_add = vec3<f32>(0.0);
        var any_hit = false;
        for (var idx = s; idx < e; idx = idx + 1u) {
            let ent = csr_r_cp[entries_off + idx];
            let ci = ent >> 2u;
            if (use_mask) {
                if ((wg_mask_ro[ci >> 5u] & (1u << (ci & 31u))) == 0u) { continue; }
            } else {
                if (contacts_rw_cp[ci].lambda_n <= 0.0) { continue; }
            }
            let wk = corner_weight_rw(ci, ent & 3u);
            if (abs(wk) <= 1e-8) { continue; }
            any_hit = true;
            if (do_pos) {
                let imp = vec3<f32>(contacts_rw_cp[ci].step_ix, contacts_rw_cp[ci].step_iy, contacts_rw_cp[ci].step_iz);
                dp = dp + imp * (wk * im);
            }
            let fn_c = contacts_rw_cp[ci].lambda_n * u_cp.inv_dt_sq;
            let sn = vec3<f32>(contacts_rw_cp[ci].snx, contacts_rw_cp[ci].sny, contacts_rw_cp[ci].snz);
            f_add = f_add + sn * (fn_c * wk);
        }
        if (any_hit) {
            if (do_pos) {
                pos_rw_cp[v] = vec4<f32>(p4.xyz + dp, p4.w);
            }
            let cur = vcf_rw_cp[v];
            vcf_rw_cp[v] = vec4<f32>(cur.xyz + f_add, cur.w);
        }
    }
}

@compute @workgroup_size(256)
fn contact_damp_vel_wg(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let n_pad = max(((u_cp.num_verts + 255u) / 256u) * 256u, 256u);
    let starts_off = n_pad;
    let active_off = 3u * n_pad + 3u;
    let entries_off = 4u * n_pad + 3u;
    if (tid == 0u) {
        wg_cp_hdr = vec2<u32>(csr_r_cp[3u * n_pad + 1u], csr_r_cp[3u * n_pad + 2u]);
    }
    let hdr = workgroupUniformLoad(&wg_cp_hdr);
    let n_cand = hdr.x;
    let n_act = hdr.y;
    if (n_cand == 0u) { return; }
    let max_ent = u_cp.max_contacts * 4u;
    let is_last_sub = (d_arg.flags & 1u) != 0u;
    let use_mask = n_cand <= 4096u;

    if (use_mask && tid < 128u) {
        atomicStore(&wg_bitmask[tid], 0u);
    }
    workgroupBarrier();

    // 1. Evaluate pairwise contact damping + populate SMEM bitmask + optional last-substep telemetry
    var max_pen = 0.0;
    var active_cnt = 0i;
    for (var ci = tid; ci < n_cand; ci = ci + 256u) {
        let lam = contacts_rw_cp[ci].lambda_n;
        if (!is_last_sub && lam <= 0.0) { continue; }
        let d_tgt = contacts_rw_cp[ci].d_target;
        if (d_tgt <= 0.0) { continue; }
        let c = contacts_rw_cp[ci];
        if (is_last_sub) {
            let r = c.w0 * pos_rw_cp[c.v0].xyz
                + c.w1 * pos_rw_cp[c.v1].xyz
                + c.w2 * pos_rw_cp[c.v2].xyz
                + c.w3 * pos_rw_cp[c.v3].xyz;
            let sep = dot(r, vec3<f32>(c.snx, c.sny, c.snz));
            let pen_mm = max(d_tgt - sep, 0.0) * 1000.0;
            max_pen = max(max_pen, pen_mm);
            if (lam > 0.0 || sep < d_tgt) {
                active_cnt = active_cnt + 1i;
            }
        }
        if (lam <= 0.0) { continue; }
        if (use_mask) {
            atomicOr(&wg_bitmask[ci >> 5u], 1u << (ci & 31u));
        }
        var imp = vec3<f32>(0.0);
        let rv = c.w0 * vel_rw_cp[c.v0].xyz
            + c.w1 * vel_rw_cp[c.v1].xyz
            + c.w2 * vel_rw_cp[c.v2].xyz
            + c.w3 * vel_rw_cp[c.v3].xyz;
        let sn = vec3<f32>(c.snx, c.sny, c.snz);
        let rel_vn = dot(rv, sn);
        if (rel_vn < -1e-8) {
            let im0 = pos_rw_cp[c.v0].w;
            let im1 = pos_rw_cp[c.v1].w;
            let im2 = pos_rw_cp[c.v2].w;
            let im3 = pos_rw_cp[c.v3].w;
            let denom = c.w0 * c.w0 * im0 + c.w1 * c.w1 * im1 + c.w2 * c.w2 * im2 + c.w3 * c.w3 * im3;
            if (denom >= 1e-11) {
                let maj_den = im0 * abs(c.w0) * vcf_rw_cp[c.v0].w
                    + im1 * abs(c.w1) * vcf_rw_cp[c.v1].w
                    + im2 * abs(c.w2) * vcf_rw_cp[c.v2].w
                    + im3 * abs(c.w3) * vcf_rw_cp[c.v3].w;
                let omega = select(1.0, clamp(denom / maj_den, 0.0, 1.0), maj_den > 1e-11);
                let j_n = omega * (rel_vn * 0.75) / denom;
                imp = -sn * j_n;
            }
        }
        contacts_rw_cp[ci].step_ix = imp.x;
        contacts_rw_cp[ci].step_iy = imp.y;
        contacts_rw_cp[ci].step_iz = imp.z;
    }
    if (is_last_sub) {
        if (max_pen > 0.0) {
            atomicMax(&state_atomic_cp[ST_MAX_PEN_BITS], bitcast<i32>(max_pen));
        }
        if (active_cnt > 0i) {
            atomicAdd(&state_atomic_cp[ST_CONTACT_CNT], active_cnt);
        }
    }
    workgroupBarrier();
    if (use_mask && tid < 128u) {
        wg_mask_ro[tid] = atomicLoad(&wg_bitmask[tid]);
    }
    storageBarrier();
    workgroupBarrier();

    // 2. Deterministic CSR velocity gather
    for (var ai = tid; ai < n_act; ai = ai + 256u) {
        let v = csr_r_cp[active_off + ai];
        let im = pos_rw_cp[v].w;
        if (im <= 0.0) { continue; }
        let s = csr_r_cp[starts_off + v];
        let e = min(csr_r_cp[starts_off + v + 1u], max_ent);
        var dv = vec3<f32>(0.0);
        var any_hit = false;
        for (var idx = s; idx < e; idx = idx + 1u) {
            let ent = csr_r_cp[entries_off + idx];
            let ci = ent >> 2u;
            if (use_mask) {
                if ((wg_mask_ro[ci >> 5u] & (1u << (ci & 31u))) == 0u) { continue; }
            } else {
                if (contacts_rw_cp[ci].lambda_n <= 0.0) { continue; }
            }
            let wk = corner_weight_rw(ci, ent & 3u);
            if (abs(wk) <= 1e-8) { continue; }
            let imp = vec3<f32>(contacts_rw_cp[ci].step_ix, contacts_rw_cp[ci].step_iy, contacts_rw_cp[ci].step_iz);
            dv = dv + imp * (wk * im);
            any_hit = true;
        }
        if (any_hit) {
            let v4 = vel_rw_cp[v];
            vel_rw_cp[v] = vec4<f32>(v4.xyz + dv, v4.w);
        }
    }
}

// --- Multi-WG Direct Non-Atomic Kernels with L1-Resident Bitmasks & c_val Reuse ---
@compute @workgroup_size(64)
fn contact_eval_active(
    @builtin(workgroup_id) wgid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(num_workgroups) num_wgs: vec3<u32>,
) {
    let tid = lid.x;
    let n_pad = max(((u_cp.num_verts + 255u) / 256u) * 256u, 256u);
    if (tid == 0u) {
        wg_cp_hdr = vec2<u32>(csr_r_cp[3u * n_pad + 1u], 0u);
    }
    let n_cand = workgroupUniformLoad(&wg_cp_hdr).x;
    if (n_cand == 0u) { return; }
    let bits_stride = (u_cp.max_contacts + 31u) / 32u;
    let stride = num_wgs.x * 64u;
    for (var base = wgid.x * 64u; base < n_cand; base = base + stride) {
        if (tid < 2u) { atomicStore(&wg_bits2[tid], 0u); }
        workgroupBarrier();
        let ci = base + tid;
        if (ci < n_cand) {
            let d_tgt = contacts_rw_cp[ci].d_target;
            if (d_tgt > 0.0) {
                let c = contacts_rw_cp[ci];
                let p0 = pos_rw_cp[c.v0].xyz;
                let p1 = pos_rw_cp[c.v1].xyz;
                let p2 = pos_rw_cp[c.v2].xyz;
                let p3 = pos_rw_cp[c.v3].xyz;
                let r = c.w0 * p0 + c.w1 * p1 + c.w2 * p2 + c.w3 * p3;
                let sn = vec3<f32>(c.snx, c.sny, c.snz);
                let c_val = dot(r, sn) - d_tgt;
                if (c_val < 0.0 || c.lambda_n > 0.0) {
                    atomicOr(&wg_bits2[tid >> 5u], 1u << (tid & 31u));
                    contacts_rw_cp[ci].step_ix = c_val;
                }
            }
        }
        workgroupBarrier();
        if (tid < 2u) {
            let word = (base >> 5u) + tid;
            if (word < bits_stride) {
                contact_bits_rw_cp[word] = atomicLoad(&wg_bits2[tid]);
            }
        }
        workgroupBarrier();
    }
}

@compute @workgroup_size(64)
fn contact_eval_dl(
    @builtin(workgroup_id) wgid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(num_workgroups) num_wgs: vec3<u32>,
) {
    let tid = lid.x;
    let n_pad = max(((u_cp.num_verts + 255u) / 256u) * 256u, 256u);
    if (tid == 0u) {
        wg_cp_hdr = vec2<u32>(csr_r_cp[3u * n_pad + 1u], 0u);
    }
    let n_cand = workgroupUniformLoad(&wg_cp_hdr).x;
    if (n_cand == 0u) { return; }
    let write_lam = (d_arg.flags & 1u) != 0u;
    let bits_stride = (u_cp.max_contacts + 31u) / 32u;
    let stride = num_wgs.x * 64u;

    for (var base = wgid.x * 64u; base < n_cand; base = base + stride) {
        let w_base = base >> 5u;
        if (tid == 0u) {
            let m0 = contact_bits_rw_cp[w_base];
            let m1 = select(0u, contact_bits_rw_cp[w_base + 1u], w_base + 1u < bits_stride);
            wg_cp_hdr = vec2<u32>(m0, m1);
            if (write_lam) {
                atomicStore(&wg_bits2[0u], 0u);
                atomicStore(&wg_bits2[1u], 0u);
            }
        }
        let masks = workgroupUniformLoad(&wg_cp_hdr);
        if ((masks.x | masks.y) == 0u) {
            if (write_lam && tid < 2u && w_base + tid < bits_stride) {
                contact_bits_rw_cp[bits_stride + w_base + tid] = 0u;
            }
            continue;
        }
        let ci = base + tid;
        if (ci < n_cand) {
            let mask_w = select(masks.x, masks.y, (tid & 32u) != 0u);
            if ((mask_w & (1u << (tid & 31u))) != 0u) {
                let c = contacts_rw_cp[ci];
                let c_val = c.step_ix;
                var final_lam = c.lambda_n;
                var imp = vec3<f32>(0.0);
                if (c_val < 0.0 || c.lambda_n > 0.0) {
                    let im0 = pos_rw_cp[c.v0].w * u_cp.inv_mass_scale;
                    let im1 = pos_rw_cp[c.v1].w * u_cp.inv_mass_scale;
                    let im2 = pos_rw_cp[c.v2].w * u_cp.inv_mass_scale;
                    let im3 = pos_rw_cp[c.v3].w * u_cp.inv_mass_scale;
                    let w_sum = c.w0 * c.w0 * im0 + c.w1 * c.w1 * im1 + c.w2 * c.w2 * im2 + c.w3 * c.w3 * im3;
                    if (w_sum >= 1e-12) {
                        let alpha_c = u_cp.alpha_contact;
                        let raw_dl = (-c_val - alpha_c * c.lambda_n) / (w_sum + alpha_c);
                        let target_l = max(c.lambda_n + raw_dl, 0.0);
                        let diff_l = target_l - c.lambda_n;
                        if (abs(diff_l) >= 1e-14) {
                            let maj_den = im0 * abs(c.w0) * vcf_rw_cp[c.v0].w
                                + im1 * abs(c.w1) * vcf_rw_cp[c.v1].w
                                + im2 * abs(c.w2) * vcf_rw_cp[c.v2].w
                                + im3 * abs(c.w3) * vcf_rw_cp[c.v3].w;
                            let omega = select(1.0, clamp(w_sum / maj_den, 0.0, 1.0), maj_den > 1e-12);
                            let dl = omega * diff_l;
                            let sn = vec3<f32>(c.snx, c.sny, c.snz);
                            imp = sn * dl;
                            final_lam = max(c.lambda_n + dl, 0.0);
                            contacts_rw_cp[ci].lambda_n = final_lam;
                        }
                    }
                }
                contacts_rw_cp[ci].step_ix = imp.x;
                contacts_rw_cp[ci].step_iy = imp.y;
                contacts_rw_cp[ci].step_iz = imp.z;
                if (write_lam && final_lam > 0.0) {
                    atomicOr(&wg_bits2[tid >> 5u], 1u << (tid & 31u));
                }
            }
        }
        if (write_lam) {
            workgroupBarrier();
            if (tid < 2u) {
                let word = (base >> 5u) + tid;
                if (word < bits_stride) {
                    contact_bits_rw_cp[bits_stride + word] = atomicLoad(&wg_bits2[tid]);
                }
            }
            workgroupBarrier();
        }
    }
}

@compute @workgroup_size(64)
fn contact_friction_eval(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) num_wgs: vec3<u32>,
) {
    let n_pad = max(((u_cp.num_verts + 255u) / 256u) * 256u, 256u);
    let n_cand = csr_r_cp[3u * n_pad + 1u];
    if (n_cand == 0u) { return; }
    let bits_stride = (u_cp.max_contacts + 31u) / 32u;
    let stride = num_wgs.x * 64u;
    let mu = u_cp.contact_friction;
    var force_mn_sum = 0i;

    for (var ci = gid.x; ci < n_cand; ci = ci + stride) {
        if ((contact_bits_rw_cp[bits_stride + (ci >> 5u)] & (1u << (ci & 31u))) == 0u) { continue; }
        let c = contacts_rw_cp[ci];
        let fn_c = c.lambda_n * u_cp.inv_dt_sq;
        force_mn_sum = force_mn_sum + i32(clamp(fn_c * CONTACT_FORCE_MN_SCALE, 0.0, 2e8));
        var imp_t = vec3<f32>(0.0);
        if (mu > 1e-4) {
            let p0 = pos_rw_cp[c.v0];
            let p1 = pos_rw_cp[c.v1];
            let p2 = pos_rw_cp[c.v2];
            let p3 = pos_rw_cp[c.v3];
            let dp = c.w0 * (p0.xyz - prev_pos_r_cp[c.v0].xyz)
                + c.w1 * (p1.xyz - prev_pos_r_cp[c.v1].xyz)
                + c.w2 * (p2.xyz - prev_pos_r_cp[c.v2].xyz)
                + c.w3 * (p3.xyz - prev_pos_r_cp[c.v3].xyz);
            let sn = vec3<f32>(c.snx, c.sny, c.snz);
            let t_vec = dp - dot(dp, sn) * sn;
            let t_len = length(t_vec);
            if (t_len > 1e-11) {
                let im0 = p0.w * u_cp.inv_mass_scale;
                let im1 = p1.w * u_cp.inv_mass_scale;
                let im2 = p2.w * u_cp.inv_mass_scale;
                let im3 = p3.w * u_cp.inv_mass_scale;
                let w_sum = c.w0 * c.w0 * im0 + c.w1 * c.w1 * im1 + c.w2 * c.w2 * im2 + c.w3 * c.w3 * im3;
                if (w_sum >= 1e-12) {
                    let maj_den = im0 * abs(c.w0) * vcf_rw_cp[c.v0].w
                        + im1 * abs(c.w1) * vcf_rw_cp[c.v1].w
                        + im2 * abs(c.w2) * vcf_rw_cp[c.v2].w
                        + im3 * abs(c.w3) * vcf_rw_cp[c.v3].w;
                    let omega = select(1.0, clamp(w_sum / maj_den, 0.0, 1.0), maj_den > 1e-12);
                    let dl_t = min(omega * t_len / w_sum, mu * c.lambda_n);
                    imp_t = t_vec * (-dl_t / t_len);
                }
            }
        }
        contacts_rw_cp[ci].step_ix = imp_t.x;
        contacts_rw_cp[ci].step_iy = imp_t.y;
        contacts_rw_cp[ci].step_iz = imp_t.z;
    }
    if (force_mn_sum != 0i) {
        atomicAdd(&state_atomic_cp[ST_CONTACT_FORCE_MN], force_mn_sum);
    }
}

@compute @workgroup_size(64)
fn contact_damp_vel_eval(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) num_wgs: vec3<u32>,
) {
    let n_pad = max(((u_cp.num_verts + 255u) / 256u) * 256u, 256u);
    let n_cand = csr_r_cp[3u * n_pad + 1u];
    if (n_cand == 0u) { return; }
    let is_last_sub = (d_arg.flags & 1u) != 0u;
    let bits_stride = (u_cp.max_contacts + 31u) / 32u;
    let stride = num_wgs.x * 64u;
    var max_pen = 0.0;
    var active_cnt = 0i;

    for (var ci = gid.x; ci < n_cand; ci = ci + stride) {
        let has_lam = (contact_bits_rw_cp[bits_stride + (ci >> 5u)] & (1u << (ci & 31u))) != 0u;
        if (!is_last_sub && !has_lam) { continue; }
        let d_tgt = contacts_rw_cp[ci].d_target;
        if (d_tgt <= 0.0) { continue; }
        let c = contacts_rw_cp[ci];
        let lam = c.lambda_n;
        if (is_last_sub) {
            let r = c.w0 * pos_rw_cp[c.v0].xyz
                + c.w1 * pos_rw_cp[c.v1].xyz
                + c.w2 * pos_rw_cp[c.v2].xyz
                + c.w3 * pos_rw_cp[c.v3].xyz;
            let sep = dot(r, vec3<f32>(c.snx, c.sny, c.snz));
            let pen_mm = max(d_tgt - sep, 0.0) * 1000.0;
            max_pen = max(max_pen, pen_mm);
            if (lam > 0.0 || sep < d_tgt) {
                active_cnt = active_cnt + 1i;
            }
        }
        if (!has_lam) { continue; }
        var imp = vec3<f32>(0.0);
        let rv = c.w0 * vel_rw_cp[c.v0].xyz
            + c.w1 * vel_rw_cp[c.v1].xyz
            + c.w2 * vel_rw_cp[c.v2].xyz
            + c.w3 * vel_rw_cp[c.v3].xyz;
        let sn = vec3<f32>(c.snx, c.sny, c.snz);
        let rel_vn = dot(rv, sn);
        if (rel_vn < -1e-8) {
            let im0 = pos_rw_cp[c.v0].w;
            let im1 = pos_rw_cp[c.v1].w;
            let im2 = pos_rw_cp[c.v2].w;
            let im3 = pos_rw_cp[c.v3].w;
            let denom = c.w0 * c.w0 * im0 + c.w1 * c.w1 * im1 + c.w2 * c.w2 * im2 + c.w3 * c.w3 * im3;
            if (denom >= 1e-11) {
                let maj_den = im0 * abs(c.w0) * vcf_rw_cp[c.v0].w
                    + im1 * abs(c.w1) * vcf_rw_cp[c.v1].w
                    + im2 * abs(c.w2) * vcf_rw_cp[c.v2].w
                    + im3 * abs(c.w3) * vcf_rw_cp[c.v3].w;
                let omega = select(1.0, clamp(denom / maj_den, 0.0, 1.0), maj_den > 1e-11);
                let j_n = omega * (rel_vn * 0.75) / denom;
                imp = -sn * j_n;
            }
        }
        contacts_rw_cp[ci].step_ix = imp.x;
        contacts_rw_cp[ci].step_iy = imp.y;
        contacts_rw_cp[ci].step_iz = imp.z;
    }
    if (is_last_sub) {
        if (max_pen > 0.0) {
            atomicMax(&state_atomic_cp[ST_MAX_PEN_BITS], bitcast<i32>(max_pen));
        }
        if (active_cnt > 0i) {
            atomicAdd(&state_atomic_cp[ST_CONTACT_CNT], active_cnt);
        }
    }
}

@compute @workgroup_size(64)
fn finalize_vert_contact_force(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= u_cp.num_verts) { return; }
    if ((u_cp.ogc_flags & 4u) == 0u) {
        vcf_rw_cp[i] = vec4<f32>(0.0);
        return;
    }
    let f_avg = vcf_rw_cp[i].xyz * u_cp.inv_substeps;
    let area = max(prev_pos_r_cp[i].w, 1e-8);
    let p_kpa = (length(f_avg) / area) * 1e-3;
    vcf_rw_cp[i] = vec4<f32>(f_avg, p_kpa);
}

// ============================================================================
// PASS 7D: RO L1-Cached Multi-WG Contact Gather Passes with L1 Bitmask Skip!
// ============================================================================
@group(0) @binding(0) var<uniform> u_cg: SimUniforms;
@group(0) @binding(1) var<storage, read_write> pos_rw_cg: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> vel_rw_cg: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> contacts_r_cg: array<ContactConstraintGpu>;
@group(0) @binding(4) var<storage, read> csr_r_cg: array<u32>;
@group(0) @binding(5) var<storage, read_write> vcf_rw_cg: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read> contact_bits_r_cg: array<u32>;

fn corner_weight_ro(ci: u32, k: u32) -> f32 {
    if (k == 0u) { return contacts_r_cg[ci].w0; }
    if (k == 1u) { return contacts_r_cg[ci].w1; }
    if (k == 2u) { return contacts_r_cg[ci].w2; }
    return contacts_r_cg[ci].w3;
}

@compute @workgroup_size(64)
fn contact_eval_vert_deg(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) num_wgs: vec3<u32>,
) {
    let n_pad = max(((u_cg.num_verts + 255u) / 256u) * 256u, 256u);
    let n_act = csr_r_cg[3u * n_pad + 2u];
    if (n_act == 0u) { return; }
    let starts_off = n_pad;
    let active_off = 3u * n_pad + 3u;
    let entries_off = 4u * n_pad + 3u;
    let max_ent = u_cg.max_contacts * 4u;
    let use_lambda_only = (d_arg.flags & 1u) != 0u;
    let bits_off = select(0u, (u_cg.max_contacts + 31u) / 32u, use_lambda_only);
    let stride = num_wgs.x * 64u;

    for (var ai = gid.x; ai < n_act; ai = ai + stride) {
        let v = csr_r_cg[active_off + ai];
        let s = csr_r_cg[starts_off + v];
        let e = min(csr_r_cg[starts_off + v + 1u], max_ent);
        var deg = 0.0;
        for (var idx = s; idx < e; idx = idx + 1u) {
            let ent = csr_r_cg[entries_off + idx];
            let ci = ent >> 2u;
            if ((contact_bits_r_cg[bits_off + (ci >> 5u)] & (1u << (ci & 31u))) == 0u) { continue; }
            let wk = abs(corner_weight_ro(ci, ent & 3u));
            if (wk > 1e-8) { deg = deg + wk; }
        }
        let cur = vcf_rw_cg[v];
        vcf_rw_cg[v] = vec4<f32>(cur.xyz, deg);
    }
}

@compute @workgroup_size(64)
fn contact_gather_pos(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) num_wgs: vec3<u32>,
) {
    let n_pad = max(((u_cg.num_verts + 255u) / 256u) * 256u, 256u);
    let n_act = csr_r_cg[3u * n_pad + 2u];
    if (n_act == 0u) { return; }
    let starts_off = n_pad;
    let active_off = 3u * n_pad + 3u;
    let entries_off = 4u * n_pad + 3u;
    let max_ent = u_cg.max_contacts * 4u;
    let stride = num_wgs.x * 64u;

    for (var ai = gid.x; ai < n_act; ai = ai + stride) {
        let v = csr_r_cg[active_off + ai];
        let p4 = pos_rw_cg[v];
        let im = p4.w * u_cg.inv_mass_scale;
        if (im <= 0.0) { continue; }
        let s = csr_r_cg[starts_off + v];
        let e = min(csr_r_cg[starts_off + v + 1u], max_ent);
        var dp = vec3<f32>(0.0);
        var any_hit = false;
        for (var idx = s; idx < e; idx = idx + 1u) {
            let ent = csr_r_cg[entries_off + idx];
            let ci = ent >> 2u;
            if ((contact_bits_r_cg[ci >> 5u] & (1u << (ci & 31u))) == 0u) { continue; }
            let wk = corner_weight_ro(ci, ent & 3u);
            if (abs(wk) <= 1e-8) { continue; }
            let imp = vec3<f32>(contacts_r_cg[ci].step_ix, contacts_r_cg[ci].step_iy, contacts_r_cg[ci].step_iz);
            dp = dp + imp * (wk * im);
            any_hit = true;
        }
        if (any_hit) {
            pos_rw_cg[v] = vec4<f32>(p4.xyz + dp, p4.w);
        }
    }
}

@compute @workgroup_size(64)
fn contact_gather_fric_and_force(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) num_wgs: vec3<u32>,
) {
    let n_pad = max(((u_cg.num_verts + 255u) / 256u) * 256u, 256u);
    let n_act = csr_r_cg[3u * n_pad + 2u];
    if (n_act == 0u) { return; }
    let starts_off = n_pad;
    let active_off = 3u * n_pad + 3u;
    let entries_off = 4u * n_pad + 3u;
    let max_ent = u_cg.max_contacts * 4u;
    let has_fric = (d_arg.flags & 1u) != 0u;
    let bits_stride = (u_cg.max_contacts + 31u) / 32u;
    let stride = num_wgs.x * 64u;

    for (var ai = gid.x; ai < n_act; ai = ai + stride) {
        let v = csr_r_cg[active_off + ai];
        let s = csr_r_cg[starts_off + v];
        let e = min(csr_r_cg[starts_off + v + 1u], max_ent);
        let p4 = pos_rw_cg[v];
        let im = p4.w * u_cg.inv_mass_scale;
        let do_pos = has_fric && im > 0.0;
        var dp = vec3<f32>(0.0);
        var f_add = vec3<f32>(0.0);
        var any_hit = false;
        for (var idx = s; idx < e; idx = idx + 1u) {
            let ent = csr_r_cg[entries_off + idx];
            let ci = ent >> 2u;
            if ((contact_bits_r_cg[bits_stride + (ci >> 5u)] & (1u << (ci & 31u))) == 0u) { continue; }
            let wk = corner_weight_ro(ci, ent & 3u);
            if (abs(wk) <= 1e-8) { continue; }
            any_hit = true;
            if (do_pos) {
                let imp = vec3<f32>(contacts_r_cg[ci].step_ix, contacts_r_cg[ci].step_iy, contacts_r_cg[ci].step_iz);
                dp = dp + imp * (wk * im);
            }
            let fn_c = contacts_r_cg[ci].lambda_n * u_cg.inv_dt_sq;
            let sn = vec3<f32>(contacts_r_cg[ci].snx, contacts_r_cg[ci].sny, contacts_r_cg[ci].snz);
            f_add = f_add + sn * (fn_c * wk);
        }
        if (any_hit) {
            if (do_pos) {
                pos_rw_cg[v] = vec4<f32>(p4.xyz + dp, p4.w);
            }
            let cur = vcf_rw_cg[v];
            vcf_rw_cg[v] = vec4<f32>(cur.xyz + f_add, cur.w);
        }
    }
}

@compute @workgroup_size(64)
fn contact_gather_vel(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(num_workgroups) num_wgs: vec3<u32>,
) {
    let n_pad = max(((u_cg.num_verts + 255u) / 256u) * 256u, 256u);
    let n_act = csr_r_cg[3u * n_pad + 2u];
    if (n_act == 0u) { return; }
    let starts_off = n_pad;
    let active_off = 3u * n_pad + 3u;
    let entries_off = 4u * n_pad + 3u;
    let max_ent = u_cg.max_contacts * 4u;
    let bits_stride = (u_cg.max_contacts + 31u) / 32u;
    let stride = num_wgs.x * 64u;

    for (var ai = gid.x; ai < n_act; ai = ai + stride) {
        let v = csr_r_cg[active_off + ai];
        let im = pos_rw_cg[v].w;
        if (im <= 0.0) { continue; }
        let s = csr_r_cg[starts_off + v];
        let e = min(csr_r_cg[starts_off + v + 1u], max_ent);
        var dv = vec3<f32>(0.0);
        var any_hit = false;
        for (var idx = s; idx < e; idx = idx + 1u) {
            let ent = csr_r_cg[entries_off + idx];
            let ci = ent >> 2u;
            if ((contact_bits_r_cg[bits_stride + (ci >> 5u)] & (1u << (ci & 31u))) == 0u) { continue; }
            let wk = corner_weight_ro(ci, ent & 3u);
            if (abs(wk) <= 1e-8) { continue; }
            let imp = vec3<f32>(contacts_r_cg[ci].step_ix, contacts_r_cg[ci].step_iy, contacts_r_cg[ci].step_iz);
            dv = dv + imp * (wk * im);
            any_hit = true;
        }
        if (any_hit) {
            let v4 = vel_rw_cg[v];
            vel_rw_cg[v] = vec4<f32>(v4.xyz + dv, v4.w);
        }
    }
}

// ============================================================================
// PASS 8: Zero-Copy Render VBO Generation + Vertex Telemetry Reduction
// ============================================================================
@group(0) @binding(0) var<uniform> u_rv: SimUniforms;
@group(0) @binding(1) var<storage, read> pos_r_rv: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> prev_pos_r_rv: array<vec4<f32>>; // .w = vert_area
@group(0) @binding(3) var<storage, read_write> vnorm_rw_rv: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> tri_lam_r_rv: array<TriLambdaGpu>;
@group(0) @binding(5) var<storage, read> tri_aux_r_rv: array<vec4<f32>>; // .w = tri_area
@group(0) @binding(6) var<storage, read> vert_tri_csr_rv: array<u32>;
@group(0) @binding(7) var<storage, read_write> render_verts_rw: array<RenderVertexGpu>;
@group(0) @binding(8) var<storage, read_write> state_atomic_rv: array<atomic<i32>>;

// Note: uses Group 1? No, we need vert_static_meta + state_atomic for colors & telemetry!
// Keep strictly <= 7 storage buffers by splitting:
//   8A: gather_vert_strain_tension (6 storage) -> writes vnorm.w = strain, vert_tension[i] = tension
//   8B: build_render_verts (6 storage) -> writes render_verts_rw directly + updates max_strain/max_tension/bend_axes!

@compute @workgroup_size(64)
fn gather_vert_strain_tension(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= u_rv.num_verts) { return; }
    let off_base = u_rv.num_verts + 1u;
    let s = vert_tri_csr_rv[i];
    let e = vert_tri_csr_rv[i + 1u];
    var max_strain = 0.0;
    var tens_sum = 0.0;
    var util_sum = 0.0;
    for (var k = s; k < e; k = k + 1u) {
        let t = vert_tri_csr_rv[off_base + k];
        let tl = tri_lam_r_rv[t];
        max_strain = max(max_strain, tl.tri_strain);
        let area = tri_aux_r_rv[t].w;
        tens_sum = tens_sum + tl.tri_tension * (area / 3.0);
        util_sum = util_sum + tl.tri_util * (area / 3.0);
    }
    let va = prev_pos_r_rv[i].w;
    var vt = 0.0;
    var vu = 0.0;
    if (va > 1e-10) {
        vt = tens_sum / va;
        vu = util_sum / va;
        atomicMax(&state_atomic_rv[ST_PEAK_CLOTH_TENS], bitcast<i32>(max(vt, 0.0)));
        atomicMax(&state_atomic_rv[ST_PEAK_CLOTH_UTIL], bitcast<i32>(max(vu, 0.0)));
    }
    let vn = vnorm_rw_rv[i].xyz;
    vnorm_rw_rv[i] = vec4<f32>(vn, max_strain);
    // Stash nodal (tension, utilization) temporarily in render_verts_rw[i] for 8A2 & 8B!
    render_verts_rw[i].px = vt;
    render_verts_rw[i].py = vu;
    render_verts_rw[i]._pad = vt;
}

// ============================================================================
// PASS 8A2: Mesh-Independent Characteristic-Length (1.5 cm) Failure & Contact Pressure Averaging (6 storage buffers)
// ============================================================================
@group(0) @binding(0) var<uniform> u_fa: SimUniforms;
@group(0) @binding(1) var<storage, read> cloth_avg_r: array<u32>;
@group(0) @binding(2) var<storage, read> seam_avg_r: array<u32>;
@group(0) @binding(3) var<storage, read> render_verts_fa: array<RenderVertexGpu>;
@group(0) @binding(4) var<storage, read> stitches_fa: array<StitchGpu>;
@group(0) @binding(5) var<storage, read_write> state_atomic_fa: array<atomic<i32>>;
@group(0) @binding(6) var<storage, read> vcf_r_fa: array<vec4<f32>>;

@compute @workgroup_size(64)
fn smooth_cloth_failure_metric(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let n = u_fa.num_verts;
    if (i >= n) { return; }
    let s = cloth_avg_r[i];
    let e = cloth_avg_r[i + 1u];
    let nnz = cloth_avg_r[n];
    let nbr_base = n + 1u;
    let wt_base = nbr_base + nnz;
    var avg_t = 0.0;
    var avg_u = 0.0;
    var avg_cp = 0.0;
    for (var k = s; k < e; k = k + 1u) {
        let u = cloth_avg_r[nbr_base + k];
        let w = bitcast<f32>(cloth_avg_r[wt_base + k]);
        let rv = render_verts_fa[u];
        avg_t = avg_t + rv.px * w;
        avg_u = avg_u + rv.py * w;
        avg_cp = avg_cp + vcf_r_fa[u].w * w;
    }
    atomicMax(&state_atomic_fa[ST_MAX_CLOTH_TENS], bitcast<i32>(max(avg_t, 0.0)));
    atomicMax(&state_atomic_fa[ST_MAX_CLOTH_UTIL], bitcast<i32>(max(avg_u, 0.0)));
    atomicMax(&state_atomic_fa[ST_MAX_CONTACT_PRESSURE], bitcast<i32>(max(avg_cp, 0.0)));
}

@compute @workgroup_size(64)
fn smooth_seam_failure_metric(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let n = u_fa.num_stitches;
    if (i >= n) { return; }
    let brk = stitches_fa[i].seam_break_n_per_cm;
    if (brk <= 0.0) { return; } // JoinedFold continuous cloth: excluded from sewn-seam rip
    let raw_t = max(stitches_fa[i].tension_n_per_cm, 0.0);
    atomicMax(&state_atomic_fa[ST_PEAK_SEAM_TENS], bitcast<i32>(raw_t));
    atomicMax(&state_atomic_fa[ST_PEAK_SEAM_UTIL], bitcast<i32>(raw_t / brk));
    let s = seam_avg_r[i];
    let e = seam_avg_r[i + 1u];
    let nnz = seam_avg_r[n];
    let nbr_base = n + 1u;
    let wt_base = nbr_base + nnz;
    var avg_st = 0.0;
    for (var k = s; k < e; k = k + 1u) {
        let j = seam_avg_r[nbr_base + k];
        let w = bitcast<f32>(seam_avg_r[wt_base + k]);
        avg_st = avg_st + stitches_fa[j].tension_n_per_cm * w;
    }
    let avg_clamped = max(avg_st, 0.0);
    atomicMax(&state_atomic_fa[ST_MAX_SEAM_TENS], bitcast<i32>(avg_clamped));
    atomicMax(&state_atomic_fa[ST_MAX_SEAM_UTIL], bitcast<i32>(avg_clamped / brk));
}

// ============================================================================
// PASS 8B: Build Zero-Copy Render VBO + Reduce Max Strain/Tension & Bend Axes
// ============================================================================
@group(0) @binding(0) var<uniform> u_br: SimUniforms;
@group(0) @binding(1) var<storage, read> pos_r_br: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> vnorm_r_br: array<vec4<f32>>; // .xyz = normal, .w = strain
@group(0) @binding(3) var<storage, read> vert_cmeta_br: array<i32>; // [cin, cout, piece_idx, weld_group]
@group(0) @binding(4) var<storage, read> bend_role_flags_br: array<u32>; // 0=none, 1=u_top, 2=u_bot, 3=l_top, 4=l_bot
@group(0) @binding(5) var<storage, read_write> render_verts_br: array<RenderVertexGpu>;
@group(0) @binding(6) var<storage, read_write> state_atomic_br: array<atomic<i32>>;
@group(0) @binding(7) var<storage, read> isect_flags_br: array<u32>;

@compute @workgroup_size(64)
fn build_render_verts(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= u_br.num_verts) { return; }
    let p = pos_r_br[i].xyz;
    if (!(abs(p.x) < 1e6) || !(abs(p.y) < 1e6) || !(abs(p.z) < 1e6)) {
        atomicStore(&state_atomic_br[ST_NON_FINITE], 1);
    }
    let vn4 = vnorm_r_br[i];
    let n = vn4.xyz;
    let strain = vn4.w;
    let tension = render_verts_br[i]._pad;
    let util = render_verts_br[i].py;

    let cm = u_br.color_mode & 0xFFu;
    let cmap = (u_br.color_mode >> 8u) & 0xFFu;
    var col = vec3<f32>(0.55, 0.60, 0.68);
    if (cm == 0u) {
        let cin = vert_cmeta_br[i * 4u];
        let cout = vert_cmeta_br[i * 4u + 1u];
        if (cin >= 0 && cout >= 0) {
            col = vec3<f32>(0.92, 0.58, 0.18);
        } else if (cin >= 0 && cin < 32) {
            col = u_br.ch_colors[u32(cin)].xyz;
        } else if (cout >= 0 && cout < 32) {
            col = u_br.ch_colors[u32(cout)].xyz;
        }
    } else if (cm == 1u) {
        col = scalar_to_rgb_cmap(strain / max(u_br.high_strain, 1.0), cmap);
    } else if (cm == 3u) {
        col = safety_factor_rgb(util);
    } else if (cm == 4u) {
        col = select(ISECT_BASE_RGB, ISECT_HIT_RGB, isect_flags_br[i] != 0u);
    } else {
        col = select(scalar_to_rgb_cmap(min(tension / max(u_br.cloth_break, 1.0), 0.999), cmap), RIP_RGB, util >= 1.0);
    }

    render_verts_br[i] = RenderVertexGpu(
        p.x, p.y, p.z,
        n.x, n.y, n.z,
        col.x, col.y, col.z,
        tension
    );

    // Parallel telemetry reductions (non-negative f32 bit-order == i32 order!)
    // Note: ST_MAX_CLOTH_TENS / ST_MAX_CLOTH_UTIL are reduced by smooth_cloth_failure_metric.
    let strain_bits = bitcast<i32>(max(strain, 0.0));
    atomicMax(&state_atomic_br[ST_MAX_STRAIN], strain_bits);
    let px_mm = i32(clamp(p.x * 1000.0, -99999999.0, 99999999.0));
    let py_mm = i32(clamp(p.y * 1000.0, -99999999.0, 99999999.0));
    let pz_mm = i32(clamp(p.z * 1000.0, -99999999.0, 99999999.0));
    atomicMin(&state_atomic_br[ST_AABB_MIN_X], px_mm);
    atomicMin(&state_atomic_br[ST_AABB_MIN_Y], py_mm);
    atomicMin(&state_atomic_br[ST_AABB_MIN_Z], pz_mm);
    atomicMax(&state_atomic_br[ST_AABB_MAX_X], px_mm);
    atomicMax(&state_atomic_br[ST_AABB_MAX_Y], py_mm);
    atomicMax(&state_atomic_br[ST_AABB_MAX_Z], pz_mm);

    let rf = bend_role_flags_br[i];
    if (rf >= 1u && rf <= 4u) {
        let base = ST_BEND_AXES + (rf - 1u) * 4u;
        atomicAdd(&state_atomic_br[base], i32(clamp(p.x * AXIS_FIXED_SCALE, -1e8, 1e8)));
        atomicAdd(&state_atomic_br[base + 1u], i32(clamp(p.y * AXIS_FIXED_SCALE, -1e8, 1e8)));
        atomicAdd(&state_atomic_br[base + 2u], i32(clamp(p.z * AXIS_FIXED_SCALE, -1e8, 1e8)));
        atomicAdd(&state_atomic_br[base + 3u], 1);
    }
}

// ============================================================================
// PASS 9: Telemetry Reductions (Chamber Volumes, Seam Tension, Weights) & Seam VBO
// ============================================================================
@group(0) @binding(0) var<uniform> u_tel: SimUniforms;
@group(0) @binding(1) var<storage, read> pos_r_tel: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> chamber_tris_r: array<vec4<u32>>; // [i0, i1, i2, chamber_slot]
@group(0) @binding(3) var<storage, read> stitches_r_tel: array<StitchGpu>;
@group(0) @binding(4) var<storage, read> weight_binds_r: array<WeightBindGpu>;
@group(0) @binding(5) var<storage, read_write> state_atomic_tel: array<atomic<i32>>;

@compute @workgroup_size(64)
fn reduce_chamber_volumes(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= u_tel.num_chamber_tris) { return; }
    let ct = chamber_tris_r[idx];
    let a = pos_r_tel[ct.x].xyz;
    let b = pos_r_tel[ct.y].xyz;
    let c = pos_r_tel[ct.z].xyz;
    let vol_l = dot(a, cross(b, c)) * (1000.0 / 6.0);
    let slot = ct.w;
    if (slot < 32u) {
        atomicAdd(&state_atomic_tel[ST_CHAMBER_VOLS + slot], i32(clamp(vol_l * VOL_FIXED_SCALE, -1e8, 1e8)));
    }
}

@compute @workgroup_size(64)
fn reduce_stitch_telemetry(@builtin(global_invocation_id) gid: vec3<u32>) {
    let s = gid.x;
    if (s >= u_tel.num_stitches) { return; }
    let brk = stitches_r_tel[s].seam_break_n_per_cm;
    if (brk <= 0.0) { return; }
    let t = max(stitches_r_tel[s].tension_n_per_cm, 0.0);
    atomicMax(&state_atomic_tel[ST_MAX_SEAM_TENS], bitcast<i32>(t));
    atomicMax(&state_atomic_tel[ST_MAX_SEAM_UTIL], bitcast<i32>(t / brk));
}

@compute @workgroup_size(64)
fn reduce_weight_centroids(@builtin(global_invocation_id) gid: vec3<u32>) {
    let k = gid.x;
    if (k >= u_tel.num_weight_bindings) { return; }
    let wb = weight_binds_r[k];
    if (wb.weight_slot >= 16u) { return; }
    let p = pos_r_tel[wb.vert_idx].xyz * wb.wt;
    let base = ST_WEIGHTS + wb.weight_slot * 4u;
    atomicAdd(&state_atomic_tel[base], i32(clamp(p.x * WEIGHT_FIXED_SCALE, -1e8, 1e8)));
    atomicAdd(&state_atomic_tel[base + 1u], i32(clamp(p.y * WEIGHT_FIXED_SCALE, -1e8, 1e8)));
    atomicAdd(&state_atomic_tel[base + 2u], i32(clamp(p.z * WEIGHT_FIXED_SCALE, -1e8, 1e8)));
}

// ============================================================================
// PASS 10: Zero-Copy Seam Line VBO Generation
// ============================================================================
@group(0) @binding(0) var<uniform> u_sl: SimUniforms;
@group(0) @binding(1) var<storage, read> pos_r_sl: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> stitches_r_sl: array<StitchGpu>;
@group(0) @binding(3) var<storage, read> seam_edges_r_sl: array<SeamEdgeMetaGpu>;
@group(0) @binding(4) var<storage, read_write> seam_line_verts_rw: array<LineVertexGpu>;
@group(0) @binding(5) var<storage, read_write> highlight_line_verts_rw: array<LineVertexGpu>;

@compute @workgroup_size(64)
fn build_seam_lines(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= u_sl.num_seam_edges) { return; }
    let se = seam_edges_r_sl[idx];
    let pa = pos_r_sl[se.v0].xyz;
    let pb = pos_r_sl[se.v1].xyz;
    let is_hl = (u_sl.highlighted_seam_idx >= 0) && (i32(se.seam_idx) == u_sl.highlighted_seam_idx);

    let cm = u_sl.color_mode & 0xFFu;
    let cmap = (u_sl.color_mode >> 8u) & 0xFFu;
    var col = vec3<f32>(se.r, se.g, se.b);
    if (cm == 1u || cm == 2u || cm == 3u) {
        let t0 = select(0.0, stitches_r_sl[se.stitch0].tension_n_per_cm, se.stitch0 < u_sl.num_stitches);
        let t1 = select(0.0, stitches_r_sl[se.stitch1].tension_n_per_cm, se.stitch1 < u_sl.num_stitches);
        let b0 = select(u_sl.seam_break, stitches_r_sl[se.stitch0].seam_break_n_per_cm, se.stitch0 < u_sl.num_stitches);
        let b1 = select(u_sl.seam_break, stitches_r_sl[se.stitch1].seam_break_n_per_cm, se.stitch1 < u_sl.num_stitches);
        let c0 = select(u_sl.cloth_break, stitches_r_sl[se.stitch0].cloth_break_n_per_cm, se.stitch0 < u_sl.num_stitches);
        let c1 = select(u_sl.cloth_break, stitches_r_sl[se.stitch1].cloth_break_n_per_cm, se.stitch1 < u_sl.num_stitches);
        let eff0 = select(b0, c0, b0 <= 0.0);
        let eff1 = select(b1, c1, b1 <= 0.0);
        let u_seam = max(t0 / max(eff0, 1.0), t1 / max(eff1, 1.0));
        if (cm == 3u) {
            col = safety_factor_rgb(u_seam);
        } else {
            col = heat_rgb_cmap(u_seam, cmap);
        }
    }

    let v_idx = idx * 2u;
    if (is_hl) {
        // Degenerate zero-length line in normal seam pass; bright cyan in highlight pass
        seam_line_verts_rw[v_idx] = LineVertexGpu(pa.x, pa.y, pa.z, col.x, col.y, col.z);
        seam_line_verts_rw[v_idx + 1u] = LineVertexGpu(pa.x, pa.y, pa.z, col.x, col.y, col.z);
        highlight_line_verts_rw[v_idx] = LineVertexGpu(pa.x, pa.y, pa.z, 0.13, 0.83, 0.93);
        highlight_line_verts_rw[v_idx + 1u] = LineVertexGpu(pb.x, pb.y, pb.z, 0.13, 0.83, 0.93);
    } else {
        seam_line_verts_rw[v_idx] = LineVertexGpu(pa.x, pa.y, pa.z, col.x, col.y, col.z);
        seam_line_verts_rw[v_idx + 1u] = LineVertexGpu(pb.x, pb.y, pb.z, col.x, col.y, col.z);
        highlight_line_verts_rw[v_idx] = LineVertexGpu(0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        highlight_line_verts_rw[v_idx + 1u] = LineVertexGpu(0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    }
}

// ============================================================================
// PASS 11: GPU Stackless Rope LBVH Non-Adjacent Edge-Triangle Intersection Counter (5 storage buffers)
// ============================================================================
@group(0) @binding(0) var<uniform> u_isect: SimUniforms;
@group(0) @binding(1) var<storage, read> pos_r_isect: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> prim_geom_r_isect: array<u32>;
@group(0) @binding(3) var<storage, read> lbvh_nodes_r_isect: array<vec4<u32>>;
@group(0) @binding(4) var<storage, read> vert_cmeta_isect: array<i32>;
@group(0) @binding(5) var<storage, read_write> state_atomic_isect: array<atomic<i32>>;
@group(0) @binding(6) var<storage, read_write> isect_flags_rw: array<atomic<u32>>;

@compute @workgroup_size(64)
fn clear_isect_flags(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x < u_isect.num_verts) {
        atomicStore(&isect_flags_rw[gid.x], 0u);
    }
}

@compute @workgroup_size(64)
fn detect_mesh_intersections(@builtin(global_invocation_id) gid: vec3<u32>) {
    let e_li = gid.x;
    if (e_li >= u_isect.num_edges || u_isect.num_tris == 0u) { return; }

    let n_t = u_isect.num_tris;
    let eb = n_t * 8u + e_li * 12u;
    let ev0 = prim_geom_r_isect[eb + 0u];
    let ev1 = prim_geom_r_isect[eb + 1u];
    let wg0 = bitcast<i32>(prim_geom_r_isect[eb + 2u]);
    let wg1 = bitcast<i32>(prim_geom_r_isect[eb + 3u]);

    let p0 = pos_r_isect[ev0].xyz;
    let p1 = pos_r_isect[ev1].xyz;
    let d = p1 - p0;
    let emin = min(p0, p1);
    let emax = max(p0, p1);
    let t_total = lbvh_node_count(n_t);
    let qe_lo = lbvh_quant_lo(emin, u_isect.lbvh_qmin.xyz, u_isect.lbvh_qscale.xyz);
    let qe_hi = lbvh_quant_hi(emax, u_isect.lbvh_qmin.xyz, u_isect.lbvh_qscale.xyz);

    var hits = 0i;
    var node = 0u;
    while (node < t_total) {
        let nd = lbvh_nodes_r_isect[node];
        let hit = qe_hi.x >= (nd.x & 0xFFFFu) && qe_lo.x <= (nd.y >> 16u)
            && qe_hi.y >= (nd.x >> 16u) && qe_lo.y <= (nd.z & 0xFFFFu)
            && qe_hi.z >= (nd.y & 0xFFFFu) && qe_lo.z <= (nd.z >> 16u);
        let is_leaf = (nd.w & 0x80000000u) != 0u;
        if (!hit) {
            node = select(nd.w, node + 1u, is_leaf);
            continue;
        }
        node = node + 1u;
        if (!is_leaf) {
            continue;
        }
        let m = nd.w & 0x7FFFFFFFu;
        let tb = m * 8u;
        let wga = bitcast<i32>(prim_geom_r_isect[tb + 4u]);
        let wgb = bitcast<i32>(prim_geom_r_isect[tb + 5u]);
        let wgc = bitcast<i32>(prim_geom_r_isect[tb + 6u]);
        if (wg0 == wga || wg0 == wgb || wg0 == wgc
            || wg1 == wga || wg1 == wgb || wg1 == wgc)
        {
            continue;
        }

        let ti0 = prim_geom_r_isect[tb + 0u];
        let ti1 = prim_geom_r_isect[tb + 1u];
        let ti2 = prim_geom_r_isect[tb + 2u];
        let pa = pos_r_isect[ti0].xyz;
        let pb = pos_r_isect[ti1].xyz;
        let pc = pos_r_isect[ti2].xyz;
        let e1 = pb - pa;
        let e2 = pc - pa;
        let hv = cross(d, e2);
        let det = dot(e1, hv);
        if (abs(det) < 1e-10) { continue; }
        let inv_det = 1.0 / det;
        let sv = p0 - pa;
        let u = dot(sv, hv) * inv_det;
        if (u <= 1e-4 || u >= 1.0 - 1e-4) { continue; }
        let qv = cross(sv, e1);
        let v = dot(d, qv) * inv_det;
        if (v <= 1e-4 || u + v >= 1.0 - 1e-4) { continue; }
        let seg_t = dot(e2, qv) * inv_det;
        if (seg_t > 1e-4 && seg_t < 1.0 - 1e-4) {
            hits = hits + 1i;
            atomicStore(&isect_flags_rw[ti0], 1u);
            atomicStore(&isect_flags_rw[ti1], 1u);
            atomicStore(&isect_flags_rw[ti2], 1u);
        }
    }

    if (hits > 0i) {
        atomicStore(&isect_flags_rw[ev0], 1u);
        atomicStore(&isect_flags_rw[ev1], 1u);
        atomicAdd(&state_atomic_isect[ST_INTERSECT_CNT], hits);
    }
}

// ============================================================================
// PASS 13: GPU-Resident Per-Substep Polytropic Sealed Gas + Valve/Hose Flow (4 storage buffers)
// Exact CPU pneumatics.rs parity:
//   - Adiabatic compression/expansion work T *= (V_prev / V)^(gamma - 1)
//   - Per-substep ISO 6358 compressible orifice + Darcy-Weisbach hose bisection
//   - Thin-fabric wall thermal relaxation (tau = 0.35 s)
//   - GPU-owned live gas state across async pipelined frames (zero CPU overwrite)
// ============================================================================
@group(0) @binding(0) var<uniform> u_gas: SimUniforms;
@group(0) @binding(1) var<storage, read_write> state_atomic_gas: array<atomic<i32>>;
@group(0) @binding(2) var<storage, read_write> live_gas_rw: array<LiveGasGpu>;
@group(0) @binding(3) var<storage, read_write> state_f32_gas: array<f32>;
@group(0) @binding(4) var<storage, read> gas_ctrl_r: array<GasCtrlGpu>;

const GAS_PI: f32 = 3.14159265359;
const GAS_P_ATM: f32 = 101325.0;
const GAS_MIN_GAUGE_PA: f32 = -95000.0;
const GAS_R_AIR: f32 = 287.05;
const GAS_T_AIR: f32 = 293.15;
const GAS_GAMMA: f32 = 1.4;
const GAS_CV_AIR: f32 = 717.625; // R_AIR / (GAMMA - 1)
const GAS_H_WALL: f32 = 25.0;    // overall wall heat transfer coeff W/(m^2*K)
const GAS_MU_AIR: f32 = 1.81e-5;
const GAS_ORIFICE_CD: f32 = 0.65;
const GAS_HOSE_MINOR_K: f32 = 1.5;

fn gpu_orifice_mass_flow_kg_s(p_up_abs: f32, p_down_abs: f32, orifice_diam_m: f32, t_up_k: f32) -> f32 {
    if (p_up_abs <= p_down_abs || p_up_abs <= 1.0 || orifice_diam_m <= 1e-6) {
        return 0.0;
    }
    let rt = GAS_R_AIR * clamp(t_up_k, 100.0, 2000.0);
    let area = 0.25 * GAS_PI * orifice_diam_m * orifice_diam_m;
    let r = clamp(p_down_abs / p_up_abs, 0.0, 1.0);
    // (2 / (gamma + 1))^(gamma / (gamma - 1)) = 0.5282817877
    let r_crit = 0.52828179;
    if (r <= r_crit) {
        // (2 / (gamma + 1))^((gamma + 1) / (gamma - 1)) = (2 / 2.4)^6 = 0.33489798
        let choked_term = (GAS_GAMMA / rt) * 0.33489798;
        return GAS_ORIFICE_CD * area * p_up_abs * sqrt(choked_term);
    } else {
        let r_safe = max(r, 1e-6);
        let p1 = pow(r_safe, 2.0 / GAS_GAMMA);
        let p2 = pow(r_safe, (GAS_GAMMA + 1.0) / GAS_GAMMA);
        let sub_term = (2.0 * GAS_GAMMA / (rt * (GAS_GAMMA - 1.0))) * max(p1 - p2, 0.0);
        return GAS_ORIFICE_CD * area * p_up_abs * sqrt(sub_term);
    }
}

fn gpu_hose_pressure_drop_pa(mdot: f32, p_mean_abs: f32, hose_diam_m: f32, hose_len_m: f32, t_k: f32) -> f32 {
    if (mdot <= 1e-12 || hose_diam_m <= 1e-6 || p_mean_abs <= 1.0) {
        return 0.0;
    }
    let rt = GAS_R_AIR * clamp(t_k, 100.0, 2000.0);
    let area = 0.25 * GAS_PI * hose_diam_m * hose_diam_m;
    let rho = max(p_mean_abs / rt, 0.02);
    let re = (4.0 * mdot) / (GAS_PI * hose_diam_m * GAS_MU_AIR);
    var f_darcy: f32;
    if (re <= 2300.0) {
        f_darcy = 64.0 / max(re, 1.0);
    } else if (re >= 4000.0) {
        f_darcy = 0.3164 * pow(re, -0.25);
    } else {
        let t = (re - 2300.0) / 1700.0;
        let f_lam = 64.0 / 2300.0;
        let f_turb = 0.3164 * 0.12574334; // 4000^-0.25
        f_darcy = f_lam + t * (f_turb - f_lam);
    }
    let k_tot = f_darcy * (max(hose_len_m, 0.0) / hose_diam_m) + GAS_HOSE_MINOR_K;
    return k_tot * (mdot * mdot) / (2.0 * rho * area * area);
}

// Coupled series Valve -> Hose mass flow (fill direction)
fn gpu_coupled_valve_hose_flow_kg_s(
    p_up_abs: f32,
    p_down_abs: f32,
    orifice_diam_m: f32,
    hose_diam_m: f32,
    hose_len_m: f32,
    t_up_k: f32,
) -> f32 {
    if (p_up_abs <= p_down_abs + 1e-3 || orifice_diam_m <= 1e-6 || hose_diam_m <= 1e-6) {
        return 0.0;
    }
    var lo = p_down_abs;
    var hi = p_up_abs;
    for (var it = 0u; it < 24u; it = it + 1u) {
        let mid = 0.5 * (lo + hi);
        let mdot = gpu_orifice_mass_flow_kg_s(p_up_abs, mid, orifice_diam_m, t_up_k);
        let p_hose_mean = 0.5 * (mid + p_down_abs);
        let dp_hose = gpu_hose_pressure_drop_pa(mdot, p_hose_mean, hose_diam_m, hose_len_m, t_up_k);
        let residual = (mid - p_down_abs) - dp_hose;
        if (residual < 0.0) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let p_mid = 0.5 * (lo + hi);
    return gpu_orifice_mass_flow_kg_s(p_up_abs, p_mid, orifice_diam_m, t_up_k);
}

// Coupled series Hose -> Valve mass flow (vent direction: chamber -> hose -> valve -> exhaust)
fn gpu_coupled_hose_valve_vent_flow_kg_s(
    p_up_abs: f32,
    p_down_abs: f32,
    orifice_diam_m: f32,
    hose_diam_m: f32,
    hose_len_m: f32,
    t_up_k: f32,
) -> f32 {
    if (p_up_abs <= p_down_abs + 1e-3 || orifice_diam_m <= 1e-6 || hose_diam_m <= 1e-6) {
        return 0.0;
    }
    var lo = p_down_abs;
    var hi = p_up_abs;
    for (var it = 0u; it < 24u; it = it + 1u) {
        let mid = 0.5 * (lo + hi);
        let mdot = gpu_orifice_mass_flow_kg_s(mid, p_down_abs, orifice_diam_m, t_up_k);
        let p_hose_mean = 0.5 * (p_up_abs + mid);
        let dp_hose = gpu_hose_pressure_drop_pa(mdot, p_hose_mean, hose_diam_m, hose_len_m, t_up_k);
        let residual = (p_up_abs - mid) - dp_hose;
        if (residual > 0.0) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let p_mid = 0.5 * (lo + hi);
    return gpu_orifice_mass_flow_kg_s(p_mid, p_down_abs, orifice_diam_m, t_up_k);
}

@compute @workgroup_size(32)
fn frame_init_sealed_gas(@builtin(global_invocation_id) gid: vec3<u32>) {
    let cid = gid.x;
    if (cid >= 32u) { return; }
    let ctrl = gas_ctrl_r[cid];
    var g = live_gas_rw[cid];
    let sealed_active = (ctrl.flags & 1u) != 0u;
    let force_init = (ctrl.flags & 2u) != 0u;
    if (!sealed_active) {
        g.p_gauge_pa = ctrl.p_regulated_pa;
        g.air_mass_kg = ctrl.init_air_mass_kg;
        g.temp_k = ctrl.init_temp_k;
        g.last_vol_m3 = ctrl.init_last_vol_m3;
        g.flow_accum_kg = 0.0;
        g.spool_pos = 0.0;
    } else if (force_init || g.air_mass_kg <= 1e-12) {
        g.p_gauge_pa = select(ctrl.p_regulated_pa, max(ctrl.init_air_mass_kg * GAS_R_AIR * ctrl.init_temp_k / max(ctrl.init_last_vol_m3, 1e-6) - GAS_P_ATM, GAS_MIN_GAUGE_PA), (ctrl.flags & 4u) != 0u);
        g.air_mass_kg = ctrl.init_air_mass_kg;
        g.temp_k = ctrl.init_temp_k;
        g.last_vol_m3 = ctrl.init_last_vol_m3;
        g.flow_accum_kg = 0.0;
        g.spool_pos = ctrl._gpad;
    } else {
        // Active sealed / flow-limited chamber continuing from previous GPU frame: keep live GPU gas state!
        g.flow_accum_kg = 0.0;
    }
    live_gas_rw[cid] = g;
    if (ctrl.vol_slot < 32u) {
        if (sealed_active) {
            state_f32_gas[8u + ctrl.vol_slot] = g.p_gauge_pa;
            state_f32_gas[40u + ctrl.vol_slot] = g.temp_k;
            state_f32_gas[72u + ctrl.vol_slot] = g.air_mass_kg;
            state_f32_gas[104u + ctrl.vol_slot] = 0.0;
        } else {
            // Regulated / startup-ramp mode: zero temp_k so CPU telemetry harvest does not
            // overwrite target_pressures_pa with the mid-ramp effective pressure.
            state_f32_gas[40u + ctrl.vol_slot] = 0.0;
            state_f32_gas[104u + ctrl.vol_slot] = 0.0;
        }
    }
}

@compute @workgroup_size(32)
fn clear_substep_chamber_vols(@builtin(global_invocation_id) gid: vec3<u32>) {
    let slot = gid.x;
    if (slot < 32u) {
        atomicStore(&state_atomic_gas[ST_CHAMBER_VOLS + slot], 0);
    }
}

@compute @workgroup_size(32)
fn update_sealed_gas_substep(@builtin(global_invocation_id) gid: vec3<u32>) {
    let cid = gid.x;
    if (cid >= 32u) { return; }
    let ctrl = gas_ctrl_r[cid];
    if ((ctrl.flags & 1u) == 0u || ctrl.vol_slot >= 32u) { return; }
    var g = live_gas_rw[cid];

    let vol_l = abs(f32(atomicLoad(&state_atomic_gas[ST_CHAMBER_VOLS + ctrl.vol_slot])) / VOL_FIXED_SCALE);
    let vol_m3 = max(vol_l * 0.001, 1e-6);

    var temp_k = g.temp_k;
    if (!(temp_k > 10.0) || !(temp_k < 10000.0)) { temp_k = GAS_T_AIR; }

    // 1. Adiabatic compression/expansion work from live substep volume change
    if (g.last_vol_m3 > 1e-6 && abs(g.last_vol_m3 - vol_m3) > 1e-12) {
        let v_ratio = clamp(g.last_vol_m3 / vol_m3, 0.5, 2.0);
        temp_k = temp_k * pow(v_ratio, GAS_GAMMA - 1.0);
    }

    // 2. Valve spool response lag & optional proportional pressure regulator
    let p_ch_abs = max(g.air_mass_kg * GAS_R_AIR * temp_k / vol_m3, GAS_P_ATM * 0.05);
    let p_ch_gauge = p_ch_abs - GAS_P_ATM;
    let is_reg_ctrl = ((ctrl.flags & 4u) != 0u) && (ctrl.valve_dir == 0);
    var spool_target = 0.0;
    if (is_reg_ctrl) {
        spool_target = clamp((ctrl.p_regulated_pa - p_ch_gauge) / 5000.0, -1.0, 1.0);
    } else if (ctrl.valve_dir > 0) {
        spool_target = 1.0;
    } else if (ctrl.valve_dir < 0) {
        spool_target = -1.0;
    }
    var spool = g.spool_pos;
    if (ctrl.valve_open_frac > 1e-5) {
        let av = 1.0 - exp(-u_gas.dt / ctrl.valve_open_frac);
        spool = clamp(spool + (spool_target - spool) * av, -1.0, 1.0);
    } else {
        spool = spool_target;
    }
    g.spool_pos = spool;

    // 3. Exact per-substep coupled ISO 6358 orifice + Darcy-Weisbach hose mass transfer
    //    with upstream T, physical hose->valve vent ordering, and optional leakage
    var mdot = 0.0;
    if (spool > 1e-4) {
        let d_eff = ctrl.orifice_diam_m * sqrt(spool);
        if (ctrl.p_res_abs_pa >= p_ch_abs) {
            mdot = gpu_coupled_valve_hose_flow_kg_s(
                ctrl.p_res_abs_pa,
                p_ch_abs,
                d_eff,
                ctrl.hose_diam_m,
                ctrl.hose_len_m,
                GAS_T_AIR,
            );
        } else {
            mdot = -gpu_coupled_hose_valve_vent_flow_kg_s(
                p_ch_abs,
                ctrl.p_res_abs_pa,
                d_eff,
                ctrl.hose_diam_m,
                ctrl.hose_len_m,
                temp_k,
            );
        }
    } else if (spool < -1e-4) {
        let d_eff = ctrl.orifice_diam_m * sqrt(-spool);
        if (p_ch_abs >= GAS_P_ATM) {
            mdot = -gpu_coupled_hose_valve_vent_flow_kg_s(
                p_ch_abs,
                GAS_P_ATM,
                d_eff,
                ctrl.hose_diam_m,
                ctrl.hose_len_m,
                temp_k,
            );
        } else {
            mdot = gpu_coupled_valve_hose_flow_kg_s(
                GAS_P_ATM,
                p_ch_abs,
                d_eff,
                ctrl.hose_diam_m,
                ctrl.hose_len_m,
                GAS_T_AIR,
            );
        }
    }
    if (ctrl.leak_diam_m > 1e-7) {
        if (p_ch_abs > GAS_P_ATM + 1e-3) {
            mdot = mdot - gpu_orifice_mass_flow_kg_s(p_ch_abs, GAS_P_ATM, ctrl.leak_diam_m, temp_k);
        } else if (p_ch_abs + 1e-3 < GAS_P_ATM) {
            mdot = mdot + gpu_orifice_mass_flow_kg_s(GAS_P_ATM, p_ch_abs, ctrl.leak_diam_m, GAS_T_AIR);
        }
    }

    let m_prev = max(g.air_mass_kg, 1e-9);
    var m_next = g.air_mass_kg + mdot * u_gas.dt;
    let m_atm_min = GAS_P_ATM * vol_m3 / (GAS_R_AIR * max(temp_k, 100.0));
    var has_tgt = false;
    var p_tgt_abs = GAS_P_ATM;
    if (is_reg_ctrl) {
        has_tgt = true;
        p_tgt_abs = max(GAS_P_ATM + max(ctrl.p_regulated_pa, GAS_MIN_GAUGE_PA), GAS_P_ATM * 0.05);
    } else if (spool > 1e-4) {
        has_tgt = true;
        p_tgt_abs = ctrl.p_res_abs_pa;
    } else if (spool < -1e-4 || ctrl.leak_diam_m > 1e-7) {
        has_tgt = true;
        p_tgt_abs = GAS_P_ATM;
    }
    if (has_tgt) {
        if (p_ch_abs < p_tgt_abs) {
            let dm_eq = max(((p_tgt_abs * vol_m3 / GAS_R_AIR) - m_prev * temp_k) / (GAS_GAMMA * GAS_T_AIR), 0.0);
            m_next = min(m_next, m_prev + dm_eq);
        } else if (p_ch_abs > p_tgt_abs) {
            let m_eq = m_prev * pow(clamp(p_tgt_abs / p_ch_abs, 0.01, 1.0), 1.0 / GAS_GAMMA);
            m_next = max(m_next, m_eq);
        } else {
            m_next = m_prev;
        }
    }
    m_next = max(max(m_next, m_atm_min * 0.05), 1e-9);
    let dm = m_next - g.air_mass_kg;

    // 3. Open-system first-law energy balance (fill h_in = c_p*T_res, isentropic vent)
    if (dm > 1e-12) {
        temp_k = (m_prev * temp_k + dm * GAS_GAMMA * GAS_T_AIR) / max(m_next, 1e-9);
    } else if (dm < -1e-12) {
        let m_ratio = clamp(m_next / m_prev, 0.5, 1.0);
        temp_k = temp_k * pow(m_ratio, GAS_GAMMA - 1.0);
    }

    // 4. Physical V/A-scaled chamber wall thermal relaxation toward ambient
    let area = select(4.83597586 * pow(vol_m3, 0.6666667), ctrl.surface_area_m2, ctrl.surface_area_m2 > 1e-6);
    let tau = clamp((m_next * GAS_CV_AIR) / (GAS_H_WALL * area), 0.05, 60.0);
    let decay = exp(-u_gas.dt / tau);
    temp_k = clamp(GAS_T_AIR + (temp_k - GAS_T_AIR) * decay, GAS_T_AIR * 0.55, GAS_T_AIR * 2.0);

    let p_abs = m_next * GAS_R_AIR * temp_k / vol_m3;
    let p_gauge = clamp(p_abs - GAS_P_ATM, GAS_MIN_GAUGE_PA, ctrl.p_cap_pa);

    g.air_mass_kg = m_next;
    g.temp_k = temp_k;
    g.last_vol_m3 = vol_m3;
    g.p_gauge_pa = p_gauge;
    g.flow_accum_kg = g.flow_accum_kg + dm;
    live_gas_rw[cid] = g;

    // Mirror live pressure, temperature, air mass & frame-accumulated flow into state_f32
    state_f32_gas[8u + ctrl.vol_slot] = p_gauge;
    state_f32_gas[40u + ctrl.vol_slot] = temp_k;
    state_f32_gas[72u + ctrl.vol_slot] = m_next;
    state_f32_gas[104u + ctrl.vol_slot] = g.flow_accum_kg;
}
