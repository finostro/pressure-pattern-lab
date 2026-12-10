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

const HASH_BUCKETS: u32 = 16384u;
const HASH_MASK: u32 = 16383u;
// Layout offsets inside unified `hash_data: array<atomic<u32>>`:
const HASH_OFF_COUNTS: u32 = 0u;        // [0 .. 16384)
const HASH_OFF_STARTS: u32 = 16384u;    // [16384 .. 32769)  (16385 entries)
const HASH_OFF_CURSOR: u32 = 32769u;    // [32769 .. 49153)  (16384 entries)
const HASH_OFF_BLOCKS: u32 = 49153u;    // [49153 .. 49217)  (64 block sums)
const HASH_OFF_CONTACT_CNT: u32 = 49217u;
const HASH_OFF_CAND_CNT: u32 = 49218u;
const HASH_OFF_RESERVED: u32 = 49219u;
const HASH_OFF_ENTRIES: u32 = 49220u;   // [49220 .. 49220 + max_hash_entries), followed by ogc_bounds[num_verts]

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
    d_target: f32,

    lambda_n: f32,
    step_ix: f32,
    step_iy: f32,
    step_iz: f32,

    key_hi: u32,
    key_lo: u32,
    is_active: u32,
    _pad: u32,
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

fn hash_cell(ix: i32, iy: i32, iz: i32) -> u32 {
    let h = (bitcast<u32>(ix) * 73856093u) ^ (bitcast<u32>(iy) * 19349663u) ^ (bitcast<u32>(iz) * 83492791u);
    return h & HASH_MASK;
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
fn copy_pressure_pos(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= u_weld.num_verts) { return; }
    ppos_rw_weld[i] = pos_r_weld[i];
}

@compute @workgroup_size(64)
fn weld_pressure_pos(@builtin(global_invocation_id) gid: vec3<u32>) {
    let g = gid.x;
    if (g >= u_weld.num_weld_groups) { return; }
    let off_base = u_weld.num_weld_groups + 1u;
    let s = weld_groups_buf[g];
    let e = weld_groups_buf[g + 1u];
    let cnt = e - s;
    if (cnt < 2u) { return; }
    var mean = vec3<f32>(0.0);
    for (var k = s; k < e; k = k + 1u) {
        let vi = weld_groups_buf[off_base + k];
        mean = mean + pos_r_weld[vi].xyz;
    }
    mean = mean / f32(cnt);
    for (var k = s; k < e; k = k + 1u) {
        let vi = weld_groups_buf[off_base + k];
        let d = pos_r_weld[vi].xyz - mean;
        if (dot(d, d) > u_weld.weld_tol_sq) {
            return;
        }
    }
    for (var k = s; k < e; k = k + 1u) {
        let vi = weld_groups_buf[off_base + k];
        ppos_rw_weld[vi] = vec4<f32>(mean, pos_r_weld[vi].w);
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

@compute @workgroup_size(64)
fn project_stitches(@builtin(global_invocation_id) gid: vec3<u32>) {
    let local_idx = gid.x;
    if (local_idx >= d_arg.count) { return; }
    let s = color_order_st[d_arg.start + local_idx];
    var st = stitches_rw[s];
    let pa4 = pos_rw_st[st.v_a];
    let pb4 = pos_rw_st[st.v_b];
    let d = pb4.xyz - pa4.xyz;
    let dist = length(d);
    if (dist < 1e-9) { return; }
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

@compute @workgroup_size(64)
fn project_woven_tris(@builtin(global_invocation_id) gid: vec3<u32>) {
    let local_idx = gid.x;
    if (local_idx >= d_arg.count) { return; }
    let t = color_order_wv[d_arg.start + local_idx];
    let wt = tri_woven_r_wv[t];
    let reset_lam = (d_arg.flags & 1u) != 0u;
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

@compute @workgroup_size(64)
fn project_cloth_edges(@builtin(global_invocation_id) gid: vec3<u32>) {
    let local_idx = gid.x;
    if (local_idx >= d_arg.count) { return; }
    let e = color_order_ed[d_arg.start + local_idx];
    var ed = edges_rw[e];
    let pa4 = pos_rw_ed[ed.v0];
    let pb4 = pos_rw_ed[ed.v1];
    let d = pb4.xyz - pa4.xyz;
    let dist = length(d);
    if (dist < 1e-9) { return; }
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
fn apply_rayleigh_damping(@builtin(global_invocation_id) gid: vec3<u32>) {
    let local_idx = gid.x;
    if (local_idx >= d_arg.count) { return; }
    let e = color_order_ed[d_arg.start + local_idx];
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

@compute @workgroup_size(64)
fn project_bending_pairs(@builtin(global_invocation_id) gid: vec3<u32>) {
    let local_idx = gid.x;
    if (local_idx >= d_arg.count || u_bd.bend_alpha >= 1e29) { return; }
    let b = color_order_bd[d_arg.start + local_idx];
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
        if ((d_arg.flags & 1u) != 0u && u_con.contact_friction > 1e-4) {
            let prev = prev_pos_r_con[i].xyz;
            let dtx = p4.x - prev.x;
            let dtz = p4.z - prev.z;
            let dt_len = sqrt(dtx * dtx + dtz * dtz);
            let max_fric = u_con.contact_friction * pen;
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
        if ((d_arg.flags & 2u) != 0u && u_con.contact_friction > 1e-4) {
            let prev = prev_pos_r_con[i].xyz;
            let dtx = p4.x - prev.x;
            let dtz = p4.z - prev.z;
            let dt_len = sqrt(dtx * dtx + dtz * dtz);
            let max_fric = u_con.contact_friction * dp_n;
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
// PASS 6: OGC Displacement Bounds, Spatial Hash Build & Narrow-Phase Detection
// ============================================================================
@group(0) @binding(0) var<uniform> u_ogc: SimUniforms;
@group(0) @binding(1) var<storage, read_write> pos_rw_ogc: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read_write> detect_pos_rw_ogc: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> hash_data_ogc: array<atomic<u32>>;
@group(0) @binding(4) var<storage, read_write> state_atomic_ogc: array<atomic<i32>>;
@group(0) @binding(5) var<storage, read_write> redetect_ind_rw: array<u32>;

@compute @workgroup_size(64)
fn init_contact_detection(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= u_ogc.num_verts) { return; }
    detect_pos_rw_ogc[i] = pos_rw_ogc[i];
    let ogc_off = HASH_OFF_ENTRIES + u_ogc.max_hash_entries;
    let init_b = max(OGC_GAMMA_F32 * u_ogc.r_query, 1e-5);
    atomicStore(&hash_data_ogc[ogc_off + i], bitcast<u32>(init_b));
    if (i == 0u) {
        atomicStore(&hash_data_ogc[HASH_OFF_CAND_CNT], 0u);
        atomicStore(&state_atomic_ogc[ST_OGC_SATURATED], 0);
    }
}

@compute @workgroup_size(64)
fn clamp_ogc_pos(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= u_ogc.num_verts || (u_ogc.ogc_flags & 1u) == 0u) { return; }
    let p4 = pos_rw_ogc[i];
    let dp = detect_pos_rw_ogc[i].xyz;
    let d = p4.xyz - dp;
    let len_sq = dot(d, d);
    let ogc_off = HASH_OFF_ENTRIES + u_ogc.max_hash_entries;
    let bv = bitcast<f32>(atomicLoad(&hash_data_ogc[ogc_off + i]));
    if (len_sq > bv * bv) {
        let s = bv * inverseSqrt(len_sq);
        pos_rw_ogc[i] = vec4<f32>(dp + d * s, p4.w);
    }
}

@compute @workgroup_size(64)
fn check_ogc_saturation(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= u_ogc.num_verts || (u_ogc.ogc_flags & 1u) == 0u) { return; }
    let p = pos_rw_ogc[i].xyz;
    let dp = detect_pos_rw_ogc[i].xyz;
    let d = p - dp;
    let ogc_off = HASH_OFF_ENTRIES + u_ogc.max_hash_entries;
    let bv = bitcast<f32>(atomicLoad(&hash_data_ogc[ogc_off + i]));
    if (dot(d, d) >= (0.98 * 0.98) * bv * bv) {
        atomicStore(&state_atomic_ogc[ST_OGC_SATURATED], 1);
    }
}

@compute @workgroup_size(1)
fn prepare_ogc_redetect_indirect() {
    let sat = atomicExchange(&state_atomic_ogc[ST_OGC_SATURATED], 0);
    let redet_on = (sat != 0) && ((u_ogc.ogc_flags & 1u) != 0u) && (u_ogc.num_tris > 0u);
    if (redet_on) {
        atomicAdd(&state_atomic_ogc[ST_OGC_REDETECT_CNT], 1);
    }
    let v_wg = select(0u, max((u_ogc.num_verts + 63u) / 64u, 1u), redet_on);
    let t_wg = select(0u, max((u_ogc.num_tris + 63u) / 64u, 1u), redet_on);
    let e_wg = select(0u, (u_ogc.num_edges + 63u) / 64u, redet_on && u_ogc.num_edges > 0u);
    let h_wg = select(0u, HASH_BUCKETS / 256u, redet_on);
    let one_wg = select(0u, 1u, redet_on);

    redetect_ind_rw[0] = v_wg; redetect_ind_rw[1] = 1u; redetect_ind_rw[2] = 1u; redetect_ind_rw[3] = 0u;
    redetect_ind_rw[4] = t_wg; redetect_ind_rw[5] = 1u; redetect_ind_rw[6] = 1u; redetect_ind_rw[7] = 0u;
    redetect_ind_rw[8] = e_wg; redetect_ind_rw[9] = 1u; redetect_ind_rw[10] = 1u; redetect_ind_rw[11] = 0u;
    redetect_ind_rw[12] = h_wg; redetect_ind_rw[13] = 1u; redetect_ind_rw[14] = 1u; redetect_ind_rw[15] = 0u;
    redetect_ind_rw[16] = one_wg; redetect_ind_rw[17] = 1u; redetect_ind_rw[18] = 1u; redetect_ind_rw[19] = 0u;
}

@group(0) @binding(0) var<uniform> u_sh: SimUniforms;
@group(0) @binding(1) var<storage, read> pos_r_sh: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> tri_woven_r_sh: array<WovenTriGpu>;
@group(0) @binding(3) var<storage, read_write> tri_aabb_rw: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> tri_cells_rw: array<vec4<i32>>;
@group(0) @binding(5) var<storage, read_write> hash_data: array<atomic<u32>>;

@compute @workgroup_size(256)
fn hash_clear(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i < HASH_BUCKETS) {
        atomicStore(&hash_data[HASH_OFF_COUNTS + i], 0u);
    }
}

@compute @workgroup_size(64)
fn hash_count(@builtin(global_invocation_id) gid: vec3<u32>) {
    let t = gid.x;
    if (t >= u_sh.num_tris) { return; }
    let wt = tri_woven_r_sh[t];
    let pa = pos_r_sh[wt.i0].xyz;
    let pb = pos_r_sh[wt.i1].xyz;
    let pc = pos_r_sh[wt.i2].xyz;
    let pad_s = select(0.5 * u_sh.r_query, 1e-4, (d_arg.flags & 2u) != 0u);
    let pad = vec3<f32>(pad_s);
    let mn = min(min(pa, pb), pc) - pad;
    let mx = max(max(pa, pb), pc) + pad;
    tri_aabb_rw[t * 2u] = vec4<f32>(mn, 0.0);
    tri_aabb_rw[t * 2u + 1u] = vec4<f32>(mx, 0.0);

    let inv_cell = 1.0 / u_sh.contact_cell;
    let ix0 = i32(floor(mn.x * inv_cell));
    let iy0 = i32(floor(mn.y * inv_cell));
    let iz0 = i32(floor(mn.z * inv_cell));
    let ix1 = min(i32(floor(mx.x * inv_cell)), ix0 + 5);
    let iy1 = min(i32(floor(mx.y * inv_cell)), iy0 + 5);
    let iz1 = min(i32(floor(mx.z * inv_cell)), iz0 + 5);
    tri_cells_rw[t * 2u] = vec4<i32>(ix0, iy0, iz0, 1);
    tri_cells_rw[t * 2u + 1u] = vec4<i32>(ix1, iy1, iz1, 0);

    for (var ix = ix0; ix <= ix1; ix = ix + 1) {
        for (var iy = iy0; iy <= iy1; iy = iy + 1) {
            for (var iz = iz0; iz <= iz1; iz = iz + 1) {
                let h = hash_cell(ix, iy, iz);
                atomicAdd(&hash_data[HASH_OFF_COUNTS + h], 1u);
            }
        }
    }
}

var<workgroup> wg_scan: array<u32, 256>;

@compute @workgroup_size(256)
fn hash_scan_blocks(
    @builtin(workgroup_id) wgid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let tid = lid.x;
    let idx = wgid.x * 256u + tid;
    let val = atomicLoad(&hash_data[HASH_OFF_COUNTS + idx]);
    wg_scan[tid] = val;
    workgroupBarrier();

    var offset = 1u;
    for (var s = 0u; s < 8u; s = s + 1u) {
        var add_v = 0u;
        if (tid >= offset) {
            add_v = wg_scan[tid - offset];
        }
        workgroupBarrier();
        wg_scan[tid] = wg_scan[tid] + add_v;
        workgroupBarrier();
        offset = offset << 1u;
    }

    let excl = wg_scan[tid] - val;
    atomicStore(&hash_data[HASH_OFF_STARTS + idx], excl);
    if (tid == 255u) {
        atomicStore(&hash_data[HASH_OFF_BLOCKS + wgid.x], wg_scan[255]);
    }
}

@compute @workgroup_size(64)
fn hash_scan_block_sums(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let val = atomicLoad(&hash_data[HASH_OFF_BLOCKS + tid]);
    wg_scan[tid] = val;
    workgroupBarrier();

    var offset = 1u;
    for (var s = 0u; s < 6u; s = s + 1u) {
        var add_v = 0u;
        if (tid >= offset) {
            add_v = wg_scan[tid - offset];
        }
        workgroupBarrier();
        wg_scan[tid] = wg_scan[tid] + add_v;
        workgroupBarrier();
        offset = offset << 1u;
    }

    let excl = wg_scan[tid] - val;
    atomicStore(&hash_data[HASH_OFF_BLOCKS + tid], excl);
    if (tid == 63u) {
        atomicStore(&hash_data[HASH_OFF_STARTS + HASH_BUCKETS], wg_scan[63]);
    }
}

@compute @workgroup_size(256)
fn hash_add_block_offsets(
    @builtin(workgroup_id) wgid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let idx = wgid.x * 256u + lid.x;
    let base = atomicLoad(&hash_data[HASH_OFF_BLOCKS + wgid.x]);
    let s = atomicLoad(&hash_data[HASH_OFF_STARTS + idx]) + base;
    atomicStore(&hash_data[HASH_OFF_STARTS + idx], s);
    atomicStore(&hash_data[HASH_OFF_CURSOR + idx], s);
}

@compute @workgroup_size(64)
fn hash_scatter(@builtin(global_invocation_id) gid: vec3<u32>) {
    let t = gid.x;
    if (t >= u_sh.num_tris) { return; }
    let c0 = tri_cells_rw[t * 2u];
    if (c0.w == 0) { return; }
    let c1 = tri_cells_rw[t * 2u + 1u];
    for (var ix = c0.x; ix <= c1.x; ix = ix + 1) {
        for (var iy = c0.y; iy <= c1.y; iy = iy + 1) {
            for (var iz = c0.z; iz <= c1.z; iz = iz + 1) {
                let h = hash_cell(ix, iy, iz);
                let dst = atomicAdd(&hash_data[HASH_OFF_CURSOR + h], 1u);
                if (dst < u_sh.max_hash_entries) {
                    atomicStore(&hash_data[HASH_OFF_ENTRIES + dst], t);
                }
            }
        }
    }
}

// ============================================================================
// PASS 6B: Edge Spatial Hash Count & Scatter (5 storage buffers)
// ============================================================================
@group(0) @binding(0) var<uniform> u_esh: SimUniforms;
@group(0) @binding(1) var<storage, read> pos_r_esh: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> edge_geom_r_esh: array<EdgeContactGeomGpu>;
@group(0) @binding(3) var<storage, read_write> edge_aabb_rw: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> edge_cells_rw: array<vec4<i32>>;
@group(0) @binding(5) var<storage, read_write> hash_data_esh: array<atomic<u32>>;

@compute @workgroup_size(64)
fn edge_hash_count(@builtin(global_invocation_id) gid: vec3<u32>) {
    let e = gid.x;
    if (e >= u_esh.num_edges) { return; }
    let eg = edge_geom_r_esh[e];
    let pa = pos_r_esh[eg.v0].xyz;
    let pb = pos_r_esh[eg.v1].xyz;
    let pad = vec3<f32>(0.5 * u_esh.r_query);
    let mn = min(pa, pb) - pad;
    let mx = max(pa, pb) + pad;
    edge_aabb_rw[e * 2u] = vec4<f32>(mn, 0.0);
    edge_aabb_rw[e * 2u + 1u] = vec4<f32>(mx, 0.0);

    let inv_cell = 1.0 / u_esh.contact_cell;
    let ix0 = i32(floor(mn.x * inv_cell));
    let iy0 = i32(floor(mn.y * inv_cell));
    let iz0 = i32(floor(mn.z * inv_cell));
    let ix1 = min(i32(floor(mx.x * inv_cell)), ix0 + 5);
    let iy1 = min(i32(floor(mx.y * inv_cell)), iy0 + 5);
    let iz1 = min(i32(floor(mx.z * inv_cell)), iz0 + 5);
    edge_cells_rw[e * 2u] = vec4<i32>(ix0, iy0, iz0, 1);
    edge_cells_rw[e * 2u + 1u] = vec4<i32>(ix1, iy1, iz1, 0);

    for (var ix = ix0; ix <= ix1; ix = ix + 1) {
        for (var iy = iy0; iy <= iy1; iy = iy + 1) {
            for (var iz = iz0; iz <= iz1; iz = iz + 1) {
                let h = hash_cell(ix, iy, iz);
                atomicAdd(&hash_data_esh[HASH_OFF_COUNTS + h], 1u);
            }
        }
    }
}

@compute @workgroup_size(64)
fn edge_hash_scatter(@builtin(global_invocation_id) gid: vec3<u32>) {
    let e = gid.x;
    if (e >= u_esh.num_edges) { return; }
    let c0 = edge_cells_rw[e * 2u];
    if (c0.w == 0) { return; }
    let c1 = edge_cells_rw[e * 2u + 1u];
    for (var ix = c0.x; ix <= c1.x; ix = ix + 1) {
        for (var iy = c0.y; iy <= c1.y; iy = iy + 1) {
            for (var iz = c0.z; iz <= c1.z; iz = iz + 1) {
                let h = hash_cell(ix, iy, iz);
                let dst = atomicAdd(&hash_data_esh[HASH_OFF_CURSOR + h], 1u);
                if (dst < u_esh.max_hash_entries) {
                    atomicStore(&hash_data_esh[HASH_OFF_ENTRIES + dst], e);
                }
            }
        }
    }
}

// ============================================================================
// PASS 7A: GPU VT Proximity Detection + Persistent Side Memory + OGC Bounds (7 storage buffers)
// ============================================================================
@group(0) @binding(0) var<uniform> u_cd: SimUniforms;
@group(0) @binding(1) var<storage, read> pos_r_cd: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> tri_geom_r_cd: array<TriContactGeomGpu>;
@group(0) @binding(3) var<storage, read> tri_aabb_r_cd: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> hash_data_cd: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read> vert_cmeta_cd: array<i32>;
@group(0) @binding(6) var<storage, read_write> side_mem_vt_rw: array<u32>;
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

@compute @workgroup_size(64)
fn contact_detect(@builtin(global_invocation_id) gid: vec3<u32>) {
    let v = gid.x;
    if (v >= u_cd.num_verts) { return; }
    let p = pos_r_cd[v].xyz;

    let mem_base = v * VT_SIDE_SLOTS;
    var prev_mem: array<u32, 32>;
    var n_prev = 0u;
    for (var s = 0u; s < VT_SIDE_SLOTS; s = s + 1u) {
        let entry = side_mem_vt_rw[mem_base + s];
        if (entry != 0u) {
            prev_mem[n_prev] = entry;
            n_prev = n_prev + 1u;
        }
    }

    var next_mem: array<u32, 32>;
    var next_dist: array<f32, 32>;
    var n_next = 0u;

    let half_rq = 0.5 * u_cd.r_query;
    let qmin = p - vec3<f32>(half_rq);
    let qmax = p + vec3<f32>(half_rq);
    let inv_cell = 1.0 / u_cd.contact_cell;
    let qx0 = i32(floor(qmin.x * inv_cell));
    let qx1 = min(i32(floor(qmax.x * inv_cell)), qx0 + 5);
    let qy0 = i32(floor(qmin.y * inv_cell));
    let qy1 = min(i32(floor(qmax.y * inv_cell)), qy0 + 5);
    let qz0 = i32(floor(qmin.z * inv_cell));
    let qz1 = min(i32(floor(qmax.z * inv_cell)), qz0 + 5);

    let vmeta_idx = v * 4u;
    let vp = vert_cmeta_cd[vmeta_idx + 2u];
    let vg = vert_cmeta_cd[vmeta_idx + 3u];
    let v_uv = get_vert_rest_uv(v);
    let excl_off_base = u_cd.num_verts * 6u;
    let excl_data_base = u_cd.num_verts * 7u + 1u;
    let excl_s = u32(vert_cmeta_cd[excl_off_base + v]);
    let excl_e = u32(vert_cmeta_cd[excl_off_base + v + 1u]);

    let d_contact = u_cd.d_contact;
    let r_q_sq = u_cd.r_query * u_cd.r_query;
    let tan_init_sq = (d_contact * 1.5) * (d_contact * 1.5);
    let tan_keep = max(d_contact * 3.0, u_cd.r_query * 0.55);
    let tan_keep_sq = tan_keep * tan_keep;
    let ogc_off = HASH_OFF_ENTRIES + u_cd.max_hash_entries;

    for (var ix = qx0; ix <= qx1; ix = ix + 1) {
        for (var iy = qy0; iy <= qy1; iy = iy + 1) {
            for (var iz = qz0; iz <= qz1; iz = iz + 1) {
                let h = hash_cell(ix, iy, iz);
                let b_start = atomicLoad(&hash_data_cd[HASH_OFF_STARTS + h]);
                let b_end = min(atomicLoad(&hash_data_cd[HASH_OFF_STARTS + h + 1u]), u_cd.max_hash_entries);
                for (var bi = b_start; bi < b_end; bi = bi + 1u) {
                    let t = atomicLoad(&hash_data_cd[HASH_OFF_ENTRIES + bi]);
                    let mn = tri_aabb_r_cd[t * 2u].xyz;
                    let mx = tri_aabb_r_cd[t * 2u + 1u].xyz;
                    let tx0 = i32(floor(mn.x * inv_cell));
                    let tx1 = min(i32(floor(mx.x * inv_cell)), tx0 + 5);
                    let ty0 = i32(floor(mn.y * inv_cell));
                    let ty1 = min(i32(floor(mx.y * inv_cell)), ty0 + 5);
                    let tz0 = i32(floor(mn.z * inv_cell));
                    let tz1 = min(i32(floor(mx.z * inv_cell)), tz0 + 5);
                    if (ix < tx0 || ix > tx1 || iy < ty0 || iy > ty1 || iz < tz0 || iz > tz1) {
                        continue;
                    }
                    if (ix != max(qx0, tx0) || iy != max(qy0, ty0) || iz != max(qz0, tz0)) {
                        continue;
                    }
                    if (qmax.x < mn.x || qmin.x > mx.x
                        || qmax.y < mn.y || qmin.y > mx.y
                        || qmax.z < mn.z || qmin.z > mx.z)
                    {
                        continue;
                    }

                    let tg = tri_geom_r_cd[t];
                    let wga = vert_cmeta_cd[tg.i0 * 4u + 3u];
                    let wgb = vert_cmeta_cd[tg.i1 * 4u + 3u];
                    let wgc = vert_cmeta_cd[tg.i2 * 4u + 3u];
                    if (wga == vg || wgb == vg || wgc == vg) {
                        continue;
                    }

                    let a = pos_r_cd[tg.i0].xyz;
                    let b = pos_r_cd[tg.i1].xyz;
                    let c = pos_r_cd[tg.i2].xyz;
                    let cp_res = closest_point_on_triangle(p, a, b, c);
                    let r = p - cp_res[0];
                    let bary = cp_res[1];
                    let dist_sq = dot(r, r);
                    if (dist_sq >= r_q_sq) {
                        continue;
                    }

                    var eff_d = d_contact;
                    if (vp == tg.piece_idx) {
                        let thresh = d_contact * 3.0;
                        let uva = get_vert_rest_uv(tg.i0);
                        let uvb = get_vert_rest_uv(tg.i1);
                        let uvc = get_vert_rest_uv(tg.i2);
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

                    let a_in_excl = excl_contains_cd(excl_data_base, excl_s, excl_e, wga);
                    let b_in_excl = excl_contains_cd(excl_data_base, excl_s, excl_e, wgb);
                    let c_in_excl = excl_contains_cd(excl_data_base, excl_s, excl_e, wgc);
                    let is_hinge = a_in_excl || b_in_excl || c_in_excl;
                    if (is_hinge) {
                        if ((bary.x <= 1e-4 || a_in_excl)
                            && (bary.y <= 1e-4 || b_in_excl)
                            && (bary.z <= 1e-4 || c_in_excl))
                        {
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

                    let n_raw = cross(b - a, c - a);
                    let n_len_sq = dot(n_raw, n_raw);
                    if (n_len_sq < 1e-22) {
                        continue;
                    }
                    let n_unit = n_raw * inverseSqrt(n_len_sq);
                    let plane_sep = dot(r, n_unit);
                    let tan_sq = max(dist_sq - plane_sep * plane_sep, 0.0);

                    let dist = sqrt(dist_sq);
                    let bound_dist = select(max(dist, d_contact * 0.25), dist, is_hinge);
                    let b_bits = bitcast<u32>(max(OGC_GAMMA_F32 * bound_dist, 1e-5));
                    atomicMin(&hash_data_cd[ogc_off + v], b_bits);
                    atomicMin(&hash_data_cd[ogc_off + tg.i0], b_bits);
                    atomicMin(&hash_data_cd[ogc_off + tg.i1], b_bits);
                    atomicMin(&hash_data_cd[ogc_off + tg.i2], b_bits);

                    var prev_side = 0i;
                    for (var ps = 0u; ps < n_prev; ps = ps + 1u) {
                        if ((prev_mem[ps] >> 2u) == t) {
                            prev_side = select(-1i, 1i, (prev_mem[ps] & 3u) == 2u);
                            break;
                        }
                    }
                    var side = 0i;
                    let geo_side = select(-1i, 1i, plane_sep >= 0.0);
                    let use_ogc_cd = (u_cd.ogc_flags & 1u) != 0u;
                    if (prev_side != 0i) {
                        if (tan_sq <= tan_keep_sq) {
                            if (use_ogc_cd && prev_side != geo_side) {
                                if (tan_sq <= tan_init_sq) { side = geo_side; }
                            } else {
                                side = prev_side;
                            }
                        }
                    } else if (tan_sq <= tan_init_sq) {
                        side = select(-1i, 1i, plane_sep >= 0.0);
                    }
                    if (side == 0i) {
                        continue;
                    }

                    var dup = false;
                    for (var ns = 0u; ns < n_next; ns = ns + 1u) {
                        if ((next_mem[ns] >> 2u) == t) {
                            dup = true;
                            break;
                        }
                    }
                    if (dup) {
                        continue;
                    }

                    let packed = (t << 2u) | select(1u, 2u, side > 0i);
                    if (n_next < VT_SIDE_SLOTS) {
                        next_mem[n_next] = packed;
                        next_dist[n_next] = dist;
                        n_next = n_next + 1u;
                    } else {
                        var worst_k = 0u;
                        for (var k = 1u; k < VT_SIDE_SLOTS; k = k + 1u) {
                            let wt = next_mem[worst_k] >> 2u;
                            let kt = next_mem[k] >> 2u;
                            if (next_dist[k] > next_dist[worst_k]
                                || (next_dist[k] == next_dist[worst_k] && kt > wt))
                            {
                                worst_k = k;
                            }
                        }
                        let wt = next_mem[worst_k] >> 2u;
                        if (dist < next_dist[worst_k] || (dist == next_dist[worst_k] && t < wt)) {
                            next_mem[worst_k] = packed;
                            next_dist[worst_k] = dist;
                        }
                    }

                    if (dist <= eff_d * 5.2) {
                        let slot = atomicAdd(&hash_data_cd[HASH_OFF_CAND_CNT], 1u);
                        if (slot < u_cd.max_contacts) {
                            cands_rw_cd[slot] = ContactCandidateGpu(
                                v, tg.i0, tg.i1, tg.i2,
                                v, t, 0u, side,
                                0.0, 0.0, 0.0, eff_d,
                            );
                        }
                    }
                }
            }
        }
    }

    for (var s = 0u; s < VT_SIDE_SLOTS; s = s + 1u) {
        side_mem_vt_rw[mem_base + s] = select(0u, next_mem[s], s < n_next);
    }
}

// ============================================================================
// PASS 7A-EE: GPU EE Proximity Detection + Persistent Side Memory + OGC Bounds (7 storage buffers)
// ============================================================================
@group(0) @binding(0) var<uniform> u_ee: SimUniforms;
@group(0) @binding(1) var<storage, read> pos_r_ee: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> edge_geom_r_ee: array<EdgeContactGeomGpu>;
@group(0) @binding(3) var<storage, read> edge_aabb_r_ee: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> hash_data_ee: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read> vert_cmeta_ee: array<i32>;
@group(0) @binding(6) var<storage, read_write> side_mem_ee_rw: array<vec2<u32>>;
@group(0) @binding(7) var<storage, read_write> cands_rw_ee: array<ContactCandidateGpu>;

fn excl_contains_ee(off_base: u32, start: u32, end: u32, needle: i32) -> bool {
    var lo = start;
    var hi = end;
    while (lo < hi) {
        let mid = (lo + hi) >> 1u;
        let val = vert_cmeta_ee[off_base + mid];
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

@compute @workgroup_size(64)
fn contact_detect_ee(@builtin(global_invocation_id) gid: vec3<u32>) {
    let ea = gid.x;
    if (ea >= u_ee.num_edges) { return; }
    let eg_a = edge_geom_r_ee[ea];
    let amn = edge_aabb_r_ee[ea * 2u].xyz;
    let amx = edge_aabb_r_ee[ea * 2u + 1u].xyz;

    let mem_base = ea * EE_SIDE_SLOTS;
    var prev_mem: array<vec2<u32>, 32>;
    var n_prev = 0u;
    for (var s = 0u; s < EE_SIDE_SLOTS; s = s + 1u) {
        let entry = side_mem_ee_rw[mem_base + s];
        if (entry.x != 0u) {
            prev_mem[n_prev] = entry;
            n_prev = n_prev + 1u;
        }
    }

    var next_mem: array<vec2<u32>, 32>;
    var next_dist: array<f32, 32>;
    var n_next = 0u;

    let inv_cell = 1.0 / u_ee.contact_cell;
    let qx0 = i32(floor(amn.x * inv_cell));
    let qx1 = min(i32(floor(amx.x * inv_cell)), qx0 + 5);
    let qy0 = i32(floor(amn.y * inv_cell));
    let qy1 = min(i32(floor(amx.y * inv_cell)), qy0 + 5);
    let qz0 = i32(floor(amn.z * inv_cell));
    let qz1 = min(i32(floor(amx.z * inv_cell)), qz0 + 5);

    let p0 = pos_r_ee[eg_a.v0].xyz;
    let p1 = pos_r_ee[eg_a.v1].xyz;
    let d_contact = u_ee.d_contact;
    let r_q_sq = u_ee.r_query * u_ee.r_query;
    let off_b = u_ee.num_verts * 6u;
    let dat_b = u_ee.num_verts * 7u + 1u;
    let s0 = u32(vert_cmeta_ee[off_b + eg_a.v0]);
    let e0 = u32(vert_cmeta_ee[off_b + eg_a.v0 + 1u]);
    let s1 = u32(vert_cmeta_ee[off_b + eg_a.v1]);
    let e1 = u32(vert_cmeta_ee[off_b + eg_a.v1 + 1u]);
    let ogc_off = HASH_OFF_ENTRIES + u_ee.max_hash_entries;

    for (var ix = qx0; ix <= qx1; ix = ix + 1) {
        for (var iy = qy0; iy <= qy1; iy = iy + 1) {
            for (var iz = qz0; iz <= qz1; iz = iz + 1) {
                let h = hash_cell(ix, iy, iz);
                let b_start = atomicLoad(&hash_data_ee[HASH_OFF_STARTS + h]);
                let b_end = min(atomicLoad(&hash_data_ee[HASH_OFF_STARTS + h + 1u]), u_ee.max_hash_entries);
                for (var bi = b_start; bi < b_end; bi = bi + 1u) {
                    let eb = atomicLoad(&hash_data_ee[HASH_OFF_ENTRIES + bi]);
                    if (eb <= ea) { continue; }

                    let bmn = edge_aabb_r_ee[eb * 2u].xyz;
                    let bmx = edge_aabb_r_ee[eb * 2u + 1u].xyz;
                    let bx0 = i32(floor(bmn.x * inv_cell));
                    let bx1 = min(i32(floor(bmx.x * inv_cell)), bx0 + 5);
                    let by0 = i32(floor(bmn.y * inv_cell));
                    let by1 = min(i32(floor(bmx.y * inv_cell)), by0 + 5);
                    let bz0 = i32(floor(bmn.z * inv_cell));
                    let bz1 = min(i32(floor(bmx.z * inv_cell)), bz0 + 5);
                    if (ix < bx0 || ix > bx1 || iy < by0 || iy > by1 || iz < bz0 || iz > bz1) {
                        continue;
                    }
                    if (ix != max(qx0, bx0) || iy != max(qy0, by0) || iz != max(qz0, bz0)) {
                        continue;
                    }
                    if (amx.x < bmn.x || amn.x > bmx.x
                        || amx.y < bmn.y || amn.y > bmx.y
                        || amx.z < bmn.z || amn.z > bmx.z)
                    {
                        continue;
                    }

                    let eg_b = edge_geom_r_ee[eb];
                    if (eg_a.wg0 == eg_b.wg0 || eg_a.wg0 == eg_b.wg1
                        || eg_a.wg1 == eg_b.wg0 || eg_a.wg1 == eg_b.wg1)
                    {
                        continue;
                    }

                    let q0 = pos_r_ee[eg_b.v0].xyz;
                    let q1 = pos_r_ee[eg_b.v1].xyz;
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
                    if (eg_a.piece_idx == eg_b.piece_idx) {
                        let thresh = d_contact * 3.0;
                        let a_umin = min(eg_a.u0, eg_a.u1) - thresh;
                        let a_umax = max(eg_a.u0, eg_a.u1) + thresh;
                        let a_vmin = min(eg_a.rv0, eg_a.rv1) - thresh;
                        let a_vmax = max(eg_a.rv0, eg_a.rv1) + thresh;
                        let b_umin = min(eg_b.u0, eg_b.u1);
                        let b_umax = max(eg_b.u0, eg_b.u1);
                        let b_vmin = min(eg_b.rv0, eg_b.rv1);
                        let b_vmax = max(eg_b.rv0, eg_b.rv1);
                        if (a_umax >= b_umin && a_umin <= b_umax && a_vmax >= b_vmin && a_vmin <= b_vmax) {
                            let rd2 = dist_sq_seg_seg_2d(
                                vec2<f32>(eg_a.u0, eg_a.rv0),
                                vec2<f32>(eg_a.u1, eg_a.rv1),
                                vec2<f32>(eg_b.u0, eg_b.rv0),
                                vec2<f32>(eg_b.u1, eg_b.rv1),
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

                    let wgb0 = i32(eg_b.wg0);
                    let wgb1 = i32(eg_b.wg1);
                    let a0_b0 = excl_contains_ee(dat_b, s0, e0, wgb0);
                    let a0_b1 = excl_contains_ee(dat_b, s0, e0, wgb1);
                    let a1_b0 = excl_contains_ee(dat_b, s1, e1, wgb0);
                    let a1_b1 = excl_contains_ee(dat_b, s1, e1, wgb1);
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
                    for (var ps = 0u; ps < n_prev; ps = ps + 1u) {
                        if (prev_mem[ps].x == target_key) {
                            has_prev = true;
                            prev_sn = unpack_oct_normal_f32(bitcast<f32>(prev_mem[ps].y));
                            break;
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

                    let bound_dist = select(max(dist, d_contact * 0.25), dist, is_hinge);
                    let b_bits = bitcast<u32>(max(OGC_GAMMA_F32 * bound_dist, 1e-5));
                    atomicMin(&hash_data_ee[ogc_off + eg_a.v0], b_bits);
                    atomicMin(&hash_data_ee[ogc_off + eg_a.v1], b_bits);
                    atomicMin(&hash_data_ee[ogc_off + eg_b.v0], b_bits);
                    atomicMin(&hash_data_ee[ogc_off + eg_b.v1], b_bits);

                    if (!has_sn) {
                        continue;
                    }

                    var dup = false;
                    for (var ns = 0u; ns < n_next; ns = ns + 1u) {
                        if (next_mem[ns].x == target_key) {
                            dup = true;
                            break;
                        }
                    }
                    if (dup) {
                        continue;
                    }

                    let packed = vec2<u32>(target_key, bitcast<u32>(pack_oct_normal_f32(sn)));
                    if (n_next < EE_SIDE_SLOTS) {
                        next_mem[n_next] = packed;
                        next_dist[n_next] = dist;
                        n_next = n_next + 1u;
                    } else {
                        var worst_k = 0u;
                        for (var k = 1u; k < EE_SIDE_SLOTS; k = k + 1u) {
                            let wk = next_mem[worst_k].x;
                            let kk = next_mem[k].x;
                            if (next_dist[k] > next_dist[worst_k]
                                || (next_dist[k] == next_dist[worst_k] && kk > wk))
                            {
                                worst_k = k;
                            }
                        }
                        if (dist < next_dist[worst_k]
                            || (dist == next_dist[worst_k] && target_key < next_mem[worst_k].x))
                        {
                            next_mem[worst_k] = packed;
                            next_dist[worst_k] = dist;
                        }
                    }

                    if (dist <= cand_reach) {
                        let slot = atomicAdd(&hash_data_ee[HASH_OFF_CAND_CNT], 1u);
                        if (slot < u_ee.max_contacts) {
                            cands_rw_ee[slot] = ContactCandidateGpu(
                                eg_a.v0, eg_a.v1, eg_b.v0, eg_b.v1,
                                0x80000000u | ea, eb, 1u, 0i,
                                sn.x, sn.y, sn.z, eff_d,
                            );
                        }
                    }
                }
            }
        }
    }

    for (var s = 0u; s < EE_SIDE_SLOTS; s = s + 1u) {
        side_mem_ee_rw[mem_base + s] = select(vec2<u32>(0u), next_mem[s], s < n_next);
    }
}

// ============================================================================
// PASS 7B: Substep Constraint Refresh & Per-Vertex Sorted CSR Build (6 storage buffers)
// ============================================================================
@group(0) @binding(0) var<uniform> u_rf: SimUniforms;
@group(0) @binding(1) var<storage, read> pos_r_rf: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> cands_r_rf: array<ContactCandidateGpu>;
@group(0) @binding(3) var<storage, read_write> contacts_rw_rf: array<ContactConstraintGpu>;
@group(0) @binding(4) var<storage, read_write> csr_rw_rf: array<atomic<u32>>;
@group(0) @binding(5) var<storage, read_write> hash_data_rf: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read_write> indirect_args_rf: array<u32>;

@compute @workgroup_size(1)
fn clear_substep_contacts() {
    atomicStore(&hash_data_rf[HASH_OFF_CONTACT_CNT], 0u);
    let n_cand = min(atomicLoad(&hash_data_rf[HASH_OFF_CAND_CNT]), u_rf.max_contacts);
    let cand_wg = (n_cand + 63u) / 64u;
    indirect_args_rf[16] = cand_wg;
    indirect_args_rf[17] = 1u;
    indirect_args_rf[18] = 1u;
    indirect_args_rf[19] = 0u;
}

@compute @workgroup_size(64)
fn refresh_contacts_substep(@builtin(global_invocation_id) gid: vec3<u32>) {
    let ci = gid.x;
    let n_cand = min(atomicLoad(&hash_data_rf[HASH_OFF_CAND_CNT]), u_rf.max_contacts);
    if (ci >= n_cand) { return; }
    let cand = cands_r_rf[ci];
    let r_keep = u_rf.r_query * 1.5;

    var w0 = 0.0;
    var w1 = 0.0;
    var w2 = 0.0;
    var w3 = 0.0;
    var sn = vec3<f32>(0.0);

    if (cand.kind == 0u) {
        let p = pos_r_rf[cand.v0].xyz;
        let a = pos_r_rf[cand.v1].xyz;
        let b = pos_r_rf[cand.v2].xyz;
        let c = pos_r_rf[cand.v3].xyz;
        let res = vt_signed_distance_gpu(p, a, b, c, f32(cand.side_i32), cand.d_target);
        if (!res.valid || res.dist > r_keep) { return; }
        w0 = 1.0;
        w1 = -res.bary.x;
        w2 = -res.bary.y;
        w3 = -res.bary.z;
        sn = res.sn;
    } else {
        let p0 = pos_r_rf[cand.v0].xyz;
        let p1 = pos_r_rf[cand.v1].xyz;
        let q0 = pos_r_rf[cand.v2].xyz;
        let q1 = pos_r_rf[cand.v3].xyz;
        let psn = vec3<f32>(cand.snx, cand.sny, cand.snz);
        let res = ee_signed_distance_gpu(p0, p1, q0, q1, psn);
        if (!res.valid || res.dist > r_keep) { return; }
        w0 = 1.0 - res.s;
        w1 = res.s;
        w2 = -(1.0 - res.r);
        w3 = -res.r;
        sn = res.sn;
    }

    let slot = atomicAdd(&hash_data_rf[HASH_OFF_CONTACT_CNT], 1u);
    if (slot < u_rf.max_contacts) {
        contacts_rw_rf[slot] = ContactConstraintGpu(
            cand.v0, cand.v1, cand.v2, cand.v3,
            w0, w1, w2, w3,
            sn.x, sn.y, sn.z, cand.d_target,
            0.0, 0.0, 0.0, 0.0,
            cand.key_hi, cand.key_lo, 0u, 0u,
        );
        if (abs(w0) > 1e-8) { atomicAdd(&csr_rw_rf[cand.v0], 1u); }
        if (abs(w1) > 1e-8) { atomicAdd(&csr_rw_rf[cand.v1], 1u); }
        if (abs(w2) > 1e-8) { atomicAdd(&csr_rw_rf[cand.v2], 1u); }
        if (abs(w3) > 1e-8) { atomicAdd(&csr_rw_rf[cand.v3], 1u); }
    }
}

@compute @workgroup_size(1)
fn prepare_substep_contact_indirect() {
    let cnt = min(atomicLoad(&hash_data_rf[HASH_OFF_CONTACT_CNT]), u_rf.max_contacts);
    let n_pad = max(((u_rf.num_verts + 255u) / 256u) * 256u, 256u);
    atomicStore(&csr_rw_rf[3u * n_pad + 257u], cnt);
    let has_c = cnt > 0u;
    let c_wg = (cnt + 63u) / 64u;
    let v_wg = select(0u, (u_rf.num_verts + 63u) / 64u, has_c);
    let scan_wg = select(0u, (u_rf.num_verts + 255u) / 256u, has_c);
    let one_wg = select(0u, 1u, has_c);

    indirect_args_rf[0] = c_wg; indirect_args_rf[1] = 1u; indirect_args_rf[2] = 1u; indirect_args_rf[3] = 0u;
    indirect_args_rf[4] = v_wg; indirect_args_rf[5] = 1u; indirect_args_rf[6] = 1u; indirect_args_rf[7] = 0u;
    indirect_args_rf[8] = scan_wg; indirect_args_rf[9] = 1u; indirect_args_rf[10] = 1u; indirect_args_rf[11] = 0u;
    indirect_args_rf[12] = one_wg; indirect_args_rf[13] = 1u; indirect_args_rf[14] = 1u; indirect_args_rf[15] = 0u;
}

@compute @workgroup_size(256)
fn csr_scan_blocks(
    @builtin(workgroup_id) wgid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let n_pad = max(((u_rf.num_verts + 255u) / 256u) * 256u, 256u);
    let starts_off = n_pad;
    let blocks_off = 3u * n_pad + 1u;
    let tid = lid.x;
    let idx = wgid.x * 256u + tid;
    var val = 0u;
    if (idx < n_pad) {
        val = atomicLoad(&csr_rw_rf[idx]);
    }
    wg_scan[tid] = val;
    workgroupBarrier();

    var offset = 1u;
    for (var s = 0u; s < 8u; s = s + 1u) {
        var add_v = 0u;
        if (tid >= offset) {
            add_v = wg_scan[tid - offset];
        }
        workgroupBarrier();
        wg_scan[tid] = wg_scan[tid] + add_v;
        workgroupBarrier();
        offset = offset << 1u;
    }

    if (idx < n_pad) {
        atomicStore(&csr_rw_rf[starts_off + idx], wg_scan[tid] - val);
    }
    if (tid == 255u && wgid.x < 256u) {
        atomicStore(&csr_rw_rf[blocks_off + wgid.x], wg_scan[255]);
    }
}

@compute @workgroup_size(256)
fn csr_scan_block_sums(@builtin(local_invocation_id) lid: vec3<u32>) {
    let n_pad = max(((u_rf.num_verts + 255u) / 256u) * 256u, 256u);
    let starts_off = n_pad;
    let blocks_off = 3u * n_pad + 1u;
    let n_blocks = min(n_pad / 256u, 256u);
    let tid = lid.x;
    var val = 0u;
    if (tid < n_blocks) {
        val = atomicLoad(&csr_rw_rf[blocks_off + tid]);
    }
    wg_scan[tid] = val;
    workgroupBarrier();

    var offset = 1u;
    for (var s = 0u; s < 8u; s = s + 1u) {
        var add_v = 0u;
        if (tid >= offset) {
            add_v = wg_scan[tid - offset];
        }
        workgroupBarrier();
        wg_scan[tid] = wg_scan[tid] + add_v;
        workgroupBarrier();
        offset = offset << 1u;
    }

    if (tid < n_blocks) {
        atomicStore(&csr_rw_rf[blocks_off + tid], wg_scan[tid] - val);
    }
    if (tid == 255u) {
        atomicStore(&csr_rw_rf[starts_off + n_pad], wg_scan[255]);
    }
}

@compute @workgroup_size(256)
fn csr_add_block_offsets(
    @builtin(workgroup_id) wgid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let n_pad = max(((u_rf.num_verts + 255u) / 256u) * 256u, 256u);
    let starts_off = n_pad;
    let cursor_off = 2u * n_pad + 1u;
    let blocks_off = 3u * n_pad + 1u;
    let idx = wgid.x * 256u + lid.x;
    if (idx >= n_pad || wgid.x >= 256u) { return; }
    let base = atomicLoad(&csr_rw_rf[blocks_off + wgid.x]);
    let s = atomicLoad(&csr_rw_rf[starts_off + idx]) + base;
    atomicStore(&csr_rw_rf[starts_off + idx], s);
    atomicStore(&csr_rw_rf[cursor_off + idx], s);
}

@compute @workgroup_size(64)
fn csr_scatter_verts(@builtin(global_invocation_id) gid: vec3<u32>) {
    let ci = gid.x;
    let cnt = min(atomicLoad(&hash_data_rf[HASH_OFF_CONTACT_CNT]), u_rf.max_contacts);
    if (ci >= cnt) { return; }
    let n_pad = max(((u_rf.num_verts + 255u) / 256u) * 256u, 256u);
    let cursor_off = 2u * n_pad + 1u;
    let entries_off = 3u * n_pad + 258u;
    let max_ent = u_rf.max_contacts * 4u;
    let c = contacts_rw_rf[ci];
    if (abs(c.w0) > 1e-8) {
        let d0 = atomicAdd(&csr_rw_rf[cursor_off + c.v0], 1u);
        if (d0 < max_ent) { atomicStore(&csr_rw_rf[entries_off + d0], (ci << 2u) | 0u); }
    }
    if (abs(c.w1) > 1e-8) {
        let d1 = atomicAdd(&csr_rw_rf[cursor_off + c.v1], 1u);
        if (d1 < max_ent) { atomicStore(&csr_rw_rf[entries_off + d1], (ci << 2u) | 1u); }
    }
    if (abs(c.w2) > 1e-8) {
        let d2 = atomicAdd(&csr_rw_rf[cursor_off + c.v2], 1u);
        if (d2 < max_ent) { atomicStore(&csr_rw_rf[entries_off + d2], (ci << 2u) | 2u); }
    }
    if (abs(c.w3) > 1e-8) {
        let d3 = atomicAdd(&csr_rw_rf[cursor_off + c.v3], 1u);
        if (d3 < max_ent) { atomicStore(&csr_rw_rf[entries_off + d3], (ci << 2u) | 3u); }
    }
}

@compute @workgroup_size(64)
fn csr_sort_vert_lists(@builtin(global_invocation_id) gid: vec3<u32>) {
    let v = gid.x;
    if (v >= u_rf.num_verts) { return; }
    let n_pad = max(((u_rf.num_verts + 255u) / 256u) * 256u, 256u);
    let starts_off = n_pad;
    let entries_off = 3u * n_pad + 258u;
    atomicStore(&csr_rw_rf[v], 0u);
    let s = atomicLoad(&csr_rw_rf[starts_off + v]);
    let e = min(atomicLoad(&csr_rw_rf[starts_off + v + 1u]), u_rf.max_contacts * 4u);
    if (e <= s + 1u) { return; }
    let len = e - s;
    for (var i = 1u; i < len; i = i + 1u) {
        let cur = atomicLoad(&csr_rw_rf[entries_off + s + i]);
        let cur_ci = cur >> 2u;
        let cur_k = cur & 3u;
        let cur_hi = contacts_rw_rf[cur_ci].key_hi;
        let cur_lo = contacts_rw_rf[cur_ci].key_lo;
        var j = i;
        while (j > 0u) {
            let prev = atomicLoad(&csr_rw_rf[entries_off + s + j - 1u]);
            let p_ci = prev >> 2u;
            let p_k = prev & 3u;
            let p_hi = contacts_rw_rf[p_ci].key_hi;
            let p_lo = contacts_rw_rf[p_ci].key_lo;
            let gt = (p_hi > cur_hi)
                || (p_hi == cur_hi && p_lo > cur_lo)
                || (p_hi == cur_hi && p_lo == cur_lo && p_k > cur_k);
            if (!gt) {
                break;
            }
            atomicStore(&csr_rw_rf[entries_off + s + j], prev);
            j = j - 1u;
        }
        atomicStore(&csr_rw_rf[entries_off + s + j], cur);
    }
}

// ============================================================================
// PASS 7C: Bit-Deterministic In-Loop XPBD Signorini Projection, Friction & Force Gather
// (7 storage buffers)
// ============================================================================
@group(0) @binding(0) var<uniform> u_cp: SimUniforms;
@group(0) @binding(1) var<storage, read_write> pos_rw_cp: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> prev_pos_r_cp: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> vel_rw_cp: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> contacts_rw_cp: array<ContactConstraintGpu>;
@group(0) @binding(5) var<storage, read> csr_r_cp: array<u32>;
@group(0) @binding(6) var<storage, read_write> vcf_rw_cp: array<vec4<f32>>; // .xyz = force accum, .w = vert_deg / pressure_kpa
@group(0) @binding(7) var<storage, read_write> state_atomic_cp: array<atomic<i32>>;

fn corner_weight(c: ContactConstraintGpu, k: u32) -> f32 {
    if (k == 0u) { return c.w0; }
    if (k == 1u) { return c.w1; }
    if (k == 2u) { return c.w2; }
    return c.w3;
}

@compute @workgroup_size(64)
fn clear_vert_contact_force(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= u_cp.num_verts) { return; }
    vcf_rw_cp[i] = vec4<f32>(0.0);
}

@compute @workgroup_size(64)
fn contact_eval_active(@builtin(global_invocation_id) gid: vec3<u32>) {
    let ci = gid.x;
    let n_pad = max(((u_cp.num_verts + 255u) / 256u) * 256u, 256u);
    let cnt = csr_r_cp[3u * n_pad + 257u];
    if (ci >= cnt) { return; }
    var c = contacts_rw_cp[ci];
    let p0 = pos_rw_cp[c.v0].xyz;
    let p1 = pos_rw_cp[c.v1].xyz;
    let p2 = pos_rw_cp[c.v2].xyz;
    let p3 = pos_rw_cp[c.v3].xyz;
    let r = c.w0 * p0 + c.w1 * p1 + c.w2 * p2 + c.w3 * p3;
    let sn = vec3<f32>(c.snx, c.sny, c.snz);
    let c_val = dot(r, sn) - c.d_target;
    c.is_active = select(0u, 1u, c_val < 0.0 || c.lambda_n > 0.0);
    c.step_ix = 0.0;
    c.step_iy = 0.0;
    c.step_iz = 0.0;
    contacts_rw_cp[ci] = c;
}

@compute @workgroup_size(64)
fn contact_eval_vert_deg(@builtin(global_invocation_id) gid: vec3<u32>) {
    let v = gid.x;
    if (v >= u_cp.num_verts) { return; }
    let n_pad = max(((u_cp.num_verts + 255u) / 256u) * 256u, 256u);
    let starts_off = n_pad;
    let entries_off = 3u * n_pad + 258u;
    let s = csr_r_cp[starts_off + v];
    let e = min(csr_r_cp[starts_off + v + 1u], u_cp.max_contacts * 4u);
    var deg = 0.0;
    let use_lambda_only = (d_arg.flags & 1u) != 0u;
    for (var idx = s; idx < e; idx = idx + 1u) {
        let ent = csr_r_cp[entries_off + idx];
        let ci = ent >> 2u;
        let k = ent & 3u;
        let c = contacts_rw_cp[ci];
        let is_on = select(c.is_active != 0u, c.lambda_n > 0.0, use_lambda_only);
        if (is_on) {
            deg = deg + abs(corner_weight(c, k));
        }
    }
    let cur = vcf_rw_cp[v];
    vcf_rw_cp[v] = vec4<f32>(cur.xyz, deg);
}

@compute @workgroup_size(64)
fn contact_eval_dl(@builtin(global_invocation_id) gid: vec3<u32>) {
    let ci = gid.x;
    let n_pad = max(((u_cp.num_verts + 255u) / 256u) * 256u, 256u);
    let cnt = csr_r_cp[3u * n_pad + 257u];
    if (ci >= cnt) { return; }
    var c = contacts_rw_cp[ci];
    if (c.is_active == 0u) { return; }
    let p0 = pos_rw_cp[c.v0];
    let p1 = pos_rw_cp[c.v1];
    let p2 = pos_rw_cp[c.v2];
    let p3 = pos_rw_cp[c.v3];
    let sn = vec3<f32>(c.snx, c.sny, c.snz);
    let r = c.w0 * p0.xyz + c.w1 * p1.xyz + c.w2 * p2.xyz + c.w3 * p3.xyz;
    let c_val = dot(r, sn) - c.d_target;
    if (c_val >= 0.0 && c.lambda_n <= 0.0) {
        c.step_ix = 0.0;
        c.step_iy = 0.0;
        c.step_iz = 0.0;
        contacts_rw_cp[ci] = c;
        return;
    }
    let im0 = p0.w * u_cp.inv_mass_scale;
    let im1 = p1.w * u_cp.inv_mass_scale;
    let im2 = p2.w * u_cp.inv_mass_scale;
    let im3 = p3.w * u_cp.inv_mass_scale;
    let w_sum = c.w0 * c.w0 * im0 + c.w1 * c.w1 * im1 + c.w2 * c.w2 * im2 + c.w3 * c.w3 * im3;
    if (w_sum < 1e-12) {
        c.step_ix = 0.0;
        c.step_iy = 0.0;
        c.step_iz = 0.0;
        contacts_rw_cp[ci] = c;
        return;
    }
    let alpha_c = u_cp.alpha_contact;
    let raw_dl = (-c_val - alpha_c * c.lambda_n) / (w_sum + alpha_c);
    let target_l = max(c.lambda_n + raw_dl, 0.0);
    let diff_l = target_l - c.lambda_n;
    if (abs(diff_l) < 1e-14) {
        c.step_ix = 0.0;
        c.step_iy = 0.0;
        c.step_iz = 0.0;
        contacts_rw_cp[ci] = c;
        return;
    }
    let maj_den = im0 * abs(c.w0) * vcf_rw_cp[c.v0].w
        + im1 * abs(c.w1) * vcf_rw_cp[c.v1].w
        + im2 * abs(c.w2) * vcf_rw_cp[c.v2].w
        + im3 * abs(c.w3) * vcf_rw_cp[c.v3].w;
    let omega = select(1.0, clamp(w_sum / maj_den, 0.0, 1.0), maj_den > 1e-12);
    let dl = omega * diff_l;
    c.lambda_n = max(c.lambda_n + dl, 0.0);
    let imp = sn * dl;
    c.step_ix = imp.x;
    c.step_iy = imp.y;
    c.step_iz = imp.z;
    contacts_rw_cp[ci] = c;
}

@compute @workgroup_size(64)
fn contact_gather_pos(@builtin(global_invocation_id) gid: vec3<u32>) {
    let v = gid.x;
    if (v >= u_cp.num_verts) { return; }
    let p4 = pos_rw_cp[v];
    let im = p4.w * u_cp.inv_mass_scale;
    if (im <= 0.0) { return; }
    let n_pad = max(((u_cp.num_verts + 255u) / 256u) * 256u, 256u);
    let starts_off = n_pad;
    let entries_off = 3u * n_pad + 258u;
    let s = csr_r_cp[starts_off + v];
    let e = min(csr_r_cp[starts_off + v + 1u], u_cp.max_contacts * 4u);
    if (s >= e) { return; }
    var dp = vec3<f32>(0.0);
    for (var idx = s; idx < e; idx = idx + 1u) {
        let ent = csr_r_cp[entries_off + idx];
        let ci = ent >> 2u;
        let k = ent & 3u;
        let c = contacts_rw_cp[ci];
        let imp = vec3<f32>(c.step_ix, c.step_iy, c.step_iz);
        dp = dp + imp * (corner_weight(c, k) * im);
    }
    pos_rw_cp[v] = vec4<f32>(p4.xyz + dp, p4.w);
}

@compute @workgroup_size(64)
fn contact_friction_eval(@builtin(global_invocation_id) gid: vec3<u32>) {
    let ci = gid.x;
    let n_pad = max(((u_cp.num_verts + 255u) / 256u) * 256u, 256u);
    let cnt = csr_r_cp[3u * n_pad + 257u];
    if (ci >= cnt) { return; }
    var c = contacts_rw_cp[ci];
    c.step_ix = 0.0;
    c.step_iy = 0.0;
    c.step_iz = 0.0;
    if (c.lambda_n <= 0.0) {
        contacts_rw_cp[ci] = c;
        return;
    }

    let fn_c = c.lambda_n * u_cp.inv_dt_sq;
    atomicAdd(&state_atomic_cp[ST_CONTACT_FORCE_MN], i32(clamp(fn_c * CONTACT_FORCE_MN_SCALE, 0.0, 2e8)));

    let mu = u_cp.contact_friction;
    if (mu <= 1e-4) {
        contacts_rw_cp[ci] = c;
        return;
    }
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
    if (t_len <= 1e-11) {
        contacts_rw_cp[ci] = c;
        return;
    }
    let im0 = p0.w * u_cp.inv_mass_scale;
    let im1 = p1.w * u_cp.inv_mass_scale;
    let im2 = p2.w * u_cp.inv_mass_scale;
    let im3 = p3.w * u_cp.inv_mass_scale;
    let w_sum = c.w0 * c.w0 * im0 + c.w1 * c.w1 * im1 + c.w2 * c.w2 * im2 + c.w3 * c.w3 * im3;
    if (w_sum < 1e-12) {
        contacts_rw_cp[ci] = c;
        return;
    }
    let maj_den = im0 * abs(c.w0) * vcf_rw_cp[c.v0].w
        + im1 * abs(c.w1) * vcf_rw_cp[c.v1].w
        + im2 * abs(c.w2) * vcf_rw_cp[c.v2].w
        + im3 * abs(c.w3) * vcf_rw_cp[c.v3].w;
    let omega = select(1.0, clamp(w_sum / maj_den, 0.0, 1.0), maj_den > 1e-12);
    let dl_t = min(omega * t_len / w_sum, mu * c.lambda_n);
    let imp_t = t_vec * (-dl_t / t_len);
    c.step_ix = imp_t.x;
    c.step_iy = imp_t.y;
    c.step_iz = imp_t.z;
    contacts_rw_cp[ci] = c;
}

@compute @workgroup_size(64)
fn contact_accum_force(@builtin(global_invocation_id) gid: vec3<u32>) {
    let v = gid.x;
    if (v >= u_cp.num_verts) { return; }
    let n_pad = max(((u_cp.num_verts + 255u) / 256u) * 256u, 256u);
    let starts_off = n_pad;
    let entries_off = 3u * n_pad + 258u;
    let s = csr_r_cp[starts_off + v];
    let e = min(csr_r_cp[starts_off + v + 1u], u_cp.max_contacts * 4u);
    if (s >= e) { return; }
    var f_add = vec3<f32>(0.0);
    for (var idx = s; idx < e; idx = idx + 1u) {
        let ent = csr_r_cp[entries_off + idx];
        let ci = ent >> 2u;
        let k = ent & 3u;
        let c = contacts_rw_cp[ci];
        if (c.lambda_n > 0.0) {
            let fn_c = c.lambda_n * u_cp.inv_dt_sq;
            let sn = vec3<f32>(c.snx, c.sny, c.snz);
            f_add = f_add + sn * (fn_c * corner_weight(c, k));
        }
    }
    let cur = vcf_rw_cp[v];
    vcf_rw_cp[v] = vec4<f32>(cur.xyz + f_add, cur.w);
}

@compute @workgroup_size(64)
fn contact_damp_vel_eval(@builtin(global_invocation_id) gid: vec3<u32>) {
    let ci = gid.x;
    let n_pad = max(((u_cp.num_verts + 255u) / 256u) * 256u, 256u);
    let cnt = csr_r_cp[3u * n_pad + 257u];
    if (ci >= cnt) { return; }
    var c = contacts_rw_cp[ci];
    c.step_ix = 0.0;
    c.step_iy = 0.0;
    c.step_iz = 0.0;
    if (c.lambda_n <= 0.0) {
        contacts_rw_cp[ci] = c;
        return;
    }
    let rv = c.w0 * vel_rw_cp[c.v0].xyz
        + c.w1 * vel_rw_cp[c.v1].xyz
        + c.w2 * vel_rw_cp[c.v2].xyz
        + c.w3 * vel_rw_cp[c.v3].xyz;
    let sn = vec3<f32>(c.snx, c.sny, c.snz);
    let rel_vn = dot(rv, sn);
    if (rel_vn >= -1e-8) {
        contacts_rw_cp[ci] = c;
        return;
    }
    let im0 = pos_rw_cp[c.v0].w;
    let im1 = pos_rw_cp[c.v1].w;
    let im2 = pos_rw_cp[c.v2].w;
    let im3 = pos_rw_cp[c.v3].w;
    let denom = c.w0 * c.w0 * im0 + c.w1 * c.w1 * im1 + c.w2 * c.w2 * im2 + c.w3 * c.w3 * im3;
    if (denom < 1e-11) {
        contacts_rw_cp[ci] = c;
        return;
    }
    let maj_den = im0 * abs(c.w0) * vcf_rw_cp[c.v0].w
        + im1 * abs(c.w1) * vcf_rw_cp[c.v1].w
        + im2 * abs(c.w2) * vcf_rw_cp[c.v2].w
        + im3 * abs(c.w3) * vcf_rw_cp[c.v3].w;
    let omega = select(1.0, clamp(denom / maj_den, 0.0, 1.0), maj_den > 1e-11);
    let j_n = omega * (rel_vn * 0.75) / denom;
    let imp = -sn * j_n;
    c.step_ix = imp.x;
    c.step_iy = imp.y;
    c.step_iz = imp.z;
    contacts_rw_cp[ci] = c;
}

@compute @workgroup_size(64)
fn contact_gather_vel(@builtin(global_invocation_id) gid: vec3<u32>) {
    let v = gid.x;
    if (v >= u_cp.num_verts) { return; }
    let im = pos_rw_cp[v].w;
    if (im <= 0.0) { return; }
    let n_pad = max(((u_cp.num_verts + 255u) / 256u) * 256u, 256u);
    let starts_off = n_pad;
    let entries_off = 3u * n_pad + 258u;
    let s = csr_r_cp[starts_off + v];
    let e = min(csr_r_cp[starts_off + v + 1u], u_cp.max_contacts * 4u);
    if (s >= e) { return; }
    var dv = vec3<f32>(0.0);
    for (var idx = s; idx < e; idx = idx + 1u) {
        let ent = csr_r_cp[entries_off + idx];
        let ci = ent >> 2u;
        let k = ent & 3u;
        let c = contacts_rw_cp[ci];
        let imp = vec3<f32>(c.step_ix, c.step_iy, c.step_iz);
        dv = dv + imp * (corner_weight(c, k) * im);
    }
    let v4 = vel_rw_cp[v];
    vel_rw_cp[v] = vec4<f32>(v4.xyz + dv, v4.w);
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

@compute @workgroup_size(64)
fn contact_post_telemetry(@builtin(global_invocation_id) gid: vec3<u32>) {
    let ci = gid.x;
    let n_pad = max(((u_cp.num_verts + 255u) / 256u) * 256u, 256u);
    let cnt = csr_r_cp[3u * n_pad + 257u];
    if (ci >= cnt) { return; }
    let c = contacts_rw_cp[ci];
    let r = c.w0 * pos_rw_cp[c.v0].xyz
        + c.w1 * pos_rw_cp[c.v1].xyz
        + c.w2 * pos_rw_cp[c.v2].xyz
        + c.w3 * pos_rw_cp[c.v3].xyz;
    let sep = dot(r, vec3<f32>(c.snx, c.sny, c.snz));
    let pen_mm = max(c.d_target - sep, 0.0) * 1000.0;
    atomicMax(&state_atomic_cp[ST_MAX_PEN_BITS], bitcast<i32>(pen_mm));
    if (c.lambda_n > 0.0 || sep < c.d_target) {
        atomicAdd(&state_atomic_cp[ST_CONTACT_CNT], 1);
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
// PASS 11: GPU Spatial-Hash Non-Adjacent Edge-Triangle Intersection Counter (6 storage buffers)
// ============================================================================
@group(0) @binding(0) var<uniform> u_isect: SimUniforms;
@group(0) @binding(1) var<storage, read> pos_r_isect: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> edge_geom_r_isect: array<EdgeContactGeomGpu>;
@group(0) @binding(3) var<storage, read> tri_geom_r_isect: array<TriContactGeomGpu>;
@group(0) @binding(4) var<storage, read> vert_cmeta_isect: array<i32>;
@group(0) @binding(5) var<storage, read> hash_data_isect: array<u32>;
@group(0) @binding(6) var<storage, read_write> state_atomic_isect: array<atomic<i32>>;

@compute @workgroup_size(64)
fn detect_mesh_intersections(@builtin(global_invocation_id) gid: vec3<u32>) {
    let e = gid.x;
    if (e >= u_isect.num_edges) { return; }

    let eg = edge_geom_r_isect[e];
    let p0 = pos_r_isect[eg.v0].xyz;
    let p1 = pos_r_isect[eg.v1].xyz;
    let d = p1 - p0;
    let emin = min(p0, p1);
    let emax = max(p0, p1);
    let wg0 = i32(eg.wg0);
    let wg1 = i32(eg.wg1);

    let inv_cell = 1.0 / max(u_isect.contact_cell, 1e-4);
    let ix0 = i32(floor(emin.x * inv_cell));
    let ix1 = min(i32(floor(emax.x * inv_cell)), ix0 + 5);
    let iy0 = i32(floor(emin.y * inv_cell));
    let iy1 = min(i32(floor(emax.y * inv_cell)), iy0 + 5);
    let iz0 = i32(floor(emin.z * inv_cell));
    let iz1 = min(i32(floor(emax.z * inv_cell)), iz0 + 5);

    var seen = array<u32, 32>();
    var n_seen = 0u;
    var hits = 0i;
    let pad = vec3<f32>(1e-4);

    for (var ix = ix0; ix <= ix1; ix = ix + 1) {
        for (var iy = iy0; iy <= iy1; iy = iy + 1) {
            for (var iz = iz0; iz <= iz1; iz = iz + 1) {
                let h = hash_cell(ix, iy, iz);
                let b_start = hash_data_isect[HASH_OFF_STARTS + h];
                let b_end = min(hash_data_isect[HASH_OFF_STARTS + h + 1u], u_isect.max_hash_entries);
                for (var bi = b_start; bi < b_end; bi = bi + 1u) {
                    let t = hash_data_isect[HASH_OFF_ENTRIES + bi];
                    let tg = tri_geom_r_isect[t];

                    let pa = pos_r_isect[tg.i0].xyz;
                    let pb = pos_r_isect[tg.i1].xyz;
                    let pc = pos_r_isect[tg.i2].xyz;
                    let tmin = min(min(pa, pb), pc) - pad;
                    let tmax = max(max(pa, pb), pc) + pad;
                    let tx0 = i32(floor(tmin.x * inv_cell));
                    let tx1 = min(i32(floor(tmax.x * inv_cell)), tx0 + 5);
                    let ty0 = i32(floor(tmin.y * inv_cell));
                    let ty1 = min(i32(floor(tmax.y * inv_cell)), ty0 + 5);
                    let tz0 = i32(floor(tmin.z * inv_cell));
                    let tz1 = min(i32(floor(tmax.z * inv_cell)), tz0 + 5);
                    if (ix < tx0 || ix > tx1 || iy < ty0 || iy > ty1 || iz < tz0 || iz > tz1) {
                        continue;
                    }
                    if (ix != max(ix0, tx0) || iy != max(iy0, ty0) || iz != max(iz0, tz0)) {
                        continue;
                    }
                    if (emax.x < tmin.x || emin.x > tmax.x
                        || emax.y < tmin.y || emin.y > tmax.y
                        || emax.z < tmin.z || emin.z > tmax.z)
                    {
                        continue;
                    }

                    let wga = vert_cmeta_isect[tg.i0 * 4u + 3u];
                    let wgb = vert_cmeta_isect[tg.i1 * 4u + 3u];
                    let wgc = vert_cmeta_isect[tg.i2 * 4u + 3u];
                    if (wg0 == wga || wg0 == wgb || wg0 == wgc
                        || wg1 == wga || wg1 == wgb || wg1 == wgc)
                    {
                        continue;
                    }

                    var dup = false;
                    for (var si = 0u; si < n_seen; si = si + 1u) {
                        if (seen[si] == t) {
                            dup = true;
                            break;
                        }
                    }
                    if (dup) { continue; }
                    if (n_seen < 32u) {
                        seen[n_seen] = t;
                        n_seen = n_seen + 1u;
                    }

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
                    }
                }
            }
        }
    }

    if (hits > 0i) {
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
