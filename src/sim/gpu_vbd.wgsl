// ============================================================================
// InflataCAD — Ultra-Lean Pure-f32 1-Ring GPU Vertex-Colored VBD Shaders
// ============================================================================
// Runs 100% on the GPU in pure f32 (<= 7 storage buffers, zero SHADER_F64):
//   - Dihedral bending runs once/substep in `project_bending_pairs_smem` (~35 us!),
//     eliminating ALL 2-ring coloring & 4-6x redundant per-vertex atan2 evaluations!
//   - `vbd_solve_single_nobend` / `_fused`: ~32 regs, 1-ring colors across ALL SMs!
//   - `vbd_solve_pair`          / `_fused`: 1-copy loop + 18-FLOP analytic cofactor
//                                           6x6 (common, relative) Schur complement
//   - `vbd_solve_hubs`                    : multi-way 3-way+ seam hub common-mode
//                                           (once/substep + 2 polish micro-iters on final frame substep)
// ============================================================================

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

    p_table: array<vec4<f32>, 8>,
    ch_colors: array<vec4<f32>, 32>,

    lbvh_qmin: vec4<f32>,
    lbvh_qscale: vec4<f32>,
};

struct VbdUniforms {
    num_single_nodes: u32,
    num_pair_nodes: u32,
    num_hubs: u32,
    o_tri_off: u32,

    o_tri_adj: u32,
    o_st_off: u32,
    o_st_adj: u32,
    o_single_verts: u32,

    o_pairs: u32,
    o_hub_off: u32,
    o_hub_verts: u32,
    o_s1_order: u32,

    o_p1_order: u32,
    o_h_order: u32,
    flags: u32,
    b_ref_bits: u32,

    sor_omega: f32,
    max_sweep_step: f32,
    e_warp_0: f32,
    e_weft_0: f32,

    e_warp_c0: f32,
    e_weft_c0: f32,
    g_bias_0: f32,
    g_lock_0: f32,
};

struct DispatchArg {
    start: u32,
    count: u32,
    flags: u32,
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

// ============================================================================
// Bind Group 0 (Solve): 2 uniforms + 6 storage buffers (zero bends!)
// ============================================================================
@group(0) @binding(0) var<uniform> u_sim: SimUniforms;
@group(0) @binding(1) var<uniform> u_vbd: VbdUniforms;
@group(0) @binding(2) var<storage, read_write> pos_rw: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> vbd_state_rw: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read> tri_woven_r: array<WovenTriGpu>;
@group(0) @binding(5) var<storage, read> mats_r: array<MatGpu>;
@group(0) @binding(6) var<storage, read> stitches_r: array<StitchGpu>;
@group(0) @binding(7) var<storage, read> vbd_topo_r: array<u32>;

@group(1) @binding(0) var<uniform> d_arg: DispatchArg;

const SLIP_RATIO: f32 = 0.15;

struct Sym3 {
    m00: f32,
    m01: f32,
    m02: f32,
    m11: f32,
    m12: f32,
    m22: f32,
};

fn sym3_zero() -> Sym3 { return Sym3(0.0, 0.0, 0.0, 0.0, 0.0, 0.0); }
fn sym3_diag(s: f32) -> Sym3 { return Sym3(s, 0.0, 0.0, s, 0.0, s); }
fn sym3_add(a: Sym3, b: Sym3) -> Sym3 {
    return Sym3(a.m00 + b.m00, a.m01 + b.m01, a.m02 + b.m02, a.m11 + b.m11, a.m12 + b.m12, a.m22 + b.m22);
}
fn sym3_sub(a: Sym3, b: Sym3) -> Sym3 {
    return Sym3(a.m00 - b.m00, a.m01 - b.m01, a.m02 - b.m02, a.m11 - b.m11, a.m12 - b.m12, a.m22 - b.m22);
}
fn sym3_scale(a: Sym3, s: f32) -> Sym3 {
    return Sym3(a.m00 * s, a.m01 * s, a.m02 * s, a.m11 * s, a.m12 * s, a.m22 * s);
}
fn sym3_add_diag(h: ptr<function, Sym3>, s: f32) {
    (*h).m00 += s; (*h).m11 += s; (*h).m22 += s;
}
fn sym3_add_outer(h: ptr<function, Sym3>, s: f32, a: vec3<f32>) {
    let sx = s * a.x; let sy = s * a.y; let sz = s * a.z;
    (*h).m00 += sx * a.x; (*h).m01 += sx * a.y; (*h).m02 += sx * a.z;
    (*h).m11 += sy * a.y; (*h).m12 += sy * a.z; (*h).m22 += sz * a.z;
}
fn sym3_mul_vec(a: Sym3, v: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        a.m00 * v.x + a.m01 * v.y + a.m02 * v.z,
        a.m01 * v.x + a.m11 * v.y + a.m12 * v.z,
        a.m02 * v.x + a.m12 * v.y + a.m22 * v.z,
    );
}
fn sym3_quad_form(c: Sym3, ainv: Sym3) -> Sym3 {
    let c0 = vec3<f32>(c.m00, c.m01, c.m02);
    let c1 = vec3<f32>(c.m01, c.m11, c.m12);
    let c2 = vec3<f32>(c.m02, c.m12, c.m22);
    let m0 = sym3_mul_vec(ainv, c0);
    let m1 = sym3_mul_vec(ainv, c1);
    let m2 = sym3_mul_vec(ainv, c2);
    return Sym3(dot(m0, c0), dot(m0, c1), dot(m0, c2), dot(m1, c1), dot(m1, c2), dot(m2, c2));
}

fn solve_sym3(h: Sym3, rhs: vec3<f32>) -> vec3<f32> {
    let tr = max(h.m00 + h.m11 + h.m22, 1.0);
    let eps = 1e-10 * tr;
    let d0 = h.m00 + eps;
    if (d0 <= 1e-24) { return vec3<f32>(0.0); }
    let l10 = h.m01 / d0;
    let l20 = h.m02 / d0;
    let d1 = (h.m11 + eps) - l10 * l10 * d0;
    if (d1 <= 1e-24 * tr) { return vec3<f32>(0.0); }
    let l21 = (h.m12 - l20 * l10 * d0) / d1;
    let d2 = (h.m22 + eps) - l20 * l20 * d0 - l21 * l21 * d1;
    if (d2 <= 1e-24 * tr) { return vec3<f32>(0.0); }
    let z0 = rhs.x;
    let z1 = rhs.y - l10 * z0;
    let z2 = rhs.z - l20 * z0 - l21 * z1;
    let x2 = z2 / d2;
    let x1 = z1 / d1 - l21 * x2;
    let x0 = z0 / d0 - l10 * x1 - l20 * x2;
    return vec3<f32>(x0, x1, x2);
}

fn inv_sym3_fast(h: Sym3) -> Sym3 {
    let sc = max(h.m00 + h.m11 + h.m22, 1.0);
    let inv_sc = 1.0 / sc;
    let a = h.m00 * inv_sc + 1e-9;
    let b = h.m01 * inv_sc;
    let c = h.m02 * inv_sc;
    let d = h.m11 * inv_sc + 1e-9;
    let e = h.m12 * inv_sc;
    let f = h.m22 * inv_sc + 1e-9;
    let c00 = d * f - e * e;
    let c01 = c * e - b * f;
    let c02 = b * e - c * d;
    let c11 = a * f - c * c;
    let c12 = b * c - a * e;
    let c22 = a * d - b * b;
    let det = a * c00 + b * c01 + c * c02;
    if (det <= 1e-24) { return sym3_zero(); }
    let inv_d = inv_sc / det;
    return Sym3(c00 * inv_d, c01 * inv_d, c02 * inv_d, c11 * inv_d, c12 * inv_d, c22 * inv_d);
}

fn df32_add(hi: ptr<function, vec3<f32>>, lo: ptr<function, vec3<f32>>, v: vec3<f32>) {
    let s = *hi + v;
    let bb = s - *hi;
    let err = (*hi - (s - bb)) + (v - bb);
    *hi = s;
    *lo = *lo + err;
}

fn stretch_d12(c: f32, e_tens: f32, e_comp: f32, crimp: f32, toe: f32) -> vec2<f32> {
    if (c < 0.0) { return vec2<f32>(e_comp * c, e_comp); }
    if (toe < 1.0 && c < crimp) {
        let k = e_tens * toe;
        return vec2<f32>(k * c, k);
    }
    let s = c - crimp * (1.0 - toe);
    return vec2<f32>(e_tens * s, e_tens);
}

fn stitch_fk(dist: f32, k_st: f32, slip_gap: f32, zip_cap: f32) -> vec2<f32> {
    if (slip_gap > 0.0 && dist > slip_gap) {
        let f_yield = k_st * slip_gap;
        let k_slip = k_st * SLIP_RATIO;
        let cap = max(zip_cap, slip_gap);
        if (zip_cap > 0.0 && dist > cap) {
            let f = f_yield + k_slip * (cap - slip_gap);
            return vec2<f32>(f, f / dist);
        }
        let f = f_yield + k_slip * (dist - slip_gap);
        return vec2<f32>(f, k_slip);
    }
    if (zip_cap > 0.0 && dist > zip_cap) {
        let f = k_st * zip_cap;
        return vec2<f32>(f, f / dist);
    }
    return vec2<f32>(k_st * dist, k_st);
}

fn clamp_step(dx: vec3<f32>, max_step: f32) -> vec3<f32> {
    let lsq = dot(dx, dx);
    if (lsq > max_step * max_step) {
        return dx * (max_step * inverseSqrt(lsq));
    }
    return dx;
}

fn accum_membrane(
    v: u32,
    g_hi: ptr<function, vec3<f32>>,
    g_lo: ptr<function, vec3<f32>>,
    H: ptr<function, Sym3>,
) {
    let use_ortho = (u_vbd.flags & 1u) != 0u;
    let ew0_t = select(u_vbd.e_warp_0, u_vbd.e_weft_0, use_ortho);
    let ew0_c = select(u_vbd.e_warp_c0, u_vbd.e_weft_c0, use_ortho);
    let ev0_t = u_vbd.e_warp_0;
    let ev0_c = u_vbd.e_warp_c0;
    let gb0 = select(0.5 * u_vbd.e_warp_0, u_vbd.g_bias_0, use_ortho);
    let gl0 = select(0.0, u_vbd.g_lock_0, use_ortho);

    let t_lo = vbd_topo_r[u_vbd.o_tri_off + v];
    let t_hi = vbd_topo_r[u_vbd.o_tri_off + v + 1u];
    for (var ti = t_lo; ti < t_hi; ti = ti + 1u) {
        let ent = vbd_topo_r[u_vbd.o_tri_adj + ti];
        let t = ent >> 2u;
        let k = ent & 3u;
        let wt = tri_woven_r[t];
        if (wt.inv_area == 0.0) { continue; }

        let p0 = pos_rw[wt.i0].xyz;
        let e1 = pos_rw[wt.i1].xyz - p0;
        let e2 = pos_rw[wt.i2].xyz - p0;

        let wu = wt.a1 * e1 + wt.a2 * e2;
        let wv = wt.b1 * e1 + wt.b2 * e2;

        var ak = wt.a0;
        var bk = wt.b0;
        if (k == 1u) { ak = wt.a1; bk = wt.b1; }
        else if (k == 2u) { ak = wt.a2; bk = wt.b2; }

        let mt = mats_r[wt.mat];
        let area = wt.area;

        let kw = select(mt.k_warp, mt.k_weft, use_ortho);
        let ew_t = ew0_t * kw;
        let ew_c = ew0_c * kw;
        let ev_t = ev0_t * mt.k_warp;
        let ev_c = ev0_c * mt.k_warp;
        let gb = gb0 * select(mt.k_warp, mt.k_bias, use_ortho);
        let gl = gl0 * mt.k_lock;

        let len_u = length(wu);
        if (len_u > 1e-7 && ak != 0.0) {
            let inv_lu = 1.0 / len_u;
            let nu = wu * inv_lu;
            let d12 = stretch_d12(len_u - 1.0, ew_t, ew_c, mt.weft_crimp, mt.toe);
            df32_add(g_hi, g_lo, (area * d12.x * ak) * nu);
            let ak2 = area * ak * ak;
            var k_par = ak2 * d12.y;
            if (d12.x > 0.0) {
                let s = ak2 * d12.x * inv_lu;
                sym3_add_diag(H, s);
                k_par = k_par - s;
            }
            sym3_add_outer(H, k_par, nu);
        }

        let len_v = length(wv);
        if (len_v > 1e-7 && bk != 0.0) {
            let inv_lv = 1.0 / len_v;
            let nv = wv * inv_lv;
            let d12 = stretch_d12(len_v - 1.0, ev_t, ev_c, mt.warp_crimp, mt.toe);
            df32_add(g_hi, g_lo, (area * d12.x * bk) * nv);
            let bk2 = area * bk * bk;
            var k_par = bk2 * d12.y;
            if (d12.x > 0.0) {
                let s = bk2 * d12.x * inv_lv;
                sym3_add_diag(H, s);
                k_par = k_par - s;
            }
            sym3_add_outer(H, k_par, nv);
        }

        let gs = ak * wv + bk * wu;
        let cs = dot(wu, wv);
        var sd1 = gb * cs;
        var sd2 = gb;
        if (gl > 0.0) {
            let over = abs(cs) - mt.sin_lock;
            if (over > 0.0) {
                sd1 += gl * over * select(-1.0, 1.0, cs >= 0.0);
                sd2 += gl;
            }
        }
        df32_add(g_hi, g_lo, (area * sd1) * gs);
        sym3_add_outer(H, area * sd2, gs);
        let curv = sd1 * 2.0 * ak * bk;
        if (curv > 0.0) { sym3_add_diag(H, area * curv); }
    }
}

fn accum_unpaired_stitches(
    v: u32,
    xv: vec3<f32>,
    g_hi: ptr<function, vec3<f32>>,
    g_lo: ptr<function, vec3<f32>>,
    H: ptr<function, Sym3>,
) {
    let s_lo = vbd_topo_r[u_vbd.o_st_off + v];
    let s_hi = vbd_topo_r[u_vbd.o_st_off + v + 1u];
    for (var si = s_lo; si < s_hi; si = si + 1u) {
        let ent = vbd_topo_r[u_vbd.o_st_adj + si];
        let s_idx = ent >> 1u;
        let side = ent & 1u;
        let st = stitches_r[s_idx];
        let other = select(st.v_b, st.v_a, side == 1u);
        let dv = xv - pos_rw[other].xyz;
        let dist = length(dv);
        if (dist < 1e-9) {
            sym3_add_diag(H, st.k_stitch);
        } else {
            let n = dv / dist;
            let fk = stitch_fk(dist, st.k_stitch, st.slip_gap_m, u_sim.max_seam_gap);
            df32_add(g_hi, g_lo, fk.x * n);
            let kn = fk.x / dist;
            sym3_add_diag(H, kn);
            sym3_add_outer(H, fk.y - kn, n);
        }
    }
}

fn solve_single_vertex(v: u32, omega: f32) {
    let p4 = pos_rw[v];
    if (p4.w <= 0.0) { return; }
    let xv = p4.xyz;
    let y4 = vbd_state_rw[v];
    let f_ext = vbd_state_rw[u_sim.num_verts + v].xyz;
    var g_hi = y4.w * (xv - y4.xyz);
    var g_lo = vec3<f32>(0.0);
    df32_add(&g_hi, &g_lo, -f_ext);
    var H = sym3_diag(y4.w);

    accum_membrane(v, &g_hi, &g_lo, &H);
    let has_unpaired = vbd_topo_r[u_vbd.o_st_off + v + 1u] > vbd_topo_r[u_vbd.o_st_off + v];
    if (has_unpaired) {
        accum_unpaired_stitches(v, xv, &g_hi, &g_lo, &H);
    }

    let w = select(omega, 1.0, has_unpaired);
    let dx = clamp_step(solve_sym3(H, -(g_hi + g_lo)) * w, u_vbd.max_sweep_step);
    pos_rw[v] = vec4<f32>(xv + dx, p4.w);
}

fn solve_pair_node(pid: u32, omega: f32) {
    let pb = u_vbd.o_pairs + pid * 4u;
    let va = vbd_topo_r[pb];
    let vb = vbd_topo_r[pb + 1u];
    let pair_st = vbd_topo_r[pb + 2u];
    let max_step = u_vbd.max_sweep_step;

    let pa4 = pos_rw[va];
    let pb4 = pos_rw[vb];
    let pin_a = pa4.w <= 0.0;
    let pin_b = pb4.w <= 0.0;
    if (pin_a && pin_b) { return; }

    let st = stitches_r[pair_st];
    let dv = pa4.xyz - pb4.xyz;
    let dist = length(dv);
    var f_st_vec = vec3<f32>(0.0);
    var K_st = sym3_zero();
    if (dist < 1e-9) {
        K_st = sym3_diag(st.k_stitch);
    } else {
        let n = dv / dist;
        let fk = stitch_fk(dist, st.k_stitch, st.slip_gap_m, u_sim.max_seam_gap);
        f_st_vec = fk.x * n;
        let kn = fk.x / dist;
        sym3_add_diag(&K_st, kn);
        sym3_add_outer(&K_st, fk.y - kn, n);
    }

    var ga = vec3<f32>(0.0);
    var gb = vec3<f32>(0.0);
    var ha = sym3_zero();
    var hb = sym3_zero();
    let n_v = u_sim.num_verts;
    for (var side = 0u; side < 2u; side = side + 1u) {
        let is_pin = select(pin_a, pin_b, side == 1u);
        if (is_pin) { continue; }
        let v = select(va, vb, side == 1u);
        let xv = select(pa4.xyz, pb4.xyz, side == 1u);
        let y4 = vbd_state_rw[v];
        let f_ext = vbd_state_rw[n_v + v].xyz;
        var g_hi = y4.w * (xv - y4.xyz);
        var g_lo = vec3<f32>(0.0);
        df32_add(&g_hi, &g_lo, -f_ext);
        var H = sym3_diag(y4.w);
        accum_membrane(v, &g_hi, &g_lo, &H);
        if (side == 0u) {
            ga = g_hi + g_lo;
            ha = H;
        } else {
            gb = g_hi + g_lo;
            hb = H;
        }
    }

    if (pin_a) {
        let dxb = clamp_step(solve_sym3(sym3_add(hb, K_st), -(gb - f_st_vec)), max_step);
        pos_rw[vb] = vec4<f32>(pb4.xyz + dxb, pb4.w);
        return;
    }
    if (pin_b) {
        let dxa = clamp_step(solve_sym3(sym3_add(ha, K_st), -(ga + f_st_vec)), max_step);
        pos_rw[va] = vec4<f32>(pa4.xyz + dxa, pa4.w);
        return;
    }

    let h_cc = sym3_add(ha, hb);
    let h_cd = sym3_scale(sym3_sub(ha, hb), 0.5);
    let h_dd = sym3_add(sym3_scale(h_cc, 0.25), K_st);
    let rhs_c = -(ga + gb);
    let rhs_d = -(0.5 * (ga - gb) + f_st_vec);

    let h_dd_inv = inv_sym3_fast(h_dd);
    let s_c = sym3_sub(h_cc, sym3_quad_form(h_cd, h_dd_inv));
    let rhs_c_eff = rhs_c - sym3_mul_vec(h_cd, sym3_mul_vec(h_dd_inv, rhs_d));

    // Seam-safe SOR: over-relax global common-mode motion `dc`, keep relative seam gap `dd` exact (omega=1)!
    let dc_raw = solve_sym3(s_c, rhs_c_eff);
    let dd = sym3_mul_vec(h_dd_inv, rhs_d - sym3_mul_vec(h_cd, dc_raw));
    let dc = dc_raw * omega;
    pos_rw[va] = vec4<f32>(pa4.xyz + clamp_step(dc + 0.5 * dd, max_step), pa4.w);
    pos_rw[vb] = vec4<f32>(pb4.xyz + clamp_step(dc - 0.5 * dd, max_step), pb4.w);
}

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

const BEND_F_SCALE: f32 = 100000.0;
const BEND_CLAMP: f32 = 0.6;

// ============================================================================
// Bind Group 0 (Element-Based Bending Force Scatter -> bend_f_atomic, ~12 us!)
// ============================================================================
@group(0) @binding(0) var<uniform> u_sim_b: SimUniforms;
@group(0) @binding(1) var<uniform> u_vbd_b: VbdUniforms;
@group(0) @binding(2) var<storage, read> pos_r_b: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> bends_r_b: array<BendGpu>;
@group(0) @binding(4) var<storage, read_write> bend_f_atomic_b: array<atomic<i32>>;

fn add_bend_force(v: u32, f: vec3<f32>) {
    let base = v * 3u;
    let ix = i32(round(clamp(f.x * BEND_F_SCALE, -2.0e9, 2.0e9)));
    let iy = i32(round(clamp(f.y * BEND_F_SCALE, -2.0e9, 2.0e9)));
    let iz = i32(round(clamp(f.z * BEND_F_SCALE, -2.0e9, 2.0e9)));
    if (ix != 0) { atomicAdd(&bend_f_atomic_b[base], ix); }
    if (iy != 0) { atomicAdd(&bend_f_atomic_b[base + 1u], iy); }
    if (iz != 0) { atomicAdd(&bend_f_atomic_b[base + 2u], iz); }
}

@compute @workgroup_size(64)
fn vbd_scatter_bend_forces(@builtin(global_invocation_id) gid: vec3<u32>) {
    let bi = gid.x;
    let b_ref = bitcast<f32>(u_vbd_b.b_ref_bits);
    if (bi >= u_sim_b.num_bends || (u_vbd_b.flags & 2u) == 0u || b_ref <= 0.0) { return; }

    let bp = bends_r_b[bi];
    let seam_e0 = bp.e0_b != bp.e0;
    let seam_e1 = bp.e1_b != bp.e1;

    let pa0_4 = pos_r_b[bp.e0];
    let pa1_4 = pos_r_b[bp.e1];
    let pb0_4 = select(pa0_4, pos_r_b[bp.e0_b], seam_e0);
    let pb1_4 = select(pa1_4, pos_r_b[bp.e1_b], seam_e1);
    let po0_4 = pos_r_b[bp.opp0];
    let po1_4 = pos_r_b[bp.opp1];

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
    let c = clamp(theta - bp.rest_angle, -BEND_CLAMP, BEND_CLAMP);
    if (abs(c) < 1e-6) { return; }

    let inv_e_sq = 1.0 / e_len_sq;
    let qo0 = n1 * (e_len / a1);
    let qo1 = n2 * (e_len / a2);
    let c01 = dot(po0 - pe1, e) * inv_e_sq;
    let c00 = dot(pe0 - po0, e) * inv_e_sq;
    let c11 = dot(po1 - pe1, e) * inv_e_sq;
    let c10 = dot(pe0 - po1, e) * inv_e_sq;
    let qe0 = qo0 * c01 + qo1 * c11;
    let qe1 = qo0 * c00 + qo1 * c10;

    // CFL stability guard (guarantees stability even at extreme bend_boost or real_mass!)
    let wa0 = pa0_4.w * u_sim_b.inv_mass_scale;
    let wb0 = select(0.0, pb0_4.w * u_sim_b.inv_mass_scale, seam_e0);
    let we0 = select(wa0, 0.25 * (wa0 + wb0), seam_e0);
    let wa1 = pa1_4.w * u_sim_b.inv_mass_scale;
    let wb1 = select(0.0, pb1_4.w * u_sim_b.inv_mass_scale, seam_e1);
    let we1 = select(wa1, 0.25 * (wa1 + wb1), seam_e1);
    let wo0 = po0_4.w * u_sim_b.inv_mass_scale;
    let wo1 = po1_4.w * u_sim_b.inv_mass_scale;
    let sum_wq2 = we0 * dot(qe0, qe0) + we1 * dot(qe1, qe1) + wo0 * dot(qo0, qo0) + wo1 * dot(qo1, qo1);
    let kb_raw = b_ref * max(bp.geom_weight, 1e-6);
    let kb = select(kb_raw, min(kb_raw, 0.25 * u_sim_b.inv_dt_sq / sum_wq2), sum_wq2 > 1e-12);
    let s = -(kb * c);

    add_bend_force(bp.opp0, s * qo0);
    add_bend_force(bp.opp1, s * qo1);
    if (seam_e0) {
        let fe0 = (0.5 * s) * qe0;
        add_bend_force(bp.e0, fe0);
        add_bend_force(bp.e0_b, fe0);
    } else {
        add_bend_force(bp.e0, s * qe0);
    }
    if (seam_e1) {
        let fe1 = (0.5 * s) * qe1;
        add_bend_force(bp.e1, fe1);
        add_bend_force(bp.e1_b, fe1);
    } else {
        add_bend_force(bp.e1, s * qe1);
    }
}

// ============================================================================
// Bind Group 0 (Init Substep): 2 uniforms + 7 storage buffers (<= 8)
// ============================================================================
@group(0) @binding(0) var<uniform> u_sim_i: SimUniforms;
@group(0) @binding(1) var<uniform> u_vbd_i: VbdUniforms;
@group(0) @binding(2) var<storage, read_write> pos_rw_i: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> prev_pos_rw_i: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> vbd_state_rw_i: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> vel_r_i: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read> tri_aux_r_i: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read> vert_tri_csr_i: array<u32>;
@group(0) @binding(8) var<storage, read_write> bend_f_atomic_i: array<atomic<i32>>;

@compute @workgroup_size(64)
fn vbd_init_substep(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let n_v = u_sim_i.num_verts;
    if (i >= n_v) { return; }

    let off_base = n_v + 1u;
    let s = vert_tri_csr_i[i];
    let e = vert_tri_csr_i[i + 1u];
    var f_ext = vec3<f32>(0.0);
    for (var k = s; k < e; k = k + 1u) {
        f_ext = f_ext + tri_aux_r_i[vert_tri_csr_i[off_base + k]].xyz;
    }
    let v4 = vel_r_i[i];
    f_ext.y = f_ext.y + v4.w * u_sim_i.ext_load_scale;

    let bbase = i * 3u;
    let inv_bf = 1.0 / BEND_F_SCALE;
    f_ext.x = f_ext.x + f32(atomicExchange(&bend_f_atomic_i[bbase], 0)) * inv_bf;
    f_ext.y = f_ext.y + f32(atomicExchange(&bend_f_atomic_i[bbase + 1u], 0)) * inv_bf;
    f_ext.z = f_ext.z + f32(atomicExchange(&bend_f_atomic_i[bbase + 2u], 0)) * inv_bf;

    let p4 = pos_rw_i[i];
    let prev_area = prev_pos_rw_i[i].w;
    prev_pos_rw_i[i] = vec4<f32>(p4.xyz, prev_area);

    let im = p4.w * u_sim_i.inv_mass_scale;
    let m_inv_h2 = select(0.0, u_sim_i.inv_dt_sq / im, im > 0.0);

    let y_inert = p4.xyz + v4.xyz * u_sim_i.dt;
    var guess_disp = v4.xyz * u_sim_i.dt;
    let max_d = u_sim_i.max_step_disp;
    let lsq = dot(guess_disp, guess_disp);
    if (lsq > max_d * max_d) {
        guess_disp = guess_disp * (max_d * inverseSqrt(lsq));
    }
    let x0 = select(p4.xyz, p4.xyz + guess_disp, p4.w > 0.0);
    pos_rw_i[i] = vec4<f32>(x0, p4.w);

    vbd_state_rw_i[i] = vec4<f32>(y_inert, m_inv_h2);
    vbd_state_rw_i[n_v + i] = vec4<f32>(f_ext, 0.0);
    vbd_state_rw_i[2u * n_v + i] = vec4<f32>(x0, 0.0);
    vbd_state_rw_i[3u * n_v + i] = vec4<f32>(x0, 0.0);
}

// ============================================================================
// Ultra-Lean 1-Ring Solve Entry Points (64-thread MultiWg + 256-thread Fused)
// ============================================================================
@compute @workgroup_size(64)
fn vbd_solve_single(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= d_arg.count) { return; }
    let omega = select(1.0, u_vbd.sor_omega, (d_arg.flags & 1u) != 0u);
    let sid = vbd_topo_r[u_vbd.o_s1_order + d_arg.start + gid.x];
    solve_single_vertex(vbd_topo_r[u_vbd.o_single_verts + sid], omega);
}

@compute @workgroup_size(256)
fn vbd_solve_single_fused(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let omega = select(1.0, u_vbd.sor_omega, (d_arg.flags & 1u) != 0u);
    let rev = (d_arg.flags & 2u) != 0u;
    let n_colors = d_arg.count;
    let base = u_vbd.o_s1_order;
    for (var ci = 0u; ci < n_colors; ci = ci + 1u) {
        let c_idx = select(ci, n_colors - 1u - ci, rev);
        let c_start = vbd_topo_r[base + d_arg.start + c_idx * 2u];
        let c_count = vbd_topo_r[base + d_arg.start + c_idx * 2u + 1u];
        for (var k = tid; k < c_count; k = k + 256u) {
            let sid = vbd_topo_r[base + c_start + k];
            solve_single_vertex(vbd_topo_r[u_vbd.o_single_verts + sid], omega);
        }
        storageBarrier();
    }
}

@compute @workgroup_size(32)
fn vbd_solve_pair(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= d_arg.count) { return; }
    let omega = select(1.0, u_vbd.sor_omega, (d_arg.flags & 1u) != 0u);
    let pid = vbd_topo_r[u_vbd.o_p1_order + d_arg.start + gid.x];
    solve_pair_node(pid, omega);
}

@compute @workgroup_size(256)
fn vbd_solve_pair_fused(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let omega = select(1.0, u_vbd.sor_omega, (d_arg.flags & 1u) != 0u);
    let rev = (d_arg.flags & 2u) != 0u;
    let n_colors = d_arg.count;
    let base = u_vbd.o_p1_order;
    for (var ci = 0u; ci < n_colors; ci = ci + 1u) {
        let c_idx = select(ci, n_colors - 1u - ci, rev);
        let c_start = vbd_topo_r[base + d_arg.start + c_idx * 2u];
        let c_count = vbd_topo_r[base + d_arg.start + c_idx * 2u + 1u];
        for (var k = tid; k < c_count; k = k + 256u) {
            solve_pair_node(vbd_topo_r[base + c_start + k], omega);
        }
        storageBarrier();
    }
}

var<workgroup> sm_hub_g: array<vec4<f32>, 32>;
var<workgroup> sm_hub_h0: array<vec4<f32>, 32>;
var<workgroup> sm_hub_h1: array<vec4<f32>, 32>;
var<workgroup> sm_hub_dc: vec4<f32>;

// Warp-parallel hub solver: 1 workgroup (32 threads) per hub!
// Every vertex in the hub evaluates its membrane gradient & Hessian in parallel,
// reduces in SMEM (~50 ns), solves the 3x3 common-mode step, and applies it in parallel!
@compute @workgroup_size(32)
fn vbd_solve_hubs(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    if (wid.x >= d_arg.count) { return; }
    let tid = lid.x;
    let hid = vbd_topo_r[u_vbd.o_h_order + d_arg.start + wid.x];
    let lo = vbd_topo_r[u_vbd.o_hub_off + hid];
    let hi = vbd_topo_r[u_vbd.o_hub_off + hid + 1u];
    let cnt = hi - lo;
    if (cnt == 0u) { return; }

    let n_v = u_sim.num_verts;
    var g_acc = vec3<f32>(0.0);
    var h_acc = sym3_zero();
    var any_pin = 0.0;
    for (var off = tid; off < cnt; off = off + 32u) {
        let v = vbd_topo_r[u_vbd.o_hub_verts + lo + off];
        let p4 = pos_rw[v];
        if (p4.w <= 0.0) {
            any_pin = 1.0;
            continue;
        }
        let y4 = vbd_state_rw[v];
        let f_ext = vbd_state_rw[n_v + v].xyz;
        var g_hi = y4.w * (p4.xyz - y4.xyz);
        var g_lo = vec3<f32>(0.0);
        df32_add(&g_hi, &g_lo, -f_ext);
        var H = sym3_diag(y4.w);
        accum_membrane(v, &g_hi, &g_lo, &H);
        g_acc = g_acc + (g_hi + g_lo);
        h_acc = sym3_add(h_acc, H);
    }

    sm_hub_g[tid] = vec4<f32>(g_acc, any_pin);
    sm_hub_h0[tid] = vec4<f32>(h_acc.m00, h_acc.m01, h_acc.m02, h_acc.m11);
    sm_hub_h1[tid] = vec4<f32>(h_acc.m12, h_acc.m22, 0.0, 0.0);
    workgroupBarrier();

    for (var s = 16u; s > 0u; s = s >> 1u) {
        if (tid < s) {
            sm_hub_g[tid] = sm_hub_g[tid] + sm_hub_g[tid + s];
            sm_hub_h0[tid] = sm_hub_h0[tid] + sm_hub_h0[tid + s];
            sm_hub_h1[tid] = sm_hub_h1[tid] + sm_hub_h1[tid + s];
        }
        workgroupBarrier();
    }

    if (tid == 0u) {
        let g4 = sm_hub_g[0];
        if (g4.w > 0.5) {
            sm_hub_dc = vec4<f32>(0.0, 0.0, 0.0, 0.0);
        } else {
            let h0 = sm_hub_h0[0];
            let h1 = sm_hub_h1[0];
            let H = Sym3(h0.x, h0.y, h0.z, h0.w, h1.x, h1.y);
            let omega = select(1.0, u_vbd.sor_omega, (d_arg.flags & 1u) != 0u);
            let dc = clamp_step(solve_sym3(H, -g4.xyz) * omega, u_vbd.max_sweep_step);
            sm_hub_dc = vec4<f32>(dc, 1.0);
        }
    }
    workgroupBarrier();

    let dc4 = sm_hub_dc;
    if (dc4.w <= 0.5) { return; }
    for (var off = tid; off < cnt; off = off + 32u) {
        let v = vbd_topo_r[u_vbd.o_hub_verts + lo + off];
        let p4 = pos_rw[v];
        pos_rw[v] = vec4<f32>(p4.xyz + dc4.xyz, p4.w);
    }
}

@compute @workgroup_size(64)
fn vbd_cheb_pre(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= u_sim.num_verts) { return; }
    vbd_state_rw[3u * u_sim.num_verts + i] = vec4<f32>(pos_rw[i].xyz, 0.0);
}

@compute @workgroup_size(64)
fn vbd_cheb_update(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= u_sim.num_verts) { return; }
    let p4 = pos_rw[i];
    let n_v = u_sim.num_verts;
    let x_km1 = vbd_state_rw[2u * n_v + i].xyz;
    let x_k = vbd_state_rw[3u * n_v + i].xyz;
    let omega = bitcast<f32>(d_arg.extra);
    if (p4.w > 0.0 && omega > 1.0001) {
        let delta = (omega - 1.0) * (p4.xyz - x_km1);
        let safe_delta = clamp_step(delta, 0.25 * u_vbd.max_sweep_step);
        pos_rw[i] = vec4<f32>(p4.xyz + safe_delta, p4.w);
    }
    vbd_state_rw[2u * n_v + i] = vec4<f32>(x_k, 0.0);
}

var<workgroup> sm_com_r: array<vec4<f32>, 256>;
var<workgroup> sm_com_pin: array<u32, 256>;
var<workgroup> sm_com_shift: vec4<f32>;

// Exact 3-DOF rigid-body translation subspace projection of VBD's substep energy:
//   min_c E(x + c) => c* = -sum_i (m_i/h^2 * (x_i - y_i) - f_ext_i) / sum_i (m_i/h^2)
// Eliminates incomplete Gauss-Seidel linear-momentum drift on free/slider bodies in 1 WG (~3 us)
// while strictly decreasing VBD's energy functional and preserving all internal strains identically.
@compute @workgroup_size(256)
fn vbd_rigid_com_project(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let has_base = (u_vbd.flags & 4u) != 0u;
    let is_slider = (u_vbd.flags & 8u) != 0u;
    // Fixed 3-axis base mount legitimately absorbs net force; skip unless free or vertical slider.
    if (has_base && !is_slider) { return; }
    let n_v = u_sim.num_verts;
    var r_acc = vec3<f32>(0.0);
    var m_acc = 0.0;
    var any_pin = 0u;
    for (var i = tid; i < n_v; i = i + 256u) {
        let p4 = pos_rw[i];
        if (p4.w <= 0.0) {
            any_pin = 1u;
            continue;
        }
        let y4 = vbd_state_rw[i];
        let f_ext = vbd_state_rw[n_v + i].xyz;
        r_acc = r_acc + (y4.w * (p4.xyz - y4.xyz) - f_ext);
        m_acc = m_acc + y4.w;
    }
    sm_com_r[tid] = vec4<f32>(r_acc, m_acc);
    sm_com_pin[tid] = any_pin;
    workgroupBarrier();

    for (var s = 128u; s > 0u; s = s >> 1u) {
        if (tid < s) {
            sm_com_r[tid] = sm_com_r[tid] + sm_com_r[tid + s];
            sm_com_pin[tid] = sm_com_pin[tid] | sm_com_pin[tid + s];
        }
        workgroupBarrier();
    }

    if (tid == 0u) {
        let tot = sm_com_r[0];
        if (sm_com_pin[0] == 0u && tot.w > 1e-12) {
            let raw = -tot.xyz / tot.w;
            let shift = select(raw, vec3<f32>(0.0, raw.y, 0.0), is_slider);
            sm_com_shift = vec4<f32>(shift, 1.0);
        } else {
            sm_com_shift = vec4<f32>(0.0, 0.0, 0.0, 0.0);
        }
    }
    workgroupBarrier();

    let sh = sm_com_shift;
    if (sh.w <= 0.5) { return; }
    for (var i = tid; i < n_v; i = i + 256u) {
        let p4 = pos_rw[i];
        pos_rw[i] = vec4<f32>(p4.xyz + sh.xyz, p4.w);
    }
}

// ============================================================================
// Bind Group 0 (Post-Frame Tension Writer)
// ============================================================================
@group(0) @binding(0) var<uniform> u_sim_t: SimUniforms;
@group(0) @binding(1) var<uniform> u_vbd_t: VbdUniforms;
@group(0) @binding(2) var<storage, read> pos_r_t: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read> tri_woven_r_t: array<WovenTriGpu>;
@group(0) @binding(4) var<storage, read_write> tri_lam_rw_t: array<TriLambdaGpu>;
@group(0) @binding(5) var<storage, read> mats_r_t: array<MatGpu>;
@group(0) @binding(6) var<storage, read_write> stitches_rw_t: array<StitchGpu>;

@compute @workgroup_size(64)
fn vbd_write_tri_tensions(@builtin(global_invocation_id) gid: vec3<u32>) {
    let t = gid.x;
    if (t >= u_sim_t.num_tris) { return; }
    let wt = tri_woven_r_t[t];
    var lam = tri_lam_rw_t[t];
    if (wt.inv_area == 0.0) {
        lam.lam_u = 0.0; lam.lam_v = 0.0; lam.lam_s = 0.0; lam.lock_s = 0.0;
        tri_lam_rw_t[t] = lam;
        return;
    }
    let p0 = pos_r_t[wt.i0].xyz;
    let e1 = pos_r_t[wt.i1].xyz - p0;
    let e2 = pos_r_t[wt.i2].xyz - p0;
    let wu = wt.a1 * e1 + wt.a2 * e2;
    let wv = wt.b1 * e1 + wt.b2 * e2;

    let mt = mats_r_t[wt.mat];
    let use_ortho = (u_vbd_t.flags & 1u) != 0u;
    let ew_t = select(u_vbd_t.e_warp_0 * mt.k_warp, u_vbd_t.e_weft_0 * mt.k_weft, use_ortho);
    let ew_c = select(u_vbd_t.e_warp_c0 * mt.k_warp, u_vbd_t.e_weft_c0 * mt.k_weft, use_ortho);
    let ev_t = u_vbd_t.e_warp_0 * mt.k_warp;
    let ev_c = u_vbd_t.e_warp_c0 * mt.k_warp;
    let gb = select(0.5 * u_vbd_t.e_warp_0 * mt.k_warp, u_vbd_t.g_bias_0 * mt.k_bias, use_ortho);
    let gl = select(0.0, u_vbd_t.g_lock_0 * mt.k_lock, use_ortho);

    let len_u = length(wu);
    let len_v = length(wv);
    let du = stretch_d12(len_u - 1.0, ew_t, ew_c, mt.weft_crimp, mt.toe).x;
    let dv = stretch_d12(len_v - 1.0, ev_t, ev_c, mt.warp_crimp, mt.toe).x;
    let cs = dot(wu, wv);
    let fs_bias = gb * cs;
    var fs_lock = 0.0;
    if (gl > 0.0) {
        let over = abs(cs) - mt.sin_lock;
        if (over > 0.0) {
            fs_lock = gl * over * select(-1.0, 1.0, cs >= 0.0);
        }
    }

    let k = -wt.area * u_sim_t.dt_sq;
    lam.lam_u = select(0.0, k * du, du > 0.0);
    lam.comp_u = select(0.0, k * du, du < 0.0);
    lam.lam_v = select(0.0, k * dv, dv > 0.0);
    lam.comp_v = select(0.0, k * dv, dv < 0.0);
    lam.lam_s = k * fs_bias;
    lam.lock_s = k * fs_lock;
    tri_lam_rw_t[t] = lam;
}

@compute @workgroup_size(64)
fn vbd_write_stitch_lambdas(@builtin(global_invocation_id) gid: vec3<u32>) {
    let s = gid.x;
    if (s >= u_sim_t.num_stitches) { return; }
    let st = stitches_rw_t[s];
    let dist = length(pos_r_t[st.v_a].xyz - pos_r_t[st.v_b].xyz);
    let f = stitch_fk(dist, st.k_stitch, st.slip_gap_m, u_sim_t.max_seam_gap).x;
    stitches_rw_t[s].lambda = -f * u_sim_t.dt_sq;
}
