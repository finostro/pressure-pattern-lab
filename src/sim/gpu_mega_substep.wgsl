// ============================================================================
// InflataCAD — Zero-storageBarrier 512-Thread SMEM Contact Kernels (n_v <= 2048)
// ============================================================================
// Requires: max_compute_workgroup_storage_size >= 44032, max_compute_invocations_per_workgroup >= 512.
// Uses the exact same 8-storage-buffer `bg_contact_solve` bind group as `gpu_shaders.wgsl`!
// When n_act <= 512 && n_cand <= 1536, holds ALL active vertex positions, vertex degrees,
// contact lambdas, contact impulses, and active bitmasks in 42.4 KB SMEM with ZERO
// storageBarrier() calls and ZERO global writes until the single final flush!
// Automatically falls back to global memory if n_act > 512 or n_cand > 1536 on any frame.
// ============================================================================

const CONTACT_FORCE_MN_SCALE: f32 = 1000.0;
const ST_CONTACT_CNT: u32 = 4u;
const ST_CONTACT_FORCE_MN: u32 = 132u;
const ST_MAX_PEN_BITS: u32 = 134u;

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

struct DispatchArg {
    start: u32,
    count: u32,
    flags: u32,
    extra: u32,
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
};

@group(0) @binding(0) var<uniform> u_cp: SimUniforms;
@group(0) @binding(1) var<storage, read_write> pos_rw_cp: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> prev_pos_r_cp: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> vel_rw_cp: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> contacts_rw_cp: array<ContactConstraintGpu>;
@group(0) @binding(5) var<storage, read> csr_r_cp: array<u32>;
@group(0) @binding(6) var<storage, read_write> vcf_rw_cp: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read_write> state_atomic_cp: array<atomic<i32>>;
@group(0) @binding(8) var<storage, read_write> contact_bits_rw_cp: array<u32>;

@group(1) @binding(0) var<uniform> d_arg: DispatchArg;

var<workgroup> sm_hdr: vec2<u32>;                  //      8 B
var<workgroup> sm_v2a: array<u32, 2048>;           //  8,192 B (vertex -> active_idx)
var<workgroup> sm_pos: array<vec4<f32>, 512>;      //  8,192 B (active vertex pos or vel)
var<workgroup> sm_deg: array<f32, 512>;            //  2,048 B (active vertex degree)
var<workgroup> sm_imp_x: array<f32, 1536>;         //  6,144 B
var<workgroup> sm_imp_y: array<f32, 1536>;         //  6,144 B
var<workgroup> sm_imp_z: array<f32, 1536>;         //  6,144 B
var<workgroup> sm_lam: array<f32, 1536>;           //  6,144 B
var<workgroup> sm_bitmask: array<atomic<u32>, 48>; //    192 B (1536 bits)
var<workgroup> sm_mask_ro: array<u32, 48>;         //    192 B
var<workgroup> sm_bits16: array<atomic<u32>, 16>;  //     64 B (fallback)

fn corner_weight_sm(ci: u32, k: u32) -> f32 {
    if (k == 0u) { return contacts_rw_cp[ci].w0; }
    if (k == 1u) { return contacts_rw_cp[ci].w1; }
    if (k == 2u) { return contacts_rw_cp[ci].w2; }
    return contacts_rw_cp[ci].w3;
}

@compute @workgroup_size(512)
fn contact_proj_2sweeps_smem(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let n_v = u_cp.num_verts;
    let n_pad = max(((n_v + 255u) / 256u) * 256u, 256u);
    let starts_off = n_pad;
    let active_off = 3u * n_pad + 3u;
    let entries_off = 4u * n_pad + 3u;
    if (tid == 0u) {
        sm_hdr = vec2<u32>(csr_r_cp[3u * n_pad + 1u], csr_r_cp[3u * n_pad + 2u]);
    }
    let hdr = workgroupUniformLoad(&sm_hdr);
    let n_cand = hdr.x;
    let n_act = hdr.y;
    if (n_cand == 0u) { return; }
    let max_ent = u_cp.max_contacts * 4u;

    // Fast path: 100% SMEM-resident, ZERO storageBarrier()s!
    if (n_act <= 512u && n_cand <= 1536u && n_v <= 2048u) {
        if (tid < n_act) {
            let v = csr_r_cp[active_off + tid];
            sm_v2a[v] = tid;
            sm_pos[tid] = pos_rw_cp[v];
        }
        for (var ci = tid; ci < n_cand; ci = ci + 512u) {
            sm_lam[ci] = contacts_rw_cp[ci].lambda_n;
        }
        workgroupBarrier();

        for (var sweep = 0u; sweep < 2u; sweep = sweep + 1u) {
            if (tid < 48u) { atomicStore(&sm_bitmask[tid], 0u); }
            workgroupBarrier();

            // 1. Evaluate active set & stash c_val in sm_imp_x (ZERO global writes!)
            for (var ci = tid; ci < n_cand; ci = ci + 512u) {
                let d_tgt = contacts_rw_cp[ci].d_target;
                if (d_tgt <= 0.0) { continue; }
                let c = contacts_rw_cp[ci];
                let p0 = sm_pos[sm_v2a[c.v0]].xyz;
                let p1 = sm_pos[sm_v2a[c.v1]].xyz;
                let p2 = sm_pos[sm_v2a[c.v2]].xyz;
                let p3 = sm_pos[sm_v2a[c.v3]].xyz;
                let r = c.w0 * p0 + c.w1 * p1 + c.w2 * p2 + c.w3 * p3;
                let sn = vec3<f32>(c.snx, c.sny, c.snz);
                let c_val = dot(r, sn) - d_tgt;
                if (c_val < 0.0 || sm_lam[ci] > 0.0) {
                    atomicOr(&sm_bitmask[ci >> 5u], 1u << (ci & 31u));
                    sm_imp_x[ci] = c_val;
                }
            }
            workgroupBarrier();
            if (tid < 48u) {
                sm_mask_ro[tid] = atomicLoad(&sm_bitmask[tid]);
            }
            workgroupBarrier();

            // 2. Active-set per-vertex degree into sm_deg (1 iteration: tid < n_act <= 512!)
            if (tid < n_act) {
                let v = csr_r_cp[active_off + tid];
                let s = csr_r_cp[starts_off + v];
                let e = min(csr_r_cp[starts_off + v + 1u], max_ent);
                var deg = 0.0;
                for (var idx = s; idx < e; idx = idx + 1u) {
                    let ent = csr_r_cp[entries_off + idx];
                    let ci = ent >> 2u;
                    if ((sm_mask_ro[ci >> 5u] & (1u << (ci & 31u))) == 0u) { continue; }
                    let wk = abs(corner_weight_sm(ci, ent & 3u));
                    if (wk > 1e-8) { deg = deg + wk; }
                }
                sm_deg[tid] = deg;
            }
            workgroupBarrier();

            // 3. Evaluate Signorini delta-lambda & impulse into sm_lam & sm_imp_x/y/z
            for (var ci = tid; ci < n_cand; ci = ci + 512u) {
                if ((sm_mask_ro[ci >> 5u] & (1u << (ci & 31u))) == 0u) { continue; }
                let c = contacts_rw_cp[ci];
                let c_val = sm_imp_x[ci];
                let cur_lam = sm_lam[ci];
                var imp = vec3<f32>(0.0);
                if (c_val < 0.0 || cur_lam > 0.0) {
                    let a0 = sm_v2a[c.v0];
                    let a1 = sm_v2a[c.v1];
                    let a2 = sm_v2a[c.v2];
                    let a3 = sm_v2a[c.v3];
                    let im0 = sm_pos[a0].w * u_cp.inv_mass_scale;
                    let im1 = sm_pos[a1].w * u_cp.inv_mass_scale;
                    let im2 = sm_pos[a2].w * u_cp.inv_mass_scale;
                    let im3 = sm_pos[a3].w * u_cp.inv_mass_scale;
                    let w_sum = c.w0 * c.w0 * im0 + c.w1 * c.w1 * im1 + c.w2 * c.w2 * im2 + c.w3 * c.w3 * im3;
                    if (w_sum >= 1e-12) {
                        let alpha_c = u_cp.alpha_contact;
                        let raw_dl = (-c_val - alpha_c * cur_lam) / (w_sum + alpha_c);
                        let target_l = max(cur_lam + raw_dl, 0.0);
                        let diff_l = target_l - cur_lam;
                        if (abs(diff_l) >= 1e-14) {
                            let maj_den = im0 * abs(c.w0) * sm_deg[a0]
                                + im1 * abs(c.w1) * sm_deg[a1]
                                + im2 * abs(c.w2) * sm_deg[a2]
                                + im3 * abs(c.w3) * sm_deg[a3];
                            let omega = select(1.0, clamp(w_sum / maj_den, 0.0, 1.0), maj_den > 1e-12);
                            let dl = omega * diff_l;
                            let sn = vec3<f32>(c.snx, c.sny, c.snz);
                            imp = sn * dl;
                            sm_lam[ci] = max(cur_lam + dl, 0.0);
                        }
                    }
                }
                sm_imp_x[ci] = imp.x;
                sm_imp_y[ci] = imp.y;
                sm_imp_z[ci] = imp.z;
            }
            workgroupBarrier();

            // 4. Deterministic CSR position gather into sm_pos (ZERO global writes!)
            if (tid < n_act) {
                let p4 = sm_pos[tid];
                let im = p4.w * u_cp.inv_mass_scale;
                if (im > 0.0) {
                    let v = csr_r_cp[active_off + tid];
                    let s = csr_r_cp[starts_off + v];
                    let e = min(csr_r_cp[starts_off + v + 1u], max_ent);
                    var dp = vec3<f32>(0.0);
                    var any_hit = false;
                    for (var idx = s; idx < e; idx = idx + 1u) {
                        let ent = csr_r_cp[entries_off + idx];
                        let ci = ent >> 2u;
                        if ((sm_mask_ro[ci >> 5u] & (1u << (ci & 31u))) == 0u) { continue; }
                        let wk = corner_weight_sm(ci, ent & 3u);
                        if (abs(wk) <= 1e-8) { continue; }
                        let imp = vec3<f32>(sm_imp_x[ci], sm_imp_y[ci], sm_imp_z[ci]);
                        dp = dp + imp * (wk * im);
                        any_hit = true;
                    }
                    if (any_hit) {
                        sm_pos[tid] = vec4<f32>(p4.xyz + dp, p4.w);
                    }
                }
            }
            workgroupBarrier();
        }

        // Single final flush to global memory!
        if (tid < n_act) {
            let v = csr_r_cp[active_off + tid];
            pos_rw_cp[v] = sm_pos[tid];
        }
        for (var ci = tid; ci < n_cand; ci = ci + 512u) {
            contacts_rw_cp[ci].lambda_n = sm_lam[ci];
        }
        return;
    }

    // Fallback when n_act > 512 or n_cand > 1536
    let bits_stride = (u_cp.max_contacts + 31u) / 32u;
    for (var sweep = 0u; sweep < 2u; sweep = sweep + 1u) {
        for (var base = 0u; base < n_cand; base = base + 512u) {
            if (tid < 16u) { atomicStore(&sm_bits16[tid], 0u); }
            workgroupBarrier();
            let ci = base + tid;
            if (ci < n_cand) {
                let d_tgt = contacts_rw_cp[ci].d_target;
                if (d_tgt > 0.0) {
                    let c = contacts_rw_cp[ci];
                    let r = c.w0 * pos_rw_cp[c.v0].xyz + c.w1 * pos_rw_cp[c.v1].xyz
                        + c.w2 * pos_rw_cp[c.v2].xyz + c.w3 * pos_rw_cp[c.v3].xyz;
                    let c_val = dot(r, vec3<f32>(c.snx, c.sny, c.snz)) - d_tgt;
                    if (c_val < 0.0 || c.lambda_n > 0.0) {
                        atomicOr(&sm_bits16[tid >> 5u], 1u << (tid & 31u));
                        contacts_rw_cp[ci].step_ix = c_val;
                    }
                }
            }
            workgroupBarrier();
            if (tid < 16u) {
                let word = (base >> 5u) + tid;
                if (word < bits_stride) { contact_bits_rw_cp[word] = atomicLoad(&sm_bits16[tid]); }
            }
            workgroupBarrier();
        }
        storageBarrier();

        for (var ai = tid; ai < n_act; ai = ai + 512u) {
            let v = csr_r_cp[active_off + ai];
            let s = csr_r_cp[starts_off + v];
            let e = min(csr_r_cp[starts_off + v + 1u], max_ent);
            var deg = 0.0;
            for (var idx = s; idx < e; idx = idx + 1u) {
                let ent = csr_r_cp[entries_off + idx];
                let ci = ent >> 2u;
                if ((contact_bits_rw_cp[ci >> 5u] & (1u << (ci & 31u))) == 0u) { continue; }
                let wk = abs(corner_weight_sm(ci, ent & 3u));
                if (wk > 1e-8) { deg = deg + wk; }
            }
            let cur = vcf_rw_cp[v];
            vcf_rw_cp[v] = vec4<f32>(cur.xyz, deg);
        }
        storageBarrier();

        for (var ci = tid; ci < n_cand; ci = ci + 512u) {
            if ((contact_bits_rw_cp[ci >> 5u] & (1u << (ci & 31u))) == 0u) { continue; }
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
                        imp = vec3<f32>(c.snx, c.sny, c.snz) * dl;
                        contacts_rw_cp[ci].lambda_n = max(c.lambda_n + dl, 0.0);
                    }
                }
            }
            contacts_rw_cp[ci].step_ix = imp.x;
            contacts_rw_cp[ci].step_iy = imp.y;
            contacts_rw_cp[ci].step_iz = imp.z;
        }
        storageBarrier();

        for (var ai = tid; ai < n_act; ai = ai + 512u) {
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
                if ((contact_bits_rw_cp[ci >> 5u] & (1u << (ci & 31u))) == 0u) { continue; }
                let wk = corner_weight_sm(ci, ent & 3u);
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

@compute @workgroup_size(512)
fn contact_fric_force_smem(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let n_v = u_cp.num_verts;
    let n_pad = max(((n_v + 255u) / 256u) * 256u, 256u);
    let starts_off = n_pad;
    let active_off = 3u * n_pad + 3u;
    let entries_off = 4u * n_pad + 3u;
    if (tid == 0u) {
        sm_hdr = vec2<u32>(csr_r_cp[3u * n_pad + 1u], csr_r_cp[3u * n_pad + 2u]);
    }
    let hdr = workgroupUniformLoad(&sm_hdr);
    let n_cand = hdr.x;
    let n_act = hdr.y;
    if (n_cand == 0u) { return; }
    let max_ent = u_cp.max_contacts * 4u;
    let has_fric = (d_arg.flags & 1u) != 0u;
    let mu = u_cp.contact_friction;

    if (n_act <= 512u && n_cand <= 1536u && n_v <= 2048u) {
        if (tid < 48u) { atomicStore(&sm_bitmask[tid], 0u); }
        if (tid < n_act) {
            let v = csr_r_cp[active_off + tid];
            sm_v2a[v] = tid;
            sm_pos[tid] = pos_rw_cp[v];
        }
        workgroupBarrier();

        for (var ci = tid; ci < n_cand; ci = ci + 512u) {
            let lam = contacts_rw_cp[ci].lambda_n;
            sm_lam[ci] = lam;
            if (lam > 0.0) {
                atomicOr(&sm_bitmask[ci >> 5u], 1u << (ci & 31u));
            }
        }
        workgroupBarrier();
        if (tid < 48u) {
            sm_mask_ro[tid] = atomicLoad(&sm_bitmask[tid]);
        }
        workgroupBarrier();

        // 1. Vertex degrees into sm_deg (and stash into vcf.w on flush for contact_damp_vel_smem!)
        if (tid < n_act) {
            let v = csr_r_cp[active_off + tid];
            let s = csr_r_cp[starts_off + v];
            let e = min(csr_r_cp[starts_off + v + 1u], max_ent);
            var deg = 0.0;
            for (var idx = s; idx < e; idx = idx + 1u) {
                let ent = csr_r_cp[entries_off + idx];
                let ci = ent >> 2u;
                if ((sm_mask_ro[ci >> 5u] & (1u << (ci & 31u))) == 0u) { continue; }
                let wk = abs(corner_weight_sm(ci, ent & 3u));
                if (wk > 1e-8) { deg = deg + wk; }
            }
            sm_deg[tid] = deg;
        }
        workgroupBarrier();

        // 2. Evaluate friction impulse into sm_imp_x/y/z (ZERO global writes!)
        var force_mn_sum = 0i;
        for (var ci = tid; ci < n_cand; ci = ci + 512u) {
            if ((sm_mask_ro[ci >> 5u] & (1u << (ci & 31u))) == 0u) { continue; }
            let c = contacts_rw_cp[ci];
            let lam = sm_lam[ci];
            let fn_c = lam * u_cp.inv_dt_sq;
            force_mn_sum = force_mn_sum + i32(clamp(fn_c * CONTACT_FORCE_MN_SCALE, 0.0, 2e8));
            var imp_t = vec3<f32>(0.0);
            if (mu > 1e-4) {
                let a0 = sm_v2a[c.v0];
                let a1 = sm_v2a[c.v1];
                let a2 = sm_v2a[c.v2];
                let a3 = sm_v2a[c.v3];
                let p0 = sm_pos[a0];
                let p1 = sm_pos[a1];
                let p2 = sm_pos[a2];
                let p3 = sm_pos[a3];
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
                        let maj_den = im0 * abs(c.w0) * sm_deg[a0]
                            + im1 * abs(c.w1) * sm_deg[a1]
                            + im2 * abs(c.w2) * sm_deg[a2]
                            + im3 * abs(c.w3) * sm_deg[a3];
                        let omega = select(1.0, clamp(w_sum / maj_den, 0.0, 1.0), maj_den > 1e-12);
                        let dl_t = min(omega * t_len / w_sum, mu * lam);
                        imp_t = t_vec * (-dl_t / t_len);
                    }
                }
            }
            sm_imp_x[ci] = imp_t.x;
            sm_imp_y[ci] = imp_t.y;
            sm_imp_z[ci] = imp_t.z;
        }
        if (force_mn_sum != 0i) {
            atomicAdd(&state_atomic_cp[ST_CONTACT_FORCE_MN], force_mn_sum);
        }
        workgroupBarrier();

        // 3. Gather friction dp + contact force + write vcf.w = sm_deg in 1 flush!
        if (tid < n_act) {
            let v = csr_r_cp[active_off + tid];
            let s = csr_r_cp[starts_off + v];
            let e = min(csr_r_cp[starts_off + v + 1u], max_ent);
            let p4 = sm_pos[tid];
            let im = p4.w * u_cp.inv_mass_scale;
            let do_pos = has_fric && im > 0.0;
            var dp = vec3<f32>(0.0);
            var f_add = vec3<f32>(0.0);
            var any_hit = false;
            for (var idx = s; idx < e; idx = idx + 1u) {
                let ent = csr_r_cp[entries_off + idx];
                let ci = ent >> 2u;
                if ((sm_mask_ro[ci >> 5u] & (1u << (ci & 31u))) == 0u) { continue; }
                let wk = corner_weight_sm(ci, ent & 3u);
                if (abs(wk) <= 1e-8) { continue; }
                any_hit = true;
                if (do_pos) {
                    let imp = vec3<f32>(sm_imp_x[ci], sm_imp_y[ci], sm_imp_z[ci]);
                    dp = dp + imp * (wk * im);
                }
                let fn_c = sm_lam[ci] * u_cp.inv_dt_sq;
                let sn = vec3<f32>(contacts_rw_cp[ci].snx, contacts_rw_cp[ci].sny, contacts_rw_cp[ci].snz);
                f_add = f_add + sn * (fn_c * wk);
            }
            if (any_hit && do_pos) {
                pos_rw_cp[v] = vec4<f32>(p4.xyz + dp, p4.w);
            }
            let cur = vcf_rw_cp[v];
            vcf_rw_cp[v] = vec4<f32>(cur.xyz + f_add, sm_deg[tid]);
        }
        return;
    }

    // Fallback when n_act > 512 or n_cand > 1536
    for (var ai = tid; ai < n_act; ai = ai + 512u) {
        let v = csr_r_cp[active_off + ai];
        let s = csr_r_cp[starts_off + v];
        let e = min(csr_r_cp[starts_off + v + 1u], max_ent);
        var deg = 0.0;
        for (var idx = s; idx < e; idx = idx + 1u) {
            let ent = csr_r_cp[entries_off + idx];
            let ci = ent >> 2u;
            if (contacts_rw_cp[ci].lambda_n <= 0.0) { continue; }
            let wk = abs(corner_weight_sm(ci, ent & 3u));
            if (wk > 1e-8) { deg = deg + wk; }
        }
        let cur = vcf_rw_cp[v];
        vcf_rw_cp[v] = vec4<f32>(cur.xyz, deg);
    }
    storageBarrier();

    var force_mn_sum = 0i;
    for (var ci = tid; ci < n_cand; ci = ci + 512u) {
        if (contacts_rw_cp[ci].lambda_n <= 0.0) { continue; }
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

    for (var ai = tid; ai < n_act; ai = ai + 512u) {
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
            if (contacts_rw_cp[ci].lambda_n <= 0.0) { continue; }
            let wk = corner_weight_sm(ci, ent & 3u);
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
            if (do_pos) { pos_rw_cp[v] = vec4<f32>(p4.xyz + dp, p4.w); }
            let cur = vcf_rw_cp[v];
            vcf_rw_cp[v] = vec4<f32>(cur.xyz + f_add, cur.w);
        }
    }
}

@compute @workgroup_size(512)
fn contact_damp_vel_smem(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let n_v = u_cp.num_verts;
    let n_pad = max(((n_v + 255u) / 256u) * 256u, 256u);
    let starts_off = n_pad;
    let active_off = 3u * n_pad + 3u;
    let entries_off = 4u * n_pad + 3u;
    if (tid == 0u) {
        sm_hdr = vec2<u32>(csr_r_cp[3u * n_pad + 1u], csr_r_cp[3u * n_pad + 2u]);
    }
    let hdr = workgroupUniformLoad(&sm_hdr);
    let n_cand = hdr.x;
    let n_act = hdr.y;
    if (n_cand == 0u) { return; }
    let max_ent = u_cp.max_contacts * 4u;
    let is_last_sub = (d_arg.flags & 1u) != 0u;

    if (n_act <= 512u && n_cand <= 1536u && n_v <= 2048u) {
        if (tid < 48u) { atomicStore(&sm_bitmask[tid], 0u); }
        if (tid < n_act) {
            let v = csr_r_cp[active_off + tid];
            sm_v2a[v] = tid;
            sm_pos[tid] = vec4<f32>(vel_rw_cp[v].xyz, pos_rw_cp[v].w);
            sm_deg[tid] = vcf_rw_cp[v].w;
        }
        workgroupBarrier();

        var max_pen = 0.0;
        var active_cnt = 0i;
        for (var ci = tid; ci < n_cand; ci = ci + 512u) {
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
            atomicOr(&sm_bitmask[ci >> 5u], 1u << (ci & 31u));
            var imp = vec3<f32>(0.0);
            let a0 = sm_v2a[c.v0];
            let a1 = sm_v2a[c.v1];
            let a2 = sm_v2a[c.v2];
            let a3 = sm_v2a[c.v3];
            let v0 = sm_pos[a0];
            let v1 = sm_pos[a1];
            let v2 = sm_pos[a2];
            let v3 = sm_pos[a3];
            let rv = c.w0 * v0.xyz + c.w1 * v1.xyz + c.w2 * v2.xyz + c.w3 * v3.xyz;
            let sn = vec3<f32>(c.snx, c.sny, c.snz);
            let rel_vn = dot(rv, sn);
            if (rel_vn < -1e-8) {
                let im0 = v0.w;
                let im1 = v1.w;
                let im2 = v2.w;
                let im3 = v3.w;
                let denom = c.w0 * c.w0 * im0 + c.w1 * c.w1 * im1 + c.w2 * c.w2 * im2 + c.w3 * c.w3 * im3;
                if (denom >= 1e-11) {
                    let maj_den = im0 * abs(c.w0) * sm_deg[a0]
                        + im1 * abs(c.w1) * sm_deg[a1]
                        + im2 * abs(c.w2) * sm_deg[a2]
                        + im3 * abs(c.w3) * sm_deg[a3];
                    let omega = select(1.0, clamp(denom / maj_den, 0.0, 1.0), maj_den > 1e-11);
                    let j_n = omega * (rel_vn * 0.75) / denom;
                    imp = -sn * j_n;
                }
            }
            sm_imp_x[ci] = imp.x;
            sm_imp_y[ci] = imp.y;
            sm_imp_z[ci] = imp.z;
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
        if (tid < 48u) {
            sm_mask_ro[tid] = atomicLoad(&sm_bitmask[tid]);
        }
        workgroupBarrier();

        if (tid < n_act) {
            let v = csr_r_cp[active_off + tid];
            let v4 = sm_pos[tid];
            let im = v4.w;
            if (im > 0.0) {
                let s = csr_r_cp[starts_off + v];
                let e = min(csr_r_cp[starts_off + v + 1u], max_ent);
                var dv = vec3<f32>(0.0);
                var any_hit = false;
                for (var idx = s; idx < e; idx = idx + 1u) {
                    let ent = csr_r_cp[entries_off + idx];
                    let ci = ent >> 2u;
                    if ((sm_mask_ro[ci >> 5u] & (1u << (ci & 31u))) == 0u) { continue; }
                    let wk = corner_weight_sm(ci, ent & 3u);
                    if (abs(wk) <= 1e-8) { continue; }
                    let imp = vec3<f32>(sm_imp_x[ci], sm_imp_y[ci], sm_imp_z[ci]);
                    dv = dv + imp * (wk * im);
                    any_hit = true;
                }
                if (any_hit) {
                    vel_rw_cp[v] = vec4<f32>(v4.xyz + dv, vel_rw_cp[v].w);
                }
            }
        }
        return;
    }

    // Fallback when n_act > 512 or n_cand > 1536
    var max_pen = 0.0;
    var active_cnt = 0i;
    for (var ci = tid; ci < n_cand; ci = ci + 512u) {
        let lam = contacts_rw_cp[ci].lambda_n;
        if (!is_last_sub && lam <= 0.0) { continue; }
        let d_tgt = contacts_rw_cp[ci].d_target;
        if (d_tgt <= 0.0) { continue; }
        let c = contacts_rw_cp[ci];
        if (is_last_sub) {
            let r = c.w0 * pos_rw_cp[c.v0].xyz + c.w1 * pos_rw_cp[c.v1].xyz
                + c.w2 * pos_rw_cp[c.v2].xyz + c.w3 * pos_rw_cp[c.v3].xyz;
            let sep = dot(r, vec3<f32>(c.snx, c.sny, c.snz));
            let pen_mm = max(d_tgt - sep, 0.0) * 1000.0;
            max_pen = max(max_pen, pen_mm);
            if (lam > 0.0 || sep < d_tgt) { active_cnt = active_cnt + 1i; }
        }
        if (lam <= 0.0) { continue; }
        var imp = vec3<f32>(0.0);
        let rv = c.w0 * vel_rw_cp[c.v0].xyz + c.w1 * vel_rw_cp[c.v1].xyz
            + c.w2 * vel_rw_cp[c.v2].xyz + c.w3 * vel_rw_cp[c.v3].xyz;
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
        if (max_pen > 0.0) { atomicMax(&state_atomic_cp[ST_MAX_PEN_BITS], bitcast<i32>(max_pen)); }
        if (active_cnt > 0i) { atomicAdd(&state_atomic_cp[ST_CONTACT_CNT], active_cnt); }
    }
    storageBarrier();

    for (var ai = tid; ai < n_act; ai = ai + 512u) {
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
            if (contacts_rw_cp[ci].lambda_n <= 0.0) { continue; }
            let wk = corner_weight_sm(ci, ent & 3u);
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

// ============================================================================
// Zero-storageBarrier 512-Thread 32KB-SMEM Shell Bending (n_v <= 2048)
// ============================================================================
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

var<workgroup> sm_full_pos: array<vec4<f32>, 2048>; // 32,768 B exact (leaves 32 KB L1 on Turing!)

@group(0) @binding(0) var<uniform> u_bd_sm: SimUniforms;
@group(0) @binding(1) var<storage, read_write> pos_rw_bd_sm: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> bends_r_sm: array<BendGpu>;
@group(0) @binding(3) var<storage, read> color_order_bd_sm: array<u32>;

@compute @workgroup_size(512)
fn project_bending_pairs_smem(@builtin(local_invocation_id) lid: vec3<u32>) {
    if (u_bd_sm.bend_alpha >= 1e29) { return; }
    let tid = lid.x;
    let n_v = u_bd_sm.num_verts;
    for (var i = tid; i < n_v; i = i + 512u) {
        sm_full_pos[i] = pos_rw_bd_sm[i];
    }
    workgroupBarrier();

    let n_colors = d_arg.count;
    for (var ci = 0u; ci < n_colors; ci = ci + 1u) {
        let c_start = color_order_bd_sm[d_arg.start + ci * 2u];
        let c_count = color_order_bd_sm[d_arg.start + ci * 2u + 1u];
        for (var k = tid; k < c_count; k = k + 512u) {
            let bp = bends_r_sm[color_order_bd_sm[c_start + k]];
            let seam_e0 = bp.e0_b != bp.e0;
            let seam_e1 = bp.e1_b != bp.e1;

            let pa0_4 = sm_full_pos[bp.e0];
            let pa1_4 = sm_full_pos[bp.e1];
            let pb0_4 = select(pa0_4, sm_full_pos[bp.e0_b], seam_e0);
            let pb1_4 = select(pa1_4, sm_full_pos[bp.e1_b], seam_e1);
            let po0_4 = sm_full_pos[bp.opp0];
            let po1_4 = sm_full_pos[bp.opp1];

            let pe0 = select(pa0_4.xyz, 0.5 * (pa0_4.xyz + pb0_4.xyz), seam_e0);
            let pe1 = select(pa1_4.xyz, 0.5 * (pa1_4.xyz + pb1_4.xyz), seam_e1);
            let po0 = po0_4.xyz;
            let po1 = po1_4.xyz;

            let e = pe1 - pe0;
            let e_len_sq = dot(e, e);
            if (e_len_sq < 1e-12) { continue; }
            let e_len = sqrt(e_len_sq);
            let e_hat = e / e_len;

            let n1_raw = cross(e, po0 - pe0);
            let n2_raw = cross(po1 - pe0, e);
            let a1_sq = dot(n1_raw, n1_raw);
            let a2_sq = dot(n2_raw, n2_raw);
            if (a1_sq < 1e-14 || a2_sq < 1e-14) { continue; }
            let a1 = sqrt(a1_sq);
            let a2 = sqrt(a2_sq);
            let n1 = n1_raw / a1;
            let n2 = n2_raw / a2;

            let cos_th = clamp(dot(n1, n2), -1.0, 1.0);
            let sin_th = dot(cross(n2, n1), e_hat);
            let theta = atan2(sin_th, cos_th);
            let c = clamp(theta - bp.rest_angle, -0.6, 0.6);
            if (abs(c) < 1e-5) { continue; }

            let inv_e_sq = 1.0 / e_len_sq;
            let qo0 = n1 * (e_len / a1);
            let qo1 = n2 * (e_len / a2);

            let c01 = dot(po0 - pe1, e) * inv_e_sq;
            let c00 = dot(pe0 - po0, e) * inv_e_sq;
            let c11 = dot(po1 - pe1, e) * inv_e_sq;
            let c10 = dot(pe0 - po1, e) * inv_e_sq;

            let qe0 = qo0 * c01 + qo1 * c11;
            let qe1 = qo0 * c00 + qo1 * c10;

            let wa0 = pa0_4.w * u_bd_sm.inv_mass_scale;
            var we0 = wa0;
            if (seam_e0) {
                let wb0 = pb0_4.w * u_bd_sm.inv_mass_scale;
                let s = wa0 + wb0;
                we0 = select(0.0, (wa0 * wb0) / s, s > 0.0);
            }
            let wa1 = pa1_4.w * u_bd_sm.inv_mass_scale;
            var we1 = wa1;
            if (seam_e1) {
                let wb1 = pb1_4.w * u_bd_sm.inv_mass_scale;
                let s = wa1 + wb1;
                we1 = select(0.0, (wa1 * wb1) / s, s > 0.0);
            }
            let wo0 = po0_4.w * u_bd_sm.inv_mass_scale;
            let wo1 = po1_4.w * u_bd_sm.inv_mass_scale;

            let denom = we0 * dot(qe0, qe0) + we1 * dot(qe1, qe1) + wo0 * dot(qo0, qo0) + wo1 * dot(qo1, qo1);
            let alpha = u_bd_sm.bend_alpha / max(bp.geom_weight, 1e-6);
            if (denom + alpha < 1e-14) { continue; }
            let lam = -c / (denom + alpha);

            let dx0 = qe0 * (lam * we0);
            let dx1 = qe1 * (lam * we1);
            sm_full_pos[bp.e0] = vec4<f32>(pa0_4.xyz + dx0, pa0_4.w);
            if (seam_e0) {
                sm_full_pos[bp.e0_b] = vec4<f32>(pb0_4.xyz + dx0, pb0_4.w);
            }
            sm_full_pos[bp.e1] = vec4<f32>(pa1_4.xyz + dx1, pa1_4.w);
            if (seam_e1) {
                sm_full_pos[bp.e1_b] = vec4<f32>(pb1_4.xyz + dx1, pb1_4.w);
            }
            sm_full_pos[bp.opp0] = vec4<f32>(po0 + qo0 * (lam * wo0), po0_4.w);
            sm_full_pos[bp.opp1] = vec4<f32>(po1 + qo1 * (lam * wo1), po1_4.w);
        }
        workgroupBarrier();
    }

    for (var i = tid; i < n_v; i = i + 512u) {
        pos_rw_bd_sm[i] = sm_full_pos[i];
    }
}
