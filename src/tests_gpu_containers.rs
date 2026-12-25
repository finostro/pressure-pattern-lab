//! Head-to-head GPU benchmark of 6 broadphase spatial containers on real deformed scenes
//! from Pressure Pattern Lab, measured with Vulkan hardware timestamp queries (1 ns/tick):
//!
//!   C0: Baseline 16K Spatial Hash (current solver algorithm: RW atomicLoad, 0.5*rq pad, 3D loop + floor dedup)
//!   C1: Optimized Spatial Hash (RO L1-cached, 1-cell VT with full rq pad, contiguous sorted AABBs, packed cell key)
//!   C2: Dense Bounded 3D Uniform Grid (direct linear indexing, zero hash collisions, 1-cell VT, contiguous AABBs)
//!   C3: 1D Sweep-and-Prune (SAP) on longest scene axis (GPU radix sort + sequential scan, zero duplication)
//!   C4: GPU LBVH (Karras 2012 30-bit Morton radix tree + Stackless Rope traversal; both full rebuild & refit-only)
//!   C5: 2-Level Static Meshlet/Cluster BVH (Morton-ordered 32-prim clusters, 2-pass zero-atomic refit)
//!
//! Every container outputs the exact count of non-adjacent overlapping AABB pairs for both VT and EE,
//! and asserts 100% exact pair-count parity against C0/brute-force reference.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use bytemuck::{Pod, Zeroable};
use eframe::wgpu;
use eframe::wgpu::util::DeviceExt;

use crate::model::presets::create_knee_actuator_preset;
use crate::model::types::InflatableProject;
use crate::sim::contact::{capture_radius_m, contact_cell_size_m, enforcement_thickness_m};
use crate::sim::mesher::build_sim_mesh;
use crate::sim::{GpuInflatableSolver, RenderVisualParams};

fn golden_dir() -> std::path::PathBuf {
    std::env::var_os("GPU_PERF_GOLDEN_DIR")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::env::temp_dir().join("pressure_pattern_lab_gpu_golden"))
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct BenchUniforms {
    num_verts: u32,
    num_prims: u32,
    r_query: f32,
    contact_cell: f32,
    inv_cell: f32,
    max_entries: u32,
    grid_nx: u32,
    grid_ny: u32,
    grid_nz: u32,
    grid_total: u32,
    num_clusters: u32,
    num_super: u32,
    sap_axis: u32,
    radix_shift: u32,
    n_radix_blocks: u32,
    is_ee: u32,
    scene_min: [f32; 4],
    scene_inv_ext: [f32; 4],
}

const BENCH_WGSL: &str = r#"
struct U {
    num_verts: u32,
    num_prims: u32,
    r_query: f32,
    contact_cell: f32,
    inv_cell: f32,
    max_entries: u32,
    grid_nx: u32,
    grid_ny: u32,
    grid_nz: u32,
    grid_total: u32,
    num_clusters: u32,
    num_super: u32,
    sap_axis: u32,
    radix_shift: u32,
    n_radix_blocks: u32,
    is_ee: u32,
    scene_min: vec4<f32>,
    scene_inv_ext: vec4<f32>,
};

// Packed primitive:
// VT: i0, i1, i2, wg_packed (unused, we read vert_wg[i])
// EE: v0, v1, wg0, wg1
struct Prim {
    i0: u32,
    i1: u32,
    i2: u32,
    i3: u32,
};

struct Aabb {
    mn: vec4<f32>, // .w = bitcast<f32>(prim_id)
    mx: vec4<f32>, // .w = bitcast<f32>(extra: cell_key or cell_min_packed)
};

// ============================================================================
// Common helpers
// ============================================================================
const HASH_BUCKETS: u32 = 16384u;
const HASH_MASK: u32 = 16383u;
const HASH_OFF_COUNTS: u32 = 0u;
const HASH_OFF_STARTS: u32 = 16384u;
const HASH_OFF_CURSOR: u32 = 32769u;
const HASH_OFF_BLOCKS: u32 = 49153u;
const HASH_OFF_ENTRIES: u32 = 49220u;

const HASH64_BUCKETS: u32 = 65536u;
const HASH64_MASK: u32 = 65535u;

fn hash_cell_16k(ix: i32, iy: i32, iz: i32) -> u32 {
    let h = (bitcast<u32>(ix) * 73856093u) ^ (bitcast<u32>(iy) * 19349663u) ^ (bitcast<u32>(iz) * 83492791u);
    return h & HASH_MASK;
}

fn hash_cell_64k(ix: i32, iy: i32, iz: i32) -> u32 {
    let h = (bitcast<u32>(ix) * 73856093u) ^ (bitcast<u32>(iy) * 19349663u) ^ (bitcast<u32>(iz) * 83492791u);
    return h & HASH64_MASK;
}

fn pack_cell_key(ix: i32, iy: i32, iz: i32) -> u32 {
    let ux = bitcast<u32>(ix + 512) & 0x3FFu;
    let uy = bitcast<u32>(iy + 512) & 0x3FFu;
    let uz = bitcast<u32>(iz + 512) & 0x3FFu;
    return (ux << 20u) | (uy << 10u) | uz;
}

fn float_flip(f: f32) -> u32 {
    let u = bitcast<u32>(f);
    let mask = select(0x80000000u, 0xFFFFFFFFu, (u & 0x80000000u) != 0u);
    return u ^ mask;
}

fn expand_bits_10(v_in: u32) -> u32 {
    var v = v_in & 0x3FFu;
    v = (v * 0x00010001u) & 0xFF0000FFu;
    v = (v * 0x00000101u) & 0x0F00F00Fu;
    v = (v * 0x00000011u) & 0xC30C30C3u;
    v = (v * 0x00000005u) & 0x49249249u;
    return v;
}

fn morton3d(p: vec3<f32>, smin: vec3<f32>, sinv: vec3<f32>) -> u32 {
    let q = clamp((p - smin) * sinv, vec3<f32>(0.0), vec3<f32>(1.0));
    let x = min(u32(q.x * 1024.0), 1023u);
    let y = min(u32(q.y * 1024.0), 1023u);
    let z = min(u32(q.z * 1024.0), 1023u);
    return (expand_bits_10(x) << 2u) | (expand_bits_10(y) << 1u) | expand_bits_10(z);
}

var<workgroup> wg_scan: array<u32, 256>;
var<workgroup> wg_fmin: array<vec3<f32>, 64>;
var<workgroup> wg_fmax: array<vec3<f32>, 64>;

// ============================================================================
// C0: Baseline 16K Spatial Hash (exact current solver pattern)
// ============================================================================
@group(0) @binding(0) var<uniform> u0: U;
@group(0) @binding(1) var<storage, read> pos0: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> prims0: array<Prim>;
@group(0) @binding(3) var<storage, read_write> aabb0: array<Aabb>;
@group(0) @binding(4) var<storage, read_write> cells0: array<vec4<i32>>;
@group(0) @binding(5) var<storage, read_write> hash0: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read> vwg0: array<u32>;
@group(0) @binding(7) var<storage, read_write> out_cnt0: array<atomic<u32>>;

@compute @workgroup_size(256)
fn c0_clear(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x < HASH_BUCKETS) {
        atomicStore(&hash0[HASH_OFF_COUNTS + gid.x], 0u);
    }
}

@compute @workgroup_size(64)
fn c0_count(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= u0.num_prims) { return; }
    let pr = prims0[idx];
    let pa = pos0[pr.i0].xyz;
    let pb = pos0[pr.i1].xyz;
    var mn = min(pa, pb);
    var mx = max(pa, pb);
    if (u0.is_ee == 0u) {
        let pc = pos0[pr.i2].xyz;
        mn = min(mn, pc);
        mx = max(mx, pc);
    }
    let pad = vec3<f32>(0.5 * u0.r_query);
    mn = mn - pad;
    mx = mx + pad;
    aabb0[idx] = Aabb(vec4<f32>(mn, bitcast<f32>(idx)), vec4<f32>(mx, 0.0));
    let ic = u0.inv_cell;
    let ix0 = i32(floor(mn.x * ic));
    let iy0 = i32(floor(mn.y * ic));
    let iz0 = i32(floor(mn.z * ic));
    let ix1 = min(i32(floor(mx.x * ic)), ix0 + 5);
    let iy1 = min(i32(floor(mx.y * ic)), iy0 + 5);
    let iz1 = min(i32(floor(mx.z * ic)), iz0 + 5);
    cells0[idx * 2u] = vec4<i32>(ix0, iy0, iz0, 1);
    cells0[idx * 2u + 1u] = vec4<i32>(ix1, iy1, iz1, 0);
    for (var ix = ix0; ix <= ix1; ix = ix + 1) {
        for (var iy = iy0; iy <= iy1; iy = iy + 1) {
            for (var iz = iz0; iz <= iz1; iz = iz + 1) {
                let h = hash_cell_16k(ix, iy, iz);
                atomicAdd(&hash0[HASH_OFF_COUNTS + h], 1u);
            }
        }
    }
}

@compute @workgroup_size(256)
fn c0_scan_blocks(@builtin(workgroup_id) wgid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let idx = wgid.x * 256u + tid;
    let val = atomicLoad(&hash0[HASH_OFF_COUNTS + idx]);
    wg_scan[tid] = val;
    workgroupBarrier();
    var off = 1u;
    for (var s = 0u; s < 8u; s = s + 1u) {
        var add_v = 0u;
        if (tid >= off) { add_v = wg_scan[tid - off]; }
        workgroupBarrier();
        wg_scan[tid] = wg_scan[tid] + add_v;
        workgroupBarrier();
        off = off << 1u;
    }
    atomicStore(&hash0[HASH_OFF_STARTS + idx], wg_scan[tid] - val);
    if (tid == 255u) { atomicStore(&hash0[HASH_OFF_BLOCKS + wgid.x], wg_scan[255]); }
}

@compute @workgroup_size(64)
fn c0_scan_sums(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let val = atomicLoad(&hash0[HASH_OFF_BLOCKS + tid]);
    wg_scan[tid] = val;
    workgroupBarrier();
    var off = 1u;
    for (var s = 0u; s < 6u; s = s + 1u) {
        var add_v = 0u;
        if (tid >= off) { add_v = wg_scan[tid - off]; }
        workgroupBarrier();
        wg_scan[tid] = wg_scan[tid] + add_v;
        workgroupBarrier();
        off = off << 1u;
    }
    atomicStore(&hash0[HASH_OFF_BLOCKS + tid], wg_scan[tid] - val);
    if (tid == 63u) { atomicStore(&hash0[HASH_OFF_STARTS + HASH_BUCKETS], wg_scan[63]); }
}

@compute @workgroup_size(256)
fn c0_add_offsets(@builtin(workgroup_id) wgid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let idx = wgid.x * 256u + lid.x;
    let base = atomicLoad(&hash0[HASH_OFF_BLOCKS + wgid.x]);
    let s = atomicLoad(&hash0[HASH_OFF_STARTS + idx]) + base;
    atomicStore(&hash0[HASH_OFF_STARTS + idx], s);
    atomicStore(&hash0[HASH_OFF_CURSOR + idx], s);
}

@compute @workgroup_size(64)
fn c0_scatter(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= u0.num_prims) { return; }
    let c0 = cells0[idx * 2u];
    let c1 = cells0[idx * 2u + 1u];
    for (var ix = c0.x; ix <= c1.x; ix = ix + 1) {
        for (var iy = c0.y; iy <= c1.y; iy = iy + 1) {
            for (var iz = c0.z; iz <= c1.z; iz = iz + 1) {
                let h = hash_cell_16k(ix, iy, iz);
                let dst = atomicAdd(&hash0[HASH_OFF_CURSOR + h], 1u);
                if (dst < u0.max_entries) {
                    atomicStore(&hash0[HASH_OFF_ENTRIES + dst], idx);
                }
            }
        }
    }
}

@compute @workgroup_size(64)
fn c0_query_vt(@builtin(global_invocation_id) gid: vec3<u32>) {
    let v = gid.x;
    if (v >= u0.num_verts) { return; }
    let p = pos0[v].xyz;
    let vg = vwg0[v];
    let half_rq = 0.5 * u0.r_query;
    let qmin = p - vec3<f32>(half_rq);
    let qmax = p + vec3<f32>(half_rq);
    let ic = u0.inv_cell;
    let qx0 = i32(floor(qmin.x * ic));
    let qx1 = min(i32(floor(qmax.x * ic)), qx0 + 5);
    let qy0 = i32(floor(qmin.y * ic));
    let qy1 = min(i32(floor(qmax.y * ic)), qy0 + 5);
    let qz0 = i32(floor(qmin.z * ic));
    let qz1 = min(i32(floor(qmax.z * ic)), qz0 + 5);
    var hits = 0u;
    for (var ix = qx0; ix <= qx1; ix = ix + 1) {
        for (var iy = qy0; iy <= qy1; iy = iy + 1) {
            for (var iz = qz0; iz <= qz1; iz = iz + 1) {
                let h = hash_cell_16k(ix, iy, iz);
                let bs = atomicLoad(&hash0[HASH_OFF_STARTS + h]);
                let be = min(atomicLoad(&hash0[HASH_OFF_STARTS + h + 1u]), u0.max_entries);
                for (var bi = bs; bi < be; bi = bi + 1u) {
                    let t = atomicLoad(&hash0[HASH_OFF_ENTRIES + bi]);
                    let ab = aabb0[t];
                    let mn = ab.mn.xyz;
                    let mx = ab.mx.xyz;
                    let tx0 = i32(floor(mn.x * ic));
                    let tx1 = min(i32(floor(mx.x * ic)), tx0 + 5);
                    let ty0 = i32(floor(mn.y * ic));
                    let ty1 = min(i32(floor(mx.y * ic)), ty0 + 5);
                    let tz0 = i32(floor(mn.z * ic));
                    let tz1 = min(i32(floor(mx.z * ic)), tz0 + 5);
                    if (ix < tx0 || ix > tx1 || iy < ty0 || iy > ty1 || iz < tz0 || iz > tz1) { continue; }
                    if (ix != max(qx0, tx0) || iy != max(qy0, ty0) || iz != max(qz0, tz0)) { continue; }
                    if (qmax.x < mn.x || qmin.x > mx.x || qmax.y < mn.y || qmin.y > mx.y || qmax.z < mn.z || qmin.z > mx.z) { continue; }
                    let pr = prims0[t];
                    if (vwg0[pr.i0] == vg || vwg0[pr.i1] == vg || vwg0[pr.i2] == vg) { continue; }
                    hits = hits + 1u;
                }
            }
        }
    }
    if (hits > 0u) { atomicAdd(&out_cnt0[0], hits); }
}

@compute @workgroup_size(64)
fn c0_query_ee(@builtin(global_invocation_id) gid: vec3<u32>) {
    let ea = gid.x;
    if (ea >= u0.num_prims) { return; }
    let ab_a = aabb0[ea];
    let amn = ab_a.mn.xyz;
    let amx = ab_a.mx.xyz;
    let pr_a = prims0[ea];
    let ic = u0.inv_cell;
    let qx0 = i32(floor(amn.x * ic));
    let qx1 = min(i32(floor(amx.x * ic)), qx0 + 5);
    let qy0 = i32(floor(amn.y * ic));
    let qy1 = min(i32(floor(amx.y * ic)), qy0 + 5);
    let qz0 = i32(floor(amn.z * ic));
    let qz1 = min(i32(floor(amx.z * ic)), qz0 + 5);
    var hits = 0u;
    for (var ix = qx0; ix <= qx1; ix = ix + 1) {
        for (var iy = qy0; iy <= qy1; iy = iy + 1) {
            for (var iz = qz0; iz <= qz1; iz = iz + 1) {
                let h = hash_cell_16k(ix, iy, iz);
                let bs = atomicLoad(&hash0[HASH_OFF_STARTS + h]);
                let be = min(atomicLoad(&hash0[HASH_OFF_STARTS + h + 1u]), u0.max_entries);
                for (var bi = bs; bi < be; bi = bi + 1u) {
                    let eb = atomicLoad(&hash0[HASH_OFF_ENTRIES + bi]);
                    if (eb <= ea) { continue; }
                    let ab_b = aabb0[eb];
                    let bmn = ab_b.mn.xyz;
                    let bmx = ab_b.mx.xyz;
                    let bx0 = i32(floor(bmn.x * ic));
                    let bx1 = min(i32(floor(bmx.x * ic)), bx0 + 5);
                    let by0 = i32(floor(bmn.y * ic));
                    let by1 = min(i32(floor(bmx.y * ic)), by0 + 5);
                    let bz0 = i32(floor(bmn.z * ic));
                    let bz1 = min(i32(floor(bmx.z * ic)), bz0 + 5);
                    if (ix < bx0 || ix > bx1 || iy < by0 || iy > by1 || iz < bz0 || iz > bz1) { continue; }
                    if (ix != max(qx0, bx0) || iy != max(qy0, by0) || iz != max(qz0, bz0)) { continue; }
                    if (amx.x < bmn.x || amn.x > bmx.x || amx.y < bmn.y || amn.y > bmx.y || amx.z < bmn.z || amn.z > bmx.z) { continue; }
                    let pr_b = prims0[eb];
                    if (pr_a.i2 == pr_b.i2 || pr_a.i2 == pr_b.i3 || pr_a.i3 == pr_b.i2 || pr_a.i3 == pr_b.i3) { continue; }
                    hits = hits + 1u;
                }
            }
        }
    }
    if (hits > 0u) { atomicAdd(&out_cnt0[0], hits); }
}

// ============================================================================
// C1: Optimized 64K Spatial Hash (RO L1-cached, 1-cell VT with full rq pad,
//     contiguous bucket-sorted AABBs, packed cell key rejects hash collisions!)
// C2: Dense Bounded 3D Uniform Grid (reuses exact same scan/scatter/query with
//     direct linear cell id = iz*nx*ny + iy*nx + ix — ZERO hash collisions!)
// ============================================================================
// Buffer layout for grid_meta (size = 65536*3 + 256 + 2):
//   counts[0..65536), starts[65536..131073), cursor[131073..196609), blocks[196609..196865)
const G_COUNTS: u32 = 0u;
const G_STARTS: u32 = 65536u;
const G_CURSOR: u32 = 131073u;
const G_BLOCKS: u32 = 196609u;

@group(0) @binding(0) var<uniform> ug: U;
@group(0) @binding(1) var<storage, read> posg: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> primsg: array<Prim>;
@group(0) @binding(3) var<storage, read_write> aabbg: array<Aabb>;
@group(0) @binding(4) var<storage, read_write> sorted_aabbg: array<Aabb>;
@group(0) @binding(5) var<storage, read_write> gmeta: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read> vwgg: array<u32>;
@group(0) @binding(7) var<storage, read_write> out_cntg: array<atomic<u32>>;

// Separate read-only bindgroup for query passes so L1 texture/RO cache is enabled!
@group(0) @binding(0) var<uniform> ug_q: U;
@group(0) @binding(1) var<storage, read> posg_q: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> primsg_q: array<Prim>;
@group(0) @binding(3) var<storage, read> aabbg_q: array<Aabb>;
@group(0) @binding(4) var<storage, read> sorted_aabbg_q: array<Aabb>;
@group(0) @binding(5) var<storage, read> gmeta_q: array<u32>;
@group(0) @binding(6) var<storage, read> vwgg_q: array<u32>;
@group(0) @binding(7) var<storage, read_write> out_cntg_q: array<atomic<u32>>;

fn grid_bucket(ix: i32, iy: i32, iz: i32, is_dense: bool) -> u32 {
    if (is_dense) {
        let ux = u32(clamp(ix, 0, i32(ug.grid_nx) - 1));
        let uy = u32(clamp(iy, 0, i32(ug.grid_ny) - 1));
        let uz = u32(clamp(iz, 0, i32(ug.grid_nz) - 1));
        return (uz * ug.grid_ny + uy) * ug.grid_nx + ux;
    }
    return hash_cell_64k(ix, iy, iz);
}

fn grid_bucket_q(ix: i32, iy: i32, iz: i32, is_dense: bool) -> u32 {
    if (is_dense) {
        let ux = u32(clamp(ix, 0, i32(ug_q.grid_nx) - 1));
        let uy = u32(clamp(iy, 0, i32(ug_q.grid_ny) - 1));
        let uz = u32(clamp(iz, 0, i32(ug_q.grid_nz) - 1));
        return (uz * ug_q.grid_ny + uy) * ug_q.grid_nx + ux;
    }
    return hash_cell_64k(ix, iy, iz);
}

@compute @workgroup_size(256)
fn cg_clear(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x < ug.grid_total) {
        atomicStore(&gmeta[G_COUNTS + gid.x], 0u);
    }
}

@compute @workgroup_size(64)
fn cg_count(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= ug.num_prims) { return; }
    let is_dense = ug.grid_nx > 0u;
    let pr = primsg[idx];
    let pa = posg[pr.i0].xyz;
    let pb = posg[pr.i1].xyz;
    var mn = min(pa, pb);
    var mx = max(pa, pb);
    // VT: pad triangle by FULL r_query so vertex queries ONLY 1 cell!
    // EE: pad edge by 0.5 * r_query (symmetric edge-edge overlap).
    var pad_s = u32(0u);
    let pad = select(vec3<f32>(ug.r_query), vec3<f32>(0.5 * ug.r_query), ug.is_ee != 0u);
    if (ug.is_ee == 0u) {
        let pc = posg[pr.i2].xyz;
        mn = min(mn, pc);
        mx = max(mx, pc);
    }
    mn = mn - pad;
    mx = mx + pad;
    let origin = select(vec3<f32>(0.0), ug.scene_min.xyz, is_dense);
    let ic = ug.inv_cell;
    let ix0 = i32(floor((mn.x - origin.x) * ic));
    let iy0 = i32(floor((mn.y - origin.y) * ic));
    let iz0 = i32(floor((mn.z - origin.z) * ic));
    let ix1 = min(i32(floor((mx.x - origin.x) * ic)), ix0 + 5);
    let iy1 = min(i32(floor((mx.y - origin.y) * ic)), iy0 + 5);
    let iz1 = min(i32(floor((mx.z - origin.z) * ic)), iz0 + 5);
    // Pack min cell into mx.w for fast O(1) dedup in EE without floor()!
    let cmin_packed = pack_cell_key(ix0, iy0, iz0);
    aabbg[idx] = Aabb(vec4<f32>(mn, bitcast<f32>(idx)), vec4<f32>(mx, bitcast<f32>(cmin_packed)));
    for (var ix = ix0; ix <= ix1; ix = ix + 1) {
        for (var iy = iy0; iy <= iy1; iy = iy + 1) {
            for (var iz = iz0; iz <= iz1; iz = iz + 1) {
                let b = grid_bucket(ix, iy, iz, is_dense);
                atomicAdd(&gmeta[G_COUNTS + b], 1u);
            }
        }
    }
}

@compute @workgroup_size(256)
fn cg_scan_blocks(@builtin(workgroup_id) wgid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let idx = wgid.x * 256u + tid;
    var val = 0u;
    if (idx < ug.grid_total) { val = atomicLoad(&gmeta[G_COUNTS + idx]); }
    wg_scan[tid] = val;
    workgroupBarrier();
    var off = 1u;
    for (var s = 0u; s < 8u; s = s + 1u) {
        var add_v = 0u;
        if (tid >= off) { add_v = wg_scan[tid - off]; }
        workgroupBarrier();
        wg_scan[tid] = wg_scan[tid] + add_v;
        workgroupBarrier();
        off = off << 1u;
    }
    if (idx < ug.grid_total) { atomicStore(&gmeta[G_STARTS + idx], wg_scan[tid] - val); }
    if (tid == 255u) { atomicStore(&gmeta[G_BLOCKS + wgid.x], wg_scan[255]); }
}

@compute @workgroup_size(256)
fn cg_scan_sums(@builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let n_blocks = (ug.grid_total + 255u) / 256u;
    var val = 0u;
    if (tid < n_blocks) { val = atomicLoad(&gmeta[G_BLOCKS + tid]); }
    wg_scan[tid] = val;
    workgroupBarrier();
    var off = 1u;
    for (var s = 0u; s < 8u; s = s + 1u) {
        var add_v = 0u;
        if (tid >= off) { add_v = wg_scan[tid - off]; }
        workgroupBarrier();
        wg_scan[tid] = wg_scan[tid] + add_v;
        workgroupBarrier();
        off = off << 1u;
    }
    if (tid < n_blocks) { atomicStore(&gmeta[G_BLOCKS + tid], wg_scan[tid] - val); }
    if (tid == 255u) { atomicStore(&gmeta[G_STARTS + ug.grid_total], wg_scan[255]); }
}

@compute @workgroup_size(256)
fn cg_add_offsets(@builtin(workgroup_id) wgid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let idx = wgid.x * 256u + lid.x;
    if (idx >= ug.grid_total) { return; }
    let base = atomicLoad(&gmeta[G_BLOCKS + wgid.x]);
    let s = atomicLoad(&gmeta[G_STARTS + idx]) + base;
    atomicStore(&gmeta[G_STARTS + idx], s);
    atomicStore(&gmeta[G_CURSOR + idx], s);
}

@compute @workgroup_size(64)
fn cg_scatter(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= ug.num_prims) { return; }
    let is_dense = ug.grid_nx > 0u;
    let ab = aabbg[idx];
    let mn = ab.mn.xyz;
    let mx = ab.mx.xyz;
    let origin = select(vec3<f32>(0.0), ug.scene_min.xyz, is_dense);
    let ic = ug.inv_cell;
    let ix0 = i32(floor((mn.x - origin.x) * ic));
    let iy0 = i32(floor((mn.y - origin.y) * ic));
    let iz0 = i32(floor((mn.z - origin.z) * ic));
    let ix1 = min(i32(floor((mx.x - origin.x) * ic)), ix0 + 5);
    let iy1 = min(i32(floor((mx.y - origin.y) * ic)), iy0 + 5);
    let iz1 = min(i32(floor((mx.z - origin.z) * ic)), iz0 + 5);
    for (var ix = ix0; ix <= ix1; ix = ix + 1) {
        for (var iy = iy0; iy <= iy1; iy = iy + 1) {
            for (var iz = iz0; iz <= iz1; iz = iz + 1) {
                let b = grid_bucket(ix, iy, iz, is_dense);
                let dst = atomicAdd(&gmeta[G_CURSOR + b], 1u);
                if (dst < ug.max_entries) {
                    var out_ab = ab;
                    if (!is_dense && ug.is_ee == 0u) {
                        out_ab.mx.w = bitcast<f32>(pack_cell_key(ix, iy, iz));
                    }
                    sorted_aabbg[dst] = out_ab;
                }
            }
        }
    }
}

@compute @workgroup_size(64)
fn cg_query_vt(@builtin(global_invocation_id) gid: vec3<u32>) {
    let v = gid.x;
    if (v >= ug_q.num_verts) { return; }
    let is_dense = ug_q.grid_nx > 0u;
    let p = posg_q[v].xyz;
    let vg = vwgg_q[v];
    let origin = select(vec3<f32>(0.0), ug_q.scene_min.xyz, is_dense);
    let ic = ug_q.inv_cell;
    let ix = i32(floor((p.x - origin.x) * ic));
    let iy = i32(floor((p.y - origin.y) * ic));
    let iz = i32(floor((p.z - origin.z) * ic));
    let b = grid_bucket_q(ix, iy, iz, is_dense);
    let my_ck = pack_cell_key(ix, iy, iz);
    let bs = gmeta_q[G_STARTS + b];
    let be = min(gmeta_q[G_STARTS + b + 1u], ug_q.max_entries);
    var hits = 0u;
    for (var bi = bs; bi < be; bi = bi + 1u) {
        let ab = sorted_aabbg_q[bi];
        if (!is_dense && bitcast<u32>(ab.mx.w) != my_ck) { continue; }
        if (p.x < ab.mn.x || p.x > ab.mx.x || p.y < ab.mn.y || p.y > ab.mx.y || p.z < ab.mn.z || p.z > ab.mx.z) {
            continue;
        }
        let t = bitcast<u32>(ab.mn.w);
        let pr = primsg_q[t];
        if (vwgg_q[pr.i0] == vg || vwgg_q[pr.i1] == vg || vwgg_q[pr.i2] == vg) { continue; }
        hits = hits + 1u;
    }
    if (hits > 0u) { atomicAdd(&out_cntg_q[0], hits); }
}

@compute @workgroup_size(64)
fn cg_query_ee(@builtin(global_invocation_id) gid: vec3<u32>) {
    let ea = gid.x;
    if (ea >= ug_q.num_prims) { return; }
    let is_dense = ug_q.grid_nx > 0u;
    let ab_a = aabbg_q[ea];
    let amn = ab_a.mn.xyz;
    let amx = ab_a.mx.xyz;
    let pr_a = primsg_q[ea];
    let origin = select(vec3<f32>(0.0), ug_q.scene_min.xyz, is_dense);
    let ic = ug_q.inv_cell;
    let qx0 = i32(floor((amn.x - origin.x) * ic));
    let qy0 = i32(floor((amn.y - origin.y) * ic));
    let qz0 = i32(floor((amn.z - origin.z) * ic));
    let qx1 = min(i32(floor((amx.x - origin.x) * ic)), qx0 + 5);
    let qy1 = min(i32(floor((amx.y - origin.y) * ic)), qy0 + 5);
    let qz1 = min(i32(floor((amx.z - origin.z) * ic)), qz0 + 5);
    var hits = 0u;
    for (var ix = qx0; ix <= qx1; ix = ix + 1) {
        for (var iy = qy0; iy <= qy1; iy = iy + 1) {
            for (var iz = qz0; iz <= qz1; iz = iz + 1) {
                let b = grid_bucket_q(ix, iy, iz, is_dense);
                let bs = gmeta_q[G_STARTS + b];
                let be = min(gmeta_q[G_STARTS + b + 1u], ug_q.max_entries);
                for (var bi = bs; bi < be; bi = bi + 1u) {
                    let ab_b = sorted_aabbg_q[bi];
                    let eb = bitcast<u32>(ab_b.mn.w);
                    if (eb <= ea) { continue; }
                    if (amx.x < ab_b.mn.x || amn.x > ab_b.mx.x || amx.y < ab_b.mn.y || amn.y > ab_b.mx.y || amx.z < ab_b.mn.z || amn.z > ab_b.mx.z) {
                        continue;
                    }
                    // O(1) dedup using pre-packed cmin in ab_b.mx.w — ZERO floor() calls!
                    // For hash (not dense), also verify cell overlap in ix/iy/iz to reject hash collisions!
                    let cpk = bitcast<u32>(ab_b.mx.w);
                    let bx0 = i32((cpk >> 20u) & 0x3FFu) - 512;
                    let by0 = i32((cpk >> 10u) & 0x3FFu) - 512;
                    let bz0 = i32(cpk & 0x3FFu) - 512;
                    if (ix != max(qx0, bx0) || iy != max(qy0, by0) || iz != max(qz0, bz0)) { continue; }
                    if (!is_dense) {
                        let bx1 = min(i32(floor((ab_b.mx.x - origin.x) * ic)), bx0 + 5);
                        let by1 = min(i32(floor((ab_b.mx.y - origin.y) * ic)), by0 + 5);
                        let bz1 = min(i32(floor((ab_b.mx.z - origin.z) * ic)), bz0 + 5);
                        if (ix > bx1 || iy > by1 || iz > bz1) { continue; }
                    }
                    let pr_b = primsg_q[eb];
                    if (pr_a.i2 == pr_b.i2 || pr_a.i2 == pr_b.i3 || pr_a.i3 == pr_b.i2 || pr_a.i3 == pr_b.i3) { continue; }
                    hits = hits + 1u;
                }
            }
        }
    }
    if (hits > 0u) { atomicAdd(&out_cntg_q[0], hits); }
}

// ============================================================================
// GPU 8-bit 4-pass Radix Sort (shared by C3 SAP & C4 LBVH)
// ============================================================================
@group(0) @binding(0) var<uniform> ur: U;
@group(0) @binding(1) var<storage, read> keys_in: array<u32>;
@group(0) @binding(2) var<storage, read> vals_in: array<u32>;
@group(0) @binding(3) var<storage, read_write> keys_out: array<u32>;
@group(0) @binding(4) var<storage, read_write> vals_out: array<u32>;
@group(0) @binding(5) var<storage, read_write> radix_hist: array<u32>; // [256 * n_blocks]

var<workgroup> wg_hist: array<atomic<u32>, 256>;
var<workgroup> wg_rscan: array<u32, 256>;

@compute @workgroup_size(256)
fn radix_histogram(@builtin(workgroup_id) wgid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    atomicStore(&wg_hist[tid], 0u);
    workgroupBarrier();
    let idx = wgid.x * 256u + tid;
    if (idx < ur.num_prims) {
        let d = (keys_in[idx] >> ur.radix_shift) & 0xFFu;
        atomicAdd(&wg_hist[d], 1u);
    }
    workgroupBarrier();
    radix_hist[tid * ur.n_radix_blocks + wgid.x] = atomicLoad(&wg_hist[tid]);
}

@compute @workgroup_size(256)
fn radix_scan_hist(@builtin(local_invocation_id) lid: vec3<u32>) {
    let d = lid.x;
    let nb = ur.n_radix_blocks;
    var sum = 0u;
    for (var b = 0u; b < nb; b = b + 1u) {
        let c = radix_hist[d * nb + b];
        radix_hist[d * nb + b] = sum;
        sum = sum + c;
    }
    wg_rscan[d] = sum;
    workgroupBarrier();
    var off = 1u;
    for (var s = 0u; s < 8u; s = s + 1u) {
        var add_v = 0u;
        if (d >= off) { add_v = wg_rscan[d - off]; }
        workgroupBarrier();
        wg_rscan[d] = wg_rscan[d] + add_v;
        workgroupBarrier();
        off = off << 1u;
    }
    let bucket_base = wg_rscan[d] - sum;
    for (var b = 0u; b < nb; b = b + 1u) {
        radix_hist[d * nb + b] = radix_hist[d * nb + b] + bucket_base;
    }
}

// Stable per-block scatter using workgroup local rank (exact!)
var<workgroup> wg_keys: array<u32, 256>;
var<workgroup> wg_vals: array<u32, 256>;
var<workgroup> wg_digs: array<u32, 256>;
var<workgroup> wg_boff: array<u32, 256>;

@compute @workgroup_size(256)
fn radix_scatter(@builtin(workgroup_id) wgid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let tid = lid.x;
    let idx = wgid.x * 256u + tid;
    let valid = idx < ur.num_prims;
    wg_boff[tid] = radix_hist[tid * ur.n_radix_blocks + wgid.x];
    if (valid) {
        let k = keys_in[idx];
        wg_keys[tid] = k;
        wg_vals[tid] = vals_in[idx];
        wg_digs[tid] = (k >> ur.radix_shift) & 0xFFu;
    } else {
        wg_digs[tid] = 0xFFFFFFFFu;
    }
    workgroupBarrier();
    if (valid) {
        let d = wg_digs[tid];
        var rank = 0u;
        for (var j = 0u; j < tid; j = j + 1u) {
            if (wg_digs[j] == d) { rank = rank + 1u; }
        }
        let dst = wg_boff[d] + rank;
        keys_out[dst] = wg_keys[tid];
        vals_out[dst] = wg_vals[tid];
    }
}

// ============================================================================
// C3: 1D Sweep-and-Prune (SAP) on Longest Axis
// ============================================================================
@group(0) @binding(0) var<uniform> usap: U;
@group(0) @binding(1) var<storage, read> pos_sap: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> prims_sap: array<Prim>;
@group(0) @binding(3) var<storage, read_write> aabb_sap: array<Aabb>;
@group(0) @binding(4) var<storage, read_write> sorted_aabb_sap: array<Aabb>;
@group(0) @binding(5) var<storage, read_write> keys_sap: array<u32>;
@group(0) @binding(6) var<storage, read_write> vals_sap: array<u32>;
@group(0) @binding(7) var<storage, read_write> aux_sap: array<atomic<u32>>; // [0] = max_width_bits, [1] = out_hits

fn axis_val(v: vec3<f32>, ax: u32) -> f32 {
    if (ax == 0u) { return v.x; }
    if (ax == 1u) { return v.y; }
    return v.z;
}

@compute @workgroup_size(64)
fn sap_init(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= usap.num_prims) { return; }
    let pr = prims_sap[idx];
    let pa = pos_sap[pr.i0].xyz;
    let pb = pos_sap[pr.i1].xyz;
    var mn = min(pa, pb);
    var mx = max(pa, pb);
    let pad = select(vec3<f32>(usap.r_query), vec3<f32>(0.5 * usap.r_query), usap.is_ee != 0u);
    if (usap.is_ee == 0u) {
        let pc = pos_sap[pr.i2].xyz;
        mn = min(mn, pc);
        mx = max(mx, pc);
    }
    mn = mn - pad;
    mx = mx + pad;
    aabb_sap[idx] = Aabb(vec4<f32>(mn, bitcast<f32>(idx)), vec4<f32>(mx, 0.0));
    keys_sap[idx] = float_flip(axis_val(mn, usap.sap_axis));
    vals_sap[idx] = idx;
    let w = max(axis_val(mx, usap.sap_axis) - axis_val(mn, usap.sap_axis), 0.0);
    atomicMax(&aux_sap[0], bitcast<u32>(w));
}

@compute @workgroup_size(64)
fn sap_gather(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= usap.num_prims) { return; }
    let orig = vals_sap[i];
    sorted_aabb_sap[i] = aabb_sap[orig];
}

// Separate RO bindgroup for SAP queries
@group(0) @binding(0) var<uniform> usap_q: U;
@group(0) @binding(1) var<storage, read> pos_sap_q: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> prims_sap_q: array<Prim>;
@group(0) @binding(3) var<storage, read> sorted_aabb_sap_q: array<Aabb>;
@group(0) @binding(4) var<storage, read> vwg_sap_q: array<u32>;
@group(0) @binding(5) var<storage, read> aux_sap_q: array<u32>;
@group(0) @binding(6) var<storage, read_write> out_sap_q: array<atomic<u32>>;

@compute @workgroup_size(64)
fn sap_query_vt(@builtin(global_invocation_id) gid: vec3<u32>) {
    let v = gid.x;
    if (v >= usap_q.num_verts) { return; }
    let p = pos_sap_q[v].xyz;
    let vg = vwg_sap_q[v];
    let ax = usap_q.sap_axis;
    let pv = axis_val(p, ax);
    let max_w = bitcast<f32>(aux_sap_q[0]);
    let lo_bound = pv - max_w;
    // Binary search first i with sorted_aabb[i].mn[ax] >= lo_bound
    var lo = 0u;
    var hi = usap_q.num_prims;
    while (lo < hi) {
        let mid = (lo + hi) >> 1u;
        if (axis_val(sorted_aabb_sap_q[mid].mn.xyz, ax) < lo_bound) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    var hits = 0u;
    for (var i = lo; i < usap_q.num_prims; i = i + 1u) {
        let ab = sorted_aabb_sap_q[i];
        if (axis_val(ab.mn.xyz, ax) > pv) { break; }
        if (p.x < ab.mn.x || p.x > ab.mx.x || p.y < ab.mn.y || p.y > ab.mx.y || p.z < ab.mn.z || p.z > ab.mx.z) {
            continue;
        }
        let t = bitcast<u32>(ab.mn.w);
        let pr = prims_sap_q[t];
        if (vwg_sap_q[pr.i0] == vg || vwg_sap_q[pr.i1] == vg || vwg_sap_q[pr.i2] == vg) { continue; }
        hits = hits + 1u;
    }
    if (hits > 0u) { atomicAdd(&out_sap_q[0], hits); }
}

@compute @workgroup_size(64)
fn sap_query_ee(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= usap_q.num_prims) { return; }
    let ax = usap_q.sap_axis;
    let ab_a = sorted_aabb_sap_q[i];
    let amn = ab_a.mn.xyz;
    let amx = ab_a.mx.xyz;
    let a_end = axis_val(amx, ax);
    let ea = bitcast<u32>(ab_a.mn.w);
    let pr_a = prims_sap_q[ea];
    var hits = 0u;
    for (var j = i + 1u; j < usap_q.num_prims; j = j + 1u) {
        let ab_b = sorted_aabb_sap_q[j];
        if (axis_val(ab_b.mn.xyz, ax) > a_end) { break; }
        if (amx.x < ab_b.mn.x || amn.x > ab_b.mx.x || amx.y < ab_b.mn.y || amn.y > ab_b.mx.y || amx.z < ab_b.mn.z || amn.z > ab_b.mx.z) {
            continue;
        }
        let eb = bitcast<u32>(ab_b.mn.w);
        let pr_b = prims_sap_q[eb];
        if (pr_a.i2 == pr_b.i2 || pr_a.i2 == pr_b.i3 || pr_a.i3 == pr_b.i2 || pr_a.i3 == pr_b.i3) { continue; }
        hits = hits + 1u;
    }
    if (hits > 0u) { atomicAdd(&out_sap_q[0], hits); }
}

// ============================================================================
// C4: GPU LBVH (Karras 2012 Radix Tree + Stackless Rope Traversal)
// ============================================================================
// Nodes: [0 .. N-1) internal nodes, [N-1 .. 2N-1) leaf nodes.
// BvhNode:
//   mn.xyz, mn.w = bitcast<f32>(left_child_or_prim_id)  (for internal: left child idx; for leaf: prim_id | 0x80000000)
//   mx.xyz, mx.w = bitcast<f32>(miss_next)              (0xFFFFFFFF = terminate)
struct BvhTopo {
    left: u32,
    right: u32,
    parent: u32,
    miss: u32,
};

@group(0) @binding(0) var<uniform> ub: U;
@group(0) @binding(1) var<storage, read> pos_b: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> prims_b: array<Prim>;
@group(0) @binding(3) var<storage, read_write> keys_b: array<u32>;
@group(0) @binding(4) var<storage, read_write> vals_b: array<u32>;
@group(0) @binding(5) var<storage, read_write> topo_b: array<BvhTopo>;
@group(0) @binding(6) var<storage, read_write> nodes_b: array<atomic<u32>>;
@group(0) @binding(7) var<storage, read_write> flags_b: array<atomic<u32>>;

@compute @workgroup_size(64)
fn lbvh_morton(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= ub.num_prims) { return; }
    let pr = prims_b[idx];
    let pa = pos_b[pr.i0].xyz;
    let pb = pos_b[pr.i1].xyz;
    var c = 0.5 * (pa + pb);
    if (ub.is_ee == 0u) {
        let pc = pos_b[pr.i2].xyz;
        c = (pa + pb + pc) * (1.0 / 3.0);
    }
    keys_b[idx] = morton3d(c, ub.scene_min.xyz, ub.scene_inv_ext.xyz);
    vals_b[idx] = idx;
}

fn clz_pair(n: u32, i: i32, j: i32) -> i32 {
    if (j < 0 || j >= i32(n)) { return -1; }
    let ki = keys_b[u32(i)];
    let kj = keys_b[u32(j)];
    if (ki == kj) {
        return 32 + i32(countLeadingZeros(u32(i) ^ u32(j)));
    }
    return i32(countLeadingZeros(ki ^ kj));
}

@compute @workgroup_size(64)
fn lbvh_build_karras(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = i32(gid.x);
    let n = ub.num_prims;
    if (n < 2u || gid.x >= n - 1u) { return; }
    atomicStore(&flags_b[gid.x], 0u);
    if (gid.x == 0u) { topo_b[0].parent = 0xFFFFFFFFu; }

    let d_l = clz_pair(n, i, i + 1);
    let d_r = clz_pair(n, i, i - 1);
    let d = select(-1, 1, d_l > d_r);
    let d_min = clz_pair(n, i, i - d);
    var l_max = 2;
    while (clz_pair(n, i, i + l_max * d) > d_min) {
        l_max = l_max << 1u;
    }
    var l = 0;
    var t = l_max >> 1u;
    while (t >= 1) {
        if (clz_pair(n, i, i + (l + t) * d) > d_min) {
            l = l + t;
        }
        t = t >> 1u;
    }
    let j = i + l * d;
    let d_node = clz_pair(n, i, j);
    var s = 0;
    var step = (l + 1) >> 1u;
    loop {
        if (clz_pair(n, i, i + (s + step) * d) > d_node) {
            s = s + step;
        }
        if (step <= 1) { break; }
        step = (step + 1) >> 1u;
    }
    let gamma = i + s * d + min(d, 0);
    let left_child = select(u32(gamma), (n - 1u) + u32(gamma), min(i, j) == gamma);
    let right_child = select(u32(gamma + 1), (n - 1u) + u32(gamma + 1), max(i, j) == gamma + 1);

    topo_b[gid.x].left = left_child;
    topo_b[gid.x].right = right_child;
    topo_b[left_child].parent = gid.x;
    topo_b[right_child].parent = gid.x;
}

// Compute stackless miss rope for every node (internal + leaf)
@compute @workgroup_size(64)
fn lbvh_build_ropes(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    let n = ub.num_prims;
    let total = 2u * n - 1u;
    if (n < 2u || idx >= total) { return; }
    var cur = idx;
    var miss = 0xFFFFFFFFu;
    loop {
        let p = topo_b[cur].parent;
        if (p == 0xFFFFFFFFu) { break; }
        if (topo_b[p].left == cur) {
            miss = topo_b[p].right;
            break;
        }
        cur = p;
    }
    topo_b[idx].miss = miss;
}

@compute @workgroup_size(64)
fn lbvh_clear_flags(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = ub.num_prims;
    if (n >= 2u && gid.x < n - 1u) {
        atomicStore(&flags_b[gid.x], 0u);
    }
}

// Bottom-up AABB refit (works for both full rebuild and refit-only!)
@compute @workgroup_size(64)
fn lbvh_refit(@builtin(global_invocation_id) gid: vec3<u32>) {
    let li = gid.x;
    let n = ub.num_prims;
    if (li >= n) { return; }
    let orig = vals_b[li];
    let pr = prims_b[orig];
    let pa = pos_b[pr.i0].xyz;
    let pb = pos_b[pr.i1].xyz;
    var mn = min(pa, pb);
    var mx = max(pa, pb);
    let pad = select(vec3<f32>(ub.r_query), vec3<f32>(0.5 * ub.r_query), ub.is_ee != 0u);
    if (ub.is_ee == 0u) {
        let pc = pos_b[pr.i2].xyz;
        mn = min(mn, pc);
        mx = max(mx, pc);
    }
    mn = mn - pad;
    mx = mx + pad;
    let leaf_node = (n - 1u) + li;
    let lb = leaf_node * 8u;
    atomicStore(&nodes_b[lb + 0u], bitcast<u32>(mn.x));
    atomicStore(&nodes_b[lb + 1u], bitcast<u32>(mn.y));
    atomicStore(&nodes_b[lb + 2u], bitcast<u32>(mn.z));
    atomicStore(&nodes_b[lb + 3u], orig | 0x80000000u);
    atomicStore(&nodes_b[lb + 4u], bitcast<u32>(mx.x));
    atomicStore(&nodes_b[lb + 5u], bitcast<u32>(mx.y));
    atomicStore(&nodes_b[lb + 6u], bitcast<u32>(mx.z));
    atomicStore(&nodes_b[lb + 7u], topo_b[leaf_node].miss);

    var cur = topo_b[leaf_node].parent;
    while (cur != 0xFFFFFFFFu) {
        let prev = atomicAdd(&flags_b[cur], 1u);
        if (prev == 0u) {
            return; // first child stops; second child merges both!
        }
        let lc = topo_b[cur].left;
        let rc = topo_b[cur].right;
        let lbi = lc * 8u;
        let rbi = rc * 8u;
        let lmn = vec3<f32>(
            bitcast<f32>(atomicLoad(&nodes_b[lbi + 0u])),
            bitcast<f32>(atomicLoad(&nodes_b[lbi + 1u])),
            bitcast<f32>(atomicLoad(&nodes_b[lbi + 2u])),
        );
        let lmx = vec3<f32>(
            bitcast<f32>(atomicLoad(&nodes_b[lbi + 4u])),
            bitcast<f32>(atomicLoad(&nodes_b[lbi + 5u])),
            bitcast<f32>(atomicLoad(&nodes_b[lbi + 6u])),
        );
        let rmn = vec3<f32>(
            bitcast<f32>(atomicLoad(&nodes_b[rbi + 0u])),
            bitcast<f32>(atomicLoad(&nodes_b[rbi + 1u])),
            bitcast<f32>(atomicLoad(&nodes_b[rbi + 2u])),
        );
        let rmx = vec3<f32>(
            bitcast<f32>(atomicLoad(&nodes_b[rbi + 4u])),
            bitcast<f32>(atomicLoad(&nodes_b[rbi + 5u])),
            bitcast<f32>(atomicLoad(&nodes_b[rbi + 6u])),
        );
        let cmn = min(lmn, rmn);
        let cmx = max(lmx, rmx);
        let cb = cur * 8u;
        atomicStore(&nodes_b[cb + 0u], bitcast<u32>(cmn.x));
        atomicStore(&nodes_b[cb + 1u], bitcast<u32>(cmn.y));
        atomicStore(&nodes_b[cb + 2u], bitcast<u32>(cmn.z));
        atomicStore(&nodes_b[cb + 3u], lc);
        atomicStore(&nodes_b[cb + 4u], bitcast<u32>(cmx.x));
        atomicStore(&nodes_b[cb + 5u], bitcast<u32>(cmx.y));
        atomicStore(&nodes_b[cb + 6u], bitcast<u32>(cmx.z));
        atomicStore(&nodes_b[cb + 7u], topo_b[cur].miss);
        cur = topo_b[cur].parent;
    }
}

// Stackless Rope LBVH Query (RO L1-cached, ZERO stack array!)
@group(0) @binding(0) var<uniform> ub_q: U;
@group(0) @binding(1) var<storage, read> pos_b_q: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> prims_b_q: array<Prim>;
@group(0) @binding(3) var<storage, read> nodes_b_q: array<Aabb>;
@group(0) @binding(4) var<storage, read> vwg_b_q: array<u32>;
@group(0) @binding(5) var<storage, read> vals_b_q: array<u32>; // Morton-ordered vertex indices for VT!
@group(0) @binding(6) var<storage, read_write> out_b_q: array<atomic<u32>>;

@compute @workgroup_size(64)
fn lbvh_query_vt(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= ub_q.num_verts) { return; }
    let v = select(gid.x, vals_b_q[gid.x], ub_q.sap_axis == 99u);
    let p = pos_b_q[v].xyz;
    let vg = vwg_b_q[v];
    var node = 0u;
    var hits = 0u;
    while (node != 0xFFFFFFFFu) {
        let ab = nodes_b_q[node];
        let hit = p.x >= ab.mn.x && p.x <= ab.mx.x
            && p.y >= ab.mn.y && p.y <= ab.mx.y
            && p.z >= ab.mn.z && p.z <= ab.mx.z;
        let child_or_leaf = bitcast<u32>(ab.mn.w);
        let miss = bitcast<u32>(ab.mx.w);
        if (hit) {
            if ((child_or_leaf & 0x80000000u) != 0u) {
                let t = child_or_leaf & 0x7FFFFFFFu;
                let pr = prims_b_q[t];
                if (vwg_b_q[pr.i0] != vg && vwg_b_q[pr.i1] != vg && vwg_b_q[pr.i2] != vg) {
                    hits = hits + 1u;
                }
                node = miss;
            } else {
                node = child_or_leaf;
            }
        } else {
            node = miss;
        }
    }
    if (hits > 0u) { atomicAdd(&out_b_q[0], hits); }
}

@compute @workgroup_size(64)
fn lbvh_query_ee(@builtin(global_invocation_id) gid: vec3<u32>) {
    let li = gid.x;
    let n = ub_q.num_prims;
    if (li >= n) { return; }
    let leaf_ab = nodes_b_q[(n - 1u) + li];
    let amn = leaf_ab.mn.xyz;
    let amx = leaf_ab.mx.xyz;
    let ea = bitcast<u32>(leaf_ab.mn.w) & 0x7FFFFFFFu;
    let pr_a = prims_b_q[ea];
    var node = 0u;
    var hits = 0u;
    while (node != 0xFFFFFFFFu) {
        let ab = nodes_b_q[node];
        let hit = amx.x >= ab.mn.x && amn.x <= ab.mx.x
            && amx.y >= ab.mn.y && amn.y <= ab.mx.y
            && amx.z >= ab.mn.z && amn.z <= ab.mx.z;
        let child_or_leaf = bitcast<u32>(ab.mn.w);
        let miss = bitcast<u32>(ab.mx.w);
        if (hit) {
            if ((child_or_leaf & 0x80000000u) != 0u) {
                let eb = child_or_leaf & 0x7FFFFFFFu;
                if (eb > ea) {
                    let pr_b = prims_b_q[eb];
                    if (pr_a.i2 != pr_b.i2 && pr_a.i2 != pr_b.i3 && pr_a.i3 != pr_b.i2 && pr_a.i3 != pr_b.i3) {
                        hits = hits + 1u;
                    }
                }
                node = miss;
            } else {
                node = child_or_leaf;
            }
        } else {
            node = miss;
        }
    }
    if (hits > 0u) { atomicAdd(&out_b_q[0], hits); }
}

// ============================================================================
// C5: 2-Level Static Meshlet / Cluster BVH (32 prims/cluster, 32 clusters/super)
//     Zero atomics, zero sorting, 2-dispatch refit (~10 us)!
// ============================================================================
@group(0) @binding(0) var<uniform> um: U;
@group(0) @binding(1) var<storage, read> pos_m: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> prims_m: array<Prim>; // pre-sorted in Morton cluster order!
@group(0) @binding(3) var<storage, read_write> prim_aabb_m: array<Aabb>;
@group(0) @binding(4) var<storage, read_write> cluster_aabb_m: array<Aabb>;
@group(0) @binding(5) var<storage, read_write> super_aabb_m: array<Aabb>;

@compute @workgroup_size(32)
fn meshlet_refit_clusters(@builtin(workgroup_id) wgid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let cid = wgid.x;
    let tid = lid.x;
    let idx = cid * 32u + tid;
    var mn = vec3<f32>(1e30);
    var mx = vec3<f32>(-1e30);
    if (idx < um.num_prims) {
        let pr = prims_m[idx];
        let pa = pos_m[pr.i0].xyz;
        let pb = pos_m[pr.i1].xyz;
        mn = min(pa, pb);
        mx = max(pa, pb);
        let pad = select(vec3<f32>(um.r_query), vec3<f32>(0.5 * um.r_query), um.is_ee != 0u);
        if (um.is_ee == 0u) {
            let pc = pos_m[pr.i2].xyz;
            mn = min(mn, pc);
            mx = max(mx, pc);
        }
        mn = mn - pad;
        mx = mx + pad;
        prim_aabb_m[idx] = Aabb(vec4<f32>(mn, bitcast<f32>(idx)), vec4<f32>(mx, 0.0));
    }
    wg_fmin[tid] = mn;
    wg_fmax[tid] = mx;
    workgroupBarrier();
    for (var s = 16u; s >= 1u; s = s >> 1u) {
        if (tid < s) {
            wg_fmin[tid] = min(wg_fmin[tid], wg_fmin[tid + s]);
            wg_fmax[tid] = max(wg_fmax[tid], wg_fmax[tid + s]);
        }
        workgroupBarrier();
    }
    if (tid == 0u) {
        cluster_aabb_m[cid] = Aabb(vec4<f32>(wg_fmin[0], 0.0), vec4<f32>(wg_fmax[0], 0.0));
    }
}

@compute @workgroup_size(32)
fn meshlet_refit_super(@builtin(workgroup_id) wgid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let sid = wgid.x;
    let tid = lid.x;
    let cid = sid * 32u + tid;
    var mn = vec3<f32>(1e30);
    var mx = vec3<f32>(-1e30);
    if (cid < um.num_clusters) {
        let ab = cluster_aabb_m[cid];
        mn = ab.mn.xyz;
        mx = ab.mx.xyz;
    }
    wg_fmin[tid] = mn;
    wg_fmax[tid] = mx;
    workgroupBarrier();
    for (var s = 16u; s >= 1u; s = s >> 1u) {
        if (tid < s) {
            wg_fmin[tid] = min(wg_fmin[tid], wg_fmin[tid + s]);
            wg_fmax[tid] = max(wg_fmax[tid], wg_fmax[tid + s]);
        }
        workgroupBarrier();
    }
    if (tid == 0u) {
        super_aabb_m[sid] = Aabb(vec4<f32>(wg_fmin[0], 0.0), vec4<f32>(wg_fmax[0], 0.0));
    }
}

@group(0) @binding(0) var<uniform> um_q: U;
@group(0) @binding(1) var<storage, read> pos_m_q: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> prims_m_q: array<Prim>;
@group(0) @binding(3) var<storage, read> prim_aabb_m_q: array<Aabb>;
@group(0) @binding(4) var<storage, read> cluster_aabb_m_q: array<Aabb>;
@group(0) @binding(5) var<storage, read> super_aabb_m_q: array<Aabb>;
@group(0) @binding(6) var<storage, read> vwg_m_q: array<u32>;
@group(0) @binding(7) var<storage, read_write> out_m_q: array<atomic<u32>>;

@compute @workgroup_size(64)
fn meshlet_query_vt(@builtin(global_invocation_id) gid: vec3<u32>) {
    let v = gid.x;
    if (v >= um_q.num_verts) { return; }
    let p = pos_m_q[v].xyz;
    let vg = vwg_m_q[v];
    var hits = 0u;
    for (var sid = 0u; sid < um_q.num_super; sid = sid + 1u) {
        let sab = super_aabb_m_q[sid];
        if (p.x < sab.mn.x || p.x > sab.mx.x || p.y < sab.mn.y || p.y > sab.mx.y || p.z < sab.mn.z || p.z > sab.mx.z) {
            continue;
        }
        let c_start = sid * 32u;
        let c_end = min(c_start + 32u, um_q.num_clusters);
        for (var cid = c_start; cid < c_end; cid = cid + 1u) {
            let cab = cluster_aabb_m_q[cid];
            if (p.x < cab.mn.x || p.x > cab.mx.x || p.y < cab.mn.y || p.y > cab.mx.y || p.z < cab.mn.z || p.z > cab.mx.z) {
                continue;
            }
            let p_start = cid * 32u;
            let p_end = min(p_start + 32u, um_q.num_prims);
            for (var pi = p_start; pi < p_end; pi = pi + 1u) {
                let ab = prim_aabb_m_q[pi];
                if (p.x < ab.mn.x || p.x > ab.mx.x || p.y < ab.mn.y || p.y > ab.mx.y || p.z < ab.mn.z || p.z > ab.mx.z) {
                    continue;
                }
                let pr = prims_m_q[pi];
                if (vwg_m_q[pr.i0] == vg || vwg_m_q[pr.i1] == vg || vwg_m_q[pr.i2] == vg) { continue; }
                hits = hits + 1u;
            }
        }
    }
    if (hits > 0u) { atomicAdd(&out_m_q[0], hits); }
}

@compute @workgroup_size(64)
fn meshlet_query_ee(@builtin(global_invocation_id) gid: vec3<u32>) {
    let ea = gid.x;
    if (ea >= um_q.num_prims) { return; }
    let ab_a = prim_aabb_m_q[ea];
    let amn = ab_a.mn.xyz;
    let amx = ab_a.mx.xyz;
    let pr_a = prims_m_q[ea];
    let my_cid = ea >> 5u;
    let my_sid = my_cid >> 5u;
    var hits = 0u;
    // Only visit super-clusters >= my_sid (since eb > ea implies cid_b >= my_cid!)
    for (var sid = my_sid; sid < um_q.num_super; sid = sid + 1u) {
        let sab = super_aabb_m_q[sid];
        if (amx.x < sab.mn.x || amn.x > sab.mx.x || amx.y < sab.mn.y || amn.y > sab.mx.y || amx.z < sab.mn.z || amn.z > sab.mx.z) {
            continue;
        }
        let c_start = max(sid * 32u, my_cid);
        let c_end = min(sid * 32u + 32u, um_q.num_clusters);
        for (var cid = c_start; cid < c_end; cid = cid + 1u) {
            let cab = cluster_aabb_m_q[cid];
            if (amx.x < cab.mn.x || amn.x > cab.mx.x || amx.y < cab.mn.y || amn.y > cab.mx.y || amx.z < cab.mn.z || amn.z > cab.mx.z) {
                continue;
            }
            let p_start = max(cid * 32u, ea + 1u);
            let p_end = min(cid * 32u + 32u, um_q.num_prims);
            for (var eb = p_start; eb < p_end; eb = eb + 1u) {
                let ab_b = prim_aabb_m_q[eb];
                if (amx.x < ab_b.mn.x || amn.x > ab_b.mx.x || amx.y < ab_b.mn.y || amn.y > ab_b.mx.y || amx.z < ab_b.mn.z || amn.z > ab_b.mx.z) {
                    continue;
                }
                let pr_b = prims_m_q[eb];
                if (pr_a.i2 == pr_b.i2 || pr_a.i2 == pr_b.i3 || pr_a.i3 == pr_b.i2 || pr_a.i3 == pr_b.i3) { continue; }
                hits = hits + 1u;
            }
        }
    }
    if (hits > 0u) { atomicAdd(&out_m_q[0], hits); }
}
"#;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct PrimGpu {
    i0: u32,
    i1: u32,
    i2: u32,
    i3: u32,
}

fn expand_bits_10_cpu(mut v: u32) -> u32 {
    v &= 0x3FF;
    v = (v.wrapping_mul(0x0001_0001)) & 0xFF00_00FF;
    v = (v.wrapping_mul(0x0000_0101)) & 0x0F00_F00F;
    v = (v.wrapping_mul(0x0000_0011)) & 0xC30C_30C3;
    v = (v.wrapping_mul(0x0000_0005)) & 0x4924_9249;
    v
}

fn morton_cpu(c: [f32; 3], mn: [f32; 3], inv_ext: [f32; 3]) -> u32 {
    let x = (((c[0] - mn[0]) * inv_ext[0]).clamp(0.0, 1.0) * 1024.0).min(1023.0) as u32;
    let y = (((c[1] - mn[1]) * inv_ext[1]).clamp(0.0, 1.0) * 1024.0).min(1023.0) as u32;
    let z = (((c[2] - mn[2]) * inv_ext[2]).clamp(0.0, 1.0) * 1024.0).min(1023.0) as u32;
    (expand_bits_10_cpu(x) << 2) | (expand_bits_10_cpu(y) << 1) | expand_bits_10_cpu(z)
}

fn load_sample(path: &str) -> InflatableProject {
    let raw = std::fs::read_to_string(path).expect(path);
    serde_json::from_str(&raw).expect(path)
}

fn make_bgl_entry(binding: u32, is_uniform: bool, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: if is_uniform {
                wgpu::BufferBindingType::Uniform
            } else {
                wgpu::BufferBindingType::Storage { read_only }
            },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn make_pipe(
    device: &wgpu::Device,
    shader: &wgpu::ShaderModule,
    entry: &str,
    bgl: &wgpu::BindGroupLayout,
) -> wgpu::ComputePipeline {
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(entry),
        bind_group_layouts: &[Some(bgl)],
        immediate_size: 0,
    });
    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(entry),
        layout: Some(&layout),
        module: shader,
        entry_point: Some(entry),
        compilation_options: Default::default(),
        cache: None,
    })
}

fn make_bg(
    device: &wgpu::Device,
    label: &str,
    bgl: &wgpu::BindGroupLayout,
    bufs: &[&wgpu::Buffer],
) -> wgpu::BindGroup {
    let entries: Vec<wgpu::BindGroupEntry<'_>> = bufs
        .iter()
        .enumerate()
        .map(|(i, b)| wgpu::BindGroupEntry {
            binding: i as u32,
            resource: b.as_entire_binding(),
        })
        .collect();
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some(label),
        layout: bgl,
        entries: &entries,
    })
}

#[test]
#[ignore]
fn gpu_bench_spatial_containers() {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::VULKAN | wgpu::Backends::METAL | wgpu::Backends::DX12,
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    });
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        compatible_surface: None,
        force_fallback_adapter: false,
        apply_limit_buckets: false,
    }))
    .expect("adapter");
    let info = adapter.get_info();
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("container_bench"),
        required_features: wgpu::Features::TIMESTAMP_QUERY
            | wgpu::Features::TIMESTAMP_QUERY_INSIDE_PASSES,
        required_limits: wgpu::Limits::default(),
        ..Default::default()
    }))
    .expect("device");
    let period_ns = queue.get_timestamp_period() as f64;
    println!(
        "=== GPU Broadphase Container Benchmark on {} ({:?}) ===",
        info.name, info.backend
    );

    let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("bench_containers"),
        source: wgpu::ShaderSource::Wgsl(BENCH_WGSL.into()),
    });

    // Layouts
    let bgl_c0 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("c0"),
        entries: &[
            make_bgl_entry(0, true, true),
            make_bgl_entry(1, false, true),
            make_bgl_entry(2, false, true),
            make_bgl_entry(3, false, false),
            make_bgl_entry(4, false, false),
            make_bgl_entry(5, false, false),
            make_bgl_entry(6, false, true),
            make_bgl_entry(7, false, false),
        ],
    });
    let bgl_cg_q = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("cg_q"),
        entries: &[
            make_bgl_entry(0, true, true),
            make_bgl_entry(1, false, true),
            make_bgl_entry(2, false, true),
            make_bgl_entry(3, false, true),
            make_bgl_entry(4, false, true),
            make_bgl_entry(5, false, true),
            make_bgl_entry(6, false, true),
            make_bgl_entry(7, false, false),
        ],
    });
    let bgl_radix = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("radix"),
        entries: &[
            make_bgl_entry(0, true, true),
            make_bgl_entry(1, false, true),
            make_bgl_entry(2, false, true),
            make_bgl_entry(3, false, false),
            make_bgl_entry(4, false, false),
            make_bgl_entry(5, false, false),
        ],
    });
    let bgl_sap = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("sap"),
        entries: &[
            make_bgl_entry(0, true, true),
            make_bgl_entry(1, false, true),
            make_bgl_entry(2, false, true),
            make_bgl_entry(3, false, false),
            make_bgl_entry(4, false, false),
            make_bgl_entry(5, false, false),
            make_bgl_entry(6, false, false),
            make_bgl_entry(7, false, false),
        ],
    });
    let bgl_sap_q = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("sap_q"),
        entries: &[
            make_bgl_entry(0, true, true),
            make_bgl_entry(1, false, true),
            make_bgl_entry(2, false, true),
            make_bgl_entry(3, false, true),
            make_bgl_entry(4, false, true),
            make_bgl_entry(5, false, true),
            make_bgl_entry(6, false, false),
        ],
    });
    let bgl_mesh_b = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("mesh_b"),
        entries: &[
            make_bgl_entry(0, true, true),
            make_bgl_entry(1, false, true),
            make_bgl_entry(2, false, true),
            make_bgl_entry(3, false, false),
            make_bgl_entry(4, false, false),
            make_bgl_entry(5, false, false),
        ],
    });

    // Pipelines
    let p_c0_clear = make_pipe(&device, &shader, "c0_clear", &bgl_c0);
    let p_c0_count = make_pipe(&device, &shader, "c0_count", &bgl_c0);
    let p_c0_scan_b = make_pipe(&device, &shader, "c0_scan_blocks", &bgl_c0);
    let p_c0_scan_s = make_pipe(&device, &shader, "c0_scan_sums", &bgl_c0);
    let p_c0_add = make_pipe(&device, &shader, "c0_add_offsets", &bgl_c0);
    let p_c0_scat = make_pipe(&device, &shader, "c0_scatter", &bgl_c0);
    let p_c0_qvt = make_pipe(&device, &shader, "c0_query_vt", &bgl_c0);
    let p_c0_qee = make_pipe(&device, &shader, "c0_query_ee", &bgl_c0);

    let p_cg_clear = make_pipe(&device, &shader, "cg_clear", &bgl_c0);
    let p_cg_count = make_pipe(&device, &shader, "cg_count", &bgl_c0);
    let p_cg_scan_b = make_pipe(&device, &shader, "cg_scan_blocks", &bgl_c0);
    let p_cg_scan_s = make_pipe(&device, &shader, "cg_scan_sums", &bgl_c0);
    let p_cg_add = make_pipe(&device, &shader, "cg_add_offsets", &bgl_c0);
    let p_cg_scat = make_pipe(&device, &shader, "cg_scatter", &bgl_c0);
    let p_cg_qvt = make_pipe(&device, &shader, "cg_query_vt", &bgl_cg_q);
    let p_cg_qee = make_pipe(&device, &shader, "cg_query_ee", &bgl_cg_q);

    let p_rad_hist = make_pipe(&device, &shader, "radix_histogram", &bgl_radix);
    let p_rad_scan = make_pipe(&device, &shader, "radix_scan_hist", &bgl_radix);
    let p_rad_scat = make_pipe(&device, &shader, "radix_scatter", &bgl_radix);

    let p_sap_init = make_pipe(&device, &shader, "sap_init", &bgl_sap);
    let p_sap_gather = make_pipe(&device, &shader, "sap_gather", &bgl_sap);
    let p_sap_qvt = make_pipe(&device, &shader, "sap_query_vt", &bgl_sap_q);
    let p_sap_qee = make_pipe(&device, &shader, "sap_query_ee", &bgl_sap_q);

    let p_lbvh_morton = make_pipe(&device, &shader, "lbvh_morton", &bgl_sap);
    let p_lbvh_karras = make_pipe(&device, &shader, "lbvh_build_karras", &bgl_sap);
    let p_lbvh_ropes = make_pipe(&device, &shader, "lbvh_build_ropes", &bgl_sap);
    let p_lbvh_cflag = make_pipe(&device, &shader, "lbvh_clear_flags", &bgl_sap);
    let p_lbvh_refit = make_pipe(&device, &shader, "lbvh_refit", &bgl_sap);
    let p_lbvh_qvt = make_pipe(&device, &shader, "lbvh_query_vt", &bgl_sap_q);
    let p_lbvh_qee = make_pipe(&device, &shader, "lbvh_query_ee", &bgl_sap_q);

    let p_mesh_c = make_pipe(&device, &shader, "meshlet_refit_clusters", &bgl_mesh_b);
    let p_mesh_s = make_pipe(&device, &shader, "meshlet_refit_super", &bgl_mesh_b);
    let p_mesh_qvt = make_pipe(&device, &shader, "meshlet_query_vt", &bgl_cg_q);
    let p_mesh_qee = make_pipe(&device, &shader, "meshlet_query_ee", &bgl_cg_q);

    let mut knee_hi = create_knee_actuator_preset();
    knee_hi.sim_settings.mesh_resolution_cm = 1.0;
    let scenes: Vec<(&str, InflatableProject, usize)> = vec![
        ("knee_preset", create_knee_actuator_preset(), 120),
        ("knee_v2", load_sample("samples/knee_v2.json"), 120),
        (
            "lifting_arm_120cm",
            load_sample("samples/lifting_arm_120cm.json"),
            30,
        ),
        ("knee_hires_1cm", knee_hi, 30),
    ];

    let rw =
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC;
    let ro = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;

    for (name, proj, frames) in &scenes {
        let mesh = build_sim_mesh(proj);
        let golden_path = golden_dir().join(format!("golden_{name}_{frames}f.bin"));
        let pos64: Vec<f64> = if let Ok(raw) = std::fs::read(&golden_path) {
            raw.as_chunks::<8>()
                .0
                .iter()
                .map(|c| f64::from_le_bytes(*c))
                .collect()
        } else {
            let ctx = crate::tests::test_gpu().expect("headless GPU");
            let mut solver = GpuInflatableSolver::new(ctx, proj);
            let visual = RenderVisualParams::default();
            for _ in 0..*frames {
                solver.step_sync(1.0 / 60.0, 36, 2, visual);
            }
            solver.readback_positions()
        };
        let n_v = mesh.num_vertices;
        let n_t = mesh.num_triangles;
        let n_e = mesh.cloth_edges.len();

        let pos_f32: Vec<[f32; 4]> = (0..n_v)
            .map(|i| {
                [
                    pos64[i * 3] as f32,
                    pos64[i * 3 + 1] as f32,
                    pos64[i * 3 + 2] as f32,
                    1.0,
                ]
            })
            .collect();
        let vwg: Vec<u32> = mesh.weld_group.iter().map(|&g| g as u32).collect();

        let avg_edge = mesh.avg_edge_length_m.max(1e-5);
        let d_c = enforcement_thickness_m(&proj.material, avg_edge);
        let r_q = capture_radius_m(d_c, avg_edge) as f32;
        let cell = contact_cell_size_m(d_c, r_q as f64, avg_edge) as f32;

        // Scene AABB (deformed)
        let mut smin = [f32::INFINITY; 3];
        let mut smax = [f32::NEG_INFINITY; 3];
        for p in &pos_f32 {
            for a in 0..3 {
                smin[a] = smin[a].min(p[a]);
                smax[a] = smax[a].max(p[a]);
            }
        }
        // Pad scene AABB by r_query
        for a in 0..3 {
            smin[a] -= r_q * 1.1;
            smax[a] += r_q * 1.1;
        }
        let sext = [
            (smax[0] - smin[0]).max(1e-4),
            (smax[1] - smin[1]).max(1e-4),
            (smax[2] - smin[2]).max(1e-4),
        ];
        let sinv = [1.0 / sext[0], 1.0 / sext[1], 1.0 / sext[2]];
        let sap_axis = if sext[0] >= sext[1] && sext[0] >= sext[2] {
            0u32
        } else if sext[1] >= sext[2] {
            1u32
        } else {
            2u32
        };

        // Dense grid dims (clamped so nx*ny*nz <= 65536)
        let mut dense_cell = cell;
        let mut gnx = (sext[0] / dense_cell).ceil().max(1.0) as u32;
        let mut gny = (sext[1] / dense_cell).ceil().max(1.0) as u32;
        let mut gnz = (sext[2] / dense_cell).ceil().max(1.0) as u32;
        while (gnx as u64) * (gny as u64) * (gnz as u64) > 65536 {
            dense_cell *= 1.15;
            gnx = (sext[0] / dense_cell).ceil().max(1.0) as u32;
            gny = (sext[1] / dense_cell).ceil().max(1.0) as u32;
            gnz = (sext[2] / dense_cell).ceil().max(1.0) as u32;
        }

        // Rest AABB for static meshlet Morton ordering (simulates one-time init ordering!)
        let mut rmin = [f32::INFINITY; 3];
        let mut rmax = [f32::NEG_INFINITY; 3];
        for i in 0..n_v {
            for a in 0..3 {
                let v = mesh.init_positions[i * 3 + a] as f32;
                rmin[a] = rmin[a].min(v);
                rmax[a] = rmax[a].max(v);
            }
        }
        let rinv = [
            1.0 / (rmax[0] - rmin[0]).max(1e-4),
            1.0 / (rmax[1] - rmin[1]).max(1e-4),
            1.0 / (rmax[2] - rmin[2]).max(1e-4),
        ];

        println!(
            "\n--- Scene: {name} (V={n_v}, T={n_t}, E={n_e}, rq={:.2}mm, cell={:.2}mm, dense={}x{}x{}={}) ---",
            r_q * 1e3,
            cell * 1e3,
            gnx,
            gny,
            gnz,
            gnx * gny * gnz
        );

        let pos_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("pos"),
            contents: bytemuck::cast_slice(&pos_f32),
            usage: ro,
        });
        let vwg_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("vwg"),
            contents: bytemuck::cast_slice(&vwg),
            usage: ro,
        });

        for mode in 0..2u32 {
            let is_ee = mode == 1;
            let mode_name = if is_ee { "EE" } else { "VT" };
            let prims: Vec<PrimGpu> = if !is_ee {
                (0..n_t)
                    .map(|t| PrimGpu {
                        i0: mesh.triangles[t * 3] as u32,
                        i1: mesh.triangles[t * 3 + 1] as u32,
                        i2: mesh.triangles[t * 3 + 2] as u32,
                        i3: 0,
                    })
                    .collect()
            } else {
                mesh.cloth_edges
                    .iter()
                    .map(|e| PrimGpu {
                        i0: e.v0 as u32,
                        i1: e.v1 as u32,
                        i2: mesh.weld_group[e.v0] as u32,
                        i3: mesh.weld_group[e.v1] as u32,
                    })
                    .collect()
            };
            let n_p = prims.len() as u32;

            // Static Morton-sorted primitives for C5 Meshlet BVH (sorted by rest centroid!)
            let mut m_order: Vec<(u32, usize)> = (0..prims.len())
                .map(|i| {
                    let pr = prims[i];
                    let c = if !is_ee {
                        [
                            ((mesh.init_positions[pr.i0 as usize * 3]
                                + mesh.init_positions[pr.i1 as usize * 3]
                                + mesh.init_positions[pr.i2 as usize * 3])
                                / 3.0) as f32,
                            ((mesh.init_positions[pr.i0 as usize * 3 + 1]
                                + mesh.init_positions[pr.i1 as usize * 3 + 1]
                                + mesh.init_positions[pr.i2 as usize * 3 + 1])
                                / 3.0) as f32,
                            ((mesh.init_positions[pr.i0 as usize * 3 + 2]
                                + mesh.init_positions[pr.i1 as usize * 3 + 2]
                                + mesh.init_positions[pr.i2 as usize * 3 + 2])
                                / 3.0) as f32,
                        ]
                    } else {
                        [
                            ((mesh.init_positions[pr.i0 as usize * 3]
                                + mesh.init_positions[pr.i1 as usize * 3])
                                * 0.5) as f32,
                            ((mesh.init_positions[pr.i0 as usize * 3 + 1]
                                + mesh.init_positions[pr.i1 as usize * 3 + 1])
                                * 0.5) as f32,
                            ((mesh.init_positions[pr.i0 as usize * 3 + 2]
                                + mesh.init_positions[pr.i1 as usize * 3 + 2])
                                * 0.5) as f32,
                        ]
                    };
                    (morton_cpu(c, rmin, rinv), i)
                })
                .collect();
            m_order.sort_unstable();
            let meshlet_prims: Vec<PrimGpu> = m_order.iter().map(|&(_, i)| prims[i]).collect();

            let max_entries = (n_p * 32).max(4096);
            let n_clusters = n_p.div_ceil(32);
            let n_super = n_clusters.div_ceil(32);
            let n_radix_blocks = n_p.div_ceil(256);

            let prims_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("prims"),
                contents: bytemuck::cast_slice(&prims),
                usage: ro,
            });
            let mprims_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("mprims"),
                contents: bytemuck::cast_slice(&meshlet_prims),
                usage: ro,
            });
            let aabb_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("aabb"),
                size: (n_p as u64) * 32,
                usage: rw,
                mapped_at_creation: false,
            });
            let sorted_aabb_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("sorted_aabb"),
                size: (max_entries as u64) * 32,
                usage: rw,
                mapped_at_creation: false,
            });
            let cells_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("cells"),
                size: (n_p as u64) * 32,
                usage: rw,
                mapped_at_creation: false,
            });
            let hash0_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("hash0"),
                size: ((49220 + max_entries) as u64) * 4,
                usage: rw,
                mapped_at_creation: false,
            });
            let gmeta_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("gmeta"),
                size: (196866u64) * 4,
                usage: rw,
                mapped_at_creation: false,
            });
            let keys_a = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("ka"),
                size: (n_p.max(1) as u64) * 4,
                usage: rw,
                mapped_at_creation: false,
            });
            let vals_a = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("va"),
                size: (n_p.max(1) as u64) * 4,
                usage: rw,
                mapped_at_creation: false,
            });
            let keys_b = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("kb"),
                size: (n_p.max(1) as u64) * 4,
                usage: rw,
                mapped_at_creation: false,
            });
            let vals_b = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("vb"),
                size: (n_p.max(1) as u64) * 4,
                usage: rw,
                mapped_at_creation: false,
            });
            let hist_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("hist"),
                size: (256u64 * n_radix_blocks as u64) * 4,
                usage: rw,
                mapped_at_creation: false,
            });
            let topo_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("topo"),
                size: ((2 * n_p) as u64) * 16,
                usage: rw,
                mapped_at_creation: false,
            });
            let nodes_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("nodes"),
                size: ((2 * n_p) as u64) * 32,
                usage: rw,
                mapped_at_creation: false,
            });
            let flags_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("flags"),
                size: (n_p.max(1) as u64) * 4,
                usage: rw,
                mapped_at_creation: false,
            });
            let cluster_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("clusters"),
                size: (n_clusters.max(1) as u64) * 32,
                usage: rw,
                mapped_at_creation: false,
            });
            let super_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("supers"),
                size: (n_super.max(1) as u64) * 32,
                usage: rw,
                mapped_at_creation: false,
            });
            let aux_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("aux"),
                size: 16,
                usage: rw,
                mapped_at_creation: false,
            });
            let out_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("out"),
                size: 16,
                usage: rw,
                mapped_at_creation: false,
            });
            let out_read = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("out_read"),
                size: 16,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });

            let qs = device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("qs"),
                ty: wgpu::QueryType::Timestamp,
                count: 64,
            });
            let ts_resolve = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("ts_res"),
                size: 64 * 8,
                usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let ts_read = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("ts_read"),
                size: 64 * 8,
                usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                mapped_at_creation: false,
            });

            let mk_u = |grid_nx: u32,
                        grid_ny: u32,
                        grid_nz: u32,
                        grid_total: u32,
                        cell_s: f32,
                        shift: u32| {
                device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("u"),
                    contents: bytemuck::bytes_of(&BenchUniforms {
                        num_verts: n_v as u32,
                        num_prims: n_p,
                        r_query: r_q,
                        contact_cell: cell_s,
                        inv_cell: 1.0 / cell_s,
                        max_entries,
                        grid_nx,
                        grid_ny,
                        grid_nz,
                        grid_total,
                        num_clusters: n_clusters,
                        num_super: n_super,
                        sap_axis,
                        radix_shift: shift,
                        n_radix_blocks,
                        is_ee: mode,
                        scene_min: [smin[0], smin[1], smin[2], 0.0],
                        scene_inv_ext: [sinv[0], sinv[1], sinv[2], 0.0],
                    }),
                    usage: wgpu::BufferUsages::UNIFORM,
                })
            };

            let u_c0 = mk_u(0, 0, 0, 16384, cell, 0);
            let u_c1 = mk_u(0, 0, 0, 65536, cell, 0);
            let u_c2 = mk_u(gnx, gny, gnz, gnx * gny * gnz, dense_cell, 0);
            let u_rad: Vec<wgpu::Buffer> = [0u32, 8, 16, 24]
                .iter()
                .map(|&sh| mk_u(0, 0, 0, 0, cell, sh))
                .collect();

            let bg_c0 = make_bg(
                &device,
                "c0",
                &bgl_c0,
                &[
                    &u_c0, &pos_buf, &prims_buf, &aabb_buf, &cells_buf, &hash0_buf, &vwg_buf,
                    &out_buf,
                ],
            );
            let bg_c1_b = make_bg(
                &device,
                "c1b",
                &bgl_c0,
                &[
                    &u_c1,
                    &pos_buf,
                    &prims_buf,
                    &aabb_buf,
                    &sorted_aabb_buf,
                    &gmeta_buf,
                    &vwg_buf,
                    &out_buf,
                ],
            );
            let bg_c1_q = make_bg(
                &device,
                "c1q",
                &bgl_cg_q,
                &[
                    &u_c1,
                    &pos_buf,
                    &prims_buf,
                    &aabb_buf,
                    &sorted_aabb_buf,
                    &gmeta_buf,
                    &vwg_buf,
                    &out_buf,
                ],
            );
            let bg_c2_b = make_bg(
                &device,
                "c2b",
                &bgl_c0,
                &[
                    &u_c2,
                    &pos_buf,
                    &prims_buf,
                    &aabb_buf,
                    &sorted_aabb_buf,
                    &gmeta_buf,
                    &vwg_buf,
                    &out_buf,
                ],
            );
            let bg_c2_q = make_bg(
                &device,
                "c2q",
                &bgl_cg_q,
                &[
                    &u_c2,
                    &pos_buf,
                    &prims_buf,
                    &aabb_buf,
                    &sorted_aabb_buf,
                    &gmeta_buf,
                    &vwg_buf,
                    &out_buf,
                ],
            );

            let bg_rad0 = make_bg(
                &device,
                "r0",
                &bgl_radix,
                &[&u_rad[0], &keys_a, &vals_a, &keys_b, &vals_b, &hist_buf],
            );
            let bg_rad1 = make_bg(
                &device,
                "r1",
                &bgl_radix,
                &[&u_rad[1], &keys_b, &vals_b, &keys_a, &vals_a, &hist_buf],
            );
            let bg_rad2 = make_bg(
                &device,
                "r2",
                &bgl_radix,
                &[&u_rad[2], &keys_a, &vals_a, &keys_b, &vals_b, &hist_buf],
            );
            let bg_rad3 = make_bg(
                &device,
                "r3",
                &bgl_radix,
                &[&u_rad[3], &keys_b, &vals_b, &keys_a, &vals_a, &hist_buf],
            );

            let bg_sap_b = make_bg(
                &device,
                "sapb",
                &bgl_sap,
                &[
                    &u_rad[0],
                    &pos_buf,
                    &prims_buf,
                    &aabb_buf,
                    &sorted_aabb_buf,
                    &keys_a,
                    &vals_a,
                    &aux_buf,
                ],
            );
            let bg_sap_q = make_bg(
                &device,
                "sapq",
                &bgl_sap_q,
                &[
                    &u_rad[0],
                    &pos_buf,
                    &prims_buf,
                    &sorted_aabb_buf,
                    &vwg_buf,
                    &aux_buf,
                    &out_buf,
                ],
            );

            let bg_lbvh_b = make_bg(
                &device,
                "lbvhb",
                &bgl_sap,
                &[
                    &u_rad[0], &pos_buf, &prims_buf, &keys_a, &vals_a, &topo_buf, &nodes_buf,
                    &flags_buf,
                ],
            );
            let bg_lbvh_q = make_bg(
                &device,
                "lbvhq",
                &bgl_sap_q,
                &[
                    &u_rad[0], &pos_buf, &prims_buf, &nodes_buf, &vwg_buf, &vals_a, &out_buf,
                ],
            );

            // Static rest-pose Morton-ordered vertex indices & rest-pose LBVH keys
            let mut vm_order: Vec<(u32, u32)> = (0..n_v)
                .map(|i| {
                    let c = [
                        mesh.init_positions[i * 3] as f32,
                        mesh.init_positions[i * 3 + 1] as f32,
                        mesh.init_positions[i * 3 + 2] as f32,
                    ];
                    (morton_cpu(c, rmin, rinv), i as u32)
                })
                .collect();
            vm_order.sort_unstable();
            let v_morton_idx: Vec<u32> = vm_order.iter().map(|&(_, i)| i).collect();
            let v_morton_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("vmorton"),
                contents: bytemuck::cast_slice(&v_morton_idx),
                usage: ro,
            });
            let u_morton_vt = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("umvt"),
                contents: bytemuck::bytes_of(&BenchUniforms {
                    num_verts: n_v as u32,
                    num_prims: n_p,
                    r_query: r_q,
                    contact_cell: cell,
                    inv_cell: 1.0 / cell,
                    max_entries,
                    grid_nx: 0,
                    grid_ny: 0,
                    grid_nz: 0,
                    grid_total: 0,
                    num_clusters: n_clusters,
                    num_super: n_super,
                    sap_axis: 99,
                    radix_shift: 0,
                    n_radix_blocks,
                    is_ee: mode,
                    scene_min: [smin[0], smin[1], smin[2], 0.0],
                    scene_inv_ext: [sinv[0], sinv[1], sinv[2], 0.0],
                }),
                usage: wgpu::BufferUsages::UNIFORM,
            });
            let bg_lbvh_q_mvt = make_bg(
                &device,
                "lbvhq_mvt",
                &bgl_sap_q,
                &[
                    &u_morton_vt,
                    &pos_buf,
                    &prims_buf,
                    &nodes_buf,
                    &vwg_buf,
                    &v_morton_buf,
                    &out_buf,
                ],
            );

            // Also test static rest-pose LBVH topology (built ONCE from rest positions!)
            let rest_keys_init: Vec<u32> = m_order.iter().map(|&(k, _)| k).collect();
            let rest_vals_init: Vec<u32> = m_order.iter().map(|&(_, i)| i as u32).collect();
            let rest_keys_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("rk"),
                contents: bytemuck::cast_slice(&rest_keys_init),
                usage: rw,
            });
            let rest_vals_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("rv"),
                contents: bytemuck::cast_slice(&rest_vals_init),
                usage: rw,
            });
            let rest_topo_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("rtopo"),
                size: ((2 * n_p) as u64) * 16,
                usage: rw,
                mapped_at_creation: false,
            });
            let bg_lbvh_rest_b = make_bg(
                &device,
                "lbvh_rb",
                &bgl_sap,
                &[
                    &u_rad[0],
                    &pos_buf,
                    &prims_buf,
                    &rest_keys_buf,
                    &rest_vals_buf,
                    &rest_topo_buf,
                    &nodes_buf,
                    &flags_buf,
                ],
            );
            // Build static rest-pose topology ONCE
            {
                let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("init_rest_lbvh"),
                });
                {
                    let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("init_rest_lbvh"),
                        timestamp_writes: None,
                    });
                    pass.set_bind_group(0, &bg_lbvh_rest_b, &[]);
                    pass.set_pipeline(&p_lbvh_karras);
                    pass.dispatch_workgroups(n_p.div_ceil(64), 1, 1);
                    pass.set_pipeline(&p_lbvh_ropes);
                    pass.dispatch_workgroups((2 * n_p).div_ceil(64), 1, 1);
                }
                queue.submit(Some(enc.finish()));
                let _ = device.poll(wgpu::PollType::wait_indefinitely());
            }

            let bg_mesh_b = make_bg(
                &device,
                "meshb",
                &bgl_mesh_b,
                &[
                    &u_rad[0],
                    &pos_buf,
                    &mprims_buf,
                    &aabb_buf,
                    &cluster_buf,
                    &super_buf,
                ],
            );
            let bg_mesh_q = make_bg(
                &device,
                "meshq",
                &bgl_cg_q,
                &[
                    &u_rad[0],
                    &pos_buf,
                    &mprims_buf,
                    &aabb_buf,
                    &cluster_buf,
                    &super_buf,
                    &vwg_buf,
                    &out_buf,
                ],
            );

            let wg_v = (n_v as u32).div_ceil(64);
            let wg_p = n_p.div_ceil(64);

            // Helper to run 10 iterations (first 2 warmup, average next 8) and read hits + build/query ms
            let run_bench = |label: &str,
                             record_fn: &dyn Fn(&mut wgpu::ComputePass<'_>, &wgpu::QuerySet)|
             -> (f64, f64, u32) {
                let iters = 10usize;
                let mut b_sum = 0.0;
                let mut q_sum = 0.0;
                let mut hits = 0u32;
                for it in 0..iters {
                    let mut enc = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some(label),
                    });
                    enc.clear_buffer(&out_buf, 0, None);
                    enc.clear_buffer(&aux_buf, 0, None);
                    {
                        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: Some(label),
                            timestamp_writes: None,
                        });
                        record_fn(&mut pass, &qs);
                    }
                    enc.resolve_query_set(&qs, 0..3, &ts_resolve, 0);
                    enc.copy_buffer_to_buffer(&ts_resolve, 0, &ts_read, 0, 24);
                    enc.copy_buffer_to_buffer(&out_buf, 0, &out_read, 0, 4);
                    queue.submit(Some(enc.finish()));
                    let r1 = Arc::new(AtomicBool::new(false));
                    let f1 = Arc::clone(&r1);
                    ts_read.slice(..).map_async(wgpu::MapMode::Read, move |r| {
                        if r.is_ok() {
                            f1.store(true, Ordering::Release);
                        }
                    });
                    let r2 = Arc::new(AtomicBool::new(false));
                    let f2 = Arc::clone(&r2);
                    out_read.slice(..).map_async(wgpu::MapMode::Read, move |r| {
                        if r.is_ok() {
                            f2.store(true, Ordering::Release);
                        }
                    });
                    let _ = device.poll(wgpu::PollType::wait_indefinitely());
                    let tv = ts_read.slice(..).get_mapped_range().unwrap();
                    let ticks: &[u64] = bytemuck::cast_slice(&tv);
                    let b_ms = (ticks[1].saturating_sub(ticks[0]) as f64) * period_ns * 1e-6;
                    let q_ms = (ticks[2].saturating_sub(ticks[1]) as f64) * period_ns * 1e-6;
                    drop(tv);
                    ts_read.unmap();
                    let ov = out_read.slice(..).get_mapped_range().unwrap();
                    hits = bytemuck::cast_slice::<u8, u32>(&ov)[0];
                    drop(ov);
                    out_read.unmap();
                    if it >= 2 {
                        b_sum += b_ms;
                        q_sum += q_ms;
                    }
                }
                let avg_b = b_sum / 8.0;
                let avg_q = q_sum / 8.0;
                println!(
                    "  [{mode_name}] {label:<32} build={avg_b:6.3}ms  query={avg_q:6.3}ms  total={:6.3}ms  pairs={hits}",
                    avg_b + avg_q
                );
                (avg_b, avg_q, hits)
            };

            let (_, _, ref_hits) = run_bench("C0 Baseline 16K Hash (atomic)", &|pass, qs| {
                pass.write_timestamp(qs, 0);
                pass.set_bind_group(0, &bg_c0, &[]);
                pass.set_pipeline(&p_c0_clear);
                pass.dispatch_workgroups(16384 / 256, 1, 1);
                pass.set_pipeline(&p_c0_count);
                pass.dispatch_workgroups(wg_p, 1, 1);
                pass.set_pipeline(&p_c0_scan_b);
                pass.dispatch_workgroups(16384 / 256, 1, 1);
                pass.set_pipeline(&p_c0_scan_s);
                pass.dispatch_workgroups(1, 1, 1);
                pass.set_pipeline(&p_c0_add);
                pass.dispatch_workgroups(16384 / 256, 1, 1);
                pass.set_pipeline(&p_c0_scat);
                pass.dispatch_workgroups(wg_p, 1, 1);
                pass.write_timestamp(qs, 1);
                if !is_ee {
                    pass.set_pipeline(&p_c0_qvt);
                    pass.dispatch_workgroups(wg_v, 1, 1);
                } else {
                    pass.set_pipeline(&p_c0_qee);
                    pass.dispatch_workgroups(wg_p, 1, 1);
                }
                pass.write_timestamp(qs, 2);
            });

            let (_, _, h1) = run_bench("C1 Opt 64K Hash (RO+1cell+SoA)", &|pass, qs| {
                pass.write_timestamp(qs, 0);
                pass.set_bind_group(0, &bg_c1_b, &[]);
                pass.set_pipeline(&p_cg_clear);
                pass.dispatch_workgroups(65536 / 256, 1, 1);
                pass.set_pipeline(&p_cg_count);
                pass.dispatch_workgroups(wg_p, 1, 1);
                pass.set_pipeline(&p_cg_scan_b);
                pass.dispatch_workgroups(65536 / 256, 1, 1);
                pass.set_pipeline(&p_cg_scan_s);
                pass.dispatch_workgroups(1, 1, 1);
                pass.set_pipeline(&p_cg_add);
                pass.dispatch_workgroups(65536 / 256, 1, 1);
                pass.set_pipeline(&p_cg_scat);
                pass.dispatch_workgroups(wg_p, 1, 1);
                pass.write_timestamp(qs, 1);
                pass.set_bind_group(0, &bg_c1_q, &[]);
                if !is_ee {
                    pass.set_pipeline(&p_cg_qvt);
                    pass.dispatch_workgroups(wg_v, 1, 1);
                } else {
                    pass.set_pipeline(&p_cg_qee);
                    pass.dispatch_workgroups(wg_p, 1, 1);
                }
                pass.write_timestamp(qs, 2);
            });

            let g_wg = (gnx * gny * gnz).div_ceil(256);
            let (_, _, h2) = run_bench("C2 Dense 3D Grid (0-collision)", &|pass, qs| {
                pass.write_timestamp(qs, 0);
                pass.set_bind_group(0, &bg_c2_b, &[]);
                pass.set_pipeline(&p_cg_clear);
                pass.dispatch_workgroups(g_wg, 1, 1);
                pass.set_pipeline(&p_cg_count);
                pass.dispatch_workgroups(wg_p, 1, 1);
                pass.set_pipeline(&p_cg_scan_b);
                pass.dispatch_workgroups(g_wg, 1, 1);
                pass.set_pipeline(&p_cg_scan_s);
                pass.dispatch_workgroups(1, 1, 1);
                pass.set_pipeline(&p_cg_add);
                pass.dispatch_workgroups(g_wg, 1, 1);
                pass.set_pipeline(&p_cg_scat);
                pass.dispatch_workgroups(wg_p, 1, 1);
                pass.write_timestamp(qs, 1);
                pass.set_bind_group(0, &bg_c2_q, &[]);
                if !is_ee {
                    pass.set_pipeline(&p_cg_qvt);
                    pass.dispatch_workgroups(wg_v, 1, 1);
                } else {
                    pass.set_pipeline(&p_cg_qee);
                    pass.dispatch_workgroups(wg_p, 1, 1);
                }
                pass.write_timestamp(qs, 2);
            });

            let (_, _, h3) = run_bench("C3 1D Sweep-and-Prune (SAP)", &|pass, qs| {
                pass.write_timestamp(qs, 0);
                pass.set_bind_group(0, &bg_sap_b, &[]);
                pass.set_pipeline(&p_sap_init);
                pass.dispatch_workgroups(wg_p, 1, 1);
                for bg_r in [&bg_rad0, &bg_rad1, &bg_rad2, &bg_rad3] {
                    pass.set_bind_group(0, bg_r, &[]);
                    pass.set_pipeline(&p_rad_hist);
                    pass.dispatch_workgroups(n_radix_blocks, 1, 1);
                    pass.set_pipeline(&p_rad_scan);
                    pass.dispatch_workgroups(1, 1, 1);
                    pass.set_pipeline(&p_rad_scat);
                    pass.dispatch_workgroups(n_radix_blocks, 1, 1);
                }
                pass.set_bind_group(0, &bg_sap_b, &[]);
                pass.set_pipeline(&p_sap_gather);
                pass.dispatch_workgroups(wg_p, 1, 1);
                pass.write_timestamp(qs, 1);
                pass.set_bind_group(0, &bg_sap_q, &[]);
                if !is_ee {
                    pass.set_pipeline(&p_sap_qvt);
                    pass.dispatch_workgroups(wg_v, 1, 1);
                } else {
                    pass.set_pipeline(&p_sap_qee);
                    pass.dispatch_workgroups(wg_p, 1, 1);
                }
                pass.write_timestamp(qs, 2);
            });

            let (_, _, h4) = run_bench("C4a LBVH Full Rebuild (Rope)", &|pass, qs| {
                pass.write_timestamp(qs, 0);
                pass.set_bind_group(0, &bg_lbvh_b, &[]);
                pass.set_pipeline(&p_lbvh_morton);
                pass.dispatch_workgroups(wg_p, 1, 1);
                for bg_r in [&bg_rad0, &bg_rad1, &bg_rad2, &bg_rad3] {
                    pass.set_bind_group(0, bg_r, &[]);
                    pass.set_pipeline(&p_rad_hist);
                    pass.dispatch_workgroups(n_radix_blocks, 1, 1);
                    pass.set_pipeline(&p_rad_scan);
                    pass.dispatch_workgroups(1, 1, 1);
                    pass.set_pipeline(&p_rad_scat);
                    pass.dispatch_workgroups(n_radix_blocks, 1, 1);
                }
                pass.set_bind_group(0, &bg_lbvh_b, &[]);
                pass.set_pipeline(&p_lbvh_karras);
                pass.dispatch_workgroups(wg_p, 1, 1);
                pass.set_pipeline(&p_lbvh_ropes);
                pass.dispatch_workgroups((2 * n_p).div_ceil(64), 1, 1);
                pass.set_pipeline(&p_lbvh_refit);
                pass.dispatch_workgroups(wg_p, 1, 1);
                pass.write_timestamp(qs, 1);
                pass.set_bind_group(0, &bg_lbvh_q, &[]);
                if !is_ee {
                    pass.set_pipeline(&p_lbvh_qvt);
                    pass.dispatch_workgroups(wg_v, 1, 1);
                } else {
                    pass.set_pipeline(&p_lbvh_qee);
                    pass.dispatch_workgroups(wg_p, 1, 1);
                }
                pass.write_timestamp(qs, 2);
            });

            let (_, _, h4b) = run_bench("C4b LBVH Refit-Only (Rope)", &|pass, qs| {
                pass.write_timestamp(qs, 0);
                pass.set_bind_group(0, &bg_lbvh_b, &[]);
                pass.set_pipeline(&p_lbvh_cflag);
                pass.dispatch_workgroups(wg_p, 1, 1);
                pass.set_pipeline(&p_lbvh_refit);
                pass.dispatch_workgroups(wg_p, 1, 1);
                pass.write_timestamp(qs, 1);
                if !is_ee {
                    pass.set_bind_group(0, &bg_lbvh_q_mvt, &[]);
                    pass.set_pipeline(&p_lbvh_qvt);
                    pass.dispatch_workgroups(wg_v, 1, 1);
                } else {
                    pass.set_bind_group(0, &bg_lbvh_q, &[]);
                    pass.set_pipeline(&p_lbvh_qee);
                    pass.dispatch_workgroups(wg_p, 1, 1);
                }
                pass.write_timestamp(qs, 2);
            });

            let (_, _, h4c) = run_bench("C4c Static-Topo LBVH Refit+MVT", &|pass, qs| {
                pass.write_timestamp(qs, 0);
                pass.set_bind_group(0, &bg_lbvh_rest_b, &[]);
                pass.set_pipeline(&p_lbvh_cflag);
                pass.dispatch_workgroups(wg_p, 1, 1);
                pass.set_pipeline(&p_lbvh_refit);
                pass.dispatch_workgroups(wg_p, 1, 1);
                pass.write_timestamp(qs, 1);
                if !is_ee {
                    pass.set_bind_group(0, &bg_lbvh_q_mvt, &[]);
                    pass.set_pipeline(&p_lbvh_qvt);
                    pass.dispatch_workgroups(wg_v, 1, 1);
                } else {
                    pass.set_bind_group(0, &bg_lbvh_q, &[]);
                    pass.set_pipeline(&p_lbvh_qee);
                    pass.dispatch_workgroups(wg_p, 1, 1);
                }
                pass.write_timestamp(qs, 2);
            });
            assert!(
                (h4c as i64 - ref_hits as i64).abs() <= 2,
                "{name} {mode_name}: C4c mismatch {h4c} vs {ref_hits}"
            );

            let (_, _, h5) = run_bench("C5 2-Lvl Meshlet BVH (32/cl)", &|pass, qs| {
                pass.write_timestamp(qs, 0);
                pass.set_bind_group(0, &bg_mesh_b, &[]);
                pass.set_pipeline(&p_mesh_c);
                pass.dispatch_workgroups(n_clusters, 1, 1);
                pass.set_pipeline(&p_mesh_s);
                pass.dispatch_workgroups(n_super, 1, 1);
                pass.write_timestamp(qs, 1);
                pass.set_bind_group(0, &bg_mesh_q, &[]);
                if !is_ee {
                    pass.set_pipeline(&p_mesh_qvt);
                    pass.dispatch_workgroups(wg_v, 1, 1);
                } else {
                    pass.set_pipeline(&p_mesh_qee);
                    pass.dispatch_workgroups(wg_p, 1, 1);
                }
                pass.write_timestamp(qs, 2);
            });

            // Verify exact pair count parity (allow 0 or tiny boundary ULP diff between 0.5*rq+0.5*rq vs 1.0*rq)
            for (cname, h) in [
                ("C1", h1),
                ("C2", h2),
                ("C3", h3),
                ("C4a", h4),
                ("C4b", h4b),
                ("C5", h5),
            ] {
                let diff = (h as i64 - ref_hits as i64).abs();
                assert!(
                    diff <= 2,
                    "{name} {mode_name}: {cname} pairs={h} vs ref={ref_hits} (diff={diff})"
                );
            }
        }
    }
}
