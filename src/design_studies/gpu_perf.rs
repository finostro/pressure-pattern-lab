use std::time::Instant;

use eframe::wgpu;

use crate::model::presets::create_knee_actuator_preset;
use crate::model::types::InflatableProject;
use crate::sim::{GpuContext, GpuInflatableSolver, RenderVisualParams};

const DT: f64 = 1.0 / 60.0;
const BALANCED: (usize, usize) = (36, 2);
fn golden_dir() -> std::path::PathBuf {
    std::env::var_os("GPU_PERF_GOLDEN_DIR")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| std::env::temp_dir().join("pressure_pattern_lab_gpu_golden"))
}

fn create_timestamp_gpu_context() -> Option<(GpuContext, bool, bool)> {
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
    .ok()?;
    let info = adapter.get_info();
    let avail = adapter.features();
    let has_ts = avail.contains(wgpu::Features::TIMESTAMP_QUERY);
    let has_ts_passes = avail.contains(wgpu::Features::TIMESTAMP_QUERY_INSIDE_PASSES);
    let has_ts_encoders = avail.contains(wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS);
    println!(
        "[GPU Adapter] name={:?} backend={:?} type={:?} ts={} ts_passes={} ts_encoders={}",
        info.name, info.backend, info.device_type, has_ts, has_ts_passes, has_ts_encoders
    );
    let mut req = wgpu::Features::empty();
    if has_ts {
        req |= wgpu::Features::TIMESTAMP_QUERY;
    }
    if has_ts_passes {
        req |= wgpu::Features::TIMESTAMP_QUERY_INSIDE_PASSES;
    }
    if has_ts_encoders {
        req |= wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS;
    }
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("inflatacad_perf_gpu"),
        required_features: req,
        required_limits: GpuContext::preferred_limits(&adapter),
        ..Default::default()
    }))
    .ok()?;
    let ctx = GpuContext {
        device: std::sync::Arc::new(device),
        queue: std::sync::Arc::new(queue),
        adapter_name: info.name,
        backend_name: format!("{:?}", info.backend),
        is_hardware_gpu: matches!(
            info.device_type,
            wgpu::DeviceType::DiscreteGpu | wgpu::DeviceType::IntegratedGpu
        ),
    };
    Some((ctx, has_ts, has_ts_passes))
}

fn load_sample(path: &str) -> InflatableProject {
    let raw = std::fs::read_to_string(path).expect(path);
    serde_json::from_str(&raw).expect(path)
}

fn check_or_save_golden(name: &str, frames: usize, pos: &[f64]) {
    let dir = golden_dir();
    let _ = std::fs::create_dir_all(&dir);
    let golden_path = dir.join(format!("golden_{name}_{frames}f.bin"));
    if !golden_path.exists() {
        let bytes: Vec<u8> = pos.iter().flat_map(|x| x.to_le_bytes()).collect();
        std::fs::write(&golden_path, bytes).expect("write golden");
        println!(
            "  [Golden] Saved {} ({} coords)",
            golden_path.display(),
            pos.len()
        );
    } else {
        let raw = std::fs::read(&golden_path).expect("read golden");
        let golden: Vec<f64> = raw
            .as_chunks::<8>()
            .0
            .iter()
            .map(|c| f64::from_le_bytes(*c))
            .collect();
        assert_eq!(golden.len(), pos.len(), "{name}: length mismatch");
        let mut bit_diffs = 0usize;
        let mut max_abs = 0.0_f64;
        for (&a, &b) in golden.iter().zip(pos.iter()) {
            if a.to_bits() != b.to_bits() {
                bit_diffs += 1;
                max_abs = max_abs.max((a - b).abs());
            }
        }
        println!(
            "  [Golden {name}] bit_diffs={bit_diffs}/{} max_abs_diff={max_abs:.3e} m",
            pos.len()
        );
    }
}

#[test]
#[ignore]
fn gpu_perf_profile_baseline() {
    let Some((ctx, has_ts, has_ts_passes)) = create_timestamp_gpu_context() else {
        println!("No GPU available");
        return;
    };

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

    let vis = RenderVisualParams::default();

    for (name, proj, frames) in &scenes {
        let mut gpu = GpuInflatableSolver::new(ctx.clone(), proj);
        gpu.step_sync(DT, BALANCED.0, BALANCED.1, vis);
        gpu.reset();

        let t0 = Instant::now();
        for _ in 0..*frames {
            gpu.step_sync(DT, BALANCED.0, BALANCED.1, vis);
        }
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let ms_per_frame = elapsed_ms / (*frames as f64);
        let tel = gpu.get_telemetry();
        let pos = gpu.readback_positions();

        println!(
            "[{name}] {ms_per_frame:.3} ms/f ({frames}f) | verts={} tris={} edges={} stitches={} bends={} | bt={} isect={} contacts={} ogc_redet={} F={:.1}N pen={:.3}mm bend={:.2}°",
            gpu.mesh.num_vertices,
            gpu.mesh.num_triangles,
            gpu.mesh.cloth_edges.len(),
            gpu.mesh.seam_stitches.len(),
            gpu.mesh.bending_pairs.len(),
            tel.backtrack_count,
            tel.intersection_count,
            tel.contact_count,
            gpu.ogc_redetect_count,
            tel.total_contact_force_n,
            tel.max_penetration_mm,
            tel.bend_angle_deg,
        );
        check_or_save_golden(name, *frames, &pos);
        if has_ts && has_ts_passes {
            gpu.print_frame_timestamp_profile(DT, BALANCED.0, BALANCED.1, vis, name);
        }
    }
}

#[test]
#[ignore]
fn gpu_perf_diagnostics() {
    use crate::sim::contact::{
        capture_radius_m, contact_cell_size_m, enforcement_thickness_m, hash_cell,
    };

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

    let Some((ctx, _, _)) = create_timestamp_gpu_context() else {
        return;
    };

    for (name, proj, frames) in &scenes {
        let golden_path = golden_dir().join(format!("golden_{name}_{frames}f.bin"));
        let mut gpu = GpuInflatableSolver::new(ctx.clone(), proj);
        let pos: Vec<f64> = if let Ok(raw) = std::fs::read(&golden_path) {
            raw.as_chunks::<8>()
                .0
                .iter()
                .map(|c| f64::from_le_bytes(*c))
                .collect()
        } else {
            let visual = RenderVisualParams::default();
            for _ in 0..*frames {
                gpu.step_sync(DT, BALANCED.0, BALANCED.1, visual);
            }
            gpu.readback_positions()
        };
        let mesh = &gpu.mesh;
        let avg_edge = mesh.avg_edge_length_m.max(1e-5);
        let d_c = enforcement_thickness_m(&proj.material, avg_edge);
        let r_q = capture_radius_m(d_c, avg_edge);
        let cell = contact_cell_size_m(d_c, r_q, avg_edge);
        let inv_cell = 1.0 / cell;

        // Scene AABB
        let mut mn = [f64::INFINITY; 3];
        let mut mx = [f64::NEG_INFINITY; 3];
        for i in 0..mesh.num_vertices {
            for a in 0..3 {
                mn[a] = mn[a].min(pos[i * 3 + a]);
                mx[a] = mx[a].max(pos[i * 3 + a]);
            }
        }
        let ext = [mx[0] - mn[0], mx[1] - mn[1], mx[2] - mn[2]];
        let gdims = [
            ((ext[0] + r_q) * inv_cell).ceil() as usize + 1,
            ((ext[1] + r_q) * inv_cell).ceil() as usize + 1,
            ((ext[2] + r_q) * inv_cell).ceil() as usize + 1,
        ];

        // Tri hash stats (current 0.5*rq pad vs full rq pad)
        let mut buckets_t = vec![0usize; 16384];
        let mut total_t_entries = 0usize;
        for t in 0..mesh.num_triangles {
            let (i0, i1, i2) = (
                mesh.triangles[t * 3],
                mesh.triangles[t * 3 + 1],
                mesh.triangles[t * 3 + 2],
            );
            let mut tmn = [f64::INFINITY; 3];
            let mut tmx = [f64::NEG_INFINITY; 3];
            for vi in [i0, i1, i2] {
                for a in 0..3 {
                    tmn[a] = tmn[a].min(pos[vi * 3 + a]);
                    tmx[a] = tmx[a].max(pos[vi * 3 + a]);
                }
            }
            let ix0 = ((tmn[0] - 0.5 * r_q) * inv_cell).floor() as i32;
            let iy0 = ((tmn[1] - 0.5 * r_q) * inv_cell).floor() as i32;
            let iz0 = ((tmn[2] - 0.5 * r_q) * inv_cell).floor() as i32;
            let ix1 = (((tmx[0] + 0.5 * r_q) * inv_cell).floor() as i32).min(ix0 + 5);
            let iy1 = (((tmx[1] + 0.5 * r_q) * inv_cell).floor() as i32).min(iy0 + 5);
            let iz1 = (((tmx[2] + 0.5 * r_q) * inv_cell).floor() as i32).min(iz0 + 5);
            for ix in ix0..=ix1 {
                for iy in iy0..=iy1 {
                    for iz in iz0..=iz1 {
                        buckets_t[hash_cell(ix, iy, iz)] += 1;
                        total_t_entries += 1;
                    }
                }
            }
        }
        let max_bt = *buckets_t.iter().max().unwrap_or(&0);
        let non_empty_t = buckets_t.iter().filter(|&&c| c > 0).count();

        let mut buckets_e = vec![0usize; 16384];
        let mut total_e_entries = 0usize;
        for ed in &mesh.cloth_edges {
            let mut emn = [0.0; 3];
            let mut emx = [0.0; 3];
            for a in 0..3 {
                emn[a] = pos[ed.v0 * 3 + a].min(pos[ed.v1 * 3 + a]) - 0.5 * r_q;
                emx[a] = pos[ed.v0 * 3 + a].max(pos[ed.v1 * 3 + a]) + 0.5 * r_q;
            }
            let ix0 = (emn[0] * inv_cell).floor() as i32;
            let iy0 = (emn[1] * inv_cell).floor() as i32;
            let iz0 = (emn[2] * inv_cell).floor() as i32;
            let ix1 = ((emx[0] * inv_cell).floor() as i32).min(ix0 + 5);
            let iy1 = ((emx[1] * inv_cell).floor() as i32).min(iy0 + 5);
            let iz1 = ((emx[2] * inv_cell).floor() as i32).min(iz0 + 5);
            for ix in ix0..=ix1 {
                for iy in iy0..=iy1 {
                    for iz in iz0..=iz1 {
                        buckets_e[hash_cell(ix, iy, iz)] += 1;
                        total_e_entries += 1;
                    }
                }
            }
        }
        let max_be = *buckets_e.iter().max().unwrap_or(&0);
        let non_empty_e = buckets_e.iter().filter(|&&c| c > 0).count();

        // Count total VT hash bucket visits vs AABB overlaps vs non-adj AABB overlaps
        let mut vt_bucket_visits = 0usize;
        for v in 0..mesh.num_vertices {
            let px = pos[v * 3];
            let py = pos[v * 3 + 1];
            let pz = pos[v * 3 + 2];
            let qx0 = ((px - 0.5 * r_q) * inv_cell).floor() as i32;
            let qy0 = ((py - 0.5 * r_q) * inv_cell).floor() as i32;
            let qz0 = ((pz - 0.5 * r_q) * inv_cell).floor() as i32;
            let qx1 = (((px + 0.5 * r_q) * inv_cell).floor() as i32).min(qx0 + 5);
            let qy1 = (((py + 0.5 * r_q) * inv_cell).floor() as i32).min(qy0 + 5);
            let qz1 = (((pz + 0.5 * r_q) * inv_cell).floor() as i32).min(qz0 + 5);
            for ix in qx0..=qx1 {
                for iy in qy0..=qy1 {
                    for iz in qz0..=qz1 {
                        vt_bucket_visits += buckets_t[hash_cell(ix, iy, iz)];
                    }
                }
            }
        }

        let mut ee_bucket_visits = 0usize;
        for ed in &mesh.cloth_edges {
            let mut emn = [0.0; 3];
            let mut emx = [0.0; 3];
            for a in 0..3 {
                emn[a] = pos[ed.v0 * 3 + a].min(pos[ed.v1 * 3 + a]) - 0.5 * r_q;
                emx[a] = pos[ed.v0 * 3 + a].max(pos[ed.v1 * 3 + a]) + 0.5 * r_q;
            }
            let qx0 = (emn[0] * inv_cell).floor() as i32;
            let qy0 = (emn[1] * inv_cell).floor() as i32;
            let qz0 = (emn[2] * inv_cell).floor() as i32;
            let qx1 = ((emx[0] * inv_cell).floor() as i32).min(qx0 + 5);
            let qy1 = ((emx[1] * inv_cell).floor() as i32).min(qy0 + 5);
            let qz1 = ((emx[2] * inv_cell).floor() as i32).min(qz0 + 5);
            for ix in qx0..=qx1 {
                for iy in qy0..=qy1 {
                    for iz in qz0..=qz1 {
                        ee_bucket_visits += buckets_e[hash_cell(ix, iy, iz)];
                    }
                }
            }
        }

        println!(
            "[{name}] avg_edge={:.2}mm d={:.2}mm rq={:.2}mm cell={:.2}mm | ext=({:.2},{:.2},{:.2})m grid={}x{}x{}={}",
            avg_edge * 1e3,
            d_c * 1e3,
            r_q * 1e3,
            cell * 1e3,
            ext[0],
            ext[1],
            ext[2],
            gdims[0],
            gdims[1],
            gdims[2],
            gdims[0] * gdims[1] * gdims[2]
        );
        println!(
            "  TriHash: entries={total_t_entries} ({:.1}/tri) non_empty={non_empty_t} max_bucket={max_bt} | VT visits={vt_bucket_visits} ({:.1}/vert)",
            total_t_entries as f64 / mesh.num_triangles as f64,
            vt_bucket_visits as f64 / mesh.num_vertices as f64,
        );
        println!(
            "  EdgeHash: entries={total_e_entries} ({:.1}/edge) non_empty={non_empty_e} max_bucket={max_be} | EE visits={ee_bucket_visits} ({:.1}/edge)",
            total_e_entries as f64 / mesh.cloth_edges.len() as f64,
            ee_bucket_visits as f64 / mesh.cloth_edges.len() as f64,
        );
        gpu.print_color_bucket_sizes(name);
    }
}
