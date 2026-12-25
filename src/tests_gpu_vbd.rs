use std::time::Instant;

use crate::model::presets::{create_knee_actuator_preset, create_simple_pillow_preset};
use crate::model::storage::parse_project_json;
use crate::model::types::InflatableProject;
use crate::sim::{
    GpuContext, GpuInflatableSolver, InflatableSolver, RenderVisualParams, SolverMethod,
    VbdGpuConfig,
};

const DT: f64 = 1.0 / 60.0;

fn load_sample(path: &str) -> InflatableProject {
    let raw = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("read {path}: {e}"));
    parse_project_json(&raw).unwrap_or_else(|e| panic!("parse {path}: {e}"))
}

fn run_gpu_pair(
    ctx: &GpuContext,
    proj: &InflatableProject,
    frames: usize,
    vbd_cfg: VbdGpuConfig,
) -> (
    crate::sim::SimTelemetry,
    crate::sim::SimTelemetry,
    f64,
    f64,
    (u32, usize, u32, usize),
) {
    let vis = RenderVisualParams::default();

    let mut xpbd = GpuInflatableSolver::new(ctx.clone(), proj);
    let t0 = Instant::now();
    for _ in 0..frames {
        xpbd.step_sync(DT, 36, 2, vis);
    }
    let ms_xpbd = t0.elapsed().as_secs_f64() * 1000.0 / frames as f64;
    let tel_xpbd = xpbd.get_telemetry();

    let mut vbd = GpuInflatableSolver::new(ctx.clone(), proj);
    vbd.set_use_vbd(true);
    vbd.set_vbd_config(vbd_cfg);
    let stats = vbd.vbd_color_stats().unwrap();
    let (disp_x, disp_v) = vbd.elastic_dispatches_per_frame(36, 2);
    let t1 = Instant::now();
    for _ in 0..frames {
        vbd.step_sync(DT, 36, 2, vis);
    }
    let ms_vbd = t1.elapsed().as_secs_f64() * 1000.0 / frames as f64;
    let tel_vbd = vbd.get_telemetry();
    println!(
        "  [dispatches/frame (elastic)] XPBD={} vs VBD={} ({:.2}x fewer barriers)",
        disp_x,
        disp_v,
        disp_x as f64 / disp_v.max(1) as f64
    );

    (tel_xpbd, tel_vbd, ms_xpbd, ms_vbd, stats)
}

#[test]
fn verify_gpu_vbd_tube_accuracy() {
    let Some(ctx) = crate::tests::test_gpu() else {
        return;
    };
    let mut proj = load_sample("samples/tube.json");
    proj.sim_settings.mesh_resolution_cm = 2.0;
    let cfg = VbdGpuConfig::default();
    let (tx, tv, msx, msv, stats) = run_gpu_pair(&ctx, &proj, 120, cfg);

    let vol_x = tx.volumes.first().map(|v| v.volume_liters).unwrap_or(0.0);
    let vol_v = tv.volumes.first().map(|v| v.volume_liters).unwrap_or(0.0);
    let vol_err_pct = ((vol_v - vol_x) / vol_x.max(1e-6)).abs() * 100.0;
    let cloth_err_pct = ((tv.max_cloth_tension_n_per_cm - tx.max_cloth_tension_n_per_cm)
        / tx.max_cloth_tension_n_per_cm.max(1e-6))
    .abs()
        * 100.0;
    let seam_err_pct = ((tv.max_seam_tension_n_per_cm - tx.max_seam_tension_n_per_cm)
        / tx.max_seam_tension_n_per_cm.max(1e-6))
    .abs()
        * 100.0;

    println!(
        "[GPU VBD tube.json] adapter={} | nodes={} colors={} hubs={} hcolors={} | XPBD {:.2} ms/f vs VBD {:.2} ms/f ({:.2}x)",
        ctx.adapter_name,
        stats.0,
        stats.1,
        stats.2,
        stats.3,
        msx,
        msv,
        msx / msv.max(1e-6)
    );
    println!(
        "  XPBD: V={:.4}L cloth={:.2} seam={:.2} N/cm SF={:.2} xsec={}",
        vol_x,
        tx.max_cloth_tension_n_per_cm,
        tx.max_seam_tension_n_per_cm,
        tx.overall_safety_factor,
        tx.intersection_count
    );
    println!(
        "  VBD : V={:.4}L cloth={:.2} seam={:.2} N/cm SF={:.2} xsec={} | err: V={:.2}% cloth={:.2}% seam={:.2}%",
        vol_v,
        tv.max_cloth_tension_n_per_cm,
        tv.max_seam_tension_n_per_cm,
        tv.overall_safety_factor,
        tv.intersection_count,
        vol_err_pct,
        cloth_err_pct,
        seam_err_pct
    );

    assert!(tv.max_cloth_tension_n_per_cm.is_finite());
    assert_eq!(tv.intersection_count, 0, "tube VBD had crossings");
    assert!(vol_err_pct < 2.0, "tube volume mismatch {vol_err_pct:.2}%");
    assert!(
        cloth_err_pct < 8.0,
        "tube cloth tension mismatch {cloth_err_pct:.2}%"
    );
    assert!(
        seam_err_pct < 15.0,
        "tube seam tension mismatch {seam_err_pct:.2}%"
    );
}

#[test]
#[ignore]
fn profile_gpu_vbd_rtx() {
    use eframe::wgpu;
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
    let avail = adapter.features();
    let mut req = wgpu::Features::empty();
    if avail.contains(wgpu::Features::TIMESTAMP_QUERY) {
        req |= wgpu::Features::TIMESTAMP_QUERY;
    }
    if avail.contains(wgpu::Features::TIMESTAMP_QUERY_INSIDE_PASSES) {
        req |= wgpu::Features::TIMESTAMP_QUERY_INSIDE_PASSES;
    }
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        label: Some("vbd_prof"),
        required_features: req,
        required_limits: GpuContext::preferred_limits(&adapter),
        ..Default::default()
    }))
    .expect("device");
    let ctx = GpuContext {
        device: std::sync::Arc::new(device),
        queue: std::sync::Arc::new(queue),
        adapter_name: info.name.clone(),
        backend_name: format!("{:?}", info.backend),
        is_hardware_gpu: matches!(
            info.device_type,
            wgpu::DeviceType::DiscreteGpu | wgpu::DeviceType::IntegratedGpu
        ),
    };
    println!("=== RTX TIMESTAMP PROFILE ({}) ===", ctx.adapter_name);
    let vis = RenderVisualParams::default();

    let mut tube = load_sample("samples/tube.json");
    tube.sim_settings.mesh_resolution_cm = 2.0;
    let knee = create_knee_actuator_preset();
    let mut arm = load_sample("samples/lifting_arm_50cm_modelA_optimized.json");
    for ch in &mut arm.chambers {
        ch.sealed = false;
        ch.pressure_kpa = 50.0;
    }
    arm.sim_settings.true_time_dynamics = false;

    for (name, proj, warm) in [
        ("tube_2cm", &tube, 40usize),
        ("knee_preset", &knee, 60usize),
        ("arm50_opt", &arm, 50usize),
    ] {
        let mut sx = GpuInflatableSolver::new(ctx.clone(), proj);
        for _ in 0..warm {
            sx.step_sync(DT, 36, 2, vis);
        }
        sx.print_frame_timestamp_profile(DT, 36, 2, vis, &format!("{name}_XPBD"));

        let mut sv = GpuInflatableSolver::new(ctx.clone(), proj);
        sv.set_use_vbd(true);
        if let Some(s) = sv.vbd_debug_summary() {
            println!("  [VBD graph {name}] {s}");
        }
        for _ in 0..warm {
            sv.step_sync(DT, 36, 2, vis);
        }
        sv.print_frame_timestamp_profile(DT, 36, 2, vis, &format!("{name}_VBD"));
    }
}

#[test]
#[ignore]
fn bench_gpu_vbd_accuracy_suite() {
    let Some(ctx) = crate::tests::test_gpu() else {
        println!("No GPU adapter");
        return;
    };
    println!(
        "=== PURE-GPU VBD ACCURACY & SPEED SUITE (adapter: {}) ===",
        ctx.adapter_name
    );

    // 1. tube.json (2 cm) vs XPBD & Newton-IPC
    {
        let mut proj = load_sample("samples/tube.json");
        proj.sim_settings.mesh_resolution_cm = 2.0;
        let (tx, tv, msx, msv, stats) = run_gpu_pair(&ctx, &proj, 120, VbdGpuConfig::default());
        let mut s_nip = InflatableSolver::new(&proj);
        for _ in 0..40 {
            s_nip.step(DT, 36, 2);
        }
        s_nip.set_method(SolverMethod::NewtonIpc);
        for _ in 0..10 {
            s_nip.step(DT, 1, 1);
        }
        let tn = s_nip.get_telemetry();
        let vx = tx.volumes[0].volume_liters;
        let vv = tv.volumes[0].volume_liters;
        let vn = tn.volumes[0].volume_liters;
        println!(
            "\n[1. tube.json 2cm] nodes={} col={} hubs={} | XPBD {:.1} ms/f vs VBD {:.1} ms/f ({:.2}x)\n  XPBD  : V={:.4}L cloth={:.2} seam={:.2} SF={:.2} x={}\n  VBD   : V={:.4}L cloth={:.2} seam={:.2} SF={:.2} x={} (ΔV_xpbd={:+.2}%, ΔV_nip={:+.2}%)\n  Newton: V={:.4}L cloth={:.2} seam={:.2} SF={:.2} x={}",
            stats.0,
            stats.1,
            stats.2,
            msx,
            msv,
            msx / msv.max(1e-6),
            vx,
            tx.max_cloth_tension_n_per_cm,
            tx.max_seam_tension_n_per_cm,
            tx.overall_safety_factor,
            tx.intersection_count,
            vv,
            tv.max_cloth_tension_n_per_cm,
            tv.max_seam_tension_n_per_cm,
            tv.overall_safety_factor,
            tv.intersection_count,
            (vv - vx) / vx * 100.0,
            (vv - vn) / vn * 100.0,
            vn,
            tn.max_cloth_tension_n_per_cm,
            tn.max_seam_tension_n_per_cm,
            tn.overall_safety_factor,
            tn.intersection_count,
        );
    }

    // 2. horizontal_cantilever_tube.json (compare XPBD vs VBD default vs VBD real-mass vs Newton-IPC!)
    {
        let proj = load_sample("samples/horizontal_cantilever_tube.json");
        let (tx, tv, msx, msv, stats) = run_gpu_pair(&ctx, &proj, 150, VbdGpuConfig::default());
        let vis = RenderVisualParams::default();
        let mut vbd_rm = GpuInflatableSolver::new(ctx.clone(), &proj);
        vbd_rm.set_use_vbd(true);
        vbd_rm.set_vbd_config(VbdGpuConfig {
            substeps: Some(18),
            iterations: 4,
            chebyshev_rho: 0.0,
            real_mass: true,
            ..Default::default()
        });
        for _ in 0..150 {
            vbd_rm.step_sync(DT, 36, 2, vis);
        }
        let tv_rm = vbd_rm.get_telemetry();

        // Newton-IPC reference
        let mut s_nip = InflatableSolver::new(&proj);
        for _ in 0..40 {
            s_nip.step(DT, 36, 2);
        }
        s_nip.set_method(SolverMethod::NewtonIpc);
        for _ in 0..10 {
            s_nip.step(DT, 1, 1);
        }
        let tn = s_nip.get_telemetry();

        let lx = tx.weights.first().map(|w| w.lift_cm).unwrap_or(0.0);
        let lv = tv.weights.first().map(|w| w.lift_cm).unwrap_or(0.0);
        let lrm = tv_rm.weights.first().map(|w| w.lift_cm).unwrap_or(0.0);
        let ln = tn.weights.first().map(|w| w.lift_cm).unwrap_or(0.0);
        println!(
            "\n[2. horizontal_cantilever_tube] nodes={} col={} | XPBD {:.1} ms/f vs VBD {:.1} ms/f ({:.2}x)\n  XPBD  : tip={:+.3}cm cloth={:.2} SF={:.2}\n  VBD   : tip={:+.3}cm cloth={:.2} SF={:.2}\n  VBD-RM: tip={:+.3}cm cloth={:.2} SF={:.2}\n  Newton: tip={:+.3}cm cloth={:.2} SF={:.2}",
            stats.0,
            stats.1,
            msx,
            msv,
            msx / msv.max(1e-6),
            lx,
            tx.max_cloth_tension_n_per_cm,
            tx.overall_safety_factor,
            lv,
            tv.max_cloth_tension_n_per_cm,
            tv.overall_safety_factor,
            lrm,
            tv_rm.max_cloth_tension_n_per_cm,
            tv_rm.overall_safety_factor,
            ln,
            tn.max_cloth_tension_n_per_cm,
            tn.overall_safety_factor,
        );
    }

    // 3. knee_actuator_preset (THE test that broke Plan B's f32 GPU VBD: 22 deg vs 39 deg!)
    {
        let proj = create_knee_actuator_preset();
        let (tx, tv, msx, msv, stats) = run_gpu_pair(&ctx, &proj, 120, VbdGpuConfig::default());
        println!(
            "\n[3. knee_actuator_preset (120f)] nodes={} col={} hubs={} | XPBD {:.1} ms/f vs VBD {:.1} ms/f ({:.2}x)\n  XPBD: bend={:+.2}° cloth={:.1} seam={:.1} SF={:.2} contacts={} xsec={}\n  VBD : bend={:+.2}° cloth={:.1} seam={:.1} SF={:.2} contacts={} xsec={}",
            stats.0,
            stats.1,
            stats.2,
            msx,
            msv,
            msx / msv.max(1e-6),
            tx.bend_angle_deg,
            tx.max_cloth_tension_n_per_cm,
            tx.max_seam_tension_n_per_cm,
            tx.overall_safety_factor,
            tx.contact_count,
            tx.intersection_count,
            tv.bend_angle_deg,
            tv.max_cloth_tension_n_per_cm,
            tv.max_seam_tension_n_per_cm,
            tv.overall_safety_factor,
            tv.contact_count,
            tv.intersection_count,
        );
    }

    // 4. Optimized 50 cm lifting arm @ (50, 50) kPa (multi-lens + 3-way seams + 2 Box-X patches!)
    {
        let mut proj = load_sample("samples/lifting_arm_50cm_modelA_optimized.json");
        for ch in &mut proj.chambers {
            ch.sealed = false;
            ch.pressure_kpa = 50.0;
        }
        proj.sim_settings.true_time_dynamics = false;
        let (tx, tv, msx, msv, stats) = run_gpu_pair(&ctx, &proj, 100, VbdGpuConfig::default());
        let lx = tx.weights.first().map(|w| w.lift_cm).unwrap_or(0.0);
        let lv = tv.weights.first().map(|w| w.lift_cm).unwrap_or(0.0);
        println!(
            "\n[4. lifting_arm_50cm_modelA_opt @ (50,50)] nodes={} col={} hubs={} | XPBD {:.1} ms/f vs VBD {:.1} ms/f ({:.2}x)\n  XPBD: lift={:+.2}cm bend={:+.1}° SF={:.2} (c={:.2},s={:.2}) xsec={}\n  VBD : lift={:+.2}cm bend={:+.1}° SF={:.2} (c={:.2},s={:.2}) xsec={}",
            stats.0,
            stats.1,
            stats.2,
            msx,
            msv,
            msx / msv.max(1e-6),
            lx,
            tx.bend_angle_deg,
            tx.overall_safety_factor,
            tx.cloth_safety_factor,
            tx.seam_safety_factor,
            tx.intersection_count,
            lv,
            tv.bend_angle_deg,
            tv.overall_safety_factor,
            tv.cloth_safety_factor,
            tv.seam_safety_factor,
            tv.intersection_count,
        );
    }

    // 5. Simple pillow + 50 N coupled press plate (verifies floor + press plate + sealed/regulated contact)
    {
        let mut proj = create_simple_pillow_preset();
        proj.sim_settings.press_plate_enabled = true;
        proj.sim_settings.press_plate_load_n = 50.0;
        let (tx, tv, msx, msv, stats) = run_gpu_pair(&ctx, &proj, 100, VbdGpuConfig::default());
        println!(
            "\n[5. pillow + 50N press plate] nodes={} col={} | XPBD {:.1} ms/f vs VBD {:.1} ms/f ({:.2}x)\n  XPBD: plate_y={:.2}cm F={:.1}N cloth={:.2} seam={:.2} SF={:.2} xsec={}\n  VBD : plate_y={:.2}cm F={:.1}N cloth={:.2} seam={:.2} SF={:.2} xsec={}",
            stats.0,
            stats.1,
            msx,
            msv,
            msx / msv.max(1e-6),
            tx.press_plate_y * 100.0,
            tx.plate_force_n,
            tx.max_cloth_tension_n_per_cm,
            tx.max_seam_tension_n_per_cm,
            tx.overall_safety_factor,
            tx.intersection_count,
            tv.press_plate_y * 100.0,
            tv.plate_force_n,
            tv.max_cloth_tension_n_per_cm,
            tv.max_seam_tension_n_per_cm,
            tv.overall_safety_factor,
            tv.intersection_count,
        );
    }

    // 6. Fine 1.0 cm mesh tube.json (~2800 vertices — large mesh multi-WG scaling!)
    {
        let mut proj = load_sample("samples/tube.json");
        proj.sim_settings.mesh_resolution_cm = 1.0;
        let (tx, tv, msx, msv, stats) = run_gpu_pair(&ctx, &proj, 80, VbdGpuConfig::default());
        let vx = tx.volumes[0].volume_liters;
        let vv = tv.volumes[0].volume_liters;
        println!(
            "\n[6. tube.json 1.0cm FINE] nodes={} col={} | XPBD {:.1} ms/f vs VBD {:.1} ms/f ({:.2}x)\n  XPBD: V={:.4}L cloth={:.2} seam={:.2} SF={:.2} xsec={}\n  VBD : V={:.4}L cloth={:.2} seam={:.2} SF={:.2} xsec={} (ΔV={:+.2}%)",
            stats.0,
            stats.1,
            msx,
            msv,
            msx / msv.max(1e-6),
            vx,
            tx.max_cloth_tension_n_per_cm,
            tx.max_seam_tension_n_per_cm,
            tx.overall_safety_factor,
            tx.intersection_count,
            vv,
            tv.max_cloth_tension_n_per_cm,
            tv.max_seam_tension_n_per_cm,
            tv.overall_safety_factor,
            tv.intersection_count,
            (vv - vx) / vx * 100.0,
        );
    }

    // 7. knee_v2.json (multi-chamber contact + bends)
    {
        let proj = load_sample("samples/knee_v2.json");
        let (tx, tv, msx, msv, stats) = run_gpu_pair(&ctx, &proj, 100, VbdGpuConfig::default());
        println!(
            "\n[7. knee_v2.json] nodes={} col={} hubs={} | XPBD {:.1} ms/f vs VBD {:.1} ms/f ({:.2}x)\n  XPBD: bend={:+.2}° cloth={:.1} seam={:.1} SF={:.2} xsec={}\n  VBD : bend={:+.2}° cloth={:.1} seam={:.1} SF={:.2} xsec={}",
            stats.0,
            stats.1,
            stats.2,
            msx,
            msv,
            msx / msv.max(1e-6),
            tx.bend_angle_deg,
            tx.max_cloth_tension_n_per_cm,
            tx.max_seam_tension_n_per_cm,
            tx.overall_safety_factor,
            tx.intersection_count,
            tv.bend_angle_deg,
            tv.max_cloth_tension_n_per_cm,
            tv.max_seam_tension_n_per_cm,
            tv.overall_safety_factor,
            tv.intersection_count,
        );
    }
}
