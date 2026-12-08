//! Tests owned by the solver plan branch for `contact` (see docs/solver_plans/).

use crate::model::geometry::*;
use crate::model::presets::{SEAM_COLORS, create_knee_actuator_preset};
use crate::model::types::*;
use crate::sim::contact::{closest_point_on_triangle, enforcement_thickness_m};
use crate::sim::mesher::SimMesh;
use crate::sim::solver::STAB_BACKTRACK;
use crate::sim::{
    GpuContext, GpuInflatableSolver, InflatableSolver, RenderVisualParams, SimTelemetry,
};

const DT: f64 = 1.0 / 60.0;
const BALANCED: (usize, usize) = (36, 2);

fn base_project(name: &str, pieces: Vec<PatternPiece>, seams: Vec<Seam>) -> InflatableProject {
    let mut mat = fabric_presets()[0].clone();
    mat.weft_stiffness_ratio = Some(1.0);
    mat.orthotropic_enabled = Some(true);
    mat.warp_crimp_pct = None;
    mat.weft_crimp_pct = None;
    mat.toe_stiffness_ratio = None;
    InflatableProject {
        version: 1,
        name: name.into(),
        description: None,
        material: mat,
        chambers: Vec::new(),
        pieces,
        seams,
        weights: Vec::new(),
        sim_settings: SimSettings {
            contact_enabled: true,
            floor_enabled: false,
            press_plate_enabled: false,
            gravity_enabled: false,
            stabilize_base: false,
            mesh_resolution_cm: 2.0,
            ..SimSettings::default()
        },
        snap_to_grid: false,
        grid_size_cm: 1.0,
        global_lock_seam_lengths: false,
        default_seam_allowance_cm: default_seam_allowance_cm(),
        show_seam_allowance: true,
    }
}

fn seam(id: &str, a: (&str, usize, bool), b: (&str, usize, bool)) -> Seam {
    let member = |(piece, side, reverse): (&str, usize, bool)| SeamMember {
        piece_id: piece.into(),
        kind: SeamMemberKind::Boundary,
        side_index: Some(side),
        internal_line_id: None,
        reverse,
    };
    Seam {
        id: id.into(),
        name: id.into(),
        color: SEAM_COLORS[0].into(),
        lock_length: false,
        members: vec![member(a), member(b)],
        fold_hint: SeamFoldHint::Auto,
        construction: SeamConstruction::Auto,
    }
}

fn cylinder_piece(id: &str, r_cm: f64, len_cm: f64, chamber: Option<i32>) -> PatternPiece {
    let mut p = create_rectangle_piece(
        Some(id),
        id,
        2.0 * std::f64::consts::PI * r_cm,
        len_cm,
        0.0,
        0.0,
        chamber,
        None,
    );
    p.init3d = Some(Init3DHint::Cylinder {
        radius_cm: r_cm,
        origin_cm: [0.0, -len_cm * 0.5, 0.0],
        angle_offset_rad: 0.0,
        y_sign: 1,
        normal_outward: true,
    });
    p
}

fn plane_piece(id: &str, w_cm: f64, h_cm: f64, y_cm: f64) -> PatternPiece {
    let mut p = create_rectangle_piece(Some(id), id, w_cm, h_cm, 0.0, 0.0, None, None);
    p.init3d = Some(Init3DHint::Plane {
        origin_cm: [-w_cm * 0.5, y_cm, h_cm * 0.5],
        axis_x: [1.0, 0.0, 0.0],
        axis_y: [0.0, 0.0, -1.0],
        flip_normal: false,
    });
    p
}

/// Bladder (R1 = 10 cm, closed, 20 kPa) inside an open sleeve (R2 = 10.5 cm). Both walls are
/// linear woven fabric with `E_θ = 20 N/mm`, so the free bladder would grow ~10% and is held
/// back by the sleeve over the sleeve's 30 cm length.
fn concentric_tubes_project() -> InflatableProject {
    const R1: f64 = 10.0;
    const L1: f64 = 40.0;
    let inner = cylinder_piece("inner", R1, L1, Some(1));
    let outer = cylinder_piece("outer", 10.5, 30.0, None);
    let cap = |id: &str, y: f64, ax_y: [f64; 3], off_y: f64| {
        let mut c = create_circle_piece(Some(id), id, R1, 32, 140.0, off_y, Some(1), None);
        c.init3d = Some(Init3DHint::Plane {
            origin_cm: [0.0, y, 0.0],
            axis_x: [0.0, 0.0, 1.0],
            axis_y: ax_y,
            flip_normal: false,
        });
        c
    };
    let top = cap("top", L1 * 0.5, [1.0, 0.0, 0.0], 40.0);
    let bot = cap("bot", -L1 * 0.5, [-1.0, 0.0, 0.0], 0.0);
    let seams = vec![
        seam("s_in", ("inner", 1, false), ("inner", 3, true)),
        seam("s_out", ("outer", 1, false), ("outer", 3, true)),
        seam("s_top", ("inner", 2, false), ("top", 0, true)),
        seam("s_bot", ("inner", 0, false), ("bot", 0, true)),
    ];
    let mut proj = base_project("Concentric Tubes", vec![inner, outer, top, bot], seams);
    proj.material.tensile_stiffness_n_per_mm = 20.0;
    // Friction holds the free sleeve axially; it does not enter the static radial balance.
    proj.material.contact_friction = Some(0.3);
    proj.chambers = vec![Chamber::new(1, "Bladder", 20.0, "#2563EB")];
    proj
}

struct TubeMetrics {
    gap_m: f64,
    d_m: f64,
    p_contact_kpa: f64,
    p_analytic_kpa: f64,
    r_inner_cm: f64,
    eps_theta: f64,
    lambda_z: f64,
}

fn tube_metrics(
    mesh: &SimMesh,
    mat: &FabricMaterial,
    pos: &[f64],
    f_contact: &[[f64; 3]],
    p_in_kpa: f64,
) -> TubeMetrics {
    let (ri, ro) = (&mesh.piece_ranges[0], &mesh.piece_ranges[1]);
    let p3 = |i: usize| [pos[i * 3], pos[i * 3 + 1], pos[i * 3 + 2]];
    let n_in = (ri.vert_end - ri.vert_start) as f64;
    let (mut cx, mut cy, mut cz) = (0.0, 0.0, 0.0);
    for i in ri.vert_start..ri.vert_end {
        let p = p3(i);
        cx += p[0] / n_in;
        cy += p[1] / n_in;
        cz += p[2] / n_in;
    }
    let half_band = 0.04;
    let band: Vec<usize> = (ri.vert_start..ri.vert_end)
        .filter(|&i| (pos[i * 3 + 1] - cy).abs() < half_band)
        .collect();

    let outer_tris: Vec<usize> = (ro.tri_start..ro.tri_end).collect();
    let (mut gap_sum, mut r_sum, mut f_rad, mut area) = (0.0, 0.0, 0.0, 0.0);
    for &i in &band {
        let p = p3(i);
        let (dx, dz) = (p[0] - cx, p[2] - cz);
        let r = dx.hypot(dz);
        r_sum += r;
        let mut best = f64::INFINITY;
        for &t in &outer_tris {
            let (a, b, c) = (
                p3(mesh.triangles[t * 3]),
                p3(mesh.triangles[t * 3 + 1]),
                p3(mesh.triangles[t * 3 + 2]),
            );
            let (qx, qy, qz, ..) = closest_point_on_triangle(
                p[0], p[1], p[2], a[0], a[1], a[2], b[0], b[1], b[2], c[0], c[1], c[2],
            );
            best =
                best.min(((p[0] - qx).powi(2) + (p[1] - qy).powi(2) + (p[2] - qz).powi(2)).sqrt());
        }
        gap_sum += best;
        let f = f_contact[i];
        f_rad += -(f[0] * dx + f[2] * dz) / r;
        area += mesh.vert_area[i];
    }
    let nb = band.len() as f64;
    let r_inner = r_sum / nb;

    let (mut eps_sum, mut lz_sum, mut nt) = (0.0, 0.0, 0usize);
    for t in ri.tri_start..ri.tri_end {
        let (i0, i1, i2) = (
            mesh.triangles[t * 3],
            mesh.triangles[t * 3 + 1],
            mesh.triangles[t * 3 + 2],
        );
        let yc = (pos[i0 * 3 + 1] + pos[i1 * 3 + 1] + pos[i2 * 3 + 1]) / 3.0;
        if (yc - cy).abs() >= half_band {
            continue;
        }
        let (a, b, c) = (p3(i0), p3(i1), p3(i2));
        let e1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let e2 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        let m = &mesh.tri_inv_dm[t * 4..t * 4 + 4];
        let col = |j0: usize, j1: usize| {
            let v = [
                e1[0] * m[j0] + e2[0] * m[j1],
                e1[1] * m[j0] + e2[1] * m[j1],
                e1[2] * m[j0] + e2[2] * m[j1],
            ];
            (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt()
        };
        eps_sum += col(0, 2) - 1.0;
        lz_sum += col(1, 3);
        nt += 1;
    }
    let eps_theta = eps_sum / nt as f64;
    let lambda_z = lz_sum / nt as f64;
    let e_theta = crate::sim::materials::e_warp_of(mat) * mat.weft_ratio();
    let p_analytic_pa = p_in_kpa * 1e3 - e_theta * eps_theta / (lambda_z * r_inner);

    TubeMetrics {
        gap_m: gap_sum / nb,
        d_m: enforcement_thickness_m(mat, mesh.avg_edge_length_m.max(1e-5)),
        // Pressure acts on the deformed area: rest area × (1 + ε_θ) · λ_z.
        p_contact_kpa: f_rad / (area * (1.0 + eps_theta) * lambda_z) * 1e-3,
        p_analytic_kpa: p_analytic_pa * 1e-3,
        r_inner_cm: r_inner * 100.0,
        eps_theta,
        lambda_z,
    }
}

fn check_tubes(label: &str, m: &TubeMetrics, max_isect: usize) {
    println!(
        "[Concentric Tubes {label}] r1={:.2}cm eps_θ={:.2}% λz={:.4} gap={:.3}mm (d={:.3}mm) p_c={:.2}kPa (analytic {:.2}kPa) max_isect={max_isect}",
        m.r_inner_cm,
        m.eps_theta * 100.0,
        m.lambda_z,
        m.gap_m * 1e3,
        m.d_m * 1e3,
        m.p_contact_kpa,
        m.p_analytic_kpa
    );
    assert_eq!(max_isect, 0, "{label}: layers crossed");
    assert!(
        (m.gap_m - m.d_m).abs() <= 0.10 * m.d_m,
        "{label}: gap {:.3} mm vs d {:.3} mm",
        m.gap_m * 1e3,
        m.d_m * 1e3
    );
    assert!(
        (m.p_contact_kpa - m.p_analytic_kpa).abs() <= 0.10 * m.p_analytic_kpa,
        "{label}: contact pressure {:.2} kPa vs analytic {:.2} kPa",
        m.p_contact_kpa,
        m.p_analytic_kpa
    );
}

const TUBE_FRAMES: usize = 300;

#[test]
fn contact_concentric_tubes_cpu() {
    let proj = concentric_tubes_project();
    let mut s = InflatableSolver::new(&proj);
    let mut max_isect = 0;
    for _ in 0..TUBE_FRAMES {
        s.step(DT, BALANCED.0, BALANCED.1);
        max_isect = max_isect.max(s.get_telemetry().intersection_count);
    }
    let p_in = s.get_telemetry().volumes[0].pressure_kpa;
    let m = tube_metrics(
        &s.mesh,
        &proj.material,
        &s.positions,
        &s.vert_contact_force,
        p_in,
    );
    check_tubes("CPU", &m, max_isect);
}

#[test]
fn contact_concentric_tubes_gpu() {
    let Some(ctx) = GpuContext::new_headless() else {
        return;
    };
    let proj = concentric_tubes_project();
    let vis = RenderVisualParams::default();
    let mut g = GpuInflatableSolver::new(ctx, &proj);
    let mut max_isect = 0;
    for _ in 0..TUBE_FRAMES {
        g.step_sync(DT, BALANCED.0, BALANCED.1, vis);
        max_isect = max_isect.max(g.get_telemetry().intersection_count);
    }
    let p_in = g.get_telemetry().volumes[0].pressure_kpa;
    let pos = g.readback_positions();
    let f = g.readback_vert_contact_forces();
    let m = tube_metrics(&g.mesh, &proj.material, &pos, &f, p_in);
    check_tubes("GPU", &m, max_isect);
}

/// Three 30×30 cm sheets 1 cm apart on the floor under a 40 N press plate (no gravity), so each
/// of the two sheet–sheet interfaces carries exactly the plate force.
fn sheet_stack_project() -> InflatableProject {
    let pieces = (0..3)
        .map(|k| plane_piece(&format!("sheet{k}"), 30.0, 30.0, 1.0 * k as f64))
        .collect();
    let mut proj = base_project("Sheet Stack", pieces, Vec::new());
    proj.sim_settings.floor_enabled = true;
    proj.sim_settings.press_plate_enabled = true;
    proj.sim_settings.press_plate_load_n = 40.0;
    proj.sim_settings.mesh_resolution_cm = 2.5;
    proj
}

fn check_stack(label: &str, tel: &SimTelemetry, plate_force_n: f64, max_isect: usize) {
    let per_interface = tel.total_contact_force_n / 2.0;
    println!(
        "[Sheet Stack {label}] plate={plate_force_n:.2}N contact_total={:.2}N per_interface={per_interface:.2}N contacts={} pen={:.3}mm max_isect={max_isect}",
        tel.total_contact_force_n, tel.contact_count, tel.max_penetration_mm
    );
    assert_eq!(max_isect, 0, "{label}: sheets crossed");
    assert!(
        plate_force_n > 30.0,
        "{label}: plate not loaded ({plate_force_n:.2} N)"
    );
    assert!(
        (per_interface - plate_force_n).abs() <= 0.02 * plate_force_n,
        "{label}: interface force {per_interface:.2} N vs plate {plate_force_n:.2} N"
    );
}

const STACK_FRAMES: usize = 240;

#[test]
fn contact_sheet_stack_press_plate_cpu() {
    let proj = sheet_stack_project();
    let mut s = InflatableSolver::new(&proj);
    let mut max_isect = 0;
    for _ in 0..STACK_FRAMES {
        s.step(DT, BALANCED.0, BALANCED.1);
        max_isect = max_isect.max(s.get_telemetry().intersection_count);
    }
    check_stack("CPU", &s.get_telemetry(), s.last_plate_force_n, max_isect);
}

#[test]
fn contact_sheet_stack_press_plate_gpu() {
    let Some(ctx) = GpuContext::new_headless() else {
        return;
    };
    let proj = sheet_stack_project();
    let vis = RenderVisualParams::default();
    let mut g = GpuInflatableSolver::new(ctx, &proj);
    let mut max_isect = 0;
    for _ in 0..STACK_FRAMES {
        g.step_sync(DT, BALANCED.0, BALANCED.1, vis);
        max_isect = max_isect.max(g.get_telemetry().intersection_count);
    }
    check_stack("GPU", &g.get_telemetry(), g.last_plate_force_n, max_isect);
}

/// A 16 cm sheet curled into an open R = 3 cm cylinder and flattened by a 60 N press plate, which
/// pinches it into two tight folds where the sheet lies on itself.
#[test]
fn contact_pinched_fold_balanced_cpu() {
    let mut sheet = create_rectangle_piece(Some("fold"), "fold", 16.0, 30.0, 0.0, 0.0, None, None);
    sheet.init3d = Some(Init3DHint::Cylinder {
        radius_cm: 3.0,
        origin_cm: [0.0, 3.5, -15.0],
        angle_offset_rad: 0.0,
        y_sign: 1,
        normal_outward: true,
    });
    let mut proj = base_project("Pinched Fold", vec![sheet], Vec::new());
    proj.sim_settings.floor_enabled = true;
    proj.sim_settings.press_plate_enabled = true;
    proj.sim_settings.press_plate_load_n = 60.0;
    proj.sim_settings.gravity_enabled = true;
    proj.sim_settings.mesh_resolution_cm = 1.5;
    let mut s = InflatableSolver::new(&proj);
    let h0 = s.press_plate_y - s.floor_y;
    let mut max_isect = 0;
    for _ in 0..240 {
        s.step(DT, BALANCED.0, BALANCED.1);
        max_isect = max_isect.max(s.get_telemetry().intersection_count);
    }
    let tel = s.get_telemetry();
    let h = s.press_plate_y - s.floor_y;
    println!(
        "[Pinched Fold] plate gap {:.2}cm -> {:.2}cm contacts={} F={:.1}N pen={:.3}mm max_isect={max_isect}",
        h0 * 100.0,
        h * 100.0,
        tel.contact_count,
        tel.total_contact_force_n,
        tel.max_penetration_mm
    );
    assert!(
        h < 0.35 * h0,
        "fold was not pinched flat: {:.2} cm",
        h * 100.0
    );
    assert!(
        tel.contact_count > 0,
        "pinched fold produced no self-contact"
    );
    assert_eq!(max_isect, 0, "pinched fold crossed itself");
}

#[test]
fn contact_gpu_knee_bit_determinism() {
    let proj = create_knee_actuator_preset();
    let vis = RenderVisualParams::default();
    let run = || {
        let ctx = GpuContext::new_headless()?;
        let mut g = GpuInflatableSolver::new(ctx, &proj);
        for _ in 0..120 {
            g.step_sync(DT, BALANCED.0, BALANCED.1, vis);
        }
        Some(g.readback_positions())
    };
    let (Some(a), Some(b)) = (run(), run()) else {
        return;
    };
    assert_eq!(a.len(), b.len());
    let diff = a
        .iter()
        .zip(&b)
        .filter(|(x, y)| x.to_bits() != y.to_bits())
        .count();
    assert_eq!(
        diff,
        0,
        "{diff} of {} GPU coordinates differ between runs",
        a.len()
    );
}

fn assert_no_backtrack_after_startup(label: &str, proj: &InflatableProject) {
    let mut s = InflatableSolver::new(proj);
    for step in 1..=150 {
        s.step(DT, BALANCED.0, BALANCED.1);
        let flags = s.get_telemetry().stabilization_flags;
        assert!(
            step <= 24 || flags & STAB_BACKTRACK == 0,
            "{label}: STAB_BACKTRACK at step {step}"
        );
    }
}

#[test]
fn contact_no_backtrack_after_startup_tube_and_knee() {
    let raw = std::fs::read_to_string("samples/tube.json").expect("read samples/tube.json");
    let tube: InflatableProject = serde_json::from_str(&raw).expect("parse samples/tube.json");
    assert_no_backtrack_after_startup("tube.json", &tube);
    assert_no_backtrack_after_startup("knee", &create_knee_actuator_preset());
}

/// Frame-time benchmark against `main` (Balanced 36×2, 120 frames). Run explicitly under the GPU lock:
/// `flock /tmp/inflatacad-gpu.lock cargo test --release bench_knee_balanced_timing -- --ignored --nocapture`
#[test]
#[ignore]
fn bench_knee_balanced_timing() {
    const MAIN_CPU_MS: f64 = 76.336;
    const MAIN_GPU_MS: f64 = 45.476;
    let proj = create_knee_actuator_preset();
    let frames = 120usize;

    let mut cpu = InflatableSolver::new(&proj);
    let t0 = std::time::Instant::now();
    for _ in 0..frames {
        cpu.step(DT, BALANCED.0, BALANCED.1);
    }
    let cpu_ms = t0.elapsed().as_secs_f64() * 1000.0 / frames as f64;
    let tc = cpu.get_telemetry();
    println!(
        "[Bench Knee Balanced CPU] {cpu_ms:.3} ms/frame | tris={} bt={} isect={} contacts={} ogc_redet={} F={:.1}N Pmax={:.2}kPa pen={:.3}mm bend={:.2}°",
        tc.triangle_count,
        tc.backtrack_count,
        tc.intersection_count,
        tc.contact_count,
        cpu.ogc_redetect_count,
        tc.total_contact_force_n,
        tc.max_contact_pressure_kpa,
        tc.max_penetration_mm,
        tc.bend_angle_deg
    );
    assert!(
        cpu_ms <= 1.3 * MAIN_CPU_MS,
        "CPU {cpu_ms:.1} ms/frame > 1.3× main"
    );

    if let Some(ctx) = GpuContext::new_headless() {
        let vis = RenderVisualParams::default();
        let mut gpu = GpuInflatableSolver::new(ctx, &proj);
        gpu.step_sync(DT, BALANCED.0, BALANCED.1, vis);
        gpu.reset();
        let t1 = std::time::Instant::now();
        for _ in 0..frames {
            gpu.step_sync(DT, BALANCED.0, BALANCED.1, vis);
        }
        let gpu_ms = t1.elapsed().as_secs_f64() * 1000.0 / frames as f64;
        let tg = gpu.get_telemetry();
        println!(
            "[Bench Knee Balanced GPU sync] {gpu_ms:.3} ms/frame | tris={} bt={} isect={} contacts={} ogc_redet={} F={:.1}N Pmax={:.2}kPa pen={:.3}mm bend={:.2}°",
            tg.triangle_count,
            tg.backtrack_count,
            tg.intersection_count,
            tg.contact_count,
            gpu.ogc_redetect_count,
            tg.total_contact_force_n,
            tg.max_contact_pressure_kpa,
            tg.max_penetration_mm,
            tg.bend_angle_deg
        );
        assert!(
            gpu_ms <= 1.3 * MAIN_GPU_MS,
            "GPU {gpu_ms:.1} ms/frame > 1.3× main"
        );
    }
}
