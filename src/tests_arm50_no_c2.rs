use crate::model::storage::parse_project_json;
use crate::model::types::InflatableProject;
use crate::model::validation::validate_project;
use crate::sim::{GpuContext, GpuInflatableSolver, InflatableSolver, RenderVisualParams};

const SAMPLES: [&str; 3] = [
    "samples/lifting_arm_50cm_modelA_optimized.json",
    "samples/lifting_arm_50cm_modelB_optimized.json",
    "samples/50cm_2-chamber_lifting_arm_70d_optimized.json",
];

fn load(path: &str) -> InflatableProject {
    let s = std::fs::read_to_string(path).unwrap();
    parse_project_json(&s).unwrap()
}

fn remove_c2(base: &InflatableProject) -> InflatableProject {
    let mut p = base.clone();
    let lens_ids: Vec<String> = p
        .pieces
        .iter()
        .filter(|pc| pc.id.starts_with("arm_bottom_lens"))
        .map(|pc| pc.id.clone())
        .collect();
    p.pieces.retain(|pc| !lens_ids.contains(&pc.id));
    for pc in &mut p.pieces {
        if pc.chamber_in == Some(2) {
            pc.chamber_in = None;
        }
        if pc.chamber_out == Some(2) {
            pc.chamber_out = None;
        }
    }
    for s in &mut p.seams {
        s.members.retain(|m| !lens_ids.contains(&m.piece_id));
    }
    p.seams.retain(|s| s.members.len() >= 2);
    p.chambers.retain(|c| c.id != 2);
    p
}

fn prep(base: &InflatableProject, p1: f64, p2: f64, sealed_ui: bool) -> InflatableProject {
    let mut p = base.clone();
    for w in &mut p.weights {
        w.enabled = false;
    }
    for ch in &mut p.chambers {
        if ch.id == 1 {
            ch.pressure_kpa = p1;
            ch.sealed = if sealed_ui { ch.sealed } else { false };
        } else if ch.id == 2 {
            ch.pressure_kpa = p2;
            ch.sealed = if sealed_ui { ch.sealed } else { false };
        }
    }
    if !sealed_ui {
        p.sim_settings.true_time_dynamics = false;
    }
    p
}

fn centroid(pos: &[f64], a: usize, b: usize) -> [f64; 3] {
    let mut c = [0.0; 3];
    for v in a..b {
        for k in 0..3 {
            c[k] += pos[v * 3 + k];
        }
    }
    let n = (b - a) as f64;
    [c[0] / n, c[1] / n, c[2] / n]
}

fn run(ctx: &GpuContext, label: &str, proj: &InflatableProject, frames: usize) {
    let issues = validate_project(proj);
    let cpu = InflatableSolver::new(proj);
    let range = |id: &str| {
        let r = cpu
            .mesh
            .piece_ranges
            .iter()
            .find(|r| r.piece_id == id)
            .unwrap();
        (r.vert_start, r.vert_end)
    };
    let (ta, tb) = range("arm_tip_cap");
    let (ra, rb) = range("arm_root_cap");
    let mut gpu = GpuInflatableSolver::new(ctx.clone(), proj);
    let vis = RenderVisualParams::default();
    let p0 = gpu.readback_positions();
    let tip0 = centroid(&p0, ta, tb);
    let root0 = centroid(&p0, ra, rb);
    let ang = |t: [f64; 3], r: [f64; 3]| (t[1] - r[1]).atan2(t[0] - r[0]).to_degrees();
    let a0 = ang(tip0, root0);
    let mut line = String::new();
    for f in 1..=frames {
        gpu.step_sync(1.0 / 60.0, 36, 2, vis);
        if f % (frames / 4) == 0 {
            let pos = gpu.readback_positions();
            let tip = centroid(&pos, ta, tb);
            let root = centroid(&pos, ra, rb);
            let tel = gpu.get_telemetry();
            let pr: Vec<String> = tel
                .volumes
                .iter()
                .map(|c| {
                    format!(
                        "C{}={:.1}kPa {:.2}L",
                        c.chamber_id, c.pressure_kpa, c.volume_liters
                    )
                })
                .collect();
            line += &format!(
                "\n    f{f:4}: tip dy={:+6.2}cm angle={:+6.2}° contacts={} F={:.1}N isect={} [{}]",
                (tip[1] - tip0[1]) * 100.0,
                ang(tip, root) - a0,
                tel.contact_count,
                tel.total_contact_force_n,
                tel.intersection_count,
                pr.join(" ")
            );
        }
    }
    println!("  {label} (val_issues={}){line}", issues.len());
}

#[test]
#[ignore]
fn arm50_no_c2_fold_direction() {
    let ctx = crate::tests::test_gpu().expect("headless GPU");
    let frames: usize = std::env::var("FRAMES")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(600);
    for path in SAMPLES {
        let base = load(path);
        println!("\n=== {path}");
        let only_removed = std::env::var("ONLY_REMOVED").is_ok();
        for p1 in [20.0, 50.0] {
            if !only_removed {
                run(
                    &ctx,
                    &format!("C1={p1} C2=0 vented     "),
                    &prep(&base, p1, 0.0, false),
                    frames,
                );
                run(
                    &ctx,
                    &format!("C1={p1} C2=0 sealed(UI) "),
                    &prep(&base, p1, 0.0, true),
                    frames,
                );
            }
            let rm = prep(&remove_c2(&base), p1, 0.0, false);
            run(&ctx, &format!("C1={p1} C2 removed      "), &rm, frames);
            let mut nc = rm.clone();
            nc.sim_settings.contact_enabled = false;
            run(
                &ctx,
                &format!("C1={p1} C2 removed, no contact"),
                &nc,
                frames,
            );
        }
    }
}

fn contact_breakdown(ctx: &GpuContext, label: &str, proj: &InflatableProject, frames: usize) {
    let cpu = InflatableSolver::new(proj);
    let mesh = &cpu.mesh;
    let mut gpu = GpuInflatableSolver::new(ctx.clone(), proj);
    let vis = RenderVisualParams::default();
    let (ta, tb) = {
        let r = mesh
            .piece_ranges
            .iter()
            .find(|r| r.piece_id == "arm_tip_cap")
            .unwrap();
        (r.vert_start, r.vert_end)
    };
    let p0 = gpu.readback_positions();
    let tip0 = centroid(&p0, ta, tb);
    println!("\n  {label}");
    for f in 1..=frames {
        gpu.step_sync(1.0 / 60.0, 36, 2, vis);
        if [2, 5, 10, 20, 40, 80, frames].contains(&f) {
            let pos = gpu.readback_positions();
            let tip = centroid(&pos, ta, tb);
            let cf = gpu.readback_vert_contact_forces();
            let mut s = String::new();
            for r in &mesh.piece_ranges {
                let mut fx = [0.0; 3];
                let mut mag = 0.0;
                let mut cnt = 0;
                let mut cen = [0.0; 3];
                for v in r.vert_start..r.vert_end {
                    let m = (cf[v][0].powi(2) + cf[v][1].powi(2) + cf[v][2].powi(2)).sqrt();
                    if m > 1e-6 {
                        cnt += 1;
                        mag += m;
                        for k in 0..3 {
                            fx[k] += cf[v][k];
                            cen[k] += pos[v * 3 + k] * m;
                        }
                    }
                }
                if mag > 0.5 {
                    s += &format!(
                        "\n        {:<20} n={:3} |F|={:6.1}N  F=({:+6.1},{:+6.1},{:+6.1}) at=({:5.1},{:5.1},{:5.1})cm",
                        r.piece_id,
                        cnt,
                        mag,
                        fx[0],
                        fx[1],
                        fx[2],
                        cen[0] / mag * 100.0,
                        cen[1] / mag * 100.0,
                        cen[2] / mag * 100.0
                    );
                }
            }
            println!(
                "    f{f:4}: tip dy={:+6.2}cm{s}",
                (tip[1] - tip0[1]) * 100.0
            );
        }
    }
}

#[test]
#[ignore]
fn arm50_contact_breakdown() {
    let ctx = crate::tests::test_gpu().expect("headless GPU");
    let base = load(SAMPLES[1]);
    contact_breakdown(
        &ctx,
        "B C1=20 C2 removed",
        &prep(&remove_c2(&base), 20.0, 0.0, false),
        300,
    );
    contact_breakdown(
        &ctx,
        "B C1=20 C2=0 vented",
        &prep(&base, 20.0, 0.0, false),
        300,
    );
}

fn remove_patches(base: &InflatableProject) -> InflatableProject {
    let mut p = base.clone();
    let ids: Vec<String> = p
        .pieces
        .iter()
        .filter(|pc| pc.id.starts_with("patch_"))
        .map(|pc| pc.id.clone())
        .collect();
    p.pieces.retain(|pc| !ids.contains(&pc.id));
    p.seams
        .retain(|s| !s.members.iter().any(|m| ids.contains(&m.piece_id)));
    for pc in &mut p.pieces {
        pc.internal_lines.clear();
    }
    p
}

#[test]
#[ignore]
fn arm50_no_c2_no_patches() {
    let ctx = crate::tests::test_gpu().expect("headless GPU");
    for path in SAMPLES {
        let base = load(path);
        println!("\n=== {path}");
        let np = prep(&remove_patches(&remove_c2(&base)), 20.0, 0.0, false);
        run(&ctx, "C1=20 C2 removed, patches removed", &np, 600);
        let full_np = prep(&remove_patches(&base), 20.0, 0.0, false);
        run(&ctx, "C1=20 C2=0 vented, patches removed", &full_np, 600);
    }
    let b = prep(
        &remove_patches(&remove_c2(&load(SAMPLES[1]))),
        20.0,
        0.0,
        false,
    );
    contact_breakdown(&ctx, "B C1=20 C2 removed, patches removed", &b, 300);
}

const GUSSET_SEGS: usize = 16;

/// Arches both pocket walls' hinge edges by `w/2` and sews a lens gusset of width `w` between them.
fn add_hinge_gusset(base: &InflatableProject, w_cm: f64) -> InflatableProject {
    use crate::model::geometry::create_lens_piece;
    use crate::model::types::{
        Init3DHint, PatternVertex, Seam, SeamConstruction, SeamFoldHint, SeamMember, SeamMemberKind,
    };
    let mut p = base.clone();
    let half = 0.5 * w_cm;
    let mut zh = 0.0;
    let mut wall_pos = [[0.0; 3]; 2];
    for (k, id) in ["arm_prox_wall", "arm_dist_wall"].iter().enumerate() {
        let wall = p.pieces.iter_mut().find(|pc| pc.id == *id).unwrap();
        zh = wall.vertices[1].x;
        let arch: Vec<PatternVertex> = (1..GUSSET_SEGS)
            .map(|i| {
                let t = i as f64 / GUSSET_SEGS as f64;
                let x = -zh + 2.0 * zh * t;
                let y = -half * (std::f64::consts::PI * t).sin();
                PatternVertex {
                    id: format!("{id}_h{i}"),
                    x: (x * 1e4).round() / 1e4,
                    y: (y * 1e4).round() / 1e4,
                    is_anchor: false,
                }
            })
            .collect();
        wall.vertices.splice(1..1, arch);
        if let Some(Init3DHint::Plane { origin_cm, .. }) = &wall.init3d {
            wall_pos[k] = *origin_cm;
        }
    }
    let mut g = create_lens_piece(
        Some("arm_hinge_gusset"),
        "Pocket Hinge Gusset (C2/C1)",
        2.0 * zh,
        w_cm,
        GUSSET_SEGS,
        60.0,
        16.0,
        Some(2),
        Some(1),
    );
    g.init3d = Some(Init3DHint::Plane {
        origin_cm: [0.5 * (wall_pos[0][0] + wall_pos[1][0]), wall_pos[0][1], 0.0],
        axis_x: [0.0, 0.0, 1.0],
        axis_y: [1.0, 0.0, 0.0],
        flip_normal: false,
    });
    p.pieces.push(g);
    let color = p
        .seams
        .iter()
        .find(|s| s.id == "s_pocket_hinge")
        .unwrap()
        .color
        .clone();
    p.seams.retain(|s| s.id != "s_pocket_hinge");
    let mem = |pid: &str, side: usize, reverse: bool| SeamMember {
        piece_id: pid.into(),
        kind: SeamMemberKind::Boundary,
        side_index: Some(side),
        internal_line_id: None,
        reverse,
    };
    p.seams.push(Seam {
        id: "s_gusset_prox".into(),
        name: "Hinge Gusset - Proximal Wall Seam".into(),
        members: vec![
            mem("arm_hinge_gusset", 0, false),
            mem("arm_prox_wall", 0, true),
        ],
        lock_length: false,
        color: color.clone(),
        fold_hint: SeamFoldHint::Auto,
        construction: SeamConstruction::Auto,
        symmetry: crate::model::types::SeamSymmetryMode::Off,
    });
    p.seams.push(Seam {
        id: "s_gusset_dist".into(),
        name: "Hinge Gusset - Distal Wall Seam".into(),
        members: vec![
            mem("arm_dist_wall", 0, false),
            mem("arm_hinge_gusset", 1, true),
        ],
        lock_length: false,
        color,
        fold_hint: SeamFoldHint::Auto,
        construction: SeamConstruction::Auto,
        symmetry: crate::model::types::SeamSymmetryMode::Off,
    });
    p
}

fn seam_mismatch_pct(p: &InflatableProject) -> f64 {
    use crate::model::geometry::get_seam_member_length;
    let mut worst = 0.0_f64;
    for s in &p.seams {
        let ls: Vec<f64> = s
            .members
            .iter()
            .filter_map(|m| {
                p.pieces
                    .iter()
                    .find(|pc| pc.id == m.piece_id)
                    .map(|pc| get_seam_member_length(pc, m))
            })
            .collect();
        let mn = ls.iter().cloned().fold(f64::INFINITY, f64::min);
        let mx = ls.iter().cloned().fold(0.0, f64::max);
        if ls.len() >= 2 && mn > 1e-9 {
            worst = worst.max((mx - mn) / mn * 100.0);
        }
    }
    worst
}

fn loaded_point(ctx: &GpuContext, base: &InflatableProject, p1: f64, p2: f64) -> String {
    let mut p = base.clone();
    for ch in &mut p.chambers {
        ch.sealed = false;
        ch.pressure_kpa = if ch.id == 1 { p1 } else { p2 };
    }
    p.sim_settings.true_time_dynamics = false;
    let mut gpu = GpuInflatableSolver::new(ctx.clone(), &p);
    let vis = RenderVisualParams::default();
    for _ in 0..400 {
        gpu.step_sync(1.0 / 60.0, 36, 2, vis);
    }
    let t = gpu.get_telemetry();
    format!(
        "({p1:2.0},{p2:2.0}) SF={:.2} lift={:+.1}cm isect={}",
        t.overall_safety_factor,
        t.weights.first().map(|w| w.lift_cm).unwrap_or(0.0),
        t.intersection_count
    )
}

#[test]
#[ignore]
fn arm50_a_hinge_gusset_sweep() {
    let ctx = crate::tests::test_gpu().expect("headless GPU");
    let base = load(SAMPLES[0]);
    let widths: Vec<f64> = std::env::var("GUSSET_W")
        .map(|s| s.split(',').map(|x| x.parse().unwrap()).collect())
        .unwrap_or(vec![0.0, 1.0, 1.5, 2.0]);
    for w in widths {
        let proj = if w > 0.0 {
            add_hinge_gusset(&base, w)
        } else {
            base.clone()
        };
        let issues = validate_project(&proj);
        println!(
            "\n=== gusset w={w} cm | val_issues={} {:?} | mismatch={:.2}%",
            issues.len(),
            issues.iter().map(|i| &i.message).collect::<Vec<_>>(),
            seam_mismatch_pct(&proj)
        );
        for p1 in [20.0, 50.0] {
            run(
                &ctx,
                &format!("C1={p1} C2=0 vented, no weight"),
                &prep(&proj, p1, 0.0, false),
                600,
            );
            run(
                &ctx,
                &format!("C1={p1} C2=0 sealed, no weight"),
                &prep(&proj, p1, 0.0, true),
                600,
            );
        }
        let pts: Vec<String> = [
            (20.0, 0.0),
            (50.0, 0.0),
            (0.0, 50.0),
            (20.0, 50.0),
            (50.0, 50.0),
        ]
        .iter()
        .map(|&(a, b)| loaded_point(&ctx, &proj, a, b))
        .collect();
        println!("  2 kg payload: {}", pts.join(" | "));
        if let Ok(dir) = std::env::var("SAVE_DIR") {
            let mut out = proj.clone();
            out.name = format!("{} + {w} cm Hinge Gusset", base.name);
            let path = std::path::Path::new(&dir).join(format!("modelA_gusset_{w}cm.json"));
            crate::model::storage::save_project_file(&path, &out).unwrap();
        }
    }
}

#[test]
#[ignore]
fn arm50_a_gusset_contact_breakdown() {
    let ctx = crate::tests::test_gpu().expect("headless GPU");
    let base = load(SAMPLES[0]);
    contact_breakdown(
        &ctx,
        "A base C1=20 C2=0 vented",
        &prep(&base, 20.0, 0.0, false),
        300,
    );
    contact_breakdown(
        &ctx,
        "A gusset 2cm C1=20 C2=0 vented",
        &prep(&add_hinge_gusset(&base, 2.0), 20.0, 0.0, false),
        300,
    );
}

fn wall_section(ctx: &GpuContext, label: &str, proj: &InflatableProject, frames: usize) {
    let cpu = InflatableSolver::new(proj);
    let mesh = &cpu.mesh;
    let mut gpu = GpuInflatableSolver::new(ctx.clone(), proj);
    let vis = RenderVisualParams::default();
    let p0 = gpu.readback_positions();
    for _ in 0..frames {
        gpu.step_sync(1.0 / 60.0, 36, 2, vis);
    }
    let p1 = gpu.readback_positions();
    println!("\n  {label}: z≈0 section, (y, x) cm  initial -> final");
    for id in ["arm_prox_wall", "arm_hinge_gusset", "arm_dist_wall"] {
        let Some(r) = mesh.piece_ranges.iter().find(|r| r.piece_id == id) else {
            continue;
        };
        let mut pts: Vec<(f64, f64, f64, f64)> = (r.vert_start..r.vert_end)
            .filter(|&v| p0[v * 3 + 2].abs() < 0.008)
            .map(|v| {
                (
                    p0[v * 3 + 1] * 100.0,
                    p0[v * 3] * 100.0,
                    p1[v * 3 + 1] * 100.0,
                    p1[v * 3] * 100.0,
                )
            })
            .collect();
        pts.sort_by(|a, b| b.0.total_cmp(&a.0));
        let s: Vec<String> = pts
            .iter()
            .map(|p| format!("({:.1},{:.2})->({:.1},{:.2})", p.0, p.1, p.2, p.3))
            .collect();
        println!("    {id}: {}", s.join(" "));
    }
}

#[test]
#[ignore]
fn arm50_a_wall_section() {
    let ctx = crate::tests::test_gpu().expect("headless GPU");
    let base = load(SAMPLES[0]);
    wall_section(&ctx, "A base", &prep(&base, 20.0, 0.0, false), 300);
    wall_section(
        &ctx,
        "A gusset 2cm",
        &prep(&add_hinge_gusset(&base, 2.0), 20.0, 0.0, false),
        300,
    );
}

fn dump_section(ctx: &GpuContext, proj: &InflatableProject, frames: usize, out: &str) {
    use std::io::Write;
    let cpu = InflatableSolver::new(proj);
    let mesh = &cpu.mesh;
    let mut gpu = GpuInflatableSolver::new(ctx.clone(), proj);
    let vis = RenderVisualParams::default();
    let p0 = gpu.readback_positions();
    for _ in 0..frames {
        gpu.step_sync(1.0 / 60.0, 36, 2, vis);
    }
    let p1 = gpu.readback_positions();
    let mut f = std::fs::File::create(out).unwrap();
    writeln!(f, "piece,x0,y0,z0,x1,y1,z1").unwrap();
    for r in &mesh.piece_ranges {
        for v in r.vert_start..r.vert_end {
            writeln!(
                f,
                "{},{},{},{},{},{},{}",
                r.piece_id,
                p0[v * 3] * 100.0,
                p0[v * 3 + 1] * 100.0,
                p0[v * 3 + 2] * 100.0,
                p1[v * 3] * 100.0,
                p1[v * 3 + 1] * 100.0,
                p1[v * 3 + 2] * 100.0
            )
            .unwrap();
        }
    }
}

#[test]
#[ignore]
fn arm50_a_dump_sections() {
    let ctx = crate::tests::test_gpu().expect("headless GPU");
    let dir = std::env::var("SAVE_DIR").unwrap();
    let base = load(SAMPLES[0]);
    dump_section(
        &ctx,
        &prep(&base, 20.0, 0.0, false),
        300,
        &format!("{dir}/a_base.csv"),
    );
    dump_section(
        &ctx,
        &prep(&remove_c2(&base), 20.0, 0.0, false),
        300,
        &format!("{dir}/a_noc2.csv"),
    );
    dump_section(
        &ctx,
        &prep(&add_hinge_gusset(&base, 2.0), 20.0, 0.0, false),
        300,
        &format!("{dir}/a_gusset2.csv"),
    );
}

/// Lengthens the joint by `w`: extends both tubes' top-hinge edges by `w/2`, shifts the distal
/// assembly by `w`, and sews a straight `w` x chord strip between the pocket walls and tube steps.
fn add_hinge_strip(base: &InflatableProject, w_cm: f64) -> InflatableProject {
    use crate::model::types::{
        Init3DHint, ParametricMeta, PatternVertex, Seam, SeamConstruction, SeamFoldHint,
        SeamMember, SeamMemberKind,
    };
    let mut p = remove_patches(base);
    let h = 0.5 * w_cm;
    let shifted = |v: &PatternVertex, dy: f64, suffix: &str| PatternVertex {
        id: format!("{}{suffix}", v.id),
        x: v.x,
        y: v.y + dy,
        is_anchor: v.is_anchor,
    };

    let prox = p
        .pieces
        .iter_mut()
        .find(|pc| pc.id == "arm_prox_tube")
        .unwrap();
    let i3 = prox.vertices.iter().position(|v| v.id == "pt_3").unwrap();
    let i4 = prox.vertices.iter().position(|v| v.id == "pt_4").unwrap();
    let mut nv = Vec::new();
    for (i, v) in prox.vertices.iter().enumerate() {
        if (2..i3).contains(&i) || i > i4 {
            nv.push(shifted(v, h, ""));
        } else if i == i3 {
            nv.push(shifted(v, h, "a"));
            nv.push(v.clone());
        } else if i == i4 {
            nv.push(v.clone());
            nv.push(shifted(v, h, "a"));
        } else {
            nv.push(v.clone());
        }
    }
    prox.vertices = nv;

    let dist = p
        .pieces
        .iter_mut()
        .find(|pc| pc.id == "arm_dist_tube")
        .unwrap();
    let i1 = dist.vertices.iter().position(|v| v.id == "dt_1").unwrap();
    let i2 = dist.vertices.iter().position(|v| v.id == "dt_2").unwrap();
    let i3d = dist.vertices.iter().position(|v| v.id == "dt_3").unwrap();
    let mut nv = Vec::new();
    for (i, v) in dist.vertices.iter().enumerate() {
        if i < i1 || (i2 < i && i <= i3d) {
            nv.push(shifted(v, -h, ""));
        } else if i == i1 {
            nv.push(shifted(v, -h, "a"));
            nv.push(v.clone());
        } else if i == i2 {
            nv.push(v.clone());
            nv.push(shifted(v, -h, "a"));
        } else {
            nv.push(v.clone());
        }
    }
    dist.vertices = nv;

    let shift_x = |hint: &mut Option<Init3DHint>, dx: f64| match hint {
        Some(Init3DHint::CylinderX { origin_cm, .. })
        | Some(Init3DHint::Plane { origin_cm, .. })
        | Some(Init3DHint::LensCurved { origin_cm, .. }) => origin_cm[0] += dx,
        _ => {}
    };
    for pc in &mut p.pieces {
        match pc.id.as_str() {
            "arm_dist_tube" | "arm_dist_wall" | "arm_tip_cap" => shift_x(&mut pc.init3d, w_cm),
            id if id.starts_with("arm_bottom_lens") => shift_x(&mut pc.init3d, h),
            _ => {}
        }
    }

    let prox_map = [0, 1, 2, 4, 6, 7];
    let dist_map = [0, 2, 4, 5, 6, 7];
    for s in &mut p.seams {
        for m in &mut s.members {
            if m.kind != SeamMemberKind::Boundary {
                continue;
            }
            let map = match m.piece_id.as_str() {
                "arm_prox_tube" => &prox_map,
                "arm_dist_tube" => &dist_map,
                _ => continue,
            };
            m.side_index = m.side_index.map(|i| map[i]);
        }
    }

    let pw = p
        .pieces
        .iter()
        .find(|pc| pc.id == "arm_prox_wall")
        .unwrap()
        .clone();
    let zh = pw.vertices[1].x;
    let wall_origin = match &pw.init3d {
        Some(Init3DHint::Plane { origin_cm, .. }) => *origin_cm,
        _ => unreachable!(),
    };
    let vtx = |id: &str, x: f64, y: f64| PatternVertex {
        id: id.into(),
        x,
        y,
        is_anchor: true,
    };
    let mut strip = pw.clone();
    strip.id = "arm_hinge_strip".into();
    strip.name = "Pocket Hinge Lengthening Strip (C2/C1)".into();
    strip.offset_x += 25.0;
    strip.symmetry_link = None;
    strip.parametric = ParametricMeta::Polygon;
    strip.vertices = vec![
        vtx("hs_0", -zh, 0.0),
        vtx("hs_1", zh, 0.0),
        vtx("hs_1m", zh, h),
        vtx("hs_2", zh, w_cm),
        vtx("hs_3", -zh, w_cm),
        vtx("hs_3m", -zh, h),
    ];
    strip.init3d = Some(Init3DHint::Plane {
        origin_cm: wall_origin,
        axis_x: [0.0, 0.0, 1.0],
        axis_y: [1.0, 0.0, 0.0],
        flip_normal: false,
    });
    p.pieces.push(strip);

    let color = p
        .seams
        .iter()
        .find(|s| s.id == "s_pocket_hinge")
        .unwrap()
        .color
        .clone();
    p.seams.retain(|s| s.id != "s_pocket_hinge");
    let mem = |pid: &str, side: usize, reverse: bool| SeamMember {
        piece_id: pid.into(),
        kind: SeamMemberKind::Boundary,
        side_index: Some(side),
        internal_line_id: None,
        reverse,
    };
    let mut add = |id: &str, name: &str, members: Vec<SeamMember>| {
        p.seams.push(Seam {
            id: id.into(),
            name: name.into(),
            members,
            lock_length: false,
            color: color.clone(),
            fold_hint: SeamFoldHint::Auto,
            construction: SeamConstruction::Auto,
            symmetry: crate::model::types::SeamSymmetryMode::Off,
        })
    };
    add(
        "s_strip_prox_wall",
        "Strip - Proximal Wall Seam",
        vec![
            mem("arm_hinge_strip", 0, false),
            mem("arm_prox_wall", 0, true),
        ],
    );
    add(
        "s_strip_dist_wall",
        "Strip - Distal Wall Seam",
        vec![
            mem("arm_dist_wall", 0, false),
            mem("arm_hinge_strip", 3, true),
        ],
    );
    add(
        "s_strip_prox_l",
        "Strip - Proximal Tube Step Left",
        vec![
            mem("arm_prox_tube", 5, false),
            mem("arm_hinge_strip", 1, false),
        ],
    );
    add(
        "s_strip_prox_r",
        "Strip - Proximal Tube Step Right",
        vec![
            mem("arm_prox_tube", 3, false),
            mem("arm_hinge_strip", 5, false),
        ],
    );
    add(
        "s_strip_dist_l",
        "Strip - Distal Tube Step Left",
        vec![
            mem("arm_dist_tube", 1, false),
            mem("arm_hinge_strip", 2, false),
        ],
    );
    add(
        "s_strip_dist_r",
        "Strip - Distal Tube Step Right",
        vec![
            mem("arm_dist_tube", 3, false),
            mem("arm_hinge_strip", 4, false),
        ],
    );
    p
}

#[test]
#[ignore]
fn arm50_a_hinge_strip_sweep() {
    let ctx = crate::tests::test_gpu().expect("headless GPU");
    let base = load(SAMPLES[0]);
    let widths: Vec<f64> = std::env::var("STRIP_W")
        .map(|s| s.split(',').map(|x| x.parse().unwrap()).collect())
        .unwrap_or(vec![0.0, 1.0, 2.0, 3.0]);
    for w in widths {
        let proj = if w > 0.0 {
            add_hinge_strip(&base, w)
        } else {
            remove_patches(&base)
        };
        let issues = validate_project(&proj);
        let init_x = InflatableSolver::new(&proj)
            .get_telemetry()
            .intersection_count;
        println!(
            "\n=== strip w={w} cm (no patches) | val_issues={} {:?} | mismatch={:.2}% | init_isect={init_x}",
            issues.len(),
            issues.iter().map(|i| &i.message).collect::<Vec<_>>(),
            seam_mismatch_pct(&proj)
        );
        for p1 in [20.0, 50.0] {
            run(
                &ctx,
                &format!("C1={p1} C2=0 vented, no weight"),
                &prep(&proj, p1, 0.0, false),
                600,
            );
            run(
                &ctx,
                &format!("C1={p1} C2=0 sealed, no weight"),
                &prep(&proj, p1, 0.0, true),
                600,
            );
        }
        let pts: Vec<String> = [
            (20.0, 0.0),
            (50.0, 0.0),
            (0.0, 50.0),
            (20.0, 50.0),
            (50.0, 50.0),
        ]
        .iter()
        .map(|&(a, b)| loaded_point(&ctx, &proj, a, b))
        .collect();
        println!("  2 kg payload: {}", pts.join(" | "));
        if let Ok(dir) = std::env::var("SAVE_DIR") {
            let mut out = proj.clone();
            out.name = format!("{} + {w} cm Hinge Strip", base.name);
            let path = std::path::Path::new(&dir).join(format!("modelA_strip_{w}cm.json"));
            crate::model::storage::save_project_file(&path, &out).unwrap();
        }
    }
}

#[test]
#[ignore]
fn arm50_a_strip_section() {
    let ctx = crate::tests::test_gpu().expect("headless GPU");
    let dir = std::env::var("SAVE_DIR").unwrap();
    let proj = add_hinge_strip(&load(SAMPLES[0]), 2.0);
    println!(
        "val={:?} mismatch={:.2}% init_isect={}",
        validate_project(&proj)
            .iter()
            .map(|i| &i.message)
            .collect::<Vec<_>>(),
        seam_mismatch_pct(&proj),
        InflatableSolver::new(&proj)
            .get_telemetry()
            .intersection_count
    );
    run(
        &ctx,
        "strip2 C1=20 vented",
        &prep(&proj, 20.0, 0.0, false),
        300,
    );
    dump_section(
        &ctx,
        &prep(&proj, 20.0, 0.0, false),
        300,
        &format!("{dir}/a_strip2.csv"),
    );
    dump_section(
        &ctx,
        &prep(&remove_patches(&load(SAMPLES[0])), 20.0, 0.0, false),
        300,
        &format!("{dir}/a_nopatch.csv"),
    );
}

#[test]
#[ignore]
fn arm50_a_save_strip_json() {
    let base = load(SAMPLES[0]);
    let w: f64 = std::env::var("STRIP_W")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(2.0);
    let mut out = add_hinge_strip(&base, w);
    out.name = format!("{} + {w} cm Hinge Strip", base.name);
    let path = format!("samples/lifting_arm_50cm_modelA_hinge_strip_{w}cm.json");
    crate::model::storage::save_project_file(std::path::Path::new(&path), &out).unwrap();
    let back = load(&path);
    println!(
        "saved {path}: pieces={} seams={} val_issues={}",
        back.pieces.len(),
        back.seams.len(),
        validate_project(&back).len()
    );
}

/// `add_hinge_strip` plus a straight `w`-wide bellows gore between the middle two lenses whose
/// split ends join the strip/tube-step corner seams, so the bellows no longer pinch the corners.
pub(crate) fn add_hinge_strip_with_gore(base: &InflatableProject, w_cm: f64) -> InflatableProject {
    use crate::model::geometry::get_boundary_sides;
    use crate::model::types::{
        Init3DHint, ParametricMeta, PatternVertex, Seam, SeamConstruction, SeamFoldHint,
        SeamMember, SeamMemberKind,
    };
    let mut p = add_hinge_strip(base, w_cm);
    let h = 0.5 * w_cm;
    let n_lens = p
        .pieces
        .iter()
        .filter(|pc| pc.id.starts_with("arm_bottom_lens_"))
        .count();
    let k = n_lens / 2;
    let lens_a = format!("arm_bottom_lens_{k}");
    let lens_b = format!("arm_bottom_lens_{}", k + 1);

    let mut lens_x = (0.0, 0.0);
    let mut span = 0.0;
    let mut center_angle = std::f64::consts::PI;
    for pc in &mut p.pieces {
        let Some(idx) = pc
            .id
            .strip_prefix("arm_bottom_lens_")
            .and_then(|s| s.parse::<usize>().ok())
        else {
            continue;
        };
        if let Some(Init3DHint::LensCurved {
            origin_cm,
            angular_span_rad,
            center_angle_rad,
            ..
        }) = &mut pc.init3d
        {
            origin_cm[0] += if idx <= k { -h } else { h };
            span = *angular_span_rad;
            center_angle = *center_angle_rad;
            if idx == k {
                lens_x.0 = origin_cm[0];
            } else if idx == k + 1 {
                lens_x.1 = origin_cm[0] - w_cm;
            }
        }
    }
    let la = p.pieces.iter().find(|pc| pc.id == lens_a).unwrap();
    let s_len = get_boundary_sides(la)[1].length_cm;
    let mut gore = la.clone();
    gore.id = "arm_bellows_strip".into();
    gore.name = "Bellows Widening Strip (C2)".into();
    gore.offset_x += 30.0;
    gore.parametric = ParametricMeta::Polygon;
    let vtx = |id: &str, x: f64, y: f64| PatternVertex {
        id: id.into(),
        x,
        y,
        is_anchor: true,
    };
    gore.vertices = vec![
        vtx("bs_0", 0.0, 0.0),
        vtx("bs_1", s_len, 0.0),
        vtx("bs_1m", s_len, h),
        vtx("bs_2", s_len, w_cm),
        vtx("bs_3", 0.0, w_cm),
        vtx("bs_3m", 0.0, h),
    ];
    let cy = match &p
        .pieces
        .iter()
        .find(|pc| pc.id == "arm_prox_tube")
        .unwrap()
        .init3d
    {
        Some(Init3DHint::CylinderX { origin_cm, .. }) => origin_cm[1],
        _ => unreachable!(),
    };
    gore.init3d = Some(Init3DHint::CylinderX {
        radius_cm: s_len / span,
        origin_cm: [0.5 * (lens_x.0 + lens_x.1), cy, 0.0],
        angle_offset_rad: center_angle - 0.5 * span,
        x_sign: 1,
        normal_outward: true,
        wrap_y: false,
    });
    p.pieces.push(gore);

    let mem = |pid: &str, side: usize, reverse: bool| SeamMember {
        piece_id: pid.into(),
        kind: SeamMemberKind::Boundary,
        side_index: Some(side),
        internal_line_id: None,
        reverse,
    };
    let old = p
        .seams
        .iter()
        .position(|s| {
            s.members.iter().any(|m| m.piece_id == lens_a)
                && s.members.iter().any(|m| m.piece_id == lens_b)
        })
        .unwrap();
    let old = p.seams.remove(old);
    for (id, name, members) in [
        (
            "s_bellows_strip_a",
            format!("Bellows Strip - Lens {k} Seam"),
            vec![mem(&lens_a, 1, false), mem("arm_bellows_strip", 0, true)],
        ),
        (
            "s_bellows_strip_b",
            format!("Bellows Strip - Lens {} Seam", k + 1),
            vec![mem("arm_bellows_strip", 3, false), mem(&lens_b, 0, true)],
        ),
    ] {
        p.seams.push(Seam {
            id: id.into(),
            name,
            members,
            lock_length: false,
            color: old.color.clone(),
            fold_hint: SeamFoldHint::Auto,
            construction: SeamConstruction::Auto,
            symmetry: crate::model::types::SeamSymmetryMode::Off,
        });
    }
    for (sid, side) in [
        ("s_strip_prox_l", 5),
        ("s_strip_dist_l", 4),
        ("s_strip_prox_r", 1),
        ("s_strip_dist_r", 2),
    ] {
        let s = p.seams.iter_mut().find(|s| s.id == sid).unwrap();
        s.members.push(mem("arm_bellows_strip", side, true));
    }
    p
}

#[test]
#[ignore]
fn arm50_a_strip_gore() {
    let ctx = crate::tests::test_gpu().expect("headless GPU");
    let base = load(SAMPLES[0]);
    let widths: Vec<f64> = std::env::var("STRIP_W")
        .map(|s| s.split(',').map(|x| x.parse().unwrap()).collect())
        .unwrap_or(vec![2.0]);
    let full = std::env::var("FULL").is_ok();
    for w in widths {
        let proj = add_hinge_strip_with_gore(&base, w);
        let mut out = proj.clone();
        out.name = format!("{} + {w} cm Hinge Strip + Bellows Strip", base.name);
        let path = format!("samples/lifting_arm_50cm_modelA_hinge_strip_{w}cm.json");
        crate::model::storage::save_project_file(std::path::Path::new(&path), &out).unwrap();
        println!(
            "\n=== strip+gore w={w} -> {path} | val={:?} mismatch={:.2}% init_isect={}",
            validate_project(&proj)
                .iter()
                .map(|i| &i.message)
                .collect::<Vec<_>>(),
            seam_mismatch_pct(&proj),
            InflatableSolver::new(&proj)
                .get_telemetry()
                .intersection_count
        );
        run(
            &ctx,
            "C1=20 C2=0 vented, no weight",
            &prep(&proj, 20.0, 0.0, false),
            600,
        );
        if full {
            run(
                &ctx,
                "C1=20 C2=0 sealed, no weight",
                &prep(&proj, 20.0, 0.0, true),
                600,
            );
            run(
                &ctx,
                "C1=50 C2=0 vented, no weight",
                &prep(&proj, 50.0, 0.0, false),
                600,
            );
            run(
                &ctx,
                "C1=50 C2=0 sealed, no weight",
                &prep(&proj, 50.0, 0.0, true),
                600,
            );
            let pts: Vec<String> = [
                (20.0, 0.0),
                (50.0, 0.0),
                (0.0, 50.0),
                (20.0, 50.0),
                (50.0, 50.0),
            ]
            .iter()
            .map(|&(a, b)| loaded_point(&ctx, &proj, a, b))
            .collect();
            println!("  2 kg payload: {}", pts.join(" | "));
        }
        if let Ok(dir) = std::env::var("SAVE_DIR") {
            dump_section(
                &ctx,
                &prep(&proj, 20.0, 0.0, false),
                300,
                &format!("{dir}/a_strip_gore_{w}.csv"),
            );
        }
    }
}

fn stress_map(ctx: &GpuContext, label: &str, base: &InflatableProject, p1: f64, p2: f64) {
    let mut p = base.clone();
    for ch in &mut p.chambers {
        ch.sealed = false;
        ch.pressure_kpa = if ch.id == 1 { p1 } else { p2 };
    }
    p.sim_settings.true_time_dynamics = false;
    let mesh = InflatableSolver::new(&p).mesh;
    let mut gpu = GpuInflatableSolver::new(ctx.clone(), &p);
    let vis = RenderVisualParams::default();
    for _ in 0..400 {
        gpu.step_sync(1.0 / 60.0, 36, 2, vis);
    }
    let t = gpu.get_telemetry();
    let snap = gpu.capture_field_snapshot(&p, 0);
    println!(
        "\n--- {label} ({p1},{p2}) SF={:.2} cloth={:.2} seam={:.2} weakest={}",
        t.overall_safety_factor, t.cloth_safety_factor, t.seam_safety_factor, snap.weakest_point
    );
    let mut idx: Vec<usize> = (0..snap.vert_util.len()).collect();
    idx.sort_by(|&a, &b| snap.vert_util[b].total_cmp(&snap.vert_util[a]));
    for &i in idx.iter().take(12) {
        let pc = &p.pieces[mesh.vert_piece_idx[i]];
        println!(
            "  util={:.3} {} uv=({:.2},{:.2})",
            snap.vert_util[i],
            pc.id,
            mesh.rest_uv[2 * i] * 100.0,
            mesh.rest_uv[2 * i + 1] * 100.0
        );
    }
    let mut sl = snap.seam_loads.clone();
    sl.sort_by(|a, b| b.max_util.total_cmp(&a.max_util));
    for s in sl.iter().take(6) {
        println!(
            "  seam {} util={:.3} peak={:.2}N/cm",
            p.seams[s.seam_idx].id, s.max_util, s.peak_n_per_cm
        );
    }
}

#[test]
#[ignore]
fn arm50_a_stress_map() {
    let ctx = crate::tests::test_gpu().expect("headless GPU");
    let w: f64 = std::env::var("STRIP_W")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(2.0);
    let path = std::env::var("MODEL").unwrap_or(format!(
        "samples/lifting_arm_50cm_modelA_hinge_strip_{w}cm.json"
    ));
    let proj = load(&path);
    stress_map(&ctx, &path, &proj, 50.0, 50.0);
}

/// Replaces each sharp tube step with a cubic S-ramp tangent to the wall seam at the corner and
/// to the top-hinge edge `d_cm` further round the tube. Bellows and strip side edges follow it.
fn add_hinge_strip_rounded(base: &InflatableProject, w_cm: f64, d_cm: f64) -> InflatableProject {
    use crate::model::types::{Init3DHint, PatternVertex};
    let mut p = add_hinge_strip_with_gore(base, w_cm);
    let get = |p: &InflatableProject, pid: &str, vid: &str| {
        let v = p
            .pieces
            .iter()
            .find(|pc| pc.id == pid)
            .unwrap()
            .vertices
            .iter()
            .find(|v| v.id == vid)
            .unwrap();
        [v.x, v.y]
    };
    let prox = p.pieces.iter().find(|pc| pc.id == "arm_prox_tube").unwrap();
    let r = match &prox.init3d {
        Some(Init3DHint::CylinderX { radius_cm, .. }) => *radius_cm,
        _ => unreachable!(),
    };
    let circ = get(&p, "arm_prox_tube", "pt_1")[0];
    let b = get(&p, "arm_prox_tube", "pt_3");
    let yd = get(&p, "arm_dist_tube", "dt_2")[1];
    let mir_x = |q: [f64; 2]| [circ - q[0], q[1]];
    let mir_y = |q: [f64; 2]| [q[0], b[1] + yd - q[1]];

    let bot = get(&p, "arm_prox_tube", "pt_bot_1");
    let norm = |v: [f64; 2]| {
        let l = (v[0] * v[0] + v[1] * v[1]).sqrt();
        [v[0] / l, v[1] / l]
    };
    let t0 = norm([b[0] - bot[0], b[1] - bot[1]]);
    let mut top: Vec<[f64; 2]> = prox
        .vertices
        .iter()
        .filter(|v| v.id == "pt_3a" || v.id.starts_with("pt_tr_") || v.id == "pt_2")
        .map(|v| [v.x, v.y])
        .collect();
    top.sort_by(|a, c| a[0].total_cmp(&c[0]));
    let x_new = b[0] + d_cm;
    let seg = top.windows(2).find(|s| s[1][0] >= x_new).unwrap();
    let f = (x_new - seg[0][0]) / (seg[1][0] - seg[0][0]);
    let a = [x_new, seg[0][1] + f * (seg[1][1] - seg[0][1])];
    let t1 = norm([seg[1][0] - seg[0][0], seg[1][1] - seg[0][1]]);
    let k = 0.5 * d_cm;
    let c1 = [b[0] + k * t0[0], b[1] + k * t0[1]];
    let c2 = [a[0] - k * t1[0], a[1] - k * t1[1]];
    let n = 10;
    let curve: Vec<[f64; 2]> = (0..=n)
        .map(|i| {
            let s = i as f64 / n as f64;
            let m = 1.0 - s;
            let w = [m * m * m, 3.0 * m * m * s, 3.0 * m * s * s, s * s * s];
            [
                w[0] * b[0] + w[1] * c1[0] + w[2] * c2[0] + w[3] * a[0],
                w[0] * b[1] + w[1] * c1[1] + w[2] * c2[1] + w[3] * a[1],
            ]
        })
        .collect();
    let inner = &curve[1..n];
    let pv = |id: String, q: [f64; 2], anchor: bool| PatternVertex {
        id,
        x: q[0],
        y: q[1],
        is_anchor: anchor,
    };

    for (pid, pre, tr, tl, ids) in [
        (
            "arm_prox_tube",
            "pt",
            "pt_tr_",
            "pt_tl_",
            ["pt_3a", "pt_4", "pt_4a"],
        ),
        (
            "arm_dist_tube",
            "dt",
            "dt_tr_",
            "dt_tl_",
            ["dt_2a", "dt_1", "dt_1a"],
        ),
    ] {
        let is_dist = pid == "arm_dist_tube";
        let my = |q: [f64; 2]| if is_dist { mir_y(q) } else { q };
        let pc = p.pieces.iter_mut().find(|pc| pc.id == pid).unwrap();
        let mut nv = Vec::new();
        for v in &pc.vertices {
            if (v.id.starts_with(tr) && v.x < x_new) || (v.id.starts_with(tl) && v.x > circ - x_new)
            {
                continue;
            }
            let (ra, lb, la) = (v.id == ids[0], v.id == ids[1], v.id == ids[2]);
            let mut right: Vec<PatternVertex> = inner
                .iter()
                .enumerate()
                .map(|(i, &q)| pv(format!("{pre}_rr{i}"), my(q), false))
                .collect();
            let mut left: Vec<PatternVertex> = inner
                .iter()
                .enumerate()
                .map(|(i, &q)| pv(format!("{pre}_rl{i}"), my(mir_x(q)), false))
                .collect();
            if is_dist {
                if la {
                    nv.push(pv(v.id.clone(), my(mir_x(a)), v.is_anchor));
                    left.reverse();
                    nv.extend(left);
                } else if lb {
                    nv.push(v.clone());
                } else if ra {
                    nv.extend(right);
                    nv.push(pv(v.id.clone(), my(a), v.is_anchor));
                } else {
                    nv.push(v.clone());
                }
            } else if ra {
                nv.push(pv(v.id.clone(), a, v.is_anchor));
                right.reverse();
                nv.extend(right);
            } else if lb {
                nv.push(v.clone());
                nv.extend(left);
            } else if la {
                nv.push(pv(v.id.clone(), mir_x(a), v.is_anchor));
            } else {
                nv.push(v.clone());
            }
        }
        pc.vertices = nv;
    }

    let hh = a[1] - b[1];
    let bs = p
        .pieces
        .iter_mut()
        .find(|pc| pc.id == "arm_bellows_strip")
        .unwrap();
    let s_len = bs.vertices[1].x;
    let rel: Vec<[f64; 2]> = curve.iter().map(|q| [q[0] - b[0], q[1] - b[1]]).collect();
    let vtx = |id: &str, x: f64, y: f64| PatternVertex {
        id: id.into(),
        x,
        y,
        is_anchor: true,
    };
    let side = |pre: &str, xs: f64, sgn: f64, rev: bool, mid_id: &str| -> Vec<PatternVertex> {
        let mut out = Vec::new();
        let up: Vec<[f64; 2]> = rel[1..n].to_vec();
        let down: Vec<[f64; 2]> = rel[1..n]
            .iter()
            .rev()
            .map(|q| [q[0], 2.0 * hh - q[1]])
            .collect();
        let (a_pts, b_pts): (Vec<[f64; 2]>, Vec<[f64; 2]>) = if rev {
            (
                rel[1..n].iter().map(|q| [q[0], 2.0 * hh - q[1]]).collect(),
                rel[1..n].iter().rev().copied().collect(),
            )
        } else {
            (up, down)
        };
        for (i, q) in a_pts.iter().enumerate() {
            out.push(PatternVertex {
                id: format!("{pre}a{i}"),
                x: xs + sgn * q[0],
                y: q[1],
                is_anchor: false,
            });
        }
        out.push(vtx(mid_id, xs + sgn * d_cm, hh));
        for (i, q) in b_pts.iter().enumerate() {
            out.push(PatternVertex {
                id: format!("{pre}b{i}"),
                x: xs + sgn * q[0],
                y: q[1],
                is_anchor: false,
            });
        }
        out
    };
    let mut v = vec![vtx("bs_0", 0.0, 0.0), vtx("bs_1", s_len, 0.0)];
    v.extend(side("bs_r", s_len, 1.0, false, "bs_1m"));
    v.push(vtx("bs_2", s_len, 2.0 * hh));
    v.push(vtx("bs_3", 0.0, 2.0 * hh));
    v.extend(side("bs_l", 0.0, -1.0, true, "bs_3m"));
    bs.vertices = v;

    let mut dev = vec![[r * (b[0] / r).sin().abs(), 0.0]];
    for wnd in curve.windows(2) {
        let (q0, q1) = (wnd[0], wnd[1]);
        let (f0, f1) = (r * (q0[0] / r).cos(), r * (q1[0] / r).cos());
        let dv = ((q1[1] - q0[1]).powi(2) + (f1 - f0).powi(2)).sqrt();
        let last = dev.last().unwrap()[1];
        dev.push([r * (q1[0] / r).sin().abs(), last + dv]);
    }
    let vm = dev[n][1];
    let st = p
        .pieces
        .iter_mut()
        .find(|pc| pc.id == "arm_hinge_strip")
        .unwrap();
    let mut v = vec![vtx("hs_0", -dev[0][0], 0.0), vtx("hs_1", dev[0][0], 0.0)];
    for (i, q) in dev[1..n].iter().enumerate() {
        v.push(PatternVertex {
            id: format!("hs_ra{i}"),
            x: q[0],
            y: q[1],
            is_anchor: false,
        });
    }
    v.push(vtx("hs_1m", dev[n][0], vm));
    for (i, q) in dev[1..n].iter().rev().enumerate() {
        v.push(PatternVertex {
            id: format!("hs_rb{i}"),
            x: q[0],
            y: 2.0 * vm - q[1],
            is_anchor: false,
        });
    }
    v.push(vtx("hs_2", dev[0][0], 2.0 * vm));
    v.push(vtx("hs_3", -dev[0][0], 2.0 * vm));
    for (i, q) in dev[1..n].iter().enumerate() {
        v.push(PatternVertex {
            id: format!("hs_la{i}"),
            x: -q[0],
            y: 2.0 * vm - q[1],
            is_anchor: false,
        });
    }
    v.push(vtx("hs_3m", -dev[n][0], vm));
    for (i, q) in dev[1..n].iter().rev().enumerate() {
        v.push(PatternVertex {
            id: format!("hs_lb{i}"),
            x: -q[0],
            y: q[1],
            is_anchor: false,
        });
    }
    st.vertices = v;
    p
}

#[test]
#[ignore]
fn arm50_a_strip_rounded() {
    let ctx = crate::tests::test_gpu().expect("headless GPU");
    let base = load(SAMPLES[0]);
    let w: f64 = std::env::var("STRIP_W")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(2.0);
    let ds: Vec<f64> = std::env::var("ROUND_D")
        .map(|s| s.split(',').map(|x| x.parse().unwrap()).collect())
        .unwrap_or(vec![1.0]);
    let full = std::env::var("FULL").is_ok();
    for d in ds {
        let proj = add_hinge_strip_rounded(&base, w, d);
        let mut out = proj.clone();
        out.name = format!(
            "{} + {w} cm Hinge Strip + Bellows Strip, {d} cm Rounded Steps",
            base.name
        );
        let path = format!("samples/lifting_arm_50cm_modelA_hinge_strip_{w}cm_rounded_{d}cm.json");
        crate::model::storage::save_project_file(std::path::Path::new(&path), &out).unwrap();
        println!(
            "\n=== rounded w={w} d={d} -> {path} | val={:?} mismatch={:.2}% init_isect={}",
            validate_project(&proj)
                .iter()
                .map(|i| &i.message)
                .collect::<Vec<_>>(),
            seam_mismatch_pct(&proj),
            InflatableSolver::new(&proj)
                .get_telemetry()
                .intersection_count
        );
        stress_map(&ctx, "rounded", &proj, 50.0, 50.0);
        run(
            &ctx,
            "C1=20 C2=0 vented, no weight",
            &prep(&proj, 20.0, 0.0, false),
            600,
        );
        if full {
            run(
                &ctx,
                "C1=20 C2=0 sealed, no weight",
                &prep(&proj, 20.0, 0.0, true),
                600,
            );
            run(
                &ctx,
                "C1=50 C2=0 vented, no weight",
                &prep(&proj, 50.0, 0.0, false),
                600,
            );
            run(
                &ctx,
                "C1=50 C2=0 sealed, no weight",
                &prep(&proj, 50.0, 0.0, true),
                600,
            );
            let pts: Vec<String> = [
                (20.0, 0.0),
                (50.0, 0.0),
                (0.0, 50.0),
                (20.0, 50.0),
                (50.0, 50.0),
            ]
            .iter()
            .map(|&(a, b)| loaded_point(&ctx, &proj, a, b))
            .collect();
            println!("  2 kg payload: {}", pts.join(" | "));
        }
    }
}

#[test]
#[ignore]
fn arm50_a_snapshot_dump() {
    let ctx = crate::tests::test_gpu().expect("headless GPU");
    let dir = std::env::var("SAVE_DIR").unwrap();
    for (tag, path) in [
        (
            "square",
            "samples/lifting_arm_50cm_modelA_hinge_strip_2cm.json",
        ),
        (
            "round0.5",
            "samples/lifting_arm_50cm_modelA_hinge_strip_2cm_rounded_0.5cm.json",
        ),
        (
            "round1",
            "samples/lifting_arm_50cm_modelA_hinge_strip_2cm_rounded_1cm.json",
        ),
        (
            "round1.5",
            "samples/lifting_arm_50cm_modelA_hinge_strip_2cm_rounded_1.5cm.json",
        ),
    ] {
        let mut p = load(path);
        for ch in &mut p.chambers {
            ch.sealed = false;
            ch.pressure_kpa = 50.0;
        }
        p.sim_settings.true_time_dynamics = false;
        let mesh = InflatableSolver::new(&p).mesh;
        let mut gpu = GpuInflatableSolver::new(ctx.clone(), &p);
        let vis = RenderVisualParams::default();
        for _ in 0..400 {
            gpu.step_sync(1.0 / 60.0, 36, 2, vis);
        }
        let t = gpu.get_telemetry();
        let snap = gpu.capture_field_snapshot(&p, 0);
        assert_eq!(snap.vert_util.len(), mesh.num_vertices);
        let mut s = format!(
            "# {tag} SF={:.2} cloth={:.2} seam={:.2} lift={:+.1}\n",
            t.overall_safety_factor,
            t.cloth_safety_factor,
            t.seam_safety_factor,
            t.weights.first().map(|w| w.lift_cm).unwrap_or(0.0)
        );
        for i in 0..mesh.num_vertices {
            s += &format!(
                "v {} {} {} {} {}\n",
                snap.positions[3 * i],
                snap.positions[3 * i + 1],
                snap.positions[3 * i + 2],
                snap.vert_util[i],
                mesh.vert_piece_idx[i]
            );
        }
        for tri in mesh.triangles.chunks(3) {
            s += &format!("t {} {} {}\n", tri[0], tri[1], tri[2]);
        }
        for (i, pc) in p.pieces.iter().enumerate() {
            s += &format!("p {i} {}\n", pc.id);
        }
        std::fs::write(format!("{dir}/snap_{tag}.txt"), s).unwrap();
        println!("{tag}: SF={:.2}", t.overall_safety_factor);
    }
}

/// Seam-bridge patches: top-hinge corner patches like the original (4.79 x 9.46 cm, at the step end)
/// plus one patch across each tube/bellows step seam (`step_h` cm tall across the seam).
fn add_hinge_patches(base: &InflatableProject, step_h: f64) -> InflatableProject {
    use crate::model::patch::{PatchSpec, apply_patch_preview, compute_seam_bridge_preview};
    let mut p = base.clone();
    let corner = |p: &InflatableProject, vid: &str| {
        let v = p
            .pieces
            .iter()
            .find(|pc| pc.id == "arm_prox_tube")
            .unwrap()
            .vertices
            .iter()
            .find(|v| v.id == vid)
            .unwrap();
        (v.x, v.y)
    };
    let top = std::env::var("TOP").map(|v| v != "0").unwrap_or(true);
    let step = step_h > 0.0;
    for (side, vid, name) in [
        (2, "pt_3a", "Hinge Corner Patch Right"),
        (6, "pt_4a", "Hinge Corner Patch Left"),
    ]
    .into_iter()
    .filter(|_| top)
    {
        let spec = PatchSpec {
            width_cm: 4.79,
            height_cm: 9.46,
            name: Some(name.into()),
            ..Default::default()
        };
        let c = corner(&p, vid);
        let best = [0.0, 1.0]
            .iter()
            .filter_map(|&f| compute_seam_bridge_preview(&p, "arm_prox_tube", side, f, &spec))
            .min_by(|a, b| {
                let d = |pv: &crate::model::patch::PatchPlacementPreview| {
                    let fp = pv
                        .footprints
                        .iter()
                        .find(|fp| fp.piece_id == "arm_prox_tube")
                        .unwrap();
                    fp.outline
                        .iter()
                        .map(|q| (q.x - c.0).hypot(q.y - c.1))
                        .fold(f64::INFINITY, f64::min)
                };
                d(a).total_cmp(&d(b))
            })
            .unwrap();
        apply_patch_preview(&mut p, &best, &spec).unwrap();
        println!("  applied {name}");
    }
    for (pid, side, name) in [
        ("arm_prox_tube", 3, "Step Patch Prox Right"),
        ("arm_prox_tube", 5, "Step Patch Prox Left"),
        ("arm_dist_tube", 1, "Step Patch Dist Left"),
        ("arm_dist_tube", 3, "Step Patch Dist Right"),
    ]
    .into_iter()
    .filter(|_| step)
    {
        let spec = PatchSpec {
            width_cm: 5.0,
            height_cm: step_h,
            name: Some(name.into()),
            ..Default::default()
        };
        let pv = compute_seam_bridge_preview(&p, pid, side, 0.5, &spec).expect("step bridge");
        println!(
            "  {name}: hosts={:?} w={:.2} h={:.2} fits={:?}",
            pv.footprints
                .iter()
                .map(|f| f.piece_id.as_str())
                .collect::<Vec<_>>(),
            pv.effective_width_cm,
            pv.effective_height_cm,
            pv.footprints
                .iter()
                .map(|f| f.fits_inside)
                .collect::<Vec<_>>()
        );
        apply_patch_preview(&mut p, &pv, &spec).unwrap();
    }
    p
}

#[test]
#[ignore]
fn arm50_a_strip_patched() {
    let ctx = crate::tests::test_gpu().expect("headless GPU");
    let base = load("samples/lifting_arm_50cm_modelA_hinge_strip_2cm.json");
    let hs: Vec<f64> = std::env::var("STEP_H")
        .map(|s| s.split(',').map(|x| x.parse().unwrap()).collect())
        .unwrap_or(vec![6.0]);
    let full = std::env::var("FULL").is_ok();
    for h in hs {
        let proj = add_hinge_patches(&base, h);
        println!("built");
        let issues = validate_project(&proj);
        println!("validated {}", issues.len());
        let _ = InflatableSolver::new(&proj);
        println!("meshed");
        println!(
            "\n=== patched step_h={h} | val={:?} mismatch={:.2}% init_isect={}",
            validate_project(&proj)
                .iter()
                .map(|i| &i.message)
                .collect::<Vec<_>>(),
            seam_mismatch_pct(&proj),
            InflatableSolver::new(&proj)
                .get_telemetry()
                .intersection_count
        );
        if let Ok(path) = std::env::var("SAVE") {
            let mut out = proj.clone();
            out.name = format!("{} + Patches", base.name);
            crate::model::storage::save_project_file(std::path::Path::new(&path), &out).unwrap();
        }
        stress_map(&ctx, "patched", &proj, 50.0, 50.0);
        if full {
            for (p1, sealed) in [(20.0, false), (20.0, true), (50.0, false), (50.0, true)] {
                run(
                    &ctx,
                    &format!(
                        "C1={p1} C2=0 {}, no weight",
                        if sealed { "sealed" } else { "vented" }
                    ),
                    &prep(&proj, p1, 0.0, sealed),
                    600,
                );
            }
            let pts: Vec<String> = [
                (20.0, 0.0),
                (50.0, 0.0),
                (0.0, 50.0),
                (20.0, 50.0),
                (50.0, 50.0),
            ]
            .iter()
            .map(|&(a, b)| loaded_point(&ctx, &proj, a, b))
            .collect();
            println!("  2 kg payload: {}", pts.join(" | "));
        }
    }
}
