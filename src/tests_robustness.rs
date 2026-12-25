//! Degenerate-input robustness: bad pattern edits and damaged project files must never panic
//! the mesher or solver.

use std::collections::BTreeMap;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Arc, Mutex};

use crate::model::storage::load_project_file;
use crate::model::types::*;
use crate::sim::InflatableSolver;

/// Small deterministic generator (xorshift64*), so every failure reproduces from its seed.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn below(&mut self, n: usize) -> usize {
        ((self.next() >> 33) as usize) % n.max(1)
    }
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
}

const MUTATIONS: [&str; 20] = [
    "coincident vertices",
    "all vertices on one point",
    "collinear piece",
    "scrambled (self-crossing) outline",
    "truncated outline",
    "no anchors",
    "one anchor",
    "NaN vertex",
    "far-away vertex",
    "removed piece (dangling seams)",
    "out-of-range side index",
    "missing side index / line id",
    "seam with duplicated member",
    "seam with no members",
    "empty or tiny hole",
    "hole outside piece",
    "degenerate internal line",
    "internal line outside piece",
    "duplicate piece id",
    "chamber references removed",
];

fn mutate(p: &mut InflatableProject, kind: usize, rng: &mut Rng) {
    if p.pieces.is_empty() {
        return;
    }
    let pi = rng.below(p.pieces.len());
    let nv = p.pieces[pi].vertices.len();
    let si = rng.below(p.seams.len());
    let vert = |x: f64, y: f64, i: usize| PatternVertex {
        id: format!("fz{i}"),
        x,
        y,
        is_anchor: true,
    };
    match kind {
        0 if nv > 1 => {
            let i = rng.below(nv);
            let (x, y) = (p.pieces[pi].vertices[i].x, p.pieces[pi].vertices[i].y);
            let v = &mut p.pieces[pi].vertices[(i + 1) % nv];
            (v.x, v.y) = (x, y);
        }
        1 => p.pieces[pi]
            .vertices
            .iter_mut()
            .for_each(|v| (v.x, v.y) = (1.0, 1.0)),
        2 => p.pieces[pi].vertices.iter_mut().for_each(|v| v.y = 0.0),
        3 if nv > 2 => {
            for _ in 0..3 {
                let (a, b) = (rng.below(nv), rng.below(nv));
                p.pieces[pi].vertices.swap(a, b);
            }
        }
        4 => p.pieces[pi].vertices.truncate(rng.below(3)),
        5 => p.pieces[pi]
            .vertices
            .iter_mut()
            .for_each(|v| v.is_anchor = false),
        6 => {
            let k = rng.below(nv);
            for (i, v) in p.pieces[pi].vertices.iter_mut().enumerate() {
                v.is_anchor = i == k;
            }
        }
        7 if nv > 0 => p.pieces[pi].vertices[rng.below(nv)].x = f64::NAN,
        8 if nv > 0 => p.pieces[pi].vertices[rng.below(nv)].x = 1e4 * (rng.unit() - 0.5),
        9 => {
            p.pieces.remove(pi);
        }
        10 if !p.seams.is_empty() => p.seams[si]
            .members
            .iter_mut()
            .for_each(|m| m.side_index = Some(99)),
        11 if !p.seams.is_empty() => p.seams[si].members.iter_mut().for_each(|m| {
            m.side_index = None;
            m.internal_line_id = None;
            m.kind = SeamMemberKind::Internal;
        }),
        12 if !p.seams.is_empty() => {
            if let Some(m) = p.seams[si].members.first().cloned() {
                p.seams[si].members = vec![m.clone(), m];
            }
        }
        13 if !p.seams.is_empty() => p.seams[si].members.clear(),
        14 | 15 => {
            let n = if kind == 14 { rng.below(4) } else { 4 };
            let (r, off) = if kind == 14 {
                (1e-9, 0.0)
            } else {
                (3.0, 500.0)
            };
            let (cx, cy) = p.pieces[pi]
                .vertices
                .first()
                .map_or((0.0, 0.0), |v| (v.x, v.y));
            let vertices = (0..n)
                .map(|i| {
                    let a = i as f64 * std::f64::consts::FRAC_PI_2;
                    vert(cx + off + r * a.cos(), cy + r * a.sin(), i)
                })
                .collect();
            p.pieces[pi]
                .holes
                .get_or_insert_default()
                .push(PatternHole {
                    id: "fz_hole".into(),
                    name: "fz".into(),
                    vertices,
                    symmetry_link: None,
                });
        }
        16 | 17 => {
            let n = if kind == 16 { rng.below(3) } else { 2 };
            let far = if kind == 16 { 0.0 } else { 300.0 };
            let points = (0..n)
                .map(|i| Vec2::new(far * i as f64, far * i as f64))
                .collect();
            p.pieces[pi].internal_lines.push(InternalSewLine {
                id: "fz_line".into(),
                name: "fz".into(),
                points,
                closed: rng.below(2) == 0,
                point_anchors: Vec::new(),
                is_fold_line: false,
            });
        }
        18 => {
            let mut c = p.pieces[pi].clone();
            c.vertices.truncate(3);
            p.pieces.push(c);
        }
        19 => p.chambers.clear(),
        _ => {}
    }
}

fn base_projects() -> Vec<(String, InflatableProject)> {
    use crate::model::presets::*;
    let mut out = vec![
        ("knee".to_string(), create_knee_actuator_preset()),
        ("reference".into(), create_reference_actuator_preset()),
        ("pillow".into(), create_simple_pillow_preset()),
    ];
    for s in [
        "50cm_2-chamber_lifting_arm_with_patch",
        "knee_v3",
        "shoulder_design2_cone",
        "leg_3joint_quadruped",
        "tube",
    ] {
        let p = std::path::PathBuf::from(format!("samples/{s}.json"));
        out.push((s.into(), load_project_file(&p).expect("sample loads")));
    }
    for (_, p) in &mut out {
        p.sim_settings.mesh_resolution_cm = 6.0;
    }
    out
}

#[test]
fn degenerate_patterns_never_panic_mesher_or_solver() {
    let rounds: u64 = std::env::var("PPL_FUZZ_ROUNDS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(1);
    let only = std::env::var("PPL_FUZZ_BASE").ok();
    let trace = std::env::var_os("PPL_FUZZ_TRACE").is_some();
    let bases = base_projects();
    let site = Arc::new(Mutex::new(String::new()));
    let prev = std::panic::take_hook();
    let me = std::thread::current().id();
    {
        let site = site.clone();
        std::panic::set_hook(Box::new(move |i| {
            if std::thread::current().id() == me || i.location().is_some() {
                *site.lock().unwrap() = format!("{i}").replace('\n', " ");
            }
        }));
    }
    let mut failures: BTreeMap<String, (usize, String)> = BTreeMap::new();
    let mut cases = 0;
    for round in 0..rounds {
        for (bi, (name, base)) in bases.iter().enumerate() {
            if only.as_ref().is_some_and(|o| o != name) {
                continue;
            }
            for (k, label) in MUTATIONS.iter().enumerate() {
                let seed = 1 + round * 10_000 + (bi * 100 + k) as u64;
                let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15));
                let mut proj = base.clone();
                mutate(&mut proj, k, &mut rng);
                cases += 1;
                for stage in ["build", "validate", "live-update"] {
                    if trace {
                        println!("CASE {name}, {label}, seed {seed}, {stage}");
                    }
                    let r = catch_unwind(AssertUnwindSafe(|| match stage {
                        "build" => {
                            let mut s = InflatableSolver::new(&proj);
                            // A vertex tens of metres away makes a huge self-crossing mesh whose
                            // CPU contact step takes minutes; its build is still checked.
                            if MUTATIONS[k] != "far-away vertex" && s.mesh.num_triangles < 4_000 {
                                s.set_stabilization_modes(true, false);
                                s.step(1.0 / 60.0, 1, 1);
                            }
                            s.get_telemetry();
                        }
                        "validate" => {
                            crate::model::validation::validate_project(&proj);
                        }
                        _ => {
                            let mut s = InflatableSolver::new(base);
                            s.update_live_parameters(&proj);
                        }
                    }));
                    if r.is_err() {
                        let e = failures
                            .entry(site.lock().unwrap().clone())
                            .or_insert((0, format!("{name}, {label}, seed {seed}, {stage}")));
                        e.0 += 1;
                    }
                }
            }
        }
    }
    std::panic::set_hook(prev);
    println!("{cases} cases");
    for (k, (n, ex)) in &failures {
        println!("PANIC x{n}: {k}  e.g. {ex}");
    }
    assert!(failures.is_empty(), "{} distinct panics", failures.len());
}

#[test]
fn saving_is_atomic_and_never_destroys_the_previous_file() {
    use crate::model::storage::{save_project_file, write_file_atomic};
    let dir = std::env::temp_dir().join(format!("ppl_atomic_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("proj.json");
    let good = crate::model::presets::create_simple_pillow_preset();
    let entries = || std::fs::read_dir(&dir).unwrap().count();

    save_project_file(&path, &good).unwrap();
    let mut renamed = good.clone();
    renamed.name = "second".into();
    save_project_file(&path, &renamed).unwrap();
    assert_eq!(load_project_file(&path).unwrap().name, "second");
    assert_eq!(entries(), 1, "no temporary file is left behind");

    // A project that would not load again must not replace the good file.
    let mut bad = good.clone();
    bad.pieces[0].vertices[0].x = f64::NAN;
    assert!(save_project_file(&path, &bad).is_err());
    assert_eq!(load_project_file(&path).unwrap().name, "second");

    // A failed replace (target is a folder) reports an error and cleans up.
    let sub = dir.join("folder");
    std::fs::create_dir_all(sub.join("x")).unwrap();
    assert!(write_file_atomic(&sub, b"data").is_err());
    assert_eq!(entries(), 2);

    #[cfg(unix)]
    {
        let link = dir.join("link.json");
        std::os::unix::fs::symlink(&path, &link).unwrap();
        save_project_file(&link, &good).unwrap();
        assert!(link.symlink_metadata().unwrap().is_symlink());
        assert_eq!(load_project_file(&path).unwrap().name, good.name);
    }

    let mut perms = std::fs::metadata(&path).unwrap().permissions();
    perms.set_readonly(true);
    std::fs::set_permissions(&path, perms).unwrap();
    assert!(save_project_file(&path, &renamed).is_err());
    assert_eq!(load_project_file(&path).unwrap().name, good.name);
    std::fs::remove_dir_all(&dir).unwrap();
}

/// Edge recovery used to flip the same diagonal forever when outline edges crossed.
#[test]
fn self_crossing_outline_meshes_without_hanging() {
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        for (name, k, seed) in [
            ("50cm_2-chamber_lifting_arm_with_patch", 3, 10304_u64),
            ("knee", 3, 20004),
        ] {
            let mut p = base_projects().into_iter().find(|b| b.0 == name).unwrap().1;
            mutate(
                &mut p,
                k,
                &mut Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15)),
            );
            crate::sim::build_sim_mesh(&p);
        }
        tx.send(()).unwrap();
    });
    rx.recv_timeout(std::time::Duration::from_secs(60))
        .expect("meshing a self-crossing outline must terminate");
}

#[test]
fn failed_build_becomes_an_error_and_an_empty_solver_stands_in() {
    use crate::sim::{GpuInflatableSolver, RenderVisualParams};
    use crate::ui::app::{catch_build, without_geometry};

    assert_eq!(catch_build(|| 7), Ok(7));
    let e = catch_build(|| -> i32 { panic!("bad piece {}", 3) }).unwrap_err();
    assert_eq!(e, "bad piece 3");

    // The stand-in must survive everything the app does each frame with the full project.
    let full = crate::model::presets::create_knee_actuator_preset();
    let empty = without_geometry(&full);
    let mut cpu = InflatableSolver::new(&empty);
    cpu.update_live_parameters(&full);
    cpu.step(1.0 / 60.0, 4, 2);
    assert_eq!(cpu.get_telemetry().triangle_count, 0);
    if let Some(ctx) = crate::tests::test_gpu() {
        let mut gpu = GpuInflatableSolver::new(ctx, &empty);
        gpu.update_live_parameters(&full);
        gpu.step_async(1.0 / 60.0, 4, 2, RenderVisualParams::default());
        assert_eq!(gpu.get_telemetry().triangle_count, 0);
    }
}

/// Seams between two pinned base pieces must not gain tension just because the solver works
/// harder: pins aimed at two points 0.15 mm apart used to read 5 -> 63 N/cm from 36x2 to 96x6
/// on this tube and flagged it as close to ripping.
#[test]
fn pinned_base_seam_tension_does_not_grow_with_solver_effort() {
    use crate::sim::{GpuInflatableSolver, RenderVisualParams};
    let mut proj = load_project_file(std::path::Path::new("samples/tube.json")).unwrap();
    proj.sim_settings.mesh_resolution_cm = 3.0;
    proj.sim_settings.stabilize_base = true;

    let mut cpu = InflatableSolver::new(&proj);
    let base = &cpu.mesh.base_stabilize_vertices;
    let pinned_seam: Vec<usize> = (0..cpu.mesh.seam_stitches.len())
        .filter(|&i| {
            let st = &cpu.mesh.seam_stitches[i];
            base.contains(&st.v_a) && base.contains(&st.v_b)
        })
        .collect();
    assert!(!pinned_seam.is_empty(), "tube base seam is pinned");
    for _ in 0..60 {
        cpu.step(1.0 / 60.0, 96, 6);
    }
    let worst = pinned_seam
        .iter()
        .map(|&i| cpu.stitch_tension_n_per_cm[i])
        .fold(0.0, f64::max);
    assert!(worst < 5.0, "CPU pinned seam reads {worst:.1} N/cm");

    if let Some(ctx) = crate::tests::test_gpu() {
        let mut gpu = GpuInflatableSolver::new(ctx, &proj);
        for _ in 0..60 {
            gpu.step_sync(1.0 / 60.0, 96, 6, RenderVisualParams::default());
        }
        let (g, c) = (
            gpu.get_telemetry().max_seam_tension_n_per_cm,
            cpu.get_telemetry().max_seam_tension_n_per_cm,
        );
        assert!(
            (g - c).abs() < 0.25 * c,
            "peak seam tension GPU {g:.1} vs CPU {c:.1} N/cm"
        );
    }
}

/// The solver's work split must depend on the pattern only, not on the computer's core count.
#[test]
fn cpu_results_do_not_depend_on_thread_count() {
    let mut proj = load_project_file(std::path::Path::new("samples/tube.json")).unwrap();
    proj.sim_settings.mesh_resolution_cm = 1.5;
    let run = |threads: usize| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(|| {
                let mut s = InflatableSolver::new(&proj);
                assert!(s.mesh.tri_partition.domains.len() > 1, "mesh is split");
                for _ in 0..5 {
                    s.step(1.0 / 60.0, 18, 2);
                }
                s.positions
            })
    };
    let one = run(1);
    assert!(one == run(2), "1 vs 2 threads");
    assert!(one == run(5), "1 vs 5 threads");
}

/// The app opens with this design, so it must not greet a new user with a failure or a warning,
/// at rest or anywhere up to the top of the default pressure slider.
#[test]
fn default_design_is_valid_and_safe() {
    let mut proj = crate::model::presets::create_default_project();
    let issues = crate::model::validation::validate_project(&proj);
    assert!(issues.is_empty(), "default design has issues: {issues:?}");

    let mut s = InflatableSolver::new(&proj);
    let slider_max = crate::ui::prefs::UiPrefs::default().pressure_slider_max_kpa;
    let mut bends = Vec::new();
    for c2_kpa in [0.0, slider_max] {
        proj.chambers[1].pressure_kpa = c2_kpa;
        s.update_live_parameters(&proj);
        for _ in 0..180 {
            s.step(1.0 / 60.0, 36, 2);
        }
        let t = s.get_telemetry();
        println!(
            "[Default design] C2={c2_kpa} kPa: SF={:.2} {} bend={:.1}",
            t.overall_safety_factor, t.failure_mode, t.bend_angle_deg
        );
        assert_eq!(t.failure_mode, "Safe", "C2 = {c2_kpa} kPa");
        assert_eq!(t.intersection_count, 0, "C2 = {c2_kpa} kPa");
        bends.push(t.bend_angle_deg);
    }
    assert!(
        bends[1] > bends[0] + 8.0,
        "inflating C2 bends it: {bends:?}"
    );
}
