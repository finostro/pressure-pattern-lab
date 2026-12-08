use crate::model::patch::{
    PatchShape, PatchSpec, PatchStitchPattern, apply_patch_preview, compute_interior_patch_preview,
    compute_seam_bridge_preview,
};
use crate::model::storage::{parse_project_json, save_project_file, serialize_project_json};
use crate::model::types::{InflatableProject, PatchLink, Vec2, fabric_presets};
use crate::model::validation::validate_project;
use crate::sim::{InflatableSolver, SolverMethod};

fn load_arm_with_patch() -> InflatableProject {
    let json = std::fs::read_to_string("samples/50cm_2-chamber_lifting_arm_with_patch.json")
        .expect("read 50cm_2-chamber_lifting_arm_with_patch.json");
    parse_project_json(&json).expect("parse sample")
}

fn strip_patch(orig: &InflatableProject) -> InflatableProject {
    let mut p = orig.clone();
    let patch_ids: std::collections::HashSet<String> = p
        .pieces
        .iter()
        .filter(|pc| {
            pc.id == "piece_123"
                || pc.patch_link.is_some()
                || (pc.chamber_in.is_none() && pc.chamber_out.is_none())
        })
        .map(|pc| pc.id.clone())
        .collect();
    p.pieces.retain(|pc| !patch_ids.contains(&pc.id));
    for pc in &mut p.pieces {
        if pc.id == "arm_prox_tube" || pc.id == "arm_dist_tube" {
            pc.internal_lines.clear();
        }
    }
    p.seams
        .retain(|s| s.members.iter().all(|m| !patch_ids.contains(&m.piece_id)));
    p
}

#[test]
fn validation_detects_pressurized_patch_and_duplicate_seam() {
    let mut proj = strip_patch(&load_arm_with_patch());
    let spec = PatchSpec {
        shape: PatchShape::Rectangle,
        stitch: PatchStitchPattern::BoxX,
        width_cm: 5.0,
        height_cm: 8.0,
        angle_deg: 0.0,
        material_override: None,
        seam_allowance_cm: Some(0.0),
        name: Some("Misconfigured Patch".into()),
    };
    let prev = compute_seam_bridge_preview(&proj, "arm_dist_tube", 0, 0.0, &spec).unwrap();
    let res = apply_patch_preview(&mut proj, &prev, &spec).unwrap();

    // Deliberately misconfigure: assign chamber_in = Some(1) to the patch and duplicate one seam
    proj.pieces
        .iter_mut()
        .find(|p| p.id == res.patch_piece_id)
        .unwrap()
        .chamber_in = Some(1);
    let mut dup_seam = proj
        .seams
        .iter()
        .find(|s| s.members.iter().any(|m| m.piece_id == res.patch_piece_id))
        .unwrap()
        .clone();
    dup_seam.id = "seam_dup_test".into();
    dup_seam.name = "Duplicate Seam".into();
    proj.seams.push(dup_seam);

    let issues = validate_project(&proj);
    assert!(
        issues.iter().any(|i| i.message.contains("duplicates Seam")),
        "Expected duplicate seam warning, got: {issues:?}"
    );
    assert!(
        issues
            .iter()
            .any(|i| i.message.contains("reinforcement patch")
                && i.message.contains("Outside/Outside")),
        "Expected pressurized reinforcement patch warning, got: {issues:?}"
    );
}

#[test]
fn sample_arm_with_patch_is_clean_and_live_linked() {
    let proj = load_arm_with_patch();
    let issues = validate_project(&proj);
    assert!(
        issues.is_empty(),
        "Sample arm with reinforcement patches should have 0 validation issues, got: {issues:?}"
    );
    let patches: Vec<_> = proj
        .pieces
        .iter()
        .filter(|p| matches!(p.patch_link, Some(PatchLink::SeamBridge { .. })))
        .collect();
    assert_eq!(
        patches.len(),
        3,
        "Expected 3 live-linked SeamBridge hinge patches in sample file"
    );
    for p in &patches {
        assert_eq!(
            p.chamber_in, None,
            "Patch {} must be Outside/Outside",
            p.name
        );
        assert_eq!(
            p.chamber_out, None,
            "Patch {} must be Outside/Outside",
            p.name
        );
    }

    let mut coarse = proj.clone();
    coarse.sim_settings.mesh_resolution_cm = 2.0;
    let solver = InflatableSolver::new(&coarse);
    for p in &patches {
        let range = solver
            .mesh
            .piece_ranges
            .iter()
            .find(|r| r.piece_id == p.id)
            .expect("patch mesh range");
        let ch_tris = (range.tri_start..range.tri_end)
            .filter(|&t| solver.mesh.tri_chamber_in[t] >= 0 || solver.mesh.tri_chamber_out[t] >= 0)
            .count();
        assert_eq!(
            ch_tris, 0,
            "Patch {} must have 0 pressurized triangles",
            p.name
        );
    }
    let init_ov = solver.get_telemetry().overlap_liters;
    assert!(
        init_ov < 0.01,
        "Sample arm with patches must have ~0 initial overlap, got {init_ov:.4} L"
    );
}

#[test]
fn overlap_metric_no_false_positive_on_initial_arm_and_newton_updates_cache() {
    let base = strip_patch(&load_arm_with_patch());
    let s = InflatableSolver::new(&base);
    let init_ov = s.get_telemetry().overlap_liters;
    assert!(
        init_ov < 0.02,
        "Initial un-inflated lifting arm should not report false high overlap, got {init_ov:.4} L"
    );

    // Quick 2-second Newton-IPC step on a coarse version verifies cached_overlap_liters is updated
    let mut coarse = base;
    coarse.sim_settings.mesh_resolution_cm = 3.0;
    let mut nipc = InflatableSolver::new(&coarse);
    nipc.set_method(SolverMethod::NewtonIpc);
    let _ = nipc.newton_ipc_solve(2.0);
    let tel = nipc.get_telemetry();
    let actual = nipc.compute_chamber_overlap_liters();
    assert!(
        (tel.overlap_liters - actual).abs() < 1e-6,
        "Newton-IPC telemetry overlap ({:.6}L) must stay synced with actual ({:.6}L)",
        tel.overlap_liters,
        actual
    );
}

#[test]
fn reinforcement_patch_seam_bridge_and_interior_generation() {
    let base = strip_patch(&load_arm_with_patch());

    // 1. Seam-bridging patches across Top Hinge Seam (Box-X, Cross, PerimeterOnly)
    for stitch in [
        PatchStitchPattern::BoxX,
        PatchStitchPattern::Cross,
        PatchStitchPattern::PerimeterOnly,
    ] {
        let mut proj = base.clone();
        let spec = PatchSpec {
            shape: PatchShape::Rectangle,
            stitch,
            width_cm: 5.0,
            height_cm: 8.0,
            angle_deg: 0.0,
            material_override: Some(fabric_presets()[2].clone()), // TPU 210D
            seam_allowance_cm: Some(0.0),
            name: None,
        };
        let p_left = compute_seam_bridge_preview(&proj, "arm_dist_tube", 0, 0.0, &spec)
            .expect("left bridge preview");
        assert!(p_left.is_bridge);
        assert_eq!(p_left.footprints.len(), 2);
        let r_left = apply_patch_preview(&mut proj, &p_left, &spec).expect("apply left");

        let p_right = compute_seam_bridge_preview(&proj, "arm_dist_tube", 0, 1.0, &spec)
            .expect("right bridge preview");
        let r_right = apply_patch_preview(&mut proj, &p_right, &spec).expect("apply right");

        let issues = validate_project(&proj);
        assert!(
            issues.is_empty(),
            "Generated {stitch:?} bridge patches should have 0 validation issues, got: {issues:?}"
        );

        // Verify JSON round-trip & 0 pressurized triangles on patch pieces
        let roundtrip = parse_project_json(&serialize_project_json(&proj).unwrap()).unwrap();
        let mut rt_coarse = roundtrip;
        rt_coarse.sim_settings.mesh_resolution_cm = 2.5;
        let solver = InflatableSolver::new(&rt_coarse);
        for pid in [&r_left.patch_piece_id, &r_right.patch_piece_id] {
            let range = solver
                .mesh
                .piece_ranges
                .iter()
                .find(|r| &r.piece_id == pid)
                .expect("patch mesh range");
            assert_eq!(range.chamber_in, None);
            assert_eq!(range.chamber_out, None);
            let ch_tris = (range.tri_start..range.tri_end)
                .filter(|&t| {
                    solver.mesh.tri_chamber_in[t] >= 0 || solver.mesh.tri_chamber_out[t] >= 0
                })
                .count();
            assert_eq!(
                ch_tris, 0,
                "Reinforcement patch ({stitch:?}) must have 0 pressurized chamber triangles"
            );
        }
        assert!(
            solver.get_telemetry().overlap_liters < 0.02,
            "Dual bridge patch init overlap must be ~0"
        );
    }

    // 2. Single-piece interior patches (Rectangle, Octagon, Oval)
    for (shape, stitch) in [
        (PatchShape::Rectangle, PatchStitchPattern::BoxX),
        (PatchShape::Octagon, PatchStitchPattern::Cross),
        (PatchShape::Oval, PatchStitchPattern::PerimeterOnly),
    ] {
        let mut proj = base.clone();
        let spec = PatchSpec {
            shape,
            stitch,
            width_cm: 6.0,
            height_cm: 4.5,
            angle_deg: 20.0,
            material_override: None,
            seam_allowance_cm: Some(0.0),
            name: None,
        };
        let prev =
            compute_interior_patch_preview(&proj, "arm_dist_tube", Vec2::new(28.0, 16.0), &spec)
                .expect("interior preview");
        assert!(!prev.is_bridge);
        assert!(prev.footprints[0].fits_inside);
        let res = apply_patch_preview(&mut proj, &prev, &spec).expect("apply interior");
        let issues = validate_project(&proj);
        assert!(
            issues.is_empty(),
            "Generated interior {shape:?}/{stitch:?} patch should have 0 validation issues, got: {issues:?}"
        );

        proj.sim_settings.mesh_resolution_cm = 2.5;
        let solver = InflatableSolver::new(&proj);
        let range = solver
            .mesh
            .piece_ranges
            .iter()
            .find(|r| r.piece_id == res.patch_piece_id)
            .expect("interior patch range");
        let ch_tris = (range.tri_start..range.tri_end)
            .filter(|&t| solver.mesh.tri_chamber_in[t] >= 0 || solver.mesh.tri_chamber_out[t] >= 0)
            .count();
        assert_eq!(ch_tris, 0);
    }
}

#[test]
fn linked_patch_syncs_when_modifying_seams_in_patched_cloth() {
    use crate::model::geometry::{
        add_curve_point_on_internal_segment, get_piece_bounds, get_seam_member_length,
        move_internal_line_point, propagate_seam_lengths, propagate_symmetry,
        remove_point_from_internal_line, scale_piece_xy, split_internal_line_with_remap,
        translate_internal_line,
    };
    use crate::model::patch::set_linked_patch_stitch;
    use crate::model::types::{PatchLink, PatchStitchKind};
    use crate::model::validation::delete_pieces;

    let assert_all_patch_seams_matched = |proj: &InflatableProject, patch_id: &str, label: &str| {
        let issues = validate_project(proj);
        assert!(
            issues.is_empty(),
            "[{label}] expected 0 validation issues, got: {issues:?}"
        );
        let patch_seams: Vec<_> = proj
            .seams
            .iter()
            .filter(|s| s.members.iter().any(|m| m.piece_id == patch_id))
            .collect();
        assert!(!patch_seams.is_empty(), "[{label}] patch should have seams");
        for s in patch_seams {
            let p0 = proj
                .pieces
                .iter()
                .find(|p| p.id == s.members[0].piece_id)
                .unwrap();
            let p1 = proj
                .pieces
                .iter()
                .find(|p| p.id == s.members[1].piece_id)
                .unwrap();
            let l0 = get_seam_member_length(p0, &s.members[0]);
            let l1 = get_seam_member_length(p1, &s.members[1]);
            assert!(
                (l0 - l1).abs() < 0.15,
                "[{label}] seam '{}' length mismatch: {l0:.3} vs {l1:.3} cm",
                s.name
            );
        }
    };

    // === A. Seam-bridging patch sync ===
    let mut proj = strip_patch(&load_arm_with_patch());
    let spec = PatchSpec {
        shape: PatchShape::Rectangle,
        stitch: PatchStitchKind::BoxX,
        width_cm: 5.0,
        height_cm: 8.0,
        angle_deg: 0.0,
        material_override: None,
        seam_allowance_cm: Some(0.0),
        name: None,
    };
    let prev = compute_seam_bridge_preview(&proj, "arm_dist_tube", 0, 0.5, &spec).unwrap();
    let res = apply_patch_preview(&mut proj, &prev, &spec).unwrap();
    let patch_id = res.patch_piece_id.clone();

    let (piece_a_id, outline_a_id, piece_b_id, outline_b_id) = match proj
        .pieces
        .iter()
        .find(|p| p.id == patch_id)
        .unwrap()
        .patch_link
        .clone()
        .unwrap()
    {
        PatchLink::SeamBridge {
            piece_a_id,
            outline_a_line_id,
            piece_b_id,
            outline_b_line_id,
            ..
        } => (piece_a_id, outline_a_line_id, piece_b_id, outline_b_line_id),
        _ => panic!("expected SeamBridge link"),
    };
    assert_all_patch_seams_matched(&proj, &patch_id, "bridge init");
    let orig_bounds = get_piece_bounds(proj.pieces.iter().find(|p| p.id == patch_id).unwrap());

    // A1. Drag interior corner a1 deeper + wider on Host A -> patch A-half morphs into trapezoid!
    {
        let pa = proj
            .pieces
            .iter()
            .find(|p| p.id == piece_a_id)
            .unwrap()
            .clone();
        let pt1 = pa
            .internal_lines
            .iter()
            .find(|l| l.id == outline_a_id)
            .unwrap()
            .points[1];
        let moved = move_internal_line_point(&pa, &outline_a_id, 1, pt1.x - 1.5, pt1.y + 3.0);
        *proj.pieces.iter_mut().find(|p| p.id == piece_a_id).unwrap() = moved;
        proj = propagate_seam_lengths(&proj, &piece_a_id);
    }
    let b_after_corner = get_piece_bounds(proj.pieces.iter().find(|p| p.id == patch_id).unwrap());
    assert!(
        b_after_corner.height > orig_bounds.height + 1.5,
        "Patch height should grow when dragging Host A corner deeper: {:.2} -> {:.2}",
        orig_bounds.height,
        b_after_corner.height
    );
    assert_all_patch_seams_matched(&proj, &patch_id, "bridge corner drag");

    // A2. Drag seam endpoint a0 along bridged seam -> Host B endpoint & patch width update together!
    let b0_before = proj
        .pieces
        .iter()
        .find(|p| p.id == piece_b_id)
        .unwrap()
        .internal_lines
        .iter()
        .find(|l| l.id == outline_b_id)
        .unwrap()
        .points[0];
    {
        let pa = proj
            .pieces
            .iter()
            .find(|p| p.id == piece_a_id)
            .unwrap()
            .clone();
        let pt0 = pa
            .internal_lines
            .iter()
            .find(|l| l.id == outline_a_id)
            .unwrap()
            .points[0];
        let moved = move_internal_line_point(&pa, &outline_a_id, 0, pt0.x - 3.0, pt0.y);
        *proj.pieces.iter_mut().find(|p| p.id == piece_a_id).unwrap() = moved;
        proj = propagate_seam_lengths(&proj, &piece_a_id);
    }
    let b0_after = proj
        .pieces
        .iter()
        .find(|p| p.id == piece_b_id)
        .unwrap()
        .internal_lines
        .iter()
        .find(|l| l.id == outline_b_id)
        .unwrap()
        .points[0];
    assert!(
        b0_before.dist(b0_after) > 1.0,
        "Dragging Host A seam endpoint must also move Host B seam endpoint along the seam"
    );
    assert_all_patch_seams_matched(&proj, &patch_id, "bridge seam endpoint drag");

    // A3. Split segment 1 of outline_a -> patch piece gains a vertex & extra perimeter seam!
    let verts_before_split = proj
        .pieces
        .iter()
        .find(|p| p.id == patch_id)
        .unwrap()
        .vertices
        .len();
    proj = split_internal_line_with_remap(&proj, &piece_a_id, &outline_a_id, 1, 0.5);
    let verts_after_split = proj
        .pieces
        .iter()
        .find(|p| p.id == patch_id)
        .unwrap()
        .vertices
        .len();
    assert_eq!(verts_after_split, verts_before_split + 1);
    assert_all_patch_seams_matched(&proj, &patch_id, "bridge split");

    // A4. Add curve point on outline_b -> patch piece gains matching non-anchor curve point!
    proj = add_curve_point_on_internal_segment(&proj, &piece_b_id, &outline_b_id, 1, 0.5);
    assert_eq!(
        proj.pieces
            .iter()
            .find(|p| p.id == patch_id)
            .unwrap()
            .vertices
            .len(),
        verts_after_split + 1
    );
    assert_all_patch_seams_matched(&proj, &patch_id, "bridge curve point");

    // A5. Switch stitch pattern live (BoxX -> Cross -> PerimeterOnly)
    assert!(set_linked_patch_stitch(
        &mut proj,
        &patch_id,
        PatchStitchKind::Cross
    ));
    assert_all_patch_seams_matched(&proj, &patch_id, "bridge stitch Cross");
    assert!(set_linked_patch_stitch(
        &mut proj,
        &patch_id,
        PatchStitchKind::PerimeterOnly
    ));
    assert_all_patch_seams_matched(&proj, &patch_id, "bridge stitch PerimeterOnly");

    // A6. Reverse sync: scale the patch piece itself -> Host A & Host B stay in sync!
    {
        let p_snap = proj
            .pieces
            .iter()
            .find(|p| p.id == patch_id)
            .unwrap()
            .clone();
        let scaled = scale_piece_xy(&p_snap, 1.25, 1.3);
        *proj.pieces.iter_mut().find(|p| p.id == patch_id).unwrap() = scaled;
        proj = propagate_seam_lengths(&proj, &patch_id);
    }
    assert_all_patch_seams_matched(&proj, &patch_id, "bridge reverse patch scale");

    // A7. Deleting the linked patch removes its managed internal lines on both host pieces!
    delete_pieces(&mut proj, &[patch_id]);
    assert!(
        proj.pieces
            .iter()
            .find(|p| p.id == piece_a_id)
            .unwrap()
            .internal_lines
            .is_empty(),
        "Deleting linked patch should clean up its internal lines on Host A"
    );
    assert!(
        proj.pieces
            .iter()
            .find(|p| p.id == piece_b_id)
            .unwrap()
            .internal_lines
            .is_empty(),
        "Deleting linked patch should clean up its internal lines on Host B"
    );

    // === B. Single-piece Interior patch sync ===
    let mut proj2 = strip_patch(&load_arm_with_patch());
    let prev2 =
        compute_interior_patch_preview(&proj2, "arm_dist_tube", Vec2::new(28.0, 16.0), &spec)
            .unwrap();
    let res2 = apply_patch_preview(&mut proj2, &prev2, &spec).unwrap();
    let ipatch_id = res2.patch_piece_id.clone();
    let i_outline_id = match proj2
        .pieces
        .iter()
        .find(|p| p.id == ipatch_id)
        .unwrap()
        .patch_link
        .clone()
        .unwrap()
    {
        PatchLink::Interior {
            host_outline_line_id,
            ..
        } => host_outline_line_id,
        _ => panic!("expected Interior link"),
    };
    assert_all_patch_seams_matched(&proj2, &ipatch_id, "interior init");

    // B1. Drag corner of interior outline on host cloth -> patch reshapes identically!
    {
        let host = proj2
            .pieces
            .iter()
            .find(|p| p.id == "arm_dist_tube")
            .unwrap()
            .clone();
        let pt2 = host
            .internal_lines
            .iter()
            .find(|l| l.id == i_outline_id)
            .unwrap()
            .points[2];
        let moved = move_internal_line_point(&host, &i_outline_id, 2, pt2.x + 2.5, pt2.y + 1.8);
        *proj2
            .pieces
            .iter_mut()
            .find(|p| p.id == "arm_dist_tube")
            .unwrap() = moved;
        proj2 = propagate_seam_lengths(&proj2, "arm_dist_tube");
    }
    assert_all_patch_seams_matched(&proj2, &ipatch_id, "interior corner drag");

    // B2. Translate whole outline + split into pentagon + remove point
    {
        let host = proj2
            .pieces
            .iter()
            .find(|p| p.id == "arm_dist_tube")
            .unwrap()
            .clone();
        let moved = translate_internal_line(&host, &i_outline_id, 2.0, -1.0);
        *proj2
            .pieces
            .iter_mut()
            .find(|p| p.id == "arm_dist_tube")
            .unwrap() = moved;
        proj2 = propagate_symmetry(&proj2, "arm_dist_tube");
    }
    assert_all_patch_seams_matched(&proj2, &ipatch_id, "interior translate");

    proj2 = split_internal_line_with_remap(&proj2, "arm_dist_tube", &i_outline_id, 0, 0.5);
    assert_eq!(
        proj2
            .pieces
            .iter()
            .find(|p| p.id == ipatch_id)
            .unwrap()
            .vertices
            .len(),
        5
    );
    assert_all_patch_seams_matched(&proj2, &ipatch_id, "interior split to pentagon");

    proj2 = remove_point_from_internal_line(&proj2, "arm_dist_tube", &i_outline_id, 1);
    assert_eq!(
        proj2
            .pieces
            .iter()
            .find(|p| p.id == ipatch_id)
            .unwrap()
            .vertices
            .len(),
        4
    );
    assert_all_patch_seams_matched(&proj2, &ipatch_id, "interior remove point");
}

#[test]
#[ignore]
fn diag_optimize_arm_joint_patches() {
    let base = strip_patch(&load_arm_with_patch());

    let top_seams_str = |s: &InflatableSolver| -> String {
        let mut seam_peaks: Vec<(f64, usize)> = vec![(0.0, 0); s.mesh.seam_names.len()];
        for (si, st) in s.mesh.seam_stitches.iter().enumerate() {
            let v = s.stitch_tension_n_per_cm[si];
            if v > seam_peaks[st.seam_idx].0 {
                seam_peaks[st.seam_idx] = (v, st.v_a);
            }
        }
        let mut sl: Vec<(&str, f64, usize)> = seam_peaks
            .iter()
            .enumerate()
            .map(|(i, &(v, va))| (s.mesh.seam_names[i].as_str(), v, va))
            .collect();
        sl.sort_by(|a, b| b.1.total_cmp(&a.1));
        sl.iter()
            .take(4)
            .map(|(n, v, va)| {
                let u = s.mesh.rest_uv[va * 2] * 100.0;
                let w = s.mesh.rest_uv[va * 2 + 1] * 100.0;
                format!("{n}:{v:.1}@({u:.1},{w:.1})")
            })
            .collect::<Vec<_>>()
            .join(", ")
    };

    let eval_design = |label: &str, proj: &InflatableProject| {
        let issues = validate_project(proj);
        // 1. Newton-IPC equilibrium (up to 20s)
        let mut s_ni = InflatableSolver::new(proj);
        s_ni.set_method(SolverMethod::NewtonIpc);
        let conv = s_ni.newton_ipc_solve(20.0);
        let tni = s_ni.get_telemetry();
        let lift_ni = tni.weights.first().map(|w| w.lift_cm).unwrap_or(0.0);
        let top_ni = top_seams_str(&s_ni);

        // 2. XPBD 150 frames
        let mut s_x = InflatableSolver::new(proj);
        for _ in 0..150 {
            s_x.step(1.0 / 60.0, 36, 2);
        }
        let tx = s_x.get_telemetry();
        let lift_x = tx.weights.first().map(|w| w.lift_cm).unwrap_or(0.0);
        let top_x = top_seams_str(&s_x);

        println!(
            "\n[{label}] (val_issues={})\n  NIPC(conv={conv}): cloth={:.1} seam={:.1} N/cm | SF={:.2} (c={:.2} s={:.2} {}) | bend={:.1}° lift={:+.2}cm | ov={:.4}L xsec={}\n    top NIPC: {top_ni}\n  XPBD(150f):        cloth={:.1} seam={:.1} N/cm | SF={:.2} (c={:.2} s={:.2} {}) | bend={:.1}° lift={:+.2}cm | ov={:.4}L xsec={}\n    top XPBD: {top_x}",
            issues.len(),
            tni.max_cloth_tension_n_per_cm,
            tni.max_seam_tension_n_per_cm,
            tni.overall_safety_factor,
            tni.cloth_safety_factor,
            tni.seam_safety_factor,
            tni.failure_mode,
            tni.bend_angle_deg,
            lift_ni,
            tni.overlap_liters,
            tni.intersection_count,
            tx.max_cloth_tension_n_per_cm,
            tx.max_seam_tension_n_per_cm,
            tx.overall_safety_factor,
            tx.cloth_safety_factor,
            tx.seam_safety_factor,
            tx.failure_mode,
            tx.bend_angle_deg,
            lift_x,
            tx.overlap_liters,
            tx.intersection_count,
        );
    };

    let spec_base = PatchSpec {
        shape: PatchShape::Rectangle,
        stitch: PatchStitchPattern::BoxX,
        width_cm: 7.0,
        height_cm: 11.0,
        angle_deg: 0.0,
        material_override: None,
        seam_allowance_cm: Some(0.0),
        name: None,
    };

    // 1. Dual 7x13 Box-X (70D) at both hinge corners
    {
        let mut p = base.clone();
        let sp = PatchSpec {
            width_cm: 7.0,
            height_cm: 13.0,
            ..spec_base.clone()
        };
        let mut s_r = sp.clone();
        s_r.name = Some("Hinge Patch Right".into());
        let pr = compute_seam_bridge_preview(&p, "arm_dist_tube", 0, 0.0, &s_r).unwrap();
        apply_patch_preview(&mut p, &pr, &s_r).unwrap();
        let mut s_l = sp.clone();
        s_l.name = Some("Hinge Patch Left".into());
        let pl = compute_seam_bridge_preview(&p, "arm_dist_tube", 0, 1.0, &s_l).unwrap();
        apply_patch_preview(&mut p, &pl, &s_l).unwrap();
        eval_design("E. Dual 7x13 Box-X (70D)", &p);
    }

    // 2. Triple Top Hinge Box-X (7x11 Right + 6x9 Center + 7x11 Left, 70D)
    {
        let mut p = base.clone();
        let sp_side = PatchSpec {
            width_cm: 7.0,
            height_cm: 11.0,
            ..spec_base.clone()
        };
        let sp_mid = PatchSpec {
            width_cm: 6.0,
            height_cm: 9.0,
            ..spec_base.clone()
        };
        let mut s_r = sp_side.clone();
        s_r.name = Some("Hinge Patch Right".into());
        let pr = compute_seam_bridge_preview(&p, "arm_dist_tube", 0, 0.0, &s_r).unwrap();
        apply_patch_preview(&mut p, &pr, &s_r).unwrap();
        let mut s_l = sp_side.clone();
        s_l.name = Some("Hinge Patch Left".into());
        let pl = compute_seam_bridge_preview(&p, "arm_dist_tube", 0, 1.0, &s_l).unwrap();
        apply_patch_preview(&mut p, &pl, &s_l).unwrap();
        let mut s_c = sp_mid.clone();
        s_c.name = Some("Hinge Patch Center".into());
        let pc = compute_seam_bridge_preview(&p, "arm_dist_tube", 0, 0.5, &s_c).unwrap();
        apply_patch_preview(&mut p, &pc, &s_c).unwrap();
        eval_design("F. Triple (7x11 L/R + 6x9 C) Box-X (70D)", &p);
    }
}

#[test]
#[ignore]
fn write_optimized_arm_patch_sample() {
    let mut proj = strip_patch(&load_arm_with_patch());
    let spec_corner = PatchSpec {
        shape: PatchShape::Rectangle,
        stitch: PatchStitchPattern::BoxX,
        width_cm: 7.0,
        height_cm: 11.0,
        angle_deg: 0.0,
        material_override: None,
        seam_allowance_cm: Some(0.0),
        name: None,
    };
    let spec_center = PatchSpec {
        width_cm: 6.0,
        height_cm: 9.0,
        ..spec_corner.clone()
    };

    let mut s_r = spec_corner.clone();
    s_r.name = Some("Hinge Patch Right".into());
    let pr = compute_seam_bridge_preview(&proj, "arm_dist_tube", 0, 0.0, &s_r).unwrap();
    apply_patch_preview(&mut proj, &pr, &s_r).unwrap();

    let mut s_l = spec_corner.clone();
    s_l.name = Some("Hinge Patch Left".into());
    let pl = compute_seam_bridge_preview(&proj, "arm_dist_tube", 0, 1.0, &s_l).unwrap();
    apply_patch_preview(&mut proj, &pl, &s_l).unwrap();

    let mut s_c = spec_center.clone();
    s_c.name = Some("Hinge Patch Center".into());
    let pc = compute_seam_bridge_preview(&proj, "arm_dist_tube", 0, 0.5, &s_c).unwrap();
    apply_patch_preview(&mut proj, &pc, &s_c).unwrap();

    let issues = validate_project(&proj);
    assert!(
        issues.is_empty(),
        "Generated sample must have 0 validation issues, got: {issues:?}"
    );
    save_project_file(
        std::path::Path::new("samples/50cm_2-chamber_lifting_arm_with_patch.json"),
        &proj,
    )
    .expect("save patched sample JSON");
    println!(
        "Saved samples/50cm_2-chamber_lifting_arm_with_patch.json ({} pieces, {} seams)",
        proj.pieces.len(),
        proj.seams.len()
    );
}
