use crate::model::geometry::*;
use crate::model::presets::*;
use crate::model::storage::*;
use crate::model::types::*;
use crate::sim::InflatableSolver;

/// Headless GPU context for tests.
///
/// Returns `None` (and logs a visible skip notice) when no adapter is available, so
/// GPU tests can return early on machines without Vulkan/Metal/DX12. Set
/// `PPL_REQUIRE_GPU=1` (as CI does) to turn a missing adapter into a test failure
/// instead of a silent pass.
pub(crate) fn test_gpu() -> Option<crate::sim::GpuContext> {
    let ctx = crate::sim::GpuContext::new_headless();
    if ctx.is_none() {
        assert!(
            std::env::var_os("PPL_REQUIRE_GPU").is_none(),
            "PPL_REQUIRE_GPU is set but no headless GPU adapter was found"
        );
        eprintln!("SKIPPED: no headless GPU adapter available");
    }
    ctx
}

#[test]
fn cad_symmetry_cutout_split_curve_and_json_roundtrip() {
    // 1. Round-trip JSON for all built-in presets
    for proj in [
        create_knee_actuator_preset(),
        create_reference_actuator_preset(),
        create_simple_pillow_preset(),
    ] {
        let json = serialize_project_json(&proj).expect("serialize");
        let parsed = parse_project_json(&json).expect("parse");
        assert_eq!(parsed.name, proj.name);
        assert_eq!(parsed.pieces.len(), proj.pieces.len());
        assert_eq!(parsed.seams.len(), proj.seams.len());
    }

    // 2. Self-Symmetry live vertex move
    let mut rect = create_rectangle_piece(Some("r1"), "Rect", 40.0, 20.0, 0.0, 0.0, Some(1), None);
    rect.self_symmetry = SelfSymmetryConfig::from_axes(Some(20.0), None);
    let moved = move_vertex_with_self_symmetry(&rect, 1, 46.0, 3.0);
    assert!((moved.vertices[1].x - 46.0).abs() < 1e-6);
    assert!((moved.vertices[0].x - (-6.0)).abs() < 1e-6);
    assert!((moved.vertices[0].y - 3.0).abs() < 1e-6);

    // 3. Scissor split remaps seams without corruption, while curve point keeps segment count
    let pillow = create_simple_pillow_preset();
    let before_sides = get_boundary_sides(&pillow.pieces[0]).len();
    let split = split_side_with_remap(&pillow, "pillow_top", 0, 0.5);
    assert_eq!(get_boundary_sides(&split.pieces[0]).len(), before_sides + 1);
    let seam_right = split.seams.iter().find(|s| s.id == "ps_1").unwrap();
    assert_eq!(seam_right.members[0].side_index, Some(2)); // shifted from 1 -> 2!

    let curved = add_curve_point_on_side(&pillow, "pillow_top", 0, 0.5);
    assert_eq!(get_boundary_sides(&curved.pieces[0]).len(), before_sides); // still 1 segment!
    assert_eq!(
        curved.pieces[0].vertices.len(),
        pillow.pieces[0].vertices.len() + 1
    );

    // 4. Boolean lens cutout + hole triangulation
    let target = create_rectangle_piece(Some("t"), "Target", 40.0, 30.0, 0.0, 0.0, Some(1), None);
    let lens = create_lens_piece(Some("l"), "Lens", 18.0, 8.0, 12, 20.0, 15.0, Some(2), None);
    let (with_hole, _first_hole_side) = cut_hole_with_piece(&target, &lens).expect("cutout");
    assert_eq!(with_hole.holes.as_ref().unwrap().len(), 1);
    let mut hole_proj = create_simple_pillow_preset();
    hole_proj.pieces = vec![with_hole];
    hole_proj.seams.clear();
    let solver = InflatableSolver::new(&hole_proj);
    assert!(solver.mesh.num_triangles > 40);

    // 5. Free X/Y resize (Alt) vs uniform resize
    let free = scale_piece_xy(&rect, 2.0, 0.5);
    let fb = get_piece_bounds(&free);
    assert!((fb.width - 80.0).abs() < 1e-4);
    assert!((fb.height - 10.0).abs() < 1e-4);
}

#[test]
fn dual_xy_self_symmetry_and_mirror_xy_links() {
    // 1. Dual X+Y self-symmetry on a 40x20 rectangle centered at (20, 10)
    let mut rect =
        create_rectangle_piece(Some("r_xy"), "RectXY", 40.0, 20.0, 0.0, 0.0, Some(1), None);
    rect.self_symmetry = SelfSymmetryConfig::from_axes(Some(20.0), Some(10.0));
    assert_eq!(rect.self_symmetry.unwrap().axis, SelfSymmetryAxis::XY);
    assert_eq!(rect.self_symmetry.unwrap().x_coord(), Some(20.0));
    assert_eq!(rect.self_symmetry.unwrap().y_coord(), Some(10.0));

    // Moving corner v1 (40, 0) -> (46, 3) updates all 4 corners symmetrically
    let moved = move_vertex_with_self_symmetry(&rect, 1, 46.0, 3.0);
    assert!((moved.vertices[0].x - (-6.0)).abs() < 1e-6);
    assert!((moved.vertices[0].y - 3.0).abs() < 1e-6);
    assert!((moved.vertices[1].x - 46.0).abs() < 1e-6);
    assert!((moved.vertices[1].y - 3.0).abs() < 1e-6);
    assert!((moved.vertices[2].x - 46.0).abs() < 1e-6);
    assert!((moved.vertices[2].y - 17.0).abs() < 1e-6);
    assert!((moved.vertices[3].x - (-6.0)).abs() < 1e-6);
    assert!((moved.vertices[3].y - 17.0).abs() < 1e-6);

    // 2. On-axis vertices stay locked to their axis and mirror across the other axis
    let mut proj = create_simple_pillow_preset();
    proj.pieces = vec![rect.clone()];
    proj.seams.clear();
    // Split side 0 at midpoint (20, 0) -> on X axis, so adds only 2 anchors: (20, 0) and (20, 20)
    let proj_mid = split_side_with_remap(&proj, "r_xy", 0, 0.5);
    assert_eq!(proj_mid.pieces[0].vertices.len(), 6);
    assert_eq!(get_boundary_sides(&proj_mid.pieces[0]).len(), 6);
    let top_mid_idx = proj_mid.pieces[0]
        .vertices
        .iter()
        .position(|v| (v.x - 20.0).abs() < 0.1 && (v.y - 0.0).abs() < 0.1)
        .expect("top mid");
    let bot_mid_idx = proj_mid.pieces[0]
        .vertices
        .iter()
        .position(|v| (v.x - 20.0).abs() < 0.1 && (v.y - 20.0).abs() < 0.1)
        .expect("bot mid");
    let moved_mid = move_vertex_with_self_symmetry(&proj_mid.pieces[0], top_mid_idx, 25.0, -4.0);
    assert!((moved_mid.vertices[top_mid_idx].x - 20.0).abs() < 1e-6);
    assert!((moved_mid.vertices[top_mid_idx].y - (-4.0)).abs() < 1e-6);
    assert!((moved_mid.vertices[bot_mid_idx].x - 20.0).abs() < 1e-6);
    assert!((moved_mid.vertices[bot_mid_idx].y - 24.0).abs() < 1e-6);

    // 3. Off-axis split adds 4 anchors; off-axis curve adds 4 non-anchors; removing removes all 4
    let proj_split4 = split_side_with_remap(&proj, "r_xy", 0, 0.25);
    assert_eq!(proj_split4.pieces[0].vertices.len(), 8);
    assert_eq!(get_boundary_sides(&proj_split4.pieces[0]).len(), 8);
    let split_v_idx = proj_split4.pieces[0]
        .vertices
        .iter()
        .position(|v| (v.x - 10.0).abs() < 0.1 && (v.y - 0.0).abs() < 0.1)
        .expect("split vertex");
    let proj_removed4 = remove_vertex_with_remap(&proj_split4, "r_xy", split_v_idx);
    assert_eq!(proj_removed4.pieces[0].vertices.len(), 4);
    assert_eq!(get_boundary_sides(&proj_removed4.pieces[0]).len(), 4);

    let proj_curve4 = add_curve_point_on_side(&proj, "r_xy", 0, 0.25);
    assert_eq!(proj_curve4.pieces[0].vertices.len(), 8);
    assert_eq!(get_boundary_sides(&proj_curve4.pieces[0]).len(), 4);

    // 4. Dual X+Y self-symmetry on a centered hole
    let hole_rect = create_rectangle_piece(Some("h1"), "Hole", 10.0, 6.0, 15.0, 7.0, None, None);
    let (mut with_hole, _) = cut_hole_with_piece(&rect, &hole_rect).expect("cutout");
    with_hole.self_symmetry = SelfSymmetryConfig::from_axes(Some(20.0), Some(10.0));
    let hid = with_hole.holes.as_ref().unwrap()[0].id.clone();
    let h_moved = move_hole_vertex_with_self_symmetry(&with_hole, &hid, 0, 13.0, 6.0);
    let hverts = &h_moved.holes.as_ref().unwrap()[0].vertices;
    assert!(
        hverts
            .iter()
            .any(|v| (v.x - 13.0).abs() < 1e-6 && (v.y - 6.0).abs() < 1e-6)
    );
    assert!(
        hverts
            .iter()
            .any(|v| (v.x - 27.0).abs() < 1e-6 && (v.y - 6.0).abs() < 1e-6)
    );
    assert!(
        hverts
            .iter()
            .any(|v| (v.x - 13.0).abs() < 1e-6 && (v.y - 14.0).abs() < 1e-6)
    );
    assert!(
        hverts
            .iter()
            .any(|v| (v.x - 27.0).abs() < 1e-6 && (v.y - 14.0).abs() < 1e-6)
    );

    // 5. Non-uniform scaling updates both X and Y self-symmetry axes
    let scaled = scale_piece_xy(&rect, 2.0, 0.5);
    let sb = get_piece_bounds(&scaled);
    let sym = scaled.self_symmetry.unwrap();
    assert!((sym.x_coord().unwrap() - (sb.min_x + sb.max_x) * 0.5).abs() < 1e-6);
    assert!((sym.y_coord().unwrap() - (sb.min_y + sb.max_y) * 0.5).abs() < 1e-6);

    // 6. Linked SymmetryMode::MirrorXY copy preserves winding & propagates edits
    let mut asym =
        create_rectangle_piece(Some("asym"), "Asym", 20.0, 10.0, 0.0, 0.0, Some(1), None);
    asym.vertices[1].x = 24.0;
    asym.vertices[1].y = 2.0;
    let copy_xy = create_symmetry_copy(&asym, SymmetryMode::MirrorXY);
    assert_eq!(
        copy_xy.symmetry_link.as_ref().unwrap().mode,
        SymmetryMode::MirrorXY
    );
    let signed_area = |verts: &[PatternVertex]| -> f64 {
        let mut a = 0.0;
        for i in 0..verts.len() {
            let p = &verts[i];
            let q = &verts[(i + 1) % verts.len()];
            a += p.x * q.y - q.x * p.y;
        }
        0.5 * a
    };
    assert!(signed_area(&asym.vertices) * signed_area(&copy_xy.vertices) > 0.0);
    // Corner (24, 2) reflected across center (12, 5) -> (0, 8)
    assert!((copy_xy.vertices[1].x - 0.0).abs() < 1e-6);
    assert!((copy_xy.vertices[1].y - 8.0).abs() < 1e-6);

    let mut link_proj = create_simple_pillow_preset();
    link_proj.pieces = vec![asym, copy_xy];
    link_proj.seams.clear();
    link_proj.pieces[0].self_symmetry = SelfSymmetryConfig::from_axes(Some(12.0), Some(5.0));

    // 7. JSON roundtrip (both new XY/MirrorXY and legacy X format)
    let json = serialize_project_json(&link_proj).expect("serialize");
    let parsed = parse_project_json(&json).expect("parse");
    assert_eq!(
        parsed.pieces[0].self_symmetry,
        link_proj.pieces[0].self_symmetry
    );
    assert_eq!(
        parsed.pieces[1].symmetry_link.as_ref().unwrap().mode,
        SymmetryMode::MirrorXY
    );

    let legacy_json = include_str!("../samples/bending_tube.json");
    let legacy_parsed = parse_project_json(legacy_json).expect("parse legacy sample");
    assert!(legacy_parsed.pieces.iter().any(|p| {
        p.self_symmetry
            .is_some_and(|s| s.axis == SelfSymmetryAxis::X)
    }));
}

#[test]
fn cutout_hole_equal_symmetry_tracking() {
    // 1. Cut a hole from a cutter piece — automatically linked with SymmetryMode::Equal
    let panel = create_rectangle_piece(Some("panel"), "Panel", 50.0, 40.0, 0.0, 0.0, Some(1), None);
    let mut cutter = create_rectangle_piece(
        Some("cutter"),
        "Cutter",
        10.0,
        6.0,
        20.0,
        17.0,
        Some(2),
        None,
    );
    let (panel_with_hole, _) = cut_hole_with_piece(&panel, &cutter).expect("cutout");
    let hole_id = panel_with_hole.holes.as_ref().unwrap()[0].id.clone();
    assert_eq!(
        panel_with_hole.holes.as_ref().unwrap()[0].symmetry_link,
        Some(SymmetryLink {
            target_piece_id: "cutter".into(),
            mode: SymmetryMode::Equal,
        })
    );

    // Move cutter off to the side on the 2D canvas and make a linked copy of panel
    cutter.offset_x = 80.0;
    cutter.offset_y = 5.0;
    let panel_copy = create_symmetry_copy(&panel_with_hole, SymmetryMode::Equal);
    let panel_copy_id = panel_copy.id.clone();

    let mut proj = create_simple_pillow_preset();
    proj.pieces = vec![panel_with_hole, cutter, panel_copy];
    proj.seams.clear();

    let hole_bbox_center = |h: &PatternHole| -> Vec2 {
        let b = get_hole_bounds(h);
        Vec2::new((b.min_x + b.max_x) * 0.5, (b.min_y + b.max_y) * 0.5)
    };
    let piece_bbox_center = |p: &PatternPiece| -> Vec2 {
        let b = get_piece_bounds(p);
        Vec2::new((b.min_x + b.max_x) * 0.5, (b.min_y + b.max_y) * 0.5)
    };

    let orig_hole_center = hole_bbox_center(&proj.pieces[0].holes.as_ref().unwrap()[0]);

    // 2. Scale cutter -> hole on panel AND hole on panel_copy track the new size,
    //    preserving the hole's center inside panel!
    proj.pieces[1] = scale_piece_xy(&proj.pieces[1], 1.5, 2.0);
    proj = propagate_symmetry(&proj, "cutter");
    let h0 = &proj.pieces[0].holes.as_ref().unwrap()[0];
    let hb0 = get_hole_bounds(h0);
    let hc0 = hole_bbox_center(h0);
    assert!((hb0.width - 15.0).abs() < 1e-4);
    assert!((hb0.height - 12.0).abs() < 1e-4);
    assert!((hc0.x - orig_hole_center.x).abs() < 1e-4);
    assert!((hc0.y - orig_hole_center.y).abs() < 1e-4);
    let h_copy_b = get_hole_bounds(
        &proj
            .pieces
            .iter()
            .find(|p| p.id == panel_copy_id)
            .unwrap()
            .holes
            .as_ref()
            .unwrap()[0],
    );
    assert!((h_copy_b.width - 15.0).abs() < 1e-4);
    assert!((h_copy_b.height - 12.0).abs() < 1e-4);

    // 3. Split a side on cutter -> hole gets the new anchor too, with ZERO center drift!
    proj = split_side_with_remap(&proj, "cutter", 0, 0.5);
    assert_eq!(proj.pieces[1].vertices.len(), 5);
    assert_eq!(proj.pieces[0].holes.as_ref().unwrap()[0].vertices.len(), 5);
    let hc_after_split = hole_bbox_center(&proj.pieces[0].holes.as_ref().unwrap()[0]);
    assert!((hc_after_split.x - orig_hole_center.x).abs() < 1e-4);
    assert!((hc_after_split.y - orig_hole_center.y).abs() < 1e-4);

    // 4. Reverse direction: edit hole directly (scale & add curve point) -> cutter tracks!
    let cutter_center_before = piece_bbox_center(&proj.pieces[1]);
    proj.pieces[0] = scale_hole_xy(&proj.pieces[0], &hole_id, 0.8, 0.5);
    proj = propagate_symmetry(&proj, "panel");
    let cb = get_piece_bounds(&proj.pieces[1]);
    let cc = piece_bbox_center(&proj.pieces[1]);
    assert!((cb.width - 12.0).abs() < 1e-4);
    assert!((cb.height - 6.0).abs() < 1e-4);
    assert!((cc.x - cutter_center_before.x).abs() < 1e-4);
    assert!((cc.y - cutter_center_before.y).abs() < 1e-4);

    let hole_first_side = get_boundary_sides(&proj.pieces[0])
        .iter()
        .find(|s| s.hole_id.as_deref() == Some(hole_id.as_str()))
        .unwrap()
        .side_index;
    proj = add_curve_point_on_side(&proj, "panel", hole_first_side, 0.5);
    assert_eq!(proj.pieces[0].holes.as_ref().unwrap()[0].vertices.len(), 6);
    assert_eq!(proj.pieces[1].vertices.len(), 6);

    // 5. Translating the hole inside panel does NOT disturb cutter, and cutter edits preserve the new hole position
    let cutter_verts_before = proj.pieces[1].vertices.clone();
    let hole_center_before_move = hole_bbox_center(&proj.pieces[0].holes.as_ref().unwrap()[0]);
    proj.pieces[0] = translate_hole(&proj.pieces[0], &hole_id, 4.0, -3.0);
    proj = propagate_symmetry(&proj, "panel");
    assert_eq!(proj.pieces[1].vertices, cutter_verts_before);
    let moved_hole_center = hole_bbox_center(&proj.pieces[0].holes.as_ref().unwrap()[0]);
    assert!((moved_hole_center.x - (hole_center_before_move.x + 4.0)).abs() < 1e-4);
    assert!((moved_hole_center.y - (hole_center_before_move.y - 3.0)).abs() < 1e-4);

    proj.pieces[1] = scale_piece_uniform(&proj.pieces[1], 1.25);
    proj = propagate_symmetry(&proj, "cutter");
    let h_after = &proj.pieces[0].holes.as_ref().unwrap()[0];
    assert!((get_hole_bounds(h_after).width - 15.0).abs() < 1e-4);
    assert!((hole_bbox_center(h_after).x - moved_hole_center.x).abs() < 1e-4);
    assert!((hole_bbox_center(h_after).y - moved_hole_center.y).abs() < 1e-4);

    // 6. Multiple holes linked to the same cutter stay in sync when editing one hole
    let cutter_for_second = {
        let mut c = proj.pieces[1].clone();
        c.offset_x = 8.0;
        c.offset_y = 8.0;
        c
    };
    let (panel_two_holes, _) =
        cut_hole_with_piece(&proj.pieces[0], &cutter_for_second).expect("second hole");
    proj.pieces[0] = panel_two_holes;
    assert_eq!(proj.pieces[0].holes.as_ref().unwrap().len(), 2);
    proj.pieces[0] = scale_hole_xy(&proj.pieces[0], &hole_id, 0.5, 0.5);
    proj = propagate_symmetry(&proj, "panel");
    let h0_w = get_hole_bounds(&proj.pieces[0].holes.as_ref().unwrap()[0]).width;
    let h1_w = get_hole_bounds(&proj.pieces[0].holes.as_ref().unwrap()[1]).width;
    let c_w = get_piece_bounds(&proj.pieces[1]).width;
    assert!((h0_w - 7.5).abs() < 1e-4);
    assert!((h1_w - 7.5).abs() < 1e-4);
    assert!((c_w - 7.5).abs() < 1e-4);

    // 7. JSON roundtrip + legacy hole JSON without symmetryLink
    let json = serialize_project_json(&proj).expect("serialize");
    let parsed = parse_project_json(&json).expect("parse");
    assert_eq!(
        parsed.pieces[0].holes.as_ref().unwrap()[0].symmetry_link,
        Some(SymmetryLink {
            target_piece_id: "cutter".into(),
            mode: SymmetryMode::Equal,
        })
    );
    let legacy_knee = include_str!("../samples/knee_v2.json");
    let parsed_knee = parse_project_json(legacy_knee).expect("parse legacy knee_v2");
    assert!(
        parsed_knee
            .pieces
            .iter()
            .any(|p| p.holes.as_ref().is_some_and(|hs| !hs.is_empty()))
    );
}

#[test]
fn verify_knee_v3_initial_backtracking_and_zero_step1_tunneling() {
    use crate::sim::{GpuInflatableSolver, RenderVisualParams};
    let raw = std::fs::read_to_string("samples/knee_v3.json").expect("read knee_v3.json");
    let proj = parse_project_json(&raw).expect("parse knee_v3.json");

    // 1. CPU: step 1 must stay intersection-free (no 0->1800 stitch tunneling!) and
    //    step 2 must trigger backtracking rather than ignoring the first breach.
    let mut cpu = InflatableSolver::new(&proj);
    cpu.step(1.0 / 60.0, 18, 2);
    let t1 = cpu.get_telemetry();
    assert_eq!(
        t1.intersection_count, 0,
        "CPU step 1 on knee_v3 must not tunnel 0->1800 intersections (got {})",
        t1.intersection_count
    );
    cpu.step(1.0 / 60.0, 18, 2);
    let t2 = cpu.get_telemetry();
    assert!(
        t2.backtrack_count >= 1 && t2.intersection_count < 32,
        "CPU step 2 on knee_v3 must backtrack and contain intersections (bt={}, isect={})",
        t2.backtrack_count,
        t2.intersection_count
    );

    // 2. GPU sync & async: verify step 1 is clean and async never clobbers clean checkpoint
    if let Some(ctx) = crate::tests::test_gpu() {
        let vis = RenderVisualParams::default();
        let mut gpu = GpuInflatableSolver::new(ctx.clone(), &proj);
        gpu.step_sync(1.0 / 60.0, 18, 2, vis);
        assert_eq!(gpu.get_telemetry().intersection_count, 0);
        gpu.step_sync(1.0 / 60.0, 18, 2, vis);
        let gt2 = gpu.get_telemetry();
        assert!(
            (gt2.backtrack_count >= 1 && gt2.intersection_count < 32)
                || gt2.intersection_count == 0,
            "GPU sync step 2 must contain intersections cleanly (bt={}, isect={})",
            gt2.backtrack_count,
            gt2.intersection_count
        );

        let mut gpu_a = GpuInflatableSolver::new(ctx.clone(), &proj);
        for _ in 0..6 {
            gpu_a.step_async(1.0 / 60.0, 18, 2, vis);
        }
        let gat = gpu_a.get_telemetry();
        assert!(
            gat.backtrack_count >= 1 && gat.intersection_count < 64,
            "GPU async must trigger backtracking without clobbering clean checkpoint (bt={}, isect={})",
            gat.backtrack_count,
            gat.intersection_count
        );

        // 3. Experiment A: knee_v3 with piece_123 & Chamber 2 removed (keeping the X/diamond cutout)
        let mut proj_no_p123 = proj.clone();
        proj_no_p123.pieces.retain(|p| p.id != "piece_123");
        proj_no_p123.chambers.retain(|c| c.id != 2);
        proj_no_p123
            .seams
            .retain(|s| s.members.iter().all(|m| m.piece_id != "piece_123"));
        let mut gpu_no_p123 = GpuInflatableSolver::new(ctx.clone(), &proj_no_p123);
        let init_no_p123 = count_non_adjacent_tri_intersections(
            &gpu_no_p123.mesh,
            &gpu_no_p123.mesh.init_positions,
        );
        for _ in 0..80 {
            gpu_no_p123.step_sync(1.0 / 60.0, 18, 2, vis);
        }
        let gn = gpu_no_p123.get_telemetry();
        let pos_n = gpu_no_p123.readback_positions();
        let exact_n = count_non_adjacent_tri_intersections(&gpu_no_p123.mesh, &pos_n);
        println!(
            "[knee_v3 NO piece_123 GPU step 80] init_isect={init_no_p123} isect={} exact_isect={exact_n} bt={} vols={:?}",
            gn.intersection_count,
            gn.backtrack_count,
            gn.volumes
                .iter()
                .map(|v| (
                    v.chamber_id,
                    format!("{:.2}L@{:.1}kPa", v.volume_liters, v.pressure_kpa)
                ))
                .collect::<Vec<_>>()
        );

        // 4. Experiment B: full knee_v3 with piece_123 on Auto 3D pose (MST-unwrapped 268° wrap!)
        let mut proj_auto = proj.clone();
        proj_auto.pieces[0].init3d = None;
        let mut gpu_auto = GpuInflatableSolver::new(ctx, &proj_auto);
        let init_auto_isects =
            count_non_adjacent_tri_intersections(&gpu_auto.mesh, &gpu_auto.mesh.init_positions);
        let mut pouch_init_gap = 0.0_f64;
        for st in &gpu_auto.mesh.seam_stitches {
            if st.seam_idx >= 7 {
                let (a, b) = (st.v_a * 3, st.v_b * 3);
                let p = &gpu_auto.mesh.init_positions;
                let d = ((p[b] - p[a]).powi(2)
                    + (p[b + 1] - p[a + 1]).powi(2)
                    + (p[b + 2] - p[a + 2]).powi(2))
                .sqrt();
                pouch_init_gap = pouch_init_gap.max(d);
            }
        }
        for _ in 0..80 {
            gpu_auto.step_sync(1.0 / 60.0, 18, 2, vis);
        }
        let gauto = gpu_auto.get_telemetry();
        let pos_a = gpu_auto.readback_positions();
        let exact_a = count_non_adjacent_tri_intersections(&gpu_auto.mesh, &pos_a);
        println!(
            "[knee_v3 auto-pose GPU step 80] init_isect={init_auto_isects} pouch_init_gap={:.2}cm isect={} exact_isect={exact_a} bt={} vols={:?}",
            pouch_init_gap * 100.0,
            gauto.intersection_count,
            gauto.backtrack_count,
            gauto
                .volumes
                .iter()
                .map(|v| (
                    v.chamber_id,
                    format!("{:.2}L@{:.1}kPa", v.volume_liters, v.pressure_kpa)
                ))
                .collect::<Vec<_>>()
        );
        assert_eq!(
            init_auto_isects, 0,
            "Auto-wrapped 268° piece_123 must start with 0 intersections (not flat & slicing through!)"
        );
        assert!(
            pouch_init_gap < 0.015,
            "Auto-wrapped 268° piece_123 must conform cleanly to cylinder (gap={:.2}cm)",
            pouch_init_gap * 100.0
        );
    }
}

#[test]
fn woven_orthotropic_fabric_bias_anisotropy() {
    let run_coupon = |grain_deg: f64, ortho: bool| -> (f64, f64) {
        let mut base = create_simple_pillow_preset();
        let mut coupon =
            create_rectangle_piece(Some("strip"), "Strip", 12.0, 28.0, 0.0, 0.0, None, None);
        coupon.grain_angle_deg = Some(grain_deg);
        base.chambers.clear();
        base.pieces = vec![coupon];
        base.seams.clear();
        base.material.tensile_stiffness_n_per_mm = 80.0;
        base.material.orthotropic_enabled = Some(ortho);
        base.material.weft_stiffness_ratio = Some(1.0);
        base.material.bias_shear_ratio = Some(0.06);
        base.material.shear_lock_deg = Some(40.0);
        base.sim_settings.contact_enabled = false;
        base.sim_settings.floor_enabled = false;
        base.sim_settings.press_plate_enabled = false;
        base.sim_settings.stabilize_base = false;
        base.sim_settings.gravity_enabled = false;
        base.sim_settings.mesh_resolution_cm = 3.5;

        let mut solver = InflatableSolver::new(&base);
        let n_v = solver.mesh.num_vertices;
        let mut min_v = f64::INFINITY;
        let mut max_v = f64::NEG_INFINITY;
        for i in 0..n_v {
            let v = solver.mesh.rest_uv[i * 2 + 1];
            min_v = min_v.min(v);
            max_v = max_v.max(v);
        }
        let mut top_verts = Vec::new();
        for i in 0..n_v {
            let v = solver.mesh.rest_uv[i * 2 + 1];
            if v <= min_v + 1e-4 {
                solver.inv_mass[i] = 0.0;
            } else if v >= max_v - 1e-4 {
                top_verts.push(i);
            }
        }
        let dt = 1.0 / 360.0;
        let f_per = 150.0 / (top_verts.len().max(1) as f64);
        for _ in 0..400 {
            for &vi in &top_verts {
                solver.velocities[vi * 3 + 1] += f_per * solver.inv_mass[vi] * dt;
            }
            solver.step(dt, 1, 24);
        }
        let avg_top_y: f64 = top_verts
            .iter()
            .map(|&vi| solver.positions[vi * 3 + 1])
            .sum::<f64>()
            / (top_verts.len() as f64);
        let init_top_y: f64 = top_verts
            .iter()
            .map(|&vi| solver.mesh.init_positions[vi * 3 + 1])
            .sum::<f64>()
            / (top_verts.len() as f64);
        let stretch_pct = ((avg_top_y - init_top_y) / 0.28) * 100.0;

        let mid_v = (min_v + max_v) * 0.5;
        let mut mn_x = f64::INFINITY;
        let mut mx_x = f64::NEG_INFINITY;
        for i in 0..n_v {
            if (solver.mesh.rest_uv[i * 2 + 1] - mid_v).abs() < 0.03 {
                mn_x = mn_x.min(solver.positions[i * 3]);
                mx_x = mx_x.max(solver.positions[i * 3]);
            }
        }
        let shrink_pct = ((0.12 - (mx_x - mn_x)) / 0.12) * 100.0;
        (stretch_pct, shrink_pct)
    };

    let (st0, sh0) = run_coupon(0.0, true);
    let (st45, sh45) = run_coupon(45.0, true);
    let (iso0, _) = run_coupon(0.0, false);
    let (iso45, _) = run_coupon(45.0, false);

    println!(
        "[Rust Woven Bias] 0°: stretch={st0:.2}%, shrink={sh0:.2}% | 45°: stretch={st45:.2}%, shrink={sh45:.2}% | iso: {iso0:.2}%/{iso45:.2}%"
    );
    assert!(
        st45 > st0 * 2.5,
        "45° bias ({st45:.2}%) must stretch >2.5x straight ({st0:.2}%)"
    );
    assert!(
        sh45 > sh0 + 2.0,
        "45° bias must neck laterally via trellis shear"
    );
    assert!(
        (iso0 - iso45).abs() < 0.05,
        "Isotropic mode must be grain-invariant"
    );
}

#[test]
fn knee_actuator_t1_bending_and_native_speed_benchmark() {
    let mut proj = create_knee_actuator_preset();
    let mut solver = InflatableSolver::new(&proj);

    // Check initial seam gaps
    let mut max_gap_cm = 0.0_f64;
    let mut worst_seam = String::new();
    for st in &solver.mesh.seam_stitches {
        let a = st.v_a * 3;
        let b = st.v_b * 3;
        let d = ((solver.positions[a] - solver.positions[b]).powi(2)
            + (solver.positions[a + 1] - solver.positions[b + 1]).powi(2)
            + (solver.positions[a + 2] - solver.positions[b + 2]).powi(2))
        .sqrt()
            * 100.0;
        if d > max_gap_cm {
            max_gap_cm = d;
            worst_seam = solver.mesh.seam_names[st.seam_idx].clone();
        }
    }
    println!(
        "[Rust T1 Init] max_seam_gap={max_gap_cm:.2} cm ({worst_seam}) | stitches={}",
        solver.mesh.seam_stitches.len()
    );

    // Run at the app's default Balanced quality (36 substeps x 2 iterations). The legacy
    // step(1/60, 6, 8) from acceptance.test.ts never settles while C2 is deflated: contact
    // injects energy, the displacement/speed clamps fire every frame, and the measured
    // angles became chaotic snapshots that differed by compiler, thread count and CPU.
    let (substeps, iterations) = crate::ui::prefs::SimQuality::Balanced.params();
    // Every measured state must be a settled one, not a clamp-limited agitated one.
    let assert_settled = |tel: &crate::sim::SimTelemetry, phase: &str| {
        use crate::sim::solver::{STAB_DISP_CLAMP, STAB_SPEED_CLAMP};
        assert_eq!(
            tel.stabilization_flags & (STAB_DISP_CLAMP | STAB_SPEED_CLAMP),
            0,
            "{phase}: displacement/speed clamps still firing, knee has not settled ({})",
            tel.stabilization_reasons().join(", ")
        );
    };

    // Step 1: C1 = 20 kPa, C2 = 0 kPa
    let mut step_ms_sum = 0.0;
    for _ in 0..150 {
        solver.step(1.0 / 60.0, substeps, iterations);
        step_ms_sum += solver.last_step_ms;
    }
    let avg_ms = step_ms_sum / 150.0;
    let tel0 = solver.get_telemetry();

    // Step 2: C2 = 50 kPa -> knee bends progressively
    proj.chambers[1].pressure_kpa = 50.0;
    solver.update_live_parameters(&proj);
    for _ in 0..160 {
        solver.step(1.0 / 60.0, substeps, iterations);
    }
    let tel50 = solver.get_telemetry();

    // Step 3: Release C2 = 0 kPa -> returns smoothly
    proj.chambers[1].pressure_kpa = 0.0;
    solver.update_live_parameters(&proj);
    for _ in 0..180 {
        solver.step(1.0 / 60.0, substeps, iterations);
    }
    let tel_ret = solver.get_telemetry();

    println!(
        "[Rust T1 Knee] {} tris | avg={avg_ms:.2} ms/step ({:.0} FPS physics) | P2=0: {:.1}° (C1={:.1}L C2={:.1}L ov={:.4}L SF={:.2}x) -> P2=50: {:.1}° (C1={:.1}L C2={:.1}L ov={:.4}L cloth={:.1} N/cm seam={:.1} N/cm SF={:.2}x {}) -> Return: {:.1}°",
        tel0.triangle_count,
        1000.0 / avg_ms.max(1e-4),
        tel0.bend_angle_deg,
        tel0.volumes[0].volume_liters,
        tel0.volumes[1].volume_liters,
        tel0.overlap_liters,
        tel0.overall_safety_factor,
        tel50.bend_angle_deg,
        tel50.volumes[0].volume_liters,
        tel50.volumes[1].volume_liters,
        tel50.overlap_liters,
        tel50.max_cloth_tension_n_per_cm,
        tel50.max_seam_tension_n_per_cm,
        tel50.overall_safety_factor,
        tel50.failure_mode,
        tel_ret.bend_angle_deg
    );
    assert_settled(&tel0, "rest (C2 = 0 kPa)");
    assert_settled(&tel50, "bent (C2 = 50 kPa)");
    assert_settled(&tel_ret, "returned (C2 = 0 kPa)");
    assert!(tel50.bend_angle_deg > tel0.bend_angle_deg + 8.0);
    assert!((tel_ret.bend_angle_deg - tel0.bend_angle_deg).abs() < 5.0);
    // With realistic calibrated 12 oz denim (cloth 125 N/cm, household lockstitch seam 75 N/cm),
    // verify finite positive tension & safety readouts and near-zero chamber overlap (K3/R3)
    assert!(tel50.max_cloth_tension_n_per_cm > 20.0 && tel50.max_seam_tension_n_per_cm > 20.0);
    assert!(tel0.overlap_liters < 0.25 && tel50.overlap_liters < 0.25);
}

#[test]
fn ui_cad_helpers_and_chamber_overlap_measurement() {
    // 1. Blank project JSON round-trip
    let blank = create_blank_project();
    let parsed = parse_project_json(&serialize_project_json(&blank).unwrap()).unwrap();
    assert_eq!(parsed.chambers.len(), 1);
    assert!(parsed.pieces.is_empty());

    // 2. Exact numeric dimension resize (P2) & perimeter matching (P3)
    let rect = create_rectangle_piece(Some("r"), "Tube", 94.25, 45.0, 0.0, 0.0, Some(1), None);
    let resized = resize_piece_to_dimensions(&rect, 60.0, 30.0);
    let rb = get_piece_bounds(&resized);
    assert!((rb.width - 60.0).abs() < 1e-4);
    assert!((rb.height - 30.0).abs() < 1e-4);

    let circle = create_circle_piece(Some("c"), "Cap", 10.0, 32, 0.0, 0.0, Some(1), None);
    let matched = resize_piece_to_match_length(&circle, None, 94.25);
    assert!((get_piece_perimeter(&matched) - 94.25).abs() < 1e-2);

    // 3. Internal sew line add & remove with seam cleanup (W3)
    let mut proj = create_blank_project();
    let mut p1 = create_rectangle_piece(Some("p1"), "Panel", 40.0, 20.0, 0.0, 0.0, Some(1), None);
    let p2 = create_rectangle_piece(Some("p2"), "Baffle", 20.0, 10.0, 50.0, 0.0, Some(1), None);
    let lid = add_internal_sew_line(
        &mut p1,
        "Center Line".into(),
        vec![Vec2::new(10.0, 10.0), Vec2::new(30.0, 10.0)],
    );
    proj.pieces = vec![p1, p2];
    proj.seams.push(Seam {
        id: "s_int".into(),
        name: "Internal Baffle Seam".into(),
        lock_length: false,
        color: SEAM_COLORS[0].into(),
        members: vec![
            SeamMember {
                piece_id: "p1".into(),
                kind: SeamMemberKind::Internal,
                side_index: None,
                internal_line_id: Some(lid.clone()),
                reverse: false,
            },
            SeamMember {
                piece_id: "p2".into(),
                kind: SeamMemberKind::Boundary,
                side_index: Some(0),
                internal_line_id: None,
                reverse: true,
            },
        ],
        fold_hint: SeamFoldHint::Auto,
        construction: SeamConstruction::Auto,
        symmetry: crate::model::types::SeamSymmetryMode::Off,
    });
    let cleaned = remove_internal_sew_line(&proj, "p1", &lid);
    assert!(cleaned.pieces[0].internal_lines.is_empty());
    assert!(cleaned.seams.is_empty());

    // 4. Concave L-shape ear-clipping triangulation matches exact area (not convex hull!)
    let l_shape = vec![
        Vec2::new(0.0, 0.0),
        Vec2::new(10.0, 0.0),
        Vec2::new(10.0, 4.0),
        Vec2::new(4.0, 4.0),
        Vec2::new(4.0, 10.0),
        Vec2::new(0.0, 10.0),
    ];
    let tris = triangulate_polygon_earclip(&l_shape);
    assert_eq!(tris.len(), 4);
    let tri_area: f64 = tris
        .iter()
        .map(|&[a, b, c]| {
            let (pa, pb, pc) = (l_shape[a], l_shape[b], l_shape[c]);
            ((pb.x - pa.x) * (pc.y - pa.y) - (pb.y - pa.y) * (pc.x - pa.x)).abs() * 0.5
        })
        .sum();
    // Exact area = 10*4 + 4*6 = 64 (convex hull would be 82)
    assert!((tri_area - 64.0).abs() < 1e-6, "tri_area={tri_area}");

    // 5. Chamber overlap measurement on reference actuator returns finite near-zero value
    let ref_proj = create_reference_actuator_preset();
    let solver = InflatableSolver::new(&ref_proj);
    let ov = solver.compute_chamber_overlap_liters();
    assert!(
        ov.is_finite() && (0.0..0.25).contains(&ov),
        "overlap={ov:.4} L"
    );
}

#[test]
fn edit_internal_sew_lines_and_cutout_holes() {
    let mut proj = create_blank_project();
    let mut panel =
        create_rectangle_piece(Some("p1"), "Panel", 50.0, 40.0, 0.0, 0.0, Some(1), None);
    let cutter = create_rectangle_piece(Some("c1"), "Cutter", 10.0, 8.0, 20.0, 16.0, Some(1), None);

    // 1. Punch cutout hole, then edit it: translate, scale, rotate, move vertex, split, add curve, remove vertex
    let (with_hole, first_hole_side) = cut_hole_with_piece(&panel, &cutter).expect("cut hole");
    panel = with_hole;
    let hid = panel.holes.as_ref().unwrap()[0].id.clone();

    let c0 = get_hole_centroid(&panel.holes.as_ref().unwrap()[0]);
    panel = translate_hole(&panel, &hid, 2.5, -1.5);
    let c1 = get_hole_centroid(&panel.holes.as_ref().unwrap()[0]);
    assert!((c1.x - (c0.x + 2.5)).abs() < 1e-6);
    assert!((c1.y - (c0.y - 1.5)).abs() < 1e-6);

    panel = scale_hole_xy(&panel, &hid, 1.5, 0.5);
    let hb = get_hole_bounds(&panel.holes.as_ref().unwrap()[0]);
    assert!((hb.width - 15.0).abs() < 1e-4);
    assert!((hb.height - 4.0).abs() < 1e-4);

    panel = rotate_hole(&panel, &hid, 90.0);
    let hb_rot = get_hole_bounds(&panel.holes.as_ref().unwrap()[0]);
    assert!((hb_rot.width - 4.0).abs() < 1e-4);
    assert!((hb_rot.height - 15.0).abs() < 1e-4);

    panel = move_hole_vertex_with_self_symmetry(&panel, &hid, 0, 12.0, 12.0);
    assert!((panel.holes.as_ref().unwrap()[0].vertices[0].x - 12.0).abs() < 1e-6);

    // 2. Add internal sew line, then edit it: move point, translate, scale length, insert & remove point
    let lid = add_internal_sew_line(
        &mut panel,
        "Baffle Line".into(),
        vec![Vec2::new(5.0, 30.0), Vec2::new(25.0, 30.0)],
    );
    panel = move_internal_line_point(&panel, &lid, 1, 35.0, 30.0);
    assert!((polyline_length(&panel.internal_lines[0].points) - 30.0).abs() < 1e-6);
    panel = translate_internal_line(&panel, &lid, 0.0, 2.0);
    assert!((panel.internal_lines[0].points[0].y - 32.0).abs() < 1e-6);
    panel = scale_internal_line_to_length(&panel, &lid, 15.0);
    assert!((polyline_length(&panel.internal_lines[0].points) - 15.0).abs() < 1e-4);

    proj.pieces = vec![panel];

    // Insert point on internal line, then remove it
    proj = insert_point_on_internal_line(&proj, "p1", &lid, 0, Vec2::new(20.0, 34.0));
    assert_eq!(proj.pieces[0].internal_lines[0].points.len(), 3);
    proj = remove_point_from_internal_line(&proj, "p1", &lid, 1);
    assert_eq!(proj.pieces[0].internal_lines[0].points.len(), 2);

    // Split hole side & add curve point on hole side & remove hole vertex
    let hole_verts_before = proj.pieces[0].holes.as_ref().unwrap()[0].vertices.len();
    let sides_before = get_boundary_sides(&proj.pieces[0]).len();
    proj = split_side_with_remap(&proj, "p1", first_hole_side, 0.5);
    assert_eq!(
        proj.pieces[0].holes.as_ref().unwrap()[0].vertices.len(),
        hole_verts_before + 1
    );
    assert_eq!(get_boundary_sides(&proj.pieces[0]).len(), sides_before + 1);

    proj = add_curve_point_on_side(&proj, "p1", first_hole_side, 0.5);
    assert_eq!(
        proj.pieces[0].holes.as_ref().unwrap()[0].vertices.len(),
        hole_verts_before + 2
    );
    assert_eq!(get_boundary_sides(&proj.pieces[0]).len(), sides_before + 1); // curve pt doesn't add a side!

    proj = remove_hole_vertex_with_remap(&proj, "p1", &hid, 1);
    assert_eq!(
        proj.pieces[0].holes.as_ref().unwrap()[0].vertices.len(),
        hole_verts_before + 1
    );

    // Verify mesher + solver handle the edited hole + edited internal line cleanly
    let solver = InflatableSolver::new(&proj);
    assert!(solver.mesh.num_triangles > 40);
}

#[test]
fn internal_seams_splits_curves_and_closed_polygons() {
    use crate::model::plotter::{export_project_to_dxf, export_project_to_svg};

    // 1. Open internal line: split -> curve -> toggle anchor -> remove anchor + seam remap
    let mut panel =
        create_rectangle_piece(Some("host"), "Host", 50.0, 40.0, 0.0, 0.0, Some(1), None);
    let lid = add_internal_sew_line(
        &mut panel,
        "Baffle".into(),
        vec![Vec2::new(10.0, 20.0), Vec2::new(40.0, 20.0)],
    );
    let strip = create_rectangle_piece(Some("strip"), "Strip", 15.0, 8.0, 60.0, 0.0, Some(2), None);
    let mut proj = create_simple_pillow_preset();
    proj.pieces = vec![panel, strip];
    proj.seams = vec![Seam {
        id: "s_int".into(),
        name: "Baffle Seam".into(),
        members: vec![
            SeamMember {
                piece_id: "host".into(),
                kind: SeamMemberKind::Internal,
                side_index: Some(1),
                internal_line_id: Some(lid.clone()),
                reverse: false,
            },
            SeamMember {
                piece_id: "strip".into(),
                kind: SeamMemberKind::Boundary,
                side_index: Some(0),
                internal_line_id: None,
                reverse: true,
            },
        ],
        lock_length: false,
        color: "#2563EB".into(),
        fold_hint: SeamFoldHint::default(),
        construction: SeamConstruction::Auto,
        symmetry: crate::model::types::SeamSymmetryMode::Off,
    }];

    // Split open line at midpoint -> 2 segments (15 cm each); seam on side 1 shifts to side 2 if we split seg 0
    proj = split_internal_line_with_remap(&proj, "host", &lid, 0, 0.5);
    assert_eq!(proj.pieces[0].internal_lines[0].points.len(), 3);
    assert_eq!(
        get_internal_line_segments(&proj.pieces[0].internal_lines[0]).len(),
        2
    );
    assert_eq!(proj.seams[0].members[0].side_index, Some(2));

    // Add curve point on segment 0 -> 4 points, STILL 2 segments!
    proj = add_curve_point_on_internal_segment(&proj, "host", &lid, 0, 0.5);
    assert_eq!(proj.pieces[0].internal_lines[0].points.len(), 4);
    assert_eq!(
        get_internal_line_segments(&proj.pieces[0].internal_lines[0]).len(),
        2
    );
    assert!(!is_internal_point_anchor(
        &proj.pieces[0].internal_lines[0],
        1
    ));
    assert!(is_internal_point_anchor(
        &proj.pieces[0].internal_lines[0],
        2
    ));

    // Remove anchor point 2 -> merges back to 1 segment & remaps seam index down
    proj = remove_point_from_internal_line(&proj, "host", &lid, 2);
    assert_eq!(
        get_internal_line_segments(&proj.pieces[0].internal_lines[0]).len(),
        1
    );
    assert_eq!(proj.seams[0].members[0].side_index, Some(1));

    // 2. Closed internal polygon (1-loop full circle/rect sewn to a circular pouch patch!)
    let mut host2 =
        create_rectangle_piece(Some("host2"), "Host2", 50.0, 40.0, 0.0, 0.0, Some(1), None);
    let poly_id = add_internal_sew_line_ex(
        &mut host2,
        "Pouch Loop".into(),
        vec![
            Vec2::new(15.0, 10.0),
            Vec2::new(35.0, 10.0),
            Vec2::new(35.0, 30.0),
            Vec2::new(15.0, 30.0),
        ],
        true,
        Vec::new(),
    );
    assert!((internal_line_length(&host2.internal_lines[0]) - 80.0).abs() < 1e-6);
    assert_eq!(
        get_internal_line_segments(&host2.internal_lines[0]).len(),
        1
    );
    assert!(get_internal_line_segments(&host2.internal_lines[0])[0].is_full_loop);

    let pouch_patch =
        create_circle_piece(Some("patch"), "Patch", 12.73, 24, 60.0, 0.0, Some(2), None);
    let mut closed_proj = create_simple_pillow_preset();
    closed_proj.pieces = vec![host2, pouch_patch];
    closed_proj.seams = vec![Seam {
        id: "s_loop".into(),
        name: "Closed Loop Seam".into(),
        members: vec![
            SeamMember {
                piece_id: "host2".into(),
                kind: SeamMemberKind::Internal,
                side_index: None,
                internal_line_id: Some(poly_id.clone()),
                reverse: false,
            },
            SeamMember {
                piece_id: "patch".into(),
                kind: SeamMemberKind::Boundary,
                side_index: Some(0),
                internal_line_id: None,
                reverse: true,
            },
        ],
        lock_length: false,
        color: "#0D9488".into(),
        fold_hint: SeamFoldHint::default(),
        construction: SeamConstruction::Auto,
        symmetry: crate::model::types::SeamSymmetryMode::Off,
    }];

    // Build 3D mesh: verify stitches are generated AND interior triangles get chamber_out = 2!
    let solver_loop = InflatableSolver::new(&closed_proj);
    assert!(
        solver_loop.mesh.seam_stitches.len() >= 15,
        "Closed internal polygon must generate stitches around full loop"
    );
    let interior_ch2_tris = solver_loop
        .mesh
        .tri_chamber_out
        .iter()
        .filter(|&&c| c == 2)
        .count();
    assert!(
        interior_ch2_tris > 10,
        "Closed internal polygon sewn to chamber 2 must assign tri_chamber_out=2 inside loop (got {interior_ch2_tris})"
    );

    // 3. Split all corners of closed polygon -> 4 segments, then split seg 3 -> 5 segments,
    //    then add curve point on closing edge -> still 5 segments!
    let mut split_poly = set_all_internal_line_anchors(&closed_proj, "host2", &poly_id, true);
    assert_eq!(
        get_internal_line_segments(&split_poly.pieces[0].internal_lines[0]).len(),
        4
    );
    split_poly = split_internal_line_with_remap(&split_poly, "host2", &poly_id, 3, 0.5);
    assert_eq!(
        get_internal_line_segments(&split_poly.pieces[0].internal_lines[0]).len(),
        5
    );
    split_poly = add_curve_point_on_internal_segment(&split_poly, "host2", &poly_id, 4, 0.5);
    assert_eq!(
        get_internal_line_segments(&split_poly.pieces[0].internal_lines[0]).len(),
        5
    );
    assert_eq!(split_poly.pieces[0].internal_lines[0].points.len(), 6);

    // SVG & DXF export closes internal polygon cleanly
    let svg = export_project_to_svg(&split_poly);
    assert!(
        svg.contains(" Z\""),
        "SVG must close closed internal polygon path"
    );
    let dxf = export_project_to_dxf(&split_poly);
    assert!(dxf.contains("INTERNAL_SEW"));

    // JSON roundtrip preserves closed flag & point_anchors
    let json = serialize_project_json(&split_poly).expect("serialize");
    let parsed = parse_project_json(&json).expect("parse");
    assert!(parsed.pieces[0].internal_lines[0].closed);
    assert_eq!(
        parsed.pieces[0].internal_lines[0].point_anchors,
        split_poly.pieces[0].internal_lines[0].point_anchors
    );
}

/// Analytical Benchmark 1: Thin-walled pressurized cylinder (Barlow's formula).
/// Exact closed-form membrane solution away from end caps:
///   N_hoop = P * R,  N_axial = P * R / 2  (ratio 2:1)
///   eps_hoop = P * R / E_weft,  eps_axial = P * R / (2 * E_warp)
///   Longitudinal seam tension = N_hoop, Cap seam tension = N_axial.
#[test]
fn verify_pressurized_cylinder_barlow_hoop_axial_and_seams() {
    use std::f64::consts::PI;

    let r_cm = 15.0_f64;
    let circ_cm = 2.0 * PI * r_cm; // 94.2478 cm
    let len_cm = 60.0_f64;
    let p_kpa = 20.0_f64;
    let p_pa = p_kpa * 1000.0;
    let e_n_per_mm = 100.0_f64; // 100 kN/m = 100,000 N/m

    let mut tube = create_rectangle_piece(
        Some("cyl_tube"),
        "Cylinder Wall",
        circ_cm,
        len_cm,
        0.0,
        0.0,
        Some(1),
        None,
    );
    tube.init3d = Some(Init3DHint::Cylinder {
        radius_cm: r_cm,
        origin_cm: [0.0, -len_cm * 0.5, 0.0],
        angle_offset_rad: 0.0,
        y_sign: 1,
        normal_outward: true,
    });

    let mut top_cap = create_circle_piece(
        Some("cyl_top"),
        "Top Cap",
        r_cm,
        32,
        110.0,
        40.0,
        Some(1),
        None,
    );
    top_cap.init3d = Some(Init3DHint::Plane {
        origin_cm: [0.0, len_cm * 0.5, 0.0],
        axis_x: [0.0, 0.0, 1.0],
        axis_y: [1.0, 0.0, 0.0],
        flip_normal: false,
    });

    let mut bot_cap = create_circle_piece(
        Some("cyl_bot"),
        "Bottom Cap",
        r_cm,
        32,
        110.0,
        0.0,
        Some(1),
        None,
    );
    bot_cap.init3d = Some(Init3DHint::Plane {
        origin_cm: [0.0, -len_cm * 0.5, 0.0],
        axis_x: [0.0, 0.0, 1.0],
        axis_y: [-1.0, 0.0, 0.0],
        flip_normal: false,
    });

    let seams = vec![
        Seam {
            id: "s_long".into(),
            name: "Longitudinal Seam".into(),
            color: SEAM_COLORS[0].into(),
            lock_length: false,
            members: vec![
                SeamMember {
                    piece_id: "cyl_tube".into(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(1),
                    internal_line_id: None,
                    reverse: false,
                },
                SeamMember {
                    piece_id: "cyl_tube".into(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(3),
                    internal_line_id: None,
                    reverse: true,
                },
            ],
            fold_hint: SeamFoldHint::Auto,
            construction: SeamConstruction::Auto,
            symmetry: crate::model::types::SeamSymmetryMode::Off,
        },
        Seam {
            id: "s_top".into(),
            name: "Top Cap Seam".into(),
            color: SEAM_COLORS[1].into(),
            lock_length: false,
            members: vec![
                SeamMember {
                    piece_id: "cyl_tube".into(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(2),
                    internal_line_id: None,
                    reverse: false,
                },
                SeamMember {
                    piece_id: "cyl_top".into(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(0),
                    internal_line_id: None,
                    reverse: true,
                },
            ],
            fold_hint: SeamFoldHint::Auto,
            construction: SeamConstruction::Auto,
            symmetry: crate::model::types::SeamSymmetryMode::Off,
        },
        Seam {
            id: "s_bot".into(),
            name: "Bottom Cap Seam".into(),
            color: SEAM_COLORS[2].into(),
            lock_length: false,
            members: vec![
                SeamMember {
                    piece_id: "cyl_tube".into(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(0),
                    internal_line_id: None,
                    reverse: false,
                },
                SeamMember {
                    piece_id: "cyl_bot".into(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(0),
                    internal_line_id: None,
                    reverse: true,
                },
            ],
            fold_hint: SeamFoldHint::Auto,
            construction: SeamConstruction::Auto,
            symmetry: crate::model::types::SeamSymmetryMode::Off,
        },
    ];

    let mut mat = fabric_presets()[0].clone();
    mat.tensile_stiffness_n_per_mm = e_n_per_mm;
    mat.weft_stiffness_ratio = Some(1.0);
    mat.orthotropic_enabled = Some(true);
    mat.bending_factor = 0.05;

    let proj = InflatableProject {
        version: 1,
        name: "Barlow Cylinder".into(),
        description: None,
        material: mat,
        chambers: vec![Chamber::new(1, "C1", p_kpa, "#2563EB")],
        pieces: vec![tube, top_cap, bot_cap],
        seams,
        weights: Vec::new(),
        sim_settings: SimSettings {
            contact_enabled: false,
            floor_enabled: false,
            press_plate_enabled: false,
            gravity_enabled: false,
            stabilize_base: false,
            mesh_resolution_cm: 3.5,
            ..SimSettings::default()
        },
        snap_to_grid: false,
        grid_size_cm: 1.0,
        global_lock_seam_lengths: false,
        default_seam_allowance_cm: default_seam_allowance_cm(),
        show_seam_allowance: true,
    };

    let mut solver = InflatableSolver::new(&proj);
    // 24 substeps x 3 iterations gives accurate small-step XPBD continuum convergence
    for _ in 0..220 {
        solver.step(1.0 / 60.0, 24, 3);
    }

    // Measure mid-cylinder radius about its actual axis centroid (cx, cz), plus axial strain & tensions
    let tube_range = &solver.mesh.piece_ranges[0];
    let mut cx_sum = 0.0;
    let mut cz_sum = 0.0;
    let mut mid_verts = Vec::new();
    let mut y_top_sum = 0.0;
    let mut y_top_cnt = 0usize;
    let mut y_bot_sum = 0.0;
    let mut y_bot_cnt = 0usize;
    for i in tube_range.vert_start..tube_range.vert_end {
        let x = solver.positions[i * 3];
        let y = solver.positions[i * 3 + 1];
        let z = solver.positions[i * 3 + 2];
        let v = solver.mesh.rest_uv[i * 2 + 1];
        if (v - 0.30).abs() < 0.10 {
            cx_sum += x;
            cz_sum += z;
            mid_verts.push((x, z));
        }
        if (v - 0.42).abs() < 0.025 {
            y_top_sum += y;
            y_top_cnt += 1;
        }
        if (v - 0.18).abs() < 0.025 {
            y_bot_sum += y;
            y_bot_cnt += 1;
        }
    }
    let cx = cx_sum / (mid_verts.len() as f64);
    let cz = cz_sum / (mid_verts.len() as f64);
    let r_sim_m = mid_verts
        .iter()
        .map(|&(x, z)| (x - cx).hypot(z - cz))
        .sum::<f64>()
        / (mid_verts.len() as f64);
    let r0_m = r_cm * 0.01;
    let eps_hoop_sim = (r_sim_m - r0_m) / r0_m;

    let dy_sim = (y_top_sum / (y_top_cnt as f64)) - (y_bot_sum / (y_bot_cnt as f64));
    let dy_rest = 0.24_f64;
    let eps_axial_sim = (dy_sim - dy_rest) / dy_rest;

    // Average membrane tension & strain components in mid-cylinder band
    let mut n_mid_sum = 0.0;
    let mut eps_u_sum = 0.0;
    let mut eps_v_sum = 0.0;
    let mut abs_c01_sum = 0.0;
    let mut n_mid_cnt = 0usize;
    for t in tube_range.tri_start..tube_range.tri_end {
        let i0 = solver.mesh.triangles[t * 3];
        let v = solver.mesh.rest_uv[i0 * 2 + 1];
        if (v - 0.30).abs() < 0.10 {
            let i1 = solver.mesh.triangles[t * 3 + 1];
            let i2 = solver.mesh.triangles[t * 3 + 2];
            let (p0, p1, p2) = (i0 * 3, i1 * 3, i2 * 3);
            let e1 = [
                solver.positions[p1] - solver.positions[p0],
                solver.positions[p1 + 1] - solver.positions[p0 + 1],
                solver.positions[p1 + 2] - solver.positions[p0 + 2],
            ];
            let e2 = [
                solver.positions[p2] - solver.positions[p0],
                solver.positions[p2 + 1] - solver.positions[p0 + 1],
                solver.positions[p2 + 2] - solver.positions[p0 + 2],
            ];
            let t4 = t * 4;
            let (m00, m01, m10, m11) = (
                solver.mesh.tri_inv_dm[t4],
                solver.mesh.tri_inv_dm[t4 + 1],
                solver.mesh.tri_inv_dm[t4 + 2],
                solver.mesh.tri_inv_dm[t4 + 3],
            );
            let f0 = [
                e1[0] * m00 + e2[0] * m10,
                e1[1] * m00 + e2[1] * m10,
                e1[2] * m00 + e2[2] * m10,
            ];
            let f1 = [
                e1[0] * m01 + e2[0] * m11,
                e1[1] * m01 + e2[1] * m11,
                e1[2] * m01 + e2[2] * m11,
            ];
            let c00 = f0[0] * f0[0] + f0[1] * f0[1] + f0[2] * f0[2];
            let c11 = f1[0] * f1[0] + f1[1] * f1[1] + f1[2] * f1[2];
            let c01 = f0[0] * f1[0] + f0[1] * f1[1] + f0[2] * f1[2];
            eps_u_sum += c00.sqrt() - 1.0;
            eps_v_sum += c11.sqrt() - 1.0;
            abs_c01_sum += c01.abs();
            n_mid_sum += solver.tri_tension_n_per_cm[t];
            n_mid_cnt += 1;
        }
    }
    let n_hoop_sim = n_mid_sum / (n_mid_cnt as f64);
    let eps_u_mean = eps_u_sum / (n_mid_cnt as f64);
    let eps_v_mean = eps_v_sum / (n_mid_cnt as f64);
    let abs_c01_mean = abs_c01_sum / (n_mid_cnt as f64);

    // Average longitudinal seam tension in mid-cylinder
    let mut s_long_sum = 0.0;
    let mut s_long_cnt = 0usize;
    for (si, st) in solver.mesh.seam_stitches.iter().enumerate() {
        if st.seam_idx == 0 {
            let v = solver.mesh.rest_uv[st.v_a * 2 + 1];
            if (v - 0.30).abs() < 0.12 {
                s_long_sum += solver.stitch_tension_n_per_cm[si];
                s_long_cnt += 1;
            }
        }
    }
    let seam_long_sim = s_long_sum / (s_long_cnt.max(1) as f64);

    // Exact analytical predictions (using inflated radius r_sim_m)
    let n_hoop_exact = (p_pa * r_sim_m) / 100.0; // N/cm
    let e_n_per_m = e_n_per_mm * 1000.0;
    let eps_hoop_exact = (p_pa * r_sim_m) / e_n_per_m;
    let eps_axial_exact = (p_pa * r_sim_m) / (2.0 * e_n_per_m);

    println!(
        "[Barlow Cylinder] R={:.2}cm | eps_hoop={:.2}% (exact {:.2}%, mean_eu={:.2}%, mean_ev={:.2}%, |c01|={:.4}) | eps_axial={:.2}% (exact {:.2}%) | N_hoop={:.2} N/cm (exact {:.2}) | Seam_long={:.2} N/cm",
        r_sim_m * 100.0,
        eps_hoop_sim * 100.0,
        eps_hoop_exact * 100.0,
        eps_u_mean * 100.0,
        eps_v_mean * 100.0,
        abs_c01_mean,
        eps_axial_sim * 100.0,
        eps_axial_exact * 100.0,
        n_hoop_sim,
        n_hoop_exact,
        seam_long_sim
    );

    assert!(
        (eps_hoop_sim - eps_hoop_exact).abs() / eps_hoop_exact < 0.15,
        "Hoop radial strain mismatch: sim={:.4}, exact={:.4}",
        eps_hoop_sim,
        eps_hoop_exact
    );
    assert!(
        (eps_u_mean - eps_hoop_exact).abs() / eps_hoop_exact < 0.15,
        "Hoop continuum strain mismatch: sim={:.4}, exact={:.4}",
        eps_u_mean,
        eps_hoop_exact
    );
    assert!(
        (eps_v_mean - eps_axial_exact).abs() / eps_axial_exact < 0.20,
        "Axial continuum strain mismatch: sim={:.4}, exact={:.4}",
        eps_v_mean,
        eps_axial_exact
    );
    assert!(
        (eps_u_mean / eps_v_mean - 2.0).abs() < 0.35,
        "Barlow 2:1 hoop-to-axial ratio off: {:.2}",
        eps_u_mean / eps_v_mean
    );
    assert!(
        (n_hoop_sim - n_hoop_exact).abs() / n_hoop_exact < 0.15,
        "Hoop tension mismatch: sim={:.2} N/cm, exact={:.2} N/cm",
        n_hoop_sim,
        n_hoop_exact
    );
    assert!(
        (seam_long_sim - n_hoop_exact).abs() / n_hoop_exact < 0.20,
        "Longitudinal seam tension mismatch: sim={:.2} N/cm, exact={:.2} N/cm",
        seam_long_sim,
        n_hoop_exact
    );
}

/// Analytical Benchmark 2: Uniaxial Hooke's Law in 0° Warp, 90° Weft, and 45° Bias
/// Exact orthotropic continuum solution:
///   eps_0  = N / E_warp
///   eps_90 = N / E_weft
///   eps_45 = (N / 4) * (1/E_warp + 1/E_weft + 1/G_bias)
///   eps_lat_45 = (N / 4) * (1/E_warp + 1/E_weft - 1/G_bias)
#[test]
fn verify_uniaxial_orthotropic_hookes_law_exact() {
    let e_warp_n_mm = 100.0_f64;
    let weft_ratio = 0.75_f64;
    let bias_ratio = 0.15_f64;
    let width_m = 0.12_f64;
    let len_m = 0.36_f64; // 3:1 aspect ratio minimizes end-clamp Saint-Venant stiffening at 45°
    let force_n = 60.0_f64; // N = 60 / 0.12 = 500 N/m = 5.0 N/cm (stays well below max_step_disp)

    let run = |grain_deg: f64| -> (f64, f64, f64) {
        let mut proj = create_blank_project();
        let mut strip = create_rectangle_piece(
            Some("strip"),
            "Coupon",
            width_m * 100.0,
            len_m * 100.0,
            0.0,
            0.0,
            None,
            None,
        );
        strip.grain_angle_deg = Some(grain_deg);
        proj.chambers.clear();
        proj.pieces = vec![strip];
        proj.material.tensile_stiffness_n_per_mm = e_warp_n_mm;
        proj.material.orthotropic_enabled = Some(true);
        proj.material.weft_stiffness_ratio = Some(weft_ratio);
        proj.material.bias_shear_ratio = Some(bias_ratio);
        proj.material.shear_lock_deg = Some(45.0);
        proj.sim_settings.contact_enabled = false;
        proj.sim_settings.floor_enabled = false;
        proj.sim_settings.press_plate_enabled = false;
        proj.sim_settings.stabilize_base = false;
        proj.sim_settings.gravity_enabled = false;
        proj.sim_settings.mesh_resolution_cm = 3.0;

        let mut solver = InflatableSolver::new(&proj);
        let n_v = solver.mesh.num_vertices;
        let mut min_v = f64::INFINITY;
        let mut max_v = f64::NEG_INFINITY;
        for i in 0..n_v {
            let v = solver.mesh.rest_uv[i * 2 + 1];
            min_v = min_v.min(v);
            max_v = max_v.max(v);
        }
        let mut top_verts = Vec::new();
        for i in 0..n_v {
            let v = solver.mesh.rest_uv[i * 2 + 1];
            if v <= min_v + 1e-4 {
                solver.inv_mass[i] = 0.0;
            } else if v >= max_v - 1e-4 {
                top_verts.push(i);
            }
        }
        // Distribute force proportionally by boundary tributary width (1/2 on corners, 1 on interior)
        top_verts
            .sort_by(|&a, &b| solver.mesh.rest_uv[a * 2].total_cmp(&solver.mesh.rest_uv[b * 2]));
        let mut weights = vec![0.0; top_verts.len()];
        for k in 0..top_verts.len() {
            let mut w = 0.0;
            if k > 0 {
                w += 0.5
                    * (solver.mesh.rest_uv[top_verts[k] * 2]
                        - solver.mesh.rest_uv[top_verts[k - 1] * 2])
                        .abs();
            }
            if k + 1 < top_verts.len() {
                w += 0.5
                    * (solver.mesh.rest_uv[top_verts[k + 1] * 2]
                        - solver.mesh.rest_uv[top_verts[k] * 2])
                        .abs();
            }
            weights[k] = w / width_m;
        }

        // Use small substeps (dt = 1/1440 s) so XPBD converges accurately without artificial compliance
        let dt = 1.0 / 1440.0;
        for _ in 0..2400 {
            for (k, &vi) in top_verts.iter().enumerate() {
                solver.velocities[vi * 3 + 1] += (force_n * weights[k]) * solver.inv_mass[vi] * dt;
            }
            solver.step(dt, 1, 6);
        }
        let avg_top_y = top_verts
            .iter()
            .map(|&vi| solver.positions[vi * 3 + 1])
            .sum::<f64>()
            / (top_verts.len() as f64);
        let init_top_y = top_verts
            .iter()
            .map(|&vi| solver.mesh.init_positions[vi * 3 + 1])
            .sum::<f64>()
            / (top_verts.len() as f64);
        let eps_y = (avg_top_y - init_top_y) / len_m;

        let mid_v = (min_v + max_v) * 0.5;
        let mut mn_x = f64::INFINITY;
        let mut mx_x = f64::NEG_INFINITY;
        for i in 0..n_v {
            if (solver.mesh.rest_uv[i * 2 + 1] - mid_v).abs() < 0.025 {
                mn_x = mn_x.min(solver.positions[i * 3]);
                mx_x = mx_x.max(solver.positions[i * 3]);
            }
        }
        let eps_x = ((mx_x - mn_x) - width_m) / width_m;

        // Mean triangle tension in middle third
        let mut t_sum = 0.0;
        let mut t_cnt = 0usize;
        for t in 0..solver.mesh.num_triangles {
            let i0 = solver.mesh.triangles[t * 3];
            let v = solver.mesh.rest_uv[i0 * 2 + 1];
            if (v - mid_v).abs() < 0.05 {
                t_sum += solver.tri_tension_n_per_cm[t];
                t_cnt += 1;
            }
        }
        let mean_t = t_sum / (t_cnt.max(1) as f64);
        (eps_y, eps_x, mean_t)
    };

    let n_line = force_n / width_m; // 1500 N/m
    let e_warp = e_warp_n_mm * 1000.0;
    let e_weft = e_warp * weft_ratio;
    let g_bias = e_warp * bias_ratio;

    let eps0_exact = n_line / e_warp;
    let eps90_exact = n_line / e_weft;
    let eps45_exact = (n_line / 4.0) * (1.0 / e_warp + 1.0 / e_weft + 1.0 / g_bias);
    let eps45_lat_exact = (n_line / 4.0) * (1.0 / e_warp + 1.0 / e_weft - 1.0 / g_bias);
    let t_exact_n_cm = n_line / 100.0; // 15.0 N/cm

    let (e0, _, t0) = run(0.0);
    let (e90, _, t90) = run(90.0);
    let (e45, e45_lat, t45) = run(45.0);

    println!(
        "[Hooke's Law] 0°: eps={:.3}% (exact {:.3}%) T={:.2} N/cm | 90°: eps={:.3}% (exact {:.3}%) T={:.2} N/cm | 45°: eps={:.3}% (exact {:.3}%) lat={:.3}% (exact {:.3}%) T={:.2} N/cm (exact {:.2})",
        e0 * 100.0,
        eps0_exact * 100.0,
        t0,
        e90 * 100.0,
        eps90_exact * 100.0,
        t90,
        e45 * 100.0,
        eps45_exact * 100.0,
        e45_lat * 100.0,
        eps45_lat_exact * 100.0,
        t45,
        t_exact_n_cm
    );

    assert!(
        (e0 - eps0_exact).abs() / eps0_exact < 0.12,
        "0° warp strain off"
    );
    assert!(
        (e90 - eps90_exact).abs() / eps90_exact < 0.12,
        "90° weft strain off"
    );
    assert!(
        (t0 - t_exact_n_cm).abs() / t_exact_n_cm < 0.12,
        "0° tension readout off"
    );
    assert!(
        (t90 - t_exact_n_cm).abs() / t_exact_n_cm < 0.12,
        "90° tension readout off"
    );
    assert!(
        (e45 - eps45_exact).abs() / eps45_exact < 0.18,
        "45° bias strain off"
    );
    assert!(
        (e45_lat - eps45_lat_exact).abs() / eps45_lat_exact.abs() < 0.25,
        "45° lateral necking off"
    );
    assert!(
        (t45 - t_exact_n_cm).abs() / t_exact_n_cm < 0.15,
        "45° principal tension readout off: got {t45:.2}, expected {t_exact_n_cm:.2}"
    );
}

/// Analytical Benchmark 3: Niiyama et al. (2015) Pouch Motor geometry.
/// Wide inextensible rectangular pouch (W=48 cm, L0=16 cm):
///   2D cylindrical limit: H_max = (2/pi)*L0 = 10.19 cm, contracted span = (2/pi)*L0 (36.3% contraction).
#[test]
fn verify_pouch_motor_niiyama_geometry() {
    use std::f64::consts::PI;

    let w_cm = 48.0_f64;
    let l0_cm = 16.0_f64;
    let mut top = create_rectangle_piece(Some("pt"), "Top", w_cm, l0_cm, 0.0, 0.0, Some(1), None);
    top.init3d = Some(Init3DHint::Plane {
        origin_cm: [-w_cm * 0.5, 1.5, -l0_cm * 0.5],
        axis_x: [1.0, 0.0, 0.0],
        axis_y: [0.0, 0.0, 1.0],
        flip_normal: false,
    });
    let mut bot = create_rectangle_piece(Some("pb"), "Bot", w_cm, l0_cm, 0.0, 24.0, Some(1), None);
    bot.init3d = Some(Init3DHint::Plane {
        origin_cm: [-w_cm * 0.5, -1.5, -l0_cm * 0.5],
        axis_x: [1.0, 0.0, 0.0],
        axis_y: [0.0, 0.0, 1.0],
        flip_normal: false,
    });
    let seams = vec![
        Seam {
            id: "s0".into(),
            name: "S0".into(),
            color: SEAM_COLORS[0].into(),
            lock_length: false,
            members: vec![
                SeamMember {
                    piece_id: "pt".into(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(0),
                    internal_line_id: None,
                    reverse: false,
                },
                SeamMember {
                    piece_id: "pb".into(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(2),
                    internal_line_id: None,
                    reverse: true,
                },
            ],
            fold_hint: SeamFoldHint::Auto,
            construction: SeamConstruction::Auto,
            symmetry: crate::model::types::SeamSymmetryMode::Off,
        },
        Seam {
            id: "s1".into(),
            name: "S1".into(),
            color: SEAM_COLORS[1].into(),
            lock_length: false,
            members: vec![
                SeamMember {
                    piece_id: "pt".into(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(1),
                    internal_line_id: None,
                    reverse: false,
                },
                SeamMember {
                    piece_id: "pb".into(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(1),
                    internal_line_id: None,
                    reverse: true,
                },
            ],
            fold_hint: SeamFoldHint::Auto,
            construction: SeamConstruction::Auto,
            symmetry: crate::model::types::SeamSymmetryMode::Off,
        },
        Seam {
            id: "s2".into(),
            name: "S2".into(),
            color: SEAM_COLORS[2].into(),
            lock_length: false,
            members: vec![
                SeamMember {
                    piece_id: "pt".into(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(2),
                    internal_line_id: None,
                    reverse: false,
                },
                SeamMember {
                    piece_id: "pb".into(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(0),
                    internal_line_id: None,
                    reverse: true,
                },
            ],
            fold_hint: SeamFoldHint::Auto,
            construction: SeamConstruction::Auto,
            symmetry: crate::model::types::SeamSymmetryMode::Off,
        },
        Seam {
            id: "s3".into(),
            name: "S3".into(),
            color: SEAM_COLORS[3].into(),
            lock_length: false,
            members: vec![
                SeamMember {
                    piece_id: "pt".into(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(3),
                    internal_line_id: None,
                    reverse: false,
                },
                SeamMember {
                    piece_id: "pb".into(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(3),
                    internal_line_id: None,
                    reverse: true,
                },
            ],
            fold_hint: SeamFoldHint::Auto,
            construction: SeamConstruction::Auto,
            symmetry: crate::model::types::SeamSymmetryMode::Off,
        },
    ];
    let mut mat = fabric_presets()[2].clone();
    mat.tensile_stiffness_n_per_mm = 250.0;
    mat.bending_factor = 0.05;
    let proj = InflatableProject {
        version: 1,
        name: "Niiyama Pouch".into(),
        description: None,
        material: mat,
        chambers: vec![Chamber::new(1, "C1", 15.0, "#2563EB")],
        pieces: vec![top, bot],
        seams,
        weights: Vec::new(),
        sim_settings: SimSettings {
            contact_enabled: false,
            floor_enabled: false,
            press_plate_enabled: false,
            gravity_enabled: false,
            stabilize_base: false,
            mesh_resolution_cm: 2.5,
            ..SimSettings::default()
        },
        snap_to_grid: false,
        grid_size_cm: 1.0,
        global_lock_seam_lengths: false,
        default_seam_allowance_cm: default_seam_allowance_cm(),
        show_seam_allowance: true,
    };

    let mut solver = InflatableSolver::new(&proj);
    for _ in 0..240 {
        solver.step(1.0 / 60.0, 6, 10);
    }
    // Measure height (Y span) and contracted length (Z span) near center X=0 (|x| < 0.04 m)
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    let mut min_z = f64::INFINITY;
    let mut max_z = f64::NEG_INFINITY;
    for i in 0..solver.mesh.num_vertices {
        let x = solver.positions[i * 3];
        if x.abs() < 0.04 {
            min_y = min_y.min(solver.positions[i * 3 + 1]);
            max_y = max_y.max(solver.positions[i * 3 + 1]);
            min_z = min_z.min(solver.positions[i * 3 + 2]);
            max_z = max_z.max(solver.positions[i * 3 + 2]);
        }
    }
    let h_cm = (max_y - min_y) * 100.0;
    let span_cm = (max_z - min_z) * 100.0;
    let contraction_pct = (1.0 - span_cm / l0_cm) * 100.0;
    let exact_h_cm = (2.0 / PI) * l0_cm; // 10.186 cm
    let exact_contraction = (1.0 - 2.0 / PI) * 100.0; // 36.34%

    println!(
        "[Niiyama Pouch] H={h_cm:.2} cm (2D limit {exact_h_cm:.2} cm) | Span={span_cm:.2} cm | Contraction={contraction_pct:.1}% (2D limit {exact_contraction:.1}%)"
    );
    assert!(
        (h_cm - exact_h_cm).abs() / exact_h_cm < 0.12,
        "Pouch height off: {h_cm:.2} vs {exact_h_cm:.2}"
    );
    assert!(
        (contraction_pct - exact_contraction).abs() < 6.5,
        "Pouch contraction off: {contraction_pct:.1}% vs {exact_contraction:.1}%"
    );
}

/// Analytical Benchmark 4: Press-plate hydrostatic equilibrium (K5).
/// Force balance on a pressurized cushion: F_plate = P * A_contact.
#[test]
fn verify_press_plate_hydrostatic_equilibrium() {
    let mut proj = create_simple_pillow_preset();
    proj.chambers[0].pressure_kpa = 25.0;
    proj.sim_settings.floor_enabled = true;
    proj.sim_settings.press_plate_enabled = true;
    proj.sim_settings.press_plate_load_n = 50.0;
    proj.sim_settings.contact_enabled = false;
    proj.sim_settings.mesh_resolution_cm = 2.5;

    let mut solver = InflatableSolver::new(&proj);
    for _ in 0..180 {
        solver.step(1.0 / 60.0, 18, 3);
    }
    let h_50n = (solver.press_plate_y - solver.floor_y) * 100.0;
    let f_50n = solver.last_plate_force_n;
    let a_50n_cm2 = solver.last_plate_contact_area_m2 * 1e4;

    // Increase plate load to 200 N -> cushion compresses significantly & contact area grows
    proj.sim_settings.press_plate_load_n = 200.0;
    solver.update_live_parameters(&proj);
    for _ in 0..180 {
        solver.step(1.0 / 60.0, 18, 3);
    }
    let h_200n = (solver.press_plate_y - solver.floor_y) * 100.0;
    let f_200n = solver.last_plate_force_n;
    let a_200n_cm2 = solver.last_plate_contact_area_m2 * 1e4;
    let exact_pascal_min_cm2 = (200.0 / 25_000.0) * 1e4; // 80.0 cm^2

    // Raise pressure to 60 kPa at same 200 N load -> plate lifts back up & contact area shrinks!
    proj.chambers[0].pressure_kpa = 60.0;
    solver.update_live_parameters(&proj);
    for _ in 0..180 {
        solver.step(1.0 / 60.0, 18, 3);
    }
    let h_60kpa = (solver.press_plate_y - solver.floor_y) * 100.0;
    let f_60kpa = solver.last_plate_force_n;
    let a_60kpa_cm2 = solver.last_plate_contact_area_m2 * 1e4;

    println!(
        "[Press Plate] H(50N,25kPa)={h_50n:.2}cm (F={f_50n:.1}N, A={a_50n_cm2:.1}cm²) -> H(200N,25kPa)={h_200n:.2}cm (F={f_200n:.1}N, A={a_200n_cm2:.1}cm², F/P={exact_pascal_min_cm2:.1}cm²) -> H(200N,60kPa)={h_60kpa:.2}cm (F={f_60kpa:.1}N, A={a_60kpa_cm2:.1}cm²)"
    );

    assert!(
        h_200n < h_50n - 1.0,
        "Higher load must compress cushion: {h_200n:.2} vs {h_50n:.2}"
    );
    assert!(
        h_60kpa > h_200n + 0.5,
        "Higher pressure must lift plate: {h_60kpa:.2} vs {h_200n:.2}"
    );
    assert!(
        (f_50n - 50.0).abs() < 3.0,
        "50 N plate force equilibrium off: {f_50n:.1} N"
    );
    assert!(
        (f_200n - 200.0).abs() < 10.0,
        "200 N plate force equilibrium off: {f_200n:.1} N"
    );
    assert!(
        (f_60kpa - 200.0).abs() < 10.0,
        "200 N @ 60 kPa force equilibrium off: {f_60kpa:.1} N"
    );
    // Pascal's law lower bound: contact area must be >= F/P (extra area balances downward rim cloth tension)
    assert!(a_200n_cm2 >= exact_pascal_min_cm2 * 0.95 && a_200n_cm2 <= exact_pascal_min_cm2 * 1.8);
    assert!(
        a_200n_cm2 > a_50n_cm2 + 15.0,
        "Higher load must enlarge contact patch"
    );
    assert!(
        a_60kpa_cm2 < a_200n_cm2 - 15.0,
        "Higher pressure must shrink contact patch"
    );
}

/// Analytical Benchmark 5: Reference Bending Actuator (T2 from Requirements).
/// Checks straight at P2=0, bends at P2=40, returns straight at P2=0 (C4), and overlap ≈ 0 (K3/R3).
#[test]
fn verify_reference_bending_actuator_t2_reversibility_and_overlap() {
    let mut proj = create_reference_actuator_preset();
    let mut solver = InflatableSolver::new(&proj);

    // 1. P1=20, P2=0 -> straight
    for _ in 0..160 {
        solver.step(1.0 / 60.0, 36, 2); // Balanced
    }
    let tel0 = solver.get_telemetry();
    let ov0 = solver.compute_chamber_overlap_liters();

    // 2. P1=20, P2=40 -> bends cleanly
    proj.chambers[1].pressure_kpa = 40.0;
    solver.update_live_parameters(&proj);
    for _ in 0..180 {
        solver.step(1.0 / 60.0, 36, 2); // Balanced
    }
    let tel40 = solver.get_telemetry();
    let ov40 = solver.compute_chamber_overlap_liters();

    // 3. Return P2=0 on same solver -> straightens back (C4)
    proj.chambers[1].pressure_kpa = 0.0;
    solver.update_live_parameters(&proj);
    for _ in 0..180 {
        solver.step(1.0 / 60.0, 36, 2); // Balanced
    }
    let tel_ret = solver.get_telemetry();
    let ov_ret = solver.compute_chamber_overlap_liters();

    println!(
        "[T2 Ref Actuator] P2=0: {:.1}° (ov={ov0:.4}L) -> P2=40: {:.1}° (ov={ov40:.4}L) -> Return: {:.1}° (ov={ov_ret:.4}L)",
        tel0.bend_angle_deg, tel40.bend_angle_deg, tel_ret.bend_angle_deg
    );

    assert!(
        tel0.bend_angle_deg < 6.0,
        "T2 should start straight, got {:.1}°",
        tel0.bend_angle_deg
    );
    assert!(
        tel40.bend_angle_deg > tel0.bend_angle_deg + 8.0,
        "T2 must bend when C2 pressurized"
    );
    assert!(
        (tel_ret.bend_angle_deg - tel0.bend_angle_deg).abs() < 4.0,
        "T2 must return straight (C4)"
    );
    assert!(
        ov0 < 0.15 && ov40 < 0.15 && ov_ret < 0.15,
        "T2 chamber overlap must stay near 0 (K3)"
    );
}

/// Analytical Benchmark 6: Two-chamber divider wall pressure balance & reversibility (C2, C3, C4, K3).
/// Two symmetric chambers separated by an internal shared wall:
///   P1 == P2 -> net pressure = 0 -> divider wall remains flat & V1 == V2
///   P1 > P2  -> divider deflects into C2 (V1 > V2)
///   P2 > P1  -> divider deflects symmetrically into C1 (V2 > V1)
///   Return P1 == P2 -> divider returns flat, overlap ~ 0 throughout.
#[test]
fn verify_two_chamber_divider_pressure_balance_and_reversibility() {
    use std::f64::consts::PI;

    let r = 12.0_f64;
    let circ = 2.0 * PI * r;
    let h = 22.0_f64;

    let mut upper_cyl = create_rectangle_piece(
        Some("u_cyl"),
        "Upper Cyl",
        circ,
        h,
        0.0,
        30.0,
        Some(1),
        None,
    );
    upper_cyl.init3d = Some(Init3DHint::Cylinder {
        radius_cm: r,
        origin_cm: [0.0, 0.0, 0.0],
        angle_offset_rad: 0.0,
        y_sign: 1,
        normal_outward: true,
    });
    let mut lower_cyl =
        create_rectangle_piece(Some("l_cyl"), "Lower Cyl", circ, h, 0.0, 0.0, Some(2), None);
    lower_cyl.init3d = Some(Init3DHint::Cylinder {
        radius_cm: r,
        origin_cm: [0.0, -h, 0.0],
        angle_offset_rad: 0.0,
        y_sign: 1,
        normal_outward: true,
    });
    let mut top_cap =
        create_circle_piece(Some("t_cap"), "Top Cap", r, 24, 90.0, 36.0, Some(1), None);
    top_cap.init3d = Some(Init3DHint::Plane {
        origin_cm: [0.0, h, 0.0],
        axis_x: [0.0, 0.0, 1.0],
        axis_y: [1.0, 0.0, 0.0],
        flip_normal: false,
    });
    let mut bot_cap =
        create_circle_piece(Some("b_cap"), "Bot Cap", r, 24, 90.0, 4.0, Some(2), None);
    bot_cap.init3d = Some(Init3DHint::Plane {
        origin_cm: [0.0, -h, 0.0],
        axis_x: [0.0, 0.0, 1.0],
        axis_y: [-1.0, 0.0, 0.0],
        flip_normal: false,
    });
    // Shared internal divider wall: normal points -Y (from C1 into C2), so chamber_in=1, chamber_out=2
    let mut divider = create_circle_piece(
        Some("div_wall"),
        "Divider Wall",
        r,
        24,
        90.0,
        20.0,
        Some(1),
        Some(2),
    );
    divider.init3d = Some(Init3DHint::Plane {
        origin_cm: [0.0, 0.0, 0.0],
        axis_x: [0.0, 0.0, 1.0],
        axis_y: [-1.0, 0.0, 0.0],
        flip_normal: false,
    });

    let seams = vec![
        Seam {
            id: "s_uc".into(),
            name: "Upper Close".into(),
            color: SEAM_COLORS[0].into(),
            lock_length: false,
            members: vec![
                SeamMember {
                    piece_id: "u_cyl".into(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(1),
                    internal_line_id: None,
                    reverse: false,
                },
                SeamMember {
                    piece_id: "u_cyl".into(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(3),
                    internal_line_id: None,
                    reverse: true,
                },
            ],
            fold_hint: SeamFoldHint::Auto,
            construction: SeamConstruction::Auto,
            symmetry: crate::model::types::SeamSymmetryMode::Off,
        },
        Seam {
            id: "s_lc".into(),
            name: "Lower Close".into(),
            color: SEAM_COLORS[0].into(),
            lock_length: false,
            members: vec![
                SeamMember {
                    piece_id: "l_cyl".into(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(1),
                    internal_line_id: None,
                    reverse: false,
                },
                SeamMember {
                    piece_id: "l_cyl".into(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(3),
                    internal_line_id: None,
                    reverse: true,
                },
            ],
            fold_hint: SeamFoldHint::Auto,
            construction: SeamConstruction::Auto,
            symmetry: crate::model::types::SeamSymmetryMode::Off,
        },
        Seam {
            id: "s_top".into(),
            name: "Top Seam".into(),
            color: SEAM_COLORS[1].into(),
            lock_length: false,
            members: vec![
                SeamMember {
                    piece_id: "u_cyl".into(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(2),
                    internal_line_id: None,
                    reverse: false,
                },
                SeamMember {
                    piece_id: "t_cap".into(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(0),
                    internal_line_id: None,
                    reverse: true,
                },
            ],
            fold_hint: SeamFoldHint::Auto,
            construction: SeamConstruction::Auto,
            symmetry: crate::model::types::SeamSymmetryMode::Off,
        },
        Seam {
            id: "s_bot".into(),
            name: "Bot Seam".into(),
            color: SEAM_COLORS[2].into(),
            lock_length: false,
            members: vec![
                SeamMember {
                    piece_id: "l_cyl".into(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(0),
                    internal_line_id: None,
                    reverse: false,
                },
                SeamMember {
                    piece_id: "b_cap".into(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(0),
                    internal_line_id: None,
                    reverse: true,
                },
            ],
            fold_hint: SeamFoldHint::Auto,
            construction: SeamConstruction::Auto,
            symmetry: crate::model::types::SeamSymmetryMode::Off,
        },
        Seam {
            id: "s_mid".into(),
            name: "3-Way Divider Seam".into(),
            color: SEAM_COLORS[3].into(),
            lock_length: false,
            members: vec![
                SeamMember {
                    piece_id: "u_cyl".into(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(0),
                    internal_line_id: None,
                    reverse: false,
                },
                SeamMember {
                    piece_id: "l_cyl".into(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(2),
                    internal_line_id: None,
                    reverse: true,
                },
                SeamMember {
                    piece_id: "div_wall".into(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(0),
                    internal_line_id: None,
                    reverse: true,
                },
            ],
            fold_hint: SeamFoldHint::Auto,
            construction: SeamConstruction::Auto,
            symmetry: crate::model::types::SeamSymmetryMode::Off,
        },
    ];

    let mut proj = InflatableProject {
        version: 1,
        name: "Dual Chamber Divider".into(),
        description: None,
        material: fabric_presets()[0].clone(),
        chambers: vec![
            Chamber::new(1, "C1", 20.0, "#2563EB"),
            Chamber::new(2, "C2", 20.0, "#10B981"),
        ],
        pieces: vec![upper_cyl, lower_cyl, top_cap, bot_cap, divider],
        seams,
        weights: Vec::new(),
        sim_settings: SimSettings {
            contact_enabled: true,
            floor_enabled: false,
            press_plate_enabled: false,
            gravity_enabled: false,
            stabilize_base: false,
            mesh_resolution_cm: 3.5,
            ..SimSettings::default()
        },
        snap_to_grid: false,
        grid_size_cm: 1.0,
        global_lock_seam_lengths: false,
        default_seam_allowance_cm: default_seam_allowance_cm(),
        show_seam_allowance: true,
    };

    let mut solver = InflatableSolver::new(&proj);
    let div_range = solver.mesh.piece_ranges[4].clone();
    let measure_div_deflection_cm = |s: &InflatableSolver| -> f64 {
        // Measure center deflection of divider relative to its rim (average of boundary vs interior)
        let mut rim_y = 0.0;
        let mut rim_n = 0usize;
        let mut center_y = 0.0;
        let mut center_n = 0usize;
        for i in div_range.vert_start..div_range.vert_end {
            let u = s.mesh.rest_uv[i * 2];
            let v = s.mesh.rest_uv[i * 2 + 1];
            let r_uv = u.hypot(v);
            if r_uv > 0.10 {
                rim_y += s.positions[i * 3 + 1];
                rim_n += 1;
            } else if r_uv < 0.05 {
                center_y += s.positions[i * 3 + 1];
                center_n += 1;
            }
        }
        ((center_y / center_n.max(1) as f64) - (rim_y / rim_n.max(1) as f64)) * 100.0
    };

    // 1. Equal pressure: P1=20, P2=20 -> divider stays flat!
    for _ in 0..120 {
        solver.step(1.0 / 60.0, 36, 2); // Balanced
    }
    let dy_eq = measure_div_deflection_cm(&solver);
    let tel_eq = solver.get_telemetry();
    let ov_eq = solver.compute_chamber_overlap_liters();

    // 2. P1=35, P2=5 -> divider bulges DOWN into C2 (dy < 0, V1 > V2)
    proj.chambers[0].pressure_kpa = 35.0;
    proj.chambers[1].pressure_kpa = 5.0;
    solver.update_live_parameters(&proj);
    for _ in 0..140 {
        solver.step(1.0 / 60.0, 36, 2); // Balanced
    }
    let dy_p1 = measure_div_deflection_cm(&solver);
    let tel_p1 = solver.get_telemetry();
    let ov_p1 = solver.compute_chamber_overlap_liters();

    // 3. P1=5, P2=35 -> divider bulges UP into C1 (dy > 0, V2 > V1)
    proj.chambers[0].pressure_kpa = 5.0;
    proj.chambers[1].pressure_kpa = 35.0;
    solver.update_live_parameters(&proj);
    for _ in 0..160 {
        solver.step(1.0 / 60.0, 36, 2); // Balanced
    }
    let dy_p2 = measure_div_deflection_cm(&solver);
    let tel_p2 = solver.get_telemetry();
    let ov_p2 = solver.compute_chamber_overlap_liters();

    // 4. Return to P1=20, P2=20 -> divider flattens back!
    proj.chambers[0].pressure_kpa = 20.0;
    proj.chambers[1].pressure_kpa = 20.0;
    solver.update_live_parameters(&proj);
    for _ in 0..160 {
        solver.step(1.0 / 60.0, 36, 2); // Balanced
    }
    let dy_ret = measure_div_deflection_cm(&solver);

    println!(
        "[Divider Balance] Eq: dy={dy_eq:+.2}cm (V={:.2}/{:.2}L ov={ov_eq:.4}L) | P1>P2: dy={dy_p1:+.2}cm (V={:.2}/{:.2}L ov={ov_p1:.4}L) | P2>P1: dy={dy_p2:+.2}cm (V={:.2}/{:.2}L ov={ov_p2:.4}L) | Return: dy={dy_ret:+.2}cm",
        tel_eq.volumes[0].volume_liters,
        tel_eq.volumes[1].volume_liters,
        tel_p1.volumes[0].volume_liters,
        tel_p1.volumes[1].volume_liters,
        tel_p2.volumes[0].volume_liters,
        tel_p2.volumes[1].volume_liters,
    );

    assert!(
        dy_eq.abs() < 0.6,
        "Equal pressure divider must stay flat: {dy_eq:+.2} cm"
    );
    assert!(
        dy_p1 < -1.5,
        "P1>P2 must bulge divider into C2: {dy_p1:+.2} cm"
    );
    assert!(
        dy_p2 > 1.5,
        "P2>P1 must bulge divider into C1: {dy_p2:+.2} cm"
    );
    assert!(
        (dy_p1 + dy_p2).abs() < 1.2,
        "Opposite pressures must deflect symmetrically: {dy_p1:+.2} vs {dy_p2:+.2}"
    );
    assert!(
        dy_ret.abs() < 0.8,
        "Divider must return flat on equal pressure (C4): {dy_ret:+.2} cm"
    );
    assert!(
        ov_eq < 0.15 && ov_p1 < 0.15 && ov_p2 < 0.15,
        "Chambers must not overlap (K3)"
    );
}

/// Material Audit Test: Verify all built-in fabric presets satisfy real-world textile engineering bounds
/// (ISO 13934-1 strip strength, lockstitch/weld seam efficiency 45-70%, gsm/thickness/stiffness bounds).
#[test]
fn verify_fabric_preset_parameters_physical_bounds() {
    let presets = fabric_presets();
    assert_eq!(presets.len(), 6);
    for m in &presets {
        let is_rubber = m.id.contains("rubber");
        let max_gsm = if is_rubber { 750.0 } else { 450.0 };
        assert!(
            m.areal_density_gsm >= 40.0 && m.areal_density_gsm <= max_gsm,
            "{} gsm={}",
            m.name,
            m.areal_density_gsm
        );
        assert!(
            m.thickness_mm >= 0.04 && m.thickness_mm <= 1.2,
            "{} thick={}",
            m.name,
            m.thickness_mm
        );
        assert!(
            m.tensile_stiffness_n_per_mm >= 30.0 && m.tensile_stiffness_n_per_mm <= 220.0,
            "{} E*t={}",
            m.name,
            m.tensile_stiffness_n_per_mm
        );
        assert!(
            m.cloth_break_strength_n_per_cm >= 60.0 && m.cloth_break_strength_n_per_cm <= 220.0,
            "{} cloth_break={}",
            m.name,
            m.cloth_break_strength_n_per_cm
        );
        let seam_eff = m.seam_break_strength_n_per_cm / m.cloth_break_strength_n_per_cm;
        assert!(
            (0.45..=0.70).contains(&seam_eff),
            "{} seam efficiency {:.2} outside realistic 45-70% range",
            m.name,
            seam_eff
        );
        let wr = m.weft_ratio();
        assert!((0.65..=1.05).contains(&wr), "{} weft_ratio={wr}", m.name);
        let br = m.bias_ratio();
        let max_br = if is_rubber { 0.40 } else { 0.25 };
        assert!((0.05..=max_br).contains(&br), "{} bias_ratio={br}", m.name);
        let lock = m.shear_lock();
        assert!(
            (28.0..=45.0).contains(&lock),
            "{} shear_lock={lock}",
            m.name
        );
        if is_rubber {
            assert!(
                m.friction_mu() >= 0.9 && m.friction_mu() <= 1.5,
                "{} friction_mu={}",
                m.name,
                m.friction_mu()
            );
        }
    }
}

/// Regression Test: Pouch chamber sewn onto the interior of a larger cloth piece via internal sew lines
/// (like `knee_v2.json`). Verifies:
///   1. Triangles of the base cloth enclosed by the internal sew loop automatically get `tri_chamber_out = 2`
///      while triangles outside the loop remain `tri_chamber_out = -1` (atmosphere).
///   2. Unhinted patch & cap normals orient outward so net pressure force on Chamber 2 ≈ 0 N (no rocket thrust!).
///   3. Chamber 2 inflates cleanly with positive volume and minimal center-of-mass drift.
#[test]
fn verify_internal_sew_loop_pouch_zero_net_force() {
    use std::f64::consts::PI;

    let r = 10.7_f64;
    let circ = 2.0 * PI * r; // ~67.23 cm
    let h = 60.0_f64;

    let mut tube = create_rectangle_piece(Some("tube"), "Tube", circ, h, 0.0, 0.0, Some(1), None);
    // 4 internal sew lines enclosing a 32 x 26 cm region on the front of the tube
    // (intentionally include a 1.2 cm corner gap to test hand-drawn loop closure!)
    let il_r = add_internal_sew_line(
        &mut tube,
        "R".into(),
        vec![Vec2::new(49.0, 17.0), Vec2::new(49.0, 43.0)],
    );
    let il_t = add_internal_sew_line(
        &mut tube,
        "T".into(),
        vec![Vec2::new(49.1, 43.0), Vec2::new(17.0, 43.0)],
    );
    let il_b = add_internal_sew_line(
        &mut tube,
        "B".into(),
        vec![Vec2::new(47.8, 17.0), Vec2::new(17.0, 17.0)],
    ); // 1.2 cm gap at BR!
    let il_l = add_internal_sew_line(
        &mut tube,
        "L".into(),
        vec![Vec2::new(17.0, 17.0), Vec2::new(17.0, 43.2)],
    );

    let bot_cap = create_circle_piece(Some("bot"), "Bot", r, 24, 80.0, 0.0, Some(1), None);
    let top_cap = create_circle_piece(Some("top"), "Top", r, 24, 80.0, 40.0, Some(1), None);
    let patch = create_rectangle_piece(
        Some("patch"),
        "Patch C2",
        32.0,
        26.0,
        80.0,
        20.0,
        Some(2),
        None,
    );

    let seams = vec![
        Seam {
            id: "s_cyl".into(),
            name: "Cyl".into(),
            color: SEAM_COLORS[0].into(),
            lock_length: false,
            members: vec![
                SeamMember {
                    piece_id: "tube".into(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(1),
                    internal_line_id: None,
                    reverse: false,
                },
                SeamMember {
                    piece_id: "tube".into(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(3),
                    internal_line_id: None,
                    reverse: true,
                },
            ],
            fold_hint: SeamFoldHint::Auto,
            construction: SeamConstruction::Auto,
            symmetry: crate::model::types::SeamSymmetryMode::Off,
        },
        Seam {
            id: "s_bot".into(),
            name: "Bot".into(),
            color: SEAM_COLORS[1].into(),
            lock_length: false,
            members: vec![
                SeamMember {
                    piece_id: "tube".into(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(0),
                    internal_line_id: None,
                    reverse: false,
                },
                SeamMember {
                    piece_id: "bot".into(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(0),
                    internal_line_id: None,
                    reverse: true,
                },
            ],
            fold_hint: SeamFoldHint::Auto,
            construction: SeamConstruction::Auto,
            symmetry: crate::model::types::SeamSymmetryMode::Off,
        },
        Seam {
            id: "s_top".into(),
            name: "Top".into(),
            color: SEAM_COLORS[2].into(),
            lock_length: false,
            members: vec![
                SeamMember {
                    piece_id: "tube".into(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(2),
                    internal_line_id: None,
                    reverse: false,
                },
                SeamMember {
                    piece_id: "top".into(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(0),
                    internal_line_id: None,
                    reverse: true,
                },
            ],
            fold_hint: SeamFoldHint::Auto,
            construction: SeamConstruction::Auto,
            symmetry: crate::model::types::SeamSymmetryMode::Off,
        },
        // Sew Patch C2 (sides 0=B, 1=R, 2=T, 3=L) onto the 4 internal lines of Tube
        Seam {
            id: "s_pt".into(),
            name: "PT".into(),
            color: SEAM_COLORS[3].into(),
            lock_length: false,
            members: vec![
                SeamMember {
                    piece_id: "tube".into(),
                    kind: SeamMemberKind::Internal,
                    side_index: None,
                    internal_line_id: Some(il_t),
                    reverse: false,
                },
                SeamMember {
                    piece_id: "patch".into(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(2),
                    internal_line_id: None,
                    reverse: false,
                },
            ],
            fold_hint: SeamFoldHint::Auto,
            construction: SeamConstruction::Auto,
            symmetry: crate::model::types::SeamSymmetryMode::Off,
        },
        Seam {
            id: "s_pr".into(),
            name: "PR".into(),
            color: SEAM_COLORS[4].into(),
            lock_length: false,
            members: vec![
                SeamMember {
                    piece_id: "tube".into(),
                    kind: SeamMemberKind::Internal,
                    side_index: None,
                    internal_line_id: Some(il_r),
                    reverse: false,
                },
                SeamMember {
                    piece_id: "patch".into(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(1),
                    internal_line_id: None,
                    reverse: false,
                },
            ],
            fold_hint: SeamFoldHint::Auto,
            construction: SeamConstruction::Auto,
            symmetry: crate::model::types::SeamSymmetryMode::Off,
        },
        Seam {
            id: "s_pb".into(),
            name: "PB".into(),
            color: SEAM_COLORS[5].into(),
            lock_length: false,
            members: vec![
                SeamMember {
                    piece_id: "tube".into(),
                    kind: SeamMemberKind::Internal,
                    side_index: None,
                    internal_line_id: Some(il_b),
                    reverse: false,
                },
                SeamMember {
                    piece_id: "patch".into(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(0),
                    internal_line_id: None,
                    reverse: true,
                },
            ],
            fold_hint: SeamFoldHint::Auto,
            construction: SeamConstruction::Auto,
            symmetry: crate::model::types::SeamSymmetryMode::Off,
        },
        Seam {
            id: "s_pl".into(),
            name: "PL".into(),
            color: SEAM_COLORS[6].into(),
            lock_length: false,
            members: vec![
                SeamMember {
                    piece_id: "patch".into(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(3),
                    internal_line_id: None,
                    reverse: false,
                },
                SeamMember {
                    piece_id: "tube".into(),
                    kind: SeamMemberKind::Internal,
                    side_index: None,
                    internal_line_id: Some(il_l),
                    reverse: true,
                },
            ],
            fold_hint: SeamFoldHint::Auto,
            construction: SeamConstruction::Auto,
            symmetry: crate::model::types::SeamSymmetryMode::Off,
        },
    ];

    let proj = InflatableProject {
        version: 1,
        name: "Internal Loop Pouch".into(),
        description: None,
        material: fabric_presets()[1].clone(),
        chambers: vec![
            Chamber::new(1, "C1", 30.0, "#2563EB"),
            Chamber::new(2, "C2", 55.0, "#10B981"),
        ],
        pieces: vec![bot_cap, top_cap, patch, tube],
        seams,
        weights: Vec::new(),
        sim_settings: SimSettings {
            contact_enabled: false,
            floor_enabled: false,
            press_plate_enabled: false,
            gravity_enabled: false,
            stabilize_base: false,
            mesh_resolution_cm: 3.0,
            ..SimSettings::default()
        },
        snap_to_grid: false,
        grid_size_cm: 1.0,
        global_lock_seam_lengths: false,
        default_seam_allowance_cm: default_seam_allowance_cm(),
        show_seam_allowance: true,
    };

    let mut solver = InflatableSolver::new(&proj);

    // 1. Verify Tube has BOTH shared (c_in=1, c_out=2) AND outer (c_in=1, c_out=-1) triangles!
    let tube_r = solver
        .mesh
        .piece_ranges
        .iter()
        .find(|r| r.piece_id == "tube")
        .unwrap()
        .clone();
    let mut shared_tris = 0usize;
    let mut outer_tris = 0usize;
    for t in tube_r.tri_start..tube_r.tri_end {
        if solver.mesh.tri_chamber_in[t] == 1 && solver.mesh.tri_chamber_out[t] == 2 {
            shared_tris += 1;
        } else if solver.mesh.tri_chamber_in[t] == 1 && solver.mesh.tri_chamber_out[t] == -1 {
            outer_tris += 1;
        }
    }
    assert!(
        shared_tris > 20 && outer_tris > 100,
        "shared={shared_tris}, outer={outer_tris}"
    );

    // 2. Step simulation with zero anchors (stabilize_base=false) and verify ZERO rocket thrust!
    let com = |s: &InflatableSolver| -> [f64; 3] {
        let mut sum = [0.0; 3];
        let mut m_sum = 0.0;
        for i in 0..s.mesh.num_vertices {
            let m = if s.inv_mass[i] > 1e-12 {
                1.0 / s.inv_mass[i]
            } else {
                0.0
            };
            sum[0] += s.positions[i * 3] * m;
            sum[1] += s.positions[i * 3 + 1] * m;
            sum[2] += s.positions[i * 3 + 2] * m;
            m_sum += m;
        }
        [sum[0] / m_sum, sum[1] / m_sum, sum[2] / m_sum]
    };
    let com0 = com(&solver);
    for _ in 0..120 {
        solver.step(1.0 / 60.0, 12, 3);
    }
    let com1 = com(&solver);
    let drift_cm =
        ((com1[0] - com0[0]).powi(2) + (com1[1] - com0[1]).powi(2) + (com1[2] - com0[2]).powi(2))
            .sqrt()
            * 100.0;

    // Measure net pressure force on Chamber 2 alone
    let mut f_c2 = [0.0_f64; 3];
    let p2 = 55_000.0;
    for t in 0..solver.mesh.num_triangles {
        let sign = if solver.mesh.tri_chamber_in[t] == 2 && solver.mesh.tri_chamber_out[t] != 2 {
            1.0
        } else if solver.mesh.tri_chamber_out[t] == 2 && solver.mesh.tri_chamber_in[t] != 2 {
            -1.0
        } else {
            continue;
        };
        let (a, b, c) = (
            solver.mesh.triangles[t * 3] * 3,
            solver.mesh.triangles[t * 3 + 1] * 3,
            solver.mesh.triangles[t * 3 + 2] * 3,
        );
        let e1 = [
            solver.positions[b] - solver.positions[a],
            solver.positions[b + 1] - solver.positions[a + 1],
            solver.positions[b + 2] - solver.positions[a + 2],
        ];
        let e2 = [
            solver.positions[c] - solver.positions[a],
            solver.positions[c + 1] - solver.positions[a + 1],
            solver.positions[c + 2] - solver.positions[a + 2],
        ];
        let f = 0.5 * p2 * sign;
        f_c2[0] += (e1[1] * e2[2] - e1[2] * e2[1]) * f;
        f_c2[1] += (e1[2] * e2[0] - e1[0] * e2[2]) * f;
        f_c2[2] += (e1[0] * e2[1] - e1[1] * e2[0]) * f;
    }
    let f_c2_mag = (f_c2[0].powi(2) + f_c2[1].powi(2) + f_c2[2].powi(2)).sqrt();
    let tel = solver.get_telemetry();
    println!(
        "[Internal Loop Pouch] shared_tris={shared_tris}, outer_tris={outer_tris} | net_F_C2={f_c2_mag:.1} N (was ~4500 N!) | COM drift={drift_cm:.2} cm | C1={:.2}L C2={:.2}L",
        tel.volumes[0].volume_liters, tel.volumes[1].volume_liters
    );
    assert!(
        f_c2_mag < 150.0,
        "Chamber 2 net pressure force must be near zero, got {f_c2_mag:.1} N"
    );
    assert!(
        drift_cm < 8.0,
        "Free-floating actuator should not rocket away, drifted {drift_cm:.2} cm"
    );
    assert!(
        tel.volumes[1].volume_liters > 0.3,
        "Chamber 2 should inflate with positive volume"
    );
}

/// Regression test mirroring user's `knee_v2.json`:
/// - Main cylinder (67.1 x 61.5 cm, C1=31 kPa) with two unhinted circular end caps (R=10.7 cm)
/// - Darted cutout hole inside the front face sewn shut in 4 pairs
/// - 4 hand-drawn internal sew lines wrapping ~217° around the hole (including a 1.45 cm corner gap)
/// - Unhinted patch (40.1 x 33.3 cm, C2=55 kPa) sewn to the 4 internal sew lines
///
/// Verifies both C1 and C2 are closed surfaces with near-zero net pressure force and positive volumes.
#[test]
fn verify_knee_v2_hole_and_217deg_internal_pouch() {
    let r = 10.695145956105101;
    let bot_cap = create_circle_piece(Some("piece_156"), "Bot", r, 28, 37.0, -20.0, Some(1), None);
    let top_cap = create_circle_piece(Some("piece_185"), "Top", r, 28, 37.0, 80.0, Some(1), None);

    let patch = PatternPiece {
        id: "piece_327".into(),
        name: "Patch C2".into(),
        offset_x: 127.1,
        offset_y: 61.8,
        vertices: vec![
            PatternVertex {
                id: "v_328".into(),
                x: -5.0503,
                y: -6.6479,
                is_anchor: true,
            },
            PatternVertex {
                id: "v_329".into(),
                x: 35.0503,
                y: -6.6479,
                is_anchor: true,
            },
            PatternVertex {
                id: "v_330".into(),
                x: 35.0503,
                y: 26.6479,
                is_anchor: true,
            },
            PatternVertex {
                id: "v_331".into(),
                x: -5.0503,
                y: 26.6479,
                is_anchor: true,
            },
        ],
        holes: None,
        internal_lines: vec![],
        chamber_in: Some(2),
        chamber_out: None,
        parametric: ParametricMeta::Polygon,
        init3d: None,
        is_base: None,
        bend_role: None,
        grain_angle_deg: None,
        symmetry_link: None,
        self_symmetry: None,
        seam_allowance_cm: None,
        side_seam_allowance_cm: std::collections::BTreeMap::new(),
        material_override: None,
        patch_link: None,
    };

    let mut tube = PatternPiece {
        id: "piece_332".into(),
        name: "Knee Tube".into(),
        offset_x: 127.1,
        offset_y: 2.5,
        vertices: vec![
            PatternVertex {
                id: "v_333".into(),
                x: -18.5293,
                y: -20.7329,
                is_anchor: true,
            },
            PatternVertex {
                id: "v_334".into(),
                x: 48.5293,
                y: -20.7329,
                is_anchor: true,
            },
            PatternVertex {
                id: "v_335".into(),
                x: 48.5293,
                y: 40.7329,
                is_anchor: true,
            },
            PatternVertex {
                id: "v_336".into(),
                x: -18.5293,
                y: 40.7329,
                is_anchor: true,
            },
        ],
        holes: Some(vec![PatternHole {
            id: "hole_369".into(),
            name: "Dart Cutout".into(),
            vertices: vec![
                PatternVertex {
                    id: "hv_365".into(),
                    x: 6.3708,
                    y: 2.2515,
                    is_anchor: true,
                },
                PatternVertex {
                    id: "hv_384".into(),
                    x: 6.7114,
                    y: -2.6980,
                    is_anchor: false,
                },
                PatternVertex {
                    id: "hv_380".into(),
                    x: 15.0,
                    y: -7.1612,
                    is_anchor: true,
                },
                PatternVertex {
                    id: "hv_383".into(),
                    x: 23.2886,
                    y: -2.6980,
                    is_anchor: false,
                },
                PatternVertex {
                    id: "hv_377".into(),
                    x: 23.6292,
                    y: 2.2515,
                    is_anchor: true,
                },
                PatternVertex {
                    id: "hv_366".into(),
                    x: 32.8347,
                    y: 10.0,
                    is_anchor: true,
                },
                PatternVertex {
                    id: "hv_376".into(),
                    x: 23.1340,
                    y: 17.8769,
                    is_anchor: true,
                },
                PatternVertex {
                    id: "hv_385".into(),
                    x: 23.0896,
                    y: 22.7443,
                    is_anchor: false,
                },
                PatternVertex {
                    id: "hv_379".into(),
                    x: 15.0,
                    y: 26.7568,
                    is_anchor: true,
                },
                PatternVertex {
                    id: "hv_386".into(),
                    x: 6.9104,
                    y: 22.7443,
                    is_anchor: false,
                },
                PatternVertex {
                    id: "hv_367".into(),
                    x: 6.8660,
                    y: 17.8769,
                    is_anchor: true,
                },
                PatternVertex {
                    id: "hv_368".into(),
                    x: -2.8347,
                    y: 10.0,
                    is_anchor: true,
                },
            ],
            symmetry_link: None,
        }]),
        internal_lines: vec![],
        chamber_in: Some(1),
        chamber_out: None,
        parametric: ParametricMeta::Polygon,
        init3d: None,
        is_base: None,
        bend_role: None,
        grain_angle_deg: None,
        symmetry_link: None,
        self_symmetry: None,
        seam_allowance_cm: None,
        side_seam_allowance_cm: std::collections::BTreeMap::new(),
        material_override: None,
        patch_link: None,
    };

    let il_r = add_internal_sew_line(
        &mut tube,
        "R".into(),
        vec![Vec2::new(35.9458, -12.3125), Vec2::new(36.2228, 27.7807)],
    );
    let il_t = add_internal_sew_line(
        &mut tube,
        "T".into(),
        vec![Vec2::new(36.3028, 27.7184), Vec2::new(-4.3265, 27.9147)],
    );
    let il_b = add_internal_sew_line(
        &mut tube,
        "B".into(),
        vec![Vec2::new(34.4959, -12.3042), Vec2::new(-4.3368, -12.0416)],
    );
    let il_l = add_internal_sew_line(
        &mut tube,
        "L".into(),
        vec![Vec2::new(-4.4250, -12.3583), Vec2::new(-4.4147, 28.2751)],
    );

    let b_mem = |pid: &str, side: usize, rev: bool| SeamMember {
        piece_id: pid.into(),
        kind: SeamMemberKind::Boundary,
        side_index: Some(side),
        internal_line_id: None,
        reverse: rev,
    };
    let i_mem = |pid: &str, il: &str, rev: bool| SeamMember {
        piece_id: pid.into(),
        kind: SeamMemberKind::Internal,
        side_index: None,
        internal_line_id: Some(il.into()),
        reverse: rev,
    };

    let seams = vec![
        Seam {
            id: "s_371".into(),
            name: "H1".into(),
            color: SEAM_COLORS[0].into(),
            lock_length: false,
            members: vec![b_mem("piece_332", 10, false), b_mem("piece_332", 11, true)],
            fold_hint: SeamFoldHint::Auto,
            construction: SeamConstruction::Auto,
            symmetry: crate::model::types::SeamSymmetryMode::Off,
        },
        Seam {
            id: "s_373".into(),
            name: "Top".into(),
            color: SEAM_COLORS[1].into(),
            lock_length: true,
            members: vec![b_mem("piece_332", 2, false), b_mem("piece_185", 0, true)],
            fold_hint: SeamFoldHint::Auto,
            construction: SeamConstruction::Auto,
            symmetry: crate::model::types::SeamSymmetryMode::Off,
        },
        Seam {
            id: "s_374".into(),
            name: "Bot".into(),
            color: SEAM_COLORS[2].into(),
            lock_length: true,
            members: vec![b_mem("piece_332", 0, false), b_mem("piece_156", 0, true)],
            fold_hint: SeamFoldHint::Auto,
            construction: SeamConstruction::Auto,
            symmetry: crate::model::types::SeamSymmetryMode::Off,
        },
        Seam {
            id: "s_375".into(),
            name: "Cyl".into(),
            color: SEAM_COLORS[3].into(),
            lock_length: false,
            members: vec![b_mem("piece_332", 1, false), b_mem("piece_332", 3, true)],
            fold_hint: SeamFoldHint::Auto,
            construction: SeamConstruction::Auto,
            symmetry: crate::model::types::SeamSymmetryMode::Off,
        },
        Seam {
            id: "s_378".into(),
            name: "H2".into(),
            color: SEAM_COLORS[4].into(),
            lock_length: false,
            members: vec![b_mem("piece_332", 7, false), b_mem("piece_332", 6, true)],
            fold_hint: SeamFoldHint::Auto,
            construction: SeamConstruction::Auto,
            symmetry: crate::model::types::SeamSymmetryMode::Off,
        },
        Seam {
            id: "s_381".into(),
            name: "H3".into(),
            color: SEAM_COLORS[5].into(),
            lock_length: false,
            members: vec![b_mem("piece_332", 8, false), b_mem("piece_332", 9, true)],
            fold_hint: SeamFoldHint::Auto,
            construction: SeamConstruction::Auto,
            symmetry: crate::model::types::SeamSymmetryMode::Off,
        },
        Seam {
            id: "s_382".into(),
            name: "H4".into(),
            color: SEAM_COLORS[6].into(),
            lock_length: false,
            members: vec![b_mem("piece_332", 5, false), b_mem("piece_332", 4, true)],
            fold_hint: SeamFoldHint::Auto,
            construction: SeamConstruction::Auto,
            symmetry: crate::model::types::SeamSymmetryMode::Off,
        },
        Seam {
            id: "s_391".into(),
            name: "PT".into(),
            color: SEAM_COLORS[0].into(),
            lock_length: false,
            members: vec![
                i_mem("piece_332", &il_t, false),
                b_mem("piece_327", 2, false),
            ],
            fold_hint: SeamFoldHint::Auto,
            construction: SeamConstruction::Auto,
            symmetry: crate::model::types::SeamSymmetryMode::Off,
        },
        Seam {
            id: "s_392".into(),
            name: "PR".into(),
            color: SEAM_COLORS[1].into(),
            lock_length: false,
            members: vec![
                i_mem("piece_332", &il_r, false),
                b_mem("piece_327", 1, false),
            ],
            fold_hint: SeamFoldHint::Auto,
            construction: SeamConstruction::Auto,
            symmetry: crate::model::types::SeamSymmetryMode::Off,
        },
        Seam {
            id: "s_393".into(),
            name: "PB".into(),
            color: SEAM_COLORS[2].into(),
            lock_length: false,
            members: vec![
                i_mem("piece_332", &il_b, false),
                b_mem("piece_327", 0, true),
            ],
            fold_hint: SeamFoldHint::Auto,
            construction: SeamConstruction::Auto,
            symmetry: crate::model::types::SeamSymmetryMode::Off,
        },
        Seam {
            id: "s_394".into(),
            name: "PL".into(),
            color: SEAM_COLORS[3].into(),
            lock_length: false,
            members: vec![
                b_mem("piece_327", 3, false),
                i_mem("piece_332", &il_l, true),
            ],
            fold_hint: SeamFoldHint::Auto,
            construction: SeamConstruction::Auto,
            symmetry: crate::model::types::SeamSymmetryMode::Off,
        },
    ];

    let proj = InflatableProject {
        version: 1,
        name: "Knee V2 Regression".into(),
        description: None,
        material: fabric_presets()[1].clone(),
        chambers: vec![
            Chamber::new(1, "Chamber 1", 31.0, "#2563EB"),
            Chamber::new(2, "Chamber 2", 55.0, "#10B981"),
        ],
        pieces: vec![bot_cap, top_cap, patch, tube],
        seams,
        weights: Vec::new(),
        sim_settings: SimSettings {
            contact_enabled: false,
            floor_enabled: false,
            press_plate_enabled: false,
            gravity_enabled: false,
            stabilize_base: false,
            mesh_resolution_cm: 2.5,
            ..SimSettings::default()
        },
        snap_to_grid: false,
        grid_size_cm: 1.0,
        global_lock_seam_lengths: false,
        default_seam_allowance_cm: default_seam_allowance_cm(),
        show_seam_allowance: true,
    };

    let mut solver = InflatableSolver::new(&proj);

    let tube_r = solver
        .mesh
        .piece_ranges
        .iter()
        .find(|r| r.piece_id == "piece_332")
        .unwrap()
        .clone();
    let mut shared_tris = 0usize;
    let mut outer_tris = 0usize;
    for t in tube_r.tri_start..tube_r.tri_end {
        if solver.mesh.tri_chamber_in[t] == 1 && solver.mesh.tri_chamber_out[t] == 2 {
            shared_tris += 1;
        } else if solver.mesh.tri_chamber_in[t] == 1 && solver.mesh.tri_chamber_out[t] == -1 {
            outer_tris += 1;
        }
    }
    assert!(
        shared_tris > 100 && outer_tris > 300,
        "shared={shared_tris}, outer={outer_tris}"
    );

    let com = |s: &InflatableSolver| -> [f64; 3] {
        let mut sum = [0.0; 3];
        let mut m_sum = 0.0;
        for i in 0..s.mesh.num_vertices {
            let m = if s.inv_mass[i] > 1e-12 {
                1.0 / s.inv_mass[i]
            } else {
                0.0
            };
            sum[0] += s.positions[i * 3] * m;
            sum[1] += s.positions[i * 3 + 1] * m;
            sum[2] += s.positions[i * 3 + 2] * m;
            m_sum += m;
        }
        [sum[0] / m_sum, sum[1] / m_sum, sum[2] / m_sum]
    };

    let net_chamber_force = |s: &InflatableSolver, cid: i32, p_pa: f64| -> f64 {
        let mut f_vec = [0.0_f64; 3];
        for t in 0..s.mesh.num_triangles {
            let sign = if s.mesh.tri_chamber_in[t] == cid && s.mesh.tri_chamber_out[t] != cid {
                1.0
            } else if s.mesh.tri_chamber_out[t] == cid && s.mesh.tri_chamber_in[t] != cid {
                -1.0
            } else {
                continue;
            };
            let (a, b, c) = (
                s.mesh.triangles[t * 3] * 3,
                s.mesh.triangles[t * 3 + 1] * 3,
                s.mesh.triangles[t * 3 + 2] * 3,
            );
            let e1 = [
                s.positions[b] - s.positions[a],
                s.positions[b + 1] - s.positions[a + 1],
                s.positions[b + 2] - s.positions[a + 2],
            ];
            let e2 = [
                s.positions[c] - s.positions[a],
                s.positions[c + 1] - s.positions[a + 1],
                s.positions[c + 2] - s.positions[a + 2],
            ];
            let f = 0.5 * p_pa * sign;
            f_vec[0] += (e1[1] * e2[2] - e1[2] * e2[1]) * f;
            f_vec[1] += (e1[2] * e2[0] - e1[0] * e2[2]) * f;
            f_vec[2] += (e1[0] * e2[1] - e1[1] * e2[0]) * f;
        }
        (f_vec[0].powi(2) + f_vec[1].powi(2) + f_vec[2].powi(2)).sqrt()
    };

    let com0 = com(&solver);
    for _ in 0..80 {
        solver.step(1.0 / 60.0, 12, 3);
    }
    let com80 = com(&solver);
    for _ in 0..80 {
        solver.step(1.0 / 60.0, 12, 3);
    }
    let com160 = com(&solver);
    let total_drift_cm = ((com160[0] - com0[0]).powi(2)
        + (com160[1] - com0[1]).powi(2)
        + (com160[2] - com0[2]).powi(2))
    .sqrt()
        * 100.0;
    let steady_drift_cm = ((com160[0] - com80[0]).powi(2)
        + (com160[1] - com80[1]).powi(2)
        + (com160[2] - com80[2]).powi(2))
    .sqrt()
        * 100.0;
    let f_c1 = net_chamber_force(&solver, 1, 31_000.0);
    let f_c2 = net_chamber_force(&solver, 2, 55_000.0);
    // Exact net force actually applied by the solver in its last substep (uses seam-welded pressure positions)
    let mut f_solver = [0.0_f64; 3];
    for i in 0..solver.mesh.num_vertices {
        f_solver[0] += solver.forces[i * 3];
        f_solver[1] += solver.forces[i * 3 + 1];
        f_solver[2] += solver.forces[i * 3 + 2];
    }
    let f_solver_mag = (f_solver[0].powi(2) + f_solver[1].powi(2) + f_solver[2].powi(2)).sqrt();
    // Measure net_F_C2 with stitch vertices snapped together to confirm 0.0 N topological closure
    let mut pos_welded = solver.positions.clone();
    for _ in 0..4 {
        for st in &solver.mesh.seam_stitches {
            let (a, b) = (st.v_a * 3, st.v_b * 3);
            for k in 0..3 {
                let m = 0.5 * (pos_welded[a + k] + pos_welded[b + k]);
                pos_welded[a + k] = m;
                pos_welded[b + k] = m;
            }
        }
    }
    let mut f_c2_welded = [0.0_f64; 3];
    for t in 0..solver.mesh.num_triangles {
        let sign = if solver.mesh.tri_chamber_in[t] == 2 && solver.mesh.tri_chamber_out[t] != 2 {
            1.0
        } else if solver.mesh.tri_chamber_out[t] == 2 && solver.mesh.tri_chamber_in[t] != 2 {
            -1.0
        } else {
            continue;
        };
        let (a, b, c) = (
            solver.mesh.triangles[t * 3] * 3,
            solver.mesh.triangles[t * 3 + 1] * 3,
            solver.mesh.triangles[t * 3 + 2] * 3,
        );
        let e1 = [
            pos_welded[b] - pos_welded[a],
            pos_welded[b + 1] - pos_welded[a + 1],
            pos_welded[b + 2] - pos_welded[a + 2],
        ];
        let e2 = [
            pos_welded[c] - pos_welded[a],
            pos_welded[c + 1] - pos_welded[a + 1],
            pos_welded[c + 2] - pos_welded[a + 2],
        ];
        let f = 0.5 * 55_000.0 * sign;
        f_c2_welded[0] += (e1[1] * e2[2] - e1[2] * e2[1]) * f;
        f_c2_welded[1] += (e1[2] * e2[0] - e1[0] * e2[2]) * f;
        f_c2_welded[2] += (e1[0] * e2[1] - e1[1] * e2[0]) * f;
    }
    let f_c2_welded_mag =
        (f_c2_welded[0].powi(2) + f_c2_welded[1].powi(2) + f_c2_welded[2].powi(2)).sqrt();
    let tel = solver.get_telemetry();
    println!(
        "[Knee V2 217°+Hole] shared_tris={shared_tris}, outer_tris={outer_tris} | solver_net_F={f_solver_mag:.4} N (raw C1={f_c1:.1} N, raw C2={f_c2:.1} N, welded C2={f_c2_welded_mag:.4} N) | drift total={total_drift_cm:.2} cm, steady={steady_drift_cm:.3} cm | C1={:.2}L C2={:.2}L",
        tel.volumes[0].volume_liters, tel.volumes[1].volume_liters
    );
    assert!(
        f_solver_mag < 0.1,
        "Total net pressure force applied by solver must be ~0 N, got {f_solver_mag:.4} N"
    );
    assert!(
        f_c2_welded_mag < 0.1,
        "Chamber 2 must be topologically watertight, got {f_c2_welded_mag:.4} N"
    );
    assert!(
        total_drift_cm < 2.5,
        "Free-floating knee should not rocket away, total drift={total_drift_cm:.2} cm"
    );
    assert!(
        steady_drift_cm < 0.1,
        "Settled knee should have zero steady drift, got {steady_drift_cm:.3} cm"
    );
    assert!(
        tel.volumes[0].volume_liters > 10.0,
        "Chamber 1 volume should be positive"
    );
    assert!(
        tel.volumes[1].volume_liters > 1.0,
        "Chamber 2 volume should be positive, got {:.2}L",
        tel.volumes[1].volume_liters
    );
}

/// Regression test for `samples/tube.json` (Denim 12 oz cylinder, R=6.56 cm, 20-30 kPa):
/// Exact Barlow hoop tension is P*R = 13.1 N/cm at 20 kPa (19.7 N/cm at 30 kPa).
/// Verifies that increasing mesh resolution does NOT cause spurious cloth-tear inflation
/// and that seams (75 N/cm) always have a lower safety factor than cloth (125 N/cm).
#[test]
fn verify_tube_json_resolution_independent_safety_factors() {
    let raw = std::fs::read_to_string("samples/tube.json").expect("read samples/tube.json");
    let base: InflatableProject = serde_json::from_str(&raw).expect("parse samples/tube.json");

    for &res in &[2.5_f64, 1.5, 1.0] {
        let mut proj = base.clone();
        proj.sim_settings.mesh_resolution_cm = res;
        let mut solver = InflatableSolver::new(&proj);
        for _ in 0..100 {
            solver.step(1.0 / 60.0, 18, 2);
        }
        let tel = solver.get_telemetry();
        let mut vtens = solver.vert_tension_n_per_cm.clone();
        vtens.sort_by(|a, b| a.total_cmp(b));
        let c_p50 = vtens[vtens.len() / 2];

        let mut vstr = solver.vert_strain.clone();
        let mut worst_v = 0usize;
        for (vi, &s) in vstr.iter().enumerate() {
            if s > vstr[worst_v] {
                worst_v = vi;
            }
        }
        vstr.sort_by(|a, b| a.total_cmp(b));
        let s_p50 = vstr[vstr.len() / 2];
        let s_p95 = vstr[(vstr.len() * 95) / 100];
        let wp = &solver.mesh.piece_ranges[solver.mesh.vert_piece_idx[worst_v]].piece_name;
        let wu = solver.mesh.rest_uv[worst_v * 2] * 100.0;
        let wv = solver.mesh.rest_uv[worst_v * 2 + 1] * 100.0;

        println!(
            "[tube.json res={res:.1}cm] tris={} | strain p50={s_p50:.1}% p95={s_p95:.1}% max={:.1}% (worst on {wp} uv=({wu:.1},{wv:.1})) | cloth p50={c_p50:.1} max={:.1} N/cm (SF={:.2}x) | seam max={:.1} N/cm (SF={:.2}x) | {}",
            solver.mesh.num_triangles,
            tel.max_cloth_strain_pct,
            tel.max_cloth_tension_n_per_cm,
            tel.cloth_safety_factor,
            tel.max_seam_tension_n_per_cm,
            tel.seam_safety_factor,
            tel.failure_mode
        );
        assert!(
            !tel.will_break,
            "20 kPa denim tube at res={res}cm must not report break (SF={:.2}x)",
            tel.overall_safety_factor
        );
        assert!(
            (c_p50 - 13.1).abs() < 4.5,
            "Median hoop tension should match Barlow 13.1 N/cm at res={res}cm, got {c_p50:.1} N/cm"
        );
        assert!(
            tel.seam_safety_factor < tel.cloth_safety_factor,
            "Seams (75 N/cm) must break before cloth (125 N/cm) at res={res}cm: seam SF={:.2}x vs cloth SF={:.2}x",
            tel.seam_safety_factor,
            tel.cloth_safety_factor
        );
    }
}

/// Regression test: Stabilize Base must keep anchoring the base even when Weighted Press Plate
/// is enabled (and Floor Plane is off), holding the actuator against the downward plate load.
#[test]
fn verify_stabilized_base_holds_with_weighted_press_plate() {
    let raw = std::fs::read_to_string("samples/tube.json").expect("read samples/tube.json");
    let mut proj: InflatableProject = serde_json::from_str(&raw).expect("parse samples/tube.json");
    proj.sim_settings.mesh_resolution_cm = 2.5;
    proj.sim_settings.stabilize_base = true;
    proj.sim_settings.floor_enabled = false;
    proj.sim_settings.press_plate_enabled = true;
    proj.sim_settings.press_plate_load_n = 80.0;
    proj.sim_settings.contact_enabled = false;

    let mut solver = InflatableSolver::new(&proj);
    assert!(
        !solver.mesh.base_stabilize_vertices.is_empty(),
        "tube.json should auto-detect lowest base vertices when stabilize_base=true"
    );

    for _ in 0..140 {
        solver.step(1.0 / 60.0, 18, 2);
    }

    let mut max_base_drop_cm = 0.0_f64;
    for &vi in &solver.mesh.base_stabilize_vertices {
        let dy =
            (solver.base_target_positions[vi * 3 + 1] - solver.positions[vi * 3 + 1]).abs() * 100.0;
        max_base_drop_cm = max_base_drop_cm.max(dy);
    }
    println!(
        "[Base + Press Plate] base_verts={} | max_base_drift={max_base_drop_cm:.3}cm | plate_y={:.2}cm | F_plate={:.1}N",
        solver.mesh.base_stabilize_vertices.len(),
        solver.press_plate_y * 100.0,
        solver.last_plate_force_n
    );
    assert!(
        max_base_drop_cm < 0.8,
        "Stabilized base must hold under 80 N press plate without floor, drifted {max_base_drop_cm:.2} cm"
    );
    assert!(
        (solver.last_plate_force_n - 80.0).abs() < 12.0,
        "Press plate should balance ~80 N against the stabilized tube, got {:.1} N",
        solver.last_plate_force_n
    );
}

/// Verification test for Mounted Weights:
/// - JSON roundtrip of MountedWeight
/// - Exact downward force sum = mass_kg * 9.81 N
/// - Monotonic tip deflection (lift_cm) under 0 kg -> 3 kg -> 12 kg live updates and elastic recovery.
#[test]
fn verify_mounted_weight_force_and_arm_deflection() {
    let mut proj = create_reference_actuator_preset();
    proj.chambers[0].pressure_kpa = 25.0;
    proj.chambers[1].pressure_kpa = 35.0;
    proj.sim_settings.contact_enabled = false;
    proj.sim_settings.stabilize_base = true;
    proj.sim_settings.gravity_enabled = false;

    let top_cap = proj
        .pieces
        .iter()
        .find(|p| p.name.to_lowercase().contains("top cap"))
        .expect("top cap")
        .clone();
    let b = get_piece_bounds(&top_cap);
    proj.weights.push(MountedWeight {
        id: "w_tip".into(),
        name: "Tip Payload".into(),
        piece_id: top_cap.id.clone(),
        x: (b.min_x + b.max_x) * 0.5,
        y: (b.min_y + b.max_y) * 0.5,
        radius_cm: 4.0,
        mass_kg: 0.0,
        enabled: true,
    });

    // JSON round-trip check
    let json = serde_json::to_string(&proj).expect("serialize project with weight");
    let parsed: InflatableProject =
        serde_json::from_str(&json).expect("deserialize project with weight");
    assert_eq!(parsed.weights.len(), 1);
    assert_eq!(parsed.weights[0].id, "w_tip");

    let mut solver = InflatableSolver::new(&proj);
    // 1. Settle unloaded (0 kg)
    for _ in 0..120 {
        solver.step(1.0 / 60.0, 18, 2);
    }
    let y_0kg = solver.get_telemetry().weights[0].lift_cm;

    // 2. Apply 3 kg (29.43 N) live -> verify exact weight binding normalization & downward deflection
    proj.weights[0].mass_kg = 3.0;
    solver.update_live_parameters(&proj);
    let w_sum: f64 = solver.bound_weights[0]
        .bindings
        .iter()
        .map(|&(_, w)| w)
        .sum();
    assert!(
        (w_sum - 1.0).abs() < 1e-9,
        "Mounted weight distribution must sum to 1.0, got {w_sum}"
    );
    for _ in 0..120 {
        solver.step(1.0 / 60.0, 18, 2);
    }
    let tel_3kg = solver.get_telemetry();
    let y_3kg = tel_3kg.weights[0].lift_cm;
    assert!((tel_3kg.weights[0].force_n - 3.0 * 9.81).abs() < 1e-6);

    // 3. Apply 12 kg (117.72 N) live -> deflects further downward
    proj.weights[0].mass_kg = 12.0;
    solver.update_live_parameters(&proj);
    for _ in 0..120 {
        solver.step(1.0 / 60.0, 18, 2);
    }
    let y_12kg = solver.get_telemetry().weights[0].lift_cm;

    // 4. Unload back to 0 kg -> arm lifts back up
    proj.weights[0].mass_kg = 0.0;
    solver.update_live_parameters(&proj);
    for _ in 0..120 {
        solver.step(1.0 / 60.0, 18, 2);
    }
    let y_rec = solver.get_telemetry().weights[0].lift_cm;

    println!(
        "[Mounted Weight] bindings={} | ΔY(0kg)={y_0kg:+.2}cm -> ΔY(3kg)={y_3kg:+.2}cm -> ΔY(12kg)={y_12kg:+.2}cm -> ΔY(unload)={y_rec:+.2}cm",
        solver.bound_weights[0].bindings.len()
    );
    assert!(
        y_3kg < y_0kg - 0.15,
        "3 kg payload should pull arm down: {y_3kg:.2} vs {y_0kg:.2}"
    );
    assert!(
        y_12kg < y_3kg - 0.5,
        "12 kg payload should pull arm further down: {y_12kg:.2} vs {y_3kg:.2}"
    );
    assert!(
        y_rec > y_12kg + 0.8,
        "Unloading payload should let arm lift back up: {y_rec:.2} vs {y_12kg:.2}"
    );
    assert!(
        (y_rec - y_0kg).abs() < 0.25,
        "Unloaded arm should recover elastically: {y_rec:.2} vs {y_0kg:.2}"
    );
}

/// GPU-vs-CPU parity test 1: Simple Inflatable Pillow + Floor + Press Plate + Mounted Weight.
/// Validates WGSL compute shader compilation, orthotropic woven XPBD, seam tension,
/// coupled rigid-body press plate, and mounted weight force/centroid reduction on `wgpu`.
#[test]
fn verify_gpu_vs_cpu_pillow_press_plate_and_weights() {
    use crate::sim::{GpuInflatableSolver, RenderVisualParams};

    let Some(ctx) = crate::tests::test_gpu() else {
        eprintln!("[GPU test] Skipping: no headless wgpu adapter available");
        return;
    };
    println!(
        "[GPU Pillow Parity] Adapter: {} ({}, hw={})",
        ctx.adapter_name, ctx.backend_name, ctx.is_hardware_gpu
    );
    // Validate 3D viewport render WGSL module as well
    let _vp_mod = ctx
        .device
        .create_shader_module(eframe::wgpu::ShaderModuleDescriptor {
            label: Some("validate_viewport_wgsl"),
            source: eframe::wgpu::ShaderSource::Wgsl(crate::ui::viewport3d::VIEWPORT_WGSL.into()),
        });

    let mut proj = create_simple_pillow_preset();
    proj.chambers[0].pressure_kpa = 25.0;
    proj.sim_settings.floor_enabled = true;
    proj.sim_settings.press_plate_enabled = true;
    proj.sim_settings.press_plate_load_n = 80.0;
    proj.sim_settings.contact_enabled = false;
    proj.sim_settings.mesh_resolution_cm = 2.5;

    let top_piece = proj.pieces[0].clone();
    let b = get_piece_bounds(&top_piece);
    proj.weights.push(MountedWeight {
        id: "w_center".into(),
        name: "Center Mass".into(),
        piece_id: top_piece.id.clone(),
        x: (b.min_x + b.max_x) * 0.5,
        y: (b.min_y + b.max_y) * 0.5,
        radius_cm: 3.0,
        mass_kg: 1.5,
        enabled: true,
    });

    let mut cpu = InflatableSolver::new(&proj);
    let mut gpu = GpuInflatableSolver::new(ctx, &proj);
    let vis = RenderVisualParams::default();

    for _ in 0..80 {
        cpu.step(1.0 / 60.0, 12, 2);
        gpu.step_sync(1.0 / 60.0, 12, 2, vis);
    }

    let t_cpu = cpu.get_telemetry();
    let t_gpu = gpu.get_telemetry();
    let gpu_pos = gpu.readback_positions();
    assert!(
        gpu_pos.iter().all(|v| v.is_finite()),
        "GPU positions must be finite"
    );

    let v_cpu = t_cpu.volumes[0].volume_liters;
    let v_gpu = t_gpu.volumes[0].volume_liters;
    let h_cpu = (t_cpu.press_plate_y - t_cpu.floor_y) * 100.0;
    let h_gpu = (t_gpu.press_plate_y - t_gpu.floor_y) * 100.0;
    let w_cpu = t_cpu.weights[0].lift_cm;
    let w_gpu = t_gpu.weights[0].lift_cm;

    println!(
        "[GPU vs CPU Pillow] Vol: GPU={v_gpu:.3}L vs CPU={v_cpu:.3}L | PlateH: GPU={h_gpu:.2}cm vs CPU={h_cpu:.2}cm | ClothT: GPU={:.2} vs CPU={:.2} N/cm | SeamT: GPU={:.2} vs CPU={:.2} N/cm | WeightΔY: GPU={w_gpu:+.2} vs CPU={w_cpu:+.2}cm | last_gpu_step={:.2}ms",
        t_gpu.max_cloth_tension_n_per_cm,
        t_cpu.max_cloth_tension_n_per_cm,
        t_gpu.max_seam_tension_n_per_cm,
        t_cpu.max_seam_tension_n_per_cm,
        t_gpu.last_step_ms,
    );

    assert!(v_gpu > 0.2, "GPU pillow must inflate, got {v_gpu:.3} L");
    assert!(
        (v_gpu - v_cpu).abs() / v_cpu.max(0.1) < 0.15,
        "GPU vs CPU volume mismatch: GPU={v_gpu:.3}L vs CPU={v_cpu:.3}L"
    );
    assert!(
        (h_gpu - h_cpu).abs() < 1.5,
        "GPU vs CPU press plate height mismatch: GPU={h_gpu:.2}cm vs CPU={h_cpu:.2}cm"
    );
    assert!(
        (t_gpu.max_cloth_tension_n_per_cm - t_cpu.max_cloth_tension_n_per_cm).abs()
            / t_cpu.max_cloth_tension_n_per_cm.max(1.0)
            < 0.25,
        "GPU vs CPU cloth tension mismatch: GPU={:.2} vs CPU={:.2}",
        t_gpu.max_cloth_tension_n_per_cm,
        t_cpu.max_cloth_tension_n_per_cm
    );
    assert!(
        (t_gpu.max_seam_tension_n_per_cm - t_cpu.max_seam_tension_n_per_cm).abs()
            / t_cpu.max_seam_tension_n_per_cm.max(1.0)
            < 0.25,
        "GPU vs CPU seam tension mismatch: GPU={:.2} vs CPU={:.2}",
        t_gpu.max_seam_tension_n_per_cm,
        t_cpu.max_seam_tension_n_per_cm
    );
    assert!(
        (w_gpu - w_cpu).abs() < 1.2,
        "GPU vs CPU mounted weight centroid mismatch: GPU={w_gpu:+.2}cm vs CPU={w_cpu:+.2}cm"
    );
}

/// GPU-vs-CPU parity test 2: Knee Actuator (T1) two-stage actuation (`P2=0` pinch contact -> `P2=45` bend).
/// Exercises multi-chamber inflation, GPU 16,384-bucket spatial-hash cloth & inter-chamber contacts,
/// live pressure updates, and bend angle telemetry.
#[test]
fn verify_gpu_vs_cpu_knee_actuator_contacts_and_bend() {
    use crate::sim::{GpuInflatableSolver, RenderVisualParams};

    let Some(ctx) = crate::tests::test_gpu() else {
        eprintln!("[GPU test] Skipping: no headless wgpu adapter available");
        return;
    };
    let mut proj = create_knee_actuator_preset();
    proj.chambers[0].pressure_kpa = 20.0;
    proj.chambers[1].pressure_kpa = 0.0;
    proj.sim_settings.contact_enabled = true;
    proj.sim_settings.mesh_resolution_cm = 3.5;

    let mut cpu = InflatableSolver::new(&proj);
    let mut gpu = GpuInflatableSolver::new(ctx, &proj);
    let vis = RenderVisualParams::default();

    // Stage 1: P1=20 kPa, P2=0 kPa -> heavy inter-chamber wall contact holds C2 pinched
    for _ in 0..45 {
        cpu.step(1.0 / 60.0, 12, 2);
        gpu.step_sync(1.0 / 60.0, 12, 2, vis);
    }
    let t_cpu_0 = cpu.get_telemetry();
    let t_gpu_0 = gpu.get_telemetry();

    // Stage 2: Pressurize C2 to 45 kPa -> knee bends cleanly on both CPU and GPU
    proj.chambers[1].pressure_kpa = 45.0;
    cpu.update_live_parameters(&proj);
    gpu.update_live_parameters(&proj);
    for _ in 0..45 {
        cpu.step(1.0 / 60.0, 12, 2);
        gpu.step_sync(1.0 / 60.0, 12, 2, vis);
    }
    let t_cpu_1 = cpu.get_telemetry();
    let t_gpu_1 = gpu.get_telemetry();
    let gpu_pos = gpu.readback_positions();
    assert!(
        gpu_pos.iter().all(|v| v.is_finite()),
        "GPU knee positions must be finite"
    );

    println!(
        "[GPU vs CPU Knee] tris={} bends={} stitches={} | P2=0: Bend GPU={:.1}°/CPU={:.1}° V0={:.1}/{:.1}L V1={:.2}/{:.2}L Contacts={}/{} Bt={}/{} | P2=45: Bend GPU={:.1}°/CPU={:.1}° V1={:.2}/{:.2}L Bt={}/{} Isect={}/{} | last_gpu_step={:.2}ms",
        t_gpu_1.triangle_count,
        cpu.mesh.bending_pairs.len(),
        cpu.mesh.seam_stitches.len(),
        t_gpu_0.bend_angle_deg,
        t_cpu_0.bend_angle_deg,
        t_gpu_0.volumes[0].volume_liters,
        t_cpu_0.volumes[0].volume_liters,
        t_gpu_0.volumes[1].volume_liters,
        t_cpu_0.volumes[1].volume_liters,
        t_gpu_0.contact_count,
        t_cpu_0.contact_count,
        t_gpu_0.backtrack_count,
        t_cpu_0.backtrack_count,
        t_gpu_1.bend_angle_deg,
        t_cpu_1.bend_angle_deg,
        t_gpu_1.volumes[1].volume_liters,
        t_cpu_1.volumes[1].volume_liters,
        t_gpu_1.backtrack_count,
        t_cpu_1.backtrack_count,
        t_gpu_1.intersection_count,
        t_cpu_1.intersection_count,
        t_gpu_1.last_step_ms,
    );

    assert!(
        t_gpu_0.contact_count > 10,
        "GPU must detect active pocket contacts at P2=0, got {}",
        t_gpu_0.contact_count
    );
    assert!(
        (t_gpu_0.volumes[0].volume_liters - t_cpu_0.volumes[0].volume_liters).abs()
            / t_cpu_0.volumes[0].volume_liters.max(1.0)
            < 0.12,
        "GPU vs CPU C1 volume mismatch at P2=0"
    );
    // The P2=0 baseline is still settling at frame 45 (±1.5°); final bend parity is checked below.
    assert!(
        t_gpu_1.bend_angle_deg > t_gpu_0.bend_angle_deg + 7.0,
        "GPU knee must bend strongly when C2 is pressurized: {:.1}° -> {:.1}°",
        t_gpu_0.bend_angle_deg,
        t_gpu_1.bend_angle_deg
    );
    assert!(
        (t_gpu_1.bend_angle_deg - t_cpu_1.bend_angle_deg).abs() < 6.0,
        "GPU vs CPU bend angle mismatch at P2=45: GPU={:.1}° vs CPU={:.1}°",
        t_gpu_1.bend_angle_deg,
        t_cpu_1.bend_angle_deg
    );
    assert!(
        (t_gpu_1.volumes[1].volume_liters - t_cpu_1.volumes[1].volume_liters).abs()
            / t_cpu_1.volumes[1].volume_liters.max(0.5)
            < 0.18,
        "GPU vs CPU C2 volume mismatch at P2=45: GPU={:.2}L vs CPU={:.2}L",
        t_gpu_1.volumes[1].volume_liters,
        t_cpu_1.volumes[1].volume_liters
    );
}

fn count_non_adjacent_tri_intersections(mesh: &crate::sim::mesher::SimMesh, pos: &[f64]) -> usize {
    let tris = &mesh.triangles;
    let weld = &mesh.weld_group;
    let nt = mesh.num_triangles;
    let mut aabbs = vec![[0.0f64; 6]; nt];
    for t in 0..nt {
        let (a, b, c) = (tris[t * 3] * 3, tris[t * 3 + 1] * 3, tris[t * 3 + 2] * 3);
        aabbs[t] = [
            pos[a].min(pos[b]).min(pos[c]),
            pos[a].max(pos[b]).max(pos[c]),
            pos[a + 1].min(pos[b + 1]).min(pos[c + 1]),
            pos[a + 1].max(pos[b + 1]).max(pos[c + 1]),
            pos[a + 2].min(pos[b + 2]).min(pos[c + 2]),
            pos[a + 2].max(pos[b + 2]).max(pos[c + 2]),
        ];
    }
    let seg_tri = |p0: [f64; 3], p1: [f64; 3], a: [f64; 3], b: [f64; 3], c: [f64; 3]| -> bool {
        let d = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
        let e1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let e2 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        let h = [
            d[1] * e2[2] - d[2] * e2[1],
            d[2] * e2[0] - d[0] * e2[2],
            d[0] * e2[1] - d[1] * e2[0],
        ];
        let det = e1[0] * h[0] + e1[1] * h[1] + e1[2] * h[2];
        if det.abs() < 1e-12 {
            return false;
        }
        let f = 1.0 / det;
        let sv = [p0[0] - a[0], p0[1] - a[1], p0[2] - a[2]];
        let u = f * (sv[0] * h[0] + sv[1] * h[1] + sv[2] * h[2]);
        if !(1e-4..=1.0 - 1e-4).contains(&u) {
            return false;
        }
        let q = [
            sv[1] * e1[2] - sv[2] * e1[1],
            sv[2] * e1[0] - sv[0] * e1[2],
            sv[0] * e1[1] - sv[1] * e1[0],
        ];
        let v = f * (d[0] * q[0] + d[1] * q[1] + d[2] * q[2]);
        if v < 1e-4 || u + v > 1.0 - 1e-4 {
            return false;
        }
        let t = f * (e2[0] * q[0] + e2[1] * q[1] + e2[2] * q[2]);
        t > 1e-4 && t < 1.0 - 1e-4
    };

    let mut pairs = 0usize;
    for i in 0..nt {
        let (gi0, gi1, gi2) = (
            weld[tris[i * 3]],
            weld[tris[i * 3 + 1]],
            weld[tris[i * 3 + 2]],
        );
        let ai = aabbs[i];
        for j in (i + 1)..nt {
            let aj = aabbs[j];
            if ai[1] < aj[0]
                || aj[1] < ai[0]
                || ai[3] < aj[2]
                || aj[3] < ai[2]
                || ai[5] < aj[4]
                || aj[5] < ai[4]
            {
                continue;
            }
            let (gj0, gj1, gj2) = (
                weld[tris[j * 3]],
                weld[tris[j * 3 + 1]],
                weld[tris[j * 3 + 2]],
            );
            if gi0 == gj0
                || gi0 == gj1
                || gi0 == gj2
                || gi1 == gj0
                || gi1 == gj1
                || gi1 == gj2
                || gi2 == gj0
                || gi2 == gj1
                || gi2 == gj2
            {
                continue;
            }
            let p = |vi: usize| [pos[vi * 3], pos[vi * 3 + 1], pos[vi * 3 + 2]];
            let a = [p(tris[i * 3]), p(tris[i * 3 + 1]), p(tris[i * 3 + 2])];
            let b = [p(tris[j * 3]), p(tris[j * 3 + 1]), p(tris[j * 3 + 2])];
            if seg_tri(a[0], a[1], b[0], b[1], b[2])
                || seg_tri(a[1], a[2], b[0], b[1], b[2])
                || seg_tri(a[2], a[0], b[0], b[1], b[2])
                || seg_tri(b[0], b[1], a[0], a[1], a[2])
                || seg_tri(b[1], b[2], a[0], a[1], a[2])
                || seg_tri(b[2], b[0], a[0], a[1], a[2])
            {
                pairs += 1;
            }
        }
    }
    pairs
}

#[test]
fn verify_bending_tube_single_chamber_no_self_folding_cpu() {
    let raw = std::fs::read_to_string("samples/bending_tube.json")
        .expect("read samples/bending_tube.json");
    let proj = parse_project_json(&raw).expect("parse samples/bending_tube.json");
    let mut solver = InflatableSolver::new(&proj);

    // Frustum auto-wrapping must place the top cap coaxially centered at (0, +H/2, 0) with zero seam gap
    let top_cap = &solver.mesh.piece_ranges[2];
    let mut cx = 0.0;
    let mut cz = 0.0;
    for i in top_cap.vert_start..top_cap.vert_end {
        cx += solver.positions[i * 3];
        cz += solver.positions[i * 3 + 2];
    }
    let n_top = (top_cap.vert_end - top_cap.vert_start) as f64;
    cx /= n_top;
    cz /= n_top;
    assert!(
        cx.hypot(cz) < 0.01,
        "Frustum top cap should be centered coaxially, got ({cx:+.4}, {cz:+.4})"
    );
    assert_eq!(
        count_non_adjacent_tri_intersections(&solver.mesh, &solver.positions),
        0,
        "Initial mesh must be strictly intersection-free"
    );

    let mut max_isects = 0usize;
    let mut final_isects = 0usize;
    let mut max_overlap_l = 0.0_f64;
    for step in 1..=200 {
        solver.step(1.0 / 60.0, 18, 2);
        if step == 1
            || step == 10
            || step == 30
            || step == 60
            || step == 100
            || step == 150
            || step == 200
        {
            let isects = count_non_adjacent_tri_intersections(&solver.mesh, &solver.positions);
            let ov = solver.compute_chamber_overlap_liters();
            let tel = solver.get_telemetry();
            let wc = solver.weight_centroid_3d(&solver.bound_weights[0]);
            max_isects = max_isects.max(isects);
            final_isects = isects;
            max_overlap_l = max_overlap_l.max(ov);
            println!(
                "[CPU bending tube] step={:3} vol={:.3}L ov={:.4}L contacts={:4} isects={:4} wpos=({:+.3},{:+.3},{:+.3}) strain={:.1}% ({:.1}ms)",
                step,
                tel.volumes[0].volume_liters,
                ov,
                tel.contact_count,
                isects,
                wc[0],
                wc[1],
                wc[2],
                tel.max_cloth_strain_pct,
                tel.last_step_ms,
            );
        }
    }
    assert!(
        max_overlap_l < 0.02,
        "Single-chamber self-overlap must stay near zero, got max {max_overlap_l:.4} L"
    );
    assert!(
        max_isects <= 4,
        "Single-chamber bending tube must not self-fold (max={max_isects}, final={final_isects})"
    );
}

#[test]
fn verify_gpu_bending_tube_single_chamber_no_self_folding() {
    use crate::sim::{
        GpuInflatableSolver, RenderVisualParams, compute_chamber_overlap_liters_for_positions,
    };

    let Some(ctx) = crate::tests::test_gpu() else {
        eprintln!("[GPU test] Skipping: no headless wgpu adapter available");
        return;
    };
    println!(
        "[GPU Bending Tube] Adapter: {} ({}, hw={})",
        ctx.adapter_name, ctx.backend_name, ctx.is_hardware_gpu
    );

    let raw = std::fs::read_to_string("samples/bending_tube.json")
        .expect("read samples/bending_tube.json");
    let proj = parse_project_json(&raw).expect("parse samples/bending_tube.json");
    let mut gpu = GpuInflatableSolver::new(ctx, &proj);
    let vis = RenderVisualParams::default();

    let mut max_isects = 0usize;
    let mut max_overlap_l = 0.0_f64;
    for step in 1..=200 {
        gpu.step_sync(1.0 / 60.0, 18, 2, vis);
        if step == 1
            || step == 10
            || step == 30
            || step == 60
            || step == 100
            || step == 150
            || step == 200
        {
            let pos = gpu.readback_positions();
            assert!(
                pos.iter().all(|v| v.is_finite()),
                "GPU positions must stay finite at step {step}"
            );
            let isects = count_non_adjacent_tri_intersections(&gpu.mesh, &pos);
            let ov = compute_chamber_overlap_liters_for_positions(&gpu.mesh, &pos);
            let tel = gpu.get_telemetry();
            let wc = tel.weights[0].pos_m;
            max_isects = max_isects.max(isects);
            max_overlap_l = max_overlap_l.max(ov);
            println!(
                "[GPU bending tube] step={:3} vol={:.3}L ov={:.4}L contacts={:4} isects={:4} wpos=({:+.3},{:+.3},{:+.3}) strain={:.1}% ({:.2}ms)",
                step,
                tel.volumes[0].volume_liters,
                ov,
                tel.contact_count,
                isects,
                wc[0],
                wc[1],
                wc[2],
                tel.max_cloth_strain_pct,
                tel.last_step_ms,
            );
        }
    }
    assert!(
        max_overlap_l < 0.05,
        "GPU single-chamber self-overlap must stay near zero, got max {max_overlap_l:.4} L"
    );
    assert!(
        max_isects <= 4,
        "GPU single-chamber bending tube must not fold into itself, got max {max_isects} pairs"
    );
}

#[test]
fn verify_single_chamber_signed_winding_overlap_metric() {
    // Verify that `compute_chamber_overlap_liters` detects self-folding/inversion on a single chamber:
    // 1. Clean initial frustum has 0 self-overlap.
    // 2. With contact disabled, the 9 kg load drives the cone to fold/telescope inside itself,
    //    producing watertight regions with signed winding W >= 2 or W < 0 -> overlap > 0!
    let raw = std::fs::read_to_string("samples/bending_tube.json")
        .expect("read samples/bending_tube.json");
    let mut proj = parse_project_json(&raw).expect("parse samples/bending_tube.json");
    proj.sim_settings.contact_enabled = false;
    let mut solver_nocontact = InflatableSolver::new(&proj);
    let ov0 = solver_nocontact.compute_chamber_overlap_liters();
    assert!(
        ov0 < 1e-4,
        "Clean initial frustum must have 0 self-overlap, got {ov0:.5} L"
    );

    let mut max_ov_nocontact = 0.0_f64;
    for step in 1..=90 {
        solver_nocontact.step(1.0 / 60.0, 18, 2);
        if step % 15 == 0 {
            let ov = solver_nocontact.compute_chamber_overlap_liters();
            max_ov_nocontact = max_ov_nocontact.max(ov);
        }
    }
    println!(
        "[Single-chamber signed winding] contact=OFF max_self_overlap={max_ov_nocontact:.4} L"
    );
    assert!(
        max_ov_nocontact > 0.05,
        "Signed-winding overlap metric must detect single-chamber self-folding when contact is OFF, got {max_ov_nocontact:.4} L"
    );
}

#[test]
fn verify_knee_v2_clean_init_and_stability_cpu() {
    let raw = std::fs::read_to_string("samples/knee_v2.json").expect("read samples/knee_v2.json");
    let proj = parse_project_json(&raw).expect("parse samples/knee_v2.json");

    // 1. Mesh quality & intersection-free curved patch initialization
    let mut solver = InflatableSolver::new(&proj);
    let m = &solver.mesh;
    let init_isects = count_non_adjacent_tri_intersections(m, &solver.positions);
    let mut max_inv_dm = 0.0_f64;
    for t in 0..m.num_triangles {
        let idm = m.tri_inv_dm[t * 4]
            .abs()
            .max(m.tri_inv_dm[t * 4 + 1].abs())
            .max(m.tri_inv_dm[t * 4 + 2].abs())
            .max(m.tri_inv_dm[t * 4 + 3].abs());
        max_inv_dm = max_inv_dm.max(idm);
    }
    let mut pouch_seam_max_gap = 0.0_f64;
    for st in &m.seam_stitches {
        if st.seam_idx >= 7 {
            let (a, b) = (st.v_a * 3, st.v_b * 3);
            let d = ((solver.positions[b] - solver.positions[a]).powi(2)
                + (solver.positions[b + 1] - solver.positions[a + 1]).powi(2)
                + (solver.positions[b + 2] - solver.positions[a + 2]).powi(2))
            .sqrt();
            pouch_seam_max_gap = pouch_seam_max_gap.max(d);
        }
    }
    println!(
        "[CPU knee_v2 init] init_isects={init_isects} max_inv_dm={max_inv_dm:.1} pouch_gap={:.2}cm",
        pouch_seam_max_gap * 100.0
    );
    assert_eq!(
        init_isects, 0,
        "Curved patch wrapping must start with 0 intersections"
    );
    assert!(
        max_inv_dm < 400.0,
        "Internal-line corner snapping must eliminate micro-sliver triangles (max_inv_dm={max_inv_dm:.1})"
    );
    assert!(
        pouch_seam_max_gap < 0.02,
        "Curved pouch patch seams should start within 2 cm, got {:.2} cm",
        pouch_seam_max_gap * 100.0
    );

    // 2. Unmodified knee_v2.json (settle_before_contact=true, settle_steps=90) must stay calm and inflated
    for _ in 0..159 {
        solver.step(1.0 / 60.0, 18, 2);
    }
    let prev_pos = solver.positions.clone();
    solver.step(1.0 / 60.0, 18, 2);
    let tel_settle = solver.get_telemetry();
    let frame_rms_v_settle = (solver
        .positions
        .as_chunks::<3>()
        .0
        .iter()
        .zip(prev_pos.as_chunks::<3>().0.iter())
        .map(|(a, b)| (a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2))
        .sum::<f64>()
        / solver.mesh.num_vertices as f64)
        .sqrt()
        * 60.0;
    println!(
        "[CPU knee_v2 unmodified] V1={:.2}L V2={:.2}L contacts={} frame_rms_v={frame_rms_v_settle:.4}",
        tel_settle.volumes[0].volume_liters,
        tel_settle.volumes[1].volume_liters,
        tel_settle.contact_count,
    );
    assert!(tel_settle.volumes[0].volume_liters > 7.5 && tel_settle.volumes[1].volume_liters > 0.8);
    assert!(
        frame_rms_v_settle < 0.05,
        "Unmodified knee_v2 should not shake, frame_rms_v={frame_rms_v_settle:.4}"
    );
    assert!(
        tel_settle.contact_count < 1500,
        "Contacts must not blow up, got {}",
        tel_settle.contact_count
    );

    // 3. With contact active from step 1 AND mounted weight enabled: zero overlap, calm settling, clean P2 actuation
    let mut p_active = proj.clone();
    p_active.sim_settings.settle_before_contact = false;
    if let Some(w) = p_active.weights.first_mut() {
        w.enabled = true;
    }
    let mut s_act = InflatableSolver::new(&p_active);
    for _ in 0..149 {
        s_act.step(1.0 / 60.0, 18, 2);
    }
    let prev_pos1 = s_act.positions.clone();
    s_act.step(1.0 / 60.0, 18, 2);
    let tel1 = s_act.get_telemetry();
    let ov1 = s_act.compute_chamber_overlap_liters();
    let isects1 = count_non_adjacent_tri_intersections(&s_act.mesh, &s_act.positions);
    let rms_v1 = (s_act
        .positions
        .as_chunks::<3>()
        .0
        .iter()
        .zip(prev_pos1.as_chunks::<3>().0.iter())
        .map(|(a, b)| (a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2))
        .sum::<f64>()
        / s_act.mesh.num_vertices as f64)
        .sqrt()
        * 60.0;

    s_act.target_pressures_pa.insert(2, 60_000.0);
    for _ in 0..60 {
        s_act.step(1.0 / 60.0, 18, 2);
    }
    let tel2 = s_act.get_telemetry();
    let ov2 = s_act.compute_chamber_overlap_liters();
    let isects2 = count_non_adjacent_tri_intersections(&s_act.mesh, &s_act.positions);
    println!(
        "[CPU knee_v2 weighted+contact] P2=10: V1={:.2}L V2={:.2}L ov={ov1:.4}L isects={isects1} rms_v={rms_v1:.4} | P2=60: V1={:.2}L V2={:.2}L ov={ov2:.4}L isects={isects2}",
        tel1.volumes[0].volume_liters,
        tel1.volumes[1].volume_liters,
        tel2.volumes[0].volume_liters,
        tel2.volumes[1].volume_liters,
    );
    assert!(
        ov1 < 0.02 && ov2 < 0.02,
        "Chamber overlap must stay ~0 L (got {ov1:.4}L, {ov2:.4}L)"
    );
    assert!(
        isects1 < 40 && isects2 < 40,
        "Intersections must stay minimal (got {isects1}, {isects2})"
    );
    assert!(
        rms_v1 < 0.03,
        "Weighted knee_v2 must settle calmly, got rms_v={rms_v1:.4}"
    );
    assert!(
        tel2.volumes[1].volume_liters - tel1.volumes[1].volume_liters > 0.7,
        "Pressurizing C2 from 10->60 kPa must inflate pouch substantially ({:.2}L -> {:.2}L)",
        tel1.volumes[1].volume_liters,
        tel2.volumes[1].volume_liters,
    );
}

#[test]
fn verify_gpu_knee_v2_clean_init_and_actuation() {
    use crate::sim::{
        GpuInflatableSolver, RenderVisualParams, compute_chamber_overlap_liters_for_positions,
    };

    let Some(ctx) = crate::tests::test_gpu() else {
        eprintln!("[GPU test] Skipping: no headless wgpu adapter available");
        return;
    };
    let raw = std::fs::read_to_string("samples/knee_v2.json").expect("read samples/knee_v2.json");
    let mut proj = parse_project_json(&raw).expect("parse samples/knee_v2.json");
    proj.sim_settings.settle_before_contact = false;
    if let Some(w) = proj.weights.first_mut() {
        w.enabled = true;
    }

    let mut gpu = GpuInflatableSolver::new(ctx, &proj);
    let vis = RenderVisualParams::default();
    for _ in 0..150 {
        gpu.step_sync(1.0 / 60.0, 18, 2, vis);
    }
    let pos1 = gpu.readback_positions();
    assert!(
        pos1.iter().all(|v| v.is_finite()),
        "GPU knee_v2 positions must stay finite"
    );
    let tel1 = gpu.get_telemetry();
    let ov1 = compute_chamber_overlap_liters_for_positions(&gpu.mesh, &pos1);
    let isects1 = count_non_adjacent_tri_intersections(&gpu.mesh, &pos1);

    gpu.target_pressures_pa.insert(2, 60_000.0);
    for _ in 0..60 {
        gpu.step_sync(1.0 / 60.0, 18, 2, vis);
    }
    let pos2 = gpu.readback_positions();
    assert!(
        pos2.iter().all(|v| v.is_finite()),
        "GPU knee_v2 actuated positions must stay finite"
    );
    let tel2 = gpu.get_telemetry();
    let ov2 = compute_chamber_overlap_liters_for_positions(&gpu.mesh, &pos2);
    let isects2 = count_non_adjacent_tri_intersections(&gpu.mesh, &pos2);
    println!(
        "[GPU knee_v2 weighted+contact] P2=10: V1={:.2}L V2={:.2}L ov={ov1:.4}L isects={isects1} contacts={} | P2=60: V1={:.2}L V2={:.2}L ov={ov2:.4}L isects={isects2} contacts={}",
        tel1.volumes[0].volume_liters,
        tel1.volumes[1].volume_liters,
        tel1.contact_count,
        tel2.volumes[0].volume_liters,
        tel2.volumes[1].volume_liters,
        tel2.contact_count,
    );
    assert!(
        ov1 < 0.02 && ov2 < 0.02,
        "GPU chamber overlap must stay ~0 L (got {ov1:.4}L, {ov2:.4}L)"
    );
    assert!(
        isects1 < 35 && isects2 < 35,
        "GPU intersections must stay minimal (got {isects1}, {isects2})"
    );
    assert!(
        tel2.volumes[1].volume_liters - tel1.volumes[1].volume_liters > 0.7,
        "GPU C2 10->60 kPa must inflate pouch substantially ({:.2}L -> {:.2}L)",
        tel1.volumes[1].volume_liters,
        tel2.volumes[1].volume_liters,
    );
}

#[test]
fn verify_horizontal_cantilever_bending_vs_fichter_theory() {
    let proj = create_horizontal_cantilever_tube_preset();
    // Verify bundled sample JSON parses cleanly without modifying tracked files on disk
    let sample_raw = std::fs::read_to_string("samples/horizontal_cantilever_tube.json")
        .expect("read samples/horizontal_cantilever_tube.json");
    let _sample_proj =
        parse_project_json(&sample_raw).expect("parse samples/horizontal_cantilever_tube.json");

    // Fichter (1966) / Comer & Levy (1963) pressurized Timoshenko beam theory
    let r = 0.0657_f64;
    let l = 52.35_f64 / 100.0;
    let p_pa = 20_000.0_f64;
    let e_a = proj.material.tensile_stiffness_n_per_mm * 1000.0; // warp = axial (N/m)
    let g_s = e_a * proj.material.bias_ratio(); // bias shear (N/m)
    let ei = std::f64::consts::PI * r.powi(3) * e_a;
    let ga_eff = std::f64::consts::PI * r * g_s + std::f64::consts::PI * p_pa * r * r;
    let theory_cm = |mass_kg: f64| -> f64 {
        let f = mass_kg * 9.81;
        (f * l.powi(3) / (3.0 * ei) + f * l / ga_eff) * 100.0
    };
    let d1_theory = theory_cm(1.0); // ~0.495 cm

    // Check Accurate (48x3) and Balanced (36x2) against theory + nonlinear collapse at 3.5 kg (> F_collapse=3.47kg)
    for (label, sub, it, max_ratio) in [
        ("Balanced(36x2)", 36, 2, 1.80),
        ("Accurate(48x3)", 48, 3, 1.35),
    ] {
        let mut p = proj.clone();
        p.sim_settings.contact_enabled = false;
        p.weights[0].mass_kg = 0.0;
        p.weights[0].enabled = false;
        let mut solver = InflatableSolver::new(&p);
        let tip_r = solver
            .mesh
            .piece_ranges
            .iter()
            .find(|r| r.piece_id == "cant_tip_cap")
            .unwrap()
            .clone();
        let tip_y = |s: &InflatableSolver| -> f64 {
            let n = (tip_r.vert_end - tip_r.vert_start) as f64;
            (tip_r.vert_start..tip_r.vert_end)
                .map(|i| s.positions[i * 3 + 1])
                .sum::<f64>()
                / n
        };
        for _ in 0..80 {
            solver.step(1.0 / 60.0, sub, it);
        }
        let y0 = tip_y(&solver);

        p.weights[0].mass_kg = 1.0;
        p.weights[0].enabled = true;
        solver.rebuild_bound_weights(&p.weights);
        for _ in 0..100 {
            solver.step(1.0 / 60.0, sub, it);
        }
        let d1_cm = (y0 - tip_y(&solver)) * 100.0;

        p.weights[0].mass_kg = 3.5;
        solver.rebuild_bound_weights(&p.weights);
        for _ in 0..100 {
            solver.step(1.0 / 60.0, sub, it);
        }
        let d35_cm = (y0 - tip_y(&solver)) * 100.0;

        let ratio = d1_cm / d1_theory;
        println!(
            "[Cantilever {label}] 1.0kg={d1_cm:.2}cm (theory={d1_theory:.3}cm, ratio={ratio:.2}x) | 3.5kg(collapse)={d35_cm:.2}cm (nl_jump={:.2}x)",
            d35_cm / (3.5 * d1_cm)
        );
        assert!(
            ratio >= 0.85 && ratio <= max_ratio,
            "{label} 1.0 kg tip deflection {d1_cm:.2}cm should approximate theory {d1_theory:.3}cm (ratio={ratio:.2}x <= {max_ratio}x)"
        );
        assert!(
            d35_cm > 3.5 * d1_cm * 1.4,
            "{label} 3.5 kg load (> F_collapse=3.47 kg) must exhibit nonlinear wrinkling/buckling jump ({d35_cm:.2}cm vs linear {:.2}cm)",
            3.5 * d1_cm
        );
    }
}

#[test]
fn verify_sealed_ideal_gas_law_and_solenoid_valves_cpu() {
    use crate::sim::ValveAction;
    use crate::sim::pneumatics::{P_ATM_PA, coupled_valve_hose_flow_kg_s};

    // 1. Unit check: compressible orifice + Darcy-Weisbach hose physics
    let p_res = P_ATM_PA + 200_000.0;
    let p_ch = P_ATM_PA + 20_000.0;
    let q_small_orif = coupled_valve_hose_flow_kg_s(p_res, p_ch, 0.001, 0.006, 0.5);
    let q_large_orif = coupled_valve_hose_flow_kg_s(p_res, p_ch, 0.004, 0.006, 0.5);
    let q_short_wide = coupled_valve_hose_flow_kg_s(p_res, p_ch, 0.003, 0.008, 0.2);
    let q_long_thin = coupled_valve_hose_flow_kg_s(p_res, p_ch, 0.003, 0.002, 5.0);
    println!(
        "[Pneumatics flow @ 200->20kPa] orif 1mm={:.3}g/s vs 4mm={:.3}g/s | hose 8mmx0.2m={:.3}g/s vs 2mmx5m={:.3}g/s",
        q_small_orif * 1e3,
        q_large_orif * 1e3,
        q_short_wide * 1e3,
        q_long_thin * 1e3
    );
    assert!(
        q_large_orif > q_small_orif * 4.0,
        "Larger orifice must flow substantially faster"
    );
    assert!(
        q_short_wide > q_long_thin * 2.5,
        "Long thin hose must create realistic Darcy-Weisbach restriction"
    );

    // 2. Closed-volume Ideal Gas Law under external compression (press plate on pillow)
    let mut pillow = create_simple_pillow_preset();
    pillow.sim_settings.press_plate_enabled = false;
    pillow.sim_settings.contact_enabled = false;
    pillow.chambers[0].pressure_kpa = 20.0;
    let mut solver = InflatableSolver::new(&pillow);
    for _ in 0..80 {
        solver.step(1.0 / 60.0, 24, 2);
    }
    solver.set_chamber_sealed(1, true);
    let tel_sealed = solver.get_telemetry();
    let v_open = tel_sealed.volumes[0].volume_liters;
    let p_open = tel_sealed.volumes[0].pressure_kpa;
    let pv_initial = (p_open * 1000.0 + P_ATM_PA) * (v_open * 1e-3);

    // Apply 180 N press plate on the sealed pillow -> volume compresses, Ideal Gas pressure MUST rise!
    pillow.sim_settings.press_plate_enabled = true;
    pillow.sim_settings.press_plate_load_n = 180.0;
    pillow.chambers[0].sealed = true;
    pillow.chambers[0].pressure_kpa = p_open;
    solver.update_live_parameters(&pillow);
    for _ in 0..100 {
        solver.step(1.0 / 60.0, 24, 2);
    }
    let tel_comp = solver.get_telemetry();
    let v_comp = tel_comp.volumes[0].volume_liters;
    let p_comp = tel_comp.volumes[0].pressure_kpa;
    let pv_comp = (p_comp * 1000.0 + P_ATM_PA) * (v_comp * 1e-3);
    let pv_rel_err = ((pv_comp - pv_initial) / pv_initial).abs();
    println!(
        "[Sealed Ideal Gas CPU] V: {v_open:.3}L -> {v_comp:.3}L | P: {p_open:.2}kPa -> {p_comp:.2}kPa | PV rel err={:.4}%",
        pv_rel_err * 100.0
    );
    assert!(
        v_comp < v_open - 0.06,
        "Press plate should compress sealed pillow ({v_open:.3} -> {v_comp:.3} L)"
    );
    assert!(
        p_comp > p_open + 1.5,
        "Ideal gas pressure must rise upon compression ({p_open:.2} -> {p_comp:.2} kPa)"
    );
    assert!(
        pv_rel_err < 0.005,
        "P_abs * V must be conserved to <0.5%, got {:.3}%",
        pv_rel_err * 100.0
    );

    // 3. Push-button solenoid inflation from 200 kPa reservoir & venting back to atmosphere
    let mut cant = create_horizontal_cantilever_tube_preset();
    cant.chambers[0].pressure_kpa = 0.0;
    cant.chambers[0].sealed = true;
    cant.chambers[0].valve_orifice_mm = 2.5;
    cant.chambers[0].hose_inner_diam_mm = 4.0;
    cant.chambers[0].hose_length_m = 1.0;
    cant.sim_settings.reservoir_pressure_kpa = 200.0;
    cant.weights[0].enabled = false;
    cant.sim_settings.contact_enabled = false;
    let mut s = InflatableSolver::new(&cant);
    for _ in 0..10 {
        s.step(1.0 / 60.0, 24, 2);
    }
    let p_start = s.get_telemetry().volumes[0].pressure_kpa;
    s.set_chamber_valve(1, ValveAction::Inflate);
    for _ in 0..90 {
        // Hold inflate button for 1.5 s
        s.step(1.0 / 60.0, 24, 2);
    }
    let tel_inf = s.get_telemetry();
    let p_inflated = tel_inf.volumes[0].pressure_kpa;
    s.set_chamber_valve(1, ValveAction::Closed);
    for _ in 0..30 {
        // Release button -> chamber stays sealed & holds pressure!
        s.step(1.0 / 60.0, 24, 2);
    }
    let p_held = s.get_telemetry().volumes[0].pressure_kpa;
    s.set_chamber_valve(1, ValveAction::Vent);
    for _ in 0..90 {
        // Hold vent button for 1.5 s
        s.step(1.0 / 60.0, 24, 2);
    }
    let p_vented = s.get_telemetry().volumes[0].pressure_kpa;
    println!(
        "[Solenoid Valves CPU] start={p_start:.1}kPa -> inflate(1.5s)={p_inflated:.1}kPa -> hold(0.5s)={p_held:.1}kPa -> vent(1.5s)={p_vented:.1}kPa"
    );
    assert!(
        p_inflated > 15.0 && p_inflated < 180.0,
        "1.5s inflate should pressurize realistically, got {p_inflated:.1}kPa"
    );
    assert!(
        (p_held - p_inflated).abs() < 3.0,
        "Releasing valve must seal & hold pressure ({p_inflated:.1} vs {p_held:.1}kPa)"
    );
    assert!(
        p_vented < p_held - 6.0,
        "1.5s vent must drop pressure significantly ({p_held:.1} -> {p_vented:.1}kPa)"
    );
}

#[test]
fn verify_gpu_cantilever_sealed_ideal_gas_and_valves() {
    use crate::sim::{GpuInflatableSolver, RenderVisualParams, ValveAction};

    let Some(ctx) = crate::tests::test_gpu() else {
        eprintln!("[GPU test] Skipping: no headless wgpu adapter available");
        return;
    };
    let mut cant = create_horizontal_cantilever_tube_preset();
    cant.chambers[0].pressure_kpa = 0.0;
    cant.chambers[0].sealed = true;
    cant.chambers[0].valve_orifice_mm = 2.5;
    cant.chambers[0].hose_inner_diam_mm = 4.0;
    cant.chambers[0].hose_length_m = 1.0;
    cant.sim_settings.reservoir_pressure_kpa = 200.0;
    cant.weights[0].enabled = false;
    cant.sim_settings.contact_enabled = false;

    let mut gpu = GpuInflatableSolver::new(ctx, &cant);
    let vis = RenderVisualParams::default();
    for _ in 0..10 {
        gpu.step_sync(1.0 / 60.0, 36, 2, vis);
    }
    gpu.set_chamber_valve(1, ValveAction::Inflate);
    for _ in 0..75 {
        gpu.step_sync(1.0 / 60.0, 36, 2, vis);
    }
    let p_inf = gpu.get_telemetry().volumes[0].pressure_kpa;
    gpu.set_chamber_valve(1, ValveAction::Closed);
    for _ in 0..30 {
        gpu.step_sync(1.0 / 60.0, 36, 2, vis);
    }
    let p_hold = gpu.get_telemetry().volumes[0].pressure_kpa;
    gpu.set_chamber_valve(1, ValveAction::Vent);
    for _ in 0..75 {
        gpu.step_sync(1.0 / 60.0, 36, 2, vis);
    }
    let p_vent = gpu.get_telemetry().volumes[0].pressure_kpa;
    println!(
        "[Solenoid Valves GPU] inflate(1.25s)={p_inf:.1}kPa -> hold(0.5s)={p_hold:.1}kPa -> vent(1.25s)={p_vent:.1}kPa"
    );
    assert!(
        p_inf > 12.0 && p_inf < 180.0,
        "GPU solenoid inflate should pressurize realistically, got {p_inf:.1}kPa"
    );
    assert!(
        (p_hold - p_inf).abs() < 3.5,
        "GPU release must hold sealed pressure ({p_inf:.1} vs {p_hold:.1}kPa)"
    );
    assert!(
        p_vent < p_hold - 5.0,
        "GPU 1.25s subsonic vent must drop pressure significantly ({p_hold:.1} -> {p_vent:.1}kPa)"
    );
}

#[test]
fn verify_2d_seam_allowance_geometry_and_plotter_export() {
    use crate::model::plotter::{export_project_to_dxf, export_project_to_svg};

    let mut proj = create_blank_project();
    proj.default_seam_allowance_cm = 1.5;
    proj.show_seam_allowance = true;

    let rect = create_rectangle_piece(
        Some("p_rect"),
        "Test Rect",
        30.0,
        20.0,
        10.0,
        10.0,
        Some(1),
        None,
    );
    proj.pieces.push(rect);

    // 1. Uniform 1.5 cm default seam allowance around a 30x20 cm rectangle -> 33x23 cm cut box (759 cm^2)
    let cut_uniform = compute_piece_cut_outline(&proj.pieces[0], &proj);
    let b_uniform = get_cut_outline_bounds(&cut_uniform);
    let area_uniform = get_cut_outline_area(&cut_uniform);
    assert!(cut_uniform.has_allowance);
    assert_eq!(cut_uniform.outer_cut.len(), 4);
    assert_eq!(cut_uniform.notches.len(), 4);
    assert!(
        (b_uniform.width - 33.0).abs() < 1e-6,
        "Expected 33.0 cm cut width, got {}",
        b_uniform.width
    );
    assert!(
        (b_uniform.height - 23.0).abs() < 1e-6,
        "Expected 23.0 cm cut height, got {}",
        b_uniform.height
    );
    assert!(
        (area_uniform - 759.0).abs() < 1e-4,
        "Expected 759.0 cm^2 cut area, got {area_uniform}"
    );

    // 2. Per-side custom override: Side 0 (bottom edge) = 0.0 cm (free fold edge), Sides 1..3 = 1.5 cm -> 33x21.5 cm
    proj.pieces[0].side_seam_allowance_cm.insert(0, 0.0);
    let cut_custom = compute_piece_cut_outline(&proj.pieces[0], &proj);
    let b_custom = get_cut_outline_bounds(&cut_custom);
    let area_custom = get_cut_outline_area(&cut_custom);
    assert!((b_custom.width - 33.0).abs() < 1e-6);
    assert!((b_custom.height - 21.5).abs() < 1e-6);
    assert!((area_custom - 33.0 * 21.5).abs() < 1e-4);

    // 3. Per-piece override (2.0 cm) with Sewn Edges Only when only Side 1 is sewn
    proj.pieces[0].seam_allowance_cm = Some(2.0);
    proj.seams.push(Seam {
        id: "s_test".into(),
        name: "Test Seam".into(),
        color: "#2563EB".into(),
        lock_length: false,
        members: vec![
            SeamMember {
                piece_id: "p_rect".into(),
                kind: SeamMemberKind::Boundary,
                side_index: Some(1),
                internal_line_id: None,
                reverse: false,
            },
            SeamMember {
                piece_id: "p_rect".into(),
                kind: SeamMemberKind::Boundary,
                side_index: Some(3),
                internal_line_id: None,
                reverse: true,
            },
        ],
        fold_hint: SeamFoldHint::Auto,
        construction: SeamConstruction::Auto,
        symmetry: crate::model::types::SeamSymmetryMode::Off,
    });
    set_piece_allowance_sewn_edges_only(&mut proj, 0);
    let cut_sewn = compute_piece_cut_outline(&proj.pieces[0], &proj);
    let b_sewn = get_cut_outline_bounds(&cut_sewn);
    assert!(
        (b_sewn.width - 34.0).abs() < 1e-6 && (b_sewn.height - 20.0).abs() < 1e-6,
        "Sewn edges (1 & 3) should add +2 cm each to width (34.0 cm) and 0 cm to unsewn top/bottom (20.0 cm), got {:.2}x{:.2}",
        b_sewn.width,
        b_sewn.height
    );

    // 4. Verify 1:1 SVG and AutoCAD R12 DXF plotter exports on Horizontal Cantilever Tube
    let cant = create_horizontal_cantilever_tube_preset();
    let svg = export_project_to_svg(&cant);
    let dxf = export_project_to_dxf(&cant);
    println!(
        "[2D Seam Allowance & Plotter Export] Rect cut: uniform={:.1}x{:.1}cm ({area_uniform:.0}cm²) -> sewn_only={:.1}x{:.1}cm | SVG={} bytes, DXF={} bytes",
        b_uniform.width,
        b_uniform.height,
        b_sewn.width,
        b_sewn.height,
        svg.len(),
        dxf.len()
    );
    assert!(svg.contains("<svg ") && svg.contains("mm\""));
    assert!(svg.contains("id=\"CUT_OUTER\"") && svg.contains("id=\"SEW_LINE\""));
    assert!(
        svg.contains("id=\"ALIGNMENT_NOTCHES\"")
            && svg.contains("100 mm (10.0 cm) 1:1 Scale Check")
    );
    assert!(svg.contains("Cantilever Tube"));

    assert!(dxf.contains("AC1009") && dxf.contains("$INSUNITS\n70\n4"));
    assert!(dxf.contains("CUT_OUTER") && dxf.contains("SEW_LINE") && dxf.contains("NOTCHES"));
    assert!(dxf.contains("Cantilever Tube") && dxf.ends_with("EOF\n"));
}

#[test]
fn verify_3d_starting_pose_editing_and_inference() {
    use crate::sim::{
        build_sim_mesh, euler_deg_to_plane_axes, infer_piece_init3d_hint, piece_init_centroid_cm,
        plane_axes_to_euler_deg, plane_center_cm, plane_origin_from_center_cm, rotate_init3d_hint,
        translate_init3d_hint,
    };
    use glam::DVec3;

    // 1. Plane Euler <-> axes roundtrip and in-place center preservation
    let euler_in = [35.0_f64, -22.5, 48.0];
    let (ax, ay) = euler_deg_to_plane_axes(euler_in);
    let euler_out = plane_axes_to_euler_deg(ax, ay);
    for k in 0..3 {
        assert!(
            (euler_in[k] - euler_out[k]).abs() < 1e-6,
            "Euler axis {k} roundtrip mismatch: in={} out={}",
            euler_in[k],
            euler_out[k]
        );
    }

    let rect = create_rectangle_piece(Some("p_pose"), "Panel", 20.0, 12.0, 0.0, 0.0, Some(1), None);
    let target_center = [5.0, 10.0, -3.0];
    let mut hint = Init3DHint::Plane {
        origin_cm: plane_origin_from_center_cm(&rect, target_center, ax, ay),
        axis_x: ax,
        axis_y: ay,
        flip_normal: false,
    };

    // Translate and verify center moves by exact delta
    translate_init3d_hint(&mut hint, [2.5, -4.0, 6.0]);
    let moved_center = match &hint {
        Init3DHint::Plane {
            origin_cm,
            axis_x,
            axis_y,
            ..
        } => plane_center_cm(&rect, *origin_cm, *axis_x, *axis_y),
        _ => unreachable!(),
    };
    assert!((moved_center[0] - 7.5).abs() < 1e-9);
    assert!((moved_center[1] - 6.0).abs() < 1e-9);
    assert!((moved_center[2] - 3.0).abs() < 1e-9);

    // Rotate in place around Y by 90° and verify piece 3D center stays fixed
    rotate_init3d_hint(&rect, &mut hint, DVec3::Y, std::f64::consts::FRAC_PI_2);
    let rot_center = match &hint {
        Init3DHint::Plane {
            origin_cm,
            axis_x,
            axis_y,
            ..
        } => plane_center_cm(&rect, *origin_cm, *axis_x, *axis_y),
        _ => unreachable!(),
    };
    for k in 0..3 {
        assert!(
            (rot_center[k] - moved_center[k]).abs() < 1e-9,
            "In-place rotation shifted center axis {k}: before={} after={}",
            moved_center[k],
            rot_center[k]
        );
    }

    // 2. Auto-pose inference reproduces exact starting positions and outward normal
    let raw = std::fs::read_to_string("samples/tube.json").expect("read samples/tube.json");
    let mut proj = parse_project_json(&raw).expect("parse samples/tube.json");
    proj.sim_settings.mesh_resolution_cm = 3.0;
    let mesh_auto = build_sim_mesh(&proj);

    let cap_idx = proj
        .pieces
        .iter()
        .position(|p| p.init3d.is_none() && p.vertices.len() > 4)
        .expect("unhinted circular cap in samples/tube.json");
    let c_before = piece_init_centroid_cm(&proj.pieces[cap_idx], &mesh_auto);
    let baked = infer_piece_init3d_hint(&proj.pieces[cap_idx], &proj, &mesh_auto);
    proj.pieces[cap_idx].init3d = Some(baked.clone());
    let mesh_baked = build_sim_mesh(&proj);
    let c_after = piece_init_centroid_cm(&proj.pieces[cap_idx], &mesh_baked);
    let err_cm = ((c_after[0] - c_before[0]).powi(2)
        + (c_after[1] - c_before[1]).powi(2)
        + (c_after[2] - c_before[2]).powi(2))
    .sqrt();
    assert!(
        err_cm < 0.05,
        "Baking Auto pose should preserve 3D centroid within 0.05 cm, got {err_cm:.4} cm"
    );

    // 3. Flipping normal on a Plane reverses triangle winding while preserving vertex positions
    let mut flipped_proj = proj.clone();
    if let Some(Init3DHint::Plane { flip_normal, .. }) = &mut flipped_proj.pieces[cap_idx].init3d {
        *flip_normal = !*flip_normal;
    }
    let mesh_flipped = build_sim_mesh(&flipped_proj);
    let range_a = &mesh_baked.piece_ranges[cap_idx];
    let range_b = &mesh_flipped.piece_ranges[cap_idx];
    assert_eq!(
        range_a.tri_end - range_a.tri_start,
        range_b.tri_end - range_b.tri_start
    );
    let tri_normal = |m: &crate::sim::SimMesh, t: usize| -> DVec3 {
        let i0 = m.triangles[t * 3] * 3;
        let i1 = m.triangles[t * 3 + 1] * 3;
        let i2 = m.triangles[t * 3 + 2] * 3;
        let p0 = DVec3::new(
            m.init_positions[i0],
            m.init_positions[i0 + 1],
            m.init_positions[i0 + 2],
        );
        let p1 = DVec3::new(
            m.init_positions[i1],
            m.init_positions[i1 + 1],
            m.init_positions[i1 + 2],
        );
        let p2 = DVec3::new(
            m.init_positions[i2],
            m.init_positions[i2 + 1],
            m.init_positions[i2 + 2],
        );
        (p1 - p0).cross(p2 - p0)
    };
    let n_a = tri_normal(&mesh_baked, range_a.tri_start);
    let n_b = tri_normal(&mesh_flipped, range_b.tri_start);
    assert!(
        n_a.dot(n_b) < 0.0,
        "flip_normal must reverse triangle winding normal: dot={}",
        n_a.dot(n_b)
    );
}

fn measure_crease_metrics(mesh: &crate::sim::mesher::SimMesh, pos: &[f64]) -> (f64, f64, usize) {
    use std::collections::HashMap;
    // Build interior edge -> (tri0, tri1) map within each piece
    let mut edge_tris: HashMap<(usize, usize), (usize, Option<usize>)> = HashMap::new();
    for t in 0..mesh.num_triangles {
        let i0 = mesh.triangles[t * 3];
        let i1 = mesh.triangles[t * 3 + 1];
        let i2 = mesh.triangles[t * 3 + 2];
        for (a, b) in [(i0, i1), (i1, i2), (i2, i0)] {
            let key = if a < b { (a, b) } else { (b, a) };
            edge_tris
                .entry(key)
                .and_modify(|e| {
                    if e.1.is_none() {
                        e.1 = Some(t);
                    }
                })
                .or_insert((t, None));
        }
    }
    let tri_unit_normal = |t: usize| -> Option<[f64; 3]> {
        let i0 = mesh.triangles[t * 3] * 3;
        let i1 = mesh.triangles[t * 3 + 1] * 3;
        let i2 = mesh.triangles[t * 3 + 2] * 3;
        let e1 = [
            pos[i1] - pos[i0],
            pos[i1 + 1] - pos[i0 + 1],
            pos[i1 + 2] - pos[i0 + 2],
        ];
        let e2 = [
            pos[i2] - pos[i0],
            pos[i2 + 1] - pos[i0 + 1],
            pos[i2 + 2] - pos[i0 + 2],
        ];
        let nx = e1[1] * e2[2] - e1[2] * e2[1];
        let ny = e1[2] * e2[0] - e1[0] * e2[2];
        let nz = e1[0] * e2[1] - e1[1] * e2[0];
        let len = (nx * nx + ny * ny + nz * nz).sqrt();
        if len < 1e-12 || !len.is_finite() {
            None
        } else {
            Some([nx / len, ny / len, nz / len])
        }
    };
    let mut total_interior = 0usize;
    let mut sharp_90 = 0usize;
    let mut inverted_135 = 0usize;
    for &(t0, t1_opt) in edge_tris.values() {
        let Some(t1) = t1_opt else { continue };
        if mesh.tri_piece_idx[t0] != mesh.tri_piece_idx[t1] {
            continue;
        }
        total_interior += 1;
        let (Some(n0), Some(n1)) = (tri_unit_normal(t0), tri_unit_normal(t1)) else {
            sharp_90 += 1;
            inverted_135 += 1;
            continue;
        };
        let dot = n0[0] * n1[0] + n0[1] * n1[1] + n0[2] * n1[2];
        if dot < 0.0 {
            sharp_90 += 1;
        }
        if dot < -0.707 {
            inverted_135 += 1;
        }
    }
    let denom = total_interior.max(1) as f64;
    (
        100.0 * (sharp_90 as f64) / denom,
        100.0 * (inverted_135 as f64) / denom,
        sharp_90,
    )
}

fn make_tube_benchmark_projects() -> Vec<(&'static str, InflatableProject, f64)> {
    let presets = fabric_presets();
    let denim = presets[0].clone();
    let ripstop = presets[1].clone();
    let silnylon = presets[4].clone();
    let mut out = Vec::new();

    let base_proj = |name: &str, mat: FabricMaterial, p_kpa: f64, res_cm: f64| InflatableProject {
        version: 1,
        name: name.into(),
        description: None,
        material: mat,
        chambers: vec![Chamber::new(1, "Chamber 1", p_kpa, "#2563EB")],
        pieces: Vec::new(),
        seams: Vec::new(),
        weights: Vec::new(),
        sim_settings: SimSettings {
            contact_enabled: true,
            settle_before_contact: false,
            settle_steps: 90,
            floor_enabled: false,
            press_plate_enabled: false,
            press_plate_load_n: 50.0,
            mesh_resolution_cm: res_cm,
            gravity_enabled: false,
            stabilize_base: true,
            reservoir_pressure_kpa: 200.0,
            true_time_dynamics: false,
            ..SimSettings::default()
        },
        snap_to_grid: false,
        grid_size_cm: 1.0,
        global_lock_seam_lengths: false,
        default_seam_allowance_cm: 1.5,
        show_seam_allowance: true,
    };

    // 1. samples/tube.json at high pressure with ultralight Silnylon 30D (fine 1.5 cm mesh, 50 kPa)
    {
        let raw = std::fs::read_to_string("samples/tube.json").expect("read samples/tube.json");
        let mut p = parse_project_json(&raw).expect("parse tube.json");
        p.material = silnylon.clone();
        p.chambers[0].pressure_kpa = 50.0;
        p.sim_settings.mesh_resolution_cm = 1.5;
        let ideal_l = std::f64::consts::PI * (6.571_f64).powi(2) * 52.353 / 1000.0;
        out.push(("1_silnylon_50kpa_fine", p, ideal_l));
    }

    // 2. Horizontal self-closing tube (dy > dx: width=52 cm length, height=40 cm circumference!)
    {
        let mut p = base_proj("Horizontal Unhinted Tube", denim.clone(), 20.0, 2.5);
        let len = 52.0;
        let circ = 40.0;
        let r = circ / (2.0 * std::f64::consts::PI);
        p.pieces.push(create_rectangle_piece(
            Some("body"),
            "Body",
            len,
            circ,
            0.0,
            0.0,
            Some(1),
            None,
        ));
        p.pieces.push(create_circle_piece(
            Some("cap_l"),
            "Left Cap",
            r,
            24,
            -15.0,
            20.0,
            Some(1),
            None,
        ));
        p.pieces.push(create_circle_piece(
            Some("cap_r"),
            "Right Cap",
            r,
            24,
            67.0,
            20.0,
            Some(1),
            None,
        ));
        // Side 0 (bottom y=0, x: 0->len) sewn to Side 2 (top y=circ, x: len->0)
        p.seams.push(Seam {
            id: "s_wrap".into(),
            name: "Long Seam".into(),
            members: vec![
                SeamMember {
                    piece_id: "body".into(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(0),
                    internal_line_id: None,
                    reverse: false,
                },
                SeamMember {
                    piece_id: "body".into(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(2),
                    internal_line_id: None,
                    reverse: true,
                },
            ],
            lock_length: false,
            color: "#D9532F".into(),
            fold_hint: SeamFoldHint::Auto,
            construction: SeamConstruction::Auto,
            symmetry: crate::model::types::SeamSymmetryMode::Off,
        });
        p.seams.push(Seam {
            id: "s_cap_l".into(),
            name: "Left Cap".into(),
            members: vec![
                SeamMember {
                    piece_id: "body".into(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(3),
                    internal_line_id: None,
                    reverse: false,
                },
                SeamMember {
                    piece_id: "cap_l".into(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(0),
                    internal_line_id: None,
                    reverse: true,
                },
            ],
            lock_length: true,
            color: "#2563EB".into(),
            fold_hint: SeamFoldHint::Auto,
            construction: SeamConstruction::Auto,
            symmetry: crate::model::types::SeamSymmetryMode::Off,
        });
        p.seams.push(Seam {
            id: "s_cap_r".into(),
            name: "Right Cap".into(),
            members: vec![
                SeamMember {
                    piece_id: "body".into(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(1),
                    internal_line_id: None,
                    reverse: false,
                },
                SeamMember {
                    piece_id: "cap_r".into(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(0),
                    internal_line_id: None,
                    reverse: true,
                },
            ],
            lock_length: true,
            color: "#0D9488".into(),
            fold_hint: SeamFoldHint::Auto,
            construction: SeamConstruction::Auto,
            symmetry: crate::model::types::SeamSymmetryMode::Off,
        });
        let ideal_l = std::f64::consts::PI * r * r * len / 1000.0;
        out.push(("2_horizontal_self_close", p, ideal_l));
    }

    // 3. Two-panel split tube (2 half-cylinders sewn along both vertical edges + 2 caps)
    {
        let mut p = base_proj("2-Panel Split Tube", ripstop.clone(), 20.0, 2.5);
        let half_c = 20.0;
        let height = 50.0;
        let r = (2.0 * half_c) / (2.0 * std::f64::consts::PI);
        p.pieces.push(create_rectangle_piece(
            Some("front"),
            "Front Half",
            half_c,
            height,
            0.0,
            0.0,
            Some(1),
            None,
        ));
        p.pieces.push(create_rectangle_piece(
            Some("back"),
            "Back Half",
            half_c,
            height,
            26.0,
            0.0,
            Some(1),
            None,
        ));
        let mut cap_b = create_circle_piece(
            Some("cap_b"),
            "Bottom Cap",
            r,
            24,
            13.0,
            -15.0,
            Some(1),
            None,
        );
        // Make opposite anchor so circle has 2 semicircular sides (side 0 and side 1)
        cap_b.vertices[12].is_anchor = true;
        let mut cap_t =
            create_circle_piece(Some("cap_t"), "Top Cap", r, 24, 13.0, 65.0, Some(1), None);
        cap_t.vertices[12].is_anchor = true;
        p.pieces.push(cap_b);
        p.pieces.push(cap_t);

        // Front right (1) <-> Back left (3)
        p.seams.push(Seam {
            id: "s_side1".into(),
            name: "Side Seam 1".into(),
            members: vec![
                SeamMember {
                    piece_id: "front".into(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(1),
                    internal_line_id: None,
                    reverse: false,
                },
                SeamMember {
                    piece_id: "back".into(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(3),
                    internal_line_id: None,
                    reverse: true,
                },
            ],
            lock_length: false,
            color: "#D9532F".into(),
            fold_hint: SeamFoldHint::Auto,
            construction: SeamConstruction::Auto,
            symmetry: crate::model::types::SeamSymmetryMode::Off,
        });
        // Back right (1) <-> Front left (3)
        p.seams.push(Seam {
            id: "s_side2".into(),
            name: "Side Seam 2".into(),
            members: vec![
                SeamMember {
                    piece_id: "back".into(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(1),
                    internal_line_id: None,
                    reverse: false,
                },
                SeamMember {
                    piece_id: "front".into(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(3),
                    internal_line_id: None,
                    reverse: true,
                },
            ],
            lock_length: false,
            color: "#EA580C".into(),
            fold_hint: SeamFoldHint::Auto,
            construction: SeamConstruction::Auto,
            symmetry: crate::model::types::SeamSymmetryMode::Off,
        });
        // Bottom cap halves
        p.seams.push(Seam {
            id: "s_bot_f".into(),
            name: "Bot Front".into(),
            members: vec![
                SeamMember {
                    piece_id: "front".into(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(0),
                    internal_line_id: None,
                    reverse: false,
                },
                SeamMember {
                    piece_id: "cap_b".into(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(0),
                    internal_line_id: None,
                    reverse: true,
                },
            ],
            lock_length: true,
            color: "#2563EB".into(),
            fold_hint: SeamFoldHint::Auto,
            construction: SeamConstruction::Auto,
            symmetry: crate::model::types::SeamSymmetryMode::Off,
        });
        p.seams.push(Seam {
            id: "s_bot_b".into(),
            name: "Bot Back".into(),
            members: vec![
                SeamMember {
                    piece_id: "back".into(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(0),
                    internal_line_id: None,
                    reverse: false,
                },
                SeamMember {
                    piece_id: "cap_b".into(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(1),
                    internal_line_id: None,
                    reverse: true,
                },
            ],
            lock_length: true,
            color: "#3B82F6".into(),
            fold_hint: SeamFoldHint::Auto,
            construction: SeamConstruction::Auto,
            symmetry: crate::model::types::SeamSymmetryMode::Off,
        });
        // Top cap halves
        p.seams.push(Seam {
            id: "s_top_f".into(),
            name: "Top Front".into(),
            members: vec![
                SeamMember {
                    piece_id: "front".into(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(2),
                    internal_line_id: None,
                    reverse: false,
                },
                SeamMember {
                    piece_id: "cap_t".into(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(0),
                    internal_line_id: None,
                    reverse: false,
                },
            ],
            lock_length: true,
            color: "#0D9488".into(),
            fold_hint: SeamFoldHint::Auto,
            construction: SeamConstruction::Auto,
            symmetry: crate::model::types::SeamSymmetryMode::Off,
        });
        p.seams.push(Seam {
            id: "s_top_b".into(),
            name: "Top Back".into(),
            members: vec![
                SeamMember {
                    piece_id: "back".into(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(2),
                    internal_line_id: None,
                    reverse: false,
                },
                SeamMember {
                    piece_id: "cap_t".into(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(1),
                    internal_line_id: None,
                    reverse: false,
                },
            ],
            lock_length: true,
            color: "#14B8A6".into(),
            fold_hint: SeamFoldHint::Auto,
            construction: SeamConstruction::Auto,
            symmetry: crate::model::types::SeamSymmetryMode::Off,
        });
        let ideal_l = std::f64::consts::PI * r * r * height / 1000.0;
        out.push(("3_two_panel_split_tube", p, ideal_l));
    }

    // 4. Four-panel box tube (4 flat walls sewn in a ring + 2 square caps)
    {
        let mut p = base_proj("4-Panel Box Tube", denim.clone(), 20.0, 2.5);
        let w = 12.0;
        let h = 48.0;
        for i in 0..4 {
            p.pieces.push(create_rectangle_piece(
                Some(&format!("w{i}")),
                &format!("Wall {i}"),
                w,
                h,
                (i as f64) * 16.0,
                0.0,
                Some(1),
                None,
            ));
        }
        p.pieces.push(create_rectangle_piece(
            Some("bot"),
            "Bottom Cap",
            w,
            w,
            0.0,
            -18.0,
            Some(1),
            None,
        ));
        p.pieces.push(create_rectangle_piece(
            Some("top"),
            "Top Cap",
            w,
            w,
            0.0,
            56.0,
            Some(1),
            None,
        ));
        for i in 0..4 {
            let nxt = (i + 1) % 4;
            p.seams.push(Seam {
                id: format!("sw_{i}"),
                name: format!("Wall Seam {i}"),
                members: vec![
                    SeamMember {
                        piece_id: format!("w{i}"),
                        kind: SeamMemberKind::Boundary,
                        side_index: Some(1),
                        internal_line_id: None,
                        reverse: false,
                    },
                    SeamMember {
                        piece_id: format!("w{nxt}"),
                        kind: SeamMemberKind::Boundary,
                        side_index: Some(3),
                        internal_line_id: None,
                        reverse: true,
                    },
                ],
                lock_length: false,
                color: "#D9532F".into(),
                fold_hint: SeamFoldHint::Auto,
                construction: SeamConstruction::Auto,
                symmetry: crate::model::types::SeamSymmetryMode::Off,
            });
            p.seams.push(Seam {
                id: format!("sb_{i}"),
                name: format!("Bot {i}"),
                members: vec![
                    SeamMember {
                        piece_id: format!("w{i}"),
                        kind: SeamMemberKind::Boundary,
                        side_index: Some(0),
                        internal_line_id: None,
                        reverse: false,
                    },
                    SeamMember {
                        piece_id: "bot".into(),
                        kind: SeamMemberKind::Boundary,
                        side_index: Some(i),
                        internal_line_id: None,
                        reverse: false,
                    },
                ],
                lock_length: false,
                color: "#2563EB".into(),
                fold_hint: SeamFoldHint::Auto,
                construction: SeamConstruction::Auto,
                symmetry: crate::model::types::SeamSymmetryMode::Off,
            });
            p.seams.push(Seam {
                id: format!("st_{i}"),
                name: format!("Top {i}"),
                members: vec![
                    SeamMember {
                        piece_id: format!("w{i}"),
                        kind: SeamMemberKind::Boundary,
                        side_index: Some(2),
                        internal_line_id: None,
                        reverse: false,
                    },
                    SeamMember {
                        piece_id: "top".into(),
                        kind: SeamMemberKind::Boundary,
                        side_index: Some((4 - i) % 4),
                        internal_line_id: None,
                        reverse: false,
                    },
                ],
                lock_length: false,
                color: "#0D9488".into(),
                fold_hint: SeamFoldHint::Auto,
                construction: SeamConstruction::Auto,
                symmetry: crate::model::types::SeamSymmetryMode::Off,
            });
        }
        let r_eq = (4.0 * w) / (2.0 * std::f64::consts::PI);
        let ideal_l = std::f64::consts::PI * r_eq * r_eq * h / 1000.0;
        out.push(("4_four_panel_box_tube", p, ideal_l));
    }

    // 5. Two-segment inline cylinder (two self-closing tubes sewn end-to-end + 2 caps)
    {
        let mut p = base_proj("2-Segment Tube", ripstop.clone(), 25.0, 2.5);
        let circ = 40.0;
        let seg_h = 26.0;
        let r = circ / (2.0 * std::f64::consts::PI);
        p.pieces.push(create_rectangle_piece(
            Some("seg1"),
            "Lower Tube",
            circ,
            seg_h,
            0.0,
            0.0,
            Some(1),
            None,
        ));
        p.pieces.push(create_rectangle_piece(
            Some("seg2"),
            "Upper Tube",
            circ,
            seg_h,
            0.0,
            34.0,
            Some(1),
            None,
        ));
        p.pieces.push(create_circle_piece(
            Some("cap_b"),
            "Bottom Cap",
            r,
            24,
            20.0,
            -14.0,
            Some(1),
            None,
        ));
        p.pieces.push(create_circle_piece(
            Some("cap_t"),
            "Top Cap",
            r,
            24,
            20.0,
            74.0,
            Some(1),
            None,
        ));
        for seg in ["seg1", "seg2"] {
            p.seams.push(Seam {
                id: format!("s_wrap_{seg}"),
                name: format!("Wrap {seg}"),
                members: vec![
                    SeamMember {
                        piece_id: seg.into(),
                        kind: SeamMemberKind::Boundary,
                        side_index: Some(1),
                        internal_line_id: None,
                        reverse: false,
                    },
                    SeamMember {
                        piece_id: seg.into(),
                        kind: SeamMemberKind::Boundary,
                        side_index: Some(3),
                        internal_line_id: None,
                        reverse: true,
                    },
                ],
                lock_length: false,
                color: "#D9532F".into(),
                fold_hint: SeamFoldHint::Auto,
                construction: SeamConstruction::Auto,
                symmetry: crate::model::types::SeamSymmetryMode::Off,
            });
        }
        // Join seg1 top (side 2) <-> seg2 bottom (side 0)
        p.seams.push(Seam {
            id: "s_mid".into(),
            name: "Mid Ring Seam".into(),
            members: vec![
                SeamMember {
                    piece_id: "seg1".into(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(2),
                    internal_line_id: None,
                    reverse: false,
                },
                SeamMember {
                    piece_id: "seg2".into(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(0),
                    internal_line_id: None,
                    reverse: true,
                },
            ],
            lock_length: false,
            color: "#9333EA".into(),
            fold_hint: SeamFoldHint::Auto,
            construction: SeamConstruction::Auto,
            symmetry: crate::model::types::SeamSymmetryMode::Off,
        });
        p.seams.push(Seam {
            id: "s_bot".into(),
            name: "Bot Cap".into(),
            members: vec![
                SeamMember {
                    piece_id: "seg1".into(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(0),
                    internal_line_id: None,
                    reverse: false,
                },
                SeamMember {
                    piece_id: "cap_b".into(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(0),
                    internal_line_id: None,
                    reverse: true,
                },
            ],
            lock_length: true,
            color: "#2563EB".into(),
            fold_hint: SeamFoldHint::Auto,
            construction: SeamConstruction::Auto,
            symmetry: crate::model::types::SeamSymmetryMode::Off,
        });
        p.seams.push(Seam {
            id: "s_top".into(),
            name: "Top Cap".into(),
            members: vec![
                SeamMember {
                    piece_id: "seg2".into(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(2),
                    internal_line_id: None,
                    reverse: false,
                },
                SeamMember {
                    piece_id: "cap_t".into(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(0),
                    internal_line_id: None,
                    reverse: true,
                },
            ],
            lock_length: true,
            color: "#0D9488".into(),
            fold_hint: SeamFoldHint::Auto,
            construction: SeamConstruction::Auto,
            symmetry: crate::model::types::SeamSymmetryMode::Off,
        });
        let ideal_l = std::f64::consts::PI * r * r * (2.0 * seg_h) / 1000.0;
        out.push(("5_two_segment_inline", p, ideal_l));
    }

    // 6. High-pressure miter/curved bent tube (100 kPa Ripstop, angled end cut)
    {
        let mut p = base_proj("Slanted Miter Tube", silnylon.clone(), 45.0, 2.0);
        let circ = 40.0;
        let r = circ / (2.0 * std::f64::consts::PI);
        // Sinusoidal/slanted miter top edge
        let mut body = create_rectangle_piece(
            Some("body"),
            "Miter Body",
            circ,
            45.0,
            0.0,
            0.0,
            Some(1),
            None,
        );
        // Tilt the top edge (y=45 at left/right, y=55 at center -> ~25 deg miter cut)
        body.vertices[2].y = 38.0;
        body.vertices[3].y = 54.0;
        p.pieces.push(body);
        p.pieces.push(create_circle_piece(
            Some("cap_b"),
            "Bottom Cap",
            r,
            24,
            20.0,
            -14.0,
            Some(1),
            None,
        ));
        p.pieces.push(create_circle_piece(
            Some("cap_t"),
            "Top Cap",
            r * 1.08,
            24,
            20.0,
            68.0,
            Some(1),
            None,
        ));
        p.seams.push(Seam {
            id: "s_wrap".into(),
            name: "Wrap".into(),
            members: vec![
                SeamMember {
                    piece_id: "body".into(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(1),
                    internal_line_id: None,
                    reverse: false,
                },
                SeamMember {
                    piece_id: "body".into(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(3),
                    internal_line_id: None,
                    reverse: true,
                },
            ],
            lock_length: false,
            color: "#D9532F".into(),
            fold_hint: SeamFoldHint::Auto,
            construction: SeamConstruction::Auto,
            symmetry: crate::model::types::SeamSymmetryMode::Off,
        });
        p.seams.push(Seam {
            id: "s_bot".into(),
            name: "Bot".into(),
            members: vec![
                SeamMember {
                    piece_id: "body".into(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(0),
                    internal_line_id: None,
                    reverse: false,
                },
                SeamMember {
                    piece_id: "cap_b".into(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(0),
                    internal_line_id: None,
                    reverse: true,
                },
            ],
            lock_length: true,
            color: "#2563EB".into(),
            fold_hint: SeamFoldHint::Auto,
            construction: SeamConstruction::Auto,
            symmetry: crate::model::types::SeamSymmetryMode::Off,
        });
        p.seams.push(Seam {
            id: "s_top".into(),
            name: "Top".into(),
            members: vec![
                SeamMember {
                    piece_id: "body".into(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(2),
                    internal_line_id: None,
                    reverse: false,
                },
                SeamMember {
                    piece_id: "cap_t".into(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(0),
                    internal_line_id: None,
                    reverse: true,
                },
            ],
            lock_length: true,
            color: "#0D9488".into(),
            fold_hint: SeamFoldHint::Auto,
            construction: SeamConstruction::Auto,
            symmetry: crate::model::types::SeamSymmetryMode::Off,
        });
        let ideal_l = std::f64::consts::PI * r * r * 46.0 / 1000.0;
        out.push(("6_miter_silnylon_45kpa", p, ideal_l));
    }

    // 7. Mid-sim shock: Silnylon tube inflated at 15 kPa then hit with sudden 120 kPa + 6 kg load at step 40
    {
        let mut p = base_proj("Mid-Sim Shock Tube", silnylon, 15.0, 2.0);
        let circ = 40.0;
        let h = 50.0;
        let r = circ / (2.0 * std::f64::consts::PI);
        p.pieces.push(create_rectangle_piece(
            Some("body"),
            "Body",
            circ,
            h,
            0.0,
            0.0,
            Some(1),
            None,
        ));
        p.pieces.push(create_circle_piece(
            Some("cap_b"),
            "Bot Cap",
            r,
            24,
            20.0,
            -14.0,
            Some(1),
            None,
        ));
        p.pieces.push(create_circle_piece(
            Some("cap_t"),
            "Top Cap",
            r,
            24,
            20.0,
            64.0,
            Some(1),
            None,
        ));
        p.seams.push(Seam {
            id: "s_wrap".into(),
            name: "Wrap".into(),
            members: vec![
                SeamMember {
                    piece_id: "body".into(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(1),
                    internal_line_id: None,
                    reverse: false,
                },
                SeamMember {
                    piece_id: "body".into(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(3),
                    internal_line_id: None,
                    reverse: true,
                },
            ],
            lock_length: false,
            color: "#D9532F".into(),
            fold_hint: SeamFoldHint::Auto,
            construction: SeamConstruction::Auto,
            symmetry: crate::model::types::SeamSymmetryMode::Off,
        });
        p.seams.push(Seam {
            id: "s_bot".into(),
            name: "Bot".into(),
            members: vec![
                SeamMember {
                    piece_id: "body".into(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(0),
                    internal_line_id: None,
                    reverse: false,
                },
                SeamMember {
                    piece_id: "cap_b".into(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(0),
                    internal_line_id: None,
                    reverse: true,
                },
            ],
            lock_length: true,
            color: "#2563EB".into(),
            fold_hint: SeamFoldHint::Auto,
            construction: SeamConstruction::Auto,
            symmetry: crate::model::types::SeamSymmetryMode::Off,
        });
        p.seams.push(Seam {
            id: "s_top".into(),
            name: "Top".into(),
            members: vec![
                SeamMember {
                    piece_id: "body".into(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(2),
                    internal_line_id: None,
                    reverse: false,
                },
                SeamMember {
                    piece_id: "cap_t".into(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(0),
                    internal_line_id: None,
                    reverse: true,
                },
            ],
            lock_length: true,
            color: "#0D9488".into(),
            fold_hint: SeamFoldHint::Auto,
            construction: SeamConstruction::Auto,
            symmetry: crate::model::types::SeamSymmetryMode::Off,
        });
        let ideal_l = std::f64::consts::PI * r * r * h / 1000.0;
        out.push(("7_mid_sim_shock", p, ideal_l));
    }

    out
}

#[test]
fn verify_tube_crumpling_prevention_and_backtracking_cpu_and_gpu() {
    use crate::sim::{GpuInflatableSolver, RenderVisualParams};

    let cases = make_tube_benchmark_projects();
    let find_case = |key: &str| {
        cases
            .iter()
            .find(|(n, _, _)| *n == key)
            .cloned()
            .unwrap_or_else(|| panic!("missing benchmark case {key}"))
    };

    // 1. Horizontal self-closing tube, 2-panel split tube, and 4-panel box tube must all start
    //    cleanly and inflate with ZERO sharp creases, ZERO self-intersections, and ZERO false backtracks!
    for key in [
        "2_horizontal_self_close",
        "3_two_panel_split_tube",
        "4_four_panel_box_tube",
    ] {
        let (_, proj, ideal_l) = find_case(key);
        let mut solver = InflatableSolver::new(&proj);
        for _ in 0..80 {
            solver.step(1.0 / 60.0, 18, 2);
        }
        let tel = solver.get_telemetry();
        let vol = tel.volumes[0].volume_liters;
        let ratio = vol / ideal_l;
        let (c90, inv135, _) = measure_crease_metrics(&solver.mesh, &solver.positions);
        let isects = count_non_adjacent_tri_intersections(&solver.mesh, &solver.positions);
        println!(
            "[CPU {key}] Vol={vol:.3}L ({ratio:.2}x) Crease90={c90:.2}% Inv135={inv135:.2}% Isects={isects} Strain={:.1}% Bktrk={}",
            tel.max_cloth_strain_pct, tel.backtrack_count
        );
        assert!(
            (0.95..=1.20).contains(&ratio),
            "{key}: volume ratio {ratio:.2} out of [0.95, 1.20] (vol={vol:.3}L, ideal={ideal_l:.3}L)"
        );
        assert!(
            c90 < 0.5 && inv135 < 0.1,
            "{key}: tube must inflate smoothly without creases (Crease90={c90:.2}%, Inv135={inv135:.2}%)"
        );
        assert_eq!(
            isects, 0,
            "{key}: tube must have zero self-intersections, got {isects}"
        );
        assert_eq!(
            tel.backtrack_count, 0,
            "{key}: healthy tube should have 0 false-positive backtracks, got {}",
            tel.backtrack_count
        );
    }

    // 2. High-pressure mitered Silnylon tube: compare Baseline vs OptA vs OptB vs Combined A+B
    let (_, miter_proj, miter_ideal) = find_case("6_miter_silnylon_45kpa");
    let run_mode = |opt_a: bool, opt_b: bool| -> (f64, f64, usize, usize) {
        let mut s = InflatableSolver::new(&miter_proj);
        s.set_stabilization_modes(opt_a, opt_b);
        for _ in 0..80 {
            s.step(1.0 / 60.0, 18, 2);
        }
        let tel = s.get_telemetry();
        let vol = tel.volumes[0].volume_liters;
        let (c90, _, _) = measure_crease_metrics(&s.mesh, &s.positions);
        (
            vol / miter_ideal,
            c90,
            count_non_adjacent_tri_intersections(&s.mesh, &s.positions),
            tel.backtrack_count,
        )
    };
    let (r_base, c_base, i_base, _) = run_mode(false, false);
    let (r_a, c_a, i_a, _) = run_mode(true, false);
    let (r_b, c_b, i_b, bt_b) = run_mode(false, true);
    let (r_ab, c_ab, i_ab, bt_ab) = run_mode(true, true);
    println!(
        "[Miter 45kPa] Base: V={r_base:.2}x C90={c_base:.2}% I={i_base} | OptA: V={r_a:.2}x C90={c_a:.2}% I={i_a} | OptB: V={r_b:.2}x C90={c_b:.2}% I={i_b} Bt={bt_b} | A+B: V={r_ab:.2}x C90={c_ab:.2}% I={i_ab} Bt={bt_ab}"
    );
    assert!(
        r_ab > 1.05 && r_ab >= r_base - 0.05,
        "Combined A+B must inflate miter tube cleanly without crumpling (A+B={r_ab:.2}x, Base={r_base:.2}x)"
    );
    assert!(
        c_ab < 2.0,
        "Combined A+B must keep sharp creases minimal on miter tube (A+B={c_ab:.2}%, Base={c_base:.2}%)"
    );

    // 3. GPU parity check on horizontal self-closing tube & 2-panel split tube
    if let Some(ctx) = crate::tests::test_gpu() {
        for key in ["2_horizontal_self_close", "3_two_panel_split_tube"] {
            let (_, proj, ideal_l) = find_case(key);
            let mut gpu = GpuInflatableSolver::new(ctx.clone(), &proj);
            let vis = RenderVisualParams::default();
            for _ in 0..80 {
                gpu.step_sync(1.0 / 60.0, 18, 2, vis);
            }
            let tel = gpu.get_telemetry();
            let vol = tel.volumes[0].volume_liters;
            let ratio = vol / ideal_l;
            let pos = gpu.readback_positions();
            let (c90, inv135, _) = measure_crease_metrics(&gpu.mesh, &pos);
            let isects = count_non_adjacent_tri_intersections(&gpu.mesh, &pos);
            println!(
                "[GPU {key}] Vol={vol:.3}L ({ratio:.2}x) Crease90={c90:.2}% Inv135={inv135:.2}% Isects={isects} Bktrk={}",
                tel.backtrack_count
            );
            assert!(
                (0.95..=1.20).contains(&ratio),
                "GPU {key}: volume ratio {ratio:.2} out of [0.95, 1.20]"
            );
            assert!(
                c90 < 0.5 && inv135 < 0.1 && isects == 0,
                "GPU {key}: must inflate cleanly (c90={c90:.2}%, inv135={inv135:.2}%, isects={isects})"
            );
            assert_eq!(
                tel.backtrack_count, 0,
                "GPU {key}: healthy tube should have 0 false-positive backtracks"
            );
        }
    }
}

#[test]
fn verify_seam_fold_hint_3d_initialization_angles() {
    use glam::DVec3;
    let denim = fabric_presets()[0].clone();

    let piece_normal = |mesh: &crate::sim::mesher::SimMesh, pi: usize| -> DVec3 {
        let r = &mesh.piece_ranges[pi];
        let mut sum = DVec3::ZERO;
        for t in r.tri_start..r.tri_end {
            let i0 = mesh.triangles[t * 3] * 3;
            let i1 = mesh.triangles[t * 3 + 1] * 3;
            let i2 = mesh.triangles[t * 3 + 2] * 3;
            let p0 = DVec3::new(
                mesh.init_positions[i0],
                mesh.init_positions[i0 + 1],
                mesh.init_positions[i0 + 2],
            );
            let p1 = DVec3::new(
                mesh.init_positions[i1],
                mesh.init_positions[i1 + 1],
                mesh.init_positions[i1 + 2],
            );
            let p2 = DVec3::new(
                mesh.init_positions[i2],
                mesh.init_positions[i2 + 1],
                mesh.init_positions[i2 + 2],
            );
            sum += (p1 - p0).cross(p2 - p0);
        }
        sum.normalize()
    };

    let piece_center = |mesh: &crate::sim::mesher::SimMesh, pi: usize| -> DVec3 {
        let r = &mesh.piece_ranges[pi];
        let mut sum = DVec3::ZERO;
        for vi in r.vert_start..r.vert_end {
            sum += DVec3::new(
                mesh.init_positions[vi * 3],
                mesh.init_positions[vi * 3 + 1],
                mesh.init_positions[vi * 3 + 2],
            );
        }
        sum / ((r.vert_end - r.vert_start) as f64)
    };

    // Two rectangles sewn along one collinear vertical edge: A.right (side 1) <-> B.left (side 3)
    for (hint, expected_deg) in [
        (SeamFoldHint::Flat, 0.0_f64),
        (SeamFoldHint::CurveIn, 45.0_f64),
        (SeamFoldHint::CornerIn, 90.0_f64),
        (SeamFoldHint::CornerOut, -90.0_f64),
        (SeamFoldHint::FoldBack, 180.0_f64),
        (SeamFoldHint::Custom { angle_deg: 60.0 }, 60.0_f64),
    ] {
        let proj = InflatableProject {
            version: 1,
            name: "Fold Hint Test".into(),
            description: None,
            material: denim.clone(),
            chambers: vec![Chamber::new(1, "C1", 20.0, "#2563EB")],
            pieces: vec![
                create_rectangle_piece(Some("a"), "Piece A", 20.0, 30.0, 0.0, 0.0, Some(1), None),
                create_rectangle_piece(Some("b"), "Piece B", 20.0, 30.0, 30.0, 0.0, Some(1), None),
            ],
            seams: vec![Seam {
                id: "s0".into(),
                name: "Hinge Seam".into(),
                members: vec![
                    SeamMember {
                        piece_id: "a".into(),
                        kind: SeamMemberKind::Boundary,
                        side_index: Some(1),
                        internal_line_id: None,
                        reverse: false,
                    },
                    SeamMember {
                        piece_id: "b".into(),
                        kind: SeamMemberKind::Boundary,
                        side_index: Some(3),
                        internal_line_id: None,
                        reverse: true,
                    },
                ],
                lock_length: false,
                color: "#D9532F".into(),
                fold_hint: hint,
                construction: SeamConstruction::Auto,
                symmetry: crate::model::types::SeamSymmetryMode::Off,
            }],
            weights: Vec::new(),
            sim_settings: SimSettings::default(),
            snap_to_grid: false,
            grid_size_cm: 1.0,
            global_lock_seam_lengths: false,
            default_seam_allowance_cm: 1.5,
            show_seam_allowance: true,
        };

        // JSON serialization round-trip preserves fold_hint
        let json = serialize_project_json(&proj).expect("serialize fold_hint project");
        let parsed = parse_project_json(&json).expect("round-trip seam fold_hint");
        assert_eq!(parsed.seams[0].fold_hint, hint);

        let mesh = crate::sim::build_sim_mesh(&parsed);
        let n0 = piece_normal(&mesh, 0);
        let n1 = piece_normal(&mesh, 1);
        let c0 = piece_center(&mesh, 0);
        let c1 = piece_center(&mesh, 1);
        let angle = n0.dot(n1).clamp(-1.0, 1.0).acos().to_degrees();
        let expected_abs = expected_deg.abs();
        let tol_deg = if expected_abs > 165.0 { 12.0 } else { 4.0 };
        assert!(
            (angle - expected_abs).abs() < tol_deg,
            "Fold hint {hint:?}: expected normal angle ~{expected_abs:.1}°, got {angle:.2}°"
        );
        // Verify CornerIn (+90°) turns toward -n0 (chamber interior) while CornerOut (-90°) turns toward +n0
        if (expected_deg - 90.0).abs() < 1e-3 {
            assert!(
                (c1 - c0).dot(n0) < -0.05,
                "CornerIn (+90°) must place cloth B on the inward (-n0) side of cloth A"
            );
        } else if (expected_deg + 90.0).abs() < 1e-3 {
            assert!(
                (c1 - c0).dot(n0) > 0.05,
                "CornerOut (-90°) must place cloth B on the outward (+n0) side of cloth A"
            );
        } else if expected_abs > 165.0 {
            assert!(
                (c1 - c0).dot(n0) < -0.004,
                "FoldBack (180°) must offset cloth B smoothly onto the inward (-n0) side for positive volume"
            );
        }
    }

    // Explicit CornerIn (+90°) on a 4-panel box tube builds a clean square prism & inflates with 0 intersections
    let mut cases = make_tube_benchmark_projects();
    let (_, mut box_proj, ideal_l) = cases
        .drain(..)
        .find(|(n, _, _)| *n == "4_four_panel_box_tube")
        .unwrap();
    for s in &mut box_proj.seams {
        if s.id.starts_with("sw_") {
            s.fold_hint = SeamFoldHint::CornerIn;
        }
    }
    let mut solver = InflatableSolver::new(&box_proj);
    assert_eq!(
        count_non_adjacent_tri_intersections(&solver.mesh, &solver.positions),
        0,
        "4-panel box with explicit CornerIn (+90°) must start strictly intersection-free"
    );
    for _ in 0..80 {
        solver.step(1.0 / 60.0, 18, 2);
    }
    let tel = solver.get_telemetry();
    let vol = tel.volumes[0].volume_liters;
    let isects = count_non_adjacent_tri_intersections(&solver.mesh, &solver.positions);
    let (c90, _, _) = measure_crease_metrics(&solver.mesh, &solver.positions);
    assert!(
        vol / ideal_l >= 0.95 && isects == 0 && c90 < 0.5,
        "CornerIn box tube must inflate cleanly: vol={vol:.3}L/{ideal_l:.3}L, isects={isects}, c90={c90:.2}%"
    );
}

#[test]
fn verify_intersection_detection_and_backtracking_effectiveness() {
    use crate::sim::{GpuInflatableSolver, RenderVisualParams};

    // A. Verify fast CPU & GPU intersection counters report 0 on a clean tube and >0 on a pierced tube
    let cases = make_tube_benchmark_projects();
    let (_, clean_tube, _) = cases
        .iter()
        .find(|(n, _, _)| *n == "2_horizontal_self_close")
        .cloned()
        .unwrap();
    let mut cpu_clean = InflatableSolver::new(&clean_tube);
    for _ in 0..30 {
        cpu_clean.step(1.0 / 60.0, 18, 2);
    }
    assert_eq!(
        cpu_clean.get_telemetry().intersection_count,
        0,
        "Clean horizontal tube must report 0 intersections on CPU"
    );

    // Deliberately push the top wall of the tube down through the bottom wall -> must detect piercings
    let mut pierced = InflatableSolver::new(&clean_tube);
    let r0 = &pierced.mesh.piece_ranges[0];
    for vi in r0.vert_start..r0.vert_end {
        if pierced.positions[vi * 3 + 1] > 0.02 {
            pierced.positions[vi * 3 + 1] -= 0.16;
        }
    }
    let fast_cnt = pierced.count_mesh_intersections_fast();
    let exact_cnt = count_non_adjacent_tri_intersections(&pierced.mesh, &pierced.positions);
    println!(
        "[Isect detector sanity] pierced tube: fast_edge_tri={fast_cnt}, exact_tri_tri={exact_cnt}"
    );
    assert!(
        fast_cnt >= 10,
        "Fast spatial-hash intersection detector must detect wall piercing (got {fast_cnt}, exact={exact_cnt})"
    );

    // B. Controlled A/B benchmark: backtracking WITHOUT vs WITH intersection detection
    let mut ab_cases: Vec<(&str, InflatableProject, usize, usize)> = Vec::new();

    // 1. Mitered Silnylon tube (45 kPa, 18 substeps)
    let (_, miter_proj, _) = cases
        .iter()
        .find(|(n, _, _)| *n == "6_miter_silnylon_45kpa")
        .cloned()
        .unwrap();
    ab_cases.push(("1_miter_silnylon_45kpa", miter_proj, 18, 80));

    // 2. Bending tube at coarse Fast substeps (substeps=8)
    {
        let raw = std::fs::read_to_string("samples/bending_tube.json")
            .expect("read samples/bending_tube.json");
        let p = parse_project_json(&raw).expect("parse bending_tube.json");
        ab_cases.push(("2_bending_tube_sub8", p, 8, 120));
    }

    // 3. Thin Silnylon tube under sudden heavy press-plate crush at coarse substeps=8
    {
        let mut p = clean_tube.clone();
        p.material = fabric_presets()[4].clone(); // Silnylon 30D
        p.chambers[0].pressure_kpa = 25.0;
        p.sim_settings.floor_enabled = true;
        p.sim_settings.press_plate_enabled = true;
        p.sim_settings.press_plate_load_n = 180.0;
        ab_cases.push(("3_silnylon_crush_sub8", p, 8, 100));
    }

    // 4. Two-chamber T1 knee actuator at coarse substeps=8 with rapid actuation
    {
        let mut p = crate::model::presets::create_knee_actuator_preset();
        p.chambers[0].pressure_kpa = 30.0;
        p.chambers[1].pressure_kpa = 85.0;
        ab_cases.push(("4_knee_t1_rapid_sub8", p, 8, 100));
    }

    println!(
        "\n{:<24} | {:<10} | {:>6} | {:>6} | {:>7} | {:>6} | {:>6}",
        "Case", "IsectBT", "FinalI", "PeakI", "Ov(L)", "Bktrk", "ms/fr"
    );
    println!("{}", "-".repeat(82));

    let mut total_final_off = 0usize;
    let mut total_final_on = 0usize;
    for (name, proj, sub, steps) in &ab_cases {
        for &use_isect in &[false, true] {
            let mut s = InflatableSolver::new(proj);
            s.intersection_backtracking_enabled = use_isect;
            let mut peak_i = 0usize;
            let mut ms_sum = 0.0;
            for _ in 0..*steps {
                s.step(1.0 / 60.0, *sub, 2);
                let tel = s.get_telemetry();
                peak_i = peak_i.max(tel.intersection_count);
                ms_sum += s.last_step_ms;
            }
            let tel = s.get_telemetry();
            let ov = s.compute_chamber_overlap_liters();
            if use_isect {
                total_final_on += tel.intersection_count;
            } else {
                total_final_off += tel.intersection_count;
            }
            println!(
                "{:<24} | {:<10} | {:>6} | {:>6} | {:>7.4} | {:>6} | {:>6.2}",
                name,
                if use_isect { "ON" } else { "OFF" },
                tel.intersection_count,
                peak_i,
                ov,
                tel.backtrack_count,
                ms_sum / (*steps as f64),
            );
        }
    }
    println!(
        "[A/B Summary] Total final intersections across 4 stress cases: OFF={total_final_off} -> ON={total_final_on}"
    );

    // C. GPU live intersection telemetry + backtracking sanity check
    if let Some(ctx) = crate::tests::test_gpu() {
        let vis = RenderVisualParams::default();
        let mut gpu = GpuInflatableSolver::new(ctx.clone(), &clean_tube);
        for _ in 0..40 {
            gpu.step_sync(1.0 / 60.0, 18, 2, vis);
        }
        let gtel = gpu.get_telemetry();
        println!(
            "[GPU clean tube] isects={} bktrk={} ms/fr={:.2}",
            gtel.intersection_count, gtel.backtrack_count, gtel.last_step_ms
        );
        assert_eq!(
            gtel.intersection_count, 0,
            "GPU clean horizontal tube must report 0 intersections"
        );
        assert_eq!(
            gtel.backtrack_count, 0,
            "GPU clean horizontal tube must have 0 false backtracks"
        );

        // Also run GPU A/B on the bending tube at coarse substeps=8
        let (_, ref bt_proj, sub, steps) = ab_cases[1];
        for &use_isect in &[false, true] {
            let mut gpu_b = GpuInflatableSolver::new(ctx.clone(), bt_proj);
            gpu_b.intersection_backtracking_enabled = use_isect;
            let mut peak_i = 0usize;
            for _ in 0..steps {
                gpu_b.step_sync(1.0 / 60.0, sub, 2, vis);
                peak_i = peak_i.max(gpu_b.get_telemetry().intersection_count);
            }
            let gt = gpu_b.get_telemetry();
            println!(
                "[GPU bending_tube sub8 IsectBT={:<3}] final_i={} peak_i={} bktrk={}",
                if use_isect { "ON" } else { "OFF" },
                gt.intersection_count,
                peak_i,
                gt.backtrack_count
            );
        }
    }
}

#[test]
fn verify_all_six_realism_upgrades_cpu_and_gpu() {
    use crate::sim::pneumatics::{P_ATM_PA, T_AIR_K};
    use crate::sim::{GpuInflatableSolver, RenderVisualParams};

    // =========================================================================
    // 1 & 5. Polytropic Adiabatic Gas + Thermal Relaxation + Per-Substep Coupling
    // =========================================================================
    let mut pillow = create_simple_pillow_preset();
    pillow.sim_settings.press_plate_enabled = false;
    pillow.sim_settings.contact_enabled = false;
    pillow.chambers[0].pressure_kpa = 20.0;
    let mut s_gas = InflatableSolver::new(&pillow);
    for _ in 0..80 {
        s_gas.step(1.0 / 60.0, 24, 2);
    }
    s_gas.set_chamber_sealed(1, true);
    let tel0 = s_gas.get_telemetry();
    let v0 = tel0.volumes[0].volume_liters;
    let p0 = tel0.volumes[0].pressure_kpa;
    let pv0 = (p0 * 1000.0 + P_ATM_PA) * (v0 * 1e-3);

    // Rapid 200 N crush -> adiabatic heating spikes T > T_AIR_K & P*V > PV0
    pillow.sim_settings.press_plate_enabled = true;
    pillow.sim_settings.press_plate_load_n = 200.0;
    pillow.chambers[0].sealed = true;
    pillow.chambers[0].pressure_kpa = p0;
    s_gas.update_live_parameters(&pillow);
    let mut peak_temp_k = T_AIR_K;
    let mut peak_pv_ratio = 1.0_f64;
    for _ in 0..20 {
        s_gas.step(1.0 / 60.0, 24, 2);
        let t_now = s_gas
            .chamber_gas
            .get(&1)
            .map(|g| g.temp_k)
            .unwrap_or(T_AIR_K);
        let tl = s_gas.get_telemetry();
        let pv_now =
            (tl.volumes[0].pressure_kpa * 1000.0 + P_ATM_PA) * (tl.volumes[0].volume_liters * 1e-3);
        peak_temp_k = peak_temp_k.max(t_now);
        peak_pv_ratio = peak_pv_ratio.max(pv_now / pv0);
    }
    // Hold steady for 110 frames (~1.8 s) -> thin-wall heat exchange relaxes T back toward T_AIR_K
    for _ in 0..110 {
        s_gas.step(1.0 / 60.0, 24, 2);
    }
    let final_temp_k = s_gas
        .chamber_gas
        .get(&1)
        .map(|g| g.temp_k)
        .unwrap_or(T_AIR_K);
    let tel_rel = s_gas.get_telemetry();
    let pv_rel = (tel_rel.volumes[0].pressure_kpa * 1000.0 + P_ATM_PA)
        * (tel_rel.volumes[0].volume_liters * 1e-3);
    println!(
        "[#1/#5 Polytropic Gas CPU] peak_T={peak_temp_k:.2}K (+{:.2}K), peak PV/PV0={peak_pv_ratio:.4} -> relaxed_T={final_temp_k:.2}K, PV err={:.3}%",
        peak_temp_k - T_AIR_K,
        ((pv_rel - pv0) / pv0).abs() * 100.0
    );
    assert!(
        peak_temp_k > T_AIR_K + 1.0,
        "Rapid crush must adiabatically heat sealed gas (peak_T={peak_temp_k:.2}K)"
    );
    assert!(
        peak_pv_ratio > 1.003,
        "Adiabatic stiffening must raise transient PV above isothermal (ratio={peak_pv_ratio:.4})"
    );
    assert!(
        (final_temp_k - T_AIR_K).abs() < 1.5,
        "Wall thermal relaxation must return T toward ambient ({final_temp_k:.2}K)"
    );

    // =========================================================================
    // 2. Normal-Aligned Aerodynamic Drag (Broadside >> Edge-On)
    // =========================================================================
    let mut sheet_proj = create_blank_project();
    sheet_proj.material = fabric_presets()[4].clone(); // ultralight silnylon 30D
    sheet_proj.chambers[0].pressure_kpa = 0.0;
    sheet_proj.sim_settings.contact_enabled = false;
    sheet_proj.sim_settings.gravity_enabled = false;
    sheet_proj.sim_settings.stabilize_base = false;
    sheet_proj.sim_settings.true_time_dynamics = true;
    sheet_proj.sim_settings.mesh_resolution_cm = 4.0;
    sheet_proj.pieces.push(create_rectangle_piece(
        Some("p_sheet"),
        "Sheet",
        30.0,
        30.0,
        0.0,
        0.0,
        Some(1),
        None,
    ));
    let run_drag_axis = |axis: usize| -> f64 {
        let mut s = InflatableSolver::new(&sheet_proj);
        s.startup_stabilization_enabled = false;
        s.adaptive_backtracking_enabled = false;
        for i in 0..s.mesh.num_vertices {
            s.velocities[i * 3 + axis] = 2.4;
        }
        for _ in 0..24 {
            s.step(1.0 / 60.0, 18, 2);
        }
        let n = s.mesh.num_vertices as f64;
        (0..s.mesh.num_vertices)
            .map(|i| s.velocities[i * 3 + axis])
            .sum::<f64>()
            / n
    };
    let v_edge_x = run_drag_axis(0); // tangential along plane X
    let v_broad_z = run_drag_axis(2); // normal along plane Z
    println!(
        "[#2 Aero Drag CPU] 2.4 m/s -> edge-on v_x={v_edge_x:.3} m/s vs broadside v_z={v_broad_z:.3} m/s"
    );
    assert!(
        v_broad_z < v_edge_x - 0.08,
        "Broadside normal aerodynamic drag must slow panel more than edge-on motion (vz={v_broad_z:.3} vs vx={v_edge_x:.3})"
    );

    // =========================================================================
    // 3. Tangential Coulomb Contact Friction (mu=0.0 vs mu=0.60)
    // =========================================================================
    let make_friction_proj = |mu: f64| -> InflatableProject {
        let mut p = create_blank_project();
        p.material = fabric_presets()[0].clone();
        p.material.contact_friction = Some(mu);
        p.chambers[0].pressure_kpa = 0.0;
        p.sim_settings.contact_enabled = true;
        p.sim_settings.settle_before_contact = false;
        p.sim_settings.gravity_enabled = true;
        p.sim_settings.stabilize_base = true;
        p.sim_settings.floor_enabled = false;
        p.sim_settings.press_plate_enabled = false;
        p.sim_settings.mesh_resolution_cm = 4.0;
        let mut bot =
            create_rectangle_piece(Some("p_bot"), "Bottom", 24.0, 24.0, 0.0, 0.0, Some(1), None);
        bot.is_base = Some(true);
        bot.init3d = Some(Init3DHint::Plane {
            origin_cm: [0.0, 0.0, 0.0],
            axis_x: [1.0, 0.0, 0.0],
            axis_y: [0.0, 0.0, 1.0],
            flip_normal: false,
        });
        let mut top =
            create_rectangle_piece(Some("p_top"), "Top", 16.0, 16.0, 0.0, 0.0, Some(1), None);
        top.init3d = Some(Init3DHint::Plane {
            origin_cm: [4.0, 0.30, 4.0],
            axis_x: [1.0, 0.0, 0.0],
            axis_y: [0.0, 0.0, 1.0],
            flip_normal: false,
        });
        p.pieces.push(bot);
        p.pieces.push(top);
        p.weights.push(MountedWeight {
            id: "w_fric".into(),
            name: "Normal Load".into(),
            piece_id: "p_top".into(),
            x: 8.0,
            y: 8.0,
            radius_cm: 8.0,
            mass_kg: 4.0,
            enabled: true,
        });
        p
    };
    let measure_slip = |mu: f64| -> (f64, usize) {
        let proj = make_friction_proj(mu);
        let mut s = InflatableSolver::new(&proj);
        s.startup_stabilization_enabled = false;
        s.adaptive_backtracking_enabled = false;
        let top_r = s.mesh.piece_ranges[1].clone();
        // Settle top onto anchored bottom under 4 kg normal load, then give lateral sliding velocity
        for _ in 0..8 {
            s.step(1.0 / 60.0, 18, 2);
        }
        let x0: f64 = (top_r.vert_start..top_r.vert_end)
            .map(|vi| s.positions[vi * 3])
            .sum::<f64>()
            / ((top_r.vert_end - top_r.vert_start) as f64);
        for vi in top_r.vert_start..top_r.vert_end {
            s.velocities[vi * 3] = 0.8;
        }
        let mut max_c = 0usize;
        for _ in 0..16 {
            s.step(1.0 / 60.0, 18, 2);
            max_c = max_c.max(s.get_telemetry().contact_count);
        }
        let x1: f64 = (top_r.vert_start..top_r.vert_end)
            .map(|vi| s.positions[vi * 3])
            .sum::<f64>()
            / ((top_r.vert_end - top_r.vert_start) as f64);
        ((x1 - x0) * 100.0, max_c)
    };
    let (slip_zero, c0) = measure_slip(0.0);
    let (slip_high, c1) = measure_slip(0.60);
    println!(
        "[#3 Coulomb Friction CPU] mu=0.00 slip={slip_zero:.2}cm (contacts={c0}) vs mu=0.60 slip={slip_high:.2}cm (contacts={c1})"
    );
    assert!(
        c0 > 10 && c1 > 10,
        "Stacked panels must generate active contacts (got {c0}, {c1})"
    );
    assert!(
        slip_high < slip_zero * 0.80,
        "Coulomb friction mu=0.60 must resist tangential sliding vs mu=0.0 (slip {slip_high:.2}cm vs {slip_zero:.2}cm)"
    );

    // =========================================================================
    // 4. True XPBD 4-Vertex Signed Dihedral Shell Bending (Zero vs Stiff Shell)
    // =========================================================================
    // Compare identical mass & tensile stiffness with bending_factor=0.0 vs 0.8 (thick canvas/denim)
    // on a cleanly hinged strip so in-plane membrane forces are identical and only dihedral bending acts.
    let measure_bend_recovery = |thickness_mm: f64, bending_factor: f64| -> f64 {
        let mut p = create_blank_project();
        p.material = fabric_presets()[0].clone();
        p.material.thickness_mm = thickness_mm;
        p.material.bending_factor = bending_factor;
        p.chambers[0].pressure_kpa = 0.0;
        p.sim_settings.contact_enabled = false;
        p.sim_settings.gravity_enabled = false;
        p.sim_settings.stabilize_base = false;
        p.sim_settings.true_time_dynamics = true;
        p.sim_settings.mesh_resolution_cm = 4.0;
        p.pieces.push(create_rectangle_piece(
            Some("p_strip"),
            "Strip",
            28.0,
            10.0,
            0.0,
            0.0,
            Some(1),
            None,
        ));
        let mut s = InflatableSolver::new(&p);
        s.startup_stabilization_enabled = false;
        s.adaptive_backtracking_enabled = false;
        // Smooth circular-arc bend (curvature kappa = 4 rad/m, preserves exact arc length so 0% in-plane stretch!)
        let (mut min_x, mut max_x) = (f64::INFINITY, f64::NEG_INFINITY);
        for i in 0..s.mesh.num_vertices {
            let x = s.positions[i * 3];
            min_x = min_x.min(x);
            max_x = max_x.max(x);
        }
        let x_mid = 0.5 * (min_x + max_x);
        let radius = 0.20_f64; // 20 cm radius of curvature (~80° total arc across 28 cm strip)
        for i in 0..s.mesh.num_vertices {
            let arc = s.positions[i * 3] - x_mid;
            let phi = arc / radius;
            s.positions[i * 3] = x_mid + radius * phi.sin();
            s.positions[i * 3 + 2] = radius * (1.0 - phi.cos());
        }
        s.prev_positions.copy_from_slice(&s.positions);
        let measure_arc_angle_deg = |solver: &InflatableSolver| -> f64 {
            let (mut lx, mut lz, mut lc) = (0.0_f64, 0.0_f64, 0.0_f64);
            let (mut mx, mut mz, mut mc) = (0.0_f64, 0.0_f64, 0.0_f64);
            let (mut rx, mut rz, mut rc) = (0.0_f64, 0.0_f64, 0.0_f64);
            for i in 0..solver.mesh.num_vertices {
                let x_rest = solver.mesh.init_positions[i * 3];
                let x = solver.positions[i * 3];
                let z = solver.positions[i * 3 + 2];
                if x_rest < x_mid - 0.08 {
                    lx += x;
                    lz += z;
                    lc += 1.0;
                } else if (x_rest - x_mid).abs() <= 0.03 {
                    mx += x;
                    mz += z;
                    mc += 1.0;
                } else if x_rest > x_mid + 0.08 {
                    rx += x;
                    rz += z;
                    rc += 1.0;
                }
            }
            let (lx, lz) = (lx / lc.max(1.0), lz / lc.max(1.0));
            let (mx, mz) = (mx / mc.max(1.0), mz / mc.max(1.0));
            let (rx, rz) = (rx / rc.max(1.0), rz / rc.max(1.0));
            let v1 = (mx - lx, mz - lz);
            let v2 = (rx - mx, rz - mz);
            let l1 = v1.0.hypot(v1.1).max(1e-9);
            let l2 = v2.0.hypot(v2.1).max(1e-9);
            let cos_a = ((v1.0 * v2.0 + v1.1 * v2.1) / (l1 * l2)).clamp(-1.0, 1.0);
            cos_a.acos().to_degrees()
        };
        let ang0 = measure_arc_angle_deg(&s);
        assert!(
            ang0 > 25.0,
            "Curved arc must start visibly bent (ang0={ang0:.1}°)"
        );
        for _ in 0..30 {
            s.step(1.0 / 60.0, 18, 2);
        }
        let ang1 = measure_arc_angle_deg(&s);
        // Recovery fraction toward flat 0° (higher = stiffer shell bending)
        (ang0 - ang1) / ang0.max(1e-6)
    };
    let rec_membrane = measure_bend_recovery(0.06, 0.0);
    let rec_stiff = measure_bend_recovery(1.20, 0.80);
    println!(
        "[#4 Dihedral Bending CPU] isometric arc recovery: pure membrane={:.1}% vs stiff shell={:.1}%",
        rec_membrane * 100.0,
        rec_stiff * 100.0
    );
    assert!(
        rec_stiff > rec_membrane + 0.15,
        "True XPBD dihedral bending must recover an isometric arc far more than zero-bending membrane ({:.1}% vs {:.1}%)",
        rec_stiff * 100.0,
        rec_membrane * 100.0
    );

    // =========================================================================
    // 6. Toggleable True-Time Dynamics Mode (120× vs 30× mass + 2× substeps) CPU & GPU
    // =========================================================================
    // Inflate horizontal cantilever tube cleanly to 20 kPa first, then release 1.0 kg tip weight
    // to measure pure transient acceleration vs static equilibrium parity.
    let mut cant_qs = create_horizontal_cantilever_tube_preset();
    cant_qs.sim_settings.contact_enabled = false;
    cant_qs.sim_settings.gravity_enabled = false;
    cant_qs.weights[0].enabled = false;
    cant_qs.weights[0].mass_kg = 1.0;
    cant_qs.sim_settings.true_time_dynamics = false;

    let mut cant_dyn = cant_qs.clone();
    cant_dyn.sim_settings.true_time_dynamics = true;

    let run_cant_cpu = |proj: &InflatableProject| -> (f64, f64, f64) {
        let mut s = InflatableSolver::new(proj);
        for _ in 0..40 {
            s.step(1.0 / 60.0, 18, 2);
        }
        let y_inf = s.get_telemetry().weights[0].lift_cm;
        let mut loaded = proj.clone();
        loaded.weights[0].enabled = true;
        s.update_live_parameters(&loaded);

        let mut early_drop_cm = 0.0;
        let mut ms_sum = 0.0;
        for step in 0..80 {
            s.step(1.0 / 60.0, 18, 2);
            ms_sum += s.last_step_ms;
            if step == 4 {
                early_drop_cm = y_inf - s.get_telemetry().weights[0].lift_cm;
            }
        }
        let final_drop_cm = y_inf - s.get_telemetry().weights[0].lift_cm;
        (early_drop_cm, final_drop_cm, ms_sum / 80.0)
    };
    let (qs_early, qs_final, qs_ms) = run_cant_cpu(&cant_qs);
    let (dyn_early, dyn_final, dyn_ms) = run_cant_cpu(&cant_dyn);
    println!(
        "[#6 True-Time Dynamics CPU] QuasiStatic(120×): early={qs_early:.2}cm final={qs_final:.2}cm ({qs_ms:.2} ms/fr) | TrueTime(30×,2×sub): early={dyn_early:.2}cm final={dyn_final:.2}cm ({dyn_ms:.2} ms/fr)"
    );
    assert!(
        qs_final.is_finite() && dyn_final.is_finite(),
        "Both modes must stay completely finite"
    );
    assert!(
        dyn_early > qs_early * 1.15,
        "True-Time Dynamics (30× mass) must respond faster to payload release than 120× mass ({dyn_early:.2}cm vs {qs_early:.2}cm)"
    );
    assert!(
        dyn_final > 0.3 && dyn_final <= qs_final + 0.35,
        "True-Time Dynamics equilibrium must be physically stiff and non-buckling ({dyn_final:.2}cm vs {qs_final:.2}cm)"
    );

    // GPU parity check for #1/#5 (per-substep GPU polytropic gas) and #6 (True-Time Dynamics toggle)
    if let Some(ctx) = crate::tests::test_gpu() {
        let vis = RenderVisualParams::default();

        // GPU #1/#5: sealed pillow rapid crush -> GPU-resident adiabatic T > T_AIR_K
        let mut p_gpu = create_simple_pillow_preset();
        p_gpu.sim_settings.press_plate_enabled = false;
        p_gpu.sim_settings.contact_enabled = false;
        p_gpu.chambers[0].pressure_kpa = 20.0;
        let mut g_gas = GpuInflatableSolver::new(ctx.clone(), &p_gpu);
        for _ in 0..80 {
            g_gas.step_sync(1.0 / 60.0, 24, 2, vis);
        }
        g_gas.set_chamber_sealed(1, true);
        let gp0 = g_gas.get_telemetry().volumes[0].pressure_kpa;
        p_gpu.sim_settings.press_plate_enabled = true;
        p_gpu.sim_settings.press_plate_load_n = 200.0;
        p_gpu.chambers[0].sealed = true;
        p_gpu.chambers[0].pressure_kpa = gp0;
        g_gas.update_live_parameters(&p_gpu);
        let mut g_peak_t = T_AIR_K;
        for _ in 0..20 {
            g_gas.step_sync(1.0 / 60.0, 24, 2, vis);
            let t_now = g_gas
                .chamber_gas
                .get(&1)
                .map(|g| g.temp_k)
                .unwrap_or(T_AIR_K);
            g_peak_t = g_peak_t.max(t_now);
        }
        let gp_crush = g_gas.get_telemetry().volumes[0].pressure_kpa;
        println!(
            "[#1/#5 Polytropic Gas GPU] P: {gp0:.2} -> {gp_crush:.2} kPa | peak_T={g_peak_t:.2}K (+{:.2}K)",
            g_peak_t - T_AIR_K
        );
        assert!(
            g_peak_t > T_AIR_K + 0.5 && gp_crush > gp0 + 1.5,
            "GPU per-substep sealed gas must adiabatically heat & pressurize (T={g_peak_t:.2}K, P={gp0:.2}->{gp_crush:.2}kPa)"
        );

        // GPU #6: Quasi-Static vs True-Time Dynamics benchmark + live toggle
        let mut cant_gpu = cant_qs.clone();
        cant_gpu.weights[0].enabled = true;
        let mut cant_gpu_dyn = cant_gpu.clone();
        cant_gpu_dyn.sim_settings.true_time_dynamics = true;

        let mut g_qs = GpuInflatableSolver::new(ctx.clone(), &cant_gpu);
        let mut g_qs_ms = 0.0;
        for _ in 0..40 {
            g_qs.step_sync(1.0 / 60.0, 18, 2, vis);
            g_qs_ms += g_qs.last_step_ms;
        }
        let g_qs_drop = -g_qs.get_telemetry().weights[0].lift_cm;

        // Live toggle ON without rebuilding mesh!
        g_qs.update_live_parameters(&cant_gpu_dyn);
        let mut g_dyn_ms = 0.0;
        for _ in 0..40 {
            g_qs.step_sync(1.0 / 60.0, 18, 2, vis);
            g_dyn_ms += g_qs.last_step_ms;
        }
        let g_dyn_drop = -g_qs.get_telemetry().weights[0].lift_cm;
        println!(
            "[#6 True-Time Dynamics GPU] QuasiStatic: drop={g_qs_drop:.2}cm ({:.2} ms/fr) | Live-Toggled TrueTime: drop={g_dyn_drop:.2}cm ({:.2} ms/fr)",
            g_qs_ms / 40.0,
            g_dyn_ms / 40.0
        );
        assert!(
            g_qs_drop.is_finite()
                && g_dyn_drop.is_finite()
                && g_qs.get_telemetry().intersection_count == 0,
            "GPU live toggle into True-Time Dynamics must remain completely stable and intersection-free"
        );
    }
}

#[test]
fn verify_gpu_120cm_2chamber_lifting_arm_valves() {
    use crate::sim::{
        GpuInflatableSolver, RenderVisualParams, ValveAction,
        compute_chamber_overlap_liters_for_positions,
    };

    // Keep samples/lifting_arm_120cm.json synced with the canonical preset & verify JSON round-trip
    let canonical = create_lifting_arm_120cm_preset();
    let sample_path = "samples/lifting_arm_120cm.json";
    if !std::path::Path::new(sample_path).exists() || std::env::var("UPDATE_ARM_SAMPLE").is_ok() {
        let json = serde_json::to_string_pretty(&canonical).expect("serialize lifting_arm_120cm");
        std::fs::write(sample_path, json).expect("write samples/lifting_arm_120cm.json");
    }
    let mut proj = if std::env::var("ARM_VARIANT").as_deref() == Ok("modelB") {
        crate::model::presets::create_lifting_arm_120cm_with_params(10.0, 34.0, 24.0, 46.0)
    } else if std::env::var("ARM_VARIANT").as_deref() == Ok("unretuned") {
        crate::model::presets::create_lifting_arm_120cm_with_params(22.0, 28.0, 20.0, 52.0)
    } else if std::env::var("ARM_VARIANT").as_deref() == Ok("custom_50cm") {
        let r = std::env::var("ARM50_RADIUS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(7.5);
        let m = std::env::var("ARM50_MITER")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(22.0);
        let l = std::env::var("ARM50_LENS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(19.0);
        let p1 = std::env::var("ARM50_P1")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(24.0);
        let rp = std::env::var("ARM50_RES_P")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(62.0);
        crate::model::presets::create_lifting_arm_50cm_with_params(r, m, l, p1, rp)
    } else {
        let raw =
            std::fs::read_to_string(sample_path).expect("read samples/lifting_arm_120cm.json");
        parse_project_json(&raw).expect("parse samples/lifting_arm_120cm.json")
    };
    if let Ok(res_str) = std::env::var("ARM_MESH_RES_CM")
        && let Ok(res_cm) = res_str.parse::<f64>()
    {
        proj.sim_settings.mesh_resolution_cm = res_cm;
    }
    if std::env::var("ARM_TRUE_TIME").is_ok() {
        proj.sim_settings.true_time_dynamics = true;
    }
    assert!(
        !proj.sim_settings.floor_enabled,
        "1.2m lifting arm must run free-hanging with floor_enabled=false"
    );
    let substeps: usize = std::env::var("ARM_SUBSTEPS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(24);
    let iters: usize = std::env::var("ARM_ITERS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(2);
    let down_f: usize = std::env::var("ARM_DOWN_F")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(180);
    let inf_f: usize = std::env::var("ARM_INF_F")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(180);
    let hold_f: usize = std::env::var("ARM_HOLD_F")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(120);
    let stride: usize = std::env::var("ARM_STRIDE")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(6);
    let skip_assert = std::env::var("ARM_SKIP_ASSERT").is_ok();
    let eq_mode = std::env::var("ARM_EQ_MODE").is_ok();
    assert_eq!(proj.chambers.len(), 2);
    assert_eq!(proj.weights.len(), 1);
    assert!((proj.weights[0].mass_kg - 2.0).abs() < 1e-6);

    let Some(ctx) = crate::tests::test_gpu() else {
        eprintln!("[GPU test] Skipping: no headless wgpu adapter available");
        return;
    };

    let vis = RenderVisualParams::default();
    let mut gpu = GpuInflatableSolver::new(ctx, &proj);
    let init_isects = count_non_adjacent_tri_intersections(&gpu.mesh, &gpu.mesh.init_positions);
    println!(
        "[1.2m Lifting Arm Init] res={:.2}cm (clamped={}) verts={} tris={} stitches={} substeps={substeps} iters={iters} init_isects={init_isects}",
        gpu.mesh.effective_resolution_cm,
        gpu.mesh.was_resolution_clamped,
        gpu.mesh.num_vertices,
        gpu.mesh.num_triangles,
        gpu.mesh.seam_stitches.len(),
    );
    assert_eq!(
        init_isects, 0,
        "1.2m lifting arm must initialize with 0 intersections"
    );

    let anim_dir = std::env::var("EXPORT_ARM_ANIM_DIR").ok();
    let mut anim_frames: Vec<serde_json::Value> = Vec::new();
    let mut record_anim = |phase: &str, valve2: &str, gpu: &GpuInflatableSolver| {
        if anim_dir.is_none() {
            return;
        }
        let tel = gpu.get_telemetry();
        let pos = gpu.readback_positions();
        let wc = gpu
            .weight_centroids_3d()
            .first()
            .copied()
            .unwrap_or([0.0; 3]);
        // Round to 0.1 mm for compact animation export
        let pos_mm: Vec<f64> = pos
            .iter()
            .map(|&v| (v * 10000.0).round() / 10000.0)
            .collect();
        anim_frames.push(serde_json::json!({
            "t": (tel.sim_time_s * 1000.0).round() / 1000.0,
            "phase": phase,
            "valve2": valve2,
            "p1_kpa": (tel.volumes[0].pressure_kpa * 10.0).round() / 10.0,
            "v1_l": (tel.volumes[0].volume_liters * 100.0).round() / 100.0,
            "p2_kpa": (tel.volumes[1].pressure_kpa * 10.0).round() / 10.0,
            "v2_l": (tel.volumes[1].volume_liters * 100.0).round() / 100.0,
            "lift_cm": (tel.weights[0].lift_cm * 100.0).round() / 100.0,
            "tip_cm": [
                (wc[0] * 1000.0).round() / 10.0,
                (wc[1] * 1000.0).round() / 10.0,
                (wc[2] * 1000.0).round() / 10.0,
            ],
            "cloth_sf": (tel.cloth_safety_factor * 100.0).round() / 100.0,
            "seam_sf": (tel.seam_safety_factor * 100.0).round() / 100.0,
            "isects": tel.intersection_count,
            "pos": pos_mm,
        }));
    };

    let abort_isects = (gpu.mesh.num_triangles / 15).clamp(150, 1200);
    let mut lift_hist: std::collections::VecDeque<f64> =
        std::collections::VecDeque::with_capacity(128);
    let push_vel = |hist: &mut std::collections::VecDeque<f64>, lift: f64| -> f64 {
        let v = if hist.len() >= 120 {
            (lift - hist.front().copied().unwrap_or(lift)) * 0.5
        } else {
            99.0
        };
        if hist.len() >= 120 {
            hist.pop_front();
        }
        hist.push_back(lift);
        v
    };

    // Phase 1: Natural DOWN (Chamber 1 pressurized, Valve 2 vented to atmosphere)
    gpu.set_chamber_valve(2, ValveAction::Vent);
    lift_hist.clear();
    let mut steady_f = 0usize;
    let mut vel_d1 = 0.0_f64;
    let max_d1 = if eq_mode { 1080 } else { down_f };
    for f in 1..=max_d1 {
        gpu.step_sync(1.0 / 60.0, substeps, iters, vis);
        let tel = gpu.get_telemetry();
        vel_d1 = push_vel(&mut lift_hist, tel.weights[0].lift_cm);
        if eq_mode && f % 300 == 0 {
            println!(
                "    [P1 t={:4.1}s] lift={:+6.2}cm v={:+5.2}cm/s P1={:4.1} P2={:4.1} isect={} bt={}",
                tel.sim_time_s,
                tel.weights[0].lift_cm,
                vel_d1,
                tel.volumes[0].pressure_kpa,
                tel.volumes[1].pressure_kpa,
                tel.intersection_count,
                tel.backtrack_count
            );
        }
        if f % stride == 0 {
            record_anim("1. Natural Bend DOWN", "VENT", &gpu);
            if !eq_mode {
                assert!(
                    tel.intersection_count < abort_isects,
                    "Phase 1 early abort at f={f}: intersections={}",
                    tel.intersection_count
                );
            }
        }
        if eq_mode && f >= 360 {
            if vel_d1.abs() < 0.20 {
                steady_f += 1;
                if steady_f >= 90 {
                    break;
                }
            } else {
                steady_f = 0;
            }
        }
    }
    let pos_d1 = gpu.readback_positions();
    let tel_d1 = gpu.get_telemetry();
    let lift_d1 = tel_d1.weights[0].lift_cm;
    let isect_d1 = count_non_adjacent_tri_intersections(&gpu.mesh, &pos_d1);
    let ov_d1 = compute_chamber_overlap_liters_for_positions(&gpu.mesh, &pos_d1);
    let tz_d1 = gpu.weight_centroids_3d()[0][2] * 100.0;
    println!(
        "  [Phase 1 DOWN1 t={:.1}s] lift={lift_d1:+.2}cm (v={vel_d1:+.2}cm/s) P1={:.1}kPa P2={:.1}kPa isect={isect_d1} ov={ov_d1:.4}L SF={:.2}/{:.2} bt={}",
        tel_d1.sim_time_s,
        tel_d1.volumes[0].pressure_kpa,
        tel_d1.volumes[1].pressure_kpa,
        tel_d1.cloth_safety_factor,
        tel_d1.seam_safety_factor,
        tel_d1.backtrack_count
    );

    // Phase 2: Actuate Valve 2 = Inflate -> lifts 2 kg UP!
    gpu.set_chamber_valve(2, ValveAction::Inflate);
    let p2_inf_f = if eq_mode { 300 } else { inf_f };
    for f in 1..=p2_inf_f {
        gpu.step_sync(1.0 / 60.0, substeps, iters, vis);
        if f % stride == 0 {
            record_anim("2. Valve 2 INFLATE (Lifting 2 kg)", "INFLATE", &gpu);
            let isc = gpu.get_telemetry().intersection_count;
            if !eq_mode {
                assert!(
                    isc < abort_isects,
                    "Phase 2 early abort at f={f}: intersections={isc}"
                );
            }
        }
    }

    // Phase 3: Valve 2 = Closed -> HOLD 2 kg weight UP to equilibrium!
    gpu.set_chamber_valve(2, ValveAction::Closed);
    lift_hist.clear();
    steady_f = 0;
    let mut vel_u1 = 0.0_f64;
    let max_u1 = if eq_mode { 2100 } else { hold_f };
    for f in 1..=max_u1 {
        gpu.step_sync(1.0 / 60.0, substeps, iters, vis);
        let tel = gpu.get_telemetry();
        vel_u1 = push_vel(&mut lift_hist, tel.weights[0].lift_cm);
        if eq_mode && f % 300 == 0 {
            println!(
                "    [P3 t={:4.1}s] lift={:+6.2}cm v={:+5.2}cm/s P1={:4.1} P2={:4.1} isect={} bt={}",
                tel.sim_time_s,
                tel.weights[0].lift_cm,
                vel_u1,
                tel.volumes[0].pressure_kpa,
                tel.volumes[1].pressure_kpa,
                tel.intersection_count,
                tel.backtrack_count
            );
        }
        if f % stride == 0 {
            record_anim("3. Valve 2 CLOSED (Holding 2 kg UP)", "CLOSED", &gpu);
        }
        if eq_mode && f >= 360 {
            if vel_u1.abs() < 0.20 {
                steady_f += 1;
                if steady_f >= 90 {
                    break;
                }
            } else {
                steady_f = 0;
            }
        }
    }
    let pos_u1 = gpu.readback_positions();
    let tel_u1 = gpu.get_telemetry();
    let lift_u1 = tel_u1.weights[0].lift_cm;
    let isect_u1 = count_non_adjacent_tri_intersections(&gpu.mesh, &pos_u1);
    let ov_u1 = compute_chamber_overlap_liters_for_positions(&gpu.mesh, &pos_u1);
    let tz_u1 = gpu.weight_centroids_3d()[0][2] * 100.0;
    println!(
        "  [Phase 3 UP1   t={:.1}s] lift={lift_u1:+.2}cm (v={vel_u1:+.2}cm/s) P1={:.1}kPa P2={:.1}kPa isect={isect_u1} ov={ov_u1:.4}L SF={:.2}/{:.2} bt={}",
        tel_u1.sim_time_s,
        tel_u1.volumes[0].pressure_kpa,
        tel_u1.volumes[1].pressure_kpa,
        tel_u1.cloth_safety_factor,
        tel_u1.seam_safety_factor,
        tel_u1.backtrack_count
    );

    // Phase 4: Valve 2 = Vent -> Lower 2 kg weight BACK DOWN to equilibrium!
    gpu.set_chamber_valve(2, ValveAction::Vent);
    lift_hist.clear();
    steady_f = 0;
    let mut vel_d2 = 0.0_f64;
    let max_d2 = if eq_mode { 1500 } else { down_f };
    for f in 1..=max_d2 {
        gpu.step_sync(1.0 / 60.0, substeps, iters, vis);
        let tel = gpu.get_telemetry();
        vel_d2 = push_vel(&mut lift_hist, tel.weights[0].lift_cm);
        if eq_mode && f % 300 == 0 {
            println!(
                "    [P4 t={:4.1}s] lift={:+6.2}cm v={:+5.2}cm/s P1={:4.1} P2={:4.1} isect={} bt={}",
                tel.sim_time_s,
                tel.weights[0].lift_cm,
                vel_d2,
                tel.volumes[0].pressure_kpa,
                tel.volumes[1].pressure_kpa,
                tel.intersection_count,
                tel.backtrack_count
            );
        }
        if f % stride == 0 {
            record_anim("4. Valve 2 VENT (Lowering 2 kg)", "VENT", &gpu);
            if !eq_mode {
                assert!(
                    tel.intersection_count < abort_isects,
                    "Phase 4 early abort at f={f}: intersections={}",
                    tel.intersection_count
                );
            }
        }
        if eq_mode && f >= 360 {
            if vel_d2.abs() < 0.20 {
                steady_f += 1;
                if steady_f >= 90 {
                    break;
                }
            } else {
                steady_f = 0;
            }
        }
    }
    let pos_d2 = gpu.readback_positions();
    let tel_d2 = gpu.get_telemetry();
    let lift_d2 = tel_d2.weights[0].lift_cm;
    let isect_d2 = count_non_adjacent_tri_intersections(&gpu.mesh, &pos_d2);
    let ov_d2 = compute_chamber_overlap_liters_for_positions(&gpu.mesh, &pos_d2);
    println!(
        "  [Phase 4 DOWN2 t={:.1}s] lift={lift_d2:+.2}cm (v={vel_d2:+.2}cm/s) P1={:.1}kPa P2={:.1}kPa isect={isect_d2} ov={ov_d2:.4}L SF={:.2}/{:.2} bt={}",
        tel_d2.sim_time_s,
        tel_d2.volumes[0].pressure_kpa,
        tel_d2.volumes[1].pressure_kpa,
        tel_d2.cloth_safety_factor,
        tel_d2.seam_safety_factor,
        tel_d2.backtrack_count
    );

    // Phase 5-6: Cycle 2 (skipped in single-cycle full-equilibrium mode)
    let (lift_u2, isect_u2, ov_u2, tz_u2, tel_u2) = if eq_mode {
        (lift_u1, isect_u1, ov_u1, tz_u1, tel_u1.clone())
    } else {
        gpu.set_chamber_valve(2, ValveAction::Inflate);
        for f in 1..=inf_f {
            gpu.step_sync(1.0 / 60.0, substeps, iters, vis);
            if f % stride == 0 {
                record_anim("5. Valve 2 INFLATE (Cycle 2 Lift)", "INFLATE", &gpu);
                let isc = gpu.get_telemetry().intersection_count;
                assert!(
                    isc < abort_isects,
                    "Phase 5 early abort at f={f}: intersections={isc}"
                );
            }
        }
        gpu.set_chamber_valve(2, ValveAction::Closed);
        lift_hist.clear();
        let mut vel_u2 = 0.0_f64;
        for f in 1..=hold_f {
            gpu.step_sync(1.0 / 60.0, substeps, iters, vis);
            vel_u2 = push_vel(&mut lift_hist, gpu.get_telemetry().weights[0].lift_cm);
            if f % stride == 0 {
                record_anim("6. Valve 2 CLOSED (Cycle 2 Hold)", "CLOSED", &gpu);
            }
        }
        let pos_u2 = gpu.readback_positions();
        let tel_u2 = gpu.get_telemetry();
        let lift_u2 = tel_u2.weights[0].lift_cm;
        let isect_u2 = count_non_adjacent_tri_intersections(&gpu.mesh, &pos_u2);
        let ov_u2 = compute_chamber_overlap_liters_for_positions(&gpu.mesh, &pos_u2);
        let tz_u2 = gpu.weight_centroids_3d()[0][2] * 100.0;
        println!(
            "  [Phase 6 UP2   t={:.1}s] lift={lift_u2:+.2}cm (v={vel_u2:+.2}cm/s) P1={:.1}kPa P2={:.1}kPa isect={isect_u2} ov={ov_u2:.4}L SF={:.2}/{:.2} bt={}",
            tel_u2.sim_time_s,
            tel_u2.volumes[0].pressure_kpa,
            tel_u2.volumes[1].pressure_kpa,
            tel_u2.cloth_safety_factor,
            tel_u2.seam_safety_factor,
            tel_u2.backtrack_count
        );
        (lift_u2, isect_u2, ov_u2, tz_u2, tel_u2)
    };

    println!(
        "[1.2m Lifting Arm 2kg GPU] DOWN1={lift_d1:+.1}cm (isect={isect_d1} ov={ov_d1:.4}L) -> UP1={lift_u1:+.1}cm (isect={isect_u1} ov={ov_u1:.4}L SF={:.2}/{:.2}) -> DOWN2={lift_d2:+.1}cm (isect={isect_d2}) -> UP2={lift_u2:+.1}cm (isect={isect_u2} ov={ov_u2:.4}L SF={:.2}/{:.2}) | max|z|={:.2}cm",
        tel_u1.cloth_safety_factor,
        tel_u1.seam_safety_factor,
        tel_u2.cloth_safety_factor,
        tel_u2.seam_safety_factor,
        tz_d1.abs().max(tz_u1.abs()).max(tz_u2.abs()),
    );

    if let Some(dir) = anim_dir {
        std::fs::create_dir_all(&dir).expect("create anim export dir");
        let tri_piece: Vec<usize> = gpu.mesh.tri_piece_idx.clone();
        let piece_is_base: Vec<bool> = proj
            .pieces
            .iter()
            .map(|p| p.is_base == Some(true))
            .collect();
        let meta = serde_json::json!({
            "mesh_res_cm": gpu.mesh.effective_resolution_cm,
            "num_verts": gpu.mesh.num_vertices,
            "num_tris": gpu.mesh.num_triangles,
            "triangles": gpu.mesh.triangles,
            "tri_chamber_in": gpu.mesh.tri_chamber_in,
            "tri_chamber_out": gpu.mesh.tri_chamber_out,
            "tri_piece_idx": tri_piece,
            "piece_is_base": piece_is_base,
            "frames": anim_frames,
        });
        let out_path = format!("{dir}/lifting_arm_anim_data.json");
        std::fs::write(&out_path, serde_json::to_string(&meta).unwrap()).expect("write anim data");
        println!(
            "[Anim Export] Wrote {} frames to {out_path}",
            anim_frames.len()
        );
    }

    if skip_assert {
        return;
    }
    assert!(
        lift_d1 < -3.0,
        "Chamber 1 must naturally bend DOWN (< -3 cm), got {lift_d1:+.1} cm"
    );
    assert!(
        lift_u1 > 5.0,
        "Chamber 2 must lift 2 kg weight UP past horizontal (> +5 cm), got {lift_u1:+.1} cm"
    );
    assert!(
        lift_u1 - lift_d1 > 10.0,
        "Total vertical lifting stroke must exceed 10 cm, got {:.1} cm",
        lift_u1 - lift_d1
    );
    assert!(
        lift_d2 < -3.0,
        "Venting Valve 2 must lower 2 kg weight back DOWN (< -3 cm), got {lift_d2:+.1} cm"
    );
    assert!(
        lift_u2 > 4.0,
        "Re-inflating Valve 2 must repeatably lift 2 kg UP (> +4 cm), got {lift_u2:+.1} cm"
    );
    assert!(
        isect_u1 <= 2 && isect_u2 <= 2,
        "Lifted arm must have <= 2 grazing intersections (got {isect_u1}, {isect_u2})"
    );
    assert!(
        isect_d1 < 25 && isect_d2 < 25,
        "Vented arm intersections must stay minimal (got {isect_d1}, {isect_d2})"
    );
    assert!(
        ov_d1 < 0.03 && ov_u1 < 0.01 && ov_d2 < 0.03 && ov_u2 < 0.01,
        "Chamber overlap must stay ~0 L"
    );
    assert!(
        tz_d1.abs() < 2.5 && tz_u1.abs() < 2.5 && tz_u2.abs() < 2.5,
        "Actuation must stay planar in Y (|z| < 2.5 cm)"
    );
}

#[test]
fn verify_lifting_arm_model_a_and_b_samples_roundtrip() {
    let model_a =
        crate::model::presets::create_lifting_arm_120cm_with_params(22.0, 28.0, 20.0, 52.0);
    let model_b =
        crate::model::presets::create_lifting_arm_120cm_with_params(10.0, 34.0, 24.0, 46.0);
    let model_a50 =
        crate::model::presets::create_lifting_arm_50cm_with_params(7.5, 22.0, 19.0, 20.0, 48.0);
    let model_b50 =
        crate::model::presets::create_lifting_arm_50cm_with_params(7.5, 10.0, 23.0, 20.0, 46.0);

    for (path, proj) in [
        ("samples/lifting_arm_120cm.json", &model_a),
        ("samples/lifting_arm_120cm_modelA_22deg.json", &model_a),
        ("samples/lifting_arm_120cm_modelB_10deg.json", &model_b),
        ("samples/lifting_arm_50cm_modelA_22deg.json", &model_a50),
        ("samples/lifting_arm_50cm_modelB_10deg.json", &model_b50),
    ] {
        if !std::path::Path::new(path).exists() || std::env::var("UPDATE_ARM_SAMPLE").is_ok() {
            let json = serde_json::to_string_pretty(proj).expect("serialize lifting arm sample");
            std::fs::write(path, json).expect("write lifting arm sample");
        }
        let raw = std::fs::read_to_string(path).expect("read lifting arm sample");
        let parsed = parse_project_json(&raw).expect("parse lifting arm sample");
        assert!(!parsed.sim_settings.floor_enabled);
        assert!(parsed.sim_settings.true_time_dynamics);
        assert_eq!(parsed.chambers.len(), 2);
        assert_eq!(parsed.weights.len(), 1);
        let mesh = crate::sim::mesher::build_sim_mesh(&parsed);
        let init_isects = count_non_adjacent_tri_intersections(&mesh, &mesh.init_positions);
        assert_eq!(
            init_isects, 0,
            "{path} must initialize with 0 intersections"
        );
    }
}

/// Computes exact compactly nested 2D layouts for both 1.2 m lifting arm models
/// (Model A ±22°/28cm and Model B ±10°/34cm):
/// - Full single-roll 1:1 SVG & DXF (`<= 780 mm` wide, fits both 841 mm A0 & 914 mm 36" rolls)
/// - 2-sheet ISO A0 1:1 SVGs (`<= 841 x 1189 mm` each, zero piece overlaps)
///
/// Run with `EXPORT_PLOT_FILES=1` to write the files into `samples/plotting/`.
#[test]
fn verify_lifting_arm_plotting_exports() {
    use crate::model::geometry::{compute_piece_cut_outline, get_cut_outline_bounds};
    use crate::model::plotter::{export_project_to_dxf, export_project_to_svg};

    fn piece_cut_bounds(proj: &InflatableProject, id: &str) -> (usize, PieceBounds) {
        let idx = proj
            .pieces
            .iter()
            .position(|p| p.id == id)
            .unwrap_or_else(|| panic!("missing piece id '{id}'"));
        let cut = compute_piece_cut_outline(&proj.pieces[idx], proj);
        (idx, get_cut_outline_bounds(&cut))
    }

    fn place_piece(
        proj: &mut InflatableProject,
        id: &str,
        left_cm: f64,
        bottom_cm: f64,
    ) -> (f64, f64, f64, f64) {
        let (idx, cb) = piece_cut_bounds(proj, id);
        proj.pieces[idx].offset_x = left_cm - cb.min_x;
        proj.pieces[idx].offset_y = bottom_cm - cb.min_y;
        (
            left_cm,
            bottom_cm,
            left_cm + cb.width,
            bottom_cm + cb.height,
        )
    }

    fn assert_no_overlaps(proj: &InflatableProject, label: &str) {
        let boxes: Vec<(String, f64, f64, f64, f64)> = proj
            .pieces
            .iter()
            .map(|p| {
                let cut = compute_piece_cut_outline(p, proj);
                let cb = get_cut_outline_bounds(&cut);
                (
                    p.id.clone(),
                    p.offset_x + cb.min_x,
                    p.offset_y + cb.min_y,
                    p.offset_x + cb.max_x,
                    p.offset_y + cb.max_y,
                )
            })
            .collect();
        for i in 0..boxes.len() {
            for j in (i + 1)..boxes.len() {
                let a = &boxes[i];
                let b = &boxes[j];
                let overlap_x = a.1 < b.3 - 1e-6 && b.1 < a.3 - 1e-6;
                let overlap_y = a.2 < b.4 - 1e-6 && b.2 < a.4 - 1e-6;
                assert!(
                    !(overlap_x && overlap_y),
                    "[{label}] cut outlines overlap between {} ({:.1}..{:.1}, {:.1}..{:.1}) and {} ({:.1}..{:.1}, {:.1}..{:.1})",
                    a.0,
                    a.1,
                    a.3,
                    a.2,
                    a.4,
                    b.0,
                    b.1,
                    b.3,
                    b.2,
                    b.4
                );
            }
        }
    }

    fn parse_svg_dims_mm(svg: &str) -> (f64, f64) {
        let w_start = svg.find("width=\"").expect("svg width") + 7;
        let w_end = svg[w_start..].find("mm\"").expect("svg width mm") + w_start;
        let h_start = svg.find("height=\"").expect("svg height") + 8;
        let h_end = svg[h_start..].find("mm\"").expect("svg height mm") + h_start;
        (
            svg[w_start..w_end].parse::<f64>().unwrap(),
            svg[h_start..h_end].parse::<f64>().unwrap(),
        )
    }

    /// Prepares a fabrication-ready plotting clone from a simulation project:
    /// 1. Merges `arm_root_collar` seamlessly onto `arm_prox_tube` (adds dashed sleeve depth line).
    /// 2. Merges `arm_prox_wall` + `arm_dist_wall` into 1 symmetric folded oval (eliminates seam S6).
    /// 3. Adds Option C axially-aligned 35° lay-flat Ø2.0 cm bladder hose ports:
    ///    - Elliptical 2.0 x 3.5 cm cutouts on Proximal Tube (C1) & Bellows Lens (C2)
    ///    - Two 35° cosine-mitered Ø2.0 cm fabric pass-through sleeves (0.8 cm seam allowance)
    ///    - Two 5.6 x 7.1 cm oval doubler reinforcement patches (doubles ellipse-tip tear resistance)
    /// 4. Remaps all seams with distinct white-paper-friendly colors.
    fn prepare_option_c_plotting_project(proj: &mut InflatableProject) {
        // --- 1. Merge Root Collar into Proximal Tube ---
        let mut collar_len = 0.0_f64;
        let mut collar_w = 0.0_f64;
        if let Some(collar_idx) = proj.pieces.iter().position(|p| p.id == "arm_root_collar") {
            let collar_b = get_piece_bounds(&proj.pieces[collar_idx]);
            collar_len = collar_b.height;
            collar_w = collar_b.width;
            proj.pieces.remove(collar_idx);

            let prox = proj
                .pieces
                .iter_mut()
                .find(|p| p.id == "arm_prox_tube")
                .expect("missing arm_prox_tube");
            for v in &mut prox.vertices {
                if v.y > 0.5 {
                    v.y += collar_len;
                }
            }
            prox.name = format!("Proximal Tube + {:.0}cm Root Sleeve", collar_len);
            prox.internal_lines.push(InternalSewLine {
                id: "mount_sleeve_ref".into(),
                name: format!("Rigid Mount Depth ({:.0} cm)", collar_len),
                points: vec![Vec2::new(0.0, collar_len), Vec2::new(collar_w, collar_len)],
                closed: false,
                point_anchors: Vec::new(),
                is_fold_line: false,
            });
        }

        // --- 2. Merge Proximal & Distal Pocket Walls into 1 Folded Symmetric Oval ---
        if let Some(pwall_idx) = proj.pieces.iter().position(|p| p.id == "arm_prox_wall") {
            let pwall = proj.pieces.remove(pwall_idx);
            if let Some(dwall_idx) = proj.pieces.iter().position(|p| p.id == "arm_dist_wall") {
                proj.pieces.remove(dwall_idx);
            }
            // Original pwall vertices: [0]=(-z,0), [1]=(+z,0), [2..]=arc from (+z,0) to (-z,0) with y>0
            let z_h = pwall.vertices[1].x.abs();
            let top_arc: Vec<(f64, f64)> = pwall.vertices[2..].iter().map(|v| (v.x, v.y)).collect();
            let mut oval_verts = Vec::with_capacity(top_arc.len() * 2 + 2);
            // Anchor 0 at (+z_h, 0): side 0 = top arc (+z_h -> -z_h, y>0, CCW, Proximal 3-Way)
            oval_verts.push(PatternVertex {
                id: "fw_0".into(),
                x: z_h,
                y: 0.0,
                is_anchor: true,
            });
            for (i, &(x, y)) in top_arc.iter().enumerate() {
                oval_verts.push(PatternVertex {
                    id: format!("fw_t{i}"),
                    x,
                    y,
                    is_anchor: false,
                });
            }
            // Anchor 1 at (-z_h, 0): side 1 = bottom mirrored arc (-z_h -> +z_h, y<0, CCW, Distal 3-Way)
            oval_verts.push(PatternVertex {
                id: "fw_1".into(),
                x: -z_h,
                y: 0.0,
                is_anchor: true,
            });
            for (i, &(x, y)) in top_arc.iter().rev().enumerate() {
                oval_verts.push(PatternVertex {
                    id: format!("fw_b{i}"),
                    x,
                    y: -y,
                    is_anchor: false,
                });
            }
            proj.pieces.push(PatternPiece {
                id: "arm_pocket_wall_folded".into(),
                name: "Folded Pocket Wall (C2/C1, 1 pc)".into(),
                offset_x: 0.0,
                offset_y: 0.0,
                vertices: oval_verts,
                holes: None,
                internal_lines: vec![InternalSewLine {
                    id: "pocket_fold_crease".into(),
                    name: "Fold Crease (No Seam)".into(),
                    points: vec![Vec2::new(-z_h, 0.0), Vec2::new(z_h, 0.0)],
                    closed: false,
                    point_anchors: Vec::new(),
                    is_fold_line: false,
                }],
                chamber_in: Some(2),
                chamber_out: Some(1),
                parametric: ParametricMeta::Polygon,
                symmetry_link: None,
                self_symmetry: None,
                init3d: None,
                bend_role: None,
                is_base: None,
                grain_angle_deg: None,
                seam_allowance_cm: None,
                side_seam_allowance_cm: std::collections::BTreeMap::new(),
                material_override: None,
                patch_link: None,
            });
        }

        // --- 3. Add Option C 35° Lay-Flat Ø2.0 cm Elliptical Ports, Sleeves & Doubler Patches ---
        let port_r = 1.0_f64; // Ø2.0 cm
        let angle_deg = 35.0_f64;
        let sin_a = angle_deg.to_radians().sin();
        let cot_a = 1.0 / angle_deg.to_radians().tan();
        let a_cm = port_r / sin_a; // 1.743 cm axial semi-axis (3.49 cm total length)
        let b_cm = port_r; // 1.000 cm circumferential semi-axis (2.00 cm width)
        let h_segs = 28usize;

        let make_ellipse_hole = |id: &str, name: &str, cx: f64, cy: f64| -> PatternHole {
            let mut verts = Vec::with_capacity(h_segs);
            for i in 0..h_segs {
                let th = 2.0 * std::f64::consts::PI * (i as f64) / (h_segs as f64);
                verts.push(PatternVertex {
                    id: format!("{id}_v{i}"),
                    x: cx + b_cm * th.sin(),
                    y: cy - a_cm * th.cos(),
                    is_anchor: i == 0,
                });
            }
            PatternHole {
                id: id.into(),
                name: name.into(),
                vertices: verts,
                symmetry_link: None,
            }
        };

        // C1 elliptical port hole on Proximal Tube (lower flank th=140° = back_arc + 0.30*pocket_arc,
        // keeping >= 1.0 cm clearance above rigid collar and below 3-way miter seam)
        let c1_hole_side_idx = {
            let prox = proj
                .pieces
                .iter_mut()
                .find(|p| p.id == "arm_prox_tube")
                .unwrap();
            let outer_anchors = prox.vertices.iter().filter(|v| v.is_anchor).count();
            let x_c1 = collar_w * (220.0 / 360.0); // 140° from top (+40° off dead-bottom underside)
            // Find miter y at x_c1 by interpolating nearest top-boundary vertices
            let y_miter_at_x = prox
                .vertices
                .iter()
                .filter(|v| v.y > collar_len + 0.5)
                .min_by(|a, b| (a.x - x_c1).abs().total_cmp(&(b.x - x_c1).abs()))
                .map(|v| v.y)
                .unwrap_or(collar_len + 6.0);
            let y_c1 = collar_len + 0.48 * (y_miter_at_x - collar_len);
            prox.holes = Some(vec![make_ellipse_hole(
                "c1_port_hole",
                "C1 Ø2cm 35° Port Hole",
                x_c1,
                y_c1,
            )]);
            prox.side_seam_allowance_cm.insert(outer_anchors, 0.7);
            outer_anchors
        };

        // C2 elliptical port hole on Bottom Lifting Bellows Lens (proximal underside belly x=0, y=-0.22*lens_h)
        let c2_hole_side_idx = {
            let lens = proj
                .pieces
                .iter_mut()
                .find(|p| p.id == "arm_bottom_lens")
                .unwrap();
            let outer_anchors = lens.vertices.iter().filter(|v| v.is_anchor).count();
            let lb = get_piece_bounds(lens);
            let y_c2 = -lb.height * 0.22;
            lens.holes = Some(vec![make_ellipse_hole(
                "c2_port_hole",
                "C2 Ø2cm 35° Port Hole",
                0.0,
                y_c2,
            )]);
            lens.side_seam_allowance_cm.insert(outer_anchors, 0.7);
            outer_anchors
        };

        // Helper for 35° cosine-mitered Ø2.0 cm sleeve (exact perimeter match to 2.0 x 3.5 cm ellipse!)
        let make_mitered_sleeve = |id: &str, name: &str, ch: i32| -> PatternPiece {
            let c_port = 2.0 * std::f64::consts::PI * port_r;
            let short_len = 6.0_f64;
            let top_y = short_len + 2.0 * port_r * cot_a;
            let mut verts = Vec::with_capacity(h_segs + 3);
            for i in 0..=h_segs {
                let th = 2.0 * std::f64::consts::PI * (i as f64) / (h_segs as f64);
                let dy = port_r * cot_a * (1.0 - th.cos());
                verts.push(PatternVertex {
                    id: format!("{id}_b{i}"),
                    x: c_port * (i as f64) / (h_segs as f64),
                    y: dy,
                    is_anchor: i == 0 || i == h_segs,
                });
            }
            verts.push(PatternVertex {
                id: format!("{id}_tr"),
                x: c_port,
                y: top_y,
                is_anchor: true,
            });
            verts.push(PatternVertex {
                id: format!("{id}_tl"),
                x: 0.0,
                y: top_y,
                is_anchor: true,
            });
            PatternPiece {
                id: id.into(),
                name: name.into(),
                offset_x: 0.0,
                offset_y: 0.0,
                vertices: verts,
                holes: None,
                internal_lines: Vec::new(),
                chamber_in: Some(ch),
                chamber_out: None,
                parametric: ParametricMeta::Polygon,
                symmetry_link: None,
                self_symmetry: None,
                init3d: None,
                bend_role: None,
                is_base: None,
                grain_angle_deg: None,
                seam_allowance_cm: Some(0.8),
                side_seam_allowance_cm: std::collections::BTreeMap::new(),
                material_override: None,
                patch_link: None,
            }
        };

        // Helper for oval Doubler Reinforcement Patch (2.0 cm border around the 2.0 x 3.5 cm ellipse)
        let make_doubler_patch = |id: &str, name: &str| -> PatternPiece {
            let pad = 1.8_f64; // 1.8 cm reinforcement ring -> 5.6 x 7.1 cm oval patch
            let mut verts = Vec::with_capacity(h_segs);
            for i in 0..h_segs {
                let th = 2.0 * std::f64::consts::PI * (i as f64) / (h_segs as f64);
                verts.push(PatternVertex {
                    id: format!("{id}_o{i}"),
                    x: (b_cm + pad) * th.sin(),
                    y: -(a_cm + pad) * th.cos(),
                    is_anchor: i == 0,
                });
            }
            let mut side_sa = std::collections::BTreeMap::new();
            side_sa.insert(0, 0.0); // Outer oval cut directly on line (sewn/welded flat to wall)
            side_sa.insert(1, 0.7); // Inner ellipse matches 0.7 cm relief-tab allowance
            PatternPiece {
                id: id.into(),
                name: name.into(),
                offset_x: 0.0,
                offset_y: 0.0,
                vertices: verts,
                holes: Some(vec![make_ellipse_hole(
                    &format!("{id}_hole"),
                    "Doubler Inner Port",
                    0.0,
                    0.0,
                )]),
                internal_lines: Vec::new(),
                chamber_in: None,
                chamber_out: None,
                parametric: ParametricMeta::Polygon,
                symmetry_link: None,
                self_symmetry: None,
                init3d: None,
                bend_role: None,
                is_base: None,
                grain_angle_deg: None,
                seam_allowance_cm: Some(0.0),
                side_seam_allowance_cm: side_sa,
                material_override: None,
                patch_link: None,
            }
        };

        proj.pieces.push(make_mitered_sleeve(
            "arm_c1_port_sleeve",
            "C1 Port Sleeve (Ø2cm 35°)",
            1,
        ));
        proj.pieces.push(make_mitered_sleeve(
            "arm_c2_port_sleeve",
            "C2 Port Sleeve (Ø2cm 35°)",
            2,
        ));
        proj.pieces.push(make_doubler_patch(
            "arm_c1_doubler",
            "C1 Port Doubler Patch",
        ));
        proj.pieces.push(make_doubler_patch(
            "arm_c2_doubler",
            "C2 Port Doubler Patch",
        ));

        // --- 4. Remap Seams (remove eliminated collar & pocket-hinge seams, add port seams) ---
        proj.seams.retain(|s| {
            s.id != "s_collar_long" && s.id != "s_collar_prox" && s.id != "s_pocket_hinge"
        });
        for seam in &mut proj.seams {
            for m in &mut seam.members {
                if m.piece_id == "arm_root_collar" {
                    m.piece_id = "arm_prox_tube".into();
                } else if m.piece_id == "arm_prox_wall" {
                    m.piece_id = "arm_pocket_wall_folded".into();
                    m.side_index = Some(0);
                } else if m.piece_id == "arm_dist_wall" {
                    m.piece_id = "arm_pocket_wall_folded".into();
                    m.side_index = Some(1);
                }
            }
        }
        // Append the 4 port sleeve seams (C1 Ring, C1 Cyl, C2 Ring, C2 Cyl)
        proj.seams.push(Seam {
            id: "s_c1_port_ring".into(),
            name: "C1 Port Ring Seam".into(),
            color: "#D97706".into(),
            lock_length: true,
            fold_hint: SeamFoldHint::Auto,
            construction: SeamConstruction::Auto,
            symmetry: crate::model::types::SeamSymmetryMode::Off,
            members: vec![
                SeamMember {
                    piece_id: "arm_prox_tube".into(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(c1_hole_side_idx),
                    internal_line_id: None,
                    reverse: false,
                },
                SeamMember {
                    piece_id: "arm_c1_port_sleeve".into(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(0),
                    internal_line_id: None,
                    reverse: true,
                },
            ],
        });
        proj.seams.push(Seam {
            id: "s_c1_port_cyl".into(),
            name: "C1 Sleeve Cylinder Seam".into(),
            color: "#B45309".into(),
            lock_length: true,
            fold_hint: SeamFoldHint::Auto,
            construction: SeamConstruction::Auto,
            symmetry: crate::model::types::SeamSymmetryMode::Off,
            members: vec![
                SeamMember {
                    piece_id: "arm_c1_port_sleeve".into(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(1),
                    internal_line_id: None,
                    reverse: false,
                },
                SeamMember {
                    piece_id: "arm_c1_port_sleeve".into(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(3),
                    internal_line_id: None,
                    reverse: true,
                },
            ],
        });
        proj.seams.push(Seam {
            id: "s_c2_port_ring".into(),
            name: "C2 Port Ring Seam".into(),
            color: "#9333EA".into(),
            lock_length: true,
            fold_hint: SeamFoldHint::Auto,
            construction: SeamConstruction::Auto,
            symmetry: crate::model::types::SeamSymmetryMode::Off,
            members: vec![
                SeamMember {
                    piece_id: "arm_bottom_lens".into(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(c2_hole_side_idx),
                    internal_line_id: None,
                    reverse: false,
                },
                SeamMember {
                    piece_id: "arm_c2_port_sleeve".into(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(0),
                    internal_line_id: None,
                    reverse: true,
                },
            ],
        });
        proj.seams.push(Seam {
            id: "s_c2_port_cyl".into(),
            name: "C2 Sleeve Cylinder Seam".into(),
            color: "#6D28D9".into(),
            lock_length: true,
            fold_hint: SeamFoldHint::Auto,
            construction: SeamConstruction::Auto,
            symmetry: crate::model::types::SeamSymmetryMode::Off,
            members: vec![
                SeamMember {
                    piece_id: "arm_c2_port_sleeve".into(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(1),
                    internal_line_id: None,
                    reverse: false,
                },
                SeamMember {
                    piece_id: "arm_c2_port_sleeve".into(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(3),
                    internal_line_id: None,
                    reverse: true,
                },
            ],
        });

        let palette = [
            "#0284C7", // S1 Root Cap (Sky Blue)
            "#7C3AED", // S2 Proximal Cylinder (Violet)
            "#4F46E5", // S3 Distal Cylinder (Indigo)
            "#0891B2", // S4 Tip Cap (Teal Cyan)
            "#059669", // S5 Top Hinge (Emerald)
            "#DB2777", // S6 Proximal Pocket 3-Way (Magenta Rose)
            "#EA580C", // S7 Distal Pocket 3-Way (Burnt Orange)
            "#D97706", // S8 C1 Port Ring (Amber)
            "#A16207", // S9 C1 Sleeve Cylinder (Bronze)
            "#9333EA", // S10 C2 Port Ring (Purple)
            "#0F766E", // S11 C2 Sleeve Cylinder (Deep Teal)
        ];
        for (i, seam) in proj.seams.iter_mut().enumerate() {
            seam.color = palette[i % palette.len()].to_string();
        }
    }

    fn write_seam_schedule_json(
        proj: &InflatableProject,
        sheet_of_piece: &dyn Fn(&str) -> Option<usize>,
        out_path: &str,
    ) {
        let mut entries = Vec::new();
        for (i, seam) in proj.seams.iter().enumerate() {
            let mut len_cm = 0.0_f64;
            let mut parts: Vec<String> = Vec::new();
            for m in &seam.members {
                if let Some(p) = proj.pieces.iter().find(|pc| pc.id == m.piece_id) {
                    if let Some(si) = m.side_index
                        && let Some(side) = get_boundary_sides(p)
                            .into_iter()
                            .find(|s| s.side_index == si)
                    {
                        len_cm = len_cm.max(side.length_cm);
                    }
                    let short_p = p
                        .name
                        .replace(" (Fixed Mount)", "")
                        .replace(" (2 kg Payload)", "")
                        .replace(" (C2/C1)", "")
                        .replace(" (C2)", "")
                        .replace("Bottom Lifting ", "");
                    let sh = sheet_of_piece(&p.id)
                        .map(|n| format!(" [Sh.{n}]"))
                        .unwrap_or_default();
                    let dir = if m.reverse { "◄" } else { "►" };
                    parts.push(format!("{short_p}{sh} ({dir})"));
                }
            }
            entries.push(serde_json::json!({
                "tag": format!("S{}", i + 1),
                "name": seam.name,
                "color": seam.color,
                "ways": seam.members.len(),
                "length_cm": (len_cm * 10.0).round() / 10.0,
                "joins": parts.join(" + "),
            }));
        }
        std::fs::create_dir_all("/tmp/seam_tables").ok();
        std::fs::write(out_path, serde_json::to_string_pretty(&entries).unwrap()).unwrap();
    }

    let do_export = std::env::var("EXPORT_PLOT_FILES").is_ok();
    if do_export {
        std::fs::create_dir_all("samples/plotting").expect("create samples/plotting");
    }

    let gap = 3.0_f64;

    for (sample_path, tag) in [
        (
            "samples/lifting_arm_120cm_modelA_22deg.json",
            "lifting_arm_modelA_22deg",
        ),
        (
            "samples/lifting_arm_120cm_modelB_10deg.json",
            "lifting_arm_modelB_10deg",
        ),
    ] {
        let raw = std::fs::read_to_string(sample_path).expect("read sample");
        let mut base = parse_project_json(&raw).expect("parse sample");
        prepare_option_c_plotting_project(&mut base);
        assert_eq!(base.pieces.len(), 10);

        let is_sheet1 = |id: &str| {
            id == "arm_dist_tube"
                || id == "arm_c1_port_sleeve"
                || id == "arm_c2_port_sleeve"
                || id == "arm_c1_doubler"
                || id == "arm_c2_doubler"
        };

        // --- Sheet 1: Distal Boom Tube + 2 Mitered Ø2cm Port Sleeves + 2 Oval Doubler Patches ---
        let mut sheet1 = base.clone();
        sheet1.name = format!("{} — Sheet 1/2 (A0: Distal Boom & Ø2cm Ports)", base.name);
        sheet1.pieces.retain(|p| is_sheet1(&p.id));
        let r_s1 = place_piece(&mut sheet1, "arm_c1_port_sleeve", 0.0, 0.0);
        let r_s2 = place_piece(&mut sheet1, "arm_c2_port_sleeve", r_s1.2 + 2.5, 0.0);
        let r_d1 = place_piece(&mut sheet1, "arm_c1_doubler", r_s2.2 + 2.5, 0.0);
        let r_d2 = place_piece(&mut sheet1, "arm_c2_doubler", r_d1.2 + 2.5, 0.0);
        let port_row_h = r_s1.3.max(r_s2.3).max(r_d1.3).max(r_d2.3);
        let r_dist = place_piece(&mut sheet1, "arm_dist_tube", 0.0, port_row_h + 3.0);
        assert_no_overlaps(&sheet1, &format!("{tag}_sheet1"));
        let s1_svg = export_project_to_svg(&sheet1);
        let (s1_w, s1_h) = parse_svg_dims_mm(&s1_svg);
        assert!(
            s1_w <= 841.0 && s1_h <= 1189.0,
            "{tag} sheet1 ({s1_w:.1}x{s1_h:.1} mm) exceeds ISO A0"
        );

        // --- Sheet 2: Merged Proximal+Sleeve, Bellows Lens, Folded Pocket Wall, 2 End Caps ---
        let mut sheet2 = base.clone();
        sheet2.name = format!(
            "{} — Sheet 2/2 (A0: Proximal, Bellows, Wall & Caps)",
            base.name
        );
        sheet2.pieces.retain(|p| !is_sheet1(&p.id));
        // Bottom row: Root Cap + Tip Cap
        let r_rcap = place_piece(&mut sheet2, "arm_root_cap", 0.0, 0.0);
        let r_tcap = place_piece(&mut sheet2, "arm_tip_cap", r_rcap.2 + 4.0, 0.0);
        let row2_y = r_rcap.3.max(r_tcap.3) + gap;
        // Middle row: Bottom Bellows Lens (left) + 1-Piece Folded Pocket Wall (right)
        let r_lens = place_piece(&mut sheet2, "arm_bottom_lens", 0.0, row2_y);
        let r_wall = place_piece(
            &mut sheet2,
            "arm_pocket_wall_folded",
            r_lens.2 + 3.5,
            row2_y,
        );
        let row3_y = r_lens.3.max(r_wall.3) + gap;
        // Top row: Merged Proximal Tube + 14cm Root Sleeve
        let _r_prox = place_piece(&mut sheet2, "arm_prox_tube", 0.0, row3_y);
        assert_no_overlaps(&sheet2, &format!("{tag}_sheet2"));
        let s2_svg = export_project_to_svg(&sheet2);
        let (s2_w, s2_h) = parse_svg_dims_mm(&s2_svg);
        assert!(
            s2_w <= 841.0 && s2_h <= 1189.0,
            "{tag} sheet2 ({s2_w:.1}x{s2_h:.1} mm) exceeds ISO A0"
        );

        // --- Full Single-Roll Layout (all 10 pieces, <= 780 mm wide) ---
        let mut full = base.clone();
        full.pieces.clear();
        let shift_y = r_dist.3 + 5.0;
        for p in &sheet1.pieces {
            full.pieces.push(p.clone());
        }
        for mut p in sheet2.pieces.clone() {
            p.offset_y += shift_y;
            full.pieces.push(p);
        }
        assert_eq!(full.pieces.len(), 10);
        assert_no_overlaps(&full, &format!("{tag}_roll"));
        let full_svg = export_project_to_svg(&full);
        let full_dxf = export_project_to_dxf(&full);
        let (fw, fh) = parse_svg_dims_mm(&full_svg);
        assert!(
            fw <= 841.0,
            "{tag} roll width ({fw:.1} mm) must fit A0 (841 mm) & 36\" (914 mm) rolls"
        );

        println!(
            "[{tag} (Option C, 10 pcs)] Roll: {fw:.1} x {fh:.1} mm | Sheet 1 A0: {s1_w:.1} x {s1_h:.1} mm | Sheet 2 A0: {s2_w:.1} x {s2_h:.1} mm"
        );

        if do_export {
            std::fs::write(format!("samples/plotting/{tag}_roll.svg"), &full_svg).unwrap();
            std::fs::write(format!("samples/plotting/{tag}_roll.dxf"), &full_dxf).unwrap();
            std::fs::write(format!("samples/plotting/{tag}_sheet1_A0.svg"), &s1_svg).unwrap();
            std::fs::write(format!("samples/plotting/{tag}_sheet2_A0.svg"), &s2_svg).unwrap();
            write_seam_schedule_json(
                &base,
                &|pid| if is_sheet1(pid) { Some(1) } else { Some(2) },
                &format!("/tmp/seam_tables/{tag}.json"),
            );
        }
    }

    // --- 50 cm Scaled Models (all 10 Option C pieces fit on ONE SINGLE ISO A0 sheet <= 841 x 1189 mm!) ---
    for (sample_path, tag) in [
        (
            "samples/lifting_arm_50cm_modelA_22deg.json",
            "lifting_arm_50cm_modelA_22deg",
        ),
        (
            "samples/lifting_arm_50cm_modelB_10deg.json",
            "lifting_arm_50cm_modelB_10deg",
        ),
    ] {
        if !std::path::Path::new(sample_path).exists() {
            continue;
        }
        let raw = std::fs::read_to_string(sample_path).expect("read 50cm sample");
        let mut sheet = parse_project_json(&raw).expect("parse 50cm sample");
        prepare_option_c_plotting_project(&mut sheet);
        assert_eq!(sheet.pieces.len(), 10);
        sheet.name = format!("{} — Option C (Single ISO A0 Sheet, 6+4 pcs)", sheet.name);

        // Left column: Merged Proximal+Sleeve -> Distal Boom Tube -> Bellows Lens + Root Cap
        let r_prox = place_piece(&mut sheet, "arm_prox_tube", 0.0, 0.0);
        let r_dist = place_piece(&mut sheet, "arm_dist_tube", 0.0, r_prox.3 + gap);
        let top_y = r_dist.3 + gap;
        let r_lens = place_piece(&mut sheet, "arm_bottom_lens", 0.0, top_y);
        let _r_rcap = place_piece(&mut sheet, "arm_root_cap", r_lens.2 + gap, top_y);

        // Right column: Tip Cap -> Folded Pocket Wall -> 2 Port Sleeves -> 2 Doubler Patches
        let col2_x = r_dist.2.max(r_prox.2) + 3.5;
        let r_tcap = place_piece(&mut sheet, "arm_tip_cap", col2_x, 0.0);
        let r_wall = place_piece(&mut sheet, "arm_pocket_wall_folded", col2_x, r_tcap.3 + gap);
        let sleeves_y = r_wall.3 + gap;
        let r_s1 = place_piece(&mut sheet, "arm_c1_port_sleeve", col2_x, sleeves_y);
        let r_s2 = place_piece(&mut sheet, "arm_c2_port_sleeve", r_s1.2 + 2.5, sleeves_y);
        let doub_y = r_s1.3.max(r_s2.3) + 2.5;
        let r_d1 = place_piece(&mut sheet, "arm_c1_doubler", col2_x, doub_y);
        let _r_d2 = place_piece(&mut sheet, "arm_c2_doubler", r_d1.2 + 2.5, doub_y);

        assert_no_overlaps(&sheet, tag);
        let svg = export_project_to_svg(&sheet);
        let dxf = export_project_to_dxf(&sheet);
        let (w_mm, h_mm) = parse_svg_dims_mm(&svg);
        assert!(
            w_mm <= 841.0 && h_mm <= 1189.0,
            "{tag} ({w_mm:.1}x{h_mm:.1} mm) must fit on a single ISO A0 sheet (841x1189 mm)"
        );
        println!("[{tag} (Option C, 10 pcs)] Single ISO A0 Sheet: {w_mm:.1} x {h_mm:.1} mm");

        if do_export {
            std::fs::write(format!("samples/plotting/{tag}_A0.svg"), &svg).unwrap();
            std::fs::write(format!("samples/plotting/{tag}_A0.dxf"), &dxf).unwrap();
            write_seam_schedule_json(&sheet, &|_| None, &format!("/tmp/seam_tables/{tag}.json"));
        }
    }
}

/// Nonlinear 3D FEM stress-concentration benchmark for a Ø2.0 cm angled lay-flat port sleeve
/// (35° vs 45° miter) sewn into an elliptical hole in a pressurized Ø15 cm / Ø22 cm tube
/// at C1 peak (28 kPa) and C2 peak (55 kPa) pressures.
#[test]
fn verify_angled_port_seam_stress() {
    let mat = fabric_presets()
        .into_iter()
        .find(|m| m.id == "tpu-nylon-210d")
        .unwrap();

    for &(label, tube_r_cm, p_kpa, angle_deg) in &[
        ("50cm C1 (Ø15cm, 28kPa, 35°)", 7.5_f64, 28.0_f64, 35.0_f64),
        ("50cm C2 (Ø15cm, 55kPa, 35°)", 7.5_f64, 55.0_f64, 35.0_f64),
        ("50cm C2 (Ø15cm, 55kPa, 45°)", 7.5_f64, 55.0_f64, 45.0_f64),
        ("120cm C1 (Ø22cm, 28kPa, 35°)", 11.0_f64, 28.0_f64, 35.0_f64),
        ("120cm C2 (Ø22cm, 55kPa, 35°)", 11.0_f64, 55.0_f64, 35.0_f64),
        ("120cm C2 (Ø22cm, 55kPa, 45°)", 11.0_f64, 55.0_f64, 45.0_f64),
    ] {
        let port_r = 1.0_f64; // Ø2.0 cm sleeve
        let sin_a = angle_deg.to_radians().sin();
        let cot_a = 1.0 / angle_deg.to_radians().tan();
        let a_cm = port_r / sin_a; // axial semi-axis along tube Y
        let b_cm = port_r; // circumferential semi-axis along tube X
        let c_tube = 2.0 * std::f64::consts::PI * tube_r_cm;
        let l_tube = 26.0_f64;

        // Tube piece with elliptical hole centered at (c_tube/2, l_tube/2)
        let mut tube = create_rectangle_piece(
            Some("tube"),
            "Tube",
            c_tube,
            l_tube,
            0.0,
            0.0,
            Some(1),
            None,
        );
        let h_segs = 24usize;
        let mut h_verts = Vec::with_capacity(h_segs);
        for i in 0..h_segs {
            let th = 2.0 * std::f64::consts::PI * (i as f64) / (h_segs as f64);
            h_verts.push(PatternVertex {
                id: format!("hv_{i}"),
                x: c_tube * 0.5 + b_cm * th.sin(),
                y: l_tube * 0.5 - a_cm * th.cos(),
                is_anchor: i == 0,
            });
        }
        tube.holes = Some(vec![PatternHole {
            id: "port_hole".into(),
            name: "Port Hole".into(),
            vertices: h_verts,
            symmetry_link: None,
        }]);
        tube.init3d = Some(Init3DHint::CylinderX {
            radius_cm: tube_r_cm,
            origin_cm: [0.0, 20.0, 0.0],
            angle_offset_rad: 0.0,
            x_sign: 1,
            normal_outward: true,
            wrap_y: false,
        });

        let mut cap_l = create_circle_piece(
            Some("cap_l"),
            "Cap L",
            tube_r_cm,
            24,
            -tube_r_cm - 5.0,
            0.0,
            Some(1),
            None,
        );
        cap_l.is_base = Some(true);
        cap_l.init3d = Some(Init3DHint::Plane {
            origin_cm: [0.0, 20.0, 0.0],
            axis_x: [0.0, 1.0, 0.0],
            axis_y: [0.0, 0.0, -1.0],
            flip_normal: false,
        });
        let mut cap_r = create_circle_piece(
            Some("cap_r"),
            "Cap R",
            tube_r_cm,
            24,
            c_tube + tube_r_cm + 5.0,
            0.0,
            Some(1),
            None,
        );
        cap_r.init3d = Some(Init3DHint::Plane {
            origin_cm: [l_tube, 20.0, 0.0],
            axis_x: [0.0, 1.0, 0.0],
            axis_y: [0.0, 0.0, 1.0],
            flip_normal: false,
        });

        // Cosine-mitered Ø2.0 cm sleeve (6.28 cm circumference, 6.5 cm length, capped at outer end for worst-case blow-out!)
        let c_port = 2.0 * std::f64::consts::PI * port_r;
        let sl_len = 6.5_f64;
        let mut s_verts = Vec::new();
        for i in 0..=h_segs {
            let th = 2.0 * std::f64::consts::PI * (i as f64) / (h_segs as f64);
            let dy = port_r * cot_a * (1.0 - th.cos());
            s_verts.push(PatternVertex {
                id: format!("sb_{i}"),
                x: c_port * (i as f64) / (h_segs as f64),
                y: dy,
                is_anchor: i == 0 || i == h_segs,
            });
        }
        s_verts.push(PatternVertex {
            id: "st_1".into(),
            x: c_port,
            y: sl_len + 2.0 * port_r * cot_a,
            is_anchor: true,
        });
        s_verts.push(PatternVertex {
            id: "st_0".into(),
            x: 0.0,
            y: sl_len + 2.0 * port_r * cot_a,
            is_anchor: true,
        });

        let sleeve = PatternPiece {
            id: "port_sleeve".into(),
            name: "Port Sleeve".into(),
            offset_x: c_tube + 5.0,
            offset_y: 25.0,
            vertices: s_verts,
            holes: None,
            internal_lines: Vec::new(),
            chamber_in: Some(1),
            chamber_out: None,
            parametric: ParametricMeta::Polygon,
            symmetry_link: None,
            self_symmetry: None,
            init3d: None,
            bend_role: None,
            is_base: None,
            grain_angle_deg: None,
            seam_allowance_cm: None,
            side_seam_allowance_cm: std::collections::BTreeMap::new(),
            material_override: None,
            patch_link: None,
        };
        let port_cap = create_circle_piece(
            Some("port_cap"),
            "Port Plug",
            port_r,
            12,
            c_tube + 16.0,
            25.0,
            Some(1),
            None,
        );

        let seams = vec![
            Seam {
                id: "s_tube_long".into(),
                name: "Tube Long".into(),
                color: "#2563EB".into(),
                lock_length: true,
                fold_hint: SeamFoldHint::Auto,
                construction: SeamConstruction::Auto,
                symmetry: crate::model::types::SeamSymmetryMode::Off,
                members: vec![
                    SeamMember {
                        piece_id: "tube".into(),
                        kind: SeamMemberKind::Boundary,
                        side_index: Some(1),
                        internal_line_id: None,
                        reverse: false,
                    },
                    SeamMember {
                        piece_id: "tube".into(),
                        kind: SeamMemberKind::Boundary,
                        side_index: Some(3),
                        internal_line_id: None,
                        reverse: true,
                    },
                ],
            },
            Seam {
                id: "s_cap_l".into(),
                name: "Cap L".into(),
                color: "#2563EB".into(),
                lock_length: true,
                fold_hint: SeamFoldHint::Auto,
                construction: SeamConstruction::Auto,
                symmetry: crate::model::types::SeamSymmetryMode::Off,
                members: vec![
                    SeamMember {
                        piece_id: "tube".into(),
                        kind: SeamMemberKind::Boundary,
                        side_index: Some(0),
                        internal_line_id: None,
                        reverse: false,
                    },
                    SeamMember {
                        piece_id: "cap_l".into(),
                        kind: SeamMemberKind::Boundary,
                        side_index: Some(0),
                        internal_line_id: None,
                        reverse: true,
                    },
                ],
            },
            Seam {
                id: "s_cap_r".into(),
                name: "Cap R".into(),
                color: "#2563EB".into(),
                lock_length: true,
                fold_hint: SeamFoldHint::Auto,
                construction: SeamConstruction::Auto,
                symmetry: crate::model::types::SeamSymmetryMode::Off,
                members: vec![
                    SeamMember {
                        piece_id: "tube".into(),
                        kind: SeamMemberKind::Boundary,
                        side_index: Some(2),
                        internal_line_id: None,
                        reverse: false,
                    },
                    SeamMember {
                        piece_id: "cap_r".into(),
                        kind: SeamMemberKind::Boundary,
                        side_index: Some(0),
                        internal_line_id: None,
                        reverse: true,
                    },
                ],
            },
            Seam {
                id: "s_sleeve_long".into(),
                name: "Sleeve Long".into(),
                color: "#EA580C".into(),
                lock_length: true,
                fold_hint: SeamFoldHint::Auto,
                construction: SeamConstruction::Auto,
                symmetry: crate::model::types::SeamSymmetryMode::Off,
                members: vec![
                    SeamMember {
                        piece_id: "port_sleeve".into(),
                        kind: SeamMemberKind::Boundary,
                        side_index: Some(1),
                        internal_line_id: None,
                        reverse: false,
                    },
                    SeamMember {
                        piece_id: "port_sleeve".into(),
                        kind: SeamMemberKind::Boundary,
                        side_index: Some(3),
                        internal_line_id: None,
                        reverse: true,
                    },
                ],
            },
            Seam {
                id: "s_port_cap".into(),
                name: "Port Plug".into(),
                color: "#EA580C".into(),
                lock_length: true,
                fold_hint: SeamFoldHint::Auto,
                construction: SeamConstruction::Auto,
                symmetry: crate::model::types::SeamSymmetryMode::Off,
                members: vec![
                    SeamMember {
                        piece_id: "port_sleeve".into(),
                        kind: SeamMemberKind::Boundary,
                        side_index: Some(2),
                        internal_line_id: None,
                        reverse: false,
                    },
                    SeamMember {
                        piece_id: "port_cap".into(),
                        kind: SeamMemberKind::Boundary,
                        side_index: Some(0),
                        internal_line_id: None,
                        reverse: true,
                    },
                ],
            },
            Seam {
                id: "s_port_ring".into(),
                name: "Port Ring".into(),
                color: "#DB2777".into(),
                lock_length: true,
                fold_hint: SeamFoldHint::Auto,
                construction: SeamConstruction::Auto,
                symmetry: crate::model::types::SeamSymmetryMode::Off,
                members: vec![
                    SeamMember {
                        piece_id: "tube".into(),
                        kind: SeamMemberKind::Boundary,
                        side_index: Some(4),
                        internal_line_id: None,
                        reverse: false,
                    },
                    SeamMember {
                        piece_id: "port_sleeve".into(),
                        kind: SeamMemberKind::Boundary,
                        side_index: Some(0),
                        internal_line_id: None,
                        reverse: true,
                    },
                ],
            },
        ];

        let proj = InflatableProject {
            version: 1,
            name: label.into(),
            description: None,
            material: mat.clone(),
            chambers: vec![Chamber::new(1, "C1", p_kpa, "#3B82F6")],
            pieces: vec![tube, cap_l, cap_r, sleeve, port_cap],
            seams,
            weights: Vec::new(),
            sim_settings: SimSettings {
                contact_enabled: false,
                floor_enabled: false,
                gravity_enabled: false,
                mesh_resolution_cm: 0.75,
                stabilize_base: true,
                ..SimSettings::default()
            },
            snap_to_grid: false,
            grid_size_cm: 1.0,
            global_lock_seam_lengths: false,
            default_seam_allowance_cm: 1.5,
            show_seam_allowance: true,
        };

        let mut solver = InflatableSolver::new(&proj);
        for _ in 0..90 {
            solver.step(1.0 / 60.0, 20, 2);
        }
        let tel = solver.get_telemetry();
        let barlow_hoop = p_kpa * 10.0 * (tube_r_cm * 0.01); // N/cm = kPa * 10 * R_m = (P Pa * R m)/100
        // Measure peak seam tension specifically on s_port_ring stitches and peak cloth tension near hole!
        let mut port_seam_max = 0.0_f64;
        let mut port_cloth_max = 0.0_f64;
        let tube_pid = 0usize;
        for (si, st) in solver.mesh.seam_stitches.iter().enumerate() {
            let pa = solver.mesh.vert_piece_idx[st.v_a];
            let pb = solver.mesh.vert_piece_idx[st.v_b];
            if (pa == tube_pid && pb == 3) || (pa == 3 && pb == tube_pid) {
                let t = solver
                    .stitch_tension_n_per_cm
                    .get(si)
                    .copied()
                    .unwrap_or(0.0);
                port_seam_max = port_seam_max.max(t);
                port_cloth_max = port_cloth_max
                    .max(solver.vert_tension_n_per_cm[st.v_a])
                    .max(solver.vert_tension_n_per_cm[st.v_b]);
            }
        }
        let sf_port_seam = mat.seam_break_strength_n_per_cm / port_seam_max.max(1e-3);
        let sf_port_cloth = mat.cloth_break_strength_n_per_cm / port_cloth_max.max(1e-3);
        let kt = port_cloth_max / barlow_hoop.max(1e-3);
        println!(
            "[{label:<29}] Barlow={barlow_hoop:4.1} N/cm | PortClothMax={port_cloth_max:5.1} N/cm (Kt={kt:.2}x, SF={sf_port_cloth:.2}x) | PortSeamMax={port_seam_max:5.1} N/cm (SF={sf_port_seam:.2}x) | GlobalSF={:.2}/{:.2}",
            tel.cloth_safety_factor, tel.seam_safety_factor
        );
    }
}

#[cfg(test)]
mod ui_improvement_tests {
    use std::path::PathBuf;

    use crate::model::geometry::{create_rectangle_piece, create_symmetry_copy};
    use crate::model::presets::create_simple_pillow_preset;
    use crate::model::types::*;
    use crate::model::validation::{IssueSeverity, IssueTarget, delete_pieces, validate_project};
    use crate::sim::solver::InflatableSolver;
    use crate::ui::app::FileWorkflowState;
    use crate::ui::colormap::{ColormapKind, parse_hex_rgb_checked, scalar_to_rgb_with};
    use crate::ui::editor2d::PatternEditorState;
    use crate::ui::editor2d::actions::finish_internal_line;
    use crate::ui::editor2d::snap::{SnapCtx, SnapTag, apply_snap_local, apply_snap_world};
    use crate::ui::outcome::{EditCtx, Selection, UiOutcome};
    use crate::ui::viewport3d::OrbitCamera;

    fn project_to_screen(cam: &OrbitCamera, world: glam::Vec3, w: f32, h: f32) -> (f32, f32) {
        let (vp, _) = cam.view_proj(w / h);
        let clip = vp * glam::Vec4::new(world.x, world.y, world.z, 1.0);
        let ndc = clip.truncate() / clip.w;
        ((ndc.x * 0.5 + 0.5) * w, (0.5 - ndc.y * 0.5) * h)
    }

    #[test]
    fn ui_improvement_b1_camera_pan_and_pole_basis() {
        let vp_w = 1280.0_f32;
        let vp_h = 720.0_f32;
        for &pitch in &[0.0_f32, 0.8_f32, 1.5_f32] {
            let mut cam = OrbitCamera::default();
            cam.yaw = 0.55;
            cam.pitch = pitch;
            cam.distance = 1.8;
            cam.target = glam::Vec3::new(0.1, 0.2, -0.05);
            let anchor = cam.target;
            let (sx0, sy0) = project_to_screen(&cam, anchor, vp_w, vp_h);
            let dx = 45.0_f32;
            let dy = -30.0_f32;
            cam.pan_by_pixels(dx, dy, vp_h);
            let (sx1, sy1) = project_to_screen(&cam, anchor, vp_w, vp_h);
            assert!(
                ((sx1 - sx0) - dx).abs() <= 1.0,
                "pitch={pitch}: expected dx={dx}, got {}",
                sx1 - sx0
            );
            assert!(
                ((sy1 - sy0) - dy).abs() <= 1.0,
                "pitch={pitch}: expected dy={dy}, got {}",
                sy1 - sy0
            );
        }

        for &pole in &[std::f32::consts::FRAC_PI_2, -std::f32::consts::FRAC_PI_2] {
            let mut cam = OrbitCamera::default();
            cam.yaw = 0.7;
            cam.pitch = pole;
            let (s, u, f) = cam.basis();
            for v in [s, u, f] {
                assert!(v.is_finite(), "non-finite basis vector at pitch={pole}");
                assert!(
                    (v.length() - 1.0).abs() < 1e-5,
                    "non-unit basis at pitch={pole}"
                );
            }
            assert!(s.dot(u).abs() < 1e-5);
            assert!(s.dot(f).abs() < 1e-5);
            assert!(u.dot(f).abs() < 1e-5);
        }
    }

    #[test]
    fn ui_improvement_b2_finish_internal_line_propagates_symmetry() {
        let mut proj = create_simple_pillow_preset();
        let src = create_rectangle_piece(None, "Source", 10.0, 12.0, 0.0, 0.0, Some(1), None);
        let src_id = src.id.clone();
        let mirror = create_symmetry_copy(&src, SymmetryMode::MirrorX);
        let mirror_id = mirror.id.clone();
        proj.pieces = vec![src, mirror];
        proj.seams.clear();

        let mut ed = PatternEditorState {
            drawing_internal_piece_id: Some(src_id.clone()),
            drawing_internal_points: vec![Vec2::new(2.0, 2.0), Vec2::new(8.0, 10.0)],
            ..PatternEditorState::default()
        };

        let mut sel = Selection::default();
        let mut edit_ctx = EditCtx::default();
        let mut out = UiOutcome::default();

        assert!(finish_internal_line(
            &mut ed,
            &mut proj,
            &mut sel,
            false,
            &mut edit_ctx,
            &mut out
        ));
        assert!(out.project_changed);
        assert!(out.commit_history);
        assert!(out.rebuild_mesh);
        let p_src = proj.pieces.iter().find(|p| p.id == src_id).unwrap();
        let p_mir = proj.pieces.iter().find(|p| p.id == mirror_id).unwrap();
        assert_eq!(p_src.internal_lines.len(), 1);
        assert_eq!(
            p_mir.internal_lines.len(),
            1,
            "mirror-linked piece must receive propagated internal sew line"
        );
    }

    #[test]
    fn ui_improvement_b7_sealed_chamber_setpoint_preservation() {
        let mut proj = create_simple_pillow_preset();
        proj.chambers[0].pressure_kpa = 20.0;
        proj.chambers[0].sealed = false;

        let mut solver = InflatableSolver::new(&proj);
        for _ in 0..25 {
            solver.step(1.0 / 60.0, 10, 1);
        }
        // Seal chamber once inflated so volume > 0 and air_mass_kg is captured.
        proj.chambers[0].sealed = true;
        solver.update_live_parameters(&proj);
        // Simulate live pressure drift (e.g. compression or valve hold) while setpoint stays 20 kPa.
        solver.effective_pressures_pa.insert(1, 28_000.0);
        let mass_before = solver
            .chamber_gas
            .get(&1)
            .map(|g| g.air_mass_kg)
            .unwrap_or(0.0);
        assert!(mass_before > 0.0);

        // Calling update_live_parameters with unchanged setpoint must NOT reset trapped air mass.
        solver.update_live_parameters(&proj);
        let mass_after_noop = solver
            .chamber_gas
            .get(&1)
            .map(|g| g.air_mass_kg)
            .unwrap_or(0.0);
        assert!(
            (mass_after_noop - mass_before).abs() < 1e-12,
            "trapped air mass changed on unrelated update: {mass_before} -> {mass_after_noop}"
        );

        // Explicitly changing the pressure setpoint MUST update trapped air mass.
        proj.chambers[0].pressure_kpa = 45.0;
        solver.update_live_parameters(&proj);
        let mass_after_setpoint = solver
            .chamber_gas
            .get(&1)
            .map(|g| g.air_mass_kg)
            .unwrap_or(0.0);
        assert!(
            mass_after_setpoint > mass_before * 1.1,
            "changing sealed chamber setpoint should update trapped air mass"
        );
    }

    #[test]
    fn ui_improvement_b8_file_workflow_state_machine() {
        let mut wf = FileWorkflowState::default();
        assert_eq!(
            wf.window_title("Knee Actuator"),
            "Knee Actuator — Pressure Pattern Lab"
        );
        assert_eq!(wf.window_title(""), "Untitled — Pressure Pattern Lab");

        wf.mark_dirty();
        assert!(wf.is_dirty);
        assert_eq!(
            wf.window_title("Knee Actuator"),
            "Knee Actuator* — Pressure Pattern Lab"
        );

        wf.on_opened(PathBuf::from("/tmp/my_pouch.json"));
        assert!(!wf.is_dirty);
        assert_eq!(
            wf.window_title("Ignored"),
            "my_pouch.json — Pressure Pattern Lab"
        );

        wf.mark_dirty();
        assert_eq!(
            wf.window_title("Ignored"),
            "my_pouch.json* — Pressure Pattern Lab"
        );

        wf.on_saved(PathBuf::from("/tmp/my_pouch_v2.json"));
        assert!(!wf.is_dirty);
        assert_eq!(
            wf.window_title("Ignored"),
            "my_pouch_v2.json — Pressure Pattern Lab"
        );

        wf.on_new_or_preset();
        assert!(wf.current_path.is_none());
        assert!(!wf.is_dirty);
        assert_eq!(
            wf.window_title("Simple Pillow"),
            "Simple Pillow — Pressure Pattern Lab"
        );
    }

    #[test]
    fn ui_improvement_e4_unified_world_snap_priority_and_bypass() {
        let piece = create_rectangle_piece(None, "OffGrid", 10.0, 10.0, 1.37, 2.63, Some(1), None);
        let pieces = vec![piece.clone()];
        let ctx = SnapCtx {
            grid_enabled: true,
            grid_size_cm: 1.0,
            center_enabled: false,
            vertex_enabled: true,
            bypass: false,
            zoom_px_per_cm: 20.0, // 10 px => 0.5 cm snap radius
            all_pieces: &pieces,
            active_piece: Some(&piece),
            exclude_vertex: None,
        };

        // 1. World-grid snap lands on world integer cm even when piece offset is fractional.
        let mut guides = Vec::new();
        let (local_snapped, tag) = apply_snap_local(Vec2::new(3.8, 4.1), &piece, &ctx, &mut guides);
        assert_eq!(tag, Some(SnapTag::Grid));
        let world_x = piece.offset_x + local_snapped.x;
        let world_y = piece.offset_y + local_snapped.y;
        assert!((world_x - world_x.round()).abs() < 1e-9);
        assert!((world_y - world_y.round()).abs() < 1e-9);

        // 2. Vertex snap beats grid snap when within 10 px (0.5 cm) of a vertex (at 1.37, 2.63).
        guides.clear();
        let (snapped_v, vtag) = apply_snap_world(Vec2::new(1.5, 2.7), &ctx, &mut guides);
        assert_eq!(vtag, Some(SnapTag::Vertex));
        assert!((snapped_v.x - 1.37).abs() < 1e-9);
        assert!((snapped_v.y - 2.63).abs() < 1e-9);

        // 3. Bypass disables all snapping.
        let ctx_bypass = SnapCtx {
            bypass: true,
            ..ctx
        };
        guides.clear();
        let raw = Vec2::new(1.5, 2.7);
        let (unmodified, btag) = apply_snap_world(raw, &ctx_bypass, &mut guides);
        assert_eq!(btag, None);
        assert_eq!(unmodified.x, raw.x);
        assert_eq!(unmodified.y, raw.y);
    }

    #[test]
    fn ui_improvement_l9_validation_and_delete_pieces() {
        let mut proj = create_simple_pillow_preset();
        // Issue 1: piece with inner == outer chamber
        let p_bad_ch = create_rectangle_piece(
            Some("p_same_ch"),
            "SameChamber",
            10.0,
            10.0,
            0.0,
            0.0,
            Some(1),
            Some(1),
        );
        let p_long = create_rectangle_piece(
            Some("p_long"),
            "LongEdge",
            20.0,
            10.0,
            15.0,
            0.0,
            Some(1),
            None,
        );
        proj.pieces = vec![p_bad_ch, p_long];

        // Issue 2: unused chamber
        proj.chambers.push(Chamber {
            id: 99,
            name: "Unused C99".into(),
            pressure_kpa: 10.0,
            color: "#38bdf8".into(),
            sealed: false,
            valve_orifice_mm: 2.0,
            hose_inner_diam_mm: 4.0,
            hose_length_m: 1.0,
            leak_orifice_mm: None,
        });

        // Issue 3: weight on missing piece
        proj.weights.push(MountedWeight {
            id: "w_missing".into(),
            name: "Ghost Weight".into(),
            piece_id: "does_not_exist".into(),
            x: 0.0,
            y: 0.0,
            mass_kg: 1.0,
            radius_cm: 2.0,
            enabled: true,
        });
        // Real weight on p_same_ch for delete_pieces test
        proj.weights.push(MountedWeight {
            id: "w_real".into(),
            name: "Real Weight".into(),
            piece_id: "p_same_ch".into(),
            x: 5.0,
            y: 5.0,
            mass_kg: 1.0,
            radius_cm: 2.0,
            enabled: true,
        });

        // Issue 4: seam with <2 members; Issue 5: seam missing piece ref; Issue 6: seam length mismatch >0.5 cm
        proj.seams = vec![
            Seam {
                id: "s_single".into(),
                name: "Single".into(),
                members: vec![SeamMember {
                    piece_id: "p_same_ch".into(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(0),
                    internal_line_id: None,
                    reverse: false,
                }],
                lock_length: false,
                color: "#38bdf8".into(),
                fold_hint: SeamFoldHint::Auto,
                construction: SeamConstruction::Auto,
                symmetry: crate::model::types::SeamSymmetryMode::Off,
            },
            Seam {
                id: "s_missing".into(),
                name: "Missing".into(),
                members: vec![
                    SeamMember {
                        piece_id: "p_same_ch".into(),
                        kind: SeamMemberKind::Boundary,
                        side_index: Some(0),
                        internal_line_id: None,
                        reverse: false,
                    },
                    SeamMember {
                        piece_id: "missing_piece".into(),
                        kind: SeamMemberKind::Boundary,
                        side_index: Some(0),
                        internal_line_id: None,
                        reverse: false,
                    },
                ],
                lock_length: false,
                color: "#38bdf8".into(),
                fold_hint: SeamFoldHint::Auto,
                construction: SeamConstruction::Auto,
                symmetry: crate::model::types::SeamSymmetryMode::Off,
            },
            Seam {
                id: "s_mismatch".into(),
                name: "Mismatch".into(),
                members: vec![
                    SeamMember {
                        piece_id: "p_same_ch".into(),
                        kind: SeamMemberKind::Boundary,
                        side_index: Some(0), // 10 cm
                        internal_line_id: None,
                        reverse: false,
                    },
                    SeamMember {
                        piece_id: "p_long".into(),
                        kind: SeamMemberKind::Boundary,
                        side_index: Some(0), // 20 cm
                        internal_line_id: None,
                        reverse: false,
                    },
                ],
                lock_length: false,
                color: "#38bdf8".into(),
                fold_hint: SeamFoldHint::Auto,
                construction: SeamConstruction::Auto,
                symmetry: crate::model::types::SeamSymmetryMode::Off,
            },
        ];

        let issues = validate_project(&proj);
        assert!(issues.iter().any(|i| i.severity == IssueSeverity::Error
            && i.target == IssueTarget::Piece("p_same_ch".into())));
        assert!(
            issues
                .iter()
                .any(|i| i.severity == IssueSeverity::Warn && i.target == IssueTarget::Chamber(99))
        );
        assert!(issues.iter().any(|i| i.severity == IssueSeverity::Error
            && i.target == IssueTarget::Weight("w_missing".into())));
        assert!(issues.iter().any(|i| i.severity == IssueSeverity::Error
            && i.target == IssueTarget::Seam("s_single".into())));
        assert!(issues.iter().any(|i| i.severity == IssueSeverity::Error
            && i.target == IssueTarget::Seam("s_missing".into())));
        assert!(issues.iter().any(|i| i.severity == IssueSeverity::Warn
            && i.target == IssueTarget::Seam("s_mismatch".into())));

        // Shared delete_pieces removes piece, collapses all 3 seams referencing it, and removes its mounted weight.
        let summary = delete_pieces(&mut proj, &["p_same_ch".to_string()]);
        assert_eq!(summary.removed_names, vec!["SameChamber".to_string()]);
        assert_eq!(summary.removed_seams, 3);
        assert_eq!(summary.removed_weights, 1);
        assert_eq!(
            summary.status_text(),
            "Deleted 'SameChamber' (3 seams, 1 weight removed) — Ctrl+Z to undo"
        );
    }

    #[test]
    fn heat_rgb_reserves_rip_color_at_break() {
        use crate::ui::colormap::{RIP_RGB, heat_rgb};
        for cmap in ColormapKind::ALL {
            assert_eq!(heat_rgb(1.0, cmap), RIP_RGB);
            assert_eq!(heat_rgb(3.0, cmap), RIP_RGB);
            for k in 0..=100 {
                let c = heat_rgb(k as f32 * 0.0099, cmap);
                let d: f32 = (0..3).map(|i| (c[i] - RIP_RGB[i]).abs()).sum();
                assert!(
                    d > 0.5,
                    "{cmap:?} colormap too close to RIP color at t={}",
                    k as f32 * 0.0099
                );
            }
        }
    }

    #[test]
    fn ui_improvement_a3_colormaps_and_checked_hex_parser() {
        for cmap in ColormapKind::ALL {
            for &t in &[-0.2_f32, 0.0, 0.25, 0.5, 0.75, 1.0, 1.2] {
                let rgb = scalar_to_rgb_with(t, cmap);
                for ch in rgb {
                    assert!(ch.is_finite() && (0.0..=1.0).contains(&ch));
                }
            }
        }
        assert_ne!(
            scalar_to_rgb_with(0.5, ColormapKind::Turbo),
            scalar_to_rgb_with(0.5, ColormapKind::Viridis)
        );
        assert_ne!(
            scalar_to_rgb_with(0.5, ColormapKind::Viridis),
            scalar_to_rgb_with(0.5, ColormapKind::Cividis)
        );

        let parsed = parse_hex_rgb_checked("#38bdf8").expect("valid hex");
        assert!((parsed[0] - 0x38 as f32 / 255.0).abs() < 1e-5);
        assert!((parsed[1] - 0xbd as f32 / 255.0).abs() < 1e-5);
        assert!((parsed[2] - 0xf8 as f32 / 255.0).abs() < 1e-5);
        assert!(parse_hex_rgb_checked("ff00aa").is_some());
        assert!(parse_hex_rgb_checked("").is_none());
        assert!(parse_hex_rgb_checked("#123").is_none());
        assert!(parse_hex_rgb_checked("#zzzzzz").is_none());
    }
}

#[test]
fn verify_lifting_arm_high_res_and_true_time_mass_scaling() {
    use crate::sim::{GpuInflatableSolver, RenderVisualParams};

    // 1. All 4 lifting-arm sample files must initialize with 0 intersections at fine 1.0 cm mesh.
    for sample in [
        "samples/lifting_arm_120cm_modelA_22deg.json",
        "samples/lifting_arm_120cm_modelB_10deg.json",
        "samples/lifting_arm_50cm_modelA_22deg.json",
        "samples/lifting_arm_50cm_modelB_10deg.json",
    ] {
        let raw = std::fs::read_to_string(sample).expect("read lifting arm sample");
        let mut proj = parse_project_json(&raw).expect("parse lifting arm sample");
        proj.sim_settings.mesh_resolution_cm = 1.0;
        let mesh = crate::sim::mesher::build_sim_mesh(&proj);
        let init_isect = count_non_adjacent_tri_intersections(&mesh, &mesh.init_positions);
        assert_eq!(
            init_isect, 0,
            "{sample} at 1.0 cm resolution must initialize with 0 intersections, got {init_isect}"
        );
    }

    // 2. True-Time Dynamics must not double-count its 2x substep multiplier in fine_inertia_restore
    //    (which previously ballooned fine meshes and caused 24%+ strain on samples/tube.json).
    {
        let raw = std::fs::read_to_string("samples/tube.json").expect("read tube.json");
        let mut proj_qs = parse_project_json(&raw).expect("parse tube.json");
        proj_qs.sim_settings.mesh_resolution_cm = 1.0;
        proj_qs.sim_settings.true_time_dynamics = false;
        let mut proj_tt = proj_qs.clone();
        proj_tt.sim_settings.true_time_dynamics = true;

        let mut s_qs = InflatableSolver::new(&proj_qs);
        let mut s_tt = InflatableSolver::new(&proj_tt);
        for _ in 0..45 {
            s_qs.step(1.0 / 60.0, 24, 2);
            s_tt.step(1.0 / 60.0, 24, 2);
        }
        let t_qs = s_qs.get_telemetry();
        let t_tt = s_tt.get_telemetry();
        let v_qs = t_qs.volumes[0].volume_liters;
        let v_tt = t_tt.volumes[0].volume_liters;
        let vol_rel_diff = (v_tt - v_qs).abs() / v_qs.max(1e-3);
        assert!(
            t_tt.max_cloth_strain_pct < 16.0,
            "True-time 1.0 cm tube must not over-strain from double-counted inertia restore: strain={:.1}% (QS={:.1}%)",
            t_tt.max_cloth_strain_pct,
            t_qs.max_cloth_strain_pct
        );
        assert!(
            vol_rel_diff < 0.05,
            "True-time 1.0 cm tube volume must match quasi-static within 5%: TT={v_tt:.2}L vs QS={v_qs:.2}L"
        );
    }

    // 3. High-resolution (1.0 cm) 50cm lifting arm must inflate cleanly under UI async Balanced mode
    //    without Frame-1/2 lens buckling or backtrack pressure-pumping collapse.
    if let Some(ctx) = crate::tests::test_gpu() {
        let raw = std::fs::read_to_string("samples/lifting_arm_50cm_modelA_22deg.json")
            .expect("read 50cm Model A");
        let mut proj = parse_project_json(&raw).expect("parse 50cm Model A");
        proj.sim_settings.mesh_resolution_cm = 1.0;
        let mut gpu = GpuInflatableSolver::new(ctx, &proj);
        let vis = RenderVisualParams::default();
        let mut max_isect = 0usize;
        for _ in 0..120 {
            gpu.step_async(1.0 / 60.0, 36, 2, vis);
            max_isect = max_isect.max(gpu.get_telemetry().intersection_count);
        }
        let pos = gpu.readback_positions();
        let tel = gpu.get_telemetry();
        let exact_end = count_non_adjacent_tri_intersections(&gpu.mesh, &pos);
        assert!(
            pos.iter().all(|v| v.is_finite()),
            "50cm 1.0cm arm positions must be finite"
        );
        assert!(
            max_isect < 80 && exact_end < 30,
            "50cm 1.0cm lifting arm must not collapse with intersections (max={max_isect}, end={exact_end})"
        );
        assert!(
            tel.volumes[0].volume_liters > 6.5 && tel.overall_safety_factor > 1.0,
            "50cm 1.0cm lifting arm must hold healthy volume and SF (V1={:.2}L, SF={:.2})",
            tel.volumes[0].volume_liters,
            tel.overall_safety_factor
        );
    }
}

#[test]
fn verify_cross_seam_bending_star_tjunction_and_small_fixes() {
    use std::collections::HashSet;

    // 1. Cross-seam bending hinges exist across cylinder shell seams, and no duplicate stitches occur.
    let raw = std::fs::read_to_string("samples/tube.json").expect("read tube.json");
    let tube_proj: InflatableProject = serde_json::from_str(&raw).expect("parse tube.json");
    let mesh = crate::sim::mesher::build_sim_mesh(&tube_proj);

    // Check zero duplicate (min, max) stitch pairs across closed caps and corners
    let mut stitch_set = HashSet::new();
    for st in &mesh.seam_stitches {
        let key = if st.v_a < st.v_b {
            (st.v_a, st.v_b)
        } else {
            (st.v_b, st.v_a)
        };
        assert!(
            stitch_set.insert(key),
            "Duplicate stitch pair detected: ({}, {})",
            st.v_a,
            st.v_b
        );
    }

    // Check cross-seam bending hinges exist (hinge whose opp0 and opp1 are on different pieces OR
    // across a self-closing cylinder seam where opp0/opp1 are far apart in UV space).
    let cross_seam_bends = mesh
        .bending_pairs
        .iter()
        .filter(|bp| {
            let p0 = mesh.vert_piece_idx[bp.opp0];
            let p1 = mesh.vert_piece_idx[bp.opp1];
            if p0 != p1 {
                return true;
            }
            let du = mesh.rest_uv[bp.opp0 * 2] - mesh.rest_uv[bp.opp1 * 2];
            let dv = mesh.rest_uv[bp.opp0 * 2 + 1] - mesh.rest_uv[bp.opp1 * 2 + 1];
            du.hypot(dv) > mesh.avg_edge_length_m * 3.0
        })
        .count();
    assert!(
        cross_seam_bends >= 10,
        "Expected cross-seam bending hinges on cylinder seams, found {cross_seam_bends}"
    );

    // 2. 3-way T-junction uses symmetric hub-equivalent stiffness_scale = 0.5 (constant per-member
    //    stiffness instead of k(k-1)/2 blow-up) and renders all 3 member branches in 3D seam edges.
    let a = create_rectangle_piece(Some("pa"), "A", 12.0, 12.0, 0.0, 0.0, Some(1), None);
    let b = create_rectangle_piece(Some("pb"), "B", 12.0, 12.0, 16.0, 0.0, Some(2), None);
    let c = create_rectangle_piece(Some("pc"), "C", 12.0, 12.0, 32.0, 0.0, Some(1), Some(2));
    let t_seam = Seam {
        id: "t_junc".into(),
        name: "T Junction".into(),
        color: "#FF0000".into(),
        lock_length: false,
        fold_hint: SeamFoldHint::Auto,
        construction: SeamConstruction::Auto,
        symmetry: crate::model::types::SeamSymmetryMode::Off,
        members: vec![
            SeamMember {
                piece_id: "pa".into(),
                kind: SeamMemberKind::Boundary,
                side_index: Some(1),
                internal_line_id: None,
                reverse: false,
            },
            SeamMember {
                piece_id: "pb".into(),
                kind: SeamMemberKind::Boundary,
                side_index: Some(3),
                internal_line_id: None,
                reverse: true,
            },
            SeamMember {
                piece_id: "pc".into(),
                kind: SeamMemberKind::Boundary,
                side_index: Some(3),
                internal_line_id: None,
                reverse: true,
            },
        ],
    };
    let mut t_proj = tube_proj.clone();
    t_proj.pieces = vec![a, b, c];
    t_proj.seams = vec![t_seam];
    t_proj.sim_settings.mesh_resolution_cm = 3.0;
    let t_mesh = crate::sim::mesher::build_sim_mesh(&t_proj);
    // 12 cm / 3 cm = 4 segs -> 5 vertices along seam -> 3 pairs/vertex = 15 stitches, each with stiffness_scale = 0.5
    assert_eq!(t_mesh.seam_stitches.len(), 15);
    assert!(
        t_mesh
            .seam_stitches
            .iter()
            .all(|st| (st.stiffness_scale - 0.5).abs() < 1e-9),
        "3-way T-junction stitches must use hub-equivalent stiffness_scale = 0.5"
    );
    // All 3 member branches must appear in seam_render_edges (3 * 4 = 12 edges)
    assert_eq!(
        t_mesh.seam_render_edges.len(),
        12,
        "3-way T-junction must render all 3 member branches in 3D seam edges"
    );

    // 3. Chamber ID >= 32 (no 32-chamber table truncation) pressurizes identically to chamber ID 1.
    let mut p_id1 = create_simple_pillow_preset();
    p_id1.sim_settings.contact_enabled = false;
    p_id1.chambers[0].pressure_kpa = 20.0;
    let mut p_id50 = p_id1.clone();
    p_id50.chambers[0].id = 50;
    for pc in &mut p_id50.pieces {
        if pc.chamber_in == Some(1) {
            pc.chamber_in = Some(50);
        }
        if pc.chamber_out == Some(1) {
            pc.chamber_out = Some(50);
        }
    }
    let mut s1 = InflatableSolver::new(&p_id1);
    let mut s50 = InflatableSolver::new(&p_id50);
    for _ in 0..40 {
        s1.step(1.0 / 60.0, 18, 2);
        s50.step(1.0 / 60.0, 18, 2);
    }
    let v1 = s1.get_telemetry().volumes[0].volume_liters;
    let v50 = s50.get_telemetry().volumes[0].volume_liters;
    assert!(
        v50 > 1.0 && (v50 - v1).abs() < 1e-6,
        "Chamber ID 50 must inflate identically to ID 1: V1={v1:.4}L vs V50={v50:.4}L"
    );

    // 4. Isotropic mode stiffness is consistent between new() and update_live_parameters().
    let mut iso_proj = p_id1.clone();
    iso_proj.material.orthotropic_enabled = Some(false);
    let mut iso_a = InflatableSolver::new(&iso_proj);
    let mut iso_b = InflatableSolver::new(&iso_proj);
    iso_b.update_live_parameters(&iso_proj);
    for _ in 0..30 {
        iso_a.step(1.0 / 60.0, 18, 2);
        iso_b.step(1.0 / 60.0, 18, 2);
    }
    let va = iso_a.get_telemetry().volumes[0].volume_liters;
    let vb = iso_b.get_telemetry().volumes[0].volume_liters;
    assert!(
        (va - vb).abs() < 1e-6,
        "Isotropic solver must not change stiffness on no-op update_live_parameters: {va:.5}L vs {vb:.5}L"
    );

    // 5. Grain angle updates properly under rotate_piece and apply_symmetry_transform(MirrorX).
    let mut bias_piece =
        create_rectangle_piece(Some("bp"), "Bias", 10.0, 10.0, 0.0, 0.0, Some(1), None);
    bias_piece.grain_angle_deg = Some(30.0);
    let rot_p = rotate_piece(&bias_piece, 15.0);
    assert!(
        (rot_p.grain_angle_deg.unwrap_or(0.0) - 45.0).abs() < 1e-6,
        "rotate_piece(+15°) must shift 30° grain to 45°, got {:?}",
        rot_p.grain_angle_deg
    );
    let mir_p = apply_symmetry_transform(&bias_piece, &bias_piece, SymmetryMode::MirrorX);
    assert!(
        (mir_p.grain_angle_deg.unwrap_or(0.0) - (-30.0)).abs() < 1e-6,
        "MirrorX must negate 30° grain to -30°, got {:?}",
        mir_p.grain_angle_deg
    );
}

#[test]
fn verify_gpu_vs_cpu_peak_tension_sf_and_isotropic_parity() {
    use crate::sim::{GpuInflatableSolver, RenderVisualParams};

    let Some(ctx) = crate::tests::test_gpu() else {
        return;
    };

    // 1. CPU vs GPU peak tension, seam tension, and SF parity on tube.json (contact_enabled = true)
    let raw = std::fs::read_to_string("samples/tube.json").expect("read tube.json");
    let proj: InflatableProject = serde_json::from_str(&raw).expect("parse tube.json");
    let mut cpu = InflatableSolver::new(&proj);
    let mut gpu = GpuInflatableSolver::new(ctx.clone(), &proj);
    let vis = RenderVisualParams::default();
    for _ in 0..80 {
        cpu.step(1.0 / 60.0, 24, 2);
        gpu.step_sync(1.0 / 60.0, 24, 2, vis);
    }
    let tc = cpu.get_telemetry();
    let tg = gpu.get_telemetry();
    let vol_err = (tg.volumes[0].volume_liters - tc.volumes[0].volume_liters).abs()
        / tc.volumes[0].volume_liters.max(1e-3);
    let cloth_err = (tg.max_cloth_tension_n_per_cm - tc.max_cloth_tension_n_per_cm).abs()
        / tc.max_cloth_tension_n_per_cm.max(1.0);
    let seam_err = (tg.max_seam_tension_n_per_cm - tc.max_seam_tension_n_per_cm).abs()
        / tc.max_seam_tension_n_per_cm.max(1.0);
    println!(
        "[GPU/CPU Tension Parity tube.json] V: {:.2} vs {:.2}L | cloth: {:.1} vs {:.1} N/cm | seam: {:.1} vs {:.1} N/cm | SF: {:.2} vs {:.2}",
        tg.volumes[0].volume_liters,
        tc.volumes[0].volume_liters,
        tg.max_cloth_tension_n_per_cm,
        tc.max_cloth_tension_n_per_cm,
        tg.max_seam_tension_n_per_cm,
        tc.max_seam_tension_n_per_cm,
        tg.overall_safety_factor,
        tc.overall_safety_factor
    );
    assert!(vol_err < 0.03, "Volume mismatch: {vol_err:.3}");
    assert!(
        cloth_err < 0.15,
        "GPU vs CPU peak cloth tension mismatch: {:.1} vs {:.1} N/cm",
        tg.max_cloth_tension_n_per_cm,
        tc.max_cloth_tension_n_per_cm
    );
    assert!(
        seam_err < 0.15,
        "GPU vs CPU peak seam tension mismatch: {:.1} vs {:.1} N/cm",
        tg.max_seam_tension_n_per_cm,
        tc.max_seam_tension_n_per_cm
    );

    // 2. GPU isotropic mode must report real non-zero cloth tension (not 0.0 / SF = 99.9)
    let mut iso_proj = proj.clone();
    iso_proj.material.orthotropic_enabled = Some(false);
    let mut gpu_iso = GpuInflatableSolver::new(ctx.clone(), &iso_proj);
    for _ in 0..50 {
        gpu_iso.step_sync(1.0 / 60.0, 24, 2, vis);
    }
    let t_iso = gpu_iso.get_telemetry();
    assert!(
        t_iso.max_cloth_tension_n_per_cm > 5.0 && t_iso.cloth_safety_factor < 50.0,
        "GPU isotropic mode must report real cloth tension (got {:.2} N/cm, SF={:.2})",
        t_iso.max_cloth_tension_n_per_cm,
        t_iso.cloth_safety_factor
    );

    // 3. GPU step_sync strict determinism & step_async readback parity on 50cm lifting arm (2 cm mesh)
    let arm_raw = std::fs::read_to_string("samples/lifting_arm_50cm_modelA_22deg.json")
        .expect("read lifting arm");
    let mut arm_proj = parse_project_json(&arm_raw).expect("parse lifting arm");
    arm_proj.sim_settings.mesh_resolution_cm = 2.0;
    let run_arm_sync = || {
        let mut g = GpuInflatableSolver::new(ctx.clone(), &arm_proj);
        for _ in 0..90 {
            g.step_sync(1.0 / 60.0, 36, 2, vis);
        }
        g.get_telemetry()
    };
    let run_arm_async = || {
        let mut g = GpuInflatableSolver::new(ctx.clone(), &arm_proj);
        for _ in 0..90 {
            g.step_async(1.0 / 60.0, 36, 2, vis);
        }
        g.step_sync(1.0 / 60.0, 36, 2, vis);
        g.get_telemetry()
    };
    let s1 = run_arm_sync();
    let s2 = run_arm_sync();
    let a1 = run_arm_async();
    assert!(
        (s1.overall_safety_factor - s2.overall_safety_factor).abs() < 0.02
            && (s1.volumes[0].volume_liters - s2.volumes[0].volume_liters).abs() < 0.02,
        "GPU step_sync must be strictly deterministic: SF {:.3} vs {:.3}, V {:.3} vs {:.3}L",
        s1.overall_safety_factor,
        s2.overall_safety_factor,
        s1.volumes[0].volume_liters,
        s2.volumes[0].volume_liters
    );
    let async_vol_err = (a1.volumes[0].volume_liters - s1.volumes[0].volume_liters).abs()
        / s1.volumes[0].volume_liters.max(1e-3);
    assert!(
        async_vol_err < 0.05 && a1.overall_safety_factor > 1.0,
        "GPU step_async must match step_sync cleanly (async V={:.2}L SF={:.2} vs sync V={:.2}L SF={:.2})",
        a1.volumes[0].volume_liters,
        a1.overall_safety_factor,
        s1.volumes[0].volume_liters,
        s1.overall_safety_factor
    );
}

#[test]
fn verify_validation_mode_disables_stabilization_and_reports_residual() {
    use crate::sim::solver::{STAB_BACKTRACK, STAB_COOLDOWN, STAB_STARTUP};
    let raw = std::fs::read_to_string("samples/tube.json").expect("read samples/tube.json");
    let mut proj: InflatableProject = serde_json::from_str(&raw).expect("parse samples/tube.json");
    proj.sim_settings.mesh_resolution_cm = 2.0;
    // The per-iteration base pin makes boundary stiffness depend on substeps x iterations.
    proj.sim_settings.stabilize_base = false;
    // Analytic: D = 13.14 cm, L = 52.35 cm, hoop N = P*R = 13.1 N/cm -> ~1% hoop, ~0.5% axial strain.
    let r0 = 0.0657_f64;
    let l0 = 52.35_f64 / 100.0;
    let v_analytic_l = std::f64::consts::PI * r0 * r0 * l0 * 1.0094_f64.powi(2) * 1.005 * 1000.0;

    let mut bal = InflatableSolver::new(&proj);
    bal.step(1.0 / 60.0, 36, 2);
    assert!(bal.get_telemetry().stabilization_flags & STAB_STARTUP != 0);
    for _ in 0..119 {
        bal.step(1.0 / 60.0, 36, 2);
    }
    let tb = bal.get_telemetry();

    let mut val = InflatableSolver::new(&proj);
    val.set_stabilization_modes(false, false);
    let mut flags_seen = 0u32;
    for _ in 0..120 {
        val.step(1.0 / 60.0, 96, 6);
        flags_seen |= val.get_telemetry().stabilization_flags;
    }
    let tv = val.get_telemetry();
    println!(
        "[Validation Mode] analytic V={v_analytic_l:.2}L | Balanced: V={:.3}L SF={:.2} resid={:.2e} mass×{:.0} reasons={:?} | Validation: V={:.3}L SF={:.2} resid={:.2e} mass×{:.0} reasons_seen={:?}",
        tb.volumes[0].volume_liters,
        tb.overall_safety_factor,
        tb.convergence_residual,
        tb.effective_mass_ratio,
        tb.stabilization_reasons(),
        tv.volumes[0].volume_liters,
        tv.overall_safety_factor,
        tv.convergence_residual,
        tv.effective_mass_ratio,
        crate::sim::solver::SimTelemetry {
            stabilization_flags: flags_seen,
            ..tv.clone()
        }
        .stabilization_reasons()
    );
    assert_eq!(
        flags_seen & (STAB_STARTUP | STAB_BACKTRACK | STAB_COOLDOWN),
        0
    );
    assert!(tv.convergence_residual.is_finite() && tb.convergence_residual.is_finite());
    assert!(
        tv.convergence_residual < tb.convergence_residual,
        "Validation must converge further than Balanced"
    );
    assert!(tv.effective_mass_ratio > 1.0);
    let err_b = (tb.volumes[0].volume_liters - v_analytic_l).abs();
    let err_v = (tv.volumes[0].volume_liters - v_analytic_l).abs();
    assert!(
        err_v <= err_b + 0.02,
        "Validation must be at least as close to analytic volume"
    );
}

fn run_warp_coupon(
    grain_deg: f64,
    tweak: &dyn Fn(&mut FabricMaterial),
    as_override: bool,
) -> (f64, crate::sim::solver::SimTelemetry, InflatableSolver) {
    let (width_m, len_m, force_n) = (0.12_f64, 0.36_f64, 60.0_f64);
    let mut proj = create_blank_project();
    let mut strip = create_rectangle_piece(
        Some("strip"),
        "Coupon",
        width_m * 100.0,
        len_m * 100.0,
        0.0,
        0.0,
        None,
        None,
    );
    strip.grain_angle_deg = Some(grain_deg);
    proj.chambers.clear();
    proj.material.tensile_stiffness_n_per_mm = 100.0;
    proj.material.orthotropic_enabled = Some(true);
    proj.material.weft_stiffness_ratio = Some(1.0);
    proj.material.bias_shear_ratio = Some(0.15);
    proj.material.shear_lock_deg = Some(45.0);
    proj.material.cloth_break_strength_n_per_cm = 100.0;
    let mut m = proj.material.clone();
    tweak(&mut m);
    if as_override {
        strip.material_override = Some(m);
    } else {
        proj.material = m;
    }
    proj.pieces = vec![strip];
    proj.sim_settings.contact_enabled = false;
    proj.sim_settings.floor_enabled = false;
    proj.sim_settings.press_plate_enabled = false;
    proj.sim_settings.stabilize_base = false;
    proj.sim_settings.gravity_enabled = false;
    proj.sim_settings.mesh_resolution_cm = 3.0;

    let mut solver = InflatableSolver::new(&proj);
    let n_v = solver.mesh.num_vertices;
    let (mut min_v, mut max_v) = (f64::INFINITY, f64::NEG_INFINITY);
    for i in 0..n_v {
        let v = solver.mesh.rest_uv[i * 2 + 1];
        min_v = min_v.min(v);
        max_v = max_v.max(v);
    }
    let mut top = Vec::new();
    for i in 0..n_v {
        let v = solver.mesh.rest_uv[i * 2 + 1];
        if v <= min_v + 1e-4 {
            solver.inv_mass[i] = 0.0;
        } else if v >= max_v - 1e-4 {
            top.push(i);
        }
    }
    top.sort_by(|&a, &b| solver.mesh.rest_uv[a * 2].total_cmp(&solver.mesh.rest_uv[b * 2]));
    let u = |k: usize| solver.mesh.rest_uv[top[k] * 2];
    let w: Vec<f64> = (0..top.len())
        .map(|k| {
            let mut s = 0.0;
            if k > 0 {
                s += 0.5 * (u(k) - u(k - 1)).abs();
            }
            if k + 1 < top.len() {
                s += 0.5 * (u(k + 1) - u(k)).abs();
            }
            s / width_m
        })
        .collect();
    let dt = 1.0 / 1440.0;
    for _ in 0..2400 {
        for (k, &vi) in top.iter().enumerate() {
            solver.velocities[vi * 3 + 1] += force_n * w[k] * solver.inv_mass[vi] * dt;
        }
        solver.step(dt, 1, 6);
    }
    let avg = |p: &[f64]| top.iter().map(|&vi| p[vi * 3 + 1]).sum::<f64>() / top.len() as f64;
    let eps = (avg(&solver.positions) - avg(&solver.mesh.init_positions)) / len_m;
    let tel = solver.get_telemetry();
    (eps, tel, solver)
}

#[test]
fn verify_per_piece_material_jcurve_directional_strength_and_bending() {
    use crate::sim::materials::MaterialTable;
    let none = |_: &mut FabricMaterial| {};
    let jcurve = |m: &mut FabricMaterial| {
        m.warp_crimp_pct = Some(1.0);
        m.weft_crimp_pct = Some(1.0);
        m.toe_stiffness_ratio = Some(0.25);
    };
    let soft = |m: &mut FabricMaterial| {
        m.tensile_stiffness_n_per_mm = 50.0;
        m.areal_density_gsm = 500.0;
    };
    let weak_weft = |m: &mut FabricMaterial| m.weft_break_strength_n_per_cm = Some(25.0);

    let (e_lin, t_lin, _) = run_warp_coupon(0.0, &none, false);
    let (e_j, _, _) = run_warp_coupon(0.0, &jcurve, false);
    let (e_ov, _, s_ov) = run_warp_coupon(0.0, &soft, true);
    let (_, t_warp_load, _) = run_warp_coupon(0.0, &weak_weft, false);
    let (_, t_weft_load, _) = run_warp_coupon(90.0, &weak_weft, false);
    println!(
        "[Item 6] linear eps={:.3}% (0.500) | J-curve eps={:.3}% (1.250) | override E/2 eps={:.3}% (1.000) | SF lin={:.2} warp-load weak-weft={:.2} weft-load weak-weft={:.2}",
        e_lin * 100.0,
        e_j * 100.0,
        e_ov * 100.0,
        t_lin.cloth_safety_factor,
        t_warp_load.cloth_safety_factor,
        t_weft_load.cloth_safety_factor
    );
    assert!((e_lin - 0.005).abs() < 0.0006);
    assert!((e_j - 0.0125).abs() < 0.0012, "J-curve strain {e_j}");
    assert!((e_ov - 0.010).abs() < 0.0012, "override strain {e_ov}");
    assert!(
        (t_warp_load.cloth_safety_factor - t_lin.cloth_safety_factor).abs()
            < 0.1 * t_lin.cloth_safety_factor
    );
    assert!(t_weft_load.cloth_safety_factor < 0.35 * t_lin.cloth_safety_factor);
    let area: f64 = s_ov.mesh.tri_rest_area.iter().sum();
    let mass: f64 = s_ov.true_mass.iter().sum();
    assert!(
        (mass - area * 0.5).abs() < 0.05 * area * 0.5,
        "override gsm mass {mass} vs {}",
        area * 0.5
    );

    // Directional bending: hinges along weft bend warp yarns (B_warp), hinges along warp bend weft.
    let mut proj = create_blank_project();
    let piece = create_rectangle_piece(Some("p"), "Panel", 20.0, 20.0, 0.0, 0.0, None, None);
    proj.chambers.clear();
    proj.pieces = vec![piece];
    proj.material.weft_bending_factor = Some(proj.material.bending_factor * 0.25);
    proj.sim_settings.mesh_resolution_cm = 2.0;
    let mesh = crate::sim::build_sim_mesh(&proj);
    let tab = MaterialTable::build(&proj, &mesh);
    for (bp, &sc) in mesh.bending_pairs.iter().zip(&tab.hinge_scale) {
        let du = mesh.rest_uv[bp.e1 * 2] - mesh.rest_uv[bp.e0 * 2];
        let dv = mesh.rest_uv[bp.e1 * 2 + 1] - mesh.rest_uv[bp.e0 * 2 + 1];
        let l2 = du * du + dv * dv;
        let expect = (du * du + 0.25 * dv * dv) / l2;
        assert!((sc - expect).abs() < 1e-9, "hinge scale {sc} vs {expect}");
    }
    let lo = tab.hinge_scale.iter().copied().fold(f64::MAX, f64::min);
    let hi = tab.hinge_scale.iter().copied().fold(0.0, f64::max);
    assert!(lo < 0.5 && hi > 0.75, "hinge anisotropy {lo}..{hi}");
}

#[test]
fn verify_gpu_vs_cpu_per_piece_material_and_jcurve_parity() {
    use crate::sim::{GpuInflatableSolver, RenderVisualParams};
    let Some(ctx) = crate::tests::test_gpu() else {
        return;
    };
    let raw = std::fs::read_to_string("samples/tube.json").expect("read tube.json");
    let mut proj: InflatableProject = serde_json::from_str(&raw).expect("parse tube.json");
    proj.sim_settings.mesh_resolution_cm = 2.0;
    proj.sim_settings.stabilize_base = false;
    let base = proj.clone();
    // Soft, heavy, J-curved, weak-weft body with the project fabric on the caps
    let mut body = proj.material.clone();
    body.tensile_stiffness_n_per_mm *= 0.5;
    body.areal_density_gsm *= 1.5;
    body.warp_crimp_pct = Some(1.5);
    body.weft_crimp_pct = Some(1.5);
    body.toe_stiffness_ratio = Some(0.3);
    body.weft_break_strength_n_per_cm = Some(body.cloth_break_strength_n_per_cm * 0.4);
    body.weft_bending_factor = Some(body.bending_factor * 0.5);
    let rect = proj
        .pieces
        .iter_mut()
        .find(|p| p.name == "Rectangle")
        .expect("rectangle");
    rect.material_override = Some(body);

    let vis = RenderVisualParams::default();
    let run = |p: &InflatableProject| {
        let mut cpu = InflatableSolver::new(p);
        let mut gpu = GpuInflatableSolver::new(ctx.clone(), p);
        for _ in 0..120 {
            cpu.step(1.0 / 60.0, 36, 2);
            gpu.step_sync(1.0 / 60.0, 36, 2, vis);
        }
        (cpu.get_telemetry(), gpu.get_telemetry())
    };
    let (c0, g0) = run(&base);
    let (c1, g1) = run(&proj);
    println!(
        "[Item 6 parity] base CPU V={:.3} SFc={:.2} | GPU V={:.3} SFc={:.2} || multi CPU V={:.3} SFc={:.2} strain={:.2}% | GPU V={:.3} SFc={:.2} strain={:.2}%",
        c0.volumes[0].volume_liters,
        c0.cloth_safety_factor,
        g0.volumes[0].volume_liters,
        g0.cloth_safety_factor,
        c1.volumes[0].volume_liters,
        c1.cloth_safety_factor,
        c1.max_cloth_strain_pct,
        g1.volumes[0].volume_liters,
        g1.cloth_safety_factor,
        g1.max_cloth_strain_pct
    );
    let rel = |a: f64, b: f64| (a - b).abs() / b.abs().max(1e-6);
    assert!(
        c1.volumes[0].volume_liters > c0.volumes[0].volume_liters * 1.01,
        "soft J-curved body must inflate more"
    );
    assert!(
        c1.cloth_safety_factor < c0.cloth_safety_factor,
        "weak weft must lower cloth SF"
    );
    assert!(rel(g1.volumes[0].volume_liters, c1.volumes[0].volume_liters) < 0.03);
    assert!(rel(g1.cloth_safety_factor, c1.cloth_safety_factor) < 0.2);
    assert!(rel(g0.cloth_safety_factor, c0.cloth_safety_factor) < 0.2);
}

#[test]
fn verify_mesh_independent_failure_metric_cpu_and_gpu() {
    use crate::sim::{GpuInflatableSolver, RenderVisualParams};
    let raw = std::fs::read_to_string("samples/tube.json").expect("read tube.json");
    let mut avg_cloth = Vec::new();
    let mut peak_cloth = Vec::new();
    let mut avg_seam = Vec::new();
    let mut peak_seam = Vec::new();

    for &res in &[2.5_f64, 1.5, 1.0] {
        let mut proj: InflatableProject = serde_json::from_str(&raw).expect("parse tube.json");
        proj.sim_settings.mesh_resolution_cm = res;
        let mut solver = InflatableSolver::new(&proj);
        for _ in 0..100 {
            solver.step(1.0 / 60.0, 24, 2);
        }
        let t = solver.get_telemetry();
        println!(
            "[Item 8 res={res:.1}cm] avg_cloth={:.2} (peak={:.2}) N/cm | avg_seam={:.2} (peak={:.2}) N/cm | SF={:.2}x (peakSF={:.2}x)",
            t.max_cloth_tension_n_per_cm,
            t.peak_nodal_cloth_tension_n_per_cm,
            t.max_seam_tension_n_per_cm,
            t.peak_nodal_seam_tension_n_per_cm,
            t.overall_safety_factor,
            t.peak_nodal_safety_factor,
        );
        assert!(
            t.peak_nodal_cloth_tension_n_per_cm + 1e-6 >= t.max_cloth_tension_n_per_cm,
            "raw peak cloth tension must be >= 1.5 cm averaged tension"
        );
        assert!(
            t.peak_nodal_seam_tension_n_per_cm + 1e-6 >= t.max_seam_tension_n_per_cm,
            "raw peak seam tension must be >= 1.5 cm averaged seam tension"
        );
        assert!(
            t.peak_nodal_safety_factor <= t.overall_safety_factor + 1e-6,
            "raw nodal SF must be <= averaged design SF"
        );
        avg_cloth.push(t.max_cloth_tension_n_per_cm);
        peak_cloth.push(t.peak_nodal_cloth_tension_n_per_cm);
        avg_seam.push(t.max_seam_tension_n_per_cm);
        peak_seam.push(t.peak_nodal_seam_tension_n_per_cm);
    }

    let spread = |vals: &[f64]| {
        let lo = vals.iter().copied().fold(f64::INFINITY, f64::min);
        let hi = vals.iter().copied().fold(0.0_f64, f64::max);
        (hi - lo) / lo.max(1e-6)
    };
    let s_avg_cloth = spread(&avg_cloth);
    let s_peak_cloth = spread(&peak_cloth);
    let s_avg_seam = spread(&avg_seam);
    let s_peak_seam = spread(&peak_seam);
    println!(
        "[Item 8 spread 2.5->1.0cm] cloth avg={:.1}% vs raw={:.1}% | seam avg={:.1}% vs raw={:.1}%",
        s_avg_cloth * 100.0,
        s_peak_cloth * 100.0,
        s_avg_seam * 100.0,
        s_peak_seam * 100.0,
    );
    assert!(
        s_avg_cloth < 0.20,
        "1.5 cm averaged cloth tension must stay mesh-convergent (<20%), got {:.1}%",
        s_avg_cloth * 100.0
    );
    assert!(
        s_avg_seam < 0.15,
        "1.5 cm averaged seam tension must stay mesh-convergent (<15%), got {:.1}%",
        s_avg_seam * 100.0
    );

    if let Some(ctx) = crate::tests::test_gpu() {
        let mut proj: InflatableProject = serde_json::from_str(&raw).expect("parse tube.json");
        proj.sim_settings.mesh_resolution_cm = 1.5;
        let mut cpu = InflatableSolver::new(&proj);
        let mut gpu = GpuInflatableSolver::new(ctx, &proj);
        let vis = RenderVisualParams::default();
        for _ in 0..80 {
            cpu.step(1.0 / 60.0, 24, 2);
            gpu.step_sync(1.0 / 60.0, 24, 2, vis);
        }
        let tc = cpu.get_telemetry();
        let tg = gpu.get_telemetry();
        let rel = |a: f64, b: f64| (a - b).abs() / b.abs().max(1e-6);
        println!(
            "[Item 8 GPU vs CPU] avg_cloth {:.2} vs {:.2} | peak_cloth {:.2} vs {:.2} | avg_seam {:.2} vs {:.2} | peak_seam {:.2} vs {:.2}",
            tg.max_cloth_tension_n_per_cm,
            tc.max_cloth_tension_n_per_cm,
            tg.peak_nodal_cloth_tension_n_per_cm,
            tc.peak_nodal_cloth_tension_n_per_cm,
            tg.max_seam_tension_n_per_cm,
            tc.max_seam_tension_n_per_cm,
            tg.peak_nodal_seam_tension_n_per_cm,
            tc.peak_nodal_seam_tension_n_per_cm,
        );
        assert!(rel(tg.max_cloth_tension_n_per_cm, tc.max_cloth_tension_n_per_cm) < 0.12);
        assert!(rel(tg.max_seam_tension_n_per_cm, tc.max_seam_tension_n_per_cm) < 0.12);
        assert!(
            rel(
                tg.peak_nodal_cloth_tension_n_per_cm,
                tc.peak_nodal_cloth_tension_n_per_cm
            ) < 0.18
        );
        assert!(
            rel(
                tg.peak_nodal_seam_tension_n_per_cm,
                tc.peak_nodal_seam_tension_n_per_cm
            ) < 0.18
        );
    }
}

#[test]
fn verify_seam_stiffness_per_unit_length_slip_and_leakage_cpu_and_gpu() {
    use crate::sim::{GpuInflatableSolver, RenderVisualParams};
    let raw = std::fs::read_to_string("samples/tube.json").expect("read tube.json");

    // 1. Seam stiffness per unit length (k ∝ spacing_m): compliant seam opening must be
    //    resolution-independent across 2.5 cm vs 1.25 cm meshes!
    let mean_seam_gap_mm = |res_cm: f64, k_n_cm_mm: Option<f64>, slip_n_cm: Option<f64>| -> f64 {
        let mut proj: InflatableProject = serde_json::from_str(&raw).expect("parse tube.json");
        proj.sim_settings.mesh_resolution_cm = res_cm;
        proj.material.seam_stiffness_n_per_cm_per_mm = k_n_cm_mm;
        proj.material.seam_slip_n_per_cm = slip_n_cm;
        let mut solver = InflatableSolver::new(&proj);
        for _ in 0..90 {
            solver.step(1.0 / 60.0, 24, 2);
        }
        let mut sum_gap = 0.0;
        let mut sum_len = 0.0;
        for st in &solver.mesh.seam_stitches {
            let (a, b) = (st.v_a * 3, st.v_b * 3);
            let d = ((solver.positions[b] - solver.positions[a]).powi(2)
                + (solver.positions[b + 1] - solver.positions[a + 1]).powi(2)
                + (solver.positions[b + 2] - solver.positions[a + 2]).powi(2))
            .sqrt();
            sum_gap += d * st.spacing_m;
            sum_len += st.spacing_m;
        }
        (sum_gap / sum_len.max(1e-9)) * 1000.0
    };

    let gap_coarse = mean_seam_gap_mm(2.5, Some(10.0), None);
    let gap_fine = mean_seam_gap_mm(1.25, Some(10.0), None);
    let gap_slip = mean_seam_gap_mm(2.0, Some(10.0), Some(5.0));
    let gap_noslip = mean_seam_gap_mm(2.0, Some(10.0), None);
    println!(
        "[Item 9 seam compliance] 2.5cm={:.3}mm vs 1.25cm={:.3}mm | noslip={:.3}mm vs slip@5N/cm={:.3}mm",
        gap_coarse, gap_fine, gap_noslip, gap_slip
    );
    let res_err = (gap_coarse - gap_fine).abs() / gap_coarse.max(1e-6);
    assert!(
        gap_coarse > 0.5 && res_err < 0.15,
        "compliant seam opening must be resolution-independent (2.5cm={gap_coarse:.3}mm vs 1.25cm={gap_fine:.3}mm, err={:.1}%)",
        res_err * 100.0
    );
    assert!(
        gap_slip > gap_noslip * 1.4,
        "seam slip above 5 N/cm must noticeably increase seam opening ({gap_slip:.3} vs {gap_noslip:.3}mm)"
    );

    // 2. Sealed chamber pinhole + seam micro-leakage decay on CPU & GPU
    //    Inflate first so the chamber is fully formed at ~40 kPa, then seal and observe leak decay.
    let mut leak_proj: InflatableProject = serde_json::from_str(&raw).expect("parse tube.json");
    leak_proj.sim_settings.mesh_resolution_cm = 2.0;
    leak_proj.chambers[0].sealed = false;
    leak_proj.chambers[0].pressure_kpa = 40.0;
    leak_proj.chambers[0].leak_orifice_mm = Some(1.2);
    leak_proj.material.seam_leak_mm2_per_m = Some(0.5);

    let mut cpu = InflatableSolver::new(&leak_proj);
    cpu.set_stabilization_modes(false, false);
    for _ in 0..45 {
        cpu.step(1.0 / 60.0, 24, 2);
    }
    let mut sealed_proj = leak_proj.clone();
    sealed_proj.chambers[0].sealed = true;
    cpu.update_live_parameters(&sealed_proj);
    let p_cpu_start = cpu.get_telemetry().volumes[0].pressure_kpa;
    for _ in 0..120 {
        cpu.step(1.0 / 60.0, 24, 2);
    }
    let p_cpu_end = cpu.get_telemetry().volumes[0].pressure_kpa;
    println!(
        "[Item 9 leakage CPU] P: {:.2} -> {:.2} kPa over 2.0 s",
        p_cpu_start, p_cpu_end
    );
    assert!(
        p_cpu_start > 30.0 && p_cpu_end < p_cpu_start * 0.90 && p_cpu_end > 5.0,
        "leaky sealed chamber must bleed pressure smoothly ({p_cpu_start:.2} -> {p_cpu_end:.2} kPa)"
    );

    if let Some(ctx) = crate::tests::test_gpu() {
        let mut gpu = GpuInflatableSolver::new(ctx, &leak_proj);
        gpu.set_stabilization_modes(false, false);
        let vis = RenderVisualParams::default();
        for _ in 0..45 {
            gpu.step_sync(1.0 / 60.0, 24, 2, vis);
        }
        gpu.update_live_parameters(&sealed_proj);
        let p_gpu_start = gpu.get_telemetry().volumes[0].pressure_kpa;
        for _ in 0..120 {
            gpu.step_sync(1.0 / 60.0, 24, 2, vis);
        }
        let p_gpu_end = gpu.get_telemetry().volumes[0].pressure_kpa;
        println!(
            "[Item 9 leakage GPU] P: {:.2} -> {:.2} kPa over 2.0 s",
            p_gpu_start, p_gpu_end
        );
        let p_err = (p_gpu_end - p_cpu_end).abs() / p_cpu_end.max(1.0);
        assert!(
            p_gpu_end < p_gpu_start * 0.90 && p_err < 0.05,
            "GPU leakage must match CPU ({p_gpu_end:.2} vs {p_cpu_end:.2} kPa, err={:.1}%)",
            p_err * 100.0
        );
    }
}

#[test]
fn verify_thermodynamics_vent_ordering_and_vacuum_cpu_and_gpu() {
    use crate::sim::pneumatics::{
        ChamberGasState, GAMMA_AIR, P_ATM_PA, T_AIR_K, ValveAction, air_mass_from_pv,
        coupled_hose_valve_vent_flow_kg_s, coupled_valve_hose_flow_at_temp_kg_s,
        orifice_mass_flow_at_temp_kg_s, step_chamber_gas_substeps,
    };
    use crate::sim::{GpuInflatableSolver, RenderVisualParams};

    // 1. Upstream temperature in ISO 6358 orifice: mdot ∝ 1 / sqrt(T_up)
    let q_cold = orifice_mass_flow_at_temp_kg_s(250_000.0, P_ATM_PA, 0.002, T_AIR_K);
    let q_hot = orifice_mass_flow_at_temp_kg_s(250_000.0, P_ATM_PA, 0.002, 420.0);
    let ratio_t = q_hot / q_cold;
    let expect_ratio = (T_AIR_K / 420.0).sqrt();
    assert!(
        (ratio_t - expect_ratio).abs() < 1e-3,
        "orifice mdot must scale as 1/sqrt(T_up): got {ratio_t:.5} vs {expect_ratio:.5}"
    );

    // 2. Vent ordering (hose -> valve) vs fill ordering (valve -> hose) in choked/semi-choked regime
    let q_vh =
        coupled_valve_hose_flow_at_temp_kg_s(400_000.0, P_ATM_PA, 0.003, 0.004, 3.0, T_AIR_K);
    let q_hv = coupled_hose_valve_vent_flow_kg_s(400_000.0, P_ATM_PA, 0.003, 0.004, 3.0, T_AIR_K);
    println!(
        "[Item 10 flow order] valve->hose={:.3}g/s vs hose->valve(vent)={:.3}g/s",
        q_vh * 1e3,
        q_hv * 1e3
    );
    assert!(
        q_hv > 0.0 && q_hv < q_vh * 0.96,
        "hose->valve vent ordering must yield lower flow than valve->hose ({:.3} vs {:.3} g/s)",
        q_hv * 1e3,
        q_vh * 1e3
    );

    // 3. Open-system first-law fill heating (h_in = c_p*T_res) & isentropic vent cooling (gamma - 1 = 0.4)
    let vol = 0.002; // 2 L
    let mut g_fill = ChamberGasState::from_chamber(true, 4.0, 8.0, 0.2);
    g_fill.surface_area_m2 = 0.005; // tiny wall area -> nearly adiabatic over 0.15 s
    g_fill.air_mass_kg = air_mass_from_pv(0.0, vol);
    g_fill.last_volume_m3 = vol;
    g_fill.mass_initialized = true;
    g_fill.valve = ValveAction::Inflate;
    let m0 = g_fill.air_mass_kg;
    step_chamber_gas_substeps(&mut g_fill, vol, 200_000.0, 0.15, 60);
    let m1 = g_fill.air_mass_kg;
    let t_adiabatic_fill = (m0 * T_AIR_K + (m1 - m0) * GAMMA_AIR * T_AIR_K) / m1;
    println!(
        "[Item 10 fill heat] m: {:.2}->{:.2}g | T={:.2}K (adiabatic exact={:.2}K)",
        m0 * 1e3,
        m1 * 1e3,
        g_fill.temp_k,
        t_adiabatic_fill
    );
    assert!(
        g_fill.temp_k > T_AIR_K + 15.0 && (g_fill.temp_k - t_adiabatic_fill).abs() < 3.0,
        "rapid fill must heat per h_in = c_p*T_res ({:.2}K vs {:.2}K)",
        g_fill.temp_k,
        t_adiabatic_fill
    );

    let mut g_vent = ChamberGasState::from_chamber(true, 4.0, 8.0, 0.2);
    g_vent.surface_area_m2 = 0.005;
    g_vent.air_mass_kg = air_mass_from_pv(150_000.0, vol);
    g_vent.last_volume_m3 = vol;
    g_vent.mass_initialized = true;
    g_vent.valve = ValveAction::Vent;
    let mv0 = g_vent.air_mass_kg;
    step_chamber_gas_substeps(&mut g_vent, vol, 200_000.0, 0.15, 60);
    let mv1 = g_vent.air_mass_kg;
    let t_adiabatic_vent = T_AIR_K * (mv1 / mv0).powf(GAMMA_AIR - 1.0);
    println!(
        "[Item 10 vent cool] m: {:.2}->{:.2}g | T={:.2}K (isentropic exact={:.2}K)",
        mv0 * 1e3,
        mv1 * 1e3,
        g_vent.temp_k,
        t_adiabatic_vent
    );
    assert!(
        g_vent.temp_k < T_AIR_K - 10.0 && (g_vent.temp_k - t_adiabatic_vent).abs() < 3.0,
        "rapid vent must cool isentropically with gamma-1=0.4 ({:.2}K vs {:.2}K)",
        g_vent.temp_k,
        t_adiabatic_vent
    );

    // 4. V/A thermal relaxation scaling: high-area chamber cools much faster than low-area chamber
    let vol_relax = 0.010;
    let mut g_lo_a = ChamberGasState::from_chamber(true, 2.0, 4.0, 1.0);
    g_lo_a.surface_area_m2 = 0.08;
    g_lo_a.air_mass_kg = air_mass_from_pv(50_000.0, vol_relax);
    g_lo_a.temp_k = T_AIR_K + 50.0;
    g_lo_a.last_volume_m3 = vol_relax;
    let mut g_hi_a = g_lo_a;
    g_hi_a.surface_area_m2 = 0.40;
    step_chamber_gas_substeps(&mut g_lo_a, vol_relax, 200_000.0, 1.0, 20);
    step_chamber_gas_substeps(&mut g_hi_a, vol_relax, 200_000.0, 1.0, 20);
    assert!(
        g_lo_a.temp_k > g_hi_a.temp_k + 12.0,
        "smaller surface area must relax slower ({:.1}K vs {:.1}K)",
        g_lo_a.temp_k,
        g_hi_a.temp_k
    );

    // 5. Negative gauge pressure (vacuum) on CPU & GPU:
    //    (a) Regulated vacuum (-20 kPa) collapses an initially inflated tube
    //    (b) Sealed vacuum reservoir (-70 kPa, 5 mm valve) evacuates air mass & pulls negative gauge pressure
    let raw = std::fs::read_to_string("samples/tube.json").expect("read tube.json");
    let mut vac_proj: InflatableProject = serde_json::from_str(&raw).expect("parse tube.json");
    vac_proj.sim_settings.mesh_resolution_cm = 2.5;
    vac_proj.sim_settings.contact_enabled = false;
    vac_proj.chambers[0].sealed = false;
    vac_proj.chambers[0].pressure_kpa = 20.0;
    let mut cpu = InflatableSolver::new(&vac_proj);
    cpu.set_stabilization_modes(false, false);
    for _ in 0..30 {
        cpu.step(1.0 / 60.0, 24, 2);
    }
    let v_pos = cpu.get_telemetry().volumes[0].volume_liters;

    // (a) Regulated vacuum (-15 kPa)
    let mut reg_vac = vac_proj.clone();
    reg_vac.chambers[0].pressure_kpa = -15.0;
    cpu.update_live_parameters(&reg_vac);
    for _ in 0..40 {
        cpu.step(1.0 / 60.0, 24, 2);
    }
    let t_reg_cpu = cpu.get_telemetry();
    let p_reg_cpu = t_reg_cpu.volumes[0].pressure_kpa;
    let v_reg_cpu = t_reg_cpu.volumes[0].volume_liters;
    println!(
        "[Item 10 regulated vacuum CPU] V: {v_pos:.2} -> {v_reg_cpu:.2} L | P={p_reg_cpu:.2} kPa"
    );
    assert!(
        p_reg_cpu < -14.0 && v_reg_cpu < v_pos * 0.92,
        "regulated vacuum must apply negative gauge pressure and collapse tube (P={p_reg_cpu:.2} kPa, V={v_reg_cpu:.2} vs {v_pos:.2} L)"
    );

    // (b) Sealed vacuum reservoir evacuation from 0 kPa
    let mut cpu2 = InflatableSolver::new(&vac_proj);
    cpu2.set_stabilization_modes(false, false);
    for _ in 0..30 {
        cpu2.step(1.0 / 60.0, 24, 2);
    }
    let mut vac_cmd = vac_proj.clone();
    vac_cmd.chambers[0].sealed = true;
    vac_cmd.chambers[0].pressure_kpa = 0.0;
    vac_cmd.chambers[0].valve_orifice_mm = 6.0;
    vac_cmd.chambers[0].hose_inner_diam_mm = 8.0;
    vac_cmd.sim_settings.reservoir_pressure_kpa = -70.0;
    cpu2.update_live_parameters(&vac_cmd);
    let m_before_vac = cpu2.get_telemetry().volumes[0].air_mass_g;
    cpu2.set_chamber_valve(1, ValveAction::Inflate); // connect to -70 kPa vacuum reservoir
    for _ in 0..60 {
        cpu2.step(1.0 / 60.0, 24, 2);
    }
    let t_vac_cpu = cpu2.get_telemetry();
    let p_vac_cpu = t_vac_cpu.volumes[0].pressure_kpa;
    let v_vac_cpu = t_vac_cpu.volumes[0].volume_liters;
    let m_after_vac = t_vac_cpu.volumes[0].air_mass_g;
    println!(
        "[Item 10 sealed vacuum CPU] m: {m_before_vac:.2} -> {m_after_vac:.2} g | V: {v_pos:.2} -> {v_vac_cpu:.2} L | P={p_vac_cpu:.2} kPa"
    );
    assert!(
        m_after_vac < m_before_vac * 0.75 && p_vac_cpu < -0.05 && v_vac_cpu < v_pos * 0.85,
        "sealed vacuum reservoir must evacuate air mass, collapse volume, and pull negative gauge pressure (m={m_before_vac:.2}->{m_after_vac:.2}g, V={v_pos:.2}->{v_vac_cpu:.2}L, P={p_vac_cpu:.2} kPa)"
    );

    if let Some(ctx) = crate::tests::test_gpu() {
        let mut gpu = GpuInflatableSolver::new(ctx.clone(), &vac_proj);
        gpu.set_stabilization_modes(false, false);
        let vis = RenderVisualParams::default();
        for _ in 0..30 {
            gpu.step_sync(1.0 / 60.0, 24, 2, vis);
        }
        gpu.update_live_parameters(&reg_vac);
        for _ in 0..40 {
            gpu.step_sync(1.0 / 60.0, 24, 2, vis);
        }
        let t_reg_gpu = gpu.get_telemetry();
        println!(
            "[Item 10 regulated vacuum GPU] V={:.2} L | P={:.2} kPa",
            t_reg_gpu.volumes[0].volume_liters, t_reg_gpu.volumes[0].pressure_kpa
        );
        assert!(
            t_reg_gpu.volumes[0].pressure_kpa < -14.0
                && t_reg_gpu.volumes[0].volume_liters < v_pos * 0.92,
            "GPU regulated vacuum must match CPU"
        );

        let mut gpu2 = GpuInflatableSolver::new(ctx, &vac_proj);
        gpu2.set_stabilization_modes(false, false);
        for _ in 0..30 {
            gpu2.step_sync(1.0 / 60.0, 24, 2, vis);
        }
        gpu2.update_live_parameters(&vac_cmd);
        gpu2.set_chamber_valve(1, ValveAction::Inflate);
        for _ in 0..60 {
            gpu2.step_sync(1.0 / 60.0, 24, 2, vis);
        }
        let t_vac_gpu = gpu2.get_telemetry();
        let p_vac_gpu = t_vac_gpu.volumes[0].pressure_kpa;
        let m_gpu_after = t_vac_gpu.volumes[0].air_mass_g;
        println!(
            "[Item 10 sealed vacuum GPU] m={m_gpu_after:.2} g | V={:.2} L | P={p_vac_gpu:.2} kPa",
            t_vac_gpu.volumes[0].volume_liters
        );
        assert!(
            m_gpu_after < m_before_vac * 0.75
                && p_vac_gpu < -0.05
                && t_vac_gpu.volumes[0].volume_liters < v_pos * 0.85,
            "GPU sealed vacuum must evacuate air mass, collapse volume, and pull negative gauge pressure (m={m_gpu_after:.2}g, P={p_vac_gpu:.2} kPa)"
        );
    }
}

#[test]
fn verify_pneumatic_system_reservoir_valve_lag_and_regulator_cpu_and_gpu() {
    use crate::sim::pneumatics::{
        ChamberGasState, ReservoirState, ValveAction, air_mass_from_pv, step_chamber_gas_substeps,
    };
    use crate::sim::{GpuInflatableSolver, RenderVisualParams};

    // 1. Unit check: solenoid valve spool response lag (120 ms vs instant 0 ms)
    let vol = 0.005;
    let mut g_fast = ChamberGasState::from_chamber(true, 3.0, 6.0, 0.5);
    g_fast.air_mass_kg = air_mass_from_pv(0.0, vol);
    g_fast.last_volume_m3 = vol;
    g_fast.valve = ValveAction::Inflate;
    g_fast.valve_tau_s = 0.0;
    let mut g_lag = g_fast;
    g_lag.valve_tau_s = 0.12;
    let (p_fast, _) = step_chamber_gas_substeps(&mut g_fast, vol, 200_000.0, 0.15, 60);
    let (p_lag, _) = step_chamber_gas_substeps(&mut g_lag, vol, 200_000.0, 0.15, 60);
    println!(
        "[Item 11 valve lag 0.15s] instant={:.2} kPa vs 120ms_lag={:.2} kPa (spool={:.2})",
        p_fast * 1e-3,
        p_lag * 1e-3,
        g_lag.spool_pos
    );
    assert!(
        p_lag > 1_000.0 && p_lag < p_fast * 0.78 && g_lag.spool_pos > 0.5 && g_lag.spool_pos < 0.85,
        "120 ms valve lag must noticeably delay inflation over 0.15 s"
    );

    // 2. Unit check: finite reservoir tank drawdown + compressor recharge
    let mut tank = ReservoirState::from_settings(200_000.0, Some(2.0), Some(30.0));
    let p_draw = tank.step(0.0025, 0.1); // draw 2.5 g rapidly
    let p_recharged = tank.step(0.0, 2.0); // recharge 2.0 s at 30 L/min FAD
    println!(
        "[Item 11 tank] 200.0 -> draw={:.1} -> recharge(2s)={:.1} kPa",
        p_draw * 1e-3,
        p_recharged * 1e-3
    );
    assert!(
        p_draw < 120_000.0 && p_recharged > p_draw + 25_000.0 && p_recharged <= 200_001.0,
        "finite tank must draw down under load and recharge via compressor"
    );

    // 3. Full CPU + GPU test: finite reservoir drawdown + compressor recharge + flow-limited regulated mode
    let raw = std::fs::read_to_string("samples/tube.json").expect("read tube.json");
    let mut proj: InflatableProject = serde_json::from_str(&raw).expect("parse tube.json");
    proj.sim_settings.mesh_resolution_cm = 2.5;
    proj.sim_settings.contact_enabled = false;
    proj.sim_settings.reservoir_pressure_kpa = 200.0;
    proj.sim_settings.reservoir_volume_l = Some(2.0);
    proj.sim_settings.compressor_flow_lpm = Some(24.0);
    proj.sim_settings.valve_response_ms = Some(40.0);
    proj.sim_settings.regulated_flow_limited = true;
    proj.chambers[0].sealed = false;
    proj.chambers[0].pressure_kpa = 35.0;
    proj.chambers[0].valve_orifice_mm = 2.0;
    proj.chambers[0].hose_inner_diam_mm = 4.0;
    proj.chambers[0].hose_length_m = 1.0;

    let mut cpu = InflatableSolver::new(&proj);
    cpu.set_stabilization_modes(false, false);
    for _ in 0..15 {
        cpu.step(1.0 / 60.0, 24, 2);
    }
    let p_cpu_early = cpu.get_telemetry().volumes[0].pressure_kpa;
    let tank_cpu_mid = cpu.reservoir.pressure_pa * 1e-3;
    for _ in 0..120 {
        cpu.step(1.0 / 60.0, 24, 2);
    }
    let p_cpu_steady = cpu.get_telemetry().volumes[0].pressure_kpa;
    let tank_cpu_drawn = cpu.reservoir.pressure_pa * 1e-3;
    for _ in 0..90 {
        cpu.step(1.0 / 60.0, 24, 2);
    }
    let tank_cpu_recharged = cpu.reservoir.pressure_pa * 1e-3;
    println!(
        "[Item 11 CPU reg+tank] ch P: early={p_cpu_early:.2} -> steady={p_cpu_steady:.2} kPa | tank: mid={tank_cpu_mid:.1} -> drawn={tank_cpu_drawn:.1} -> recharged={tank_cpu_recharged:.1} kPa"
    );
    assert!(
        p_cpu_early < 25.0 && (p_cpu_steady - 35.0).abs() < 3.5,
        "flow-limited regulator must ramp gradually then hold 35 kPa (early={p_cpu_early:.2}, steady={p_cpu_steady:.2})"
    );
    assert!(
        tank_cpu_drawn < 160.0 && tank_cpu_recharged > tank_cpu_drawn + 4.0,
        "finite 2 L tank must draw down during inflation then recharge via compressor (drawn={tank_cpu_drawn:.1}, recharged={tank_cpu_recharged:.1} kPa)"
    );

    if let Some(ctx) = crate::tests::test_gpu() {
        let mut gpu = GpuInflatableSolver::new(ctx, &proj);
        gpu.set_stabilization_modes(false, false);
        let vis = RenderVisualParams::default();
        for _ in 0..15 {
            gpu.step_sync(1.0 / 60.0, 24, 2, vis);
        }
        let p_gpu_early = gpu.get_telemetry().volumes[0].pressure_kpa;
        let tank_gpu_mid = gpu.reservoir.pressure_pa * 1e-3;
        for _ in 0..120 {
            gpu.step_sync(1.0 / 60.0, 24, 2, vis);
        }
        let p_gpu_steady = gpu.get_telemetry().volumes[0].pressure_kpa;
        let tank_gpu_drawn = gpu.reservoir.pressure_pa * 1e-3;
        for _ in 0..90 {
            gpu.step_sync(1.0 / 60.0, 24, 2, vis);
        }
        let tank_gpu_recharged = gpu.reservoir.pressure_pa * 1e-3;
        println!(
            "[Item 11 GPU reg+tank] ch P: early={p_gpu_early:.2} -> steady={p_gpu_steady:.2} kPa | tank: mid={tank_gpu_mid:.1} -> drawn={tank_gpu_drawn:.1} -> recharged={tank_gpu_recharged:.1} kPa"
        );
        assert!(
            p_gpu_early < 25.0 && (p_gpu_steady - 35.0).abs() < 3.5,
            "GPU flow-limited regulator must match CPU (early={p_gpu_early:.2}, steady={p_gpu_steady:.2})"
        );
        assert!(
            tank_gpu_drawn < 160.0
                && tank_gpu_recharged > tank_gpu_drawn + 4.0
                && (tank_gpu_recharged - tank_cpu_recharged).abs() < 15.0,
            "GPU finite tank must track CPU (drawn={tank_gpu_drawn:.1}, recharged={tank_gpu_recharged:.1} vs CPU {tank_cpu_recharged:.1} kPa)"
        );
    }
}

#[test]
fn verify_contact_thickness_substep_friction_and_air_buoyancy_cpu_and_gpu() {
    use crate::sim::materials::contact_thickness_m;
    use crate::sim::{GpuInflatableSolver, RenderVisualParams};

    // 1. Contact thickness derived from material.thickness_mm (independent of mesh edge length)
    let presets = fabric_presets();
    let denim = presets.iter().find(|m| m.id == "denim-12oz").unwrap();
    let tpu = presets.iter().find(|m| m.id == "tpu-nylon-210d").unwrap();
    let d_denim_coarse = contact_thickness_m(denim, 0.03);
    let d_denim_fine = contact_thickness_m(denim, 0.01);
    let d_tpu = contact_thickness_m(tpu, 0.02);
    assert!(
        (d_denim_coarse - 0.0034).abs() < 1e-6 && (d_denim_fine - 0.0034).abs() < 1e-6,
        "denim contact thickness must be 4*0.85mm = 3.40mm independent of mesh edge length ({d_denim_coarse:.6}, {d_denim_fine:.6})"
    );
    assert!(
        (d_tpu - 0.00128).abs() < 1e-6 && d_tpu < d_denim_coarse * 0.45,
        "thin TPU contact thickness must equal 4*0.32mm = 1.28mm (got {d_tpu:.5} m)"
    );

    // 2. Once-per-substep Coulomb floor & plate friction: depends on material mu, NOT iteration count
    let slide_distance = |mu: f64, iters: usize| -> f64 {
        let mut p = create_simple_pillow_preset();
        p.sim_settings.floor_enabled = true;
        p.sim_settings.press_plate_enabled = true;
        p.sim_settings.press_plate_load_n = 40.0;
        p.sim_settings.gravity_enabled = true;
        p.sim_settings.stabilize_base = false;
        p.sim_settings.contact_enabled = false;
        p.sim_settings.true_time_dynamics = true;
        p.material.contact_friction = Some(mu);
        p.chambers[0].pressure_kpa = 20.0;
        let mut s = InflatableSolver::new(&p);
        s.set_stabilization_modes(false, false);
        // Settle firmly between floor & press plate first
        for _ in 0..40 {
            s.step(1.0 / 60.0, 24, iters);
        }
        let n_v = s.mesh.num_vertices;
        let x0: f64 = (0..n_v).map(|i| s.positions[i * 3]).sum::<f64>() / (n_v as f64);
        // Kick horizontally along +X at 1.0 m/s
        for i in 0..n_v {
            s.velocities[i * 3] = 1.0;
        }
        for _ in 0..25 {
            s.step(1.0 / 60.0, 24, iters);
        }
        let x1: f64 = (0..n_v).map(|i| s.positions[i * 3]).sum::<f64>() / (n_v as f64);
        x1 - x0
    };
    let dx_mu0 = slide_distance(0.0, 2);
    let dx_mu5_it2 = slide_distance(0.6, 2);
    let dx_mu5_it6 = slide_distance(0.6, 6);
    let dx_kin_it2 = slide_distance(0.15, 2);
    let dx_kin_it6 = slide_distance(0.15, 6);
    println!(
        "[Item 12 floor+plate friction] slide dx: mu=0 -> {:.4}m | mu=0.15 it=2/6 -> {:.4}/{:.4}m | mu=0.6 it=2/6 -> {:.4}/{:.4}m",
        dx_mu0, dx_kin_it2, dx_kin_it6, dx_mu5_it2, dx_mu5_it6
    );
    assert!(
        dx_mu0 > dx_mu5_it2 * 1.4,
        "floor+plate Coulomb friction must strongly decelerate sliding pillow (mu=0: {dx_mu0:.4}m vs mu=0.6: {dx_mu5_it2:.4}m)"
    );
    let kin_diff = (dx_kin_it2 - dx_kin_it6).abs() / dx_kin_it2.max(1e-6);
    assert!(
        kin_diff < 0.25 && (dx_mu5_it2 - dx_mu5_it6).abs() < 0.01,
        "once-per-substep Coulomb friction must not compound with XPBD iteration count (mu=0.15 it=2: {dx_kin_it2:.4}m vs it=6: {dx_kin_it6:.4}m, diff={:.1}%; mu=0.6 it=2: {dx_mu5_it2:.4}m vs it=6: {dx_mu5_it6:.4}m)",
        kin_diff * 100.0
    );

    // 3. Hydrostatic internal air weight & Archimedes buoyancy under gravity (CPU + GPU)
    //    Compare at equal inv_mass_scale (= 1.0 for |P| <= 20 kPa):
    //    (a) Exact hydrostatic buoyancy on a sealed hot-air chamber (T=550K) vs cold pressurized (20 kPa)
    //    (b) On GPU & CPU, 20 kPa compressed air (rho = 1.44 kg/m³) falls farther than 1 kPa air (rho = 1.21 kg/m³)
    let raw = std::fs::read_to_string("samples/tube.json").expect("read tube.json");
    let mut base_balloon: InflatableProject = serde_json::from_str(&raw).expect("parse tube.json");
    base_balloon.sim_settings.mesh_resolution_cm = 2.5;
    base_balloon.sim_settings.contact_enabled = false;
    base_balloon.sim_settings.floor_enabled = false;
    base_balloon.sim_settings.stabilize_base = false;
    base_balloon.sim_settings.gravity_enabled = true;
    base_balloon.sim_settings.true_time_dynamics = true;
    base_balloon.material.areal_density_gsm = 40.0; // ultralight silnylon (~40 gsm)
    base_balloon.chambers[0].sealed = false;
    base_balloon.chambers[0].pressure_kpa = 2.0;

    // (a) Sealed hot-air (T=550K -> upward buoyancy reduces fall) vs cold 20 kPa (heavier air increases fall)
    let mut hot_cpu = InflatableSolver::new(&base_balloon);
    hot_cpu.set_stabilization_modes(false, false);
    for _ in 0..20 {
        hot_cpu.step(1.0 / 60.0, 24, 2);
    }
    let mut hot_sealed = base_balloon.clone();
    hot_sealed.chambers[0].sealed = true;
    hot_cpu.update_live_parameters(&hot_sealed);
    let y_hot_0: f64 = (0..hot_cpu.mesh.num_vertices)
        .map(|i| hot_cpu.positions[i * 3 + 1])
        .sum::<f64>()
        / (hot_cpu.mesh.num_vertices as f64);
    hot_cpu.velocities.fill(0.0);
    for _ in 0..45 {
        if let Some(g) = hot_cpu.chamber_gas.get_mut(&1) {
            // Keep air mass scaled for 550 K at ~2 kPa gauge so rho_in ≈ 0.65 kg/m³ < 1.20 kg/m³
            let v = g.last_volume_m3.max(1e-4);
            g.temp_k = 550.0;
            g.air_mass_kg = (crate::sim::pneumatics::P_ATM_PA + 2000.0) * v
                / (crate::sim::pneumatics::R_AIR * 550.0);
        }
        hot_cpu.step(1.0 / 60.0, 24, 2);
    }
    let y_hot_1: f64 = (0..hot_cpu.mesh.num_vertices)
        .map(|i| hot_cpu.positions[i * 3 + 1])
        .sum::<f64>()
        / (hot_cpu.mesh.num_vertices as f64);

    let mut heavy_proj = base_balloon.clone();
    heavy_proj.chambers[0].pressure_kpa = 20.0; // same inv_mass_scale = 1.0, 20% denser air
    let mut heavy_cpu = InflatableSolver::new(&heavy_proj);
    heavy_cpu.set_stabilization_modes(false, false);
    for _ in 0..20 {
        heavy_cpu.step(1.0 / 60.0, 24, 2);
    }
    let y_heavy_0: f64 = (0..heavy_cpu.mesh.num_vertices)
        .map(|i| heavy_cpu.positions[i * 3 + 1])
        .sum::<f64>()
        / (heavy_cpu.mesh.num_vertices as f64);
    heavy_cpu.velocities.fill(0.0);
    for _ in 0..45 {
        heavy_cpu.step(1.0 / 60.0, 24, 2);
    }
    let y_heavy_1: f64 = (0..heavy_cpu.mesh.num_vertices)
        .map(|i| heavy_cpu.positions[i * 3 + 1])
        .sum::<f64>()
        / (heavy_cpu.mesh.num_vertices as f64);

    let dy_hot = (y_hot_1 - y_hot_0) * 100.0;
    let dy_heavy = (y_heavy_1 - y_heavy_0) * 100.0;
    println!(
        "[Item 12 buoyancy CPU] hot-air(550K) dy={dy_hot:+.3} cm | cold-compressed(20kPa) dy={dy_heavy:+.3} cm"
    );
    assert!(
        dy_hot > dy_heavy + 0.15,
        "hot-air buoyancy must produce measurably higher centroid than cold compressed air ({dy_hot:+.3} vs {dy_heavy:+.3} cm)"
    );

    // (b) GPU parity check: 20 kPa compressed air falls farther than 1 kPa air at identical inv_mass_scale = 1.0
    if let Some(ctx) = crate::tests::test_gpu() {
        let vis = RenderVisualParams::default();
        let mut heavy_gpu = GpuInflatableSolver::new(ctx.clone(), &heavy_proj);
        heavy_gpu.set_stabilization_modes(false, false);
        for _ in 0..60 {
            heavy_gpu.step_sync(1.0 / 60.0, 24, 2, vis);
        }
        let pos_heavy = heavy_gpu.readback_positions();
        let mean_y_heavy: f64 = pos_heavy
            .as_chunks::<3>()
            .0
            .iter()
            .map(|p| p[1])
            .sum::<f64>()
            / (heavy_gpu.mesh.num_vertices as f64);

        let mut light_proj = base_balloon.clone();
        light_proj.chambers[0].pressure_kpa = 1.0;
        let mut light_gpu = GpuInflatableSolver::new(ctx, &light_proj);
        light_gpu.set_stabilization_modes(false, false);
        for _ in 0..60 {
            light_gpu.step_sync(1.0 / 60.0, 24, 2, vis);
        }
        let pos_light = light_gpu.readback_positions();
        let mean_y_light: f64 = pos_light
            .as_chunks::<3>()
            .0
            .iter()
            .map(|p| p[1])
            .sum::<f64>()
            / (light_gpu.mesh.num_vertices as f64);
        println!(
            "[Item 12 buoyancy GPU] mean_y: 1kPa={:.4}m vs 20kPa(heavier air)={:.4}m (diff={:+.2}mm)",
            mean_y_light,
            mean_y_heavy,
            (mean_y_heavy - mean_y_light) * 1000.0
        );
        assert!(
            mean_y_heavy < mean_y_light - 0.0005,
            "GPU compressed air (20 kPa) must fall farther under gravity than 1 kPa air ({mean_y_heavy:.5} vs {mean_y_light:.5} m)"
        );
    }
}

#[test]
fn verify_fabrication_auto_join_and_merge_50cm_model_b() {
    use crate::model::fabrication::{
        auto_detect_joinable_seams, build_fabrication_project, check_seam_joinability,
        resolve_seam_construction,
    };
    use crate::model::geometry::{compute_piece_cut_outline, get_cut_outline_bounds};
    use crate::model::plotter::{export_project_to_dxf, export_project_to_svg};
    use crate::model::storage::parse_project_json;
    use crate::model::validation::{IssueSeverity, validate_project};

    let raw = std::fs::read_to_string("samples/lifting_arm_50cm_modelB_10deg.json")
        .expect("read 50cm modelB sample");
    let mut proj = parse_project_json(&raw).expect("parse 50cm modelB sample");
    assert_eq!(proj.pieces.len(), 8);
    assert_eq!(proj.seams.len(), 10);

    // 1. Auto construction resolves cylinder self-seams to Reversed (No Top-Stitch)
    //    and open multi-piece seams to TopStitched.
    for s in &proj.seams {
        let resolved = resolve_seam_construction(&proj, s);
        if matches!(
            s.id.as_str(),
            "s_collar_long" | "s_prox_long" | "s_dist_long"
        ) {
            assert_eq!(
                resolved,
                SeamConstruction::Reversed,
                "Cylinder self-seam '{}' should auto-resolve to Reversed",
                s.name
            );
        } else {
            assert_eq!(
                resolved,
                SeamConstruction::TopStitched,
                "Open multi-piece seam '{}' should auto-resolve to TopStitched",
                s.name
            );
        }
    }

    // 2. Auto-detect finds exactly the 2 flat-joinable seams (root collar->proximal tube & bellows pocket hinge)
    //    and rejects curved 3D miter hinges, 3-way seams, caps, and self-seams.
    let detected = auto_detect_joinable_seams(&proj);
    assert_eq!(
        detected,
        vec!["s_collar_prox".to_string(), "s_pocket_hinge".to_string()],
        "Expected exactly s_collar_prox and s_pocket_hinge to be flat-joinable, got {detected:?}"
    );
    let top_hinge_idx = proj
        .seams
        .iter()
        .position(|s| s.id == "s_top_hinge")
        .unwrap();
    assert!(
        check_seam_joinability(&proj, top_hinge_idx).is_err(),
        "Curved 3D miter hinge must not be flat-joinable"
    );

    // 3. Mark detected seams JoinedFold and verify non-destructive fabrication build.
    for sid in &detected {
        let s = proj.seams.iter_mut().find(|s| s.id == *sid).unwrap();
        s.construction = SeamConstruction::JoinedFold;
    }
    let fab = build_fabrication_project(&proj);
    assert_eq!(fab.joined_count, 2);
    assert!(
        fab.warnings.is_empty(),
        "Unexpected join warnings: {:?}",
        fab.warnings
    );
    assert_eq!(
        fab.project.pieces.len(),
        6,
        "8 pieces minus 2 joins = 6 cut pieces"
    );
    assert_eq!(
        fab.project.seams.len(),
        7,
        "10 seams minus 2 joined seams minus 1 coalesced collar cylinder seam = 7 seams"
    );

    // Merged pieces must carry fold reference lines (`is_fold_line = true`).
    let fold_line_count: usize = fab
        .project
        .pieces
        .iter()
        .flat_map(|p| p.internal_lines.iter())
        .filter(|l| l.is_fold_line)
        .count();
    assert_eq!(fold_line_count, 2, "Expected 2 fold/join reference lines");

    // Validation of merged fabrication project must have zero errors and no new warnings
    // (the 3-way bellows seams intentionally have excess lens width for billowing, already present in base).
    let base_warn_targets: Vec<_> = validate_project(&proj)
        .into_iter()
        .filter(|i| i.severity == IssueSeverity::Warn)
        .map(|i| i.target)
        .collect();
    let issues = validate_project(&fab.project);
    let new_issues: Vec<_> = issues
        .iter()
        .filter(|i| {
            i.severity == IssueSeverity::Error
                || (i.severity == IssueSeverity::Warn && !base_warn_targets.contains(&i.target))
        })
        .collect();
    assert!(
        new_issues.is_empty(),
        "Merged fabrication project introduced unexpected validation issues: {new_issues:?}"
    );

    // Zero cut-outline AABB overlaps after joining.
    let boxes: Vec<(String, f64, f64, f64, f64)> = fab
        .project
        .pieces
        .iter()
        .map(|p| {
            let cut = compute_piece_cut_outline(p, &fab.project);
            let cb = get_cut_outline_bounds(&cut);
            (
                p.id.clone(),
                p.offset_x + cb.min_x,
                p.offset_y + cb.min_y,
                p.offset_x + cb.max_x,
                p.offset_y + cb.max_y,
            )
        })
        .collect();
    for i in 0..boxes.len() {
        for j in (i + 1)..boxes.len() {
            let a = &boxes[i];
            let b = &boxes[j];
            let ox = a.1 < b.3 - 1e-4 && b.1 < a.3 - 1e-4;
            let oy = a.2 < b.4 - 1e-4 && b.2 < a.4 - 1e-4;
            assert!(
                !(ox && oy),
                "Cut outlines overlap after join between {} and {}",
                a.0,
                b.0
            );
        }
    }

    // 4. SVG & DXF export directly from the unjoined project automatically merges JoinedFold seams
    //    and clearly distinguishes [TS] Top-Stitched, [REV] Reversed, and FOLD_LINES.
    let svg = export_project_to_svg(&proj);
    assert_eq!(
        svg.matches("id=\"cut_").count(),
        6,
        "SVG must have 6 merged outer cut paths"
    );
    assert!(
        svg.contains("<g id=\"FOLD_LINES\""),
        "SVG must include FOLD_LINES layer"
    );
    assert!(
        svg.contains("id=\"fold_"),
        "SVG must emit fold reference path(s)"
    );
    assert!(
        svg.contains("[REV]"),
        "SVG must label Reversed (no top-stitch) seams"
    );
    assert!(svg.contains("[TS]"), "SVG must label Top-Stitched seams");
    assert!(
        svg.contains("Seam Key:"),
        "SVG must include seam construction legend"
    );

    let dxf = export_project_to_dxf(&proj);
    assert!(
        dxf.contains("FOLD_LINES"),
        "DXF must include FOLD_LINES layer"
    );
    assert!(dxf.contains("[REV]"), "DXF must tag Reversed seams");
    assert!(dxf.contains("[TS]"), "DXF must tag Top-Stitched seams");
}

#[test]
fn verify_seam_construction_affects_simulation_strength_and_leak() {
    use crate::model::storage::parse_project_json;
    use crate::sim::materials::MaterialTable;
    use crate::sim::mesher::build_sim_mesh;
    use crate::sim::solver::InflatableSolver;

    let raw = std::fs::read_to_string("samples/tube.json").expect("read tube.json");
    let mut base = parse_project_json(&raw).expect("parse tube.json");
    base.material.seam_leak_mm2_per_m = Some(0.2);
    base.material.seam_slip_n_per_cm = Some(30.0);
    base.sim_settings.mesh_resolution_cm = 4.0;

    // 1. All seams Reversed (base seam break strength)
    let mut proj_rev = base.clone();
    for s in &mut proj_rev.seams {
        s.construction = SeamConstruction::Reversed;
    }
    // 2. All seams TopStitched (~1.25x stronger seam break)
    let mut proj_ts = base.clone();
    for s in &mut proj_ts.seams {
        s.construction = SeamConstruction::TopStitched;
    }
    // 3. All seams JoinedFold (continuous cloth: zero seam rip, zero seam slip, zero seam leak)
    let mut proj_fold = base.clone();
    for s in &mut proj_fold.seams {
        s.construction = SeamConstruction::JoinedFold;
    }

    let mesh_rev = build_sim_mesh(&proj_rev);
    let mt_rev = MaterialTable::build(&proj_rev, &mesh_rev);
    let leak_rev = mt_rev.chamber_leak_diam_m(&proj_rev, &mesh_rev, 1);
    assert!(
        leak_rev > 0.0,
        "Sewn seams with seam_leak_mm2_per_m must produce positive leak"
    );

    let mesh_fold = build_sim_mesh(&proj_fold);
    let mt_fold = MaterialTable::build(&proj_fold, &mesh_fold);
    assert!(
        mt_fold.stitch_break_n_per_cm.iter().all(|&b| b == 0.0),
        "JoinedFold stitches must have stitch_break == 0.0"
    );
    assert!(
        mt_fold.stitch_slip_gap.iter().all(|&g| g == 0.0),
        "JoinedFold stitches must have zero seam slip"
    );
    assert_eq!(
        mt_fold.chamber_leak_diam_m(&proj_fold, &mesh_fold, 1),
        0.0,
        "JoinedFold continuous cloth must have zero sewn-seam micro-leakage"
    );

    // Run CPU solver briefly on each and verify safety factor ordering:
    // JoinedFold (99.9, no sewn seams) > TopStitched (~1.25x) > Reversed (1.0x)
    let run_sf = |p: &InflatableProject| {
        let mut s = InflatableSolver::new(p);
        for _ in 0..45 {
            s.step(1.0 / 60.0, 24, 2);
        }
        s.get_telemetry()
    };
    let tel_rev = run_sf(&proj_rev);
    let tel_ts = run_sf(&proj_ts);
    let tel_fold = run_sf(&proj_fold);

    assert!(
        tel_ts.seam_safety_factor > tel_rev.seam_safety_factor * 1.15,
        "TopStitched seam SF ({:.2}x) must exceed Reversed seam SF ({:.2}x)",
        tel_ts.seam_safety_factor,
        tel_rev.seam_safety_factor
    );
    assert!(
        tel_fold.seam_safety_factor >= 99.0 && tel_fold.max_seam_tension_n_per_cm == 0.0,
        "JoinedFold must not report sewn-seam rip tension (got SF={:.2}x, tens={:.2})",
        tel_fold.seam_safety_factor,
        tel_fold.max_seam_tension_n_per_cm
    );
}

#[test]
fn verify_safety_factor_coloring_and_pressure_slider_prefs() {
    use crate::ui::colormap::{RIP_RGB, safety_factor_rgb};
    use crate::ui::prefs::UiPrefs;
    use crate::ui::viewport3d::ColorMode3D;

    assert_eq!(ColorMode3D::SafetyFactor.as_u32(), 3);

    // SF <= 1.0 -> RIP magenta
    assert_eq!(safety_factor_rgb(1.0), RIP_RGB);
    assert_eq!(safety_factor_rgb(1.5), RIP_RGB);

    // High SF (>= 5x) is cool blue-dominant; SF = 3x is green-dominant; SF = 1.5x is warm red/orange-dominant
    let c_hi = safety_factor_rgb(0.0);
    let c_3x = safety_factor_rgb(1.0 / 3.0);
    let c_15x = safety_factor_rgb(2.0 / 3.0);
    assert!(
        c_hi[2] > c_hi[0] && c_hi[2] > c_hi[1],
        "SF>=5x should be cool blue: {c_hi:?}"
    );
    assert!(
        c_3x[1] > c_3x[0] && c_3x[1] > c_3x[2],
        "SF=3x should be green: {c_3x:?}"
    );
    assert!(
        c_15x[0] > c_15x[1] && c_15x[1] > c_15x[2],
        "SF=1.5x should be amber/orange: {c_15x:?}"
    );

    // Default configurable pressure slider bounds: 0..50 kPa
    let prefs = UiPrefs::default();
    assert_eq!(prefs.pressure_slider_min_kpa, 0.0);
    assert_eq!(prefs.pressure_slider_max_kpa, 50.0);
}

#[test]
fn verify_nice_max_gore_field_snapshot_and_finite_plate() {
    use crate::model::geometry::{create_gore_piece, get_boundary_sides, get_piece_bounds};
    use crate::model::presets::create_simple_pillow_preset;
    use crate::sim::InflatableSolver;
    use crate::ui::colormap::nice_max;

    // 1. nice_max clean legend ticks
    assert_eq!(nice_max(0.0), 1.0);
    assert!((nice_max(0.85) - 1.0).abs() < 1e-9);
    assert!((nice_max(1.2) - 2.0).abs() < 1e-9);
    assert!((nice_max(2.1) - 2.5).abs() < 1e-9);
    assert!((nice_max(3.4) - 5.0).abs() < 1e-9);
    assert!((nice_max(6.0) - 10.0).abs() < 1e-9);
    assert!((nice_max(14.0) - 20.0).abs() < 1e-9);

    // 2. Gore primitive geometry: 2 pole anchors -> 2 equal curved sewable sides
    let gore = create_gore_piece(None, "Gore 1", 60.0, 6, 12, 0.0, 0.0, Some(1), None);
    let sides = get_boundary_sides(&gore);
    assert_eq!(
        sides.len(),
        2,
        "Gore should have exactly 2 sewable curved sides"
    );
    assert!(
        (sides[0].length_cm - sides[1].length_cm).abs() < 1e-3,
        "Left and right gore sides must have equal arc length ({} vs {})",
        sides[0].length_cm,
        sides[1].length_cm
    );
    let gb = get_piece_bounds(&gore);
    let expected_w = std::f64::consts::PI * 60.0 / 6.0;
    let expected_h = std::f64::consts::PI * 60.0 / 2.0;
    assert!(
        (gb.width - expected_w).abs() < 0.5,
        "Gore width {}",
        gb.width
    );
    assert!(
        (gb.height - expected_h).abs() < 0.5,
        "Gore height {}",
        gb.height
    );

    // 3. Field snapshot + per-seam loads + finite press plate footprint
    let mut proj_full = create_simple_pillow_preset();
    proj_full.chambers[0].pressure_kpa = 8.0;
    proj_full.sim_settings.floor_enabled = true;
    proj_full.sim_settings.press_plate_enabled = true;
    proj_full.sim_settings.press_plate_load_n = 40.0;
    proj_full.sim_settings.press_plate_size_cm = 0.0; // full-width plate

    let mut proj_small = proj_full.clone();
    proj_small.sim_settings.press_plate_size_cm = 12.0; // localized 12x12 cm plate

    let mut solver_full = InflatableSolver::new(&proj_full);
    let mut solver_small = InflatableSolver::new(&proj_small);
    for _ in 0..90 {
        solver_full.step(1.0 / 60.0, 18, 2);
        solver_small.step(1.0 / 60.0, 18, 2);
    }

    let tel_full = solver_full.get_telemetry();
    let tel_small = solver_small.get_telemetry();
    assert!(
        tel_full.plate_force_n > 10.0 && tel_small.plate_force_n > 10.0,
        "Both plates should support the applied load: full={:.1} N, small={:.1} N",
        tel_full.plate_force_n,
        tel_small.plate_force_n
    );
    assert!(
        tel_small.plate_contact_area_cm2 <= 12.0 * 12.0 * 1.8
            && tel_small.plate_contact_area_cm2 > 0.0,
        "Finite 12x12 cm plate contact area should stay bounded: {:.1} cm²",
        tel_small.plate_contact_area_cm2
    );

    let snap = solver_full.capture_field_snapshot(&proj_full, 1);
    assert_eq!(snap.positions.len(), solver_full.mesh.num_vertices * 3);
    assert_eq!(snap.vert_strain_pct.len(), solver_full.mesh.num_vertices);
    assert_eq!(snap.seam_loads.len(), proj_full.seams.len());
    assert!(
        snap.strain_p99_pct > 0.0,
        "Inflated pillow should have positive p99 strain"
    );
    assert!(
        snap.seam_loads
            .iter()
            .any(|s| s.peak_n_per_cm > 0.5 && s.mean_n_per_cm > 0.1),
        "Per-seam telemetry must report positive peak & mean load"
    );
    assert!(
        !snap.weakest_point.is_empty() && snap.weakest_point != "—",
        "Weakest point label must be populated, got '{}'",
        snap.weakest_point
    );
}

#[test]
fn verify_sim_side_panel_does_not_grow_with_pressure_graph() {
    use crate::model::presets::create_knee_actuator_preset;
    use crate::sim::InflatableSolver;
    use crate::ui::inspector::{InspectorState, render_sim_inspector_panel};
    use crate::ui::outcome::Selection;
    use std::collections::HashSet;

    let mut project = create_knee_actuator_preset();
    let mut solver = InflatableSolver::new(&project);
    let mut state = InspectorState::default();
    let mut selection = Selection::default();
    let mut hidden_pieces = HashSet::new();
    let mut hidden_chambers = HashSet::new();

    let ctx = eframe::egui::Context::default();
    let mut widths = Vec::new();
    for frame in 0..30 {
        solver.step(1.0 / 60.0, 6, 1);
        let tel = solver.get_telemetry();
        let snap = solver.capture_field_snapshot(&project, 1);
        let raw = eframe::egui::RawInput {
            screen_rect: Some(eframe::egui::Rect::from_min_size(
                eframe::egui::Pos2::ZERO,
                eframe::egui::vec2(1440.0, 880.0),
            )),
            time: Some(frame as f64 / 60.0),
            ..Default::default()
        };
        let mut panel_w = 0.0_f32;
        let mut full_out = ctx.run_ui(raw, |ui| {
            let resp = eframe::egui::Panel::right("ws_split_sim_inspector")
                .default_size(310.0)
                .min_size(260.0)
                .max_size(900.0)
                .show(ui, |ui| {
                    let _ = render_sim_inspector_panel(
                        ui,
                        &mut project,
                        &mut selection,
                        &solver.mesh,
                        &mut state,
                        &mut hidden_pieces,
                        &mut hidden_chambers,
                        &tel,
                        Some(&snap),
                        false,
                        &[],
                        false,
                        false,
                        None,
                    );
                });
            panel_w = resp.response.rect.width();
        });
        full_out.textures_delta.clear();
        widths.push(panel_w);
    }
    let w_start = widths[0];
    let w_end = *widths.last().unwrap();
    assert!(
        (w_end - w_start).abs() <= 1.0 && w_end <= 315.0,
        "Sim side panel must stay fixed at default width: start={w_start:.1}, end={w_end:.1}, all={widths:?}"
    );
}

#[test]
fn verify_lens_curved_3axis_rotation_and_in_place_centroid() {
    use crate::model::geometry::create_lens_piece;
    use crate::model::types::{
        Chamber, InflatableProject, Init3DHint, SimSettings, fabric_presets,
    };
    use crate::sim::{
        build_sim_mesh, piece_init_centroid_cm, rotate_init3d_hint, set_lens_rotation_in_place,
    };
    use glam::DVec3;

    let mut lens = create_lens_piece(None, "Lens", 36.0, 14.0, 16, 0.0, 0.0, Some(1), None);
    let base_hint = Init3DHint::LensCurved {
        origin_cm: [5.0, 2.0, -3.0],
        radius_cm: 12.0,
        center_angle_rad: 0.0,
        angular_span_rad: std::f64::consts::PI * 0.8,
        radial_offset_cm: 1.5,
        axis_x: false,
        rot_euler_deg: [0.0, 0.0, 0.0],
    };
    lens.init3d = Some(base_hint.clone());

    let mk_proj = |p: &crate::model::types::PatternPiece| InflatableProject {
        version: 1,
        name: "Lens Rot Test".into(),
        description: None,
        material: fabric_presets()[0].clone(),
        chambers: vec![Chamber::new(1, "C1", 5.0, "#2563EB")],
        pieces: vec![p.clone()],
        seams: Vec::new(),
        weights: Vec::new(),
        sim_settings: SimSettings::default(),
        snap_to_grid: false,
        grid_size_cm: 1.0,
        global_lock_seam_lengths: false,
        default_seam_allowance_cm: 1.5,
        show_seam_allowance: false,
    };

    let m0 = build_sim_mesh(&mk_proj(&lens));
    let c0 = piece_init_centroid_cm(&lens, &m0);

    // Rotate around X, Y, and Z via 3D gizmo helper (`rotate_init3d_hint`)
    let mut hint = base_hint.clone();
    rotate_init3d_hint(&lens, &mut hint, DVec3::X, 45.0_f64.to_radians());
    rotate_init3d_hint(&lens, &mut hint, DVec3::Y, -30.0_f64.to_radians());
    rotate_init3d_hint(&lens, &mut hint, DVec3::Z, 60.0_f64.to_radians());

    let mut lens_rot = lens.clone();
    lens_rot.init3d = Some(hint.clone());
    let m1 = build_sim_mesh(&mk_proj(&lens_rot));
    let c1 = piece_init_centroid_cm(&lens_rot, &m1);

    // Centroid should stay closely in place while vertices actually rotated in 3D
    let c_drift =
        ((c1[0] - c0[0]).powi(2) + (c1[1] - c0[1]).powi(2) + (c1[2] - c0[2]).powi(2)).sqrt();
    assert!(
        c_drift < 1.5,
        "Lens centroid drifted too far during in-place rotation: {c_drift:.2} cm"
    );

    let mut max_v_disp = 0.0_f64;
    for i in 0..m0.num_vertices.min(m1.num_vertices) {
        let dx = m1.init_positions[i * 3] - m0.init_positions[i * 3];
        let dy = m1.init_positions[i * 3 + 1] - m0.init_positions[i * 3 + 1];
        let dz = m1.init_positions[i * 3 + 2] - m0.init_positions[i * 3 + 2];
        max_v_disp = max_v_disp.max((dx * dx + dy * dy + dz * dz).sqrt());
    }
    assert!(
        max_v_disp > 0.05,
        "Lens vertices must move substantially under 3-axis rotation: {max_v_disp:.4} m"
    );

    // Inspector Euler setter + JSON serialization roundtrip
    set_lens_rotation_in_place(&lens, &mut hint, [25.0, -40.0, 90.0]);
    let json = serde_json::to_string(&hint).unwrap();
    let parsed: Init3DHint = serde_json::from_str(&json).unwrap();
    assert_eq!(hint, parsed);

    // Backwards compatibility: JSON without rotEulerDeg deserializes with [0, 0, 0]
    let legacy_json = r#"{"kind":"lens-curved","originCm":[0,0,0],"radiusCm":10,"centerAngleRad":0,"angularSpanRad":2,"radialOffsetCm":1.5}"#;
    let legacy: Init3DHint = serde_json::from_str(legacy_json).unwrap();
    match legacy {
        Init3DHint::LensCurved { rot_euler_deg, .. } => assert_eq!(rot_euler_deg, [0.0, 0.0, 0.0]),
        _ => panic!("expected LensCurved"),
    }
}

#[test]
fn prefs_last_directory_memory_and_fallbacks() {
    use crate::ui::prefs::UiPrefs;
    use std::path::PathBuf;

    let tmp_root = std::env::temp_dir().join(format!("ppl_dir_prefs_test_{}", std::process::id()));
    let proj_dir = tmp_root.join("projects");
    let export_dir = tmp_root.join("exports");
    let _ = std::fs::create_dir_all(&proj_dir);
    let _ = std::fs::create_dir_all(&export_dir);

    let mut prefs = UiPrefs::default();
    assert!(prefs.effective_project_dir(None).is_none());
    assert!(prefs.effective_export_dir(None).is_none());

    // Fallback to current_path parent when last_project_dir is unset
    let fake_cur = proj_dir.join("arm.json");
    assert_eq!(
        prefs.effective_project_dir(Some(&fake_cur)),
        Some(proj_dir.clone())
    );
    assert_eq!(
        prefs.effective_export_dir(Some(&fake_cur)),
        Some(proj_dir.clone())
    );

    // Record project dir & separate export dir
    prefs.record_project_dir(&fake_cur);
    prefs.record_export_dir(&export_dir.join("arm_plot.svg"));
    assert_eq!(prefs.effective_project_dir(None), Some(proj_dir.clone()));
    assert_eq!(prefs.effective_export_dir(None), Some(export_dir.clone()));

    // Missing directory falls back cleanly to recent_files parent
    prefs.last_project_dir = Some(PathBuf::from("/nonexistent_ppl_dir_xyz_98765"));
    prefs.recent_files.push(fake_cur.clone());
    assert_eq!(prefs.effective_project_dir(None), Some(proj_dir.clone()));

    // JSON round-trip preserves separate directories and loads legacy JSON cleanly
    prefs.record_project_dir(&fake_cur);
    let json = serde_json::to_string(&prefs).unwrap();
    let parsed: UiPrefs = serde_json::from_str(&json).unwrap();
    assert_eq!(parsed.last_project_dir, Some(proj_dir.clone()));
    assert_eq!(parsed.last_export_dir, Some(export_dir.clone()));

    let legacy: UiPrefs = serde_json::from_str("{}").unwrap();
    assert!(legacy.last_project_dir.is_none());
    assert!(legacy.last_export_dir.is_none());

    let _ = std::fs::remove_dir_all(&tmp_root);
}

#[test]
fn seam_only_vertex_symmetry_mirror_nested_endpoints_and_curves() {
    let a = create_rectangle_piece(Some("pa"), "Panel A", 10.0, 20.0, 0.0, 0.0, Some(1), None);
    let b = create_rectangle_piece(Some("pb"), "Panel B", 14.0, 20.0, 20.0, 0.0, Some(1), None);
    // Piece C has its bottom edge (side 0, length 20) horizontal so we verify rotated local-frame sync!
    let c = create_rectangle_piece(Some("pc"), "Panel C", 20.0, 8.0, 0.0, 30.0, Some(1), None);

    let mut proj = create_blank_project();
    proj.name = "SeamSymTest".into();
    proj.pieces = vec![a, b, c];
    proj.seams = vec![Seam {
        id: "s1".into(),
        name: "Seam 1".into(),
        members: vec![
            SeamMember {
                piece_id: "pa".into(),
                kind: SeamMemberKind::Boundary,
                side_index: Some(1), // Right edge of A: (10,0) -> (10,20), outward = (+1, 0)
                internal_line_id: None,
                reverse: false,
            },
            SeamMember {
                piece_id: "pb".into(),
                kind: SeamMemberKind::Boundary,
                side_index: Some(3), // Left edge of B: (0,20) -> (0,0), reverse -> (0,0)->(0,20), outward = (-1, 0)
                internal_line_id: None,
                reverse: true,
            },
            SeamMember {
                piece_id: "pc".into(),
                kind: SeamMemberKind::Boundary,
                side_index: Some(0), // Bottom edge of C: (0,0) -> (20,0), outward = (0, -1)
                internal_line_id: None,
                reverse: false,
            },
        ],
        lock_length: false,
        color: "#a855f7".into(),
        fold_hint: SeamFoldHint::Auto,
        construction: SeamConstruction::Auto,
        symmetry: SeamSymmetryMode::MirrorOutward,
    }];

    // 1. Add a curve point at midpoint of A Side 1 -> partner B Side 3 & C Side 0 get curve points automatically!
    proj = add_curve_point_on_side(&proj, "pa", 1, 0.5);
    assert_eq!(proj.pieces[0].vertices.len(), 5);
    assert_eq!(proj.pieces[1].vertices.len(), 5);
    assert_eq!(proj.pieces[2].vertices.len(), 5);

    // 2. Move the curve point on A Side 1 outward by +3 cm -> (13, 10)
    let curve_idx_a = proj.pieces[0]
        .vertices
        .iter()
        .position(|v| !v.is_anchor)
        .expect("curve point on A");
    let orig_a = proj.pieces[0].clone();
    proj.pieces[0].vertices[curve_idx_a].x = 13.0;
    proj.pieces[0].vertices[curve_idx_a].y = 10.0;
    propagate_seam_symmetry_for_piece(&mut proj, "pa", Some(&orig_a));

    // Under MirrorOutward: B's left edge bulges outward (-3, 10); C's bottom edge bulges outward (10, -3)!
    let curve_b = proj.pieces[1]
        .vertices
        .iter()
        .find(|v| !v.is_anchor)
        .expect("curve point on B");
    assert!(
        (curve_b.x - (-3.0)).abs() < 1e-4 && (curve_b.y - 10.0).abs() < 1e-4,
        "Expected B curve at (-3, 10), got ({:.3}, {:.3})",
        curve_b.x,
        curve_b.y
    );
    let curve_c = proj.pieces[2]
        .vertices
        .iter()
        .find(|v| !v.is_anchor)
        .expect("curve point on C");
    assert!(
        (curve_c.x - 10.0).abs() < 1e-4 && (curve_c.y - (-3.0)).abs() < 1e-4,
        "Expected C curve at (10, -3), got ({:.3}, {:.3})",
        curve_c.x,
        curve_c.y
    );

    // Non-seam vertices on B (x = 14) and C (y = 8) must remain completely untouched!
    assert!((proj.pieces[1].vertices[1].x - 14.0).abs() < 1e-6);
    assert!((proj.pieces[1].vertices[2].x - 14.0).abs() < 1e-6);
    assert!((proj.pieces[2].vertices[3].y - 8.0).abs() < 1e-6);

    // 3. Switch to NestedOpposite and re-sync -> B's left edge curves INWARD to (+3, 10)!
    proj.seams[0].symmetry = SeamSymmetryMode::NestedOpposite;
    sync_seam_member_shape(&mut proj, 0, 0, SeamEndpointAnchor::CenterMidpoint);
    let curve_b_nested = proj.pieces[1]
        .vertices
        .iter()
        .find(|v| !v.is_anchor)
        .unwrap();
    assert!(
        (curve_b_nested.x - 3.0).abs() < 1e-4 && (curve_b_nested.y - 10.0).abs() < 1e-4,
        "Expected Nested B curve at (+3, 10), got ({:.3}, {:.3})",
        curve_b_nested.x,
        curve_b_nested.y
    );

    // 4. Endpoint drag on A (top-right corner (10, 20) -> (10, 24)) anchors B's bottom-left (0, 0) and extends top-left to (0, 24)
    let orig_a2 = proj.pieces[0].clone();
    let tr_a = proj.pieces[0]
        .vertices
        .iter()
        .position(|v| v.is_anchor && (v.x - 10.0).abs() < 1e-4 && (v.y - 20.0).abs() < 1e-4)
        .unwrap();
    proj.pieces[0].vertices[tr_a].y = 24.0;
    propagate_seam_symmetry_for_piece(&mut proj, "pa", Some(&orig_a2));
    let bl_b = &proj.pieces[1].vertices[0];
    let tl_b = proj.pieces[1]
        .vertices
        .iter()
        .find(|v| v.is_anchor && v.x.abs() < 1e-4 && v.y > 10.0)
        .unwrap();
    assert!(
        bl_b.y.abs() < 1e-4 && (tl_b.y - 24.0).abs() < 1e-4,
        "Expected B anchored at y=0 and extended to y=24, got bl={:.2}, tl={:.2}",
        bl_b.y,
        tl_b.y
    );

    // 5. Deleting curve point on A removes the curve point on B & C cleanly!
    proj = remove_vertex_with_remap(&proj, "pa", curve_idx_a);
    assert_eq!(proj.pieces[0].vertices.len(), 4);
    assert_eq!(proj.pieces[1].vertices.len(), 4);
    assert_eq!(proj.pieces[2].vertices.len(), 4);

    // 6. JSON round-trip preserves SeamSymmetryMode and omits Off
    let json = serde_json::to_string(&proj.seams[0]).unwrap();
    assert!(json.contains("nested-opposite"));
    let parsed_seam: Seam = serde_json::from_str(&json).unwrap();
    assert_eq!(parsed_seam.symmetry, SeamSymmetryMode::NestedOpposite);

    let mut off_seam = proj.seams[0].clone();
    off_seam.symmetry = SeamSymmetryMode::Off;
    let off_json = serde_json::to_string(&off_seam).unwrap();
    assert!(!off_json.contains("symmetry"));
}

#[test]
fn vertex_mode_group_selection_transform_bulk_delete_and_symmetry() {
    use crate::ui::editor2d::vertex::{
        VertexRef, collect_seam_vertices, delete_selected_vertices, rotate_selected_vertices,
        scale_selected_vertices, set_selected_vertices_anchor, translate_selected_vertices,
    };

    let mut a = create_rectangle_piece(Some("pa"), "A", 20.0, 10.0, 0.0, 0.0, Some(1), None);
    a.self_symmetry = SelfSymmetryConfig::from_axes(Some(10.0), None);
    let b = create_rectangle_piece(Some("pb"), "B", 20.0, 10.0, 30.0, 0.0, Some(1), None);

    let mut proj = create_blank_project();
    proj.name = "VertexModeTest".into();
    proj.pieces = vec![a, b];
    proj.seams = vec![Seam {
        id: "s_ab".into(),
        name: "A-B Seam".into(),
        members: vec![
            SeamMember {
                piece_id: "pa".into(),
                kind: SeamMemberKind::Boundary,
                side_index: Some(1),
                internal_line_id: None,
                reverse: false,
            },
            SeamMember {
                piece_id: "pb".into(),
                kind: SeamMemberKind::Boundary,
                side_index: Some(3),
                internal_line_id: None,
                reverse: true,
            },
        ],
        lock_length: false,
        color: "#a855f7".into(),
        fold_hint: SeamFoldHint::Auto,
        construction: SeamConstruction::Auto,
        symmetry: SeamSymmetryMode::MirrorOutward,
    }];

    // 1. Collect all vertices across seam -> 2 from A + 2 from B = 4 vertices
    let seam_verts = collect_seam_vertices(&proj, 0);
    assert_eq!(seam_verts.len(), 4);

    // 2. Co-selected self-symmetric pair on A (top-left v3=(0,10) and top-right v2=(20,10)):
    // translating both by (0, +5) moves both to y=15 without double-applying symmetry!
    let top_pair = vec![
        VertexRef::Outer {
            piece_id: "pa".into(),
            vertex_idx: 2,
        },
        VertexRef::Outer {
            piece_id: "pa".into(),
            vertex_idx: 3,
        },
    ];
    translate_selected_vertices(&mut proj, &top_pair, 0.0, 5.0);
    assert!((proj.pieces[0].vertices[2].y - 15.0).abs() < 1e-4);
    assert!((proj.pieces[0].vertices[3].y - 15.0).abs() < 1e-4);
    // And seam-only symmetry extended B's left edge to height 15 too!
    let b_side3_len = get_seam_member_length(&proj.pieces[1], &proj.seams[0].members[1]);
    assert!(
        (b_side3_len - 15.0).abs() < 1e-4,
        "Expected B side 3 length 15.0 via seam symmetry, got {b_side3_len:.3}"
    );

    // 3. Centroid scale on B's right edge (v1=(20,0), v2=(20,10)) by 2x -> spans y in [-5, 15]
    let b_right = vec![
        VertexRef::Outer {
            piece_id: "pb".into(),
            vertex_idx: 1,
        },
        VertexRef::Outer {
            piece_id: "pb".into(),
            vertex_idx: 2,
        },
    ];
    scale_selected_vertices(&mut proj, &b_right, 1.0, 2.0);
    assert!((proj.pieces[1].vertices[1].y - (-5.0)).abs() < 1e-4);
    assert!((proj.pieces[1].vertices[2].y - 15.0).abs() < 1e-4);

    // 4. Centroid rotate on B's right edge by 90 deg -> horizontal segment of length 20 centered at (20, 5)
    rotate_selected_vertices(&mut proj, &b_right, 90.0);
    assert!((proj.pieces[1].vertices[1].x - 30.0).abs() < 1e-4);
    assert!((proj.pieces[1].vertices[1].y - 5.0).abs() < 1e-4);
    assert!((proj.pieces[1].vertices[2].x - 10.0).abs() < 1e-4);
    assert!((proj.pieces[1].vertices[2].y - 5.0).abs() < 1e-4);

    // 5. Bulk Anchor->Curve conversion respects >= 2 anchors on piece B
    let all_b: Vec<VertexRef> = (0..proj.pieces[1].vertices.len())
        .map(|vi| VertexRef::Outer {
            piece_id: "pb".into(),
            vertex_idx: vi,
        })
        .collect();
    let (chg, skip) = set_selected_vertices_anchor(&mut proj, &all_b, false);
    assert_eq!(chg, 2);
    assert_eq!(skip, 2);
    assert_eq!(
        proj.pieces[1]
            .vertices
            .iter()
            .filter(|v| v.is_anchor)
            .count(),
        2
    );

    // 6. Bulk delete removes curve vertices while keeping >= 3 vertices & >= 2 anchors
    proj = add_curve_point_on_side(&proj, "pb", 0, 0.5);
    let mut del_list: Vec<VertexRef> = proj.pieces[1]
        .vertices
        .iter()
        .enumerate()
        .filter(|(_, v)| !v.is_anchor)
        .map(|(vi, _)| VertexRef::Outer {
            piece_id: "pb".into(),
            vertex_idx: vi,
        })
        .collect();
    let (del_cnt, _) = delete_selected_vertices(&mut proj, &mut del_list);
    assert!(del_cnt >= 1);
    assert!(proj.pieces[1].vertices.len() >= 3);
    assert!(del_list.is_empty());
}
