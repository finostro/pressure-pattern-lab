use std::f64::consts::PI;

use crate::model::geometry::*;
use crate::model::types::*;

pub const SEAM_COLORS: [&str; 8] = [
    "#D9532F", "#2563EB", "#0D9488", "#B45309", "#BE185D", "#4F46E5", "#047857", "#9A3412",
];

pub const CHAMBER_COLORS: [&str; 6] = [
    "#2563EB", "#10B981", "#F59E0B", "#EC4899", "#8B5CF6", "#06B6D4",
];

pub fn create_knee_actuator_preset() -> InflatableProject {
    let r = 15.0_f64;
    let w = (2.0 * PI * r * 100.0).round() / 100.0; // 94.25 cm
    let h = 45.0;
    let back_u = 39.1;
    let back_l = 38.9;
    let back_span_rad = back_u / r;
    let theta0 = PI - back_span_rad * 0.5;
    let hinge_z = r * theta0.cos();
    let theta_lower = theta0 - (w - back_l) / r;

    let upper_tube = PatternPiece {
        id: "knee_upper_tube".into(),
        name: "Upper Tube".into(),
        offset_x: 0.0,
        offset_y: 68.0,
        vertices: vec![
            PatternVertex {
                id: "ut_0".into(),
                x: 0.0,
                y: 0.0,
                is_anchor: true,
            },
            PatternVertex {
                id: "ut_1".into(),
                x: back_u,
                y: -4.5,
                is_anchor: true,
            },
            PatternVertex {
                id: "ut_2".into(),
                x: w,
                y: 0.0,
                is_anchor: true,
            },
            PatternVertex {
                id: "ut_3".into(),
                x: w,
                y: h,
                is_anchor: true,
            },
            PatternVertex {
                id: "ut_4".into(),
                x: 0.0,
                y: h,
                is_anchor: true,
            },
        ],
        holes: None,
        internal_lines: Vec::new(),
        chamber_in: Some(1),
        chamber_out: None,
        parametric: ParametricMeta::Polygon,
        symmetry_link: None,
        self_symmetry: None,
        init3d: Some(Init3DHint::Cylinder {
            radius_cm: r,
            origin_cm: [0.0, 5.5, 0.0],
            angle_offset_rad: theta0,
            y_sign: 1,
            normal_outward: true,
        }),
        bend_role: Some(BendRole::Upper),
        is_base: None,
        grain_angle_deg: None,
        seam_allowance_cm: None,
        side_seam_allowance_cm: std::collections::BTreeMap::new(),
        material_override: None,
        patch_link: None,
    };

    let lower_tube = PatternPiece {
        id: "knee_lower_tube".into(),
        name: "Lower Tube".into(),
        offset_x: 0.0,
        offset_y: 4.0,
        vertices: vec![
            PatternVertex {
                id: "lt_0".into(),
                x: 0.0,
                y: 0.0,
                is_anchor: true,
            },
            PatternVertex {
                id: "lt_1".into(),
                x: w,
                y: 0.0,
                is_anchor: true,
            },
            PatternVertex {
                id: "lt_2".into(),
                x: w,
                y: h,
                is_anchor: true,
            },
            PatternVertex {
                id: "lt_3".into(),
                x: ((w - back_l) * 100.0).round() / 100.0,
                y: h + 4.0,
                is_anchor: true,
            },
            PatternVertex {
                id: "lt_4".into(),
                x: 0.0,
                y: h,
                is_anchor: true,
            },
        ],
        holes: None,
        internal_lines: Vec::new(),
        chamber_in: Some(1),
        chamber_out: None,
        parametric: ParametricMeta::Polygon,
        symmetry_link: None,
        self_symmetry: None,
        init3d: Some(Init3DHint::Cylinder {
            radius_cm: r,
            origin_cm: [0.0, -h - 5.0, 0.0],
            angle_offset_rad: theta_lower,
            y_sign: 1,
            normal_outward: true,
        }),
        bend_role: Some(BendRole::Lower),
        is_base: None,
        grain_angle_deg: None,
        seam_allowance_cm: None,
        side_seam_allowance_cm: std::collections::BTreeMap::new(),
        material_override: None,
        patch_link: None,
    };

    let mut upper_cap = create_circle_piece(
        Some("knee_upper_cap"),
        "Upper Cap (Ø30)",
        r,
        28,
        126.0,
        91.0,
        Some(1),
        None,
    );
    upper_cap.init3d = Some(Init3DHint::Plane {
        origin_cm: [0.0, h + 5.5, 0.0],
        axis_x: [theta0.sin(), 0.0, theta0.cos()],
        axis_y: [theta0.cos(), 0.0, -theta0.sin()],
        flip_normal: false,
    });

    let mut lower_cap = create_circle_piece(
        Some("knee_lower_cap"),
        "Lower Cap (Ø30)",
        r,
        28,
        126.0,
        27.0,
        Some(1),
        None,
    );
    lower_cap.symmetry_link = Some(SymmetryLink {
        target_piece_id: "knee_upper_cap".into(),
        mode: SymmetryMode::Equal,
    });
    lower_cap.is_base = Some(true);
    lower_cap.init3d = Some(Init3DHint::Plane {
        origin_cm: [0.0, -h - 5.0, 0.0],
        axis_x: [theta_lower.sin(), 0.0, theta_lower.cos()],
        axis_y: [-theta_lower.cos(), 0.0, theta_lower.sin()],
        flip_normal: false,
    });

    let mut front_lens = create_lens_piece(
        Some("knee_front_lens"),
        "Front Pocket Lens",
        51.7,
        17.2,
        16,
        30.0,
        -22.0,
        Some(2),
        None,
    );
    front_lens.init3d = Some(Init3DHint::LensCurved {
        origin_cm: [0.0, 0.0, 0.0],
        radius_cm: r,
        center_angle_rad: 0.0,
        angular_span_rad: 2.0 * PI - back_span_rad,
        radial_offset_cm: 1.8,
        axis_x: false,
        rot_euler_deg: [0.0, 0.0, 0.0],
    });

    let mut upper_wall = create_half_disc_piece(
        Some("knee_upper_wall"),
        "Upper Wall",
        16.5,
        16,
        84.0,
        -31.0,
        Some(2),
        Some(1),
    );
    upper_wall.init3d = Some(Init3DHint::Plane {
        origin_cm: [0.0, 0.7, hinge_z],
        axis_x: [-1.0, 0.0, 0.0],
        axis_y: [0.0, 0.0, 1.0],
        flip_normal: false,
    });

    let mut lower_wall = create_half_disc_piece(
        Some("knee_lower_wall"),
        "Lower Wall",
        16.5,
        16,
        126.0,
        -31.0,
        Some(2),
        Some(1),
    );
    lower_wall.symmetry_link = Some(SymmetryLink {
        target_piece_id: "knee_upper_wall".into(),
        mode: SymmetryMode::Equal,
    });
    lower_wall.init3d = Some(Init3DHint::Plane {
        origin_cm: [0.0, -0.7, hinge_z],
        axis_x: [1.0, 0.0, 0.0],
        axis_y: [0.0, 0.0, 1.0],
        flip_normal: false,
    });

    let seams = vec![
        Seam {
            id: "seam_upper_tube_close".into(),
            name: "Upper Tube Cylinder Seam".into(),
            color: SEAM_COLORS[0].into(),
            lock_length: false,
            members: vec![
                SeamMember {
                    piece_id: upper_tube.id.clone(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(2),
                    internal_line_id: None,
                    reverse: false,
                },
                SeamMember {
                    piece_id: upper_tube.id.clone(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(4),
                    internal_line_id: None,
                    reverse: true,
                },
            ],
            fold_hint: SeamFoldHint::Auto,
            construction: SeamConstruction::Auto,
            symmetry: crate::model::types::SeamSymmetryMode::Off,
        },
        Seam {
            id: "seam_lower_tube_close".into(),
            name: "Lower Tube Cylinder Seam".into(),
            color: SEAM_COLORS[0].into(),
            lock_length: false,
            members: vec![
                SeamMember {
                    piece_id: lower_tube.id.clone(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(1),
                    internal_line_id: None,
                    reverse: false,
                },
                SeamMember {
                    piece_id: lower_tube.id.clone(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(4),
                    internal_line_id: None,
                    reverse: true,
                },
            ],
            fold_hint: SeamFoldHint::Auto,
            construction: SeamConstruction::Auto,
            symmetry: crate::model::types::SeamSymmetryMode::Off,
        },
        Seam {
            id: "seam_upper_cap".into(),
            name: "Upper Cap Seam".into(),
            color: SEAM_COLORS[1].into(),
            lock_length: true,
            members: vec![
                SeamMember {
                    piece_id: upper_tube.id.clone(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(3),
                    internal_line_id: None,
                    reverse: true,
                },
                SeamMember {
                    piece_id: upper_cap.id.clone(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(0),
                    internal_line_id: None,
                    reverse: false,
                },
            ],
            fold_hint: SeamFoldHint::Auto,
            construction: SeamConstruction::Auto,
            symmetry: crate::model::types::SeamSymmetryMode::Off,
        },
        Seam {
            id: "seam_lower_cap".into(),
            name: "Lower Cap Seam".into(),
            color: SEAM_COLORS[1].into(),
            lock_length: true,
            members: vec![
                SeamMember {
                    piece_id: lower_tube.id.clone(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(0),
                    internal_line_id: None,
                    reverse: false,
                },
                SeamMember {
                    piece_id: lower_cap.id.clone(),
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
            id: "seam_back_knee".into(),
            name: "Back of Knee Seam".into(),
            color: SEAM_COLORS[2].into(),
            lock_length: false,
            members: vec![
                SeamMember {
                    piece_id: upper_tube.id.clone(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(0),
                    internal_line_id: None,
                    reverse: false,
                },
                SeamMember {
                    piece_id: lower_tube.id.clone(),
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
            id: "seam_pocket_hinge".into(),
            name: "Pocket Walls Hinge Seam".into(),
            color: SEAM_COLORS[3].into(),
            lock_length: false,
            members: vec![
                SeamMember {
                    piece_id: upper_wall.id.clone(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(0),
                    internal_line_id: None,
                    reverse: false,
                },
                SeamMember {
                    piece_id: lower_wall.id.clone(),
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
            id: "seam_upper_pocket_3way".into(),
            name: "Upper Pocket 3-Way Seam".into(),
            color: SEAM_COLORS[4].into(),
            lock_length: false,
            members: vec![
                SeamMember {
                    piece_id: upper_tube.id.clone(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(1),
                    internal_line_id: None,
                    reverse: false,
                },
                SeamMember {
                    piece_id: front_lens.id.clone(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(1),
                    internal_line_id: None,
                    reverse: true,
                },
                SeamMember {
                    piece_id: upper_wall.id.clone(),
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
            id: "seam_lower_pocket_3way".into(),
            name: "Lower Pocket 3-Way Seam".into(),
            color: SEAM_COLORS[5].into(),
            lock_length: false,
            members: vec![
                SeamMember {
                    piece_id: lower_tube.id.clone(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(3),
                    internal_line_id: None,
                    reverse: false,
                },
                SeamMember {
                    piece_id: front_lens.id.clone(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(0),
                    internal_line_id: None,
                    reverse: true,
                },
                SeamMember {
                    piece_id: lower_wall.id.clone(),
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
    ];

    InflatableProject {
        version: 1,
        name: "Knee Actuator (T1)".into(),
        description: Some(
            "Two-chamber bending knee joint (T1): Chamber 1 holds the leg pressurized at 20 kPa; inflating Chamber 2 bends the knee backward; releasing Chamber 2 returns it smoothly with zero overlap."
                .into(),
        ),
        material: fabric_presets()[0].clone(),
        chambers: vec![
            Chamber::new(1, "Chamber 1 (Main Tubes)", 20.0, "#2563EB"),
            Chamber::new(2, "Chamber 2 (Front Pocket)", 0.0, "#0D9488"),
        ],
        pieces: vec![
            upper_tube,
            lower_tube,
            upper_cap,
            lower_cap,
            front_lens,
            upper_wall,
            lower_wall,
        ],
        seams,
        weights: Vec::new(),
        sim_settings: SimSettings::default(),
        snap_to_grid: false,
        grid_size_cm: 1.0,
        global_lock_seam_lengths: false,
        default_seam_allowance_cm: default_seam_allowance_cm(),
        show_seam_allowance: true,
    }
}

pub fn create_reference_actuator_preset() -> InflatableProject {
    let r = 9.0_f64;
    let w = (2.0 * PI * r * 100.0).round() / 100.0;
    let h = 56.0;
    let h_bot = 17.0;
    let h_mid = 22.0;
    let h_top = 17.0;
    let w_front = 24.0;
    let w_back = ((w - w_front) * 100.0).round() / 100.0;
    let front_span = w_front / r;
    let back_span = w_back / r;
    let th_back = PI - back_span * 0.5;
    let th_front = -front_span * 0.5;

    let mut bot_ring = create_rectangle_piece(
        Some("ref_bot_ring"),
        "Lower Tube Section",
        w,
        h_bot,
        10.0,
        10.0,
        Some(1),
        None,
    );
    bot_ring.bend_role = Some(BendRole::Lower);
    bot_ring.vertices = vec![
        PatternVertex {
            id: "rbr0".into(),
            x: 0.0,
            y: 0.0,
            is_anchor: true,
        },
        PatternVertex {
            id: "rbr1".into(),
            x: w,
            y: 0.0,
            is_anchor: true,
        },
        PatternVertex {
            id: "rbr2".into(),
            x: w,
            y: h_bot,
            is_anchor: true,
        },
        PatternVertex {
            id: "rbr3".into(),
            x: w_back,
            y: h_bot,
            is_anchor: true,
        },
        PatternVertex {
            id: "rbr4".into(),
            x: 0.0,
            y: h_bot,
            is_anchor: true,
        },
    ];
    bot_ring.parametric = ParametricMeta::Polygon;
    bot_ring.init3d = Some(Init3DHint::Cylinder {
        radius_cm: r,
        origin_cm: [0.0, -h * 0.5, 0.0],
        angle_offset_rad: th_back,
        y_sign: 1,
        normal_outward: true,
    });

    let mut top_ring = create_rectangle_piece(
        Some("ref_top_ring"),
        "Upper Tube Section",
        w,
        h_top,
        10.0,
        66.0,
        Some(1),
        None,
    );
    top_ring.bend_role = Some(BendRole::Upper);
    top_ring.vertices = vec![
        PatternVertex {
            id: "rtr0".into(),
            x: 0.0,
            y: 0.0,
            is_anchor: true,
        },
        PatternVertex {
            id: "rtr1".into(),
            x: w_back,
            y: 0.0,
            is_anchor: true,
        },
        PatternVertex {
            id: "rtr2".into(),
            x: w,
            y: 0.0,
            is_anchor: true,
        },
        PatternVertex {
            id: "rtr3".into(),
            x: w,
            y: h_top,
            is_anchor: true,
        },
        PatternVertex {
            id: "rtr4".into(),
            x: 0.0,
            y: h_top,
            is_anchor: true,
        },
    ];
    top_ring.parametric = ParametricMeta::Polygon;
    top_ring.init3d = Some(Init3DHint::Cylinder {
        radius_cm: r,
        origin_cm: [0.0, h * 0.5 - h_top, 0.0],
        angle_offset_rad: th_back,
        y_sign: 1,
        normal_outward: true,
    });

    let mut mid_back = create_rectangle_piece(
        Some("ref_mid_back"),
        "Mid Back Wall (C1)",
        w_back,
        h_mid,
        10.0,
        36.0,
        Some(1),
        None,
    );
    mid_back.init3d = Some(Init3DHint::Cylinder {
        radius_cm: r,
        origin_cm: [0.0, -h_mid * 0.5, 0.0],
        angle_offset_rad: th_back,
        y_sign: 1,
        normal_outward: true,
    });

    let mut mid_shared = create_rectangle_piece(
        Some("ref_mid_shared"),
        "Shared Pouch Wall (C1|C2)",
        w_front,
        h_mid,
        50.0,
        36.0,
        Some(1),
        Some(2),
    );
    mid_shared.init3d = Some(Init3DHint::Cylinder {
        radius_cm: r,
        origin_cm: [0.0, -h_mid * 0.5, 0.0],
        angle_offset_rad: th_front,
        y_sign: 1,
        normal_outward: true,
    });

    let mut pouch_outer = create_rectangle_piece(
        Some("ref_pouch_outer"),
        "Actuator Pouch Outer (C2)",
        w_front,
        h_mid,
        82.0,
        36.0,
        Some(2),
        None,
    );
    pouch_outer.symmetry_link = Some(SymmetryLink {
        target_piece_id: mid_shared.id.clone(),
        mode: SymmetryMode::Equal,
    });
    pouch_outer.init3d = Some(Init3DHint::Cylinder {
        radius_cm: r + 1.0,
        origin_cm: [0.0, -h_mid * 0.5, 0.0],
        angle_offset_rad: th_front,
        y_sign: 1,
        normal_outward: true,
    });

    let mut bot_cap = create_circle_piece(
        Some("ref_bot_cap"),
        "Bottom Cap (Ø18)",
        r,
        24,
        84.0,
        18.0,
        Some(1),
        None,
    );
    bot_cap.is_base = Some(true);
    bot_cap.init3d = Some(Init3DHint::Plane {
        origin_cm: [0.0, -h * 0.5, 0.0],
        axis_x: [th_back.sin(), 0.0, th_back.cos()],
        axis_y: [-th_back.cos(), 0.0, th_back.sin()],
        flip_normal: false,
    });

    let mut top_cap = create_circle_piece(
        Some("ref_top_cap"),
        "Top Cap (Ø18)",
        r,
        24,
        84.0,
        75.0,
        Some(1),
        None,
    );
    top_cap.symmetry_link = Some(SymmetryLink {
        target_piece_id: bot_cap.id.clone(),
        mode: SymmetryMode::Equal,
    });
    top_cap.init3d = Some(Init3DHint::Plane {
        origin_cm: [0.0, h * 0.5, 0.0],
        axis_x: [th_back.sin(), 0.0, th_back.cos()],
        axis_y: [th_back.cos(), 0.0, -th_back.sin()],
        flip_normal: false,
    });

    let seams = vec![
        Seam {
            id: "ref_s1".into(),
            name: "Lower Ring Seam".into(),
            color: SEAM_COLORS[0].into(),
            lock_length: false,
            members: vec![
                SeamMember {
                    piece_id: bot_ring.id.clone(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(1),
                    internal_line_id: None,
                    reverse: false,
                },
                SeamMember {
                    piece_id: bot_ring.id.clone(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(4),
                    internal_line_id: None,
                    reverse: true,
                },
            ],
            fold_hint: SeamFoldHint::Auto,
            construction: SeamConstruction::Auto,
            symmetry: crate::model::types::SeamSymmetryMode::Off,
        },
        Seam {
            id: "ref_s2".into(),
            name: "Upper Ring Seam".into(),
            color: SEAM_COLORS[0].into(),
            lock_length: false,
            members: vec![
                SeamMember {
                    piece_id: top_ring.id.clone(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(2),
                    internal_line_id: None,
                    reverse: false,
                },
                SeamMember {
                    piece_id: top_ring.id.clone(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(4),
                    internal_line_id: None,
                    reverse: true,
                },
            ],
            fold_hint: SeamFoldHint::Auto,
            construction: SeamConstruction::Auto,
            symmetry: crate::model::types::SeamSymmetryMode::Off,
        },
        Seam {
            id: "ref_s3".into(),
            name: "Bottom Cap Seam".into(),
            color: SEAM_COLORS[1].into(),
            lock_length: true,
            members: vec![
                SeamMember {
                    piece_id: bot_ring.id.clone(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(0),
                    internal_line_id: None,
                    reverse: false,
                },
                SeamMember {
                    piece_id: bot_cap.id.clone(),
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
            id: "ref_s4".into(),
            name: "Top Cap Seam".into(),
            color: SEAM_COLORS[1].into(),
            lock_length: true,
            members: vec![
                SeamMember {
                    piece_id: top_ring.id.clone(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(3),
                    internal_line_id: None,
                    reverse: true,
                },
                SeamMember {
                    piece_id: top_cap.id.clone(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(0),
                    internal_line_id: None,
                    reverse: false,
                },
            ],
            fold_hint: SeamFoldHint::Auto,
            construction: SeamConstruction::Auto,
            symmetry: crate::model::types::SeamSymmetryMode::Off,
        },
        Seam {
            id: "ref_s5".into(),
            name: "Mid Back Bottom Seam".into(),
            color: SEAM_COLORS[2].into(),
            lock_length: false,
            members: vec![
                SeamMember {
                    piece_id: bot_ring.id.clone(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(3),
                    internal_line_id: None,
                    reverse: true,
                },
                SeamMember {
                    piece_id: mid_back.id.clone(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(0),
                    internal_line_id: None,
                    reverse: false,
                },
            ],
            fold_hint: SeamFoldHint::Auto,
            construction: SeamConstruction::Auto,
            symmetry: crate::model::types::SeamSymmetryMode::Off,
        },
        Seam {
            id: "ref_s6".into(),
            name: "Mid Back Top Seam".into(),
            color: SEAM_COLORS[2].into(),
            lock_length: false,
            members: vec![
                SeamMember {
                    piece_id: top_ring.id.clone(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(0),
                    internal_line_id: None,
                    reverse: false,
                },
                SeamMember {
                    piece_id: mid_back.id.clone(),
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
            id: "ref_s7".into(),
            name: "Pouch Right 3-Way Seam".into(),
            color: SEAM_COLORS[3].into(),
            lock_length: false,
            members: vec![
                SeamMember {
                    piece_id: mid_back.id.clone(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(1),
                    internal_line_id: None,
                    reverse: false,
                },
                SeamMember {
                    piece_id: mid_shared.id.clone(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(3),
                    internal_line_id: None,
                    reverse: true,
                },
                SeamMember {
                    piece_id: pouch_outer.id.clone(),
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
            id: "ref_s8".into(),
            name: "Pouch Left 3-Way Seam".into(),
            color: SEAM_COLORS[3].into(),
            lock_length: false,
            members: vec![
                SeamMember {
                    piece_id: mid_back.id.clone(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(3),
                    internal_line_id: None,
                    reverse: true,
                },
                SeamMember {
                    piece_id: mid_shared.id.clone(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(1),
                    internal_line_id: None,
                    reverse: false,
                },
                SeamMember {
                    piece_id: pouch_outer.id.clone(),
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
            id: "ref_s9".into(),
            name: "Pouch Bottom 3-Way Seam".into(),
            color: SEAM_COLORS[4].into(),
            lock_length: false,
            members: vec![
                SeamMember {
                    piece_id: bot_ring.id.clone(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(2),
                    internal_line_id: None,
                    reverse: true,
                },
                SeamMember {
                    piece_id: mid_shared.id.clone(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(0),
                    internal_line_id: None,
                    reverse: false,
                },
                SeamMember {
                    piece_id: pouch_outer.id.clone(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(0),
                    internal_line_id: None,
                    reverse: false,
                },
            ],
            fold_hint: SeamFoldHint::Auto,
            construction: SeamConstruction::Auto,
            symmetry: crate::model::types::SeamSymmetryMode::Off,
        },
        Seam {
            id: "ref_s10".into(),
            name: "Pouch Top 3-Way Seam".into(),
            color: SEAM_COLORS[4].into(),
            lock_length: false,
            members: vec![
                SeamMember {
                    piece_id: top_ring.id.clone(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(1),
                    internal_line_id: None,
                    reverse: false,
                },
                SeamMember {
                    piece_id: mid_shared.id.clone(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(2),
                    internal_line_id: None,
                    reverse: true,
                },
                SeamMember {
                    piece_id: pouch_outer.id.clone(),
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
    ];

    InflatableProject {
        version: 1,
        name: "Reference Bending Actuator (T2)".into(),
        description: Some(
            "Two-chamber pouch-motor reference bending actuator: straight cylinder at P2=0, bends cleanly with P2, returns straight with 0.000 L overlap."
                .into(),
        ),
        material: fabric_presets()[0].clone(),
        chambers: vec![
            Chamber::new(1, "Chamber 1 (Main Beam)", 20.0, "#2563EB"),
            Chamber::new(2, "Chamber 2 (Side Pouch)", 0.0, "#0D9488"),
        ],
        pieces: vec![bot_ring, top_ring, mid_back, mid_shared, pouch_outer, bot_cap, top_cap],
        seams,
        weights: Vec::new(),
        sim_settings: SimSettings::default(),
        snap_to_grid: false,
        grid_size_cm: 1.0,
        global_lock_seam_lengths: false,
        default_seam_allowance_cm: default_seam_allowance_cm(),
        show_seam_allowance: true,
    }
}

pub fn create_simple_pillow_preset() -> InflatableProject {
    let mut top = create_rectangle_piece(
        Some("pillow_top"),
        "Top Panel",
        30.0,
        24.0,
        10.0,
        10.0,
        Some(1),
        None,
    );
    top.init3d = Some(Init3DHint::Plane {
        origin_cm: [-15.0, 2.0, 12.0],
        axis_x: [1.0, 0.0, 0.0],
        axis_y: [0.0, 0.0, -1.0],
        flip_normal: false,
    });

    let mut bot = create_rectangle_piece(
        Some("pillow_bottom"),
        "Bottom Panel",
        30.0,
        24.0,
        48.0,
        10.0,
        Some(1),
        None,
    );
    bot.symmetry_link = Some(SymmetryLink {
        target_piece_id: top.id.clone(),
        mode: SymmetryMode::Equal,
    });
    bot.is_base = Some(true);
    bot.init3d = Some(Init3DHint::Plane {
        origin_cm: [-15.0, -2.0, -12.0],
        axis_x: [1.0, 0.0, 0.0],
        axis_y: [0.0, 0.0, 1.0],
        flip_normal: false,
    });

    let seams = vec![
        Seam {
            id: "ps_0".into(),
            name: "Front Seam".into(),
            color: SEAM_COLORS[0].into(),
            lock_length: true,
            members: vec![
                SeamMember {
                    piece_id: top.id.clone(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(0),
                    internal_line_id: None,
                    reverse: false,
                },
                SeamMember {
                    piece_id: bot.id.clone(),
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
            id: "ps_1".into(),
            name: "Right Seam".into(),
            color: SEAM_COLORS[1].into(),
            lock_length: true,
            members: vec![
                SeamMember {
                    piece_id: top.id.clone(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(1),
                    internal_line_id: None,
                    reverse: false,
                },
                SeamMember {
                    piece_id: bot.id.clone(),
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
            id: "ps_2".into(),
            name: "Back Seam".into(),
            color: SEAM_COLORS[2].into(),
            lock_length: true,
            members: vec![
                SeamMember {
                    piece_id: top.id.clone(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(2),
                    internal_line_id: None,
                    reverse: false,
                },
                SeamMember {
                    piece_id: bot.id.clone(),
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
            id: "ps_3".into(),
            name: "Left Seam".into(),
            color: SEAM_COLORS[3].into(),
            lock_length: true,
            members: vec![
                SeamMember {
                    piece_id: top.id.clone(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(3),
                    internal_line_id: None,
                    reverse: false,
                },
                SeamMember {
                    piece_id: bot.id.clone(),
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

    InflatableProject {
        version: 1,
        name: "Simple Inflatable Pillow".into(),
        description: Some("Two-panel woven cushion great for testing floor/press-plate loads and 45° bias stretch.".into()),
        material: fabric_presets()[0].clone(),
        chambers: vec![Chamber::new(1, "Chamber 1", 25.0, "#2563EB")],
        pieces: vec![top, bot],
        seams,
        weights: Vec::new(),
        sim_settings: SimSettings {
            floor_enabled: true,
            press_plate_enabled: false,
            stabilize_base: false,
            mesh_resolution_cm: 2.5,
            ..SimSettings::default()
        },
        snap_to_grid: false,
        grid_size_cm: 1.0,
        global_lock_seam_lengths: false,
        default_seam_allowance_cm: default_seam_allowance_cm(),
        show_seam_allowance: true,
    }
}

pub fn create_horizontal_cantilever_tube_preset() -> InflatableProject {
    let r = 6.57_f64;
    let w = 2.0 * PI * r; // 41.28 cm circumference (matches samples/tube.json)
    let len = 52.35_f64; // 52.35 cm length (matches samples/tube.json)
    let cy = 20.0_f64;

    let mut tube = create_rectangle_piece(
        Some("cant_tube"),
        "Cantilever Tube",
        w,
        len,
        0.0,
        0.0,
        Some(1),
        None,
    );
    tube.init3d = Some(Init3DHint::CylinderX {
        radius_cm: r,
        origin_cm: [0.0, cy, 0.0],
        angle_offset_rad: 0.0,
        x_sign: 1,
        normal_outward: true,
        wrap_y: false,
    });

    let mut root_cap = create_circle_piece(
        Some("cant_root_cap"),
        "Root Cap (Fixed Base)",
        r,
        28,
        -18.0,
        len * 0.5,
        Some(1),
        None,
    );
    root_cap.is_base = Some(true);
    root_cap.init3d = Some(Init3DHint::Plane {
        origin_cm: [0.0, cy, 0.0],
        axis_x: [0.0, 1.0, 0.0],
        axis_y: [0.0, 0.0, -1.0],
        flip_normal: false,
    });

    let mut tip_cap = create_circle_piece(
        Some("cant_tip_cap"),
        "Tip Cap (Loaded End)",
        r,
        28,
        w + 18.0,
        len * 0.5,
        Some(1),
        None,
    );
    tip_cap.init3d = Some(Init3DHint::Plane {
        origin_cm: [len, cy, 0.0],
        axis_x: [0.0, 1.0, 0.0],
        axis_y: [0.0, 0.0, 1.0],
        flip_normal: false,
    });

    let seams = vec![
        Seam {
            id: "cs_long".into(),
            name: "Tube Seam".into(),
            color: SEAM_COLORS[0].into(),
            lock_length: true,
            members: vec![
                SeamMember {
                    piece_id: tube.id.clone(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(1),
                    internal_line_id: None,
                    reverse: false,
                },
                SeamMember {
                    piece_id: tube.id.clone(),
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
            id: "cs_root".into(),
            name: "Root Cap Seam".into(),
            color: SEAM_COLORS[1].into(),
            lock_length: true,
            members: vec![
                SeamMember {
                    piece_id: tube.id.clone(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(0),
                    internal_line_id: None,
                    reverse: false,
                },
                SeamMember {
                    piece_id: root_cap.id.clone(),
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
            id: "cs_tip".into(),
            name: "Tip Cap Seam".into(),
            color: SEAM_COLORS[2].into(),
            lock_length: true,
            members: vec![
                SeamMember {
                    piece_id: tube.id.clone(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(2),
                    internal_line_id: None,
                    reverse: false,
                },
                SeamMember {
                    piece_id: tip_cap.id.clone(),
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

    InflatableProject {
        version: 1,
        name: "Horizontal Cantilever Tube".into(),
        description: Some(
            "Horizontally cantilevered pressurized beam (Ø13.1 × 52.4 cm) with tip payload for bending & ideal-gas verification.".into(),
        ),
        material: fabric_presets()[0].clone(),
        chambers: vec![Chamber::new(1, "Chamber 1", 20.0, CHAMBER_COLORS[0])],
        pieces: vec![tube, root_cap, tip_cap],
        seams,
        weights: vec![MountedWeight {
            id: "cant_weight_1".into(),
            name: "Tip Test Weight".into(),
            piece_id: "cant_tip_cap".into(),
            x: 0.0,
            y: 0.0,
            radius_cm: 3.5,
            mass_kg: 1.0,
            enabled: true,
        }],
        sim_settings: SimSettings {
            contact_enabled: true,
            settle_before_contact: false,
            settle_steps: 90,
            floor_enabled: false,
            press_plate_enabled: false,
            press_plate_load_n: 50.0,
            mesh_resolution_cm: 2.0,
            gravity_enabled: false,
            stabilize_base: true,
            ..SimSettings::default()
        },
        snap_to_grid: false,
        grid_size_cm: 1.0,
        global_lock_seam_lengths: false,
        default_seam_allowance_cm: default_seam_allowance_cm(),
        show_seam_allowance: true,
    }
}

/// 1.2 m (120 cm) 2-chamber pneumatic lifting arm (Ø22 cm, TPU-Coated Nylon 210D)
/// with a 2 kg tip payload and solenoid-valve actuation:
/// - Chamber 1 (Main Arm): anchored 14 cm mounting collar + ±25° centered mitered pocket-hinge
///   so the arm naturally bends downward when Chamber 2 is vented.
/// - Chamber 2 (Bottom Bellows): 38 cm bottom lens + mitered C2/C1 internal baffles.
///   Actuating Valve 2 (Inflate / Closed / Vent) from a regulated 48 kPa supply repeatedly lifts,
///   holds, and lowers the 2 kg tip payload across horizontal with 0 intersections & 0 chamber overlap.
pub fn create_lifting_arm_120cm_preset() -> InflatableProject {
    create_lifting_arm_120cm_with_params(22.0, 28.0, 20.0, 52.0)
}

pub fn create_lifting_arm_120cm_with_params(
    miter_half_deg: f64,
    lens_h_cm: f64,
    p1_kpa: f64,
    reservoir_pressure_kpa: f64,
) -> InflatableProject {
    let radius_cm = 11.0_f64;
    let prox_len_cm = 32.0_f64;
    let back_hinge_deg = 160.0_f64;

    let c = 2.0 * PI * radius_cm;
    let cy = 100.0_f64;
    let back_span_rad = back_hinge_deg.to_radians();
    let half_back = back_span_rad * 0.5;
    let back_arc = radius_cm * back_span_rad;
    let pocket_arc = c - back_arc;
    let theta0 = -half_back;
    let beta = miter_half_deg.to_radians();
    let tan_b = beta.tan();
    let cos_b = beta.cos();
    let sin_b = beta.sin();

    let r_tan_b = radius_cm * tan_b;
    let y_hinge = cy + radius_cm * half_back.cos();
    let z_hinge = radius_cm * half_back.sin();
    let x_hinge_offset = radius_cm * half_back.cos() * tan_b;
    let gap_half = r_tan_b + 0.8;
    let x_hinge = prox_len_cm + gap_half;
    let dist_len_cm = (120.0 - (prox_len_cm + 2.0 * gap_half)).max(40.0);
    let total_len = prox_len_cm + 2.0 * gap_half + dist_len_cm;

    let collar_len = 14.0_f64;
    let prox_free_len = (prox_len_cm - collar_len).max(12.0);

    let mut root_collar = create_rectangle_piece(
        Some("arm_root_collar"),
        "Root Mounting Collar (Fixed)",
        c,
        collar_len,
        0.0,
        -collar_len - 8.0,
        Some(1),
        None,
    );
    root_collar.is_base = Some(true);
    root_collar.init3d = Some(Init3DHint::CylinderX {
        radius_cm,
        origin_cm: [0.0, cy, 0.0],
        angle_offset_rad: theta0,
        x_sign: 1,
        normal_outward: true,
        wrap_y: false,
    });

    let miter_dy = |x_u: f64| -> f64 {
        let th = theta0 + x_u / radius_cm;
        r_tan_b * th.cos()
    };
    let top_segs = 14usize;
    let bot_segs = 18usize;

    // Proximal Tube (Chamber 1) with smooth centered cosine miter cut
    let mut prox_verts = vec![
        PatternVertex {
            id: "pt_0".into(),
            x: 0.0,
            y: 0.0,
            is_anchor: true,
        },
        PatternVertex {
            id: "pt_1".into(),
            x: c,
            y: 0.0,
            is_anchor: true,
        },
        PatternVertex {
            id: "pt_2".into(),
            x: c,
            y: prox_free_len + miter_dy(c),
            is_anchor: true,
        },
    ];
    for i in 1..bot_segs {
        let t = i as f64 / bot_segs as f64;
        let xu = c - t * pocket_arc;
        prox_verts.push(PatternVertex {
            id: format!("pt_bot_{i}"),
            x: xu,
            y: prox_free_len + miter_dy(xu),
            is_anchor: false,
        });
    }
    prox_verts.push(PatternVertex {
        id: "pt_3".into(),
        x: back_arc,
        y: prox_free_len + miter_dy(back_arc),
        is_anchor: true,
    });
    for i in 1..top_segs {
        let t = i as f64 / top_segs as f64;
        let xu = back_arc * (1.0 - t);
        prox_verts.push(PatternVertex {
            id: format!("pt_top_{i}"),
            x: xu,
            y: prox_free_len + miter_dy(xu),
            is_anchor: false,
        });
    }
    prox_verts.push(PatternVertex {
        id: "pt_4".into(),
        x: 0.0,
        y: prox_free_len + miter_dy(0.0),
        is_anchor: true,
    });

    let prox_tube = PatternPiece {
        id: "arm_prox_tube".into(),
        name: "Proximal Tube".into(),
        offset_x: 0.0,
        offset_y: 0.0,
        vertices: prox_verts,
        holes: None,
        internal_lines: Vec::new(),
        chamber_in: Some(1),
        chamber_out: None,
        parametric: ParametricMeta::Polygon,
        symmetry_link: None,
        self_symmetry: None,
        init3d: Some(Init3DHint::CylinderX {
            radius_cm,
            origin_cm: [collar_len, cy, 0.0],
            angle_offset_rad: theta0,
            x_sign: 1,
            normal_outward: true,
            wrap_y: false,
        }),
        bend_role: Some(BendRole::Lower),
        is_base: None,
        grain_angle_deg: None,
        seam_allowance_cm: None,
        side_seam_allowance_cm: std::collections::BTreeMap::new(),
        material_override: None,
        patch_link: None,
    };

    // Distal Boom Tube (Chamber 1) with mirror smooth centered cosine miter cut
    let mut dist_verts = vec![PatternVertex {
        id: "dt_0".into(),
        x: 0.0,
        y: -miter_dy(0.0),
        is_anchor: true,
    }];
    for i in 1..top_segs {
        let t = i as f64 / top_segs as f64;
        let xu = back_arc * t;
        dist_verts.push(PatternVertex {
            id: format!("dt_top_{i}"),
            x: xu,
            y: -miter_dy(xu),
            is_anchor: false,
        });
    }
    dist_verts.push(PatternVertex {
        id: "dt_1".into(),
        x: back_arc,
        y: -miter_dy(back_arc),
        is_anchor: true,
    });
    for i in 1..bot_segs {
        let t = i as f64 / bot_segs as f64;
        let xu = back_arc + t * pocket_arc;
        dist_verts.push(PatternVertex {
            id: format!("dt_bot_{i}"),
            x: xu,
            y: -miter_dy(xu),
            is_anchor: false,
        });
    }
    dist_verts.push(PatternVertex {
        id: "dt_2".into(),
        x: c,
        y: -miter_dy(c),
        is_anchor: true,
    });
    dist_verts.push(PatternVertex {
        id: "dt_3".into(),
        x: c,
        y: dist_len_cm,
        is_anchor: true,
    });
    dist_verts.push(PatternVertex {
        id: "dt_4".into(),
        x: 0.0,
        y: dist_len_cm,
        is_anchor: true,
    });

    let dist_tube = PatternPiece {
        id: "arm_dist_tube".into(),
        name: "Distal Boom Tube".into(),
        offset_x: 0.0,
        offset_y: prox_free_len + 16.0,
        vertices: dist_verts,
        holes: None,
        internal_lines: Vec::new(),
        chamber_in: Some(1),
        chamber_out: None,
        parametric: ParametricMeta::Polygon,
        symmetry_link: None,
        self_symmetry: None,
        init3d: Some(Init3DHint::CylinderX {
            radius_cm,
            origin_cm: [x_hinge + gap_half, cy, 0.0],
            angle_offset_rad: theta0,
            x_sign: 1,
            normal_outward: true,
            wrap_y: false,
        }),
        bend_role: Some(BendRole::Upper),
        is_base: None,
        grain_angle_deg: None,
        seam_allowance_cm: None,
        side_seam_allowance_cm: std::collections::BTreeMap::new(),
        material_override: None,
        patch_link: None,
    };

    // Root Cap (fixed base) & Tip Cap (2 kg payload)
    let ct0 = theta0.cos();
    let st0 = theta0.sin();
    let mut root_cap = create_circle_piece(
        Some("arm_root_cap"),
        "Root Cap (Fixed Mount)",
        radius_cm,
        32,
        -radius_cm - 10.0,
        0.0,
        Some(1),
        None,
    );
    root_cap.is_base = Some(true);
    root_cap.init3d = Some(Init3DHint::Plane {
        origin_cm: [0.0, cy, 0.0],
        axis_x: [0.0, ct0, st0],
        axis_y: [0.0, st0, -ct0],
        flip_normal: false,
    });

    let mut tip_cap = create_circle_piece(
        Some("arm_tip_cap"),
        "Tip Cap (2 kg Payload)",
        radius_cm,
        32,
        c + radius_cm + 10.0,
        prox_free_len + dist_len_cm * 0.5,
        Some(1),
        None,
    );
    tip_cap.init3d = Some(Init3DHint::Plane {
        origin_cm: [total_len, cy, 0.0],
        axis_x: [0.0, ct0, st0],
        axis_y: [0.0, -st0, ct0],
        flip_normal: false,
    });

    // Chamber 2 Bottom Bellows Lens
    let lens_chord = (pocket_arc * 0.92).max(10.0);
    let mut bottom_lens = create_lens_piece(
        Some("arm_bottom_lens"),
        "Bottom Lifting Bellows Lens (C2)",
        lens_chord,
        lens_h_cm,
        22,
        c + 24.0,
        -12.0,
        Some(2),
        None,
    );
    bottom_lens.init3d = Some(Init3DHint::LensCurved {
        origin_cm: [x_hinge, cy, 0.0],
        radius_cm,
        center_angle_rad: PI,
        angular_span_rad: 2.0 * PI - back_span_rad,
        radial_offset_cm: 1.8,
        axis_x: true,
        rot_euler_deg: [0.0, 0.0, 0.0],
    });

    // Internal Pocket Baffle Walls lying on the exact ±beta miter planes
    let make_miter_segment_wall = |id: &str, name: &str, ox: f64, oy: f64| -> PatternPiece {
        let segs = 20usize;
        let mut verts = Vec::with_capacity(segs + 2);
        verts.push(PatternVertex {
            id: format!("{id}_c0"),
            x: -z_hinge,
            y: 0.0,
            is_anchor: true,
        });
        verts.push(PatternVertex {
            id: format!("{id}_c1"),
            x: z_hinge,
            y: 0.0,
            is_anchor: true,
        });
        for i in 1..segs {
            let t = i as f64 / segs as f64;
            let th = half_back + t * (2.0 * PI - back_span_rad);
            let x2 = radius_cm * th.sin();
            let y2 = radius_cm * (half_back.cos() - th.cos()) / cos_b;
            verts.push(PatternVertex {
                id: format!("{id}_a{i}"),
                x: x2,
                y: y2,
                is_anchor: false,
            });
        }
        PatternPiece {
            id: id.into(),
            name: name.into(),
            offset_x: ox,
            offset_y: oy,
            vertices: verts,
            holes: None,
            internal_lines: Vec::new(),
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
        }
    };
    let mut prox_wall = make_miter_segment_wall(
        "arm_prox_wall",
        "Proximal Pocket Wall (C2/C1)",
        c + 24.0,
        22.0,
    );
    prox_wall.init3d = Some(Init3DHint::Plane {
        origin_cm: [prox_len_cm + x_hinge_offset + 0.4, y_hinge, 0.0],
        axis_x: [0.0, 0.0, -1.0],
        axis_y: [-sin_b, -cos_b, 0.0],
        flip_normal: false,
    });

    let mut dist_wall = make_miter_segment_wall(
        "arm_dist_wall",
        "Distal Pocket Wall (C2/C1)",
        c + 24.0,
        48.0,
    );
    dist_wall.symmetry_link = Some(SymmetryLink {
        target_piece_id: "arm_prox_wall".into(),
        mode: SymmetryMode::Equal,
    });
    dist_wall.init3d = Some(Init3DHint::Plane {
        origin_cm: [x_hinge + gap_half - x_hinge_offset - 0.4, y_hinge, 0.0],
        axis_x: [0.0, 0.0, 1.0],
        axis_y: [sin_b, -cos_b, 0.0],
        flip_normal: false,
    });

    let seams = vec![
        Seam {
            id: "s_collar_long".into(),
            name: "Collar Cylinder Seam".into(),
            color: SEAM_COLORS[0].into(),
            lock_length: true,
            members: vec![
                SeamMember {
                    piece_id: "arm_root_collar".into(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(1),
                    internal_line_id: None,
                    reverse: false,
                },
                SeamMember {
                    piece_id: "arm_root_collar".into(),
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
            id: "s_root_cap".into(),
            name: "Root Cap Seam".into(),
            color: SEAM_COLORS[1].into(),
            lock_length: true,
            members: vec![
                SeamMember {
                    piece_id: "arm_root_collar".into(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(0),
                    internal_line_id: None,
                    reverse: false,
                },
                SeamMember {
                    piece_id: "arm_root_cap".into(),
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
            id: "s_collar_prox".into(),
            name: "Collar-to-Proximal Seam".into(),
            color: SEAM_COLORS[1].into(),
            lock_length: true,
            members: vec![
                SeamMember {
                    piece_id: "arm_root_collar".into(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(2),
                    internal_line_id: None,
                    reverse: false,
                },
                SeamMember {
                    piece_id: "arm_prox_tube".into(),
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
            id: "s_prox_long".into(),
            name: "Proximal Cylinder Seam".into(),
            color: SEAM_COLORS[0].into(),
            lock_length: true,
            members: vec![
                SeamMember {
                    piece_id: "arm_prox_tube".into(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(1),
                    internal_line_id: None,
                    reverse: false,
                },
                SeamMember {
                    piece_id: "arm_prox_tube".into(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(4),
                    internal_line_id: None,
                    reverse: true,
                },
            ],
            fold_hint: SeamFoldHint::Auto,
            construction: SeamConstruction::Auto,
            symmetry: crate::model::types::SeamSymmetryMode::Off,
        },
        Seam {
            id: "s_dist_long".into(),
            name: "Distal Cylinder Seam".into(),
            color: SEAM_COLORS[0].into(),
            lock_length: true,
            members: vec![
                SeamMember {
                    piece_id: "arm_dist_tube".into(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(2),
                    internal_line_id: None,
                    reverse: false,
                },
                SeamMember {
                    piece_id: "arm_dist_tube".into(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(4),
                    internal_line_id: None,
                    reverse: true,
                },
            ],
            fold_hint: SeamFoldHint::Auto,
            construction: SeamConstruction::Auto,
            symmetry: crate::model::types::SeamSymmetryMode::Off,
        },
        Seam {
            id: "s_tip_cap".into(),
            name: "Tip Cap Seam".into(),
            color: SEAM_COLORS[1].into(),
            lock_length: true,
            members: vec![
                SeamMember {
                    piece_id: "arm_dist_tube".into(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(3),
                    internal_line_id: None,
                    reverse: false,
                },
                SeamMember {
                    piece_id: "arm_tip_cap".into(),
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
            id: "s_top_hinge".into(),
            name: "Top Hinge Seam".into(),
            color: SEAM_COLORS[2].into(),
            lock_length: true,
            members: vec![
                SeamMember {
                    piece_id: "arm_dist_tube".into(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(0),
                    internal_line_id: None,
                    reverse: false,
                },
                SeamMember {
                    piece_id: "arm_prox_tube".into(),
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
            id: "s_pocket_hinge".into(),
            name: "Pocket Walls Hinge Seam".into(),
            color: SEAM_COLORS[3].into(),
            lock_length: true,
            members: vec![
                SeamMember {
                    piece_id: "arm_dist_wall".into(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(0),
                    internal_line_id: None,
                    reverse: false,
                },
                SeamMember {
                    piece_id: "arm_prox_wall".into(),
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
            id: "s_prox_pocket_3way".into(),
            name: "Proximal Pocket 3-Way Seam".into(),
            color: SEAM_COLORS[4].into(),
            lock_length: false,
            members: vec![
                SeamMember {
                    piece_id: "arm_prox_tube".into(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(2),
                    internal_line_id: None,
                    reverse: false,
                },
                SeamMember {
                    piece_id: "arm_bottom_lens".into(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(0),
                    internal_line_id: None,
                    reverse: true,
                },
                SeamMember {
                    piece_id: "arm_prox_wall".into(),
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
            id: "s_dist_pocket_3way".into(),
            name: "Distal Pocket 3-Way Seam".into(),
            color: SEAM_COLORS[5].into(),
            lock_length: false,
            members: vec![
                SeamMember {
                    piece_id: "arm_dist_tube".into(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(1),
                    internal_line_id: None,
                    reverse: false,
                },
                SeamMember {
                    piece_id: "arm_bottom_lens".into(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(1),
                    internal_line_id: None,
                    reverse: true,
                },
                SeamMember {
                    piece_id: "arm_dist_wall".into(),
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
    ];

    let mut c1 = Chamber::new(
        1,
        "Chamber 1 (Main Arm - Bends Down)",
        p1_kpa,
        CHAMBER_COLORS[0],
    );
    c1.sealed = true;
    c1.valve_orifice_mm = 6.0;
    c1.hose_inner_diam_mm = 10.0;
    c1.hose_length_m = 1.0;

    let mut c2 = Chamber::new(
        2,
        "Chamber 2 (Bottom Bellows - Bends Up)",
        0.0,
        CHAMBER_COLORS[1],
    );
    c2.sealed = true;
    c2.valve_orifice_mm = 7.0;
    c2.hose_inner_diam_mm = 10.0;
    c2.hose_length_m = 1.0;

    let mat = fabric_presets()
        .into_iter()
        .find(|m| m.id == "tpu-nylon-210d")
        .unwrap_or_else(|| fabric_presets()[0].clone());

    InflatableProject {
        version: 1,
        name: format!(
            "1.2m 2-Chamber Lifting Arm (±{:.0}° / {:.0}cm)",
            miter_half_deg, lens_h_cm
        ),
        description: Some(format!(
            "120 cm 2-chamber pneumatic lifting arm (Ø22 cm, free-hanging true-time dynamics): Chamber 1 ({:.0} kPa sealed) naturally bends down via a ±{:.0}° mitered hinge; inflating the {:.0} cm Chamber 2 bottom bellows from a regulated {:.0} kPa supply via solenoid valves lifts a 2 kg tip payload cleanly upward past horizontal.",
            p1_kpa, miter_half_deg, lens_h_cm, reservoir_pressure_kpa
        )),
        material: mat,
        chambers: vec![c1, c2],
        pieces: vec![
            root_collar,
            prox_tube,
            dist_tube,
            root_cap,
            tip_cap,
            bottom_lens,
            prox_wall,
            dist_wall,
        ],
        seams,
        weights: vec![MountedWeight {
            id: "arm_tip_weight".into(),
            name: "2 kg Tip Payload".into(),
            piece_id: "arm_tip_cap".into(),
            x: 0.0,
            y: 0.0,
            radius_cm: 6.5,
            mass_kg: 2.0,
            enabled: true,
        }],
        sim_settings: SimSettings {
            contact_enabled: true,
            settle_before_contact: false,
            settle_steps: 90,
            floor_enabled: false,
            press_plate_enabled: false,
            press_plate_load_n: 50.0,
            mesh_resolution_cm: 2.5,
            gravity_enabled: true,
            stabilize_base: true,
            true_time_dynamics: true,
            reservoir_pressure_kpa,
            ..SimSettings::default()
        },
        snap_to_grid: false,
        grid_size_cm: 1.0,
        global_lock_seam_lengths: false,
        default_seam_allowance_cm: default_seam_allowance_cm(),
        show_seam_allowance: true,
    }
}

/// The design the app opens with. It must look healthy to a first-time user: no validation
/// issues and a safe rating over the default pressure slider range.
pub fn create_default_project() -> InflatableProject {
    create_reference_actuator_preset()
}

pub fn create_blank_project() -> InflatableProject {
    InflatableProject {
        version: 1,
        name: "Untitled Inflatable".into(),
        description: Some("Blank 2D pattern canvas — add pieces and sew edges to simulate.".into()),
        material: fabric_presets()[0].clone(),
        chambers: vec![Chamber::new(1, "Chamber 1", 20.0, CHAMBER_COLORS[0])],
        pieces: Vec::new(),
        seams: Vec::new(),
        weights: Vec::new(),
        sim_settings: SimSettings::default(),
        snap_to_grid: false,
        grid_size_cm: 1.0,
        global_lock_seam_lengths: false,
        default_seam_allowance_cm: default_seam_allowance_cm(),
        show_seam_allowance: true,
    }
}

/// Scaled-down 50 cm 2-chamber pneumatic lifting arm engineered to still lift a 2 kg tip payload.
/// Uses Ø15 cm (`radius_cm = 7.5`) tubes so Euler/Comer-Levy wrinkling resistance ($M \propto P R^3$)
/// and bellows torque match the 2.4× shorter lever arm at comfortable low pressures (~24–60 kPa)
/// with generous fabric and seam safety factors.
pub fn create_lifting_arm_50cm_with_params(
    radius_cm: f64,
    miter_half_deg: f64,
    lens_h_cm: f64,
    p1_kpa: f64,
    reservoir_pressure_kpa: f64,
) -> InflatableProject {
    let target_len_cm = 50.0_f64;
    let scale = radius_cm / 11.0_f64;
    let prox_len_cm = 15.0_f64;
    let collar_len = 7.0_f64;
    let back_hinge_deg = 160.0_f64;

    let c = 2.0 * PI * radius_cm;
    let cy = 60.0_f64;
    let back_span_rad = back_hinge_deg.to_radians();
    let half_back = back_span_rad * 0.5;
    let back_arc = radius_cm * back_span_rad;
    let pocket_arc = c - back_arc;
    let theta0 = -half_back;
    let beta = miter_half_deg.to_radians();
    let tan_b = beta.tan();
    let cos_b = beta.cos();
    let sin_b = beta.sin();

    let r_tan_b = radius_cm * tan_b;
    let y_hinge = cy + radius_cm * half_back.cos();
    let z_hinge = radius_cm * half_back.sin();
    let x_hinge_offset = radius_cm * half_back.cos() * tan_b;
    let gap_half = r_tan_b + 0.8 * scale;
    let x_hinge = prox_len_cm + gap_half;
    let dist_len_cm = (target_len_cm - (prox_len_cm + 2.0 * gap_half)).max(18.0);
    let total_len = prox_len_cm + 2.0 * gap_half + dist_len_cm;
    let prox_free_len = (prox_len_cm - collar_len).max(6.0);

    let mut root_collar = create_rectangle_piece(
        Some("arm_root_collar"),
        "Root Mounting Collar (Fixed)",
        c,
        collar_len,
        0.0,
        -collar_len - 5.0,
        Some(1),
        None,
    );
    root_collar.is_base = Some(true);
    root_collar.init3d = Some(Init3DHint::CylinderX {
        radius_cm,
        origin_cm: [0.0, cy, 0.0],
        angle_offset_rad: theta0,
        x_sign: 1,
        normal_outward: true,
        wrap_y: false,
    });

    let miter_dy = |x_u: f64| -> f64 {
        let th = theta0 + x_u / radius_cm;
        r_tan_b * th.cos()
    };
    let top_segs = 14usize;
    let bot_segs = 18usize;

    let mut prox_verts = vec![
        PatternVertex {
            id: "pt_0".into(),
            x: 0.0,
            y: 0.0,
            is_anchor: true,
        },
        PatternVertex {
            id: "pt_1".into(),
            x: c,
            y: 0.0,
            is_anchor: true,
        },
        PatternVertex {
            id: "pt_2".into(),
            x: c,
            y: prox_free_len + miter_dy(c),
            is_anchor: true,
        },
    ];
    for i in 1..bot_segs {
        let t = i as f64 / bot_segs as f64;
        let xu = c - t * pocket_arc;
        prox_verts.push(PatternVertex {
            id: format!("pt_bot_{i}"),
            x: xu,
            y: prox_free_len + miter_dy(xu),
            is_anchor: false,
        });
    }
    prox_verts.push(PatternVertex {
        id: "pt_3".into(),
        x: back_arc,
        y: prox_free_len + miter_dy(back_arc),
        is_anchor: true,
    });
    for i in 1..top_segs {
        let t = i as f64 / top_segs as f64;
        let xu = back_arc * (1.0 - t);
        prox_verts.push(PatternVertex {
            id: format!("pt_top_{i}"),
            x: xu,
            y: prox_free_len + miter_dy(xu),
            is_anchor: false,
        });
    }
    prox_verts.push(PatternVertex {
        id: "pt_4".into(),
        x: 0.0,
        y: prox_free_len + miter_dy(0.0),
        is_anchor: true,
    });

    let prox_tube = PatternPiece {
        id: "arm_prox_tube".into(),
        name: "Proximal Tube".into(),
        offset_x: 0.0,
        offset_y: 0.0,
        vertices: prox_verts,
        holes: None,
        internal_lines: Vec::new(),
        chamber_in: Some(1),
        chamber_out: None,
        parametric: ParametricMeta::Polygon,
        symmetry_link: None,
        self_symmetry: None,
        init3d: Some(Init3DHint::CylinderX {
            radius_cm,
            origin_cm: [collar_len, cy, 0.0],
            angle_offset_rad: theta0,
            x_sign: 1,
            normal_outward: true,
            wrap_y: false,
        }),
        bend_role: Some(BendRole::Lower),
        is_base: None,
        grain_angle_deg: None,
        seam_allowance_cm: None,
        side_seam_allowance_cm: std::collections::BTreeMap::new(),
        material_override: None,
        patch_link: None,
    };

    let mut dist_verts = vec![PatternVertex {
        id: "dt_0".into(),
        x: 0.0,
        y: -miter_dy(0.0),
        is_anchor: true,
    }];
    for i in 1..top_segs {
        let t = i as f64 / top_segs as f64;
        let xu = back_arc * t;
        dist_verts.push(PatternVertex {
            id: format!("dt_top_{i}"),
            x: xu,
            y: -miter_dy(xu),
            is_anchor: false,
        });
    }
    dist_verts.push(PatternVertex {
        id: "dt_1".into(),
        x: back_arc,
        y: -miter_dy(back_arc),
        is_anchor: true,
    });
    for i in 1..bot_segs {
        let t = i as f64 / bot_segs as f64;
        let xu = back_arc + t * pocket_arc;
        dist_verts.push(PatternVertex {
            id: format!("dt_bot_{i}"),
            x: xu,
            y: -miter_dy(xu),
            is_anchor: false,
        });
    }
    dist_verts.push(PatternVertex {
        id: "dt_2".into(),
        x: c,
        y: -miter_dy(c),
        is_anchor: true,
    });
    dist_verts.push(PatternVertex {
        id: "dt_3".into(),
        x: c,
        y: dist_len_cm,
        is_anchor: true,
    });
    dist_verts.push(PatternVertex {
        id: "dt_4".into(),
        x: 0.0,
        y: dist_len_cm,
        is_anchor: true,
    });

    let dist_tube = PatternPiece {
        id: "arm_dist_tube".into(),
        name: "Distal Boom Tube".into(),
        offset_x: 0.0,
        offset_y: prox_free_len + 10.0,
        vertices: dist_verts,
        holes: None,
        internal_lines: Vec::new(),
        chamber_in: Some(1),
        chamber_out: None,
        parametric: ParametricMeta::Polygon,
        symmetry_link: None,
        self_symmetry: None,
        init3d: Some(Init3DHint::CylinderX {
            radius_cm,
            origin_cm: [x_hinge + gap_half, cy, 0.0],
            angle_offset_rad: theta0,
            x_sign: 1,
            normal_outward: true,
            wrap_y: false,
        }),
        bend_role: Some(BendRole::Upper),
        is_base: None,
        grain_angle_deg: None,
        seam_allowance_cm: None,
        side_seam_allowance_cm: std::collections::BTreeMap::new(),
        material_override: None,
        patch_link: None,
    };

    let ct0 = theta0.cos();
    let st0 = theta0.sin();
    let mut root_cap = create_circle_piece(
        Some("arm_root_cap"),
        "Root Cap (Fixed Mount)",
        radius_cm,
        32,
        -radius_cm - 7.0,
        0.0,
        Some(1),
        None,
    );
    root_cap.is_base = Some(true);
    root_cap.init3d = Some(Init3DHint::Plane {
        origin_cm: [0.0, cy, 0.0],
        axis_x: [0.0, ct0, st0],
        axis_y: [0.0, st0, -ct0],
        flip_normal: false,
    });

    let mut tip_cap = create_circle_piece(
        Some("arm_tip_cap"),
        "Tip Cap (2 kg Payload)",
        radius_cm,
        32,
        c + radius_cm + 7.0,
        prox_free_len + dist_len_cm * 0.5,
        Some(1),
        None,
    );
    tip_cap.init3d = Some(Init3DHint::Plane {
        origin_cm: [total_len, cy, 0.0],
        axis_x: [0.0, ct0, st0],
        axis_y: [0.0, -st0, ct0],
        flip_normal: false,
    });

    let lens_chord = (pocket_arc * 0.92).max(8.0);
    let mut bottom_lens = create_lens_piece(
        Some("arm_bottom_lens"),
        "Bottom Lifting Bellows Lens (C2)",
        lens_chord,
        lens_h_cm,
        22,
        c + 18.0,
        -8.0,
        Some(2),
        None,
    );
    bottom_lens.init3d = Some(Init3DHint::LensCurved {
        origin_cm: [x_hinge, cy, 0.0],
        radius_cm,
        center_angle_rad: PI,
        angular_span_rad: 2.0 * PI - back_span_rad,
        radial_offset_cm: 1.8 * scale,
        axis_x: true,
        rot_euler_deg: [0.0, 0.0, 0.0],
    });

    let make_miter_segment_wall = |id: &str, name: &str, ox: f64, oy: f64| -> PatternPiece {
        let segs = 20usize;
        let mut verts = Vec::with_capacity(segs + 2);
        verts.push(PatternVertex {
            id: format!("{id}_c0"),
            x: -z_hinge,
            y: 0.0,
            is_anchor: true,
        });
        verts.push(PatternVertex {
            id: format!("{id}_c1"),
            x: z_hinge,
            y: 0.0,
            is_anchor: true,
        });
        for i in 1..segs {
            let t = i as f64 / segs as f64;
            let th = half_back + t * (2.0 * PI - back_span_rad);
            let x2 = radius_cm * th.sin();
            let y2 = radius_cm * (half_back.cos() - th.cos()) / cos_b;
            verts.push(PatternVertex {
                id: format!("{id}_a{i}"),
                x: x2,
                y: y2,
                is_anchor: false,
            });
        }
        PatternPiece {
            id: id.into(),
            name: name.into(),
            offset_x: ox,
            offset_y: oy,
            vertices: verts,
            holes: None,
            internal_lines: Vec::new(),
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
        }
    };
    let mut prox_wall = make_miter_segment_wall(
        "arm_prox_wall",
        "Proximal Pocket Wall (C2/C1)",
        c + 18.0,
        16.0,
    );
    prox_wall.init3d = Some(Init3DHint::Plane {
        origin_cm: [prox_len_cm + x_hinge_offset + 0.4 * scale, y_hinge, 0.0],
        axis_x: [0.0, 0.0, -1.0],
        axis_y: [-sin_b, -cos_b, 0.0],
        flip_normal: false,
    });

    let mut dist_wall = make_miter_segment_wall(
        "arm_dist_wall",
        "Distal Pocket Wall (C2/C1)",
        c + 18.0,
        34.0,
    );
    dist_wall.symmetry_link = Some(SymmetryLink {
        target_piece_id: "arm_prox_wall".into(),
        mode: SymmetryMode::Equal,
    });
    dist_wall.init3d = Some(Init3DHint::Plane {
        origin_cm: [
            x_hinge + gap_half - x_hinge_offset - 0.4 * scale,
            y_hinge,
            0.0,
        ],
        axis_x: [0.0, 0.0, 1.0],
        axis_y: [sin_b, -cos_b, 0.0],
        flip_normal: false,
    });

    // Reuse exact same 10-seam topology as the 120 cm lifting arm
    let seams =
        create_lifting_arm_120cm_with_params(miter_half_deg, 28.0, p1_kpa, reservoir_pressure_kpa)
            .seams;

    let mut c1 = Chamber::new(
        1,
        "Chamber 1 (Main Arm - Bends Down)",
        p1_kpa,
        CHAMBER_COLORS[0],
    );
    c1.sealed = true;
    c1.valve_orifice_mm = 4.0;
    c1.hose_inner_diam_mm = 8.0;
    c1.hose_length_m = 1.0;

    let mut c2 = Chamber::new(
        2,
        "Chamber 2 (Bottom Bellows - Bends Up)",
        0.0,
        CHAMBER_COLORS[1],
    );
    c2.sealed = true;
    c2.valve_orifice_mm = 4.5;
    c2.hose_inner_diam_mm = 8.0;
    c2.hose_length_m = 1.0;

    let mat = fabric_presets()
        .into_iter()
        .find(|m| m.id == "tpu-nylon-210d")
        .unwrap_or_else(|| fabric_presets()[0].clone());

    InflatableProject {
        version: 1,
        name: format!(
            "50cm 2-Chamber Lifting Arm (Ø{:.0}cm, ±{:.0}° / {:.0}cm)",
            radius_cm * 2.0,
            miter_half_deg,
            lens_h_cm
        ),
        description: Some(format!(
            "50 cm scaled-down 2-chamber pneumatic lifting arm (Ø{:.0} cm, 2 kg tip payload, free-hanging true-time dynamics): Chamber 1 ({:.0} kPa sealed) naturally bends down via a ±{:.0}° mitered hinge; inflating the {:.0} cm Chamber 2 bottom bellows from a regulated {:.0} kPa supply lifts the 2 kg tip payload cleanly upward past horizontal.",
            radius_cm * 2.0,
            p1_kpa,
            miter_half_deg,
            lens_h_cm,
            reservoir_pressure_kpa
        )),
        material: mat,
        chambers: vec![c1, c2],
        pieces: vec![
            root_collar,
            prox_tube,
            dist_tube,
            root_cap,
            tip_cap,
            bottom_lens,
            prox_wall,
            dist_wall,
        ],
        seams,
        weights: vec![MountedWeight {
            id: "arm_tip_weight".into(),
            name: "2 kg Tip Payload".into(),
            piece_id: "arm_tip_cap".into(),
            x: 0.0,
            y: 0.0,
            radius_cm: (6.5 * scale).min(radius_cm * 0.65),
            mass_kg: 2.0,
            enabled: true,
        }],
        sim_settings: SimSettings {
            contact_enabled: true,
            settle_before_contact: false,
            settle_steps: 90,
            floor_enabled: false,
            press_plate_enabled: false,
            press_plate_load_n: 50.0,
            mesh_resolution_cm: 1.6,
            gravity_enabled: true,
            stabilize_base: true,
            true_time_dynamics: true,
            reservoir_pressure_kpa,
            ..SimSettings::default()
        },
        snap_to_grid: false,
        grid_size_cm: 1.0,
        global_lock_seam_lengths: false,
        default_seam_allowance_cm: default_seam_allowance_cm(),
        show_seam_allowance: true,
    }
}
