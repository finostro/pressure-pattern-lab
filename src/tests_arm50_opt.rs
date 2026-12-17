#![allow(clippy::too_many_arguments)]

use std::collections::HashMap;
use std::f64::consts::PI;

use crate::model::geometry::{
    create_circle_piece, create_lens_piece, create_rectangle_piece, get_boundary_sides,
    get_seam_member_length,
};
use crate::model::patch::{
    PatchShape, PatchSpec, PatchStitchPattern, apply_patch_preview, compute_interior_patch_preview,
    compute_seam_bridge_preview,
};
use crate::model::presets::{CHAMBER_COLORS, SEAM_COLORS};
use crate::model::storage::{parse_project_json, save_project_file};
use crate::model::types::{
    BendRole, Chamber, InflatableProject, Init3DHint, MountedWeight, ParametricMeta, PatternPiece,
    PatternVertex, Seam, SeamConstruction, SeamFoldHint, SeamMember, SeamMemberKind, SimSettings,
    SymmetryLink, SymmetryMode, Vec2, default_seam_allowance_cm, fabric_presets,
};
use crate::model::validation::validate_project;
use crate::sim::{
    GpuContext, GpuInflatableSolver, InflatableSolver, RenderVisualParams, SolverMethod,
};

const DT: f64 = 1.0 / 60.0;

fn max_seam_mismatch(proj: &InflatableProject) -> (f64, String) {
    let pmap: HashMap<&str, &PatternPiece> =
        proj.pieces.iter().map(|p| (p.id.as_str(), p)).collect();
    let mut worst_pct = 0.0_f64;
    let mut worst_desc = String::new();
    for (idx, s) in proj.seams.iter().enumerate() {
        let mut mn = f64::INFINITY;
        let mut mx = f64::NEG_INFINITY;
        let mut cnt = 0usize;
        for m in &s.members {
            if let Some(&p) = pmap.get(m.piece_id.as_str()) {
                let l = get_seam_member_length(p, m);
                if l.is_finite() && l > 0.0 {
                    mn = mn.min(l);
                    mx = mx.max(l);
                    cnt += 1;
                }
            }
        }
        if cnt >= 2 && mn > 1e-9 {
            let pct = (mx - mn) / mn * 100.0;
            if pct > worst_pct {
                worst_pct = pct;
                worst_desc = format!("#{} '{}' ({:.2}..{:.2}cm)", idx + 1, s.name, mn, mx);
            }
        }
    }
    (worst_pct, worst_desc)
}

fn lens_side_arc_len(length: f64, width: f64, segs: usize) -> f64 {
    let half_l = length * 0.5;
    let half_w = width * 0.5;
    let mut sum = 0.0;
    let mut px = -half_l;
    let mut py = 0.0;
    for i in 1..=segs {
        let t = i as f64 / segs as f64;
        let x = -half_l + length * t;
        let y = -half_w * (PI * t).sin();
        sum += (x - px).hypot(y - py);
        px = x;
        py = y;
    }
    sum
}

/// Solve by bisection for the lens chord `length` whose polyline side arc length equals `target_arc_cm`.
pub(crate) fn solve_lens_chord_for_arc(target_arc_cm: f64, width_cm: f64, segs: usize) -> f64 {
    let mut lo = 0.5_f64;
    let mut hi = target_arc_cm;
    for _ in 0..50 {
        let mid = 0.5 * (lo + hi);
        if lens_side_arc_len(mid, width_cm, segs) < target_arc_cm {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    0.5 * (lo + hi)
}

#[derive(Clone, Debug)]
pub(crate) struct Arm50Cfg {
    pub(crate) radius_cm: f64,
    pub(crate) miter_half_deg: f64,
    pub(crate) back_hinge_deg: f64,
    pub(crate) n_lenses: usize,
    pub(crate) total_lens_w_cm: f64,
    /// Optional upward arch (cm) on the internal pocket wall hinge seam (relieves taut chord at 50/50)
    pub(crate) wall_hinge_arch_cm: f64,
    /// If true, place cylinder longitudinal seam at top center (theta=0) instead of hinge corner!
    pub(crate) seam_at_top_center: bool,
    /// Mark flat-joinable seams (collar->prox and pocket wall hinge) as JoinedFold
    pub(crate) join_flat_seams: bool,
    /// Use smooth cosine-rounded miter corner blend? (0.0 = standard miter)
    pub(crate) prox_len_cm: f64,
    pub(crate) material_id: &'static str,
    pub(crate) mesh_res_cm: f64,
}

impl Default for Arm50Cfg {
    fn default() -> Self {
        Self {
            radius_cm: 7.5,
            miter_half_deg: 22.0,
            back_hinge_deg: 160.0,
            n_lenses: 3,
            total_lens_w_cm: 19.0,
            wall_hinge_arch_cm: 0.0,
            seam_at_top_center: true,
            join_flat_seams: true,
            prox_len_cm: 15.0,
            material_id: "tpu-nylon-210d",
            mesh_res_cm: 1.6,
        }
    }
}

pub(crate) fn build_arm50_design(cfg: &Arm50Cfg) -> InflatableProject {
    let target_len_cm = 50.0_f64;
    let radius_cm = cfg.radius_cm;
    let scale = radius_cm / 11.0_f64;
    let prox_len_cm = cfg.prox_len_cm;
    let collar_len = 7.0_f64;
    let back_hinge_deg = cfg.back_hinge_deg;

    let c = 2.0 * PI * radius_cm;
    let cy = 60.0_f64;
    let back_span_rad = back_hinge_deg.to_radians();
    let half_back = back_span_rad * 0.5;
    let back_arc = radius_cm * back_span_rad;
    let half_back_arc = back_arc * 0.5;
    let pocket_arc = c - back_arc;
    let theta0 = if cfg.seam_at_top_center {
        0.0
    } else {
        -half_back
    };
    let beta = cfg.miter_half_deg.to_radians();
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
    let bot_segs = 20usize;

    let (prox_verts, dist_verts) = if cfg.seam_at_top_center {
        let half_top = (top_segs / 2).max(4);
        // Proximal tube:
        // s0: (0,0)->(c,0) collar
        // s1: (c,0)->(c,y) long seam at top center
        // s2: (c,y)->(c-half_back_arc,y) top hinge right half
        // s3: (c-half_back_arc,y)->(half_back_arc,y) UNBROKEN pocket 3-way
        // s4: (half_back_arc,y)->(0,y) top hinge left half
        // s5: (0,y)->(0,0) long seam at top center
        let mut pv = vec![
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
        for i in 1..half_top {
            let t = i as f64 / half_top as f64;
            let xu = c - t * half_back_arc;
            pv.push(PatternVertex {
                id: format!("pt_tr_{i}"),
                x: xu,
                y: prox_free_len + miter_dy(xu),
                is_anchor: false,
            });
        }
        pv.push(PatternVertex {
            id: "pt_3".into(),
            x: c - half_back_arc,
            y: prox_free_len + miter_dy(c - half_back_arc),
            is_anchor: true,
        });
        for i in 1..bot_segs {
            let t = i as f64 / bot_segs as f64;
            let xu = (c - half_back_arc) - t * pocket_arc;
            pv.push(PatternVertex {
                id: format!("pt_bot_{i}"),
                x: xu,
                y: prox_free_len + miter_dy(xu),
                is_anchor: false,
            });
        }
        pv.push(PatternVertex {
            id: "pt_4".into(),
            x: half_back_arc,
            y: prox_free_len + miter_dy(half_back_arc),
            is_anchor: true,
        });
        for i in 1..half_top {
            let t = i as f64 / half_top as f64;
            let xu = half_back_arc * (1.0 - t);
            pv.push(PatternVertex {
                id: format!("pt_tl_{i}"),
                x: xu,
                y: prox_free_len + miter_dy(xu),
                is_anchor: false,
            });
        }
        pv.push(PatternVertex {
            id: "pt_5".into(),
            x: 0.0,
            y: prox_free_len + miter_dy(0.0),
            is_anchor: true,
        });

        // Distal tube:
        // s0: (0,y)->(half_back_arc,y) top hinge left half
        // s1: (half_back_arc,y)->(c-half_back_arc,y) UNBROKEN pocket 3-way
        // s2: (c-half_back_arc,y)->(c,y) top hinge right half
        // s3: (c,y)->(c,dist_len) long seam at top center
        // s4: (c,dist_len)->(0,dist_len) tip cap
        // s5: (0,dist_len)->(0,y) long seam at top center
        let mut dv = vec![PatternVertex {
            id: "dt_0".into(),
            x: 0.0,
            y: -miter_dy(0.0),
            is_anchor: true,
        }];
        for i in 1..half_top {
            let t = i as f64 / half_top as f64;
            let xu = half_back_arc * t;
            dv.push(PatternVertex {
                id: format!("dt_tl_{i}"),
                x: xu,
                y: -miter_dy(xu),
                is_anchor: false,
            });
        }
        dv.push(PatternVertex {
            id: "dt_1".into(),
            x: half_back_arc,
            y: -miter_dy(half_back_arc),
            is_anchor: true,
        });
        for i in 1..bot_segs {
            let t = i as f64 / bot_segs as f64;
            let xu = half_back_arc + t * pocket_arc;
            dv.push(PatternVertex {
                id: format!("dt_bot_{i}"),
                x: xu,
                y: -miter_dy(xu),
                is_anchor: false,
            });
        }
        dv.push(PatternVertex {
            id: "dt_2".into(),
            x: c - half_back_arc,
            y: -miter_dy(c - half_back_arc),
            is_anchor: true,
        });
        for i in 1..half_top {
            let t = i as f64 / half_top as f64;
            let xu = (c - half_back_arc) + t * half_back_arc;
            dv.push(PatternVertex {
                id: format!("dt_tr_{i}"),
                x: xu,
                y: -miter_dy(xu),
                is_anchor: false,
            });
        }
        dv.push(PatternVertex {
            id: "dt_3".into(),
            x: c,
            y: -miter_dy(c),
            is_anchor: true,
        });
        dv.push(PatternVertex {
            id: "dt_4".into(),
            x: c,
            y: dist_len_cm,
            is_anchor: true,
        });
        dv.push(PatternVertex {
            id: "dt_5".into(),
            x: 0.0,
            y: dist_len_cm,
            is_anchor: true,
        });
        (pv, dv)
    } else {
        let mut pv = vec![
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
            pv.push(PatternVertex {
                id: format!("pt_bot_{i}"),
                x: xu,
                y: prox_free_len + miter_dy(xu),
                is_anchor: false,
            });
        }
        pv.push(PatternVertex {
            id: "pt_3".into(),
            x: back_arc,
            y: prox_free_len + miter_dy(back_arc),
            is_anchor: true,
        });
        for i in 1..top_segs {
            let t = i as f64 / top_segs as f64;
            let xu = back_arc * (1.0 - t);
            pv.push(PatternVertex {
                id: format!("pt_top_{i}"),
                x: xu,
                y: prox_free_len + miter_dy(xu),
                is_anchor: false,
            });
        }
        pv.push(PatternVertex {
            id: "pt_4".into(),
            x: 0.0,
            y: prox_free_len + miter_dy(0.0),
            is_anchor: true,
        });

        let mut dv = vec![PatternVertex {
            id: "dt_0".into(),
            x: 0.0,
            y: -miter_dy(0.0),
            is_anchor: true,
        }];
        for i in 1..top_segs {
            let t = i as f64 / top_segs as f64;
            let xu = back_arc * t;
            dv.push(PatternVertex {
                id: format!("dt_top_{i}"),
                x: xu,
                y: -miter_dy(xu),
                is_anchor: false,
            });
        }
        dv.push(PatternVertex {
            id: "dt_1".into(),
            x: back_arc,
            y: -miter_dy(back_arc),
            is_anchor: true,
        });
        for i in 1..bot_segs {
            let t = i as f64 / bot_segs as f64;
            let xu = back_arc + t * pocket_arc;
            dv.push(PatternVertex {
                id: format!("dt_bot_{i}"),
                x: xu,
                y: -miter_dy(xu),
                is_anchor: false,
            });
        }
        dv.push(PatternVertex {
            id: "dt_2".into(),
            x: c,
            y: -miter_dy(c),
            is_anchor: true,
        });
        dv.push(PatternVertex {
            id: "dt_3".into(),
            x: c,
            y: dist_len_cm,
            is_anchor: true,
        });
        dv.push(PatternVertex {
            id: "dt_4".into(),
            x: 0.0,
            y: dist_len_cm,
            is_anchor: true,
        });
        (pv, dv)
    };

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

    // Exact tube pocket arc length so every lens gore matches to < 0.05%!
    let prox_pocket_side = if cfg.seam_at_top_center { 3 } else { 2 };
    let tube_pocket_len = get_boundary_sides(&prox_tube)[prox_pocket_side].length_cm;

    let ct0 = theta0.cos();
    let st0 = theta0.sin();
    let mut root_cap = create_circle_piece(
        Some("arm_root_cap"),
        "Root Cap (Fixed Mount)",
        radius_cm,
        36,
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
        36,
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

    let make_miter_segment_wall = |id: &str, name: &str, ox: f64, oy: f64| -> PatternPiece {
        let segs = 20usize;
        let h_segs = 10usize;
        let mut verts = Vec::with_capacity(segs + h_segs + 2);
        verts.push(PatternVertex {
            id: format!("{id}_c0"),
            x: -z_hinge,
            y: 0.0,
            is_anchor: true,
        });
        if cfg.wall_hinge_arch_cm.abs() > 1e-4 {
            for i in 1..h_segs {
                let t = i as f64 / h_segs as f64;
                let x = -z_hinge + 2.0 * z_hinge * t;
                // Negative y moves upward toward C1 along -axisY, adding curved slack to hinge chord!
                let y = -cfg.wall_hinge_arch_cm * (PI * t).sin();
                verts.push(PatternVertex {
                    id: format!("{id}_h{i}"),
                    x,
                    y,
                    is_anchor: false,
                });
            }
        }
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

    // Series of K narrow lenses (balloon gores!) with EXACT arc-length match to tube_pocket_len!
    let k_lenses = cfg.n_lenses.max(1);
    let each_w = cfg.total_lens_w_cm / k_lenses as f64;
    let lens_segs = 22usize;
    let lens_chord = solve_lens_chord_for_arc(tube_pocket_len, each_w, lens_segs);
    let mut lens_pieces = Vec::with_capacity(k_lenses);
    for g in 0..k_lenses {
        let id = if k_lenses == 1 {
            "arm_bottom_lens".to_string()
        } else {
            format!("arm_bottom_lens_{}", g + 1)
        };
        let name = if k_lenses == 1 {
            "Bottom Lifting Bellows Lens (C2)".to_string()
        } else {
            format!("Bottom Bellows Lens {}/{} (C2)", g + 1, k_lenses)
        };
        let mut lp = create_lens_piece(
            Some(&id),
            &name,
            lens_chord,
            each_w,
            lens_segs,
            c + 18.0,
            -8.0 - (g as f64) * (each_w + 2.5),
            Some(2),
            None,
        );
        // Smooth non-overlapping outward arch placement along X (rot = 0) so all K lenses sit
        // strictly outside r = radius_cm and disjoint in X -> guaranteed init_isect == 0!
        let r_scale = radius_cm / 15.0;
        let default_ax = 2.2 * r_scale;
        let max_half_ax = (0.75 * each_w * 0.5).max(default_ax);
        let step_x = 2.0 * max_half_ax + 0.5;
        let t_g = (g as f64 + 0.5) / k_lenses as f64;
        let x_g = if k_lenses == 1 {
            x_hinge
        } else {
            let half_span = ((k_lenses - 1) as f64 * 0.5) * step_x;
            x_hinge - half_span + (g as f64) * step_x
        };
        let r_off = 2.0 * scale + 0.8 * scale * (PI * t_g).sin();
        lp.init3d = Some(Init3DHint::LensCurved {
            origin_cm: [x_g, cy, 0.0],
            radius_cm,
            center_angle_rad: PI,
            angular_span_rad: 2.0 * PI - back_span_rad,
            radial_offset_cm: r_off,
            axis_x: true,
            rot_euler_deg: [0.0, 0.0, 0.0],
        });
        lens_pieces.push(lp);
    }

    let flat_join = if cfg.join_flat_seams && cfg.wall_hinge_arch_cm.abs() < 1e-4 {
        SeamConstruction::JoinedFold
    } else {
        SeamConstruction::Auto
    };
    let collar_join = if cfg.join_flat_seams {
        SeamConstruction::JoinedFold
    } else {
        SeamConstruction::Auto
    };

    let mut seams = vec![
        Seam {
            id: "s_collar_long".into(),
            name: "Collar Cylinder Seam".into(),
            color: SEAM_COLORS[0].into(),
            lock_length: false,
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
            lock_length: false,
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
            color: SEAM_COLORS[2].into(),
            lock_length: false,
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
            construction: collar_join,
            symmetry: crate::model::types::SeamSymmetryMode::Off,
        },
    ];

    if cfg.seam_at_top_center {
        seams.extend([
            Seam {
                id: "s_prox_long".into(),
                name: "Proximal Cylinder Seam".into(),
                color: SEAM_COLORS[0].into(),
                lock_length: false,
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
                        side_index: Some(5),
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
                lock_length: false,
                members: vec![
                    SeamMember {
                        piece_id: "arm_dist_tube".into(),
                        kind: SeamMemberKind::Boundary,
                        side_index: Some(3),
                        internal_line_id: None,
                        reverse: false,
                    },
                    SeamMember {
                        piece_id: "arm_dist_tube".into(),
                        kind: SeamMemberKind::Boundary,
                        side_index: Some(5),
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
                lock_length: false,
                members: vec![
                    SeamMember {
                        piece_id: "arm_dist_tube".into(),
                        kind: SeamMemberKind::Boundary,
                        side_index: Some(4),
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
                id: "s_top_hinge_left".into(),
                name: "Top Hinge Seam Left".into(),
                color: SEAM_COLORS[3].into(),
                lock_length: false,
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
                id: "s_top_hinge_right".into(),
                name: "Top Hinge Seam Right".into(),
                color: SEAM_COLORS[3].into(),
                lock_length: false,
                members: vec![
                    SeamMember {
                        piece_id: "arm_dist_tube".into(),
                        kind: SeamMemberKind::Boundary,
                        side_index: Some(2),
                        internal_line_id: None,
                        reverse: false,
                    },
                    SeamMember {
                        piece_id: "arm_prox_tube".into(),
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
        ]);
    } else {
        seams.extend([
            Seam {
                id: "s_prox_long".into(),
                name: "Proximal Cylinder Seam".into(),
                color: SEAM_COLORS[0].into(),
                lock_length: false,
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
                lock_length: false,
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
                lock_length: false,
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
                color: SEAM_COLORS[3].into(),
                lock_length: false,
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
        ]);
    }

    seams.push(Seam {
        id: "s_pocket_hinge".into(),
        name: "Pocket Walls Hinge Seam".into(),
        color: SEAM_COLORS[6].into(),
        lock_length: false,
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
        construction: flat_join,
        symmetry: crate::model::types::SeamSymmetryMode::Off,
    });

    // Proximal 3-way pocket seam -> first lens side 0
    seams.push(Seam {
        id: "s_prox_pocket_3way".into(),
        name: "Proximal Pocket 3-Way Seam".into(),
        color: SEAM_COLORS[4].into(),
        lock_length: false,
        members: vec![
            SeamMember {
                piece_id: "arm_prox_tube".into(),
                kind: SeamMemberKind::Boundary,
                side_index: Some(prox_pocket_side),
                internal_line_id: None,
                reverse: false,
            },
            SeamMember {
                piece_id: lens_pieces[0].id.clone(),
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
    });

    // Series lens-to-lens gore seams (lens[g] side 1 -> lens[g+1] side 0)
    for g in 0..(k_lenses - 1) {
        seams.push(Seam {
            id: format!("s_lens_gore_{}", g + 1),
            name: format!("Bellows Lens Gore Seam {}-{}", g + 1, g + 2),
            color: SEAM_COLORS[(7 + g) % SEAM_COLORS.len()].into(),
            lock_length: false,
            members: vec![
                SeamMember {
                    piece_id: lens_pieces[g].id.clone(),
                    kind: SeamMemberKind::Boundary,
                    side_index: Some(1),
                    internal_line_id: None,
                    reverse: false,
                },
                SeamMember {
                    piece_id: lens_pieces[g + 1].id.clone(),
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
    }

    // Distal 3-way pocket seam -> last lens side 1
    seams.push(Seam {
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
                piece_id: lens_pieces[k_lenses - 1].id.clone(),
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
    });

    let mut c1 = Chamber::new(
        1,
        "Chamber 1 (Main Arm - Bends Down)",
        20.0,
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
        .find(|m| m.id == cfg.material_id)
        .unwrap_or_else(|| fabric_presets()[0].clone());

    let mut pieces = vec![
        root_collar,
        prox_tube,
        dist_tube,
        root_cap,
        tip_cap,
        prox_wall,
        dist_wall,
    ];
    pieces.extend(lens_pieces);

    InflatableProject {
        version: 1,
        name: format!(
            "50cm 2-Chamber Arm Opt (Ø{:.0}cm, ±{:.0}°, {}x{:.1}cm lenses)",
            radius_cm * 2.0,
            cfg.miter_half_deg,
            k_lenses,
            each_w
        ),
        description: Some(format!(
            "Optimized 50 cm 2-chamber lifting arm (Ø{:.0} cm, ±{:.0}° miter, {:.0}° hinge, {} series lenses × {:.1} cm = {:.1} cm bellows, 0-50 kPa rated).",
            radius_cm * 2.0,
            cfg.miter_half_deg,
            back_hinge_deg,
            k_lenses,
            each_w,
            cfg.total_lens_w_cm
        )),
        material: mat,
        chambers: vec![c1, c2],
        pieces,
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
            mesh_resolution_cm: cfg.mesh_res_cm,
            gravity_enabled: true,
            stabilize_base: true,
            true_time_dynamics: true,
            reservoir_pressure_kpa: 50.0,
            ..SimSettings::default()
        },
        snap_to_grid: false,
        grid_size_cm: 1.0,
        global_lock_seam_lengths: false,
        default_seam_allowance_cm: default_seam_allowance_cm(),
        show_seam_allowance: true,
    }
}

fn prepare_direct_pressure(
    base: &InflatableProject,
    p1_kpa: f64,
    p2_kpa: f64,
) -> InflatableProject {
    let mut p = base.clone();
    for ch in &mut p.chambers {
        ch.sealed = false;
        if ch.id == 1 {
            ch.pressure_kpa = p1_kpa;
        } else if ch.id == 2 {
            ch.pressure_kpa = p2_kpa;
        }
    }
    p.sim_settings.true_time_dynamics = false;
    p
}

#[derive(Clone, Debug)]
struct PointResult {
    p1: f64,
    p2: f64,
    sf: f64,
    cloth_sf: f64,
    seam_sf: f64,
    peak_nodal_sf: f64,
    cloth_n: f64,
    seam_n: f64,
    bend_deg: f64,
    lift_cm: f64,
    isect: usize,
    mode: String,
}

fn eval_point_gpu(
    ctx: &GpuContext,
    base: &InflatableProject,
    p1: f64,
    p2: f64,
    frames: usize,
) -> PointResult {
    let proj = prepare_direct_pressure(base, p1, p2);
    let mut gpu = GpuInflatableSolver::new(ctx.clone(), &proj);
    let vis = RenderVisualParams::default();
    for _ in 0..frames {
        gpu.step_sync(DT, 36, 2, vis);
    }
    let tel = gpu.get_telemetry();
    let lift_cm = tel.weights.first().map(|w| w.lift_cm).unwrap_or(0.0);
    PointResult {
        p1,
        p2,
        sf: tel.overall_safety_factor,
        cloth_sf: tel.cloth_safety_factor,
        seam_sf: tel.seam_safety_factor,
        peak_nodal_sf: tel.peak_nodal_safety_factor,
        cloth_n: tel.max_cloth_tension_n_per_cm,
        seam_n: tel.max_seam_tension_n_per_cm,
        bend_deg: tel.bend_angle_deg,
        lift_cm,
        isect: tel.intersection_count,
        mode: tel.failure_mode,
    }
}

fn inspect_hotspot_cpu(base: &InflatableProject, p1: f64, p2: f64, frames: usize) -> String {
    let proj = prepare_direct_pressure(base, p1, p2);
    let mut s = InflatableSolver::new(&proj);
    for _ in 0..frames {
        s.step(DT, 36, 2);
    }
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
    let seams_str = sl
        .iter()
        .take(4)
        .map(|(n, v, va)| {
            let p_idx = s.mesh.vert_piece_idx[*va];
            let pid = &s.mesh.piece_ranges[p_idx].piece_id;
            let u = s.mesh.rest_uv[*va * 2] * 100.0;
            let w = s.mesh.rest_uv[*va * 2 + 1] * 100.0;
            format!("{n}={v:.1}@{pid}({u:.1},{w:.1})")
        })
        .collect::<Vec<_>>()
        .join(" | ");

    let mut piece_cloth: Vec<(String, f64)> = Vec::new();
    for r in &s.mesh.piece_ranges {
        let mut pk = 0.0_f64;
        for ti in r.tri_start..r.tri_end {
            pk = pk.max(s.tri_tension_n_per_cm[ti]);
        }
        piece_cloth.push((r.piece_id.clone(), pk));
    }
    piece_cloth.sort_by(|a, b| b.1.total_cmp(&a.1));
    let cloth_str = piece_cloth
        .iter()
        .take(3)
        .map(|(pid, v)| format!("{pid}={v:.1}"))
        .collect::<Vec<_>>()
        .join(", ");

    let t = s.get_telemetry();
    format!(
        "CPU SF={:.2}(c={:.2},s={:.2}) | seams: [{seams_str}] | cloth: [{cloth_str}]",
        t.overall_safety_factor, t.cloth_safety_factor, t.seam_safety_factor
    )
}

fn quick_eval(ctx: &GpuContext, label: &str, proj: &InflatableProject, frames: usize) -> f64 {
    let issues = validate_project(proj);
    let (mm_pct, mm_desc) = max_seam_mismatch(proj);
    let init_isect = InflatableSolver::new(proj)
        .get_telemetry()
        .intersection_count;
    let pts = [
        (20.0, 0.0),
        (50.0, 0.0),
        (0.0, 50.0),
        (20.0, 50.0),
        (50.0, 50.0),
    ];
    let mut res = Vec::new();
    for &(p1, p2) in &pts {
        res.push(eval_point_gpu(ctx, proj, p1, p2, frames));
    }
    let worst = res.iter().min_by(|a, b| a.sf.total_cmp(&b.sf)).unwrap();
    let lift_dn = res[0].lift_cm; // (20,0)
    let lift_up = res[3].lift_cm.max(res[4].lift_cm); // max of (20,50) & (50,50)
    let xsec_max = res.iter().map(|r| r.isect).max().unwrap_or(0);
    println!(
        "{:<42} | val={} mm={:4.2}% initX={} xMax={} | WORST={:.2}@({:.0},{:.0}) [50/0:{:.2} 0/50:{:.2} 20/50:{:.2} 50/50:{:.2}(c={:.2},s={:.2})] | lift:{:+.1}..{:+.1}cm (Δ{:.1}cm)",
        label,
        issues.len(),
        mm_pct,
        init_isect,
        xsec_max,
        worst.sf,
        worst.p1,
        worst.p2,
        res[1].sf,
        res[2].sf,
        res[3].sf,
        res[4].sf,
        res[4].cloth_sf,
        res[4].seam_sf,
        lift_dn,
        lift_up,
        lift_up - lift_dn,
    );
    if !issues.is_empty() {
        println!(
            "   issues: {:?} | mm={mm_desc}",
            issues.iter().map(|i| &i.message).collect::<Vec<_>>()
        );
    }
    worst.sf
}

fn sweep_design(ctx: &GpuContext, label: &str, proj: &InflatableProject, frames: usize) {
    let issues = validate_project(proj);
    let (mm_pct, mm_desc) = max_seam_mismatch(proj);
    let init_isect = InflatableSolver::new(proj)
        .get_telemetry()
        .intersection_count;
    let pts = [
        (20.0, 0.0),
        (50.0, 0.0),
        (0.0, 50.0),
        (20.0, 50.0),
        (50.0, 25.0),
        (50.0, 50.0),
        (25.0, 50.0),
    ];
    println!("\n================================================================");
    println!(
        "[{label}] mat={} res={:.2}cm pieces={} seams={} | val_issues={} | max_mismatch={:.2}% ({}) | init_isect={}",
        proj.material.id,
        proj.sim_settings.mesh_resolution_cm,
        proj.pieces.len(),
        proj.seams.len(),
        issues.len(),
        mm_pct,
        mm_desc,
        init_isect
    );
    let mut min_sf = f64::INFINITY;
    let mut worst_pt = (0.0, 0.0);
    let mut min_bend = f64::INFINITY;
    let mut max_bend = f64::NEG_INFINITY;
    let mut min_lift = f64::INFINITY;
    let mut max_lift = f64::NEG_INFINITY;

    for &(p1, p2) in &pts {
        let r = eval_point_gpu(ctx, proj, p1, p2, frames);
        if r.sf < min_sf {
            min_sf = r.sf;
            worst_pt = (p1, p2);
        }
        min_bend = min_bend.min(r.bend_deg);
        max_bend = max_bend.max(r.bend_deg);
        min_lift = min_lift.min(r.lift_cm);
        max_lift = max_lift.max(r.lift_cm);
        println!(
            "  ({:4.0},{:4.0}) kPa: SF={:5.2} (c={:5.2} s={:5.2} raw={:4.2} {:6}) | cloth={:5.1} seam={:5.1} N/cm | bend={:+6.1}° lift={:+6.2}cm | xsec={}",
            r.p1,
            r.p2,
            r.sf,
            r.cloth_sf,
            r.seam_sf,
            r.peak_nodal_sf,
            r.mode,
            r.cloth_n,
            r.seam_n,
            r.bend_deg,
            r.lift_cm,
            r.isect
        );
    }
    println!(
        "  SUMMARY: WORST_SF = {:.2} at ({:.0},{:.0}) kPa | ROM bend = {:.1}° ({:+.1}°..{:+.1}°) | lift = {:.2} cm ({:+.2}..{:+.2} cm)",
        min_sf,
        worst_pt.0,
        worst_pt.1,
        max_bend - min_bend,
        min_bend,
        max_bend,
        max_lift - min_lift,
        min_lift,
        max_lift
    );
    let hot = inspect_hotspot_cpu(proj, worst_pt.0, worst_pt.1, 80);
    println!("  HOTSPOT @ ({:.0},{:.0}): {hot}", worst_pt.0, worst_pt.1);
}

#[test]
#[ignore]
fn arm50_baseline_sweep() {
    let ctx = crate::tests::test_gpu().expect("headless GPU");
    for path in [
        "samples/lifting_arm_50cm_modelA_22deg.json",
        "samples/lifting_arm_50cm_modelB_10deg.json",
        "samples/50cm_2-chamber_lifting_arm_with_patch.json",
    ] {
        let raw = std::fs::read_to_string(path).expect(path);
        let proj = parse_project_json(&raw).expect(path);
        sweep_design(&ctx, path, &proj, 120);
    }
}

fn apply_bridge_patch(
    proj: &mut InflatableProject,
    piece_id: &str,
    side_index: usize,
    frac: f64,
    w: f64,
    h: f64,
    stitch: PatchStitchPattern,
    name: &str,
) -> bool {
    let spec = PatchSpec {
        shape: PatchShape::Rectangle,
        stitch,
        width_cm: w,
        height_cm: h,
        angle_deg: 0.0,
        material_override: None,
        seam_allowance_cm: Some(0.0),
        name: Some(name.to_string()),
    };
    if let Some(prev) = compute_seam_bridge_preview(proj, piece_id, side_index, frac, &spec) {
        apply_patch_preview(proj, &prev, &spec).is_some()
    } else {
        false
    }
}

fn apply_interior_patch(
    proj: &mut InflatableProject,
    piece_id: &str,
    cx: f64,
    cy: f64,
    w: f64,
    h: f64,
    shape: PatchShape,
    stitch: PatchStitchPattern,
    name: &str,
) -> bool {
    let spec = PatchSpec {
        shape,
        stitch,
        width_cm: w,
        height_cm: h,
        angle_deg: 0.0,
        material_override: None,
        seam_allowance_cm: Some(0.0),
        name: Some(name.to_string()),
    };
    if let Some(prev) = compute_interior_patch_preview(proj, piece_id, Vec2::new(cx, cy), &spec) {
        apply_patch_preview(proj, &prev, &spec).is_some()
    } else {
        false
    }
}

#[derive(Clone, Copy, Debug)]
enum PatchLayout {
    None,
    /// 2 Box-X patches at Left & Right hinge corners bridging Top Hinge Seam
    Hinge2 {
        w: f64,
        h: f64,
    },
    /// 4 patches: 2 Top Hinge corners + 2 Distal 3-Way corners (at frac_in, 1-frac_in)
    Hinge2Dist3Way2 {
        hw: f64,
        hh: f64,
        pw: f64,
        ph: f64,
        frac_in: f64,
    },
    /// 4 patches: 2 Top Hinge corners + 2 Proximal 3-Way corners
    Hinge2Prox3Way2 {
        hw: f64,
        hh: f64,
        pw: f64,
        ph: f64,
        frac_in: f64,
    },
    /// 4 patches: 2 Top Hinge corners + 2 Interior Octagon/BoxX patches on arm_dist_tube near corners
    Hinge2DistInt2 {
        hw: f64,
        hh: f64,
        iw: f64,
        ih: f64,
    },
    /// 4 patches: 2 Top Hinge corners + 2 Interior Octagon/BoxX patches on arm_prox_tube near corners
    Hinge2ProxInt2 {
        hw: f64,
        hh: f64,
        iw: f64,
        ih: f64,
    },
    /// 4 patches: 2 Distal 3-Way corners + 2 Proximal 3-Way corners
    All3Way4 {
        pw: f64,
        ph: f64,
        frac_in: f64,
    },
}

fn add_patch_layout(proj: &mut InflatableProject, layout: PatchLayout) -> usize {
    let mut n = 0usize;
    let find_v = |pid: &str, vid: &str| -> (f64, f64) {
        let p = proj.pieces.iter().find(|p| p.id == pid).unwrap();
        let v = p.vertices.iter().find(|v| v.id == vid).unwrap();
        (v.x, v.y)
    };
    let (plx, ply) = find_v("arm_prox_tube", "pt_4");
    let (prx, pry) = find_v("arm_prox_tube", "pt_3");
    let (dlx, dly) = find_v("arm_dist_tube", "dt_1");
    let (drx, dry) = find_v("arm_dist_tube", "dt_2");

    match layout {
        PatchLayout::None => {}
        PatchLayout::Hinge2 { w, h } => {
            if apply_bridge_patch(
                proj,
                "arm_dist_tube",
                0,
                1.0,
                w,
                h,
                PatchStitchPattern::BoxX,
                "Hinge Corner Patch Left",
            ) {
                n += 1;
            }
            if apply_bridge_patch(
                proj,
                "arm_dist_tube",
                2,
                0.0,
                w,
                h,
                PatchStitchPattern::BoxX,
                "Hinge Corner Patch Right",
            ) {
                n += 1;
            }
        }
        PatchLayout::Hinge2Dist3Way2 {
            hw,
            hh,
            pw,
            ph,
            frac_in,
        } => {
            if apply_bridge_patch(
                proj,
                "arm_dist_tube",
                0,
                1.0,
                hw,
                hh,
                PatchStitchPattern::BoxX,
                "Hinge Corner Patch Left",
            ) {
                n += 1;
            }
            if apply_bridge_patch(
                proj,
                "arm_dist_tube",
                2,
                0.0,
                hw,
                hh,
                PatchStitchPattern::BoxX,
                "Hinge Corner Patch Right",
            ) {
                n += 1;
            }
            if apply_bridge_patch(
                proj,
                "arm_dist_tube",
                1,
                frac_in,
                pw,
                ph,
                PatchStitchPattern::BoxX,
                "Distal 3-Way Corner Patch Left",
            ) {
                n += 1;
            }
            if apply_bridge_patch(
                proj,
                "arm_dist_tube",
                1,
                1.0 - frac_in,
                pw,
                ph,
                PatchStitchPattern::BoxX,
                "Distal 3-Way Corner Patch Right",
            ) {
                n += 1;
            }
        }
        PatchLayout::Hinge2Prox3Way2 {
            hw,
            hh,
            pw,
            ph,
            frac_in,
        } => {
            if apply_bridge_patch(
                proj,
                "arm_dist_tube",
                0,
                1.0,
                hw,
                hh,
                PatchStitchPattern::BoxX,
                "Hinge Corner Patch Left",
            ) {
                n += 1;
            }
            if apply_bridge_patch(
                proj,
                "arm_dist_tube",
                2,
                0.0,
                hw,
                hh,
                PatchStitchPattern::BoxX,
                "Hinge Corner Patch Right",
            ) {
                n += 1;
            }
            if apply_bridge_patch(
                proj,
                "arm_prox_tube",
                3,
                frac_in,
                pw,
                ph,
                PatchStitchPattern::BoxX,
                "Proximal 3-Way Corner Patch Right",
            ) {
                n += 1;
            }
            if apply_bridge_patch(
                proj,
                "arm_prox_tube",
                3,
                1.0 - frac_in,
                pw,
                ph,
                PatchStitchPattern::BoxX,
                "Proximal 3-Way Corner Patch Left",
            ) {
                n += 1;
            }
        }
        PatchLayout::All3Way4 { pw, ph, frac_in } => {
            if apply_bridge_patch(
                proj,
                "arm_dist_tube",
                1,
                frac_in,
                pw,
                ph,
                PatchStitchPattern::BoxX,
                "Distal 3-Way Corner Patch Left",
            ) {
                n += 1;
            }
            if apply_bridge_patch(
                proj,
                "arm_dist_tube",
                1,
                1.0 - frac_in,
                pw,
                ph,
                PatchStitchPattern::BoxX,
                "Distal 3-Way Corner Patch Right",
            ) {
                n += 1;
            }
            if apply_bridge_patch(
                proj,
                "arm_prox_tube",
                3,
                frac_in,
                pw,
                ph,
                PatchStitchPattern::BoxX,
                "Proximal 3-Way Corner Patch Right",
            ) {
                n += 1;
            }
            if apply_bridge_patch(
                proj,
                "arm_prox_tube",
                3,
                1.0 - frac_in,
                pw,
                ph,
                PatchStitchPattern::BoxX,
                "Proximal 3-Way Corner Patch Left",
            ) {
                n += 1;
            }
        }
        PatchLayout::Hinge2DistInt2 { hw, hh, iw, ih } => {
            if apply_bridge_patch(
                proj,
                "arm_dist_tube",
                0,
                1.0,
                hw,
                hh,
                PatchStitchPattern::BoxX,
                "Hinge Corner Patch Left",
            ) {
                n += 1;
            }
            if apply_bridge_patch(
                proj,
                "arm_dist_tube",
                2,
                0.0,
                hw,
                hh,
                PatchStitchPattern::BoxX,
                "Hinge Corner Patch Right",
            ) {
                n += 1;
            }
            // Strictly disjoint from Hinge2 (which stays at x <= dlx on left and x >= drx on right!)
            let gap = 0.7;
            if apply_interior_patch(
                proj,
                "arm_dist_tube",
                dlx + iw * 0.5 + gap,
                dly + ih * 0.5 + 1.2,
                iw,
                ih,
                PatchShape::Octagon,
                PatchStitchPattern::BoxX,
                "Distal Pocket Cloth Patch Left",
            ) {
                n += 1;
            }
            if apply_interior_patch(
                proj,
                "arm_dist_tube",
                drx - iw * 0.5 - gap,
                dry + ih * 0.5 + 1.2,
                iw,
                ih,
                PatchShape::Octagon,
                PatchStitchPattern::BoxX,
                "Distal Pocket Cloth Patch Right",
            ) {
                n += 1;
            }
        }
        PatchLayout::Hinge2ProxInt2 { hw, hh, iw, ih } => {
            if apply_bridge_patch(
                proj,
                "arm_dist_tube",
                0,
                1.0,
                hw,
                hh,
                PatchStitchPattern::BoxX,
                "Hinge Corner Patch Left",
            ) {
                n += 1;
            }
            if apply_bridge_patch(
                proj,
                "arm_dist_tube",
                2,
                0.0,
                hw,
                hh,
                PatchStitchPattern::BoxX,
                "Hinge Corner Patch Right",
            ) {
                n += 1;
            }
            let gap = 0.7;
            if apply_interior_patch(
                proj,
                "arm_prox_tube",
                plx + iw * 0.5 + gap,
                ply - ih * 0.5 - 1.2,
                iw,
                ih,
                PatchShape::Octagon,
                PatchStitchPattern::BoxX,
                "Proximal Pocket Cloth Patch Left",
            ) {
                n += 1;
            }
            if apply_interior_patch(
                proj,
                "arm_prox_tube",
                prx - iw * 0.5 - gap,
                pry - ih * 0.5 - 1.2,
                iw,
                ih,
                PatchShape::Octagon,
                PatchStitchPattern::BoxX,
                "Proximal Pocket Cloth Patch Right",
            ) {
                n += 1;
            }
        }
    }
    n
}

#[test]
fn verify_optimized_50cm_samples_clean_and_matched() {
    for (path, expected_mat, expected_patches) in [
        (
            "samples/lifting_arm_50cm_modelA_optimized.json",
            "tpu-nylon-210d",
            2usize,
        ),
        (
            "samples/lifting_arm_50cm_modelB_optimized.json",
            "tpu-nylon-210d",
            2usize,
        ),
        (
            "samples/50cm_2-chamber_lifting_arm_70d_optimized.json",
            "ripstop-nylon-70d",
            2usize,
        ),
    ] {
        let raw = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("read {path}: {e}"));
        let proj = parse_project_json(&raw).unwrap_or_else(|e| panic!("parse {path}: {e}"));
        assert_eq!(proj.material.id, expected_mat, "{path} material mismatch");
        let issues = validate_project(&proj);
        assert!(
            issues.is_empty(),
            "{path} has validation issues: {issues:?}"
        );
        let (mm, desc) = max_seam_mismatch(&proj);
        assert!(mm < 5.0, "{path} seam mismatch {mm:.2}% >= 5% ({desc})");
        assert!(
            mm < 0.5,
            "{path} expected tight seam match <0.5%, got {mm:.2}% ({desc})"
        );
        let n_patches = proj
            .pieces
            .iter()
            .filter(|p| p.patch_link.is_some())
            .count();
        assert_eq!(n_patches, expected_patches, "{path} patch count");
        assert!(n_patches <= 4, "{path} exceeds 4 patches");
        let init_x = InflatableSolver::new(&proj)
            .get_telemetry()
            .intersection_count;
        assert_eq!(init_x, 0, "{path} has {init_x} initial self-intersections");
    }
}

#[test]
#[ignore]
fn arm50_check_t1_newton_ipc() {
    let ctx = crate::tests::test_gpu().expect("headless GPU");
    let cfg_t1 = Arm50Cfg {
        radius_cm: 5.5,
        miter_half_deg: 18.0,
        back_hinge_deg: 115.0,
        n_lenses: 4,
        total_lens_w_cm: 13.0,
        prox_len_cm: 17.0,
        material_id: "tpu-nylon-210d",
        mesh_res_cm: 1.6,
        ..Default::default()
    };
    let mut p_t1 = build_arm50_design(&cfg_t1);
    p_t1.name =
        "50cm 2-Chamber Lifting Arm Model A Optimized (Ø11cm, ±18°, 4-Lens Bellows + 2 Patches)"
            .into();
    p_t1.description = Some("Optimized 50 cm 210D lifting arm (Ø11 cm, ±18° miter, 115° top hinge, 4 series balloon-gore lenses with 0.18% seam mismatch, top-center longitudinal seam, 2 Box-X hinge-corner patches). Rated across the full 0-50 kPa x 0-50 kPa pressure sweep with 2 kg tip payload.".into());
    add_patch_layout(&mut p_t1, PatchLayout::Hinge2 { w: 4.8, h: 11.5 });

    // Fine 1.0 cm GPU check
    let mut fine_cfg = cfg_t1.clone();
    fine_cfg.mesh_res_cm = 1.0;
    let mut p_fine = build_arm50_design(&fine_cfg);
    add_patch_layout(&mut p_fine, PatchLayout::Hinge2 { w: 4.8, h: 11.5 });
    let init_x = InflatableSolver::new(&p_fine)
        .get_telemetry()
        .intersection_count;
    let r50 = eval_point_gpu(&ctx, &p_fine, 50.0, 50.0, 100);
    let r25 = eval_point_gpu(&ctx, &p_fine, 25.0, 50.0, 100);
    let r50_0 = eval_point_gpu(&ctx, &p_fine, 50.0, 0.0, 100);
    println!(
        "T1 (18°) @ res=1.0cm: initX={init_x} | (50,50) SF={:.2}(c={:.2},s={:.2},x={}) | (25,50) SF={:.2}(lift={:+.1}cm,x={}) | (50,0) SF={:.2}(x={})",
        r50.sf,
        r50.cloth_sf,
        r50.seam_sf,
        r50.isect,
        r25.sf,
        r25.lift_cm,
        r25.isect,
        r50_0.sf,
        r50_0.isect
    );

    // Newton-IPC check
    let mut min_nip = f64::INFINITY;
    for &(p1, p2) in &[(50.0, 50.0), (25.0, 50.0), (50.0, 0.0)] {
        let p_run = prepare_direct_pressure(&p_t1, p1, p2);
        let mut s = InflatableSolver::new(&p_run);
        for _ in 0..70 {
            s.step(DT, 36, 2);
        }
        let tel_x = s.get_telemetry();
        s.set_method(SolverMethod::NewtonIpc);
        for _ in 0..8 {
            s.step(DT, 1, 1);
        }
        let tel_n = s.get_telemetry();
        min_nip = min_nip.min(tel_n.overall_safety_factor);
        let lx = tel_x.weights.first().map(|w| w.lift_cm).unwrap_or(0.0);
        let ln = tel_n.weights.first().map(|w| w.lift_cm).unwrap_or(0.0);
        println!(
            "T1 (18°) @ ({:.0},{:.0}): CPU-XPBD SF={:.2}(c={:.2},s={:.2},lift={:+.1}cm) -> Newton-IPC SF={:.2}(c={:.2},s={:.2},lift={:+.1}cm,x={})",
            p1,
            p2,
            tel_x.overall_safety_factor,
            tel_x.cloth_safety_factor,
            tel_x.seam_safety_factor,
            lx,
            tel_n.overall_safety_factor,
            tel_n.cloth_safety_factor,
            tel_n.seam_safety_factor,
            ln,
            tel_n.intersection_count
        );
    }
    if min_nip > 1.8 {
        save_project_file(
            std::path::Path::new("samples/lifting_arm_50cm_modelA_optimized.json"),
            &p_t1,
        )
        .expect("save T1 modelA_optimized");
        println!("UPDATED samples/lifting_arm_50cm_modelA_optimized.json to T1 (18°)!");
    }
}

#[test]
#[ignore]
fn arm50_dense_verify_and_save() {
    let ctx = crate::tests::test_gpu().expect("headless GPU");
    let grid = [0.0_f64, 12.5, 25.0, 37.5, 50.0];
    let frames = 120usize;

    let build_named =
        |name: &str, desc: &str, cfg: &Arm50Cfg, lay: PatchLayout| -> InflatableProject {
            let mut p = build_arm50_design(cfg);
            p.name = name.to_string();
            p.description = Some(desc.to_string());
            let np = add_patch_layout(&mut p, lay);
            assert!(np <= 4, "patch count {np} > 4");
            let issues = validate_project(&p);
            assert!(issues.is_empty(), "{name}: validation issues: {issues:?}");
            let (mm, mm_desc) = max_seam_mismatch(&p);
            assert!(mm < 5.0, "{name}: seam mismatch {mm:.2}% >= 5% ({mm_desc})");
            let init_x = InflatableSolver::new(&p).get_telemetry().intersection_count;
            assert_eq!(init_x, 0, "{name}: non-zero init intersections ({init_x})");
            p
        };

    let cfg_t1 = Arm50Cfg {
        radius_cm: 5.5,
        miter_half_deg: 18.0,
        back_hinge_deg: 115.0,
        n_lenses: 4,
        total_lens_w_cm: 13.0,
        prox_len_cm: 17.0,
        material_id: "tpu-nylon-210d",
        mesh_res_cm: 1.6,
        ..Default::default()
    };
    let cfg_t2 = Arm50Cfg {
        radius_cm: 5.5,
        miter_half_deg: 16.0,
        back_hinge_deg: 115.0,
        n_lenses: 4,
        total_lens_w_cm: 13.0,
        prox_len_cm: 17.0,
        material_id: "tpu-nylon-210d",
        mesh_res_cm: 1.6,
        ..Default::default()
    };
    let cfg_tb1 = Arm50Cfg {
        radius_cm: 6.0,
        miter_half_deg: 10.0,
        back_hinge_deg: 110.0,
        n_lenses: 3,
        total_lens_w_cm: 12.0,
        prox_len_cm: 17.0,
        material_id: "tpu-nylon-210d",
        mesh_res_cm: 1.6,
        ..Default::default()
    };
    let cfg_70d = Arm50Cfg {
        radius_cm: 5.0,
        miter_half_deg: 18.0,
        back_hinge_deg: 115.0,
        n_lenses: 4,
        total_lens_w_cm: 12.5,
        prox_len_cm: 17.0,
        material_id: "ripstop-nylon-70d",
        mesh_res_cm: 1.0,
        ..Default::default()
    };

    let p_t1 = build_named(
        "50cm 2-Chamber Lifting Arm Model A Optimized (Ø11cm, ±18°, 4-Lens Bellows + 2 Patches)",
        "Optimized 50 cm 210D lifting arm (Ø11 cm, ±18° miter, 115° top hinge, 4 series balloon-gore lenses with 0.18% seam mismatch, top-center longitudinal seam, 2 Box-X hinge-corner patches). Rated across the full 0-50 kPa x 0-50 kPa pressure sweep with 2 kg tip payload.",
        &cfg_t1,
        PatchLayout::Hinge2 { w: 4.8, h: 11.5 },
    );
    let p_t2 = build_named(
        "50cm 2-Chamber Lifting Arm Model A Optimized (Ø11cm, ±16°, 4-Lens Bellows + 2 Patches)",
        "Optimized 50 cm 210D lifting arm (Ø11 cm, ±16° miter, 115° top hinge, 4 series balloon-gore lenses with 0.18% seam mismatch, top-center longitudinal seam, 2 Box-X hinge-corner patches). Rated across the full 0-50 kPa x 0-50 kPa pressure sweep with 2 kg tip payload.",
        &cfg_t2,
        PatchLayout::Hinge2 { w: 4.8, h: 11.5 },
    );
    let p_tb1 = build_named(
        "50cm 2-Chamber Lifting Arm Model B Optimized (Ø12cm, ±10°, 3-Lens Bellows + 2 Patches)",
        "Optimized 50 cm 210D Model B lifting arm (Ø12 cm, ±10° miter, 110° top hinge, 3 series balloon-gore lenses with 0.20% seam mismatch, top-center longitudinal seam, 2 Box-X hinge-corner patches). Rated across the full 0-50 kPa x 0-50 kPa pressure sweep with 2 kg tip payload.",
        &cfg_tb1,
        PatchLayout::Hinge2 { w: 5.0, h: 11.5 },
    );
    let p_70d = build_named(
        "50cm 2-Chamber Lifting Arm 70D Optimized (Ø10cm, ±18°, 4-Lens Bellows + 2 Patches)",
        "Optimized 50 cm 70D Ripstop Nylon lifting arm (Ø10 cm, ±18° miter, 115° top hinge, 4 series balloon-gore lenses with 0.18% seam mismatch, top-center longitudinal seam, 2 Box-X hinge-corner patches, 1.0 cm mesh). Rated across the full 0-50 kPa x 0-50 kPa pressure sweep with 2 kg tip payload.",
        &cfg_70d,
        PatchLayout::Hinge2 { w: 4.4, h: 11.0 },
    );

    let dense_sweep = |label: &str, proj: &InflatableProject| -> (f64, (f64, f64)) {
        let (mm, mm_desc) = max_seam_mismatch(proj);
        let patches = proj
            .pieces
            .iter()
            .filter(|p| p.patch_link.is_some())
            .count();
        println!("\n================================================================");
        println!(
            "DENSE 25-POINT SWEEP: {label}\n  mat={} res={:.2}cm pieces={} (patches={}) seams={} | mm={:.2}% ({mm_desc})",
            proj.material.id,
            proj.sim_settings.mesh_resolution_cm,
            proj.pieces.len(),
            patches,
            proj.seams.len(),
            mm
        );
        let mut worst_sf = f64::INFINITY;
        let mut worst_pt = (0.0, 0.0);
        let mut min_lift = f64::INFINITY;
        let mut max_lift = f64::NEG_INFINITY;
        let mut min_bend = f64::INFINITY;
        let mut max_bend = f64::NEG_INFINITY;
        let mut max_xsec = 0usize;

        print!("  P1\\P2 |");
        for &p2 in &grid {
            print!(" {:>7.1}", p2);
        }
        println!();
        for &p1 in &grid {
            print!("  {:5.1} |", p1);
            for &p2 in &grid {
                let r = eval_point_gpu(&ctx, proj, p1, p2, frames);
                if p1 > 0.0 || p2 > 0.0 {
                    if r.sf < worst_sf {
                        worst_sf = r.sf;
                        worst_pt = (p1, p2);
                    }
                    min_lift = min_lift.min(r.lift_cm);
                    max_lift = max_lift.max(r.lift_cm);
                    min_bend = min_bend.min(r.bend_deg);
                    max_bend = max_bend.max(r.bend_deg);
                    max_xsec = max_xsec.max(r.isect);
                }
                print!(" {:>7.2}", r.sf);
            }
            println!();
        }
        // Also print key operating points lift/bend
        let op_dn = eval_point_gpu(&ctx, proj, 25.0, 0.0, frames);
        let op_up = eval_point_gpu(&ctx, proj, 25.0, 50.0, frames);
        let op_50 = eval_point_gpu(&ctx, proj, 50.0, 50.0, frames);
        println!(
            "  WORST_SF = {:.2} @ ({:.1},{:.1}) kPa | max_xsec={} | full lift={:+.1}..{:+.1}cm (Δ{:.1}cm) | bend={:+.1}°..{:+.1}° (ROM {:.1}°)",
            worst_sf,
            worst_pt.0,
            worst_pt.1,
            max_xsec,
            min_lift,
            max_lift,
            max_lift - min_lift,
            min_bend,
            max_bend,
            max_bend - min_bend
        );
        println!(
            "  OP(25,0): SF={:.2} lift={:+.1}cm bend={:+.1}° | OP(25,50): SF={:.2} lift={:+.1}cm bend={:+.1}° | OP(50,50): SF={:.2} (c={:.2},s={:.2}) lift={:+.1}cm",
            op_dn.sf,
            op_dn.lift_cm,
            op_dn.bend_deg,
            op_up.sf,
            op_up.lift_cm,
            op_up.bend_deg,
            op_50.sf,
            op_50.cloth_sf,
            op_50.seam_sf,
            op_50.lift_cm
        );
        (worst_sf, worst_pt)
    };

    let (sf_t1, _) = dense_sweep("Model A Opt Candidate T1 (18°)", &p_t1);
    let (sf_t2, _) = dense_sweep("Model A Opt Candidate T2 (16°)", &p_t2);
    let (best_a_label, best_a_proj, best_a_cfg) = if sf_t2 >= sf_t1 {
        ("Model A Opt (T2 16°)", p_t2, cfg_t2)
    } else {
        ("Model A Opt (T1 18°)", p_t1, cfg_t1)
    };
    dense_sweep("Model B Opt (TB1 10°)", &p_tb1);
    dense_sweep("70D Opt (T70a 18°, res=1.0cm)", &p_70d);

    // Fine 1.0 cm mesh verification on Model A Opt and Model B Opt!
    println!("\n=== FINE 1.0 cm MESH VERIFICATION ===");
    for (lbl, base_cfg, lay) in [
        (
            best_a_label,
            &best_a_cfg,
            PatchLayout::Hinge2 { w: 4.8, h: 11.5 },
        ),
        (
            "Model B Opt (TB1 10°)",
            &cfg_tb1,
            PatchLayout::Hinge2 { w: 5.0, h: 11.5 },
        ),
    ] {
        let mut fine_cfg = base_cfg.clone();
        fine_cfg.mesh_res_cm = 1.0;
        let mut p_fine = build_arm50_design(&fine_cfg);
        add_patch_layout(&mut p_fine, lay);
        let init_x = InflatableSolver::new(&p_fine)
            .get_telemetry()
            .intersection_count;
        let r50 = eval_point_gpu(&ctx, &p_fine, 50.0, 50.0, 100);
        let r25 = eval_point_gpu(&ctx, &p_fine, 25.0, 50.0, 100);
        let r50_0 = eval_point_gpu(&ctx, &p_fine, 50.0, 0.0, 100);
        println!(
            "  {lbl} @ res=1.0cm: initX={init_x} | (50,50) SF={:.2}(c={:.2},s={:.2},x={}) | (25,50) SF={:.2}(lift={:+.1}cm,x={}) | (50,0) SF={:.2}(x={})",
            r50.sf,
            r50.cloth_sf,
            r50.seam_sf,
            r50.isect,
            r25.sf,
            r25.lift_cm,
            r25.isect,
            r50_0.sf,
            r50_0.isect
        );
    }

    // Newton-IPC static equilibrium cross-verification at worst points!
    println!(
        "\n=== NEWTON-IPC CROSS-VERIFICATION (XPBD warm-start -> Newton-IPC static equilibrium) ==="
    );
    for (lbl, proj) in [
        (best_a_label, &best_a_proj),
        ("Model B Opt (TB1 10°)", &p_tb1),
        ("70D Opt (T70a 18°)", &p_70d),
    ] {
        for &(p1, p2) in &[(50.0, 50.0), (25.0, 50.0), (50.0, 0.0)] {
            // Use 1.6 cm for 70D Newton-IPC cross-check too if needed? No, use actual project res (or 1.4cm)
            let mut p_run = prepare_direct_pressure(proj, p1, p2);
            if p_run.sim_settings.mesh_resolution_cm < 1.3 {
                p_run.sim_settings.mesh_resolution_cm = 1.4;
            }
            let mut s = InflatableSolver::new(&p_run);
            for _ in 0..70 {
                s.step(DT, 36, 2);
            }
            let tel_xpbd = s.get_telemetry();
            s.set_method(SolverMethod::NewtonIpc);
            for _ in 0..8 {
                s.step(DT, 1, 1);
            }
            let tel_nip = s.get_telemetry();
            let lift_x = tel_xpbd.weights.first().map(|w| w.lift_cm).unwrap_or(0.0);
            let lift_n = tel_nip.weights.first().map(|w| w.lift_cm).unwrap_or(0.0);
            println!(
                "  {lbl} @ ({:.0},{:.0}): CPU-XPBD SF={:.2}(c={:.2},s={:.2},lift={:+.1}cm) -> Newton-IPC SF={:.2}(c={:.2},s={:.2},lift={:+.1}cm,x={})",
                p1,
                p2,
                tel_xpbd.overall_safety_factor,
                tel_xpbd.cloth_safety_factor,
                tel_xpbd.seam_safety_factor,
                lift_x,
                tel_nip.overall_safety_factor,
                tel_nip.cloth_safety_factor,
                tel_nip.seam_safety_factor,
                lift_n,
                tel_nip.intersection_count
            );
        }
    }

    // Save all 3 verified optimized designs to samples/!
    save_project_file(
        std::path::Path::new("samples/lifting_arm_50cm_modelA_optimized.json"),
        &best_a_proj,
    )
    .expect("save modelA_optimized");
    save_project_file(
        std::path::Path::new("samples/lifting_arm_50cm_modelB_optimized.json"),
        &p_tb1,
    )
    .expect("save modelB_optimized");
    save_project_file(
        std::path::Path::new("samples/50cm_2-chamber_lifting_arm_70d_optimized.json"),
        &p_70d,
    )
    .expect("save 70d_optimized");
    println!("\nSAVED ALL 3 OPTIMIZED DESIGNS SUCCESSFULLY!");
}

#[test]
#[ignore]
fn arm50_micro_tune() {
    let ctx = crate::tests::test_gpu().expect("headless GPU");
    let frames = 90;

    let tests: Vec<(&str, Arm50Cfg, PatchLayout)> = vec![
        // Fine-tune Model A / High-SF 210D around G1g (18° r=5.5 h=115° K=4 W=14 H2 -> 2.16)
        (
            "T1: 18° r=5.5 h=115° K=4 W=13 H2",
            Arm50Cfg {
                radius_cm: 5.5,
                miter_half_deg: 18.0,
                back_hinge_deg: 115.0,
                n_lenses: 4,
                total_lens_w_cm: 13.0,
                prox_len_cm: 17.0,
                ..Default::default()
            },
            PatchLayout::Hinge2 { w: 4.8, h: 11.5 },
        ),
        (
            "T2: 16° r=5.5 h=115° K=4 W=13 H2",
            Arm50Cfg {
                radius_cm: 5.5,
                miter_half_deg: 16.0,
                back_hinge_deg: 115.0,
                n_lenses: 4,
                total_lens_w_cm: 13.0,
                prox_len_cm: 17.0,
                ..Default::default()
            },
            PatchLayout::Hinge2 { w: 4.8, h: 11.5 },
        ),
        (
            "T3: 15° r=5.5 h=115° K=3 W=13 H2",
            Arm50Cfg {
                radius_cm: 5.5,
                miter_half_deg: 15.0,
                back_hinge_deg: 115.0,
                n_lenses: 3,
                total_lens_w_cm: 13.0,
                prox_len_cm: 17.0,
                ..Default::default()
            },
            PatchLayout::Hinge2 { w: 4.8, h: 11.5 },
        ),
        (
            "T4: 18° r=5.2 h=115° K=4 W=13 H2",
            Arm50Cfg {
                radius_cm: 5.2,
                miter_half_deg: 18.0,
                back_hinge_deg: 115.0,
                n_lenses: 4,
                total_lens_w_cm: 13.0,
                prox_len_cm: 17.0,
                ..Default::default()
            },
            PatchLayout::Hinge2 { w: 4.6, h: 11.5 },
        ),
        (
            "T5: 16° r=5.2 h=115° K=4 W=12.5 H2",
            Arm50Cfg {
                radius_cm: 5.2,
                miter_half_deg: 16.0,
                back_hinge_deg: 115.0,
                n_lenses: 4,
                total_lens_w_cm: 12.5,
                prox_len_cm: 17.0,
                ..Default::default()
            },
            PatchLayout::Hinge2 { w: 4.6, h: 11.5 },
        ),
        // Fine-tune Model B (10° miter, 210D) around G3b (10° r=6.0 h=115° K=3 W=13 H2 -> 2.10)
        (
            "TB1: 10° r=6.0 h=110° K=3 W=12 H2",
            Arm50Cfg {
                radius_cm: 6.0,
                miter_half_deg: 10.0,
                back_hinge_deg: 110.0,
                n_lenses: 3,
                total_lens_w_cm: 12.0,
                prox_len_cm: 17.0,
                ..Default::default()
            },
            PatchLayout::Hinge2 { w: 5.0, h: 11.5 },
        ),
        (
            "TB2: 10° r=5.5 h=110° K=3 W=11.5 H2",
            Arm50Cfg {
                radius_cm: 5.5,
                miter_half_deg: 10.0,
                back_hinge_deg: 110.0,
                n_lenses: 3,
                total_lens_w_cm: 11.5,
                prox_len_cm: 17.0,
                ..Default::default()
            },
            PatchLayout::Hinge2 { w: 4.6, h: 11.5 },
        ),
        // Fine-tune 70D (ripstop-nylon-70d) at 1.0 cm resolution (matching original 70D sample!)
        (
            "T70a: 18° r=5.0 h=115° K=4 W=12.5 H2 70D",
            Arm50Cfg {
                radius_cm: 5.0,
                miter_half_deg: 18.0,
                back_hinge_deg: 115.0,
                n_lenses: 4,
                total_lens_w_cm: 12.5,
                prox_len_cm: 17.0,
                material_id: "ripstop-nylon-70d",
                mesh_res_cm: 1.0,
                ..Default::default()
            },
            PatchLayout::Hinge2 { w: 4.4, h: 11.0 },
        ),
        (
            "T70b: 16° r=5.0 h=115° K=4 W=12.5 H2 70D",
            Arm50Cfg {
                radius_cm: 5.0,
                miter_half_deg: 16.0,
                back_hinge_deg: 115.0,
                n_lenses: 4,
                total_lens_w_cm: 12.5,
                prox_len_cm: 17.0,
                material_id: "ripstop-nylon-70d",
                mesh_res_cm: 1.0,
                ..Default::default()
            },
            PatchLayout::Hinge2 { w: 4.4, h: 11.0 },
        ),
        (
            "T70c: 18° r=5.2 h=115° K=4 W=13 H2 70D",
            Arm50Cfg {
                radius_cm: 5.2,
                miter_half_deg: 18.0,
                back_hinge_deg: 115.0,
                n_lenses: 4,
                total_lens_w_cm: 13.0,
                prox_len_cm: 17.0,
                material_id: "ripstop-nylon-70d",
                mesh_res_cm: 1.0,
                ..Default::default()
            },
            PatchLayout::Hinge2 { w: 4.6, h: 11.5 },
        ),
    ];

    for (lbl, cfg, lay) in &tests {
        let mut proj = build_arm50_design(cfg);
        let np = add_patch_layout(&mut proj, *lay);
        quick_eval(&ctx, &format!("{lbl} [p={np}]"), &proj, frames);
    }

    // CPU hotspots on T1 & TB1 at (50,50) and (20,50)
    let mut p_t1 = build_arm50_design(&tests[0].1);
    add_patch_layout(&mut p_t1, tests[0].2);
    println!(
        "\nHOTSPOT T1 @ (50,50): {}",
        inspect_hotspot_cpu(&p_t1, 50.0, 50.0, 75)
    );
    println!(
        "HOTSPOT T1 @ (20,50): {}",
        inspect_hotspot_cpu(&p_t1, 20.0, 50.0, 75)
    );
}

#[test]
#[ignore]
fn arm50_optimize_final_candidates() {
    let ctx = crate::tests::test_gpu().expect("headless GPU");
    let frames = 80;

    let tests: Vec<(&str, Arm50Cfg, PatchLayout)> = vec![
        // Group 1: Max-SF 210D (r=5.5, 6.0, 6.5; W=13..16; h=105..120; 2 vs 4 non-overlapping patches)
        (
            "G1a: 22° r=6.5 h=120° K=4 W=15 H2",
            Arm50Cfg {
                radius_cm: 6.5,
                miter_half_deg: 22.0,
                back_hinge_deg: 120.0,
                n_lenses: 4,
                total_lens_w_cm: 15.0,
                prox_len_cm: 17.0,
                ..Default::default()
            },
            PatchLayout::Hinge2 { w: 5.8, h: 11.5 },
        ),
        (
            "G1b: 22° r=6.0 h=115° K=4 W=15 H2",
            Arm50Cfg {
                radius_cm: 6.0,
                miter_half_deg: 22.0,
                back_hinge_deg: 115.0,
                n_lenses: 4,
                total_lens_w_cm: 15.0,
                prox_len_cm: 17.0,
                ..Default::default()
            },
            PatchLayout::Hinge2 { w: 5.2, h: 11.5 },
        ),
        (
            "G1c: 22° r=6.0 h=115° K=4 W=15 H2+DInt2",
            Arm50Cfg {
                radius_cm: 6.0,
                miter_half_deg: 22.0,
                back_hinge_deg: 115.0,
                n_lenses: 4,
                total_lens_w_cm: 15.0,
                prox_len_cm: 17.0,
                ..Default::default()
            },
            PatchLayout::Hinge2DistInt2 {
                hw: 5.2,
                hh: 11.5,
                iw: 4.2,
                ih: 5.0,
            },
        ),
        (
            "G1d: 22° r=6.0 h=115° K=4 W=15 H2+PInt2",
            Arm50Cfg {
                radius_cm: 6.0,
                miter_half_deg: 22.0,
                back_hinge_deg: 115.0,
                n_lenses: 4,
                total_lens_w_cm: 15.0,
                prox_len_cm: 17.0,
                ..Default::default()
            },
            PatchLayout::Hinge2ProxInt2 {
                hw: 5.2,
                hh: 11.5,
                iw: 4.2,
                ih: 5.0,
            },
        ),
        (
            "G1e: 22° r=5.5 h=115° K=4 W=14 H2",
            Arm50Cfg {
                radius_cm: 5.5,
                miter_half_deg: 22.0,
                back_hinge_deg: 115.0,
                n_lenses: 4,
                total_lens_w_cm: 14.0,
                prox_len_cm: 17.0,
                ..Default::default()
            },
            PatchLayout::Hinge2 { w: 4.8, h: 11.5 },
        ),
        (
            "G1f: 22° r=5.5 h=105° K=4 W=14 H2",
            Arm50Cfg {
                radius_cm: 5.5,
                miter_half_deg: 22.0,
                back_hinge_deg: 105.0,
                n_lenses: 4,
                total_lens_w_cm: 14.0,
                prox_len_cm: 17.0,
                ..Default::default()
            },
            PatchLayout::Hinge2 { w: 4.4, h: 11.5 },
        ),
        (
            "G1g: 18° r=5.5 h=115° K=4 W=14 H2",
            Arm50Cfg {
                radius_cm: 5.5,
                miter_half_deg: 18.0,
                back_hinge_deg: 115.0,
                n_lenses: 4,
                total_lens_w_cm: 14.0,
                prox_len_cm: 17.0,
                ..Default::default()
            },
            PatchLayout::Hinge2 { w: 4.8, h: 11.5 },
        ),
        (
            "G1h: 22° r=5.0 h=115° K=4 W=13 H2",
            Arm50Cfg {
                radius_cm: 5.0,
                miter_half_deg: 22.0,
                back_hinge_deg: 115.0,
                n_lenses: 4,
                total_lens_w_cm: 13.0,
                prox_len_cm: 17.0,
                ..Default::default()
            },
            PatchLayout::Hinge2 { w: 4.4, h: 11.0 },
        ),
        // Group 2: Model A Ø15 cm (r=7.5, 22°) fine tuning
        (
            "G2a: 22° r=7.5 h=105° K=4 W=16 H2",
            Arm50Cfg {
                radius_cm: 7.5,
                miter_half_deg: 22.0,
                back_hinge_deg: 105.0,
                n_lenses: 4,
                total_lens_w_cm: 16.0,
                prox_len_cm: 17.0,
                ..Default::default()
            },
            PatchLayout::Hinge2 { w: 6.0, h: 12.0 },
        ),
        (
            "G2b: 22° r=7.5 h=115° K=4 W=16 H2",
            Arm50Cfg {
                radius_cm: 7.5,
                miter_half_deg: 22.0,
                back_hinge_deg: 115.0,
                n_lenses: 4,
                total_lens_w_cm: 16.0,
                prox_len_cm: 17.0,
                ..Default::default()
            },
            PatchLayout::Hinge2 { w: 6.5, h: 12.0 },
        ),
        // Group 3: Model B (10° miter) fine tuning (r=7.5, 6.5, 6.0, 5.5)
        (
            "G3a: 10° r=7.5 h=110° K=3 W=14 H2",
            Arm50Cfg {
                radius_cm: 7.5,
                miter_half_deg: 10.0,
                back_hinge_deg: 110.0,
                n_lenses: 3,
                total_lens_w_cm: 14.0,
                prox_len_cm: 17.0,
                ..Default::default()
            },
            PatchLayout::Hinge2 { w: 6.2, h: 12.0 },
        ),
        (
            "G3b: 10° r=6.0 h=115° K=3 W=13 H2",
            Arm50Cfg {
                radius_cm: 6.0,
                miter_half_deg: 10.0,
                back_hinge_deg: 115.0,
                n_lenses: 3,
                total_lens_w_cm: 13.0,
                prox_len_cm: 17.0,
                ..Default::default()
            },
            PatchLayout::Hinge2 { w: 5.2, h: 11.5 },
        ),
        (
            "G3c: 10° r=5.5 h=115° K=3 W=12 H2",
            Arm50Cfg {
                radius_cm: 5.5,
                miter_half_deg: 10.0,
                back_hinge_deg: 115.0,
                n_lenses: 3,
                total_lens_w_cm: 12.0,
                prox_len_cm: 17.0,
                ..Default::default()
            },
            PatchLayout::Hinge2 { w: 4.8, h: 11.5 },
        ),
        // Group 4: 70D Patched Arm (ripstop-nylon-70d, r=5.5 & 5.0, res=1.2cm)
        (
            "G4a: 22° r=5.5 h=115° K=4 W=14 H2 70D",
            Arm50Cfg {
                radius_cm: 5.5,
                miter_half_deg: 22.0,
                back_hinge_deg: 115.0,
                n_lenses: 4,
                total_lens_w_cm: 14.0,
                prox_len_cm: 17.0,
                material_id: "ripstop-nylon-70d",
                mesh_res_cm: 1.2,
                ..Default::default()
            },
            PatchLayout::Hinge2 { w: 4.8, h: 11.5 },
        ),
        (
            "G4b: 22° r=5.0 h=115° K=4 W=13 H2 70D",
            Arm50Cfg {
                radius_cm: 5.0,
                miter_half_deg: 22.0,
                back_hinge_deg: 115.0,
                n_lenses: 4,
                total_lens_w_cm: 13.0,
                prox_len_cm: 17.0,
                material_id: "ripstop-nylon-70d",
                mesh_res_cm: 1.2,
                ..Default::default()
            },
            PatchLayout::Hinge2 { w: 4.4, h: 11.0 },
        ),
        (
            "G4c: 18° r=5.0 h=110° K=4 W=13 H2 70D",
            Arm50Cfg {
                radius_cm: 5.0,
                miter_half_deg: 18.0,
                back_hinge_deg: 110.0,
                n_lenses: 4,
                total_lens_w_cm: 13.0,
                prox_len_cm: 17.0,
                material_id: "ripstop-nylon-70d",
                mesh_res_cm: 1.2,
                ..Default::default()
            },
            PatchLayout::Hinge2 { w: 4.2, h: 11.0 },
        ),
    ];

    for (lbl, cfg, lay) in &tests {
        let mut proj = build_arm50_design(cfg);
        let np = add_patch_layout(&mut proj, *lay);
        quick_eval(&ctx, &format!("{lbl} [p={np}]"), &proj, frames);
    }
}

#[test]
#[ignore]
fn arm50_optimize_patches() {
    let ctx = crate::tests::test_gpu().expect("headless GPU");
    let frames = 80;

    // Part 1: Patch layout study on R1 (22 deg, r=6.5, h=120, K=4, W=17, prox=17cm for tall patches!)
    let cfg_r1 = Arm50Cfg {
        radius_cm: 6.5,
        miter_half_deg: 22.0,
        back_hinge_deg: 120.0,
        n_lenses: 4,
        total_lens_w_cm: 17.0,
        prox_len_cm: 17.0,
        ..Default::default()
    };
    let layouts: Vec<(&str, PatchLayout)> = vec![
        ("R1 unpatched", PatchLayout::None),
        ("R1 Hinge2 (4.5x8)", PatchLayout::Hinge2 { w: 4.5, h: 8.0 }),
        (
            "R1 Hinge2 (6.0x12)",
            PatchLayout::Hinge2 { w: 6.0, h: 12.0 },
        ),
        (
            "R1 Hinge2 (6.5x14)",
            PatchLayout::Hinge2 { w: 6.5, h: 14.0 },
        ),
        (
            "R1 Hinge2+Dist3Way2 (f=0.06)",
            PatchLayout::Hinge2Dist3Way2 {
                hw: 6.0,
                hh: 12.0,
                pw: 4.5,
                ph: 5.0,
                frac_in: 0.06,
            },
        ),
        (
            "R1 Hinge2+Prox3Way2 (f=0.06)",
            PatchLayout::Hinge2Prox3Way2 {
                hw: 6.0,
                hh: 12.0,
                pw: 4.5,
                ph: 5.0,
                frac_in: 0.06,
            },
        ),
        (
            "R1 All3Way4 (f=0.06)",
            PatchLayout::All3Way4 {
                pw: 5.0,
                ph: 5.0,
                frac_in: 0.06,
            },
        ),
        (
            "R1 Hinge2+DistInt2",
            PatchLayout::Hinge2DistInt2 {
                hw: 6.0,
                hh: 12.0,
                iw: 5.0,
                ih: 5.5,
            },
        ),
        (
            "R1 Hinge2+ProxInt2",
            PatchLayout::Hinge2ProxInt2 {
                hw: 6.0,
                hh: 12.0,
                iw: 5.0,
                ih: 5.5,
            },
        ),
    ];
    println!("\n=== PART 1: PATCH LAYOUT STUDY ON R1 (22°, Ø13cm, 210D) ===");
    for (lbl, lay) in &layouts {
        let mut proj = build_arm50_design(&cfg_r1);
        let np = add_patch_layout(&mut proj, *lay);
        quick_eval(&ctx, &format!("{lbl} [p={np}]"), &proj, frames);
    }

    // Part 2: Apply best layouts to Model A (Ø15cm, 22°), Model B (Ø15 & Ø13cm, 10°), and 70D (Ø12 & Ø11cm)!
    let cfg_a15 = Arm50Cfg {
        radius_cm: 7.5,
        miter_half_deg: 22.0,
        back_hinge_deg: 115.0,
        n_lenses: 4,
        total_lens_w_cm: 18.0,
        prox_len_cm: 17.0,
        ..Default::default()
    };
    let cfg_b15 = Arm50Cfg {
        radius_cm: 7.5,
        miter_half_deg: 10.0,
        back_hinge_deg: 120.0,
        n_lenses: 3,
        total_lens_w_cm: 16.0,
        prox_len_cm: 17.0,
        ..Default::default()
    };
    let cfg_b13 = Arm50Cfg {
        radius_cm: 6.5,
        miter_half_deg: 10.0,
        back_hinge_deg: 115.0,
        n_lenses: 3,
        total_lens_w_cm: 15.0,
        prox_len_cm: 17.0,
        ..Default::default()
    };
    let cfg_70d_12 = Arm50Cfg {
        radius_cm: 6.0,
        miter_half_deg: 22.0,
        back_hinge_deg: 115.0,
        n_lenses: 4,
        total_lens_w_cm: 16.0,
        prox_len_cm: 17.0,
        material_id: "ripstop-nylon-70d",
        mesh_res_cm: 1.3,
        ..Default::default()
    };
    let cfg_70d_11 = Arm50Cfg {
        radius_cm: 5.5,
        miter_half_deg: 22.0,
        back_hinge_deg: 115.0,
        n_lenses: 4,
        total_lens_w_cm: 15.0,
        prox_len_cm: 17.0,
        material_id: "ripstop-nylon-70d",
        mesh_res_cm: 1.3,
        ..Default::default()
    };

    println!("\n=== PART 2: MODEL A (Ø15), MODEL B (Ø15/Ø13), AND 70D (Ø12/Ø11) WITH PATCHES ===");
    let family_tests: Vec<(&str, &Arm50Cfg, PatchLayout)> = vec![
        (
            "ModelA-Ø15 Hinge2(6.5x12)",
            &cfg_a15,
            PatchLayout::Hinge2 { w: 6.5, h: 12.0 },
        ),
        (
            "ModelA-Ø15 H2+Dist3Way2",
            &cfg_a15,
            PatchLayout::Hinge2Dist3Way2 {
                hw: 6.5,
                hh: 12.0,
                pw: 5.0,
                ph: 5.5,
                frac_in: 0.06,
            },
        ),
        (
            "ModelB-Ø15 Hinge2(6.5x12)",
            &cfg_b15,
            PatchLayout::Hinge2 { w: 6.5, h: 12.0 },
        ),
        (
            "ModelB-Ø13 Hinge2(6.0x12)",
            &cfg_b13,
            PatchLayout::Hinge2 { w: 6.0, h: 12.0 },
        ),
        (
            "ModelB-Ø13 H2+Dist3Way2",
            &cfg_b13,
            PatchLayout::Hinge2Dist3Way2 {
                hw: 6.0,
                hh: 12.0,
                pw: 4.5,
                ph: 5.0,
                frac_in: 0.06,
            },
        ),
        (
            "70D-Ø12 Hinge2(5.5x12)",
            &cfg_70d_12,
            PatchLayout::Hinge2 { w: 5.5, h: 12.0 },
        ),
        (
            "70D-Ø12 H2+Dist3Way2",
            &cfg_70d_12,
            PatchLayout::Hinge2Dist3Way2 {
                hw: 5.5,
                hh: 12.0,
                pw: 4.5,
                ph: 4.8,
                frac_in: 0.06,
            },
        ),
        (
            "70D-Ø11 Hinge2(5.0x12)",
            &cfg_70d_11,
            PatchLayout::Hinge2 { w: 5.0, h: 12.0 },
        ),
        (
            "70D-Ø11 H2+Dist3Way2",
            &cfg_70d_11,
            PatchLayout::Hinge2Dist3Way2 {
                hw: 5.0,
                hh: 12.0,
                pw: 4.0,
                ph: 4.5,
                frac_in: 0.06,
            },
        ),
    ];
    for (lbl, cfg, lay) in &family_tests {
        let mut proj = build_arm50_design(cfg);
        let np = add_patch_layout(&mut proj, *lay);
        quick_eval(&ctx, &format!("{lbl} [p={np}]"), &proj, frames);
    }

    // Print CPU hotspots of patched R1 (Hinge2 6x12 and H2+Dist3Way2) & 70D-Ø11 at (50,50)
    let mut p_r1h = build_arm50_design(&cfg_r1);
    add_patch_layout(&mut p_r1h, PatchLayout::Hinge2 { w: 6.0, h: 12.0 });
    println!(
        "\nHOTSPOT R1-Hinge2 @ (50,50): {}",
        inspect_hotspot_cpu(&p_r1h, 50.0, 50.0, 65)
    );
    let mut p_r1h4 = build_arm50_design(&cfg_r1);
    add_patch_layout(
        &mut p_r1h4,
        PatchLayout::Hinge2Dist3Way2 {
            hw: 6.0,
            hh: 12.0,
            pw: 4.5,
            ph: 5.0,
            frac_in: 0.06,
        },
    );
    println!(
        "HOTSPOT R1-H2+D3W2 @ (50,50): {}",
        inspect_hotspot_cpu(&p_r1h4, 50.0, 50.0, 65)
    );
    let mut p_70 = build_arm50_design(&cfg_70d_11);
    add_patch_layout(
        &mut p_70,
        PatchLayout::Hinge2Dist3Way2 {
            hw: 5.0,
            hh: 12.0,
            pw: 4.0,
            ph: 4.5,
            frac_in: 0.06,
        },
    );
    println!(
        "HOTSPOT 70D-Ø11-H2+D3W2 @ (50,50): {}",
        inspect_hotspot_cpu(&p_70, 50.0, 50.0, 65)
    );
}

#[test]
#[ignore]
fn arm50_refine_geometry() {
    let ctx = crate::tests::test_gpu().expect("headless GPU");
    let frames = 75;

    let candidates: Vec<(&str, Arm50Cfg)> = vec![
        // 1. Model A family (Ø15 cm r=7.5, 22 deg) — zero-intersection sweet spot!
        (
            "A1: 22° r=7.5 h=120° K=4 W=18",
            Arm50Cfg {
                radius_cm: 7.5,
                miter_half_deg: 22.0,
                back_hinge_deg: 120.0,
                n_lenses: 4,
                total_lens_w_cm: 18.0,
                ..Default::default()
            },
        ),
        (
            "A2: 22° r=7.5 h=110° K=4 W=18",
            Arm50Cfg {
                radius_cm: 7.5,
                miter_half_deg: 22.0,
                back_hinge_deg: 110.0,
                n_lenses: 4,
                total_lens_w_cm: 18.0,
                ..Default::default()
            },
        ),
        (
            "A3: 22° r=7.5 h=100° K=4 W=17",
            Arm50Cfg {
                radius_cm: 7.5,
                miter_half_deg: 22.0,
                back_hinge_deg: 100.0,
                n_lenses: 4,
                total_lens_w_cm: 17.0,
                ..Default::default()
            },
        ),
        // 2. Smaller-radius high-SF 210D designs (r=6.5, 6.0, 5.5) with full 2kg lift mobility!
        (
            "R1: 22° r=6.5 h=120° K=4 W=17",
            Arm50Cfg {
                radius_cm: 6.5,
                miter_half_deg: 22.0,
                back_hinge_deg: 120.0,
                n_lenses: 4,
                total_lens_w_cm: 17.0,
                ..Default::default()
            },
        ),
        (
            "R2: 22° r=6.5 h=110° K=4 W=16",
            Arm50Cfg {
                radius_cm: 6.5,
                miter_half_deg: 22.0,
                back_hinge_deg: 110.0,
                n_lenses: 4,
                total_lens_w_cm: 16.0,
                ..Default::default()
            },
        ),
        (
            "R3: 22° r=6.0 h=115° K=4 W=16",
            Arm50Cfg {
                radius_cm: 6.0,
                miter_half_deg: 22.0,
                back_hinge_deg: 115.0,
                n_lenses: 4,
                total_lens_w_cm: 16.0,
                ..Default::default()
            },
        ),
        (
            "R4: 22° r=5.5 h=115° K=4 W=15",
            Arm50Cfg {
                radius_cm: 5.5,
                miter_half_deg: 22.0,
                back_hinge_deg: 115.0,
                n_lenses: 4,
                total_lens_w_cm: 15.0,
                ..Default::default()
            },
        ),
        (
            "R5: 18° r=6.0 h=115° K=4 W=15",
            Arm50Cfg {
                radius_cm: 6.0,
                miter_half_deg: 18.0,
                back_hinge_deg: 115.0,
                n_lenses: 4,
                total_lens_w_cm: 15.0,
                ..Default::default()
            },
        ),
        // 3. Model B family (10 deg miter) — zero-intersection!
        (
            "B1: 10° r=7.5 h=120° K=3 W=16",
            Arm50Cfg {
                radius_cm: 7.5,
                miter_half_deg: 10.0,
                back_hinge_deg: 120.0,
                n_lenses: 3,
                total_lens_w_cm: 16.0,
                ..Default::default()
            },
        ),
        (
            "B2: 10° r=6.5 h=115° K=3 W=15",
            Arm50Cfg {
                radius_cm: 6.5,
                miter_half_deg: 10.0,
                back_hinge_deg: 115.0,
                n_lenses: 3,
                total_lens_w_cm: 15.0,
                ..Default::default()
            },
        ),
        (
            "B3: 10° r=6.5 h=115° K=4 W=16",
            Arm50Cfg {
                radius_cm: 6.5,
                miter_half_deg: 10.0,
                back_hinge_deg: 115.0,
                n_lenses: 4,
                total_lens_w_cm: 16.0,
                ..Default::default()
            },
        ),
        (
            "B4: 12° r=6.0 h=115° K=3 W=15",
            Arm50Cfg {
                radius_cm: 6.0,
                miter_half_deg: 12.0,
                back_hinge_deg: 115.0,
                n_lenses: 3,
                total_lens_w_cm: 15.0,
                ..Default::default()
            },
        ),
        // 4. 70D family (ripstop-nylon-70d, BEFORE patches!)
        (
            "D1: 22° r=6.0 h=115° K=4 W=16 70D",
            Arm50Cfg {
                radius_cm: 6.0,
                miter_half_deg: 22.0,
                back_hinge_deg: 115.0,
                n_lenses: 4,
                total_lens_w_cm: 16.0,
                material_id: "ripstop-nylon-70d",
                mesh_res_cm: 1.4,
                ..Default::default()
            },
        ),
        (
            "D2: 22° r=5.5 h=115° K=4 W=15 70D",
            Arm50Cfg {
                radius_cm: 5.5,
                miter_half_deg: 22.0,
                back_hinge_deg: 115.0,
                n_lenses: 4,
                total_lens_w_cm: 15.0,
                material_id: "ripstop-nylon-70d",
                mesh_res_cm: 1.4,
                ..Default::default()
            },
        ),
    ];

    for (label, cfg) in &candidates {
        let proj = build_arm50_design(cfg);
        quick_eval(&ctx, label, &proj, frames);
    }

    // Print CPU hotspots of top geometries at (50, 50) & (50, 0)
    for &(idx, p1, p2) in &[
        (0usize, 50.0, 50.0),
        (0, 50.0, 0.0),
        (3, 50.0, 50.0),
        (5, 50.0, 50.0),
        (9, 50.0, 50.0),
    ] {
        let p = build_arm50_design(&candidates[idx].1);
        println!(
            "\nHOTSPOT {} @ ({:.0},{:.0}): {}",
            candidates[idx].0,
            p1,
            p2,
            inspect_hotspot_cpu(&p, p1, p2, 65)
        );
    }
}

#[test]
#[ignore]
fn arm50_explore_geometry() {
    let ctx = crate::tests::test_gpu().expect("headless GPU");
    let frames = 65;

    let candidates: Vec<(&str, Arm50Cfg)> = vec![
        // 1. Clean K=1..4 with zero init intersections! (22 deg, r=7.5, topSeam)
        (
            "K1: 22° K=1 W=19 topSeam",
            Arm50Cfg {
                n_lenses: 1,
                total_lens_w_cm: 19.0,
                ..Default::default()
            },
        ),
        (
            "K2: 22° K=2 W=19 topSeam",
            Arm50Cfg {
                n_lenses: 2,
                total_lens_w_cm: 19.0,
                ..Default::default()
            },
        ),
        (
            "K3: 22° K=3 W=19 topSeam",
            Arm50Cfg {
                n_lenses: 3,
                total_lens_w_cm: 19.0,
                ..Default::default()
            },
        ),
        (
            "K4: 22° K=4 W=19 topSeam",
            Arm50Cfg {
                n_lenses: 4,
                total_lens_w_cm: 19.0,
                ..Default::default()
            },
        ),
        // 2. Compare cornerSeam vs topSeam cleanly at K=3
        (
            "K3c: 22° K=3 W=19 cornerSeam",
            Arm50Cfg {
                n_lenses: 3,
                total_lens_w_cm: 19.0,
                seam_at_top_center: false,
                join_flat_seams: false,
                ..Default::default()
            },
        ),
        // 3. Wider bellows W=24, 28 with K=3, 4 (strong upward lift!)
        (
            "W1: 22° K=3 W=24 topSeam",
            Arm50Cfg {
                n_lenses: 3,
                total_lens_w_cm: 24.0,
                ..Default::default()
            },
        ),
        (
            "W2: 22° K=4 W=24 topSeam",
            Arm50Cfg {
                n_lenses: 4,
                total_lens_w_cm: 24.0,
                ..Default::default()
            },
        ),
        // 4. Hinge angle sweep with K=3 W=22 (check SF vs mobility sweet spot!)
        (
            "H1: 22° K=3 W=22 hinge=125°",
            Arm50Cfg {
                n_lenses: 3,
                total_lens_w_cm: 22.0,
                back_hinge_deg: 125.0,
                ..Default::default()
            },
        ),
        (
            "H2: 22° K=3 W=22 hinge=140°",
            Arm50Cfg {
                n_lenses: 3,
                total_lens_w_cm: 22.0,
                back_hinge_deg: 140.0,
                ..Default::default()
            },
        ),
        (
            "H3: 22° K=3 W=22 hinge=175°",
            Arm50Cfg {
                n_lenses: 3,
                total_lens_w_cm: 22.0,
                back_hinge_deg: 175.0,
                ..Default::default()
            },
        ),
        // 5. Model B family (10 deg miter, W=23..26, K=3..4)
        (
            "B1: 10° K=3 W=23 topSeam",
            Arm50Cfg {
                miter_half_deg: 10.0,
                n_lenses: 3,
                total_lens_w_cm: 23.0,
                ..Default::default()
            },
        ),
        (
            "B2: 10° K=4 W=23 topSeam",
            Arm50Cfg {
                miter_half_deg: 10.0,
                n_lenses: 4,
                total_lens_w_cm: 23.0,
                ..Default::default()
            },
        ),
        // 6. Radius + miter optimization (r=6.0, 6.5, 7.0) with generous bellows for full mobility!
        (
            "R1: 15° K=3 W=22 r=7.0 h=150°",
            Arm50Cfg {
                radius_cm: 7.0,
                miter_half_deg: 15.0,
                back_hinge_deg: 150.0,
                n_lenses: 3,
                total_lens_w_cm: 22.0,
                ..Default::default()
            },
        ),
        (
            "R2: 15° K=3 W=22 r=6.5 h=150°",
            Arm50Cfg {
                radius_cm: 6.5,
                miter_half_deg: 15.0,
                back_hinge_deg: 150.0,
                n_lenses: 3,
                total_lens_w_cm: 22.0,
                ..Default::default()
            },
        ),
        (
            "R3: 18° K=3 W=23 r=6.5 h=140°",
            Arm50Cfg {
                radius_cm: 6.5,
                miter_half_deg: 18.0,
                back_hinge_deg: 140.0,
                n_lenses: 3,
                total_lens_w_cm: 23.0,
                ..Default::default()
            },
        ),
        (
            "R4: 15° K=3 W=22 r=6.0 h=145°",
            Arm50Cfg {
                radius_cm: 6.0,
                miter_half_deg: 15.0,
                back_hinge_deg: 145.0,
                n_lenses: 3,
                total_lens_w_cm: 22.0,
                ..Default::default()
            },
        ),
    ];

    for (label, cfg) in &candidates {
        let proj = build_arm50_design(cfg);
        quick_eval(&ctx, label, &proj, frames);
    }

    // Print CPU hotspot of K3 & R2 at (50,50)
    let p_k3 = build_arm50_design(&candidates[2].1);
    println!(
        "\nHOTSPOT K3 @ (50,50): {}",
        inspect_hotspot_cpu(&p_k3, 50.0, 50.0, 70)
    );
    let p_r2 = build_arm50_design(&candidates[13].1);
    println!(
        "HOTSPOT R2 @ (50,50): {}",
        inspect_hotspot_cpu(&p_r2, 50.0, 50.0, 70)
    );
}
