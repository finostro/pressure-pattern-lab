//! Design-exploration sweeps for the shoulder and quadruped-leg samples. Mostly `#[ignore]`d
//! calibration runs that print results rather than assert, so a few lints are relaxed here.
#![allow(
    dead_code,
    clippy::too_many_arguments,
    clippy::type_complexity,
    clippy::needless_range_loop
)]

use crate::design_studies::arm50_no_c2::add_hinge_strip_with_gore;
use crate::model::storage::parse_project_json;
use crate::model::types::{InflatableProject, MountedWeight};
use crate::model::validation::validate_project;
use crate::sim::{GpuContext, GpuInflatableSolver, InflatableSolver, RenderVisualParams};
use crate::tests_arm50_opt::{Arm50Cfg, build_arm50_design};

fn load(path: &str) -> InflatableProject {
    parse_project_json(&std::fs::read_to_string(path).unwrap()).unwrap()
}

fn set_case(base: &InflatableProject, p1: f64, p2: f64, weight: bool) -> InflatableProject {
    let mut p = base.clone();
    for ch in &mut p.chambers {
        ch.sealed = false;
        ch.pressure_kpa = if ch.id == 1 { p1 } else { p2 };
    }
    for w in &mut p.weights {
        w.enabled = weight;
    }
    p.sim_settings.true_time_dynamics = false;
    p
}

/// Distal axis angle (deg, + = up) from the distal tube's hinge-end band centroid to the tip cap centroid.
fn joint_angle(mesh: &crate::sim::mesher::SimMesh, proj: &InflatableProject, pos: &[f64]) -> f64 {
    let pi_dist = proj
        .pieces
        .iter()
        .position(|p| p.id == "arm_dist_tube")
        .unwrap();
    let pi_tip = proj
        .pieces
        .iter()
        .position(|p| p.id == "arm_tip_cap")
        .unwrap();
    let verts = |pi: usize| (0..mesh.num_vertices).filter(move |&v| mesh.vert_piece_idx[v] == pi);
    let min_y = verts(pi_dist)
        .map(|v| mesh.rest_uv[2 * v + 1])
        .fold(f64::INFINITY, f64::min);
    let cent = |it: Vec<usize>| {
        let n = it.len() as f64;
        let mut c = [0.0; 3];
        for v in it {
            for k in 0..3 {
                c[k] += pos[3 * v + k] / n;
            }
        }
        c
    };
    let a = cent(
        verts(pi_dist)
            .filter(|&v| mesh.rest_uv[2 * v + 1] < min_y + 0.06)
            .collect(),
    );
    let b = cent(verts(pi_tip).collect());
    (b[1] - a[1]).atan2(b[0] - a[0]).to_degrees()
}

struct CaseResult {
    angle: f64,
    sf: f64,
    isect: usize,
}

fn eval_case(
    ctx: &GpuContext,
    base: &InflatableProject,
    p1: f64,
    p2: f64,
    weight: bool,
    frames: usize,
) -> CaseResult {
    let p = set_case(base, p1, p2, weight);
    let mesh = InflatableSolver::new(&p).mesh;
    let a0 = joint_angle(&mesh, &p, &mesh.init_positions.to_vec());
    let mut gpu = GpuInflatableSolver::new(ctx.clone(), &p);
    let vis = RenderVisualParams::default();
    for _ in 0..frames {
        gpu.step_sync(1.0 / 60.0, 36, 2, vis);
    }
    let t = gpu.get_telemetry();
    let pos = gpu.readback_positions();
    CaseResult {
        angle: joint_angle(&mesh, &p, &pos) - a0,
        sf: t.overall_safety_factor,
        isect: t.intersection_count,
    }
}

fn report(ctx: &GpuContext, label: &str, proj: &InflatableProject, frames: usize) {
    let init_x = InflatableSolver::new(proj)
        .get_telemetry()
        .intersection_count;
    println!(
        "\n=== {label} | val={} init_isect={init_x}",
        validate_project(proj).len()
    );
    for weight in [false, true] {
        let mut line = format!("  {}:", if weight { "2 kg" } else { "no load" });
        for (p1, p2) in [(20.0, 0.0), (50.0, 0.0), (20.0, 50.0), (50.0, 50.0)] {
            let r = eval_case(ctx, proj, p1, p2, weight, frames);
            line += &format!(
                "  ({p1:.0},{p2:.0}) {:+6.1}° SF={:.2} x{}",
                r.angle, r.sf, r.isect
            );
        }
        println!("{line}");
    }
}

#[test]
#[ignore]
fn shoulder_calibrate_angle() {
    let ctx = crate::tests::test_gpu().expect("headless GPU");
    for path in [
        "samples/lifting_arm_50cm_modelA_optimized.json",
        "samples/lifting_arm_50cm_modelA_hinge_strip_2cm.json",
    ] {
        report(&ctx, path, &load(path), 600);
    }
}

fn env_list(key: &str, def: &[f64]) -> Vec<f64> {
    std::env::var(key)
        .map(|s| s.split(',').map(|x| x.parse().unwrap()).collect())
        .unwrap_or(def.to_vec())
}

pub(crate) fn build_shoulder(
    miter: f64,
    lens_w: f64,
    n_lens: usize,
    strip_w: f64,
) -> InflatableProject {
    let cfg = Arm50Cfg {
        radius_cm: 5.5,
        miter_half_deg: miter,
        back_hinge_deg: 115.0,
        n_lenses: n_lens,
        total_lens_w_cm: lens_w,
        prox_len_cm: 17.0,
        material_id: "tpu-nylon-210d",
        mesh_res_cm: 1.6,
        ..Default::default()
    };
    let base = build_arm50_design(&cfg);
    if strip_w > 0.0 {
        add_hinge_strip_with_gore(&base, strip_w)
    } else {
        base
    }
}

#[test]
#[ignore]
fn shoulder_sweep() {
    let ctx = crate::tests::test_gpu().expect("headless GPU");
    let frames = std::env::var("FRAMES")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(600);
    for miter in env_list("MITER", &[18.0]) {
        for lens_w in env_list("LENS_W", &[13.0]) {
            for n in env_list("N_LENS", &[4.0]) {
                for sw in env_list("STRIP_W", &[2.0]) {
                    let p = build_shoulder(miter, lens_w, n as usize, sw);
                    report(
                        &ctx,
                        &format!("miter={miter} lens_w={lens_w} n={n} strip={sw}"),
                        &p,
                        frames,
                    );
                }
            }
        }
    }
}

use crate::model::geometry::{
    create_circle_piece, create_lens_piece, create_rectangle_piece, get_boundary_sides,
};
use crate::model::presets::{CHAMBER_COLORS, SEAM_COLORS};
use crate::model::types::{
    Chamber, Init3DHint, ParametricMeta, PatternPiece, PatternVertex, Seam, SeamConstruction,
    SeamFoldHint, SeamMember, SeamMemberKind, SimSettings, default_seam_allowance_cm,
    fabric_presets,
};
use std::f64::consts::PI;

#[derive(Clone, Debug)]
pub(crate) struct HingeCfg {
    /// Direction of the hinge's back (fold) side around the arm axis; 0 = top, 90 = +z side.
    pub phi_deg: f64,
    pub beta_deg: f64,
    pub n_lens: usize,
    pub lens_w: f64,
    pub strip_w: f64,
    pub chamber: i32,
    pub x_center: f64,
    pub name: &'static str,
}

#[derive(Clone, Debug)]
pub(crate) struct ChainCfg {
    pub r: f64,
    pub back_deg: f64,
    pub seam_deg: f64,
    pub collar: f64,
    pub total_len: f64,
    pub mesh_res: f64,
    pub hinges: Vec<HingeCfg>,
}

fn pv(id: String, x: f64, y: f64, anchor: bool) -> PatternVertex {
    PatternVertex {
        id,
        x,
        y,
        is_anchor: anchor,
    }
}

fn wrap_pi(a: f64) -> f64 {
    let mut a = (a + PI).rem_euclid(2.0 * PI) - PI;
    if a <= -PI {
        a += 2.0 * PI;
    }
    a
}

/// Hinge edge of a tube pattern, x increasing 0 -> c. `sign` = -1 for a tube starting after the
/// hinge (y = -miter - step), +1 for a tube ending at it (y = y0 + miter + step).
fn hinge_edge(cfg: &ChainCfg, h: &HingeCfg, sign: f64, y0: f64, pre: &str) -> Vec<PatternVertex> {
    let r = cfg.r;
    let c = 2.0 * PI * r;
    let hb = cfg.back_deg.to_radians() * 0.5;
    let tb = h.beta_deg.to_radians().tan();
    let step = 0.5 * h.strip_w;
    let th0 = wrap_pi((cfg.seam_deg - h.phi_deg).to_radians());
    assert!(th0.abs() < hb, "seam must lie inside the hinge back arc");
    let xa = r * (hb - th0);
    let xb = r * (2.0 * PI - hb - th0);
    let y = |x: f64, back: bool| {
        y0 + sign * (r * tb * (th0 + x / r).cos() + if back { step } else { 0.0 })
    };
    let mut v = Vec::new();
    let seg = |v: &mut Vec<PatternVertex>, x0: f64, x1: f64, back: bool, tag: &str, n: usize| {
        for i in 1..n {
            let x = x0 + (x1 - x0) * i as f64 / n as f64;
            v.push(pv(format!("{pre}_{tag}{i}"), x, y(x, back), false));
        }
    };
    let nseg = |len: f64| ((len / 0.8).ceil() as usize).max(2);
    v.push(pv(format!("{pre}_0"), 0.0, y(0.0, true), true));
    seg(&mut v, 0.0, xa, true, "ba", nseg(xa));
    if step > 0.0 {
        v.push(pv(format!("{pre}_1a"), xa, y(xa, true), true));
    }
    v.push(pv(format!("{pre}_1"), xa, y(xa, false), true));
    seg(&mut v, xa, xb, false, "p", 20);
    v.push(pv(format!("{pre}_2"), xb, y(xb, false), true));
    if step > 0.0 {
        v.push(pv(format!("{pre}_2a"), xb, y(xb, true), true));
    }
    seg(&mut v, xb, c, true, "bb", nseg(c - xb));
    v.push(pv(format!("{pre}_3"), c, y(c, true), true));
    v
}

fn base_piece(
    id: &str,
    name: &str,
    verts: Vec<PatternVertex>,
    ch_in: Option<i32>,
    ch_out: Option<i32>,
    init: Init3DHint,
    ox: f64,
    oy: f64,
) -> PatternPiece {
    let mut p = create_rectangle_piece(Some(id), name, 1.0, 1.0, ox, oy, ch_in, ch_out);
    p.vertices = verts;
    p.parametric = ParametricMeta::Polygon;
    p.init3d = Some(init);
    p
}

fn rot_pt(p: [f64; 3], cy: f64, phi: f64) -> [f64; 3] {
    let (y, z) = (p[1] - cy, p[2]);
    [
        p[0],
        cy + y * phi.cos() - z * phi.sin(),
        y * phi.sin() + z * phi.cos(),
    ]
}

fn rot_dir(d: [f64; 3], phi: f64) -> [f64; 3] {
    rot_pt(d, 0.0, phi)
}

fn mem(pid: &str, side: usize, reverse: bool) -> SeamMember {
    SeamMember {
        piece_id: pid.into(),
        kind: SeamMemberKind::Boundary,
        side_index: Some(side),
        internal_line_id: None,
        reverse,
    }
}

pub(crate) fn build_chain(cfg: &ChainCfg) -> InflatableProject {
    let r = cfg.r;
    let c = 2.0 * PI * r;
    let s = r / 11.0;
    let cy = 60.0;
    let hb = cfg.back_deg.to_radians() * 0.5;
    let ths = cfg.seam_deg.to_radians();
    let zh = r * hb.sin();
    let mut pieces = Vec::new();
    let mut seams: Vec<Seam> = Vec::new();
    let push_seam = |seams: &mut Vec<Seam>,
                     id: String,
                     name: String,
                     members: Vec<SeamMember>,
                     cons: SeamConstruction| {
        let color = SEAM_COLORS[seams.len() % SEAM_COLORS.len()].to_string();
        seams.push(Seam {
            id,
            name,
            members,
            lock_length: false,
            color,
            fold_hint: SeamFoldHint::Auto,
            construction: cons,
            symmetry: crate::model::types::SeamSymmetryMode::Off,
        });
    };

    let mut collar = create_rectangle_piece(
        Some("arm_root_collar"),
        "Root Mounting Collar (Fixed)",
        c,
        cfg.collar,
        0.0,
        -cfg.collar - 5.0,
        Some(1),
        None,
    );
    collar.is_base = Some(true);
    collar.init3d = Some(Init3DHint::CylinderX {
        radius_cm: r,
        origin_cm: [0.0, cy, 0.0],
        angle_offset_rad: ths,
        x_sign: 1,
        normal_outward: true,
        wrap_y: false,
    });
    let mut root_cap = create_circle_piece(
        Some("arm_root_cap"),
        "Root Cap (Fixed Mount)",
        r,
        36,
        -r - 7.0,
        0.0,
        Some(1),
        None,
    );
    root_cap.is_base = Some(true);
    root_cap.init3d = Some(Init3DHint::Plane {
        origin_cm: [0.0, cy, 0.0],
        axis_x: [0.0, ths.cos(), ths.sin()],
        axis_y: [0.0, ths.sin(), -ths.cos()],
        flip_normal: false,
    });
    pieces.push(collar);
    pieces.push(root_cap);
    push_seam(
        &mut seams,
        "s_collar_long".into(),
        "Collar Cylinder Seam".into(),
        vec![
            mem("arm_root_collar", 1, false),
            mem("arm_root_collar", 3, true),
        ],
        SeamConstruction::Auto,
    );
    push_seam(
        &mut seams,
        "s_root_cap".into(),
        "Root Cap Seam".into(),
        vec![
            mem("arm_root_collar", 0, false),
            mem("arm_root_cap", 0, true),
        ],
        SeamConstruction::Auto,
    );

    let n_h = cfg.hinges.len();
    let geo: Vec<(f64, f64, f64)> = cfg
        .hinges
        .iter()
        .map(|h| {
            let tb = h.beta_deg.to_radians().tan();
            let g = r * tb * (1.0 - hb.cos()) + 0.8 * s;
            let step = 0.5 * h.strip_w;
            (
                h.x_center - g - step,
                h.x_center + g + step,
                r * tb * hb.cos(),
            )
        })
        .collect();

    let mut oy = 0.0;
    let mut tube_sides: Vec<(String, Option<Vec<usize>>, Option<Vec<usize>>)> = Vec::new();
    for t in 0..=n_h {
        let id = if t == 0 {
            "arm_prox_tube".to_string()
        } else if t == n_h {
            "arm_dist_tube".to_string()
        } else {
            format!("arm_mid_tube_{t}")
        };
        let name = if t == 0 {
            "Proximal Tube".to_string()
        } else if t == n_h {
            "Distal Tube".to_string()
        } else {
            format!("Middle Tube {t}")
        };
        let x0 = if t == 0 {
            cfg.collar
        } else {
            geo[t - 1].1 + geo[t - 1].2
        };
        let len = if t == n_h {
            cfg.total_len - x0
        } else {
            geo[t].0 - geo[t].2 - x0
        };
        let mut v = Vec::new();
        let mut start_sides = None;
        let mut end_sides = None;
        let mut side = if t == 0 {
            v.push(pv("pt_0".into(), 0.0, 0.0, true));
            v.push(pv("pt_1".into(), c, 0.0, true));
            1
        } else {
            let e = hinge_edge(cfg, &cfg.hinges[t - 1], -1.0, 0.0, &format!("s{t}"));
            let k = e.iter().filter(|q| q.is_anchor).count() - 1;
            start_sides = Some((0..k).collect::<Vec<_>>());
            v.extend(e);
            k
        };
        let long_c = side;
        if t == n_h {
            v.push(pv("tip_c".into(), c, len, true));
            v.push(pv("tip_0".into(), 0.0, len, true));
            push_seam(
                &mut seams,
                "s_tip_cap".into(),
                "Tip Cap Seam".into(),
                vec![mem(&id, side + 1, false), mem("arm_tip_cap", 0, true)],
                SeamConstruction::Auto,
            );
            side += 2;
        } else {
            let mut e = hinge_edge(cfg, &cfg.hinges[t], 1.0, len, &format!("e{t}"));
            e.reverse();
            let k = e.iter().filter(|q| q.is_anchor).count() - 1;
            end_sides = Some((side + 1..side + 1 + k).collect::<Vec<_>>());
            side += 1 + k;
            v.extend(e);
        }
        let long_0 = side;
        let piece = base_piece(
            &id,
            &name,
            v,
            Some(1),
            None,
            Init3DHint::CylinderX {
                radius_cm: r,
                origin_cm: [x0, cy, 0.0],
                angle_offset_rad: ths,
                x_sign: 1,
                normal_outward: true,
                wrap_y: false,
            },
            0.0,
            oy,
        );
        oy += len + 12.0;
        pieces.push(piece);
        push_seam(
            &mut seams,
            format!("s_long_{t}"),
            format!("{name} Cylinder Seam"),
            vec![mem(&id, long_c, false), mem(&id, long_0, true)],
            SeamConstruction::Auto,
        );
        if t == 0 {
            push_seam(
                &mut seams,
                "s_collar_prox".into(),
                "Collar-to-Proximal Seam".into(),
                vec![mem("arm_root_collar", 2, false), mem(&id, 0, true)],
                SeamConstruction::JoinedFold,
            );
        }
        tube_sides.push((id.clone(), start_sides, end_sides));
    }

    let mut tip = create_circle_piece(
        Some("arm_tip_cap"),
        "Tip Cap",
        r,
        36,
        c + r + 7.0,
        0.0,
        Some(1),
        None,
    );
    tip.init3d = Some(Init3DHint::Plane {
        origin_cm: [cfg.total_len, cy, 0.0],
        axis_x: [0.0, ths.cos(), ths.sin()],
        axis_y: [0.0, -ths.sin(), ths.cos()],
        flip_normal: false,
    });
    pieces.push(tip);

    for (i, h) in cfg.hinges.iter().enumerate() {
        let hn = i + 1;
        let phi = h.phi_deg.to_radians();
        let beta = h.beta_deg.to_radians();
        let (cp, cd, _) = geo[i];
        let w = h.strip_w;
        let step = 0.5 * w;
        let ch = h.chamber;
        let (prev, _, prev_end) = &tube_sides[i];
        let (next, next_start, _) = &tube_sides[i + 1];
        let pe = prev_end.as_ref().unwrap();
        let ns = next_start.as_ref().unwrap();
        let (e_bb, e_sb, e_pk, e_sa, e_ba) = if w > 0.0 {
            (pe[0], Some(pe[1]), pe[2], Some(pe[3]), pe[4])
        } else {
            (pe[0], None, pe[1], None, pe[2])
        };
        let (s_ba, s_sa, s_pk, s_sb, s_bb) = if w > 0.0 {
            (ns[0], Some(ns[1]), ns[2], Some(ns[3]), ns[4])
        } else {
            (ns[0], None, ns[1], None, ns[2])
        };

        let mut wall_v = vec![
            pv("c0".into(), -zh, 0.0, true),
            pv("c1".into(), zh, 0.0, true),
        ];
        for j in 1..20 {
            let th = hb + j as f64 / 20.0 * (2.0 * PI - 2.0 * hb);
            wall_v.push(pv(
                format!("a{j}"),
                r * th.sin(),
                r * (hb.cos() - th.cos()) / beta.cos(),
                false,
            ));
        }
        let y_h = cy + r * hb.cos();
        let pw_id = format!("h{hn}_prox_wall");
        let dw_id = format!("h{hn}_dist_wall");
        let plane = |o: [f64; 3], ax: [f64; 3], ay: [f64; 3]| Init3DHint::Plane {
            origin_cm: rot_pt(o, cy, phi),
            axis_x: rot_dir(ax, phi),
            axis_y: rot_dir(ay, phi),
            flip_normal: false,
        };
        pieces.push(base_piece(
            &pw_id,
            &format!("{} Proximal Pocket Wall", h.name),
            wall_v.clone(),
            Some(ch),
            Some(1),
            plane(
                [cp + 0.4 * s, y_h, 0.0],
                [0.0, 0.0, -1.0],
                [-beta.sin(), -beta.cos(), 0.0],
            ),
            c + 18.0,
            30.0 * i as f64,
        ));
        pieces.push(base_piece(
            &dw_id,
            &format!("{} Distal Pocket Wall", h.name),
            wall_v,
            Some(ch),
            Some(1),
            plane(
                [cd - 0.4 * s, y_h, 0.0],
                [0.0, 0.0, 1.0],
                [beta.sin(), -beta.cos(), 0.0],
            ),
            c + 18.0,
            30.0 * i as f64 + 12.0,
        ));

        let pocket_len =
            get_boundary_sides(pieces.iter().find(|p| &p.id == prev).unwrap())[e_pk].length_cm;
        let n = h.n_lens.max(if w > 0.0 { 2 } else { 1 });
        let each_w = h.lens_w / n as f64;
        let chord = crate::tests_arm50_opt::solve_lens_chord_for_arc(pocket_len, each_w, 22);
        let pack = std::env::var("PACK").map(|v| v != "0").unwrap_or(false);
        let max_half_ax = (0.75 * each_w * 0.5).max(2.2 * r / 15.0);
        let step_x = if pack {
            0.55 * each_w + 0.3
        } else {
            2.0 * max_half_ax + 0.5
        };
        let half_span = (n as f64 - 1.0) * 0.5 * step_x;
        let k = n / 2;
        let span = 2.0 * PI - 2.0 * hb;
        let lens_ids: Vec<String> = (1..=n).map(|g| format!("h{hn}_lens_{g}")).collect();
        let mut lens_x = Vec::new();
        for g in 0..n {
            let mut lp = create_lens_piece(
                Some(&lens_ids[g]),
                &format!("{} Bellows Lens {}/{}", h.name, g + 1, n),
                chord,
                each_w,
                22,
                c + 40.0 + 30.0 * i as f64,
                -8.0 - g as f64 * (each_w + 2.5),
                Some(ch),
                None,
            );
            let xg = h.x_center - half_span + g as f64 * step_x;
            lens_x.push(xg);
            let t_g = (g as f64 + 0.5) / n as f64;
            lp.init3d = Some(Init3DHint::LensCurved {
                origin_cm: [
                    xg + if w > 0.0 {
                        if g < k { -step } else { step }
                    } else {
                        0.0
                    },
                    cy,
                    0.0,
                ],
                radius_cm: r,
                center_angle_rad: PI + phi,
                angular_span_rad: span,
                radial_offset_cm: 2.0 * s
                    + 0.8 * s * (PI * t_g).sin()
                    + if pack { 2.0 * s * (g % 2) as f64 } else { 0.0 },
                axis_x: true,
                rot_euler_deg: [0.0, 0.0, 0.0],
            });
            pieces.push(lp);
        }
        let hname = h.name;
        push_seam(
            &mut seams,
            format!("s_h{hn}_top_a"),
            format!("{hname} Top Hinge Seam A"),
            vec![mem(next, s_ba, false), mem(prev, e_ba, true)],
            SeamConstruction::Auto,
        );
        push_seam(
            &mut seams,
            format!("s_h{hn}_top_b"),
            format!("{hname} Top Hinge Seam B"),
            vec![mem(next, s_bb, false), mem(prev, e_bb, true)],
            SeamConstruction::Auto,
        );
        push_seam(
            &mut seams,
            format!("s_h{hn}_prox_pocket"),
            format!("{hname} Proximal Pocket 3-Way"),
            vec![
                mem(prev, e_pk, false),
                mem(&lens_ids[0], 0, true),
                mem(&pw_id, 1, false),
            ],
            SeamConstruction::Auto,
        );
        push_seam(
            &mut seams,
            format!("s_h{hn}_dist_pocket"),
            format!("{hname} Distal Pocket 3-Way"),
            vec![
                mem(next, s_pk, false),
                mem(&lens_ids[n - 1], 1, true),
                mem(&dw_id, 1, false),
            ],
            SeamConstruction::Auto,
        );
        for g in 0..n - 1 {
            if w > 0.0 && g == k - 1 {
                continue;
            }
            push_seam(
                &mut seams,
                format!("s_h{hn}_gore_{}", g + 1),
                format!("{hname} Lens Gore {}-{}", g + 1, g + 2),
                vec![mem(&lens_ids[g], 1, false), mem(&lens_ids[g + 1], 0, true)],
                SeamConstruction::Auto,
            );
        }
        if w > 0.0 {
            let st_id = format!("h{hn}_hinge_strip");
            let bs_id = format!("h{hn}_bellows_strip");
            let rect6 = |a: f64| {
                vec![
                    pv("0".into(), -a, 0.0, true),
                    pv("1".into(), a, 0.0, true),
                    pv("1m".into(), a, step, true),
                    pv("2".into(), a, w, true),
                    pv("3".into(), -a, w, true),
                    pv("3m".into(), -a, step, true),
                ]
            };
            pieces.push(base_piece(
                &st_id,
                &format!("{hname} Hinge Strip"),
                rect6(zh),
                Some(ch),
                Some(1),
                plane([cp + 0.4 * s, y_h, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]),
                c + 18.0,
                30.0 * i as f64 + 24.0,
            ));
            let sl = pocket_len;
            let mut bv = rect6(0.5 * sl);
            for q in &mut bv {
                q.x += 0.5 * sl;
            }
            let mid = 0.5 * (lens_x[k - 1] + lens_x[k]) - step;
            pieces.push(base_piece(
                &bs_id,
                &format!("{hname} Bellows Strip"),
                bv,
                Some(ch),
                None,
                Init3DHint::CylinderX {
                    radius_cm: sl / span,
                    origin_cm: [mid, cy, 0.0],
                    angle_offset_rad: PI + phi - 0.5 * span,
                    x_sign: 1,
                    normal_outward: true,
                    wrap_y: false,
                },
                c + 40.0 + 30.0 * i as f64,
                10.0,
            ));
            push_seam(
                &mut seams,
                format!("s_h{hn}_strip_prox_wall"),
                format!("{hname} Strip - Proximal Wall"),
                vec![mem(&st_id, 0, false), mem(&pw_id, 0, true)],
                SeamConstruction::Auto,
            );
            push_seam(
                &mut seams,
                format!("s_h{hn}_strip_dist_wall"),
                format!("{hname} Strip - Distal Wall"),
                vec![mem(&dw_id, 0, false), mem(&st_id, 3, true)],
                SeamConstruction::Auto,
            );
            push_seam(
                &mut seams,
                format!("s_h{hn}_step_prox_a"),
                format!("{hname} Step Proximal A"),
                vec![
                    mem(prev, e_sa.unwrap(), false),
                    mem(&st_id, 1, false),
                    mem(&bs_id, 5, true),
                ],
                SeamConstruction::Auto,
            );
            push_seam(
                &mut seams,
                format!("s_h{hn}_step_prox_b"),
                format!("{hname} Step Proximal B"),
                vec![
                    mem(prev, e_sb.unwrap(), false),
                    mem(&st_id, 5, false),
                    mem(&bs_id, 1, true),
                ],
                SeamConstruction::Auto,
            );
            push_seam(
                &mut seams,
                format!("s_h{hn}_step_dist_a"),
                format!("{hname} Step Distal A"),
                vec![
                    mem(next, s_sa.unwrap(), false),
                    mem(&st_id, 2, false),
                    mem(&bs_id, 4, true),
                ],
                SeamConstruction::Auto,
            );
            push_seam(
                &mut seams,
                format!("s_h{hn}_step_dist_b"),
                format!("{hname} Step Distal B"),
                vec![
                    mem(next, s_sb.unwrap(), false),
                    mem(&st_id, 4, false),
                    mem(&bs_id, 2, true),
                ],
                SeamConstruction::Auto,
            );
            push_seam(
                &mut seams,
                format!("s_h{hn}_bellows_a"),
                format!("{hname} Bellows Strip A"),
                vec![mem(&lens_ids[k - 1], 1, false), mem(&bs_id, 0, true)],
                SeamConstruction::Auto,
            );
            push_seam(
                &mut seams,
                format!("s_h{hn}_bellows_b"),
                format!("{hname} Bellows Strip B"),
                vec![mem(&bs_id, 3, false), mem(&lens_ids[k], 0, true)],
                SeamConstruction::Auto,
            );
        } else {
            push_seam(
                &mut seams,
                format!("s_h{hn}_pocket_hinge"),
                format!("{hname} Pocket Walls Hinge"),
                vec![mem(&dw_id, 0, false), mem(&pw_id, 0, true)],
                SeamConstruction::JoinedFold,
            );
        }
    }
    let mut chambers = vec![Chamber::new(
        1,
        "Chamber 1 (Main Tubes)",
        20.0,
        CHAMBER_COLORS[0],
    )];
    for (i, h) in cfg.hinges.iter().enumerate() {
        chambers.push(Chamber::new(
            h.chamber,
            format!("Chamber {} ({} Bellows)", h.chamber, h.name),
            0.0,
            CHAMBER_COLORS[(i + 1) % CHAMBER_COLORS.len()],
        ));
    }
    let mat = fabric_presets()
        .into_iter()
        .find(|m| m.id == "tpu-nylon-210d")
        .unwrap();
    InflatableProject {
        version: 1,
        name: "Shoulder".into(),
        description: None,
        material: mat,
        chambers,
        pieces,
        seams,
        weights: Vec::new(),
        sim_settings: SimSettings {
            contact_enabled: true,
            settle_before_contact: false,
            settle_steps: 90,
            floor_enabled: false,
            press_plate_enabled: false,
            mesh_resolution_cm: cfg.mesh_res,
            gravity_enabled: true,
            stabilize_base: true,
            true_time_dynamics: false,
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

fn mismatch_pct(p: &InflatableProject) -> f64 {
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

/// (flexion deg in the vertical plane, side deg out of it) of the distal axis, relative to the start pose.
fn axis_angles(
    mesh: &crate::sim::mesher::SimMesh,
    proj: &InflatableProject,
    pos: &[f64],
) -> (f64, f64) {
    let pi_dist = proj
        .pieces
        .iter()
        .position(|p| p.id == "arm_dist_tube")
        .unwrap();
    let pi_tip = proj
        .pieces
        .iter()
        .position(|p| p.id == "arm_tip_cap")
        .unwrap();
    let verts = |pi: usize| (0..mesh.num_vertices).filter(move |&v| mesh.vert_piece_idx[v] == pi);
    let min_y = verts(pi_dist)
        .map(|v| mesh.rest_uv[2 * v + 1])
        .fold(f64::INFINITY, f64::min);
    let cent = |it: Vec<usize>| {
        let n = it.len() as f64;
        let mut c = [0.0; 3];
        for v in it {
            for k in 0..3 {
                c[k] += pos[3 * v + k] / n;
            }
        }
        c
    };
    let a = cent(
        verts(pi_dist)
            .filter(|&v| mesh.rest_uv[2 * v + 1] < min_y + 0.06)
            .collect(),
    );
    let b = cent(verts(pi_tip).collect());
    let d = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let l = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
    (
        d[1].atan2(d[0]).to_degrees(),
        (d[2] / l).asin().to_degrees(),
    )
}

fn piece_axis(
    mesh: &crate::sim::mesher::SimMesh,
    proj: &InflatableProject,
    pos: &[f64],
    id: &str,
) -> [f64; 3] {
    let pi = proj.pieces.iter().position(|p| p.id == id).unwrap();
    let vs: Vec<usize> = (0..mesh.num_vertices)
        .filter(|&v| mesh.vert_piece_idx[v] == pi)
        .collect();
    let ys: Vec<f64> = vs.iter().map(|&v| mesh.rest_uv[2 * v + 1]).collect();
    let (lo, hi) = (
        ys.iter().cloned().fold(f64::INFINITY, f64::min),
        ys.iter().cloned().fold(f64::NEG_INFINITY, f64::max),
    );
    let mid = 0.5 * (lo + hi);
    let cent = |f: &dyn Fn(f64) -> bool| {
        let sel: Vec<usize> = vs
            .iter()
            .zip(&ys)
            .filter(|(_, y)| f(**y))
            .map(|(v, _)| *v)
            .collect();
        let mut c = [0.0; 3];
        for &v in &sel {
            for k in 0..3 {
                c[k] += pos[3 * v + k] / sel.len() as f64;
            }
        }
        c
    };
    let (a, b) = (cent(&|y| y < mid), cent(&|y| y >= mid));
    let d = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
    let l = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
    [d[0] / l, d[1] / l, d[2] / l]
}

/// Side joint angle: yaw of the middle tube (between the two hinges) about the vertical axis.
fn mid_yaw(mesh: &crate::sim::mesher::SimMesh, proj: &InflatableProject, pos: &[f64]) -> f64 {
    let d = piece_axis(mesh, proj, pos, "arm_mid_tube_1");
    d[2].atan2(d[0]).to_degrees()
}

pub(crate) struct ChainResult {
    pub side_j: f64,
    pub tip: [f64; 3],
    pub flex: f64,
    pub side: f64,
    pub sf: f64,
    pub isect: usize,
}

pub(crate) fn eval_chain(
    ctx: &GpuContext,
    base: &InflatableProject,
    pressures: &[(i32, f64)],
    frames: usize,
) -> ChainResult {
    let mut p = base.clone();
    for ch in &mut p.chambers {
        ch.sealed = false;
        ch.pressure_kpa = pressures
            .iter()
            .find(|q| q.0 == ch.id)
            .map(|q| q.1)
            .unwrap_or(0.0);
    }
    p.sim_settings.true_time_dynamics = false;
    let mesh = InflatableSolver::new(&p).mesh;
    let (f0, s0) = axis_angles(&mesh, &p, &mesh.init_positions);
    let mut gpu = GpuInflatableSolver::new(ctx.clone(), &p);
    let vis = RenderVisualParams::default();
    for _ in 0..frames {
        gpu.step_sync(1.0 / 60.0, 36, 2, vis);
    }
    let t = gpu.get_telemetry();
    let pos = gpu.readback_positions();
    let (f, sd) = axis_angles(&mesh, &p, &pos);
    let tip = tip_disp(&mesh, &p, &pos);
    ChainResult {
        side_j: mid_yaw(&mesh, &p, &pos) - mid_yaw(&mesh, &p, &mesh.init_positions),
        tip,
        flex: f - f0,
        side: sd - s0,
        sf: t.overall_safety_factor,
        isect: t.intersection_count,
    }
}

/// Tip-cap centroid in cm.
fn tip_disp(mesh: &crate::sim::mesher::SimMesh, proj: &InflatableProject, pos: &[f64]) -> [f64; 3] {
    let pi = proj
        .pieces
        .iter()
        .position(|p| p.id == "arm_tip_cap")
        .unwrap();
    let vs: Vec<usize> = (0..mesh.num_vertices)
        .filter(|&v| mesh.vert_piece_idx[v] == pi)
        .collect();
    let mut c = [0.0; 3];
    for &v in &vs {
        for k in 0..3 {
            c[k] += 100.0 * pos[3 * v + k] / vs.len() as f64;
        }
    }
    c
}

fn envf(key: &str, def: f64) -> f64 {
    std::env::var(key)
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(def)
}

pub(crate) fn chain_header(p: &InflatableProject) -> String {
    format!(
        "val={:?} mismatch={:.2}% init_isect={}",
        validate_project(p)
            .iter()
            .map(|i| i.message.clone())
            .collect::<Vec<_>>(),
        mismatch_pct(p),
        InflatableSolver::new(p).get_telemetry().intersection_count
    )
}

#[test]
#[ignore]
fn shoulder_chain_single_check() {
    let ctx = crate::tests::test_gpu().expect("headless GPU");
    let cfg = ChainCfg {
        r: 5.5,
        back_deg: 115.0,
        seam_deg: envf("SEAM", 0.0),
        collar: 7.0,
        total_len: 50.0,
        mesh_res: 1.6,
        hinges: vec![HingeCfg {
            phi_deg: 0.0,
            beta_deg: 18.0,
            n_lens: 4,
            lens_w: 13.0,
            strip_w: envf("W", 2.0),
            chamber: 2,
            x_center: 19.0,
            name: "Flexion",
        }],
    };
    let p = build_chain(&cfg);
    println!("single hinge: {}", chain_header(&p));
    crate::model::storage::save_project_file(
        std::path::Path::new("/tmp/claude-1000/s/821008362068/scratchpad/chain_single.json"),
        &p,
    )
    .unwrap();
    for (p1, p2) in [(20.0, 0.0), (50.0, 0.0), (20.0, 50.0), (50.0, 50.0)] {
        let r = eval_chain(&ctx, &p, &[(1, p1), (2, p2)], 600);
        println!(
            "  ({p1},{p2}) flex={:+.1} side={:+.1} SF={:.2} x{}",
            r.flex, r.side, r.sf, r.isect
        );
    }
    let a = load("samples/lifting_arm_50cm_modelA_hinge_strip_2cm.json");
    for (p1, p2) in [(20.0, 0.0), (20.0, 50.0)] {
        let r = eval_chain(&ctx, &set_case(&a, p1, p2, false), &[(1, p1), (2, p2)], 600);
        println!(
            "  ref 2cm strip ({p1},{p2}) flex={:+.1} side={:+.1} SF={:.2}",
            r.flex, r.side, r.sf
        );
    }
}

#[test]
#[ignore]
fn shoulder_h1_sweep() {
    let ctx = crate::tests::test_gpu().expect("headless GPU");
    let frames = envf("FRAMES", 600.0) as usize;
    let p1 = envf("P1", 20.0);
    for beta in env_list("BETA", &[18.0]) {
        for lw in env_list("LENS_W", &[20.0]) {
            for n in env_list("N", &[6.0]) {
                for w in env_list("W", &[2.0]) {
                    let cfg = ChainCfg {
                        r: 5.5,
                        back_deg: envf("BACK", 115.0),
                        seam_deg: 0.0,
                        collar: 7.0,
                        total_len: 50.0,
                        mesh_res: 1.6,
                        hinges: vec![HingeCfg {
                            phi_deg: 0.0,
                            beta_deg: beta,
                            n_lens: n as usize,
                            lens_w: lw,
                            strip_w: w,
                            chamber: 2,
                            x_center: 19.0 + 0.5 * lw - 6.5,
                            name: "Flexion",
                        }],
                    };
                    let p = build_chain(&cfg);
                    let lo = eval_chain(&ctx, &p, &[(1, p1), (2, 0.0)], frames);
                    let hi = eval_chain(&ctx, &p, &[(1, p1), (2, 50.0)], frames);
                    println!(
                        "beta={beta} lens_w={lw} n={n} w={w} | {} | C2=0 {:+.1}° x{} | C2=50 {:+.1}° SF={:.2} x{}",
                        chain_header(&p),
                        lo.flex,
                        lo.isect,
                        hi.flex,
                        hi.sf,
                        hi.isect
                    );
                }
            }
        }
    }
}

pub(crate) fn shoulder_series(b2: f64, lw2: f64, n2: usize, w2: f64, x2: f64) -> ChainCfg {
    if std::env::var("FLIP").map(|v| v != "0").unwrap_or(false) {
        return shoulder_series_flipped(b2, lw2, n2, w2, envf("X1", 24.5), x2 - 24.5);
    }
    ChainCfg {
        r: 5.5,
        back_deg: 115.0,
        seam_deg: 45.0,
        collar: 7.0,
        total_len: 58.0,
        mesh_res: 1.6,
        hinges: vec![
            HingeCfg {
                phi_deg: 0.0,
                beta_deg: 28.0,
                n_lens: 4,
                lens_w: 24.0,
                strip_w: 3.0,
                chamber: 2,
                x_center: 24.5,
                name: "Flexion",
            },
            HingeCfg {
                phi_deg: 90.0,
                beta_deg: b2,
                n_lens: n2,
                lens_w: lw2,
                strip_w: w2,
                chamber: 3,
                x_center: x2,
                name: "Side",
            },
        ],
    }
}

/// Side hinge (C3) at x_side, flexion hinge (C2) `spacing` cm further out.
pub(crate) fn shoulder_series_flipped(
    b2: f64,
    lw2: f64,
    n2: usize,
    w2: f64,
    x_side: f64,
    spacing: f64,
) -> ChainCfg {
    ChainCfg {
        r: 5.5,
        back_deg: 115.0,
        seam_deg: 45.0,
        collar: 7.0,
        total_len: 58.0,
        mesh_res: 1.6,
        hinges: vec![
            HingeCfg {
                phi_deg: 90.0,
                beta_deg: b2,
                n_lens: n2,
                lens_w: lw2,
                strip_w: w2,
                chamber: 3,
                x_center: x_side,
                name: "Side",
            },
            HingeCfg {
                phi_deg: 0.0,
                beta_deg: 28.0,
                n_lens: 4,
                lens_w: 24.0,
                strip_w: 3.0,
                chamber: 2,
                x_center: x_side + spacing,
                name: "Flexion",
            },
        ],
    }
}

#[test]
#[ignore]
fn shoulder_h2_sweep() {
    let ctx = crate::tests::test_gpu().expect("headless GPU");
    let frames = envf("FRAMES", 600.0) as usize;
    let p1 = envf("P1", 20.0);
    for b2 in env_list("BETA2", &[5.0]) {
        for lw2 in env_list("LENS_W2", &[4.0]) {
            for w2 in env_list("W2", &[1.0]) {
                let p = build_chain(&shoulder_series(
                    b2,
                    lw2,
                    envf("N2", 2.0) as usize,
                    w2,
                    envf("X2", 40.0),
                ));
                let mut line = format!("b2={b2} lw2={lw2} w2={w2} | {}", chain_header(&p));
                let cases: Vec<(f64, f64)> = std::env::var("CASES")
                    .map(|v| {
                        v.split(',')
                            .map(|c| {
                                let mut it = c.split(':').map(|x| x.parse().unwrap());
                                (it.next().unwrap(), it.next().unwrap())
                            })
                            .collect()
                    })
                    .unwrap_or(vec![(0.0, 0.0), (0.0, 50.0), (50.0, 0.0), (50.0, 50.0)]);
                for (c2, c3) in cases {
                    let r = eval_chain(&ctx, &p, &[(1, p1), (2, c2), (3, c3)], frames);
                    line += &format!(
                        " | ({c2:.0},{c3:.0}) flex {:+.1} side {:+.1} SF {:.2} x{}",
                        r.flex, r.side, r.sf, r.isect
                    );
                }
                println!("{line}");
            }
        }
    }
}

#[test]
#[ignore]
fn shoulder_design1_final() {
    let ctx = crate::tests::test_gpu().expect("headless GPU");
    let mut p = build_chain(&shoulder_series(12.0, 6.0, 2, 3.0, 40.0));
    p.name = "Shoulder Design 1: Two Hinges in Series (Flexion -20..+90, Side -5..+10)".into();
    p.description = Some("Two lens-bellows miter hinges in series on a Ø11 cm 210D tube. Flexion hinge: 28° miter, 4 x 6 cm lenses, 3 cm hinge strip (C2). Side hinge rotated 90°: 12° miter, 2 x 3 cm lenses, 3 cm hinge strip (C3). C1 = main tubes.".into());
    println!("design1: {}", chain_header(&p));
    crate::model::storage::save_project_file(
        std::path::Path::new("samples/shoulder_design1_series.json"),
        &p,
    )
    .unwrap();
    for p1 in [20.0, 50.0] {
        for (c2, c3) in [(0.0, 0.0), (0.0, 50.0), (50.0, 0.0), (50.0, 50.0)] {
            let r = eval_chain(&ctx, &p, &[(1, p1), (2, c2), (3, c3)], 600);
            println!(
                "  C1={p1} C2={c2} C3={c3}: flex {:+.1} side {:+.1} SF {:.2} x{}",
                r.flex, r.side, r.sf, r.isect
            );
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct ConeCfg {
    pub r: f64,
    pub x_center: f64,
    /// Axial half-gap at the rim; dividers are r x 2*h_c triangles.
    pub h_c: f64,
    pub k: usize,
    /// Gore middle widths for [top, +z, bottom, -z] pockets.
    pub each_w: [f64; 4],
    /// Divider rim lengths (slack) for the upper (45/315 deg) and lower (135/225 deg) dividers.
    pub wd_up: f64,
    pub wd_lo: f64,
    pub total_len: f64,
}

fn gore_half(e0: f64, e1: f64, a: f64, t: f64) -> f64 {
    0.5 * (e0 + (e1 - e0) * t) + a * (PI * t).sin()
}

fn gore_side_len(lg: f64, e0: f64, e1: f64, a: f64) -> f64 {
    (1..=22)
        .map(|i| {
            let (t0, t1) = ((i - 1) as f64 / 22.0, i as f64 / 22.0);
            (lg / 22.0).hypot(gore_half(e0, e1, a, t1) - gore_half(e0, e1, a, t0))
        })
        .sum()
}

fn gore_chord(target: f64, e0: f64, e1: f64, a: f64) -> f64 {
    let (mut lo, mut hi) = (0.1, target);
    for _ in 0..60 {
        let mid = 0.5 * (lo + hi);
        if gore_side_len(mid, e0, e1, a) < target {
            lo = mid
        } else {
            hi = mid
        }
    }
    0.5 * (lo + hi)
}

/// One-joint shoulder: prox/dist tubes closed by shallow cones meeting at a central pivot, with four
/// quadrant pockets (top C3, +z C5, bottom C2, -z C4) skinned by truncated lens gores.
pub(crate) fn build_cone_joint(cfg: &ConeCfg) -> InflatableProject {
    let r = cfg.r;
    let c = 2.0 * PI * r;
    let cy = 60.0;
    let x_c = cfg.x_center;
    let hc = cfg.h_c;
    let k = cfg.k;
    let wd = |b: usize| {
        if b == 0 || b == 3 {
            cfg.wd_up
        } else {
            cfg.wd_lo
        }
    };
    let sl = (r * r + hc * hc).sqrt();
    let alpha = 0.5 * PI * r / sl;
    let ths = 0.25 * PI;
    let collar_len = 7.0;
    let quads = [
        ("top", 0.0_f64, 3),
        ("pz", 90.0, 5),
        ("bot", 180.0, 2),
        ("mz", 270.0, 4),
    ];
    let mut pieces = Vec::new();
    let mut seams: Vec<Seam> = Vec::new();
    let push_seam =
        |seams: &mut Vec<Seam>, id: String, members: Vec<SeamMember>, cons: SeamConstruction| {
            let color = SEAM_COLORS[seams.len() % SEAM_COLORS.len()].to_string();
            seams.push(Seam {
                name: id.clone(),
                id,
                members,
                lock_length: false,
                color,
                fold_hint: SeamFoldHint::Auto,
                construction: cons,
                symmetry: crate::model::types::SeamSymmetryMode::Off,
            });
        };

    let mut collar = create_rectangle_piece(
        Some("arm_root_collar"),
        "Root Mounting Collar (Fixed)",
        c,
        collar_len,
        0.0,
        -collar_len - 5.0,
        Some(1),
        None,
    );
    collar.is_base = Some(true);
    collar.init3d = Some(Init3DHint::CylinderX {
        radius_cm: r,
        origin_cm: [0.0, cy, 0.0],
        angle_offset_rad: ths,
        x_sign: 1,
        normal_outward: true,
        wrap_y: false,
    });
    let mut root_cap = create_circle_piece(
        Some("arm_root_cap"),
        "Root Cap (Fixed Mount)",
        r,
        36,
        -r - 7.0,
        0.0,
        Some(1),
        None,
    );
    root_cap.is_base = Some(true);
    root_cap.init3d = Some(Init3DHint::Plane {
        origin_cm: [0.0, cy, 0.0],
        axis_x: [0.0, ths.cos(), ths.sin()],
        axis_y: [0.0, ths.sin(), -ths.cos()],
        flip_normal: false,
    });
    pieces.push(collar);
    pieces.push(root_cap);
    push_seam(
        &mut seams,
        "s_collar_long".into(),
        vec![
            mem("arm_root_collar", 1, false),
            mem("arm_root_collar", 3, true),
        ],
        SeamConstruction::Auto,
    );
    push_seam(
        &mut seams,
        "s_root_cap".into(),
        vec![
            mem("arm_root_collar", 0, false),
            mem("arm_root_cap", 0, true),
        ],
        SeamConstruction::Auto,
    );

    let lp = x_c - hc - collar_len;
    let edge = |y: f64, rev: bool, pre: &str| {
        let mut v: Vec<PatternVertex> = (0..=40)
            .map(|i| {
                let x = c * i as f64 / 40.0;
                pv(format!("{pre}{i}"), x, y, i % 10 == 0)
            })
            .collect();
        if rev {
            v.reverse();
        }
        v
    };
    let mut pt = vec![
        pv("pt_a".into(), 0.0, 0.0, true),
        pv("pt_b".into(), c, 0.0, true),
    ];
    pt.extend(edge(lp, true, "pe"));
    pieces.push(base_piece(
        "arm_prox_tube",
        "Proximal Tube",
        pt,
        Some(1),
        None,
        Init3DHint::CylinderX {
            radius_cm: r,
            origin_cm: [collar_len, cy, 0.0],
            angle_offset_rad: ths,
            x_sign: 1,
            normal_outward: true,
            wrap_y: false,
        },
        0.0,
        0.0,
    ));
    let ld = cfg.total_len - (x_c + hc);
    let mut dt = edge(0.0, false, "ds");
    dt.push(pv("dt_c".into(), c, ld, true));
    dt.push(pv("dt_0".into(), 0.0, ld, true));
    pieces.push(base_piece(
        "arm_dist_tube",
        "Distal Tube",
        dt,
        Some(1),
        None,
        Init3DHint::CylinderX {
            radius_cm: r,
            origin_cm: [x_c + hc, cy, 0.0],
            angle_offset_rad: ths,
            x_sign: 1,
            normal_outward: true,
            wrap_y: false,
        },
        0.0,
        lp + 12.0,
    ));
    push_seam(
        &mut seams,
        "s_collar_prox".into(),
        vec![
            mem("arm_root_collar", 2, false),
            mem("arm_prox_tube", 0, true),
        ],
        SeamConstruction::JoinedFold,
    );
    push_seam(
        &mut seams,
        "s_prox_long".into(),
        vec![
            mem("arm_prox_tube", 1, false),
            mem("arm_prox_tube", 6, true),
        ],
        SeamConstruction::Auto,
    );
    push_seam(
        &mut seams,
        "s_dist_long".into(),
        vec![
            mem("arm_dist_tube", 4, false),
            mem("arm_dist_tube", 6, true),
        ],
        SeamConstruction::Auto,
    );
    let mut tip = create_circle_piece(
        Some("arm_tip_cap"),
        "Tip Cap",
        r,
        36,
        c + r + 7.0,
        0.0,
        Some(1),
        None,
    );
    tip.init3d = Some(Init3DHint::Plane {
        origin_cm: [cfg.total_len, cy, 0.0],
        axis_x: [0.0, ths.cos(), ths.sin()],
        axis_y: [0.0, -ths.sin(), ths.cos()],
        flip_normal: false,
    });
    pieces.push(tip);
    push_seam(
        &mut seams,
        "s_tip_cap".into(),
        vec![mem("arm_dist_tube", 5, false), mem("arm_tip_cap", 0, true)],
        SeamConstruction::Auto,
    );

    let prox_side = |q: usize| [2, 5, 4, 3][q];
    let dist_side = |q: usize| [3, 0, 1, 2][q];
    let apex = [x_c, cy, 0.0];
    let pie = |a: f64| {
        let mut v = vec![pv("apex".into(), 0.0, 0.0, true)];
        for i in 0..=16 {
            let f = -0.5 * a + a * i as f64 / 16.0;
            v.push(pv(
                format!("r{i}"),
                sl * f.cos(),
                sl * f.sin(),
                i == 0 || i == 16,
            ));
        }
        v
    };
    for (q, &(qn, qc, ch)) in quads.iter().enumerate() {
        let psi = qc.to_radians();
        let t = [0.0, -psi.sin(), psi.cos()];
        let mp = [-hc / sl, r * psi.cos() / sl, r * psi.sin() / sl];
        let md = [hc / sl, r * psi.cos() / sl, r * psi.sin() / sl];
        pieces.push(base_piece(
            &format!("cone_prox_{qn}"),
            &format!("Proximal Cone {qn}"),
            pie(alpha),
            Some(1),
            Some(ch),
            Init3DHint::Plane {
                origin_cm: apex,
                axis_x: mp,
                axis_y: t,
                flip_normal: false,
            },
            c + 15.0 + 14.0 * q as f64,
            0.0,
        ));
        pieces.push(base_piece(
            &format!("cone_dist_{qn}"),
            &format!("Distal Cone {qn}"),
            pie(alpha),
            Some(1),
            Some(ch),
            Init3DHint::Plane {
                origin_cm: apex,
                axis_x: md,
                axis_y: [0.0, -t[1], -t[2]],
                flip_normal: false,
            },
            c + 15.0 + 14.0 * q as f64,
            14.0,
        ));

        let (e0, e1) = (wd((q + 3) % 4) / k as f64, wd(q) / k as f64);
        let a = 0.5 * (cfg.each_w[q] - 0.5 * (e0 + e1)).max(0.0);
        let lg = gore_chord(0.25 * c, e0, e1, a);
        let x_lo = x_c - 0.5 * cfg.wd_lo.max(cfg.wd_up);
        let x_step = cfg.wd_lo.max(cfg.wd_up) / k as f64;
        for j in 0..k {
            let mut v = Vec::new();
            for i in 0..=22 {
                let t = i as f64 / 22.0;
                v.push(pv(
                    format!("b{i}"),
                    lg * t,
                    -gore_half(e0, e1, a, t),
                    i == 0 || i == 22,
                ));
            }
            for i in (0..=22).rev() {
                let t = i as f64 / 22.0;
                v.push(pv(
                    format!("t{i}"),
                    lg * t,
                    gore_half(e0, e1, a, t),
                    i == 0 || i == 22,
                ));
            }
            let id = format!("gore_{qn}_{}", j + 1);
            pieces.push(base_piece(
                &id,
                &format!("Bellows Gore {qn} {}/{k}", j + 1),
                v,
                Some(ch),
                None,
                Init3DHint::LensCurved {
                    origin_cm: [x_lo + (j as f64 + 0.5) * x_step, cy, 0.0],
                    radius_cm: r,
                    center_angle_rad: psi,
                    angular_span_rad: 0.5 * PI,
                    radial_offset_cm: 0.6 + 1.2 * (j % 2) as f64,
                    axis_x: true,
                    rot_euler_deg: [0.0, 0.0, 0.0],
                },
                c + 15.0 + 14.0 * q as f64,
                30.0 + 8.0 * j as f64,
            ));
            if j > 0 {
                push_seam(
                    &mut seams,
                    format!("s_gore_{qn}_{j}"),
                    vec![mem(&format!("gore_{qn}_{j}"), 2, false), mem(&id, 0, true)],
                    SeamConstruction::Auto,
                );
            }
        }
        push_seam(
            &mut seams,
            format!("s_prox_rim_{qn}"),
            vec![
                mem("arm_prox_tube", prox_side(q), false),
                mem(&format!("gore_{qn}_1"), 0, true),
                mem(&format!("cone_prox_{qn}"), 1, true),
            ],
            SeamConstruction::Auto,
        );
        push_seam(
            &mut seams,
            format!("s_dist_rim_{qn}"),
            vec![
                mem("arm_dist_tube", dist_side(q), false),
                mem(&format!("gore_{qn}_{k}"), 2, true),
                mem(&format!("cone_dist_{qn}"), 1, true),
            ],
            SeamConstruction::Auto,
        );
    }
    for b in 0..4 {
        let (qp, qn_) = (b, (b + 1) % 4);
        let (np, nn) = (quads[qp].0, quads[qn_].0);
        let psi = (quads[qp].1 + 45.0).to_radians();
        let w = wd(b);
        let rr = (sl * sl - 0.25 * w * w).sqrt();
        let mut v = vec![pv("apex".into(), 0.0, 0.0, true)];
        for j in 0..=k {
            v.push(pv(
                format!("p{j}"),
                rr,
                -0.5 * w + j as f64 * w / k as f64,
                true,
            ));
        }
        let id = format!("divider_{np}_{nn}");
        pieces.push(base_piece(
            &id,
            &format!("Divider {np}/{nn}"),
            v,
            Some(quads[qn_].2),
            Some(quads[qp].2),
            Init3DHint::Plane {
                origin_cm: apex,
                axis_x: [0.0, psi.cos(), psi.sin()],
                axis_y: [1.0, 0.0, 0.0],
                flip_normal: false,
            },
            c + 75.0,
            12.0 * b as f64,
        ));
        push_seam(
            &mut seams,
            format!("s_prox_radial_{b}"),
            vec![
                mem(&format!("cone_prox_{nn}"), 0, false),
                mem(&format!("cone_prox_{np}"), 2, true),
                mem(&id, 0, false),
            ],
            SeamConstruction::Auto,
        );
        push_seam(
            &mut seams,
            format!("s_dist_radial_{b}"),
            vec![
                mem(&format!("cone_dist_{np}"), 0, false),
                mem(&format!("cone_dist_{nn}"), 2, true),
                mem(&id, k + 1, true),
            ],
            SeamConstruction::Auto,
        );
        for j in 0..k {
            push_seam(
                &mut seams,
                format!("s_div_{b}_{j}"),
                vec![
                    mem(&id, j + 1, false),
                    mem(&format!("gore_{np}_{}", j + 1), 1, false),
                    mem(&format!("gore_{nn}_{}", j + 1), 3, true),
                ],
                SeamConstruction::Auto,
            );
        }
    }
    let mut chambers = vec![Chamber::new(
        1,
        "Chamber 1 (Main Tubes)",
        20.0,
        CHAMBER_COLORS[0],
    )];
    for (i, (id, n)) in [
        (2, "Bottom Pocket (Flex Up)"),
        (3, "Top Pocket (Flex Down)"),
        (4, "-Z Pocket (Side +)"),
        (5, "+Z Pocket (Side -)"),
    ]
    .iter()
    .enumerate()
    {
        chambers.push(Chamber::new(
            *id,
            format!("Chamber {id} ({n})"),
            0.0,
            CHAMBER_COLORS[(i + 1) % CHAMBER_COLORS.len()],
        ));
    }
    let mut p = build_chain(&ChainCfg {
        r,
        back_deg: 115.0,
        seam_deg: 0.0,
        collar: 7.0,
        total_len: 50.0,
        mesh_res: 1.6,
        hinges: vec![],
    });
    p.pieces = pieces;
    p.seams = seams;
    p.chambers = chambers;
    p.name = "Shoulder Design 2".into();
    p
}

#[test]
#[ignore]
fn shoulder_cone_check() {
    let ctx = crate::tests::test_gpu().expect("headless GPU");
    let frames = envf("FRAMES", 600.0) as usize;
    let p1 = envf("P1", 20.0);
    for hc in env_list("HC", &[3.0]) {
        for wb in env_list("WB", &[6.0]) {
            let ws = envf("WS", 3.0);
            let cfg = ConeCfg {
                r: 5.5,
                x_center: 22.0,
                h_c: hc,
                k: envf("K", 3.0) as usize,
                each_w: [envf("WT", ws), envf("WPZ", ws), wb, envf("WMZ", ws)],
                wd_up: envf("WDU", 7.5),
                wd_lo: envf("WDL", 10.0),
                total_len: 58.0,
            };
            let p = build_cone_joint(&cfg);
            let mut line = format!("hc={hc} wb={wb} ws={ws} | {}", chain_header(&p));
            for (lab, ch) in [
                ("rest", 0),
                ("flex+", 2),
                ("flex-", 3),
                ("side+", 4),
                ("side-", 5),
            ] {
                let r = eval_chain(&ctx, &p, &[(1, p1), (ch, 50.0)], frames);
                line += &format!(
                    " | {lab} f{:+.1} s{:+.1} SF{:.2} x{}",
                    r.flex, r.side, r.sf, r.isect
                );
            }
            println!("{line}");
            if std::env::var("SAVE").is_ok() {
                crate::model::storage::save_project_file(
                    std::path::Path::new("/tmp/claude-1000/s/821008362068/scratchpad/cone.json"),
                    &p,
                )
                .unwrap();
            }
        }
    }
}

pub(crate) fn intersect_pairs(p: &InflatableProject) -> Vec<(String, String, usize)> {
    let s = InflatableSolver::new(p);
    let m = &s.mesh;
    let pos = &s.positions;
    let v = |i: usize| [pos[3 * i], pos[3 * i + 1], pos[3 * i + 2]];
    let sub = |a: [f64; 3], b: [f64; 3]| [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    let cross = |a: [f64; 3], b: [f64; 3]| {
        [
            a[1] * b[2] - a[2] * b[1],
            a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0],
        ]
    };
    let dot = |a: [f64; 3], b: [f64; 3]| a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    let mut tally: std::collections::BTreeMap<(String, String), usize> = Default::default();
    let nt = m.triangles.len() / 3;
    for ed in &m.cloth_edges {
        let (a, b) = (v(ed.v0), v(ed.v1));
        for t in 0..nt {
            let tri = [
                m.triangles[3 * t],
                m.triangles[3 * t + 1],
                m.triangles[3 * t + 2],
            ];
            if tri.iter().any(|&q| {
                m.weld_group[q] == m.weld_group[ed.v0] || m.weld_group[q] == m.weld_group[ed.v1]
            }) {
                continue;
            }
            let (p0, p1, p2) = (v(tri[0]), v(tri[1]), v(tri[2]));
            let n = cross(sub(p1, p0), sub(p2, p0));
            let da = dot(n, sub(a, p0));
            let db = dot(n, sub(b, p0));
            if da * db > 0.0 || (da - db).abs() < 1e-15 {
                continue;
            }
            let tt = da / (da - db);
            let x = [
                a[0] + tt * (b[0] - a[0]),
                a[1] + tt * (b[1] - a[1]),
                a[2] + tt * (b[2] - a[2]),
            ];
            let inside = [(p0, p1), (p1, p2), (p2, p0)]
                .iter()
                .all(|&(u, w)| dot(cross(sub(w, u), sub(x, u)), n) >= 0.0);
            if inside {
                let pa = p.pieces[m.vert_piece_idx[ed.v0]].id.clone();
                let pb = p.pieces[m.tri_piece_idx[t]].id.clone();
                *tally.entry((pa, pb)).or_default() += 1;
            }
        }
    }
    tally.into_iter().map(|((a, b), n)| (a, b, n)).collect()
}

#[test]
#[ignore]
fn shoulder_cone_isect() {
    let cfg = ConeCfg {
        r: 5.5,
        x_center: 22.0,
        h_c: envf("HC", 3.0),
        k: 3,
        each_w: [3.5, 3.5, 6.0, 3.5],
        wd_up: 7.5,
        wd_lo: 10.0,
        total_len: 58.0,
    };
    for (a, b, n) in intersect_pairs(&build_cone_joint(&cfg)) {
        println!("  {a} x {b}: {n}");
    }
}

fn dump_pose(
    ctx: &GpuContext,
    base: &InflatableProject,
    pressures: &[(i32, f64)],
    out: &str,
    label: &str,
) -> ChainResult {
    let mut p = base.clone();
    for ch in &mut p.chambers {
        ch.sealed = false;
        ch.pressure_kpa = pressures
            .iter()
            .find(|q| q.0 == ch.id)
            .map(|q| q.1)
            .unwrap_or(0.0);
    }
    p.sim_settings.true_time_dynamics = false;
    let mesh = InflatableSolver::new(&p).mesh;
    let (f0, s0) = axis_angles(&mesh, &p, &mesh.init_positions);
    let mut gpu = GpuInflatableSolver::new(ctx.clone(), &p);
    let vis = RenderVisualParams::default();
    for _ in 0..600 {
        gpu.step_sync(1.0 / 60.0, 36, 2, vis);
    }
    let t = gpu.get_telemetry();
    let snap = gpu.capture_field_snapshot(&p, 0);
    let (f, sd) = axis_angles(&mesh, &p, &snap.positions);
    let r = ChainResult {
        side_j: mid_yaw(&mesh, &p, &snap.positions) - mid_yaw(&mesh, &p, &mesh.init_positions),
        tip: tip_disp(&mesh, &p, &snap.positions),
        flex: f - f0,
        side: sd - s0,
        sf: t.overall_safety_factor,
        isect: t.intersection_count,
    };
    let mut s = format!(
        "# {label}|flex {:+.1}°, side {:+.1}°, SF {:.2}, intersections {}\n",
        r.flex, r.side, r.sf, r.isect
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
    std::fs::write(out, s).unwrap();
    r
}

#[test]
#[ignore]
fn shoulder_compare_dump() {
    let ctx = crate::tests::test_gpu().expect("headless GPU");
    let dir = std::env::var("SAVE_DIR").unwrap();
    let d1 = load("samples/shoulder_design1_series.json");
    let mut d2 = build_cone_joint(&ConeCfg {
        r: 5.5,
        x_center: 22.0,
        h_c: 3.0,
        k: 3,
        each_w: [3.5, 3.5, 6.0, 3.5],
        wd_up: 7.5,
        wd_lo: 10.0,
        total_len: 58.0,
    });
    d2.name = "Shoulder Design 2: One Joint, Four Pockets Around (Experimental)".into();
    d2.description = Some("Prox/dist tubes closed by 3 cm shallow cones meeting at a central pivot; four quadrant pockets (bottom C2 flex up, top C3 flex down, -z C4 side +, +z C5 side -) skinned by 3 truncated lens gores, separated by slack triangular dividers. C1 = main tubes.".into());
    crate::model::storage::save_project_file(
        std::path::Path::new("samples/shoulder_design2_cone.json"),
        &d2,
    )
    .unwrap();
    println!("design2: {}", chain_header(&d2));
    let cases1: [(&str, Vec<(i32, f64)>); 4] = [
        ("rest (C2=0, C3=0)", vec![(1, 20.0)]),
        ("flexion up (C2=50)", vec![(1, 20.0), (2, 50.0)]),
        ("side + (C3=50)", vec![(1, 20.0), (3, 50.0)]),
        ("both (C2=50, C3=50)", vec![(1, 20.0), (2, 50.0), (3, 50.0)]),
    ];
    for (i, (lab, pr)) in cases1.iter().enumerate() {
        let r = dump_pose(&ctx, &d1, pr, &format!("{dir}/d1_{i}.txt"), lab);
        println!(
            "d1 {lab}: flex {:+.1} side {:+.1} SF {:.2} x{}",
            r.flex, r.side, r.sf, r.isect
        );
    }
    let cases2: [(&str, Vec<(i32, f64)>); 5] = [
        ("rest (all pockets 0)", vec![(1, 20.0)]),
        ("flexion up (bottom C2=50)", vec![(1, 20.0), (2, 50.0)]),
        ("flexion down (top C3=50)", vec![(1, 20.0), (3, 50.0)]),
        ("side + (-z C4=50)", vec![(1, 20.0), (4, 50.0)]),
        ("side - (+z C5=50)", vec![(1, 20.0), (5, 50.0)]),
    ];
    for (i, (lab, pr)) in cases2.iter().enumerate() {
        let r = dump_pose(&ctx, &d2, pr, &format!("{dir}/d2_{i}.txt"), lab);
        println!(
            "d2 {lab}: flex {:+.1} side {:+.1} SF {:.2} x{}",
            r.flex, r.side, r.sf, r.isect
        );
    }
}

#[test]
#[ignore]
fn shoulder_spacing_sweep() {
    let ctx = crate::tests::test_gpu().expect("headless GPU");
    for x2 in env_list("X2", &[38.0, 36.5, 35.5]) {
        let cfg = shoulder_series(
            envf("BETA2", 12.0),
            envf("LW2", 6.0),
            2,
            envf("W2", 3.0),
            x2,
        );
        let p = build_chain(&cfg);
        let mid = p
            .pieces
            .iter()
            .find(|pc| pc.id == "arm_mid_tube_1")
            .unwrap();
        let ys: Vec<f64> = mid.vertices.iter().map(|v| v.y).collect();
        let mut line = format!(
            "x2={x2} spacing={:.1} | mid tube y {:.2}..{:.2} | {}",
            x2 - 24.5,
            ys.iter().cloned().fold(f64::INFINITY, f64::min),
            ys.iter().cloned().fold(f64::NEG_INFINITY, f64::max),
            chain_header(&p)
        );
        for (c2, c3) in [(0.0, 0.0), (0.0, 50.0), (50.0, 0.0), (50.0, 50.0)] {
            let r = eval_chain(&ctx, &p, &[(1, 20.0), (2, c2), (3, c3)], 600);
            line += &format!(
                " | ({c2:.0},{c3:.0}) f{:+.1} s{:+.1} sj{:+.1} tip({:.0},{:.0},{:+.1}) SF{:.2} x{}",
                r.flex, r.side, r.side_j, r.tip[0], r.tip[1], r.tip[2], r.sf, r.isect
            );
        }
        println!("{line}");
    }
}

#[test]
#[ignore]
fn shoulder_spacing_isect() {
    for x2 in env_list("X2", &[37.0]) {
        println!("x2={x2}");
        for (a, b, n) in intersect_pairs(&build_chain(&shoulder_series(12.0, 6.0, 2, 3.0, x2))) {
            println!("  {a} x {b}: {n}");
        }
    }
}

#[test]
#[ignore]
fn shoulder_design1_short_final() {
    let ctx = crate::tests::test_gpu().expect("headless GPU");
    let mut p = build_chain(&shoulder_series(15.0, 7.0, 2, 3.0, 36.5));
    p.name = "Shoulder Design 1 Short: Two Hinges in Series, 12 cm Apart (Flexion -20..+90, Side -5..+10)".into();
    p.description = Some("Two lens-bellows miter hinges 12 cm apart on a Ø11 cm 210D tube. Flexion hinge: 28° miter, 4 x 6 cm lenses, 3 cm hinge strip (C2). Side hinge rotated 90°: 15° miter, 2 x 3.5 cm lenses, 3 cm hinge strip (C3). C1 = main tubes.".into());
    println!("short: {}", chain_header(&p));
    crate::model::storage::save_project_file(
        std::path::Path::new("samples/shoulder_design1_series_12cm.json"),
        &p,
    )
    .unwrap();
    for p1 in [20.0, 50.0] {
        for (c2, c3) in [(0.0, 0.0), (0.0, 50.0), (50.0, 0.0), (50.0, 50.0)] {
            let r = eval_chain(&ctx, &p, &[(1, p1), (2, c2), (3, c3)], 600);
            println!(
                "  C1={p1} C2={c2} C3={c3}: flex {:+.1} side {:+.1} SF {:.2} x{}",
                r.flex, r.side, r.sf, r.isect
            );
        }
    }
}

#[test]
#[ignore]
fn shoulder_design1_flipped_final() {
    let ctx = crate::tests::test_gpu().expect("headless GPU");
    let mut p = build_chain(&shoulder_series_flipped(15.0, 7.0, 2, 3.0, 24.5, 12.0));
    p.name = "Shoulder Design 1 Flipped: Side Hinge Then Flexion Hinge, 12 cm Apart".into();
    p.description = Some("Side hinge (C3) proximal: 15° miter, 2 x 3.5 cm lenses, 3 cm hinge strip, rotated 90°. Flexion hinge (C2) 12 cm further out: 28° miter, 4 x 6 cm lenses, 3 cm hinge strip. C1 = main tubes.".into());
    println!("flipped: {}", chain_header(&p));
    crate::model::storage::save_project_file(
        std::path::Path::new("samples/shoulder_design1_series_12cm_flipped.json"),
        &p,
    )
    .unwrap();
    for (c2, c3) in [(0.0, 0.0), (0.0, 50.0), (50.0, 0.0), (50.0, 50.0)] {
        let r = eval_chain(&ctx, &p, &[(1, 50.0), (2, c2), (3, c3)], 600);
        println!(
            "  C1=50 C2={c2} C3={c3}: flex {:+.1} side joint {:+.1} tip z {:+.1} SF {:.2} x{}",
            r.flex, r.side_j, r.tip[2], r.sf, r.isect
        );
    }
}

/// Side hinge (C3), femur hinge (C2) 12 cm out, knee hinge (C4) `femur` cm further, foot `tibia` cm past the knee.
/// Rotated 180° about the leg axis so both pitch bellows push the leg down.
pub(crate) fn leg_cfg(femur: f64, tibia: f64) -> ChainCfg {
    let pitch = HingeCfg {
        phi_deg: 180.0,
        beta_deg: 28.0,
        n_lens: 4,
        lens_w: 24.0,
        strip_w: 3.0,
        chamber: 2,
        x_center: 36.5,
        name: "Femur",
    };
    ChainCfg {
        r: 5.5,
        back_deg: 115.0,
        seam_deg: 225.0,
        collar: 7.0,
        total_len: 36.5 + femur + tibia,
        mesh_res: 1.6,
        hinges: vec![
            HingeCfg {
                phi_deg: 270.0,
                beta_deg: 15.0,
                n_lens: 2,
                lens_w: 7.0,
                strip_w: 3.0,
                chamber: 3,
                x_center: 24.5,
                name: "Coxa",
            },
            pitch.clone(),
            HingeCfg {
                chamber: 4,
                x_center: 36.5 + femur,
                name: "Knee",
                ..pitch
            },
        ],
    }
}

/// Adds a high-friction rubber grip bootie to the leg foot: applies the `rubber-grip-patch`
/// material override to `arm_tip_cap` and (when `cuff_cm > 0.5`) splits the distal `cuff_cm`
/// of `arm_dist_tube` into a continuous (`JoinedFold`) rubberized `arm_foot_cuff` band so
/// angled heel/toe landings also grip the floor cleanly without double-layer cloth overlap.
pub(crate) fn add_rubber_foot_patch(
    p: &mut InflatableProject,
    cuff_cm: f64,
    mu_override: Option<f64>,
) {
    let mut rubber = fabric_presets()
        .into_iter()
        .find(|m| m.id == "rubber-grip-patch")
        .expect("rubber-grip-patch preset");
    if let Some(mu) = mu_override {
        rubber.contact_friction = Some(mu);
    }
    if let Some(tip) = p.pieces.iter_mut().find(|pc| pc.id == "arm_tip_cap") {
        tip.name = "Foot Rubber Cap".into();
        tip.material_override = Some(rubber.clone());
    }
    if cuff_cm <= 0.5 || p.pieces.iter().any(|pc| pc.id == "arm_foot_cuff") {
        return;
    }
    let Some(dist_idx) = p.pieces.iter().position(|pc| pc.id == "arm_dist_tube") else {
        return;
    };
    let (c, len_old, dist_oy, cuff_init3d) = {
        let dist = &p.pieces[dist_idx];
        let x_max = dist.vertices.iter().map(|v| v.x).fold(0.0_f64, f64::max);
        let y_max = dist
            .vertices
            .iter()
            .map(|v| v.y)
            .fold(f64::NEG_INFINITY, f64::max);
        let init3d = dist.init3d.clone().map(|h| match h {
            Init3DHint::CylinderX {
                radius_cm,
                origin_cm,
                angle_offset_rad,
                x_sign,
                normal_outward,
                wrap_y,
            } => Init3DHint::CylinderX {
                radius_cm,
                origin_cm: [
                    origin_cm[0] + (y_max - cuff_cm) * (x_sign as f64),
                    origin_cm[1],
                    origin_cm[2],
                ],
                angle_offset_rad,
                x_sign,
                normal_outward,
                wrap_y,
            },
            other => other,
        });
        (x_max, y_max, dist.offset_y, init3d)
    };
    if len_old - cuff_cm < 4.0 {
        return;
    }
    // Shorten `arm_dist_tube` distal edge (tip_c, tip_0) from `len_old` to `len_old - cuff_cm`.
    for v in &mut p.pieces[dist_idx].vertices {
        if (v.y - len_old).abs() < 1e-4 {
            v.y = len_old - cuff_cm;
        }
    }
    let mut cuff = create_rectangle_piece(
        Some("arm_foot_cuff"),
        "Foot Rubber Cuff",
        c,
        cuff_cm,
        0.0,
        dist_oy + (len_old - cuff_cm) + 4.0,
        Some(1),
        None,
    );
    cuff.init3d = cuff_init3d;
    cuff.material_override = Some(rubber);
    p.pieces.push(cuff);

    // Re-route `s_tip_cap` from `arm_dist_tube` to `arm_foot_cuff` side 2, and stitch
    // `arm_dist_tube` distal edge to `arm_foot_cuff` side 0 (`JoinedFold` = continuous tube).
    let mut dist_tip_side = None;
    for seam in &mut p.seams {
        if seam.id == "s_tip_cap" {
            for m in &mut seam.members {
                if m.piece_id == "arm_dist_tube" {
                    dist_tip_side = m.side_index;
                    m.piece_id = "arm_foot_cuff".into();
                    m.side_index = Some(2);
                    m.reverse = false;
                }
            }
        }
    }
    let push_seam = |seams: &mut Vec<Seam>,
                     id: String,
                     name: String,
                     members: Vec<SeamMember>,
                     cons: SeamConstruction| {
        let color = SEAM_COLORS[seams.len() % SEAM_COLORS.len()].to_string();
        seams.push(Seam {
            id,
            name,
            members,
            lock_length: false,
            color,
            fold_hint: SeamFoldHint::Auto,
            construction: cons,
            symmetry: crate::model::types::SeamSymmetryMode::Off,
        });
    };
    push_seam(
        &mut p.seams,
        "s_foot_cuff_long".into(),
        "Foot Rubber Cuff Cylinder Seam".into(),
        vec![
            mem("arm_foot_cuff", 1, false),
            mem("arm_foot_cuff", 3, true),
        ],
        SeamConstruction::Auto,
    );
    if let Some(side) = dist_tip_side {
        push_seam(
            &mut p.seams,
            "s_dist_foot_cuff".into(),
            "Distal Tube-to-Foot Cuff Seam".into(),
            vec![
                mem("arm_dist_tube", side, false),
                mem("arm_foot_cuff", 0, true),
            ],
            SeamConstruction::Auto,
        );
    }
}

pub(crate) fn build_leg(femur: f64, tibia: f64, leg_kg: f64, floor_cm: f64) -> InflatableProject {
    let mut p = build_chain(&leg_cfg(femur, tibia));
    let cuff_cm = envf("CUFF_CM", 6.0);
    let mu_opt = std::env::var("FOOT_MU")
        .ok()
        .and_then(|s| s.parse::<f64>().ok());
    add_rubber_foot_patch(&mut p, cuff_cm, mu_opt);
    let c = 2.0 * PI * 5.5;
    p.name = format!("Leg: 3 Joints (Coxa, Femur, Knee), Femur {femur:.0} cm, Tibia {tibia:.0} cm");
    p.description = Some(format!(
        "Single leg of a 4-legged robot with a high-friction rubber grip foot patch (μ=1.1 on the foot cap and 6 cm distal cuff). Coxa hinge (C3) yaws the leg; femur (C2) and knee (C4) hinges share the pitch axis and bend the leg down when inflated. C1 = main tubes. The collar is the hip mount: it slides vertically only (body held upright by the other 3 legs) and carries {leg_kg:.1} kg (1/4 of the body)."
    ));
    p.weights = vec![MountedWeight {
        id: "body_share".into(),
        name: format!("Body Share {leg_kg:.1} kg"),
        piece_id: "arm_root_collar".into(),
        x: 0.5 * c,
        y: 3.5,
        radius_cm: 30.0,
        mass_kg: leg_kg,
        enabled: leg_kg > 0.0,
    }];
    p.sim_settings.floor_enabled = true;
    p.sim_settings.floor_offset_cm = floor_cm;
    p.sim_settings.base_vertical_slider = true;
    p.sim_settings.mount_pitch_deg = envf("MOUNT", 0.0);
    if p.sim_settings.mount_pitch_deg != 0.0 {
        p.name += &format!(", Mounted {:.0}° Down", -p.sim_settings.mount_pitch_deg);
    }
    p
}

pub(crate) struct LegResult {
    pub femur0: f64,
    pub tibia0: f64,
    pub low0: f64,
    pub hip_h: f64,
    pub reach: f64,
    pub gap0: f64,
    pub drop: f64,
    pub rate: f64,
    pub gap: f64,
    pub tibia: f64,
    pub femur: f64,
    pub sf: f64,
    pub isect: usize,
}

/// Phase 1: hip locked, joints inflate until the foot finds the floor. Phase 2: hip released onto the leg.
pub(crate) fn leg_eval(
    ctx: &GpuContext,
    base: &InflatableProject,
    pr: &[(i32, f64)],
    f1: usize,
    f2: usize,
    dump: Option<(&str, &str)>,
) -> LegResult {
    let mut p = base.clone();
    for ch in &mut p.chambers {
        ch.sealed = false;
        ch.pressure_kpa = pr.iter().find(|q| q.0 == ch.id).map(|q| q.1).unwrap_or(0.0);
    }
    p.sim_settings.true_time_dynamics = false;
    let mesh = InflatableSolver::new(&p).mesh;
    let collar = p
        .pieces
        .iter()
        .position(|q| q.id == "arm_root_collar")
        .unwrap();
    let cv: Vec<usize> = (0..mesh.num_vertices)
        .filter(|&v| mesh.vert_piece_idx[v] == collar)
        .collect();
    let hip =
        |pos: &[f64]| 100.0 * cv.iter().map(|&v| pos[3 * v + 1]).sum::<f64>() / cv.len() as f64;
    let low = |pos: &[f64]| {
        100.0
            * (0..mesh.num_vertices)
                .map(|v| pos[3 * v + 1])
                .fold(f64::INFINITY, f64::min)
    };
    let (pf0, _) = axis_angles(&mesh, &p, &mesh.init_positions);
    let mut gpu = GpuInflatableSolver::new(ctx.clone(), &p);
    gpu.set_ogc_bounds_enabled(envf("OGC", 1.0) > 0.5);
    let vis = RenderVisualParams::default();
    let mut locked = p.clone();
    locked.sim_settings.base_vertical_slider = false;
    gpu.update_live_parameters(&locked);
    let pitch = |q: &[f64]| {
        piece_axis(&mesh, &p, q, "arm_mid_tube_2")[1]
            .asin()
            .to_degrees()
    };
    let diag = std::env::var("DIAG").is_ok();
    for i in 0..f1 {
        gpu.step_sync(1.0 / 60.0, 36, 2, vis);
        if diag && (i + 1) % 300 == 0 {
            let q = gpu.readback_positions();
            println!(
                "  phase1 frame {}: femur {:+.1} tibia {:+.1}",
                i + 1,
                pitch(&q) - pitch(&mesh.init_positions),
                axis_angles(&mesh, &p, &q).0 - pf0
            );
        }
    }
    let pos1 = gpu.readback_positions();
    gpu.floor_y = 0.01 * low(&pos1) - 0.003;
    let floor = 100.0 * gpu.floor_y;
    let (h0, gap0) = (hip(&pos1), low(&pos1) - floor);
    let (femur0, tibia0) = (
        pitch(&pos1) - pitch(&mesh.init_positions),
        axis_angles(&mesh, &p, &pos1).0 - pf0,
    );
    gpu.update_live_parameters(&p);
    let mut hist = Vec::new();
    for _ in 0..f2 {
        gpu.step_sync(1.0 / 60.0, 36, 2, vis);
        hist.push(hip(&gpu.readback_positions()));
    }
    let pos = gpu.readback_positions();
    if std::env::var("DIAG").is_ok() {
        for (id, f) in net_pressure_force(&mesh, &p, &pos) {
            println!(
                "  net pressure force C{id}: ({:+.1}, {:+.1}, {:+.1}) N",
                f[0], f[1], f[2]
            );
        }
    }
    let t = gpu.get_telemetry();
    let n = hist.len();
    let rate = if n > 60 {
        hist[n - 1] - hist[n - 61]
    } else {
        0.0
    };
    let (tb, _) = axis_angles(&mesh, &p, &pos);
    let femur = pitch(&pos) - pitch(&mesh.init_positions);
    let r = LegResult {
        femur0,
        tibia0,
        low0: low(&pos1),
        hip_h: hist[n - 1] - floor,
        femur,
        reach: h0 - hip(&mesh.init_positions),
        gap0,
        drop: hist[n - 1] - h0,
        rate,
        gap: low(&pos) - floor,
        tibia: tb - pf0,
        sf: t.overall_safety_factor,
        isect: t.intersection_count,
    };
    if let Some((out, label)) = dump {
        let snap = gpu.capture_field_snapshot(&p, 0);
        let mut s = format!(
            "# {label}|hip {:+.1} cm after load, SF {:.2}, intersections {}|floor {floor:.2}\n",
            r.drop, r.sf, r.isect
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
        std::fs::write(out, s).unwrap();
    }
    r
}

/// Net pressure force (N) per chamber as the solver applies it, at positions `x`.
fn net_pressure_force(
    mesh: &crate::sim::mesher::SimMesh,
    p: &InflatableProject,
    x: &[f64],
) -> Vec<(i32, [f64; 3])> {
    p.chambers
        .iter()
        .map(|ch| {
            let mut net = [0.0; 3];
            for t in 0..mesh.num_triangles {
                let sgn = f64::from(u8::from(mesh.tri_chamber_in[t] == ch.id))
                    - f64::from(u8::from(mesh.tri_chamber_out[t] == ch.id));
                if sgn == 0.0 {
                    continue;
                }
                let (a, b, c) = (
                    mesh.triangles[3 * t] * 3,
                    mesh.triangles[3 * t + 1] * 3,
                    mesh.triangles[3 * t + 2] * 3,
                );
                let u = [x[b] - x[a], x[b + 1] - x[a + 1], x[b + 2] - x[a + 2]];
                let v = [x[c] - x[a], x[c + 1] - x[a + 1], x[c + 2] - x[a + 2]];
                let n = [
                    u[1] * v[2] - u[2] * v[1],
                    u[2] * v[0] - u[0] * v[2],
                    u[0] * v[1] - u[1] * v[0],
                ];
                for k in 0..3 {
                    net[k] += 0.5 * sgn * n[k] * ch.pressure_kpa * 1e3;
                }
            }
            (ch.id, net)
        })
        .collect()
}

fn leg_line(r: &LegResult) -> String {
    format!(
        "pose femur {:+.0}° tibia {:+.0}° | hip drop {:+.1} cm (last s {:+.2}) -> hip {:.1} cm above floor | femur {:+.0}° tibia {:+.0}° | SF {:.2} x{}",
        r.femur0, r.tibia0, r.drop, r.rate, r.hip_h, r.femur, r.tibia, r.sf, r.isect
    )
}

#[test]
#[ignore]
fn leg_build_check() {
    let p = match std::env::var("FILE") {
        Ok(f) => load(&f),
        Err(_) => build_leg(
            envf("FEMUR", 20.0),
            envf("TIBIA", 25.0),
            2.0,
            envf("FLOOR", 30.0),
        ),
    };
    println!("leg: {}", chain_header(&p));
    let mesh = InflatableSolver::new(&p).mesh;
    let x = &mesh.init_positions;
    for ch in &p.chambers {
        let mut net = [0.0; 3];
        for t in 0..mesh.num_triangles {
            let sgn = f64::from(u8::from(mesh.tri_chamber_in[t] == ch.id))
                - f64::from(u8::from(mesh.tri_chamber_out[t] == ch.id));
            if sgn == 0.0 {
                continue;
            }
            let (a, b, c) = (
                mesh.triangles[3 * t] * 3,
                mesh.triangles[3 * t + 1] * 3,
                mesh.triangles[3 * t + 2] * 3,
            );
            let u = [x[b] - x[a], x[b + 1] - x[a + 1], x[b + 2] - x[a + 2]];
            let v = [x[c] - x[a], x[c + 1] - x[a + 1], x[c + 2] - x[a + 2]];
            let n = [
                u[1] * v[2] - u[2] * v[1],
                u[2] * v[0] - u[0] * v[2],
                u[0] * v[1] - u[1] * v[0],
            ];
            for k in 0..3 {
                net[k] += 0.5 * sgn * n[k];
            }
        }
        println!(
            "  solver net pressure area, chamber {}: ({:+.1}, {:+.1}, {:+.1}) cm2",
            ch.id,
            net[0] * 1e4,
            net[1] * 1e4,
            net[2] * 1e4
        );
    }
    for cs in &mesh.chamber_surfaces {
        let (mut net, mut area) = ([0.0; 3], 0.0);
        for t in cs.triangles.chunks(3) {
            let (a, b, c) = (t[0] * 3, t[1] * 3, t[2] * 3);
            let u = [x[b] - x[a], x[b + 1] - x[a + 1], x[b + 2] - x[a + 2]];
            let v = [x[c] - x[a], x[c + 1] - x[a + 1], x[c + 2] - x[a + 2]];
            let n = [
                u[1] * v[2] - u[2] * v[1],
                u[2] * v[0] - u[0] * v[2],
                u[0] * v[1] - u[1] * v[0],
            ];
            for k in 0..3 {
                net[k] += 0.5 * n[k];
            }
            area += 0.5 * (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
        }
        println!(
            "  chamber {}: tris {} area {:.0} cm2, net area vector ({:+.1}, {:+.1}, {:+.1}) cm2",
            cs.chamber_id,
            cs.triangles.len() / 3,
            area * 1e4,
            net[0] * 1e4,
            net[1] * 1e4,
            net[2] * 1e4
        );
    }
    for (a, b, n) in intersect_pairs(&p) {
        println!("  {a} x {b}: {n}");
    }
}

#[test]
#[ignore]
fn leg_single() {
    let ctx = crate::tests::test_gpu().expect("headless GPU");
    for kg in env_list("KG", &[2.0]) {
        for c2 in env_list("C2", &[35.0]) {
            for c4 in env_list("C4", &[50.0]) {
                let p = build_leg(
                    envf("FEMUR", 20.0),
                    envf("TIBIA", 25.0),
                    kg,
                    envf("FLOOR", 150.0),
                );
                let r = leg_eval(
                    &ctx,
                    &p,
                    &[(1, envf("P1", 20.0)), (2, c2), (4, c4)],
                    envf("F1", 600.0) as usize,
                    envf("F2", 900.0) as usize,
                    None,
                );
                println!("C2={c2} C4={c4} kg={kg} | {}", leg_line(&r));
            }
        }
    }
}

#[test]
#[ignore]
fn leg_final() {
    let ctx = crate::tests::test_gpu().expect("headless GPU");
    let dir = std::env::var("SAVE_DIR").unwrap();
    let (femur, tibia) = (envf("FEMUR", 20.0), envf("TIBIA", 25.0));
    let poses: Vec<(f64, f64, f64)> = std::env::var("POSES")
        .unwrap()
        .split(',')
        .map(|c| {
            let v: Vec<f64> = c.split(':').map(|x| x.parse().unwrap()).collect();
            (v[0], v[1], v[2])
        })
        .collect();
    for (i, &(c2, c4, kg)) in poses.iter().enumerate() {
        let p = build_leg(femur, tibia, kg, 150.0);
        let lab = format!(
            "femur C2={c2:.0}, knee C4={c4:.0} kPa, {kg:.0} kg per leg ({:.0} kg body)",
            4.0 * kg
        );
        let pre = std::env::var("PREFIX").unwrap_or("leg".into());
        let r = leg_eval(
            &ctx,
            &p,
            &[(1, 20.0), (2, c2), (4, c4)],
            450,
            600,
            Some((&format!("{dir}/{pre}_{i}.txt"), &lab)),
        );
        println!("{lab} | {}", leg_line(&r));
    }
    let (c2, c4, kg) = poses[0];
    let mut p = build_leg(femur, tibia, kg, 0.0);
    let mesh = InflatableSolver::new(&p).mesh;
    let min_y = 100.0
        * (0..mesh.num_vertices)
            .map(|v| mesh.init_positions[3 * v + 1])
            .fold(f64::INFINITY, f64::min);
    let r = leg_eval(
        &ctx,
        &build_leg(femur, tibia, kg, 150.0),
        &[(1, 20.0), (2, c2), (4, c4)],
        450,
        1,
        None,
    );
    p.sim_settings.floor_offset_cm = (min_y - r.low0 - 0.1).max(0.0);
    for ch in &mut p.chambers {
        ch.pressure_kpa = match ch.id {
            1 => 20.0,
            2 => c2,
            4 => c4,
            _ => 0.0,
        };
    }
    let sample = std::env::var("SAMPLE").unwrap_or("samples/leg_3joint_quadruped.json".into());
    crate::model::storage::save_project_file(std::path::Path::new(&sample), &p).unwrap();
    println!(
        "saved, floor offset {:.1} cm",
        p.sim_settings.floor_offset_cm
    );
}

#[test]
#[ignore]
fn isect_color_mode_matches_cpu() {
    let ctx = crate::tests::test_gpu().expect("headless GPU");
    let mut p = build_leg(20.0, 25.0, 1.0, 150.0);
    for ch in &mut p.chambers {
        ch.sealed = false;
        ch.pressure_kpa = match ch.id {
            1 => 20.0,
            2 => 50.0,
            4 => 50.0,
            _ => 0.0,
        };
    }
    let mesh = InflatableSolver::new(&p).mesh;
    let mut gpu = GpuInflatableSolver::new(ctx, &p);
    let vis = RenderVisualParams {
        color_mode: 4,
        ..Default::default()
    };
    for _ in 0..envf("FRAMES", 600.0) as usize {
        gpu.step_sync(1.0 / 60.0, 36, 2, vis);
    }
    gpu.refresh_render_buffers(vis);
    let cols = gpu.readback_render_colors();
    let gpu_hit: Vec<bool> = cols.iter().map(|c| c[1] < 0.1 && c[0] > 0.9).collect();
    let cpu_hit = InflatableSolver::mesh_intersection_vertex_flags(
        &mesh,
        &p.material,
        &gpu.readback_positions(),
    );
    let (ng, nc) = (
        gpu_hit.iter().filter(|&&b| b).count(),
        cpu_hit.iter().filter(|&&b| b).count(),
    );
    let both = gpu_hit
        .iter()
        .zip(&cpu_hit)
        .filter(|(a, b)| **a && **b)
        .count();
    println!(
        "telemetry hits {} | GPU flagged verts {ng} | CPU flagged verts {nc} | both {both}",
        gpu.get_telemetry().intersection_count
    );
    assert!(
        nc == 0 || both * 2 >= nc.min(ng),
        "GPU and CPU flags disagree"
    );
    assert_eq!(ng > 0, gpu.get_telemetry().intersection_count > 0);
}

#[test]
#[ignore]
fn leg_mount_check() {
    let p = build_leg(20.0, 25.0, 2.0, 150.0);
    let mesh = InflatableSolver::new(&p).mesh;
    let x = &mesh.init_positions;
    for id in ["arm_root_collar", "arm_tip_cap"] {
        let pi = p.pieces.iter().position(|q| q.id == id).unwrap();
        let vs: Vec<usize> = (0..mesh.num_vertices)
            .filter(|&v| mesh.vert_piece_idx[v] == pi)
            .collect();
        let c: Vec<f64> = (0..3)
            .map(|k| vs.iter().map(|&v| 100.0 * x[3 * v + k]).sum::<f64>() / vs.len() as f64)
            .collect();
        println!("{id}: ({:.1}, {:.1}, {:.1}) cm", c[0], c[1], c[2]);
    }
}

#[test]
#[ignore]
fn leg_bellows_volumes() {
    let ctx = crate::tests::test_gpu().expect("headless GPU");
    let base = build_leg(20.0, 25.0, 2.0, 150.0);
    for (c2, c3, c4) in [
        (0.0, 0.0, 0.0),
        (20.0, 20.0, 20.0),
        (35.0, 35.0, 35.0),
        (50.0, 50.0, 50.0),
    ] {
        let mut p = base.clone();
        for ch in &mut p.chambers {
            ch.sealed = false;
            ch.pressure_kpa = match ch.id {
                1 => 20.0,
                2 => c2,
                3 => c3,
                4 => c4,
                _ => 0.0,
            };
        }
        let mut gpu = GpuInflatableSolver::new(ctx.clone(), &p);
        for _ in 0..450 {
            gpu.step_sync(1.0 / 60.0, 36, 2, RenderVisualParams::default());
        }
        let t = gpu.get_telemetry();
        let mut v: Vec<_> = t
            .volumes
            .iter()
            .map(|c| (c.chamber_id, c.volume_liters, c.pressure_kpa))
            .collect();
        v.sort_by_key(|c| c.0);
        println!(
            "bellows at {c2:.0} kPa: {}",
            v.iter()
                .map(|(id, l, kpa)| format!("C{id} {l:.3} L @ {kpa:.1} kPa"))
                .collect::<Vec<_>>()
                .join(" | ")
        );
    }
}

#[test]
#[ignore]
fn leg_sample_as_app() {
    let ctx = crate::tests::test_gpu().expect("headless GPU");
    let path = std::env::var("FILE").unwrap_or("samples/leg_3joint_quadruped.json".into());
    let p = load(&path);
    let mesh = InflatableSolver::new(&p).mesh;
    let collar = p
        .pieces
        .iter()
        .position(|q| q.id == "arm_root_collar")
        .unwrap();
    let tip = p.pieces.iter().position(|q| q.id == "arm_tip_cap").unwrap();
    let cv: Vec<usize> = (0..mesh.num_vertices)
        .filter(|&v| mesh.vert_piece_idx[v] == collar)
        .collect();
    let tv: Vec<usize> = (0..mesh.num_vertices)
        .filter(|&v| mesh.vert_piece_idx[v] == tip)
        .collect();
    let mut gpu = GpuInflatableSolver::new(ctx, &p);
    if std::env::var("VBD").is_ok() {
        gpu.set_use_vbd(true);
    }
    println!(
        "pressures {:?} | weights {:?} | slider {} floor_offset {:?} | floor_y {:.1} cm",
        p.chambers
            .iter()
            .map(|c| (c.id, c.pressure_kpa, c.sealed))
            .collect::<Vec<_>>(),
        p.weights
            .iter()
            .map(|w| (w.mass_kg, w.enabled))
            .collect::<Vec<_>>(),
        p.sim_settings.base_vertical_slider,
        p.sim_settings.floor_offset_cm,
        100.0 * gpu.floor_y
    );
    let mut first_touch_x = None;
    for f in 0..envf("FRAMES", 900.0) as usize {
        gpu.step_sync(1.0 / 60.0, 36, 2, RenderVisualParams::default());
        if (f + 1) % 150 == 0 {
            let pos = gpu.readback_positions();
            let hip = 100.0 * cv.iter().map(|&v| pos[3 * v + 1]).sum::<f64>() / cv.len() as f64;
            let foot_x = 100.0 * tv.iter().map(|&v| pos[3 * v]).sum::<f64>() / tv.len() as f64;
            let foot_z = 100.0 * tv.iter().map(|&v| pos[3 * v + 2]).sum::<f64>() / tv.len() as f64;
            let low = 100.0
                * (0..mesh.num_vertices)
                    .map(|v| pos[3 * v + 1])
                    .fold(f64::INFINITY, f64::min);
            let mut on_floor: std::collections::BTreeMap<&str, usize> =
                std::collections::BTreeMap::new();
            for v in 0..mesh.num_vertices {
                if pos[3 * v + 1] <= gpu.floor_y + 0.003 {
                    *on_floor
                        .entry(&p.pieces[mesh.vert_piece_idx[v]].id)
                        .or_default() += 1;
                }
            }
            if !on_floor.is_empty() && first_touch_x.is_none() {
                first_touch_x = Some(foot_x);
            }
            let slip = first_touch_x.map_or(0.0, |x0| foot_x - x0);
            let pieces_s = on_floor
                .iter()
                .map(|(k, n)| format!("{k}:{n}"))
                .collect::<Vec<_>>()
                .join(",");
            let t = gpu.get_telemetry();
            println!(
                "  t={:4.1}s hip {:5.1} cm (h={:4.1}) | foot x={:+5.1} (dx={:+5.1}) z={:+4.1} | gap {:.1} | SF {:.2} x{} | floor=[{pieces_s}]",
                (f + 1) as f64 / 60.0,
                hip,
                hip - 100.0 * gpu.floor_y,
                foot_x,
                slip,
                foot_z,
                low - 100.0 * gpu.floor_y,
                t.overall_safety_factor,
                t.intersection_count
            );
            if t.intersection_count > 0 && std::env::var("ISECT_PAIRS").is_ok() {
                let flags =
                    InflatableSolver::mesh_intersection_vertex_flags(&mesh, &p.material, &pos);
                let mut by_piece: std::collections::BTreeMap<&str, usize> =
                    std::collections::BTreeMap::new();
                for (v, &hit) in flags.iter().enumerate() {
                    if hit {
                        *by_piece
                            .entry(&p.pieces[mesh.vert_piece_idx[v]].id)
                            .or_default() += 1;
                    }
                }
                println!("    isect verts: {:?}", by_piece);
            }
        }
    }
}

/// Hip-rise diagnosis: free slider, no floor; toggles via env GRAV, CONTACT, KG, C2, C4, SLIDER_FROM (frame).
#[test]
#[ignore]
fn leg_float_diag() {
    let ctx = crate::tests::test_gpu().expect("headless GPU");
    let mut p = build_leg(20.0, 25.0, envf("KG", 0.0), 300.0);
    for ch in &mut p.chambers {
        ch.sealed = false;
        ch.pressure_kpa = match ch.id {
            1 => envf("P1", 20.0),
            2 => envf("C2", 50.0),
            4 => envf("C4", 50.0),
            _ => 0.0,
        };
    }
    p.sim_settings.gravity_enabled = envf("GRAV", 1.0) > 0.5;
    p.sim_settings.contact_enabled = envf("CONTACT", 1.0) > 0.5;
    let mesh = InflatableSolver::new(&p).mesh;
    let collar = p
        .pieces
        .iter()
        .position(|q| q.id == "arm_root_collar")
        .unwrap();
    let cv: Vec<usize> = (0..mesh.num_vertices)
        .filter(|&v| mesh.vert_piece_idx[v] == collar)
        .collect();
    let mut gpu = GpuInflatableSolver::new(ctx, &p);
    if std::env::var("VBD").is_ok() {
        gpu.set_use_vbd(true);
    }
    let mut locked = p.clone();
    locked.sim_settings.base_vertical_slider = false;
    let from = envf("SLIDER_FROM", 450.0) as usize;
    gpu.update_live_parameters(&locked);
    let com = |pos: &[f64]| {
        100.0 * (0..mesh.num_vertices).map(|v| pos[3 * v + 1]).sum::<f64>()
            / mesh.num_vertices as f64
    };
    for f in 0..envf("FRAMES", 1050.0) as usize {
        if f == from {
            gpu.update_live_parameters(&p);
        }
        gpu.step_sync(1.0 / 60.0, 36, 2, RenderVisualParams::default());
        if (f + 1) % 75 == 0 {
            let pos = gpu.readback_positions();
            let hip = 100.0 * cv.iter().map(|&v| pos[3 * v + 1]).sum::<f64>() / cv.len() as f64;
            let fy: f64 = net_pressure_force(&mesh, &p, &pos)
                .iter()
                .map(|f| f.1[1])
                .sum();
            println!(
                "  f{} hip {hip:.2} cm | vertex-mean y {:.2} cm | net pressure Fy {fy:+.2} N | x{}",
                f + 1,
                com(&pos),
                gpu.get_telemetry().intersection_count
            );
        }
    }
}

/// Free-floating leg (no base), gravity off: centroid must not drift.
#[test]
#[ignore]
fn leg_free_float_com() {
    let ctx = crate::tests::test_gpu().expect("headless GPU");
    let mut p = build_leg(20.0, 25.0, 0.0, 300.0);
    for ch in &mut p.chambers {
        ch.sealed = false;
        ch.pressure_kpa = match ch.id {
            1 => 20.0,
            2 => envf("C2", 50.0),
            4 => envf("C4", 50.0),
            _ => 0.0,
        };
    }
    p.sim_settings.gravity_enabled = false;
    p.sim_settings.base_vertical_slider = false;
    p.sim_settings.stabilize_base = false;
    p.sim_settings.floor_enabled = false;
    p.sim_settings.contact_enabled = envf("CONTACT", 1.0) > 0.5;
    for pc in &mut p.pieces {
        pc.is_base = None;
    }
    let mesh = InflatableSolver::new(&p).mesh;
    let cpu_mode = std::env::var("CPU").is_ok();
    let mut cpu = InflatableSolver::new(&p);
    let mut gpu = GpuInflatableSolver::new(ctx, &p);
    if std::env::var("VBD").is_ok() {
        gpu.set_use_vbd(true);
        let iters = envf("VBD_ITERS", 3.0) as usize;
        if iters != 3 {
            gpu.set_vbd_config(crate::sim::VbdGpuConfig {
                iterations: iters,
                ..Default::default()
            });
        }
    }
    gpu.set_ogc_bounds_enabled(envf("OGC", 1.0) > 0.5);
    let x0 = &mesh.init_positions;
    let mut m = vec![0.0; mesh.num_vertices];
    for t in mesh.triangles.chunks(3) {
        let (a, b, cc) = (t[0] * 3, t[1] * 3, t[2] * 3);
        let u = [x0[b] - x0[a], x0[b + 1] - x0[a + 1], x0[b + 2] - x0[a + 2]];
        let v = [
            x0[cc] - x0[a],
            x0[cc + 1] - x0[a + 1],
            x0[cc + 2] - x0[a + 2],
        ];
        let ar = 0.5
            * ((u[1] * v[2] - u[2] * v[1]).powi(2)
                + (u[2] * v[0] - u[0] * v[2]).powi(2)
                + (u[0] * v[1] - u[1] * v[0]).powi(2))
            .sqrt();
        for &i in t {
            m[i] += ar / 3.0;
        }
    }
    let mt: f64 = m.iter().sum();
    let c = |pos: &[f64], k: usize| {
        100.0
            * (0..mesh.num_vertices)
                .map(|v| m[v] * pos[3 * v + k])
                .sum::<f64>()
            / mt
    };
    let p0 = gpu.readback_positions();
    println!(
        "start centroid ({:.2}, {:.2}, {:.2})",
        c(&p0, 0),
        c(&p0, 1),
        c(&p0, 2)
    );
    for f in 0..envf("FRAMES", 900.0) as usize {
        if cpu_mode {
            cpu.step(1.0 / 60.0, 36, 2);
        } else {
            gpu.step_sync(1.0 / 60.0, 36, 2, RenderVisualParams::default());
        }
        if (f + 1) % 150 == 0 {
            let pos = if cpu_mode {
                cpu.positions.clone()
            } else {
                gpu.readback_positions()
            };
            let fp = net_pressure_force(&mesh, &p, &pos);
            let fs: Vec<f64> = (0..3).map(|k| fp.iter().map(|f| f.1[k]).sum()).collect();
            let t = if cpu_mode {
                cpu.get_telemetry()
            } else {
                gpu.get_telemetry()
            };
            println!(
                "  f{} area-weighted centroid ({:.2}, {:.2}, {:.2}) | net pressure F ({:+.2}, {:+.2}, {:+.2}) N | x{} bt={}",
                f + 1,
                c(&pos, 0),
                c(&pos, 1),
                c(&pos, 2),
                fs[0],
                fs[1],
                fs[2],
                t.intersection_count,
                t.backtrack_count
            );
        }
    }
}
