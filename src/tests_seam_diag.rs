use std::collections::HashSet;
use std::io::Write;
use std::time::Instant;

use crate::model::storage::parse_project_json;
use crate::model::types::*;
use crate::sim::solver::newton_ipc::dense;
use crate::sim::{InflatableSolver, SolverMethod};

fn jacobi_eigen_3x3(mut a: [[f64; 3]; 3]) -> ([f64; 3], [[f64; 3]; 3]) {
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..32 {
        let mut p = 0;
        let mut q = 1;
        let mut max_v = a[0][1].abs();
        for (i, j) in [(0, 2), (1, 2)] {
            if a[i][j].abs() > max_v {
                max_v = a[i][j].abs();
                p = i;
                q = j;
            }
        }
        if max_v < 1e-14 {
            break;
        }
        let tau = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
        let t = if tau >= 0.0 {
            1.0 / (tau + (1.0 + tau * tau).sqrt())
        } else {
            -1.0 / (-tau + (1.0 + tau * tau).sqrt())
        };
        let c = 1.0 / (1.0 + t * t).sqrt();
        let s = t * c;
        let app = a[p][p];
        let aqq = a[q][q];
        let apq = a[p][q];
        a[p][p] = app - t * apq;
        a[q][q] = aqq + t * apq;
        a[p][q] = 0.0;
        a[q][p] = 0.0;
        for r in 0..3 {
            if r != p && r != q {
                let arp = a[r][p];
                let arq = a[r][q];
                a[r][p] = c * arp - s * arq;
                a[p][r] = a[r][p];
                a[r][q] = s * arp + c * arq;
                a[q][r] = a[r][q];
            }
            let vrp = v[r][p];
            let vrq = v[r][q];
            v[r][p] = c * vrp - s * vrq;
            v[r][q] = s * vrp + c * vrq;
        }
    }
    ([a[0][0], a[1][1], a[2][2]], v)
}

fn p3(pos: &[f64], v: usize) -> [f64; 3] {
    [pos[v * 3], pos[v * 3 + 1], pos[v * 3 + 2]]
}

fn uv2(uv: &[f64], v: usize) -> [f64; 2] {
    [uv[v * 2], uv[v * 2 + 1]]
}

#[allow(dead_code)]
struct LoopMetrics {
    n_pts: usize,
    r_mean_cm: f64,
    r_spread_pct: f64,
    r_rms_pct: f64,
    z_rms_mm: f64,
    z_max_mm: f64,
    top_r_modes: Vec<(usize, f64, f64)>,
    top_z_modes: Vec<(usize, f64)>,
    r_at_0_90_cm: f64,
    r_at_45_135_cm: f64,
    r_min_cm: f64,
    r_max_cm: f64,
}

fn analyze_cap_loop(verts: &[usize], pos: &[f64], rest_uv: &[f64]) -> Option<LoopMetrics> {
    let mut pts_v: Vec<usize> = verts.to_vec();
    if pts_v.len() >= 2 && pts_v.first() == pts_v.last() {
        pts_v.pop();
    }
    let n = pts_v.len();
    if n < 6 {
        return None;
    }
    let pts: Vec<[f64; 3]> = pts_v.iter().map(|&v| p3(pos, v)).collect();
    let mut mu = [0.0; 3];
    for p in &pts {
        for k in 0..3 {
            mu[k] += p[k];
        }
    }
    for m in &mut mu {
        *m /= n as f64;
    }
    let mut cov = [[0.0; 3]; 3];
    for p in &pts {
        let d = dense::sub(*p, mu);
        for r in 0..3 {
            for c in 0..3 {
                cov[r][c] += d[r] * d[c];
            }
        }
    }
    let (evals, evecs) = jacobi_eigen_3x3(cov);
    let min_k = (0..3)
        .min_by(|&a, &b| evals[a].total_cmp(&evals[b]))
        .unwrap();
    let normal = [evecs[0][min_k], evecs[1][min_k], evecs[2][min_k]];
    let other: Vec<usize> = (0..3).filter(|&k| k != min_k).collect();
    let mut ax1 = [evecs[0][other[0]], evecs[1][other[0]], evecs[2][other[0]]];
    let mut ax2 = dense::cross(normal, ax1);
    let ax2_n = dense::norm(ax2);
    if ax2_n < 1e-12 {
        return None;
    }
    ax2 = dense::scale(ax2, 1.0 / ax2_n);

    let mut uv_c = [0.0; 2];
    for &v in &pts_v {
        let u = uv2(rest_uv, v);
        uv_c[0] += u[0];
        uv_c[1] += u[1];
    }
    uv_c[0] /= n as f64;
    uv_c[1] /= n as f64;
    let mut b_u = [0.0; 3];
    for (i, &v) in pts_v.iter().enumerate() {
        let u = uv2(rest_uv, v);
        let du = u[0] - uv_c[0];
        let d = dense::sub(pts[i], mu);
        for k in 0..3 {
            b_u[k] += du * d[k];
        }
    }
    let bu_p = dense::sub(b_u, dense::scale(normal, dense::dot(b_u, normal)));
    let bu_l = dense::norm(bu_p);
    if bu_l > 1e-12 {
        ax1 = dense::scale(bu_p, 1.0 / bu_l);
        ax2 = dense::cross(normal, ax1);
        let l2 = dense::norm(ax2);
        if l2 > 1e-12 {
            ax2 = dense::scale(ax2, 1.0 / l2);
        }
    }

    let mut xy: Vec<(f64, f64, f64, f64)> = Vec::with_capacity(n);
    for (i, &v) in pts_v.iter().enumerate() {
        let d = dense::sub(pts[i], mu);
        let x = dense::dot(d, ax1);
        let y = dense::dot(d, ax2);
        let z = dense::dot(d, normal);
        let u = uv2(rest_uv, v);
        let uv_ang = (u[1] - uv_c[1]).atan2(u[0] - uv_c[0]);
        xy.push((x, y, z, uv_ang));
    }

    let mut ata = [[0.0; 3]; 3];
    let mut atb = [0.0; 3];
    for &(x, y, _, _) in &xy {
        let row = [2.0 * x, 2.0 * y, 1.0];
        let rhs = x * x + y * y;
        for r in 0..3 {
            for c in 0..3 {
                ata[r][c] += row[r] * row[c];
            }
            atb[r] += row[r] * rhs;
        }
    }
    let (cx, cy) = {
        let mut a = ata;
        let mut b = atb;
        let mut ok = true;
        for col in 0..3 {
            let mut piv = col;
            for r in col + 1..3 {
                if a[r][col].abs() > a[piv][col].abs() {
                    piv = r;
                }
            }
            if a[piv][col].abs() < 1e-15 {
                ok = false;
                break;
            }
            a.swap(piv, col);
            b.swap(piv, col);
            let (top, bot) = a.split_at_mut(col + 1);
            let piv_row = &top[col];
            for (r_off, row) in bot.iter_mut().enumerate() {
                let r = col + 1 + r_off;
                let f = row[col] / piv_row[col];
                for (dst, &src) in row[col..3].iter_mut().zip(&piv_row[col..3]) {
                    *dst -= f * src;
                }
                b[r] -= f * b[col];
            }
        }
        if ok {
            let mut sol = [0.0; 3];
            for r in (0..3).rev() {
                let mut s = b[r];
                for k in r + 1..3 {
                    s -= a[r][k] * sol[k];
                }
                sol[r] = s / a[r][r];
            }
            (sol[0], sol[1])
        } else {
            (0.0, 0.0)
        }
    };

    let mut rs = Vec::with_capacity(n);
    let mut zs = Vec::with_capacity(n);
    let mut thetas = Vec::with_capacity(n);
    let mut z_sq = 0.0;
    let mut z_max = 0.0_f64;
    let mut r_090 = Vec::new();
    let mut r_45 = Vec::new();

    for &(x, y, z, uv_ang) in &xy {
        let dx = x - cx;
        let dy = y - cy;
        let r = dx.hypot(dy);
        let th = dy.atan2(dx);
        rs.push(r);
        zs.push(z);
        thetas.push(th);
        z_sq += z * z;
        z_max = z_max.max(z.abs());

        let deg = uv_ang.to_degrees().rem_euclid(90.0);
        if !(15.0..=75.0).contains(&deg) {
            r_090.push(r);
        } else if (deg - 45.0).abs() < 15.0 {
            r_45.push(r);
        }
    }
    let r_mean = rs.iter().sum::<f64>() / n as f64;
    let r_min = rs.iter().copied().fold(f64::INFINITY, f64::min);
    let r_max = rs.iter().copied().fold(0.0_f64, f64::max);
    let r_var = rs.iter().map(|&r| (r - r_mean).powi(2)).sum::<f64>() / n as f64;

    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| thetas[a].total_cmp(&thetas[b]));

    let mut all_r_modes = Vec::new();
    let mut all_z_modes = Vec::new();
    let max_m = (n / 2).min(45);
    for m in 1..=max_m {
        let (mut sc_r, mut ss_r, mut sc_z, mut ss_z, mut w_tot) = (0.0, 0.0, 0.0, 0.0, 0.0);
        for idx in 0..n {
            let prev = order[(idx + n - 1) % n];
            let cur = order[idx];
            let next = order[(idx + 1) % n];
            let mut dth = thetas[next] - thetas[prev];
            if dth < 0.0 {
                dth += std::f64::consts::TAU;
            }
            let w = 0.5 * dth;
            let c = (m as f64 * thetas[cur]).cos();
            let s = (m as f64 * thetas[cur]).sin();
            let dr = rs[cur] - r_mean;
            sc_r += w * dr * c;
            ss_r += w * dr * s;
            sc_z += w * zs[cur] * c;
            ss_z += w * zs[cur] * s;
            w_tot += w;
        }
        let amp_r = 2.0 * (sc_r * sc_r + ss_r * ss_r).sqrt() / w_tot.max(1e-12);
        let phase_r = ss_r.atan2(sc_r).to_degrees();
        all_r_modes.push((m, amp_r / r_mean * 100.0, phase_r));
        let amp_z = 2.0 * (sc_z * sc_z + ss_z * ss_z).sqrt() / w_tot.max(1e-12);
        all_z_modes.push((m, amp_z * 1000.0));
    }
    all_r_modes.sort_by(|a, b| b.1.total_cmp(&a.1));
    all_r_modes.truncate(5);
    all_z_modes.sort_by(|a, b| b.1.total_cmp(&a.1));
    all_z_modes.truncate(4);

    let r_at_0_90_cm = if r_090.is_empty() {
        0.0
    } else {
        r_090.iter().sum::<f64>() / r_090.len() as f64 * 100.0
    };
    let r_at_45_135_cm = if r_45.is_empty() {
        0.0
    } else {
        r_45.iter().sum::<f64>() / r_45.len() as f64 * 100.0
    };

    Some(LoopMetrics {
        n_pts: n,
        r_mean_cm: r_mean * 100.0,
        r_spread_pct: (r_max - r_min) / r_mean * 100.0,
        r_rms_pct: r_var.sqrt() / r_mean * 100.0,
        z_rms_mm: (z_sq / n as f64).sqrt() * 1000.0,
        z_max_mm: z_max * 1000.0,
        top_r_modes: all_r_modes,
        top_z_modes: all_z_modes,
        r_at_0_90_cm,
        r_at_45_135_cm,
        r_min_cm: r_min * 100.0,
        r_max_cm: r_max * 100.0,
    })
}

fn find_cap_seam_loops(
    proj: &InflatableProject,
    solver: &InflatableSolver,
) -> Vec<(String, String, Vec<usize>)> {
    let mesh = &solver.mesh;
    let cap_pieces: HashSet<usize> = mesh
        .piece_ranges
        .iter()
        .enumerate()
        .filter(|(_, pr)| {
            let p = &proj.pieces[pr.piece_idx];
            matches!(p.parametric, ParametricMeta::Circle { .. })
                || p.name.to_lowercase().contains("cap")
        })
        .map(|(i, _)| i)
        .collect();

    let mut out = Vec::new();
    for (s_idx, seam) in proj.seams.iter().enumerate() {
        let mut cap_v: Vec<usize> = Vec::new();
        let mut cap_name = String::new();
        for st in &mesh.seam_stitches {
            if st.seam_idx != s_idx {
                continue;
            }
            let pa = mesh.vert_piece_idx[st.v_a];
            let pb = mesh.vert_piece_idx[st.v_b];
            if cap_pieces.contains(&pa) {
                cap_v.push(st.v_a);
                cap_name = mesh.piece_ranges[pa].piece_name.clone();
            } else if cap_pieces.contains(&pb) {
                cap_v.push(st.v_b);
                cap_name = mesh.piece_ranges[pb].piece_name.clone();
            }
        }
        if cap_v.len() >= 6 {
            out.push((seam.name.clone(), cap_name, cap_v));
        }
    }
    out
}

fn seam_d3_and_turn(solver: &InflatableSolver, seam_name: &str) -> (f64, f64, f64) {
    let mesh = &solver.mesh;
    let Some(s_idx) = mesh.seam_names.iter().position(|n| n == seam_name) else {
        return (0.0, 0.0, 0.0);
    };
    let pe: Vec<(usize, usize)> = mesh
        .seam_render_edges
        .iter()
        .filter(|re| re.seam_idx == s_idx)
        .map(|re| (re.v0, re.v1))
        .collect();
    if pe.is_empty() {
        return (0.0, 0.0, 0.0);
    }
    let fp = mesh.vert_piece_idx[pe[0].0];
    let mut verts = vec![pe[0].0];
    for &(a, b) in &pe {
        if mesh.vert_piece_idx[a] == fp
            && mesh.vert_piece_idx[b] == fp
            && *verts.last().unwrap() == a
        {
            verts.push(b);
        }
    }
    let is_closed = verts.len() >= 3
        && (verts.first() == verts.last()
            || mesh.weld_group[*verts.first().unwrap()] == mesh.weld_group[*verts.last().unwrap()]);
    if is_closed {
        verts.pop();
    }
    let n = verts.len();
    if n < 4 {
        return (0.0, 0.0, 0.0);
    }
    let pts: Vec<[f64; 3]> = verts.iter().map(|&v| p3(&solver.positions, v)).collect();
    let mut d3_sq = 0.0;
    let mut cnt = 0;
    let d3_range = if is_closed { 0..n } else { 1..(n - 2) };
    for i in d3_range {
        let pm1 = pts[(i + n - 1) % n];
        let p0 = pts[i];
        let p1 = pts[(i + 1) % n];
        let p2 = pts[(i + 2) % n];
        let d = [
            (p2[0] - 3.0 * p1[0] + 3.0 * p0[0] - pm1[0]) / 8.0,
            (p2[1] - 3.0 * p1[1] + 3.0 * p0[1] - pm1[1]) / 8.0,
            (p2[2] - 3.0 * p1[2] + 3.0 * p0[2] - pm1[2]) / 8.0,
        ];
        d3_sq += dense::dot(d, d);
        cnt += 1;
    }
    let mut max_turn = 0.0_f64;
    let mut sum_turn = 0.0;
    let mut n_turn = 0;
    let t_range = if is_closed { 0..n } else { 1..(n - 1) };
    for i in t_range {
        let v1 = dense::sub(pts[i], pts[(i + n - 1) % n]);
        let v2 = dense::sub(pts[(i + 1) % n], pts[i]);
        let l1 = dense::norm(v1);
        let l2 = dense::norm(v2);
        if l1 > 1e-12 && l2 > 1e-12 {
            let ang = (dense::dot(v1, v2) / (l1 * l2))
                .clamp(-1.0, 1.0)
                .acos()
                .to_degrees();
            max_turn = max_turn.max(ang);
            sum_turn += ang;
            n_turn += 1;
        }
    }
    (
        (d3_sq / cnt.max(1) as f64).sqrt() * 1000.0,
        sum_turn / n_turn.max(1) as f64,
        max_turn,
    )
}

#[test]
fn cap_circle_sampling_and_smooth_seams_xpbd_and_newton() {
    let raw = std::fs::read_to_string("samples/tube.json").expect("read tube.json");
    let mut proj = parse_project_json(&raw).expect("parse tube.json");
    proj.sim_settings.mesh_resolution_cm = 1.0;

    // 1. Initial circle cap must have zero polygon-chord aliasing (< 0.02% radial spread)
    let init_solver = InflatableSolver::new(&proj);
    let init_caps = find_cap_seam_loops(&proj, &init_solver);
    assert!(!init_caps.is_empty());
    for (name, _, verts) in &init_caps {
        let lm = analyze_cap_loop(
            verts,
            &init_solver.mesh.init_positions,
            &init_solver.mesh.rest_uv,
        )
        .unwrap();
        assert!(
            lm.r_spread_pct < 0.02,
            "init cap '{name}' should lie on exact analytic circle, got spread={:.3}%",
            lm.r_spread_pct
        );
    }

    // 2. Newton-IPC equilibrium: cap seam stays smooth and free of high-frequency zig-zag
    let mut nipc = InflatableSolver::new(&proj);
    nipc.set_method(SolverMethod::NewtonIpc);
    assert!(
        nipc.newton_ipc_solve(20.0),
        "Newton-IPC should converge on tube.json res=1.0"
    );
    let (_, _, free_verts) = find_cap_seam_loops(&proj, &nipc)
        .into_iter()
        .last()
        .unwrap();
    let lm_n = analyze_cap_loop(&free_verts, &nipc.positions, &nipc.mesh.rest_uv).unwrap();
    let (d3_n, _, max_turn_n) = seam_d3_and_turn(&nipc, "Seam 3 (2-way)");
    assert!(
        lm_n.r_spread_pct < 2.0 && d3_n < 0.15 && max_turn_n < 15.0,
        "NIPC free cap too wrinkly: spread={:.2}% d3={:.3}mm max_turn={:.1}°",
        lm_n.r_spread_pct,
        d3_n,
        max_turn_n
    );

    // 3. XPBD equilibrium (including 10x bending stiffness stress test): zero Nyquist sawtooth
    let mut xpbd = InflatableSolver::new(&proj);
    for _ in 0..120 {
        xpbd.step(1.0 / 60.0, 36, 2);
    }
    let lm_x = analyze_cap_loop(&free_verts, &xpbd.positions, &xpbd.mesh.rest_uv).unwrap();
    let (d3_x, _, max_turn_x) = seam_d3_and_turn(&xpbd, "Seam 3 (2-way)");
    let (d3_x1, _, _) = seam_d3_and_turn(&xpbd, "Seam 1 (2-way)");
    assert!(
        lm_x.r_spread_pct < 2.5 && d3_x < 0.20 && max_turn_x < 16.0 && d3_x1 < 0.15,
        "XPBD seams too wrinkly: cap spread={:.2}% d3={:.3}mm max_turn={:.1}°, seam1 d3={:.3}mm",
        lm_x.r_spread_pct,
        d3_x,
        max_turn_x,
        d3_x1
    );

    // 4. Stiff bending (10x) in XPBD must remain unconditionally stable (no strided-bending explosion)
    let mut stiff = proj.clone();
    stiff.material.bending_factor *= 10.0;
    let mut xpbd_stiff = InflatableSolver::new(&stiff);
    for _ in 0..120 {
        xpbd_stiff.step(1.0 / 60.0, 36, 2);
    }
    let (_, _, free_stiff) = find_cap_seam_loops(&stiff, &xpbd_stiff)
        .into_iter()
        .last()
        .unwrap();
    let lm_s =
        analyze_cap_loop(&free_stiff, &xpbd_stiff.positions, &xpbd_stiff.mesh.rest_uv).unwrap();
    let (d3_s, _, max_turn_s) = seam_d3_and_turn(&xpbd_stiff, "Seam 3 (2-way)");
    assert!(
        lm_s.r_spread_pct < 2.0 && d3_s < 0.15 && max_turn_s < 14.0,
        "XPBD 10x-bending cap unstable: spread={:.2}% d3={:.3}mm max_turn={:.1}°",
        lm_s.r_spread_pct,
        d3_s,
        max_turn_s
    );
}

#[test]
#[ignore]
fn diag_verify_all_samples_after_fix() {
    let sample_files = [
        ("samples/tube.json", "Seam 3 (2-way)"),
        ("samples/horizontal_cantilever_tube.json", "Tip Cap Seam"),
        (
            "samples/lifting_arm_50cm_modelA_22deg.json",
            "Pocket Walls Hinge Seam",
        ),
        (
            "samples/lifting_arm_50cm_modelB_10deg.json",
            "Proximal Pocket 3-Way Seam",
        ),
        (
            "samples/50cm_2-chamber_lifting_arm_with_patch.json",
            "Tip Cap Seam",
        ),
        (
            "samples/lifting_arm_120cm.json",
            "Proximal Pocket 3-Way Seam",
        ),
        (
            "samples/lifting_arm_120cm_modelB_10deg.json",
            "Proximal Pocket 3-Way Seam",
        ),
    ];

    for (f, watch) in sample_files {
        let proj = parse_project_json(&std::fs::read_to_string(f).unwrap()).unwrap();
        println!("\n=== VERIFY: {f} ===");
        let mut nipc = InflatableSolver::new(&proj);
        nipc.set_method(SolverMethod::NewtonIpc);
        let t0 = Instant::now();
        let ok = nipc.newton_ipc_solve(25.0);
        let nt = nipc.newton_ipc_telemetry().unwrap();
        let (d3n, avgn, maxn) = seam_d3_and_turn(&nipc, watch);
        println!(
            "  NIPC ({:.1}s conv={ok} it={} s={:.2} res={:.1e}) | '{watch}' d3={d3n:.3}mm turn={avgn:.1}/{maxn:.1}°",
            t0.elapsed().as_secs_f64(),
            nt.iterations,
            nt.load_factor,
            nt.residual
        );
        for (sname, cname, verts) in find_cap_seam_loops(&proj, &nipc) {
            if sname.contains("Root") || sname == "Seam 2 (2-way)" {
                continue;
            }
            if let Some(lm) = analyze_cap_loop(&verts, &nipc.positions, &nipc.mesh.rest_uv) {
                let rm: String = lm
                    .top_r_modes
                    .iter()
                    .take(3)
                    .map(|(m, a, ph)| format!("m{m}={a:.2}%({ph:+.0}°)"))
                    .collect::<Vec<_>>()
                    .join(" ");
                println!(
                    "    [NIPC] CAP '{sname}' ({cname}, n={}): R={:.3}cm [{:.3}..{:.3}] spread={:.2}% rms={:.2}% z={:.2}/{:.2}mm | {rm}",
                    lm.n_pts,
                    lm.r_mean_cm,
                    lm.r_min_cm,
                    lm.r_max_cm,
                    lm.r_spread_pct,
                    lm.r_rms_pct,
                    lm.z_rms_mm,
                    lm.z_max_mm
                );
            }
        }

        let mut xpbd = InflatableSolver::new(&proj);
        let t1 = Instant::now();
        let max_f = if xpbd.mesh.num_vertices > 5000 {
            60
        } else {
            120
        };
        for _ in 0..max_f {
            xpbd.step(1.0 / 60.0, 36, 2);
        }
        let xt = xpbd.get_telemetry();
        let (d3x, avgx, maxx) = seam_d3_and_turn(&xpbd, watch);
        println!(
            "  XPBD ({max_f}f in {:.1}s res={:.1e} xsec={}) | '{watch}' d3={d3x:.3}mm turn={avgx:.1}/{maxx:.1}°",
            t1.elapsed().as_secs_f64(),
            xt.convergence_residual,
            xt.intersection_count
        );
        for (sname, cname, verts) in find_cap_seam_loops(&proj, &xpbd) {
            if sname.contains("Root") || sname == "Seam 2 (2-way)" {
                continue;
            }
            if let Some(lm) = analyze_cap_loop(&verts, &xpbd.positions, &xpbd.mesh.rest_uv) {
                let rm: String = lm
                    .top_r_modes
                    .iter()
                    .take(3)
                    .map(|(m, a, ph)| format!("m{m}={a:.2}%({ph:+.0}°)"))
                    .collect::<Vec<_>>()
                    .join(" ");
                println!(
                    "    [XPBD] CAP '{sname}' ({cname}, n={}): R={:.3}cm [{:.3}..{:.3}] spread={:.2}% rms={:.2}% z={:.2}/{:.2}mm | {rm}",
                    lm.n_pts,
                    lm.r_mean_cm,
                    lm.r_min_cm,
                    lm.r_max_cm,
                    lm.r_spread_pct,
                    lm.r_rms_pct,
                    lm.z_rms_mm,
                    lm.z_max_mm
                );
            }
        }
        let _ = std::io::stdout().flush();
    }
}
