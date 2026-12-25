use std::collections::{HashMap, HashSet, VecDeque};

use glam::{DMat3, DQuat, DVec3};

use crate::model::geometry::*;
use crate::model::types::*;
use crate::sim::triangulate::{TriangulationInput, triangulate_piece_2d};

pub const MIN_MESH_RESOLUTION_CM: f64 = 0.001;
pub const MAX_INTERACTIVE_TRIS: usize = 60_000;

#[derive(Debug, Clone)]
pub struct ClothEdge {
    pub v0: usize,
    pub v1: usize,
    pub rest_len_m: f64,
    pub piece_idx: usize,
    pub is_boundary: bool,
}

#[derive(Debug, Clone)]
pub struct BendingPair {
    /// Shared interior hinge edge vertices (oriented with triangle 0: `(e1 - e0) × (opp0 - e0)` = outward normal)
    pub e0: usize,
    pub e1: usize,
    /// Welded partner edge vertices on triangle 1 (`e0_b == e0 && e1_b == e1` for interior edges;
    /// distinct stitched vertices on Piece B for cross-seam hinges so bending moves both seam lips
    /// together with zero stitch shear and exact momentum conservation).
    pub e0_b: usize,
    pub e1_b: usize,
    /// Opposite vertex of triangle 0
    pub opp0: usize,
    /// Opposite vertex of triangle 1 (such that `(opp1 - e0) × (e1 - e0)` = outward normal)
    pub opp1: usize,
    /// Rest dihedral angle in radians (0.0 for flat 2D pattern panels)
    pub rest_angle: f64,
    /// Discrete-shell geometric stiffness weight `3 * L^2 / (A0 + A1)` (dimensionless, resolution-independent)
    pub geom_weight: f64,
}

#[derive(Debug, Clone)]
pub struct SeamStitch {
    pub v_a: usize,
    pub v_b: usize,
    pub seam_idx: usize,
    pub spacing_m: f64,
    /// Per-stitch stiffness multiplier: `1.0 / (k - 1)` for a k-member seam (1.0 for 2-way,
    /// 0.5 for 3-way T-junctions), matching a symmetric massless hub with constant per-member stiffness.
    pub stiffness_scale: f64,
}

#[derive(Debug, Clone)]
pub struct SeamRenderEdge {
    pub v0: usize,
    pub v1: usize,
    pub seam_idx: usize,
    pub stitch_idx0: usize,
    pub stitch_idx1: usize,
}

#[derive(Debug, Clone)]
pub struct PieceMeshRange {
    pub piece_idx: usize,
    pub piece_id: String,
    pub piece_name: String,
    pub vert_start: usize,
    pub vert_end: usize,
    pub tri_start: usize,
    pub tri_end: usize,
    pub chamber_in: Option<i32>,
    pub chamber_out: Option<i32>,
    pub bend_role: Option<BendRole>,
}

#[derive(Debug, Clone)]
pub struct ChamberSurface {
    pub chamber_id: i32,
    pub triangles: Vec<usize>,
    pub global_tri_indices: Vec<usize>,
}

/// Precomputed cache-line packed triangle geometry for hot woven XPBD projection.
#[derive(Debug, Clone, Copy)]
pub struct WovenTriData {
    pub i0: usize,
    pub i1: usize,
    pub i2: usize,
    pub a0: f64,
    pub a1: f64,
    pub a2: f64,
    pub b0: f64,
    pub b1: f64,
    pub b2: f64,
    pub inv_area: f64,
}

/// Spatial domain decomposition:
/// - `domains`: vertex-disjoint contiguous strips (~90% of elements, 1 Rayon barrier)
/// - `sep_even` & `sep_odd`: vertex-disjoint adjacent-strip separators (parallel across K/2 cores!)
/// - `sep_tail`: rare multi-strip spanning elements (sequential)
#[derive(Debug, Clone)]
pub struct DomainPartition {
    pub domains: Vec<Vec<usize>>,
    pub sep_even: Vec<Vec<usize>>,
    pub sep_odd: Vec<Vec<usize>>,
    pub sep_tail: Vec<usize>,
}

pub struct SimMesh {
    pub num_vertices: usize,
    pub num_triangles: usize,
    pub init_positions: Vec<f64>,
    pub rest_uv: Vec<f64>,
    pub triangles: Vec<usize>,
    pub tri_rest_area: Vec<f64>,
    pub tri_inv_dm: Vec<f64>,
    pub tri_piece_idx: Vec<usize>,
    pub tri_chamber_in: Vec<i32>,
    pub tri_chamber_out: Vec<i32>,
    pub vert_piece_idx: Vec<usize>,
    pub vert_chamber_in: Vec<i32>,
    pub vert_chamber_out: Vec<i32>,
    pub vert_area: Vec<f64>,
    pub cloth_edges: Vec<ClothEdge>,
    pub bending_pairs: Vec<BendingPair>,
    /// Packed cache-friendly triangle basis for hot woven XPBD sweeps.
    pub woven_tris: Vec<WovenTriData>,
    /// Spatial domain decomposition (1 Rayon barrier per sweep + sequential Gauss-Seidel per strip).
    pub tri_partition: DomainPartition,
    pub edge_partition: DomainPartition,
    pub bend_partition: DomainPartition,
    pub seam_stitches: Vec<SeamStitch>,
    pub seam_render_edges: Vec<SeamRenderEdge>,
    pub seam_names: Vec<String>,
    pub seam_colors: Vec<String>,
    pub piece_ranges: Vec<PieceMeshRange>,
    pub weld_group: Vec<usize>,
    /// Flat CSR exclusion list per vertex (replaces JS Set<number>[] for zero-overhead parallel lookup!)
    pub contact_excl_offsets: Vec<usize>,
    pub contact_excl_groups: Vec<usize>,
    pub chamber_surfaces: Vec<ChamberSurface>,
    pub base_stabilize_vertices: Vec<usize>,
    pub avg_edge_length_m: f64,
    pub requested_resolution_cm: f64,
    pub effective_resolution_cm: f64,
    pub was_resolution_clamped: bool,
}

#[derive(Clone)]
struct TaperProfile {
    left_pts: Vec<Vec2>,
    right_pts: Vec<Vec2>,
}

impl TaperProfile {
    fn interp_x(pts: &[Vec2], y: f64) -> Option<f64> {
        if pts.is_empty() {
            return None;
        }
        if pts.len() == 1 {
            return Some(pts[0].x);
        }
        if y <= pts[0].y {
            return Some(pts[0].x);
        }
        if y >= pts[pts.len() - 1].y {
            return Some(pts[pts.len() - 1].x);
        }
        for seg in pts.windows(2) {
            let y0 = seg[0].y;
            let y1 = seg[1].y;
            if y >= y0 && y <= y1 {
                let dy = y1 - y0;
                let t = if dy.abs() > 1e-9 { (y - y0) / dy } else { 0.0 };
                return Some(seg[0].x + t * (seg[1].x - seg[0].x));
            }
        }
        Some(pts[pts.len() - 1].x)
    }

    fn width_and_mid(&self, y: f64) -> Option<(f64, f64)> {
        let xl = Self::interp_x(&self.left_pts, y)?;
        let xr = Self::interp_x(&self.right_pts, y)?;
        let w = xr - xl;
        if w > 0.5 {
            Some((w, 0.5 * (xl + xr)))
        } else {
            None
        }
    }
}

#[derive(Clone)]
struct EffectiveHint {
    hint: Option<Init3DHint>,
    taper: Option<TaperProfile>,
    explicit: bool,
}

fn orient_polyline_increasing_y(pts: &[Vec2]) -> Option<Vec<Vec2>> {
    if pts.len() < 2 {
        return None;
    }
    let mut out = pts.to_vec();
    if out[0].y > out[out.len() - 1].y {
        out.reverse();
    }
    // Require monotonic non-decreasing y (within tolerance) so x(y) is single-valued
    for seg in out.windows(2) {
        if seg[1].y + 1e-3 < seg[0].y {
            return None;
        }
    }
    Some(out)
}

fn detect_self_closing_cylinder(
    piece: &PatternPiece,
    project: &InflatableProject,
) -> Option<(Init3DHint, Option<TaperProfile>)> {
    let sides = get_boundary_sides(piece);
    for seam in &project.seams {
        let own: Vec<&SeamMember> = seam
            .members
            .iter()
            .filter(|m| m.piece_id == piece.id && m.kind == SeamMemberKind::Boundary)
            .collect();
        if own.len() < 2 {
            continue;
        }
        let s_a = sides
            .iter()
            .find(|s| s.side_index == own[0].side_index.unwrap_or(0))?;
        let s_b = sides
            .iter()
            .find(|s| s.side_index == own[1].side_index.unwrap_or(0))?;
        // Only outer-perimeter opposing seams close a piece into a cylinder — never cutout hole darts!
        if s_a.hole_id.is_some() || s_b.hole_id.is_some() {
            continue;
        }
        let b = get_piece_bounds(piece);
        let dx = (s_a.midpoint.x - s_b.midpoint.x).abs();
        let dy = (s_a.midpoint.y - s_b.midpoint.y).abs();
        if dx > dy * 1.2 && dx > 2.0 && dx >= b.width * 0.45 {
            let circum = b.width;
            let radius = circum / (2.0 * std::f64::consts::PI);
            if radius > 0.2 {
                let (s_left, s_right) = if s_a.midpoint.x <= s_b.midpoint.x {
                    (s_a, s_b)
                } else {
                    (s_b, s_a)
                };
                let taper = orient_polyline_increasing_y(&s_left.points)
                    .zip(orient_polyline_increasing_y(&s_right.points))
                    .map(|(left_pts, right_pts)| TaperProfile {
                        left_pts,
                        right_pts,
                    })
                    .filter(|tp| {
                        // Activate frustum wrapping when cross-section width actually tapers
                        // (>2% variation) so straight cylinders keep their exact original angle phase.
                        let (Some((w_bot, _)), Some((w_mid, _)), Some((w_top, _))) = (
                            tp.width_and_mid(b.min_y),
                            tp.width_and_mid(0.5 * (b.min_y + b.max_y)),
                            tp.width_and_mid(b.max_y),
                        ) else {
                            return false;
                        };
                        let w_min = w_bot.min(w_mid).min(w_top);
                        let w_max = w_bot.max(w_mid).max(w_top);
                        w_max > 1.0 && (w_max - w_min) / w_max > 0.02
                    });
                return Some((
                    Init3DHint::Cylinder {
                        radius_cm: radius,
                        origin_cm: [0.0, -(b.min_y + b.max_y) * 0.5, 0.0],
                        angle_offset_rad: 0.0,
                        y_sign: 1,
                        normal_outward: true,
                    },
                    taper,
                ));
            }
        } else if dy > dx * 1.2 && dy > 2.0 && dy >= b.height * 0.45 {
            // Horizontal self-closing cylinder: 2D Y wraps around the circumference, 2D X runs along world X.
            let circum = b.height;
            let radius = circum / (2.0 * std::f64::consts::PI);
            if radius > 0.2 {
                return Some((
                    Init3DHint::CylinderX {
                        radius_cm: radius,
                        origin_cm: [-(b.min_x + b.max_x) * 0.5, 0.0, 0.0],
                        angle_offset_rad: 0.0,
                        x_sign: 1,
                        normal_outward: true,
                        wrap_y: true,
                    },
                    None,
                ));
            }
        }
    }
    None
}

fn resolve_effective_hint(piece: &PatternPiece, project: &InflatableProject) -> EffectiveHint {
    if let Some(h) = &piece.init3d {
        return EffectiveHint {
            hint: Some(h.clone()),
            taper: None,
            explicit: true,
        };
    }
    if let Some((cyl, taper)) = detect_self_closing_cylinder(piece, project) {
        return EffectiveHint {
            hint: Some(cyl),
            taper,
            explicit: false,
        };
    }
    EffectiveHint {
        hint: None,
        taper: None,
        explicit: false,
    }
}

fn place_vertex_3d(
    piece: &PatternPiece,
    eff_hint: &EffectiveHint,
    x_cm: f64,
    y_cm: f64,
    piece_idx: usize,
) -> [f64; 3] {
    match &eff_hint.hint {
        Some(Init3DHint::Cylinder {
            radius_cm,
            origin_cm,
            angle_offset_rad,
            y_sign,
            ..
        }) => {
            if let Some(taper) = &eff_hint.taper
                && let Some((w_cm, x_mid)) = taper.width_and_mid(y_cm)
            {
                let r = (w_cm / (2.0 * std::f64::consts::PI)).max(0.05);
                let theta = angle_offset_rad + (x_cm - x_mid) / r;
                let px = (origin_cm[0] + r * theta.sin()) * 0.01;
                let py = (origin_cm[1] + (*y_sign as f64) * y_cm) * 0.01;
                let pz = (origin_cm[2] + r * theta.cos()) * 0.01;
                return [px, py, pz];
            }
            let r = (*radius_cm).max(0.05);
            let theta = angle_offset_rad + x_cm / r;
            let px = (origin_cm[0] + r * theta.sin()) * 0.01;
            let py = (origin_cm[1] + (*y_sign as f64) * y_cm) * 0.01;
            let pz = (origin_cm[2] + r * theta.cos()) * 0.01;
            [px, py, pz]
        }
        Some(Init3DHint::CylinderX {
            radius_cm,
            origin_cm,
            angle_offset_rad,
            x_sign,
            wrap_y,
            ..
        }) => {
            let r = (*radius_cm).max(0.05);
            if *wrap_y {
                let theta = angle_offset_rad + y_cm / r;
                let px = (origin_cm[0] + (*x_sign as f64) * x_cm) * 0.01;
                let py = (origin_cm[1] + r * theta.sin()) * 0.01;
                let pz = (origin_cm[2] + r * theta.cos()) * 0.01;
                [px, py, pz]
            } else {
                let theta = angle_offset_rad + x_cm / r;
                let px = (origin_cm[0] + (*x_sign as f64) * y_cm) * 0.01;
                let py = (origin_cm[1] + r * theta.cos()) * 0.01;
                let pz = (origin_cm[2] + r * theta.sin()) * 0.01;
                [px, py, pz]
            }
        }
        Some(Init3DHint::Plane {
            origin_cm,
            axis_x,
            axis_y,
            ..
        }) => [
            (origin_cm[0] + x_cm * axis_x[0] + y_cm * axis_y[0]) * 0.01,
            (origin_cm[1] + x_cm * axis_x[1] + y_cm * axis_y[1]) * 0.01,
            (origin_cm[2] + x_cm * axis_x[2] + y_cm * axis_y[2]) * 0.01,
        ],
        Some(Init3DHint::LensCurved {
            origin_cm,
            radius_cm,
            center_angle_rad,
            angular_span_rad,
            radial_offset_cm,
            axis_x,
            rot_euler_deg,
        }) => {
            let b = get_piece_bounds(piece);
            let half_l = (b.width * 0.5).max(1e-4);
            let half_w = (b.height * 0.5).max(1e-4);
            let cx = (b.min_x + b.max_x) * 0.5;
            let cy = (b.min_y + b.max_y) * 0.5;
            let u_norm = ((x_cm - cx) / half_l).clamp(-1.0, 1.0);
            let v_norm = ((y_cm - cy) / half_w).clamp(-1.0, 1.0);
            let theta = center_angle_rad + u_norm * (angular_span_rad * 0.5);
            let bulge = (1.0 - u_norm * u_norm).max(0.0);
            let r_scale = radius_cm / 15.0;
            let r = radius_cm + radial_offset_cm + bulge * 3.5 * r_scale;
            let local_cm = if *axis_x {
                DVec3::new(v_norm * 2.2 * r_scale, r * theta.cos(), r * theta.sin())
            } else {
                DVec3::new(r * theta.sin(), v_norm * 2.2 * r_scale, r * theta.cos())
            };
            let world_cm =
                DVec3::from_array(*origin_cm) + euler_deg_to_quat(*rot_euler_deg) * local_cm;
            [world_cm.x * 0.01, world_cm.y * 0.01, world_cm.z * 0.01]
        }
        None => {
            let b = get_piece_bounds(piece);
            let cx = (b.min_x + b.max_x) * 0.5;
            let cy = (b.min_y + b.max_y) * 0.5;
            [
                (piece.offset_x + x_cm - cx) * 0.01,
                (piece.offset_y + y_cm - cy) * 0.01,
                (piece_idx as f64) * 0.02,
            ]
        }
    }
}

/// Horn's unit-quaternion closed-form 3D Kabsch rigid alignment (handles non-collinear point sets cleanly).
fn compute_rigid_transform_3d(src: &[DVec3], dst: &[DVec3]) -> Option<(DQuat, DVec3)> {
    let n = src.len();
    if n < 3 || dst.len() != n {
        return None;
    }
    let inv_n = 1.0 / (n as f64);
    let mu_s = src.iter().copied().sum::<DVec3>() * inv_n;
    let mu_d = dst.iter().copied().sum::<DVec3>() * inv_n;

    // Collinearity guard: compute covariance spread
    let mut sxx = 0.0;
    let mut sxy = 0.0;
    let mut sxz = 0.0;
    let mut syx = 0.0;
    let mut syy = 0.0;
    let mut syz = 0.0;
    let mut szx = 0.0;
    let mut szy = 0.0;
    let mut szz = 0.0;
    let mut cov = DMat3::ZERO;
    for i in 0..n {
        let p = src[i] - mu_s;
        let q = dst[i] - mu_d;
        sxx += p.x * q.x;
        sxy += p.x * q.y;
        sxz += p.x * q.z;
        syx += p.y * q.x;
        syy += p.y * q.y;
        syz += p.y * q.z;
        szx += p.z * q.x;
        szy += p.z * q.y;
        szz += p.z * q.z;
        cov += DMat3::from_cols(p * p.x, p * p.y, p * p.z);
    }
    // Check non-collinearity using sum of cross-product norms
    let mut cross_sum = 0.0;
    let p0 = src[0] - mu_s;
    for &s in &src[1..n] {
        cross_sum += p0.cross(s - mu_s).length();
    }
    if cross_sum < 1e-6 * (n as f64) {
        return None;
    }
    let _ = cov;

    // 4x4 symmetric Horn matrix N
    let n_mat = [
        [sxx + syy + szz, syz - szy, szx - sxz, sxy - syx],
        [syz - szy, sxx - syy - szz, sxy + syx, szx + sxz],
        [szx - sxz, sxy + syx, -sxx + syy - szz, syz + szy],
        [sxy - syx, szx + sxz, syz + szy, -sxx - syy + szz],
    ];
    // Jacobi eigenvalue decomposition on 4x4 symmetric matrix
    let mut a = n_mat;
    let mut v = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];
    for _ in 0..32 {
        let mut p = 0;
        let mut q = 1;
        let mut max_val = 0.0;
        #[allow(clippy::needless_range_loop)]
        for i in 0..4 {
            for j in (i + 1)..4 {
                if a[i][j].abs() > max_val {
                    max_val = a[i][j].abs();
                    p = i;
                    q = j;
                }
            }
        }
        if max_val < 1e-12 {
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
        for r in 0..4 {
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
    let mut best_k = 0;
    for k in 1..4 {
        if a[k][k] > a[best_k][best_k] {
            best_k = k;
        }
    }
    let q = DQuat::from_xyzw(v[1][best_k], v[2][best_k], v[3][best_k], v[0][best_k]).normalize();
    let trans = mu_d - q * mu_s;
    Some((q, trans))
}

fn solve_3x3(mut a: [[f64; 3]; 3], mut b: [f64; 3]) -> Option<[f64; 3]> {
    for col in 0..3 {
        let mut piv = col;
        for row in (col + 1)..3 {
            if a[row][col].abs() > a[piv][col].abs() {
                piv = row;
            }
        }
        if a[piv][col].abs() < 1e-12 {
            return None;
        }
        if piv != col {
            a.swap(piv, col);
            b.swap(piv, col);
        }
        let inv_p = 1.0 / a[col][col];
        for row in (col + 1)..3 {
            let f = a[row][col] * inv_p;
            #[allow(clippy::needless_range_loop)]
            for k in col..3 {
                a[row][k] -= f * a[col][k];
            }
            b[row] -= f * b[col];
        }
    }
    let mut x = [0.0; 3];
    for row in (0..3).rev() {
        let mut s = b[row];
        for k in (row + 1)..3 {
            s -= a[row][k] * x[k];
        }
        x[row] = s / a[row][row];
    }
    Some(x)
}

#[allow(clippy::too_many_arguments)]
fn try_wrap_patch_onto_cylinder_host(
    piece_ranges: &[PieceMeshRange],
    eff_hints: &[EffectiveHint],
    project: &InflatableProject,
    p: usize,
    stitch_pairs: &[(usize, usize, usize)], // (src_vi, dst_vi, host_piece_idx)
    global_uv: &[f64],
    positions: &mut [f64],
    global_triangles: &mut [usize],
    tri_inv_dm: &mut [f64],
    rigid_max_gap: f64,
) -> bool {
    let piece = &project.pieces[piece_ranges[p].piece_idx];
    let is_reinf_patch = piece.chamber_in.is_none() && piece.chamber_out.is_none();
    if (!is_reinf_patch && rigid_max_gap <= 0.025) || stitch_pairs.len() < 4 {
        return false;
    }
    if piece.chamber_out.is_some() {
        return false;
    }
    // Find dominant anchored cylinder/frustum host (supporting multi-piece coaxial cylinder hosts
    // so a reinforcement patch bridging two cylinder segments wraps smoothly onto the shared tube!)
    let mut counts: HashMap<usize, usize> = HashMap::new();
    for &(_, _, hp) in stitch_pairs {
        *counts.entry(hp).or_insert(0) += 1;
    }
    let Some((&host_p, _)) = counts
        .iter()
        .filter(|&(&hp, _)| {
            matches!(
                eff_hints[hp].hint,
                Some(Init3DHint::Cylinder { .. } | Init3DHint::CylinderX { .. })
            )
        })
        .max_by_key(|&(_, c)| *c)
    else {
        return false;
    };
    enum CylHostAxis {
        YAxis {
            ox: f64,
            oz: f64,
            origin_y_cm: f64,
            y_sign: i32,
            radius_cm: f64,
        },
        XAxis {
            oy: f64,
            oz: f64,
            radius_cm: f64,
        },
    }

    let cyl_axis = match eff_hints[host_p].hint {
        Some(Init3DHint::Cylinder {
            radius_cm,
            origin_cm,
            y_sign,
            ..
        }) => CylHostAxis::YAxis {
            ox: origin_cm[0] * 0.01,
            oz: origin_cm[2] * 0.01,
            origin_y_cm: origin_cm[1],
            y_sign,
            radius_cm,
        },
        Some(Init3DHint::CylinderX {
            radius_cm,
            origin_cm,
            ..
        }) => CylHostAxis::XAxis {
            oy: origin_cm[1] * 0.01,
            oz: origin_cm[2] * 0.01,
            radius_cm,
        },
        _ => return false,
    };

    let is_coaxial_host = |hp: usize| -> bool {
        if hp == host_p {
            return true;
        }
        if !is_reinf_patch {
            return false;
        }
        match (&cyl_axis, &eff_hints[hp].hint) {
            (
                CylHostAxis::YAxis {
                    ox, oz, radius_cm, ..
                },
                Some(Init3DHint::Cylinder {
                    origin_cm,
                    radius_cm: r2,
                    ..
                }),
            ) => {
                (origin_cm[0] * 0.01 - ox).hypot(origin_cm[2] * 0.01 - oz) < 0.025
                    && (r2 - radius_cm).abs() < 2.5
            }
            (
                CylHostAxis::XAxis { oy, oz, radius_cm },
                Some(Init3DHint::CylinderX {
                    origin_cm,
                    radius_cm: r2,
                    ..
                }),
            ) => {
                (origin_cm[1] * 0.01 - oy).hypot(origin_cm[2] * 0.01 - oz) < 0.025
                    && (r2 - radius_cm).abs() < 2.5
            }
            _ => false,
        }
    };

    let coaxial_cnt = stitch_pairs
        .iter()
        .filter(|&&(_, _, hp)| is_coaxial_host(hp))
        .count();
    if coaxial_cnt * 5 < stitch_pairs.len() * 4 {
        return false;
    }

    let host_pairs: Vec<(usize, usize, f64, f64, f64, f64)> = stitch_pairs
        .iter()
        .filter(|&&(_, _, hp)| is_coaxial_host(hp))
        .map(|&(sv, dv, _)| {
            let hx = positions[dv * 3];
            let hy = positions[dv * 3 + 1];
            let hz = positions[dv * 3 + 2];
            let (th, ax) = match cyl_axis {
                CylHostAxis::YAxis { ox, oz, .. } => ((hx - ox).atan2(hz - oz), hy),
                CylHostAxis::XAxis { oy, oz, .. } => ((hz - oz).atan2(hy - oy), hx),
            };
            (sv, dv, global_uv[sv * 2], global_uv[sv * 2 + 1], th, ax)
        })
        .collect();
    let n_h = host_pairs.len();
    if n_h < 4 {
        return false;
    }

    // Unwrap cylindrical angles continuously via Prim's MST in 2D (u, v) space so patches
    // wrapping >180° (e.g. 268° pouches around a cylinder) never hit a ±π branch cut.
    let mut unwrapped_th = vec![0.0_f64; n_h];
    let mut visited = vec![false; n_h];
    visited[0] = true;
    unwrapped_th[0] = host_pairs[0].4;
    let mut best_d2 = vec![f64::INFINITY; n_h];
    let mut best_parent = vec![0usize; n_h];
    for j in 1..n_h {
        let du = host_pairs[j].2 - host_pairs[0].2;
        let dv = host_pairs[j].3 - host_pairs[0].3;
        best_d2[j] = du * du + dv * dv;
        best_parent[j] = 0;
    }
    for _ in 1..n_h {
        let mut next_j = None;
        let mut min_d2 = f64::INFINITY;
        for j in 0..n_h {
            if !visited[j] && best_d2[j] < min_d2 {
                min_d2 = best_d2[j];
                next_j = Some(j);
            }
        }
        let Some(j) = next_j else { break };
        let parent = best_parent[j];
        let mut dth = host_pairs[j].4 - host_pairs[parent].4;
        while dth > std::f64::consts::PI {
            dth -= 2.0 * std::f64::consts::PI;
        }
        while dth < -std::f64::consts::PI {
            dth += 2.0 * std::f64::consts::PI;
        }
        unwrapped_th[j] = unwrapped_th[parent] + dth;
        visited[j] = true;
        for k in 0..n_h {
            if !visited[k] {
                let du = host_pairs[k].2 - host_pairs[j].2;
                let dv = host_pairs[k].3 - host_pairs[j].3;
                let d2 = du * du + dv * dv;
                if d2 < best_d2[k] {
                    best_d2[k] = d2;
                    best_parent[k] = j;
                }
            }
        }
    }

    let theta_mean = unwrapped_th.iter().sum::<f64>() / (n_h as f64);
    let u0 = host_pairs.iter().map(|p| p.2).sum::<f64>() / (n_h as f64);
    let v0 = host_pairs.iter().map(|p| p.3).sum::<f64>() / (n_h as f64);

    // Least-squares affine map (du, dv) -> (dtheta, axis_coord) on continuous unwrapped angles
    let mut ata = [[0.0_f64; 3]; 3];
    let mut atb_th = [0.0_f64; 3];
    let mut atb_ax = [0.0_f64; 3];
    for (idx, &(_, _, u, v, _, h_ax)) in host_pairs.iter().enumerate() {
        let dth = unwrapped_th[idx] - theta_mean;
        let row = [1.0, u - u0, v - v0];
        for r in 0..3 {
            for c in 0..3 {
                ata[r][c] += row[r] * row[c];
            }
            atb_th[r] += row[r] * dth;
            atb_ax[r] += row[r] * h_ax;
        }
    }
    let (Some(c_th), Some(c_ax)) = (solve_3x3(ata, atb_th), solve_3x3(ata, atb_ax)) else {
        return false;
    };

    let host_r_at_ax = |ax_m: f64| -> f64 {
        match cyl_axis {
            CylHostAxis::YAxis {
                origin_y_cm,
                y_sign,
                radius_cm,
                ..
            } => {
                if let Some(taper) = &eff_hints[host_p].taper {
                    let y_cm = (ax_m * 100.0 - origin_y_cm) * (y_sign as f64);
                    if let Some((w_cm, _)) = taper.width_and_mid(y_cm) {
                        return (w_cm / (2.0 * std::f64::consts::PI)).max(0.05) * 0.01;
                    }
                }
                radius_cm.max(0.05) * 0.01
            }
            CylHostAxis::XAxis { radius_cm, .. } => radius_cm.max(0.05) * 0.01,
        }
    };

    let map_cyl_pt = |th: f64, ax_m: f64, rm: f64| -> [f64; 3] {
        match cyl_axis {
            CylHostAxis::YAxis { ox, oz, .. } => [ox + rm * th.sin(), ax_m, oz + rm * th.cos()],
            CylHostAxis::XAxis { oy, oz, .. } => [ax_m, oy + rm * th.cos(), oz + rm * th.sin()],
        }
    };

    // Verify curved fit improves stitch gap over rigid Kabsch (for unpressurized reinforcement
    // patches, accept any clean cylindrical fit that does not worsen stitch gap so the patch wraps
    // outside the curved cylinder wall instead of chordally piercing through it).
    let ext_offset_m = if is_reinf_patch { 0.0022 } else { 0.0005 };
    let mut curved_max_gap = 0.0_f64;
    for &(_, dv, u, v, _, _) in &host_pairs {
        let du = u - u0;
        let dv_uv = v - v0;
        let th = theta_mean + c_th[0] + c_th[1] * du + c_th[2] * dv_uv;
        let ax_m = c_ax[0] + c_ax[1] * du + c_ax[2] * dv_uv;
        let rm = host_r_at_ax(ax_m) + ext_offset_m;
        let p3 = map_cyl_pt(th, ax_m, rm);
        let d = ((p3[0] - positions[dv * 3]).powi(2)
            + (p3[1] - positions[dv * 3 + 1]).powi(2)
            + (p3[2] - positions[dv * 3 + 2]).powi(2))
        .sqrt();
        curved_max_gap = curved_max_gap.max(d);
    }
    if is_reinf_patch {
        if curved_max_gap > rigid_max_gap + 0.015 {
            return false;
        }
    } else if curved_max_gap >= rigid_max_gap * 0.65 {
        return false;
    }

    let r = &piece_ranges[p];
    let mut u_min = f64::INFINITY;
    let mut u_max = f64::NEG_INFINITY;
    let mut v_min = f64::INFINITY;
    let mut v_max = f64::NEG_INFINITY;
    for vi in r.vert_start..r.vert_end {
        u_min = u_min.min(global_uv[vi * 2]);
        u_max = u_max.max(global_uv[vi * 2]);
        v_min = v_min.min(global_uv[vi * 2 + 1]);
        v_max = v_max.max(global_uv[vi * 2 + 1]);
    }
    let u_span = (u_max - u_min).max(1e-4);
    let v_span = (v_max - v_min).max(1e-4);

    for vi in r.vert_start..r.vert_end {
        let u = global_uv[vi * 2];
        let v = global_uv[vi * 2 + 1];
        let du = u - u0;
        let dv_uv = v - v0;
        let th = theta_mean + c_th[0] + c_th[1] * du + c_th[2] * dv_uv;
        let ax_m = c_ax[0] + c_ax[1] * du + c_ax[2] * dv_uv;
        let rm = if is_reinf_patch {
            host_r_at_ax(ax_m) + ext_offset_m
        } else {
            let tu = ((u - u_min) / u_span).clamp(0.0, 1.0);
            let tv = ((v - v_min) / v_span).clamp(0.0, 1.0);
            let bulge = (4.0 * tu * (1.0 - tu)) * (4.0 * tv * (1.0 - tv));
            host_r_at_ax(ax_m) + ext_offset_m + 0.014 * bulge
        };
        let p3 = map_cyl_pt(th, ax_m, rm);
        positions[vi * 3] = p3[0];
        positions[vi * 3 + 1] = p3[1];
        positions[vi * 3 + 2] = p3[2];
    }

    // Ensure the wrapped patch's outward triangle normals point radially outward from the cylinder axis
    let mut radial_dot = 0.0_f64;
    for t in r.tri_start..r.tri_end {
        let i0 = global_triangles[t * 3] * 3;
        let i1 = global_triangles[t * 3 + 1] * 3;
        let i2 = global_triangles[t * 3 + 2] * 3;
        let p0 = DVec3::new(positions[i0], positions[i0 + 1], positions[i0 + 2]);
        let p1 = DVec3::new(positions[i1], positions[i1 + 1], positions[i1 + 2]);
        let p2 = DVec3::new(positions[i2], positions[i2 + 1], positions[i2 + 2]);
        let n = (p1 - p0).cross(p2 - p0);
        let c = (p0 + p1 + p2) / 3.0;
        radial_dot += match cyl_axis {
            CylHostAxis::YAxis { ox, oz, .. } => n.x * (c.x - ox) + n.z * (c.z - oz),
            CylHostAxis::XAxis { oy, oz, .. } => n.y * (c.y - oy) + n.z * (c.z - oz),
        };
    }
    if radial_dot < 0.0 {
        flip_piece_winding(p, piece_ranges, global_triangles, tri_inv_dm);
    }
    true
}

fn flip_piece_winding(
    p_idx: usize,
    piece_ranges: &[PieceMeshRange],
    global_triangles: &mut [usize],
    tri_inv_dm: &mut [f64],
) {
    let r = &piece_ranges[p_idx];
    for t in r.tri_start..r.tri_end {
        global_triangles.swap(t * 3 + 1, t * 3 + 2);
        // Preserve exact warp/weft deformation gradient F = [f0, f1] after swapping e1 <-> e2
        tri_inv_dm.swap(t * 4, t * 4 + 2);
        tri_inv_dm.swap(t * 4 + 1, t * 4 + 3);
    }
}

fn piece_avg_normal_near(
    piece_idx: usize,
    piece_ranges: &[PieceMeshRange],
    positions: &[f64],
    global_triangles: &[usize],
    seam_verts: Option<&HashSet<usize>>,
) -> DVec3 {
    let r = &piece_ranges[piece_idx];
    let mut near_n = DVec3::ZERO;
    let mut all_n = DVec3::ZERO;
    for t in r.tri_start..r.tri_end {
        let v0 = global_triangles[t * 3];
        let v1 = global_triangles[t * 3 + 1];
        let v2 = global_triangles[t * 3 + 2];
        let p0 = DVec3::new(
            positions[v0 * 3],
            positions[v0 * 3 + 1],
            positions[v0 * 3 + 2],
        );
        let p1 = DVec3::new(
            positions[v1 * 3],
            positions[v1 * 3 + 1],
            positions[v1 * 3 + 2],
        );
        let p2 = DVec3::new(
            positions[v2 * 3],
            positions[v2 * 3 + 1],
            positions[v2 * 3 + 2],
        );
        let n = (p1 - p0).cross(p2 - p0);
        all_n += n;
        if let Some(sv) = seam_verts
            && (sv.contains(&v0) || sv.contains(&v1) || sv.contains(&v2))
        {
            near_n += n;
        }
    }
    if near_n.length_squared() > 1e-14 {
        near_n.normalize()
    } else if all_n.length_squared() > 1e-14 {
        all_n.normalize()
    } else {
        DVec3::Z
    }
}

fn piece_centroid_3d(
    piece_idx: usize,
    piece_ranges: &[PieceMeshRange],
    positions: &[f64],
) -> DVec3 {
    let r = &piece_ranges[piece_idx];
    let count = r.vert_end.saturating_sub(r.vert_start);
    if count == 0 {
        return DVec3::ZERO;
    }
    let mut sum = DVec3::ZERO;
    for vi in r.vert_start..r.vert_end {
        sum += DVec3::new(
            positions[vi * 3],
            positions[vi * 3 + 1],
            positions[vi * 3 + 2],
        );
    }
    sum / (count as f64)
}

/// Place unanchored piece `p` onto anchored `host_p` along a stitched seam using an exact 3D
/// dihedral hinge rotation of `angle_deg` degrees (0° = straight tangent continuation,
/// +90° = inward corner toward chamber, -90° = outward corner, 180° = fold-back pouch).
#[allow(clippy::too_many_arguments)]
fn apply_hinge_fold_transform(
    p: usize,
    host_p: usize,
    seam_pairs: &[(usize, usize)],
    angle_deg: f64,
    same_chamber: bool,
    piece_ranges: &[PieceMeshRange],
    positions: &mut [f64],
    global_triangles: &mut [usize],
    tri_inv_dm: &mut [f64],
) -> bool {
    if seam_pairs.len() < 2 {
        return false;
    }
    // Find the two most widely separated stitched vertices on `dst` for a stable hinge tangent
    let mut best_d2 = -1.0_f64;
    let mut best_i = 0usize;
    let mut best_j = 1usize;
    for (i, &(_, dst_a)) in seam_pairs.iter().enumerate() {
        let da = dst_a * 3;
        let pa = DVec3::new(positions[da], positions[da + 1], positions[da + 2]);
        for (j, &(_, dst_b)) in seam_pairs.iter().enumerate().skip(i + 1) {
            let db = dst_b * 3;
            let pb = DVec3::new(positions[db], positions[db + 1], positions[db + 2]);
            let d2 = (pb - pa).length_squared();
            if d2 > best_d2 {
                best_d2 = d2;
                best_i = i;
                best_j = j;
            }
        }
    }
    if best_d2 < 1e-10 {
        return false;
    }

    let sa = seam_pairs[best_i].0 * 3;
    let sb = seam_pairs[best_j].0 * 3;
    let da = seam_pairs[best_i].1 * 3;
    let db = seam_pairs[best_j].1 * 3;
    let s_vec = DVec3::new(
        positions[sb] - positions[sa],
        positions[sb + 1] - positions[sa + 1],
        positions[sb + 2] - positions[sa + 2],
    );
    let d_vec = DVec3::new(
        positions[db] - positions[da],
        positions[db + 1] - positions[da + 1],
        positions[db + 2] - positions[da + 2],
    );
    if s_vec.length_squared() < 1e-10 || d_vec.length_squared() < 1e-10 {
        return false;
    }
    let t_s = s_vec.normalize();
    let t_d = d_vec.normalize();

    let inv_n = 1.0 / (seam_pairs.len() as f64);
    let mut m_s = DVec3::ZERO;
    let mut m_d = DVec3::ZERO;
    let mut dst_seam_set = HashSet::with_capacity(seam_pairs.len());
    let mut src_seam_set = HashSet::with_capacity(seam_pairs.len());
    for &(sv, dv) in seam_pairs {
        m_s += DVec3::new(
            positions[sv * 3],
            positions[sv * 3 + 1],
            positions[sv * 3 + 2],
        );
        m_d += DVec3::new(
            positions[dv * 3],
            positions[dv * 3 + 1],
            positions[dv * 3 + 2],
        );
        src_seam_set.insert(sv);
        dst_seam_set.insert(dv);
    }
    m_s *= inv_n;
    m_d *= inv_n;

    // Host piece outward normal near seam, orthogonalized against hinge tangent t_d
    let n_d_raw = piece_avg_normal_near(
        host_p,
        piece_ranges,
        positions,
        global_triangles,
        Some(&dst_seam_set),
    );
    let mut n_d = n_d_raw - t_d * n_d_raw.dot(t_d);
    if n_d.length_squared() < 1e-10 {
        let fb = if t_d.z.abs() < 0.9 {
            DVec3::Z
        } else {
            DVec3::Y
        };
        n_d = (fb - t_d * fb.dot(t_d)).normalize();
    } else {
        n_d = n_d.normalize();
    }

    // Host piece inward-into-cloth direction u_d (orthogonal to t_d and n_d)
    let c_d = piece_centroid_3d(host_p, piece_ranges, positions);
    let u_d_raw = (c_d - m_d) - t_d * (c_d - m_d).dot(t_d) - n_d * (c_d - m_d).dot(n_d);
    let u_d = if u_d_raw.length_squared() > 1e-10 {
        u_d_raw.normalize()
    } else {
        n_d.cross(t_d).normalize()
    };

    // Source piece inward-into-cloth direction u_s (orthogonal to t_s)
    let c_s = piece_centroid_3d(p, piece_ranges, positions);
    let u_s_raw = (c_s - m_s) - t_s * (c_s - m_s).dot(t_s);
    let u_s = if u_s_raw.length_squared() > 1e-10 {
        u_s_raw.normalize()
    } else {
        let fb = if t_s.y.abs() < 0.9 {
            DVec3::Y
        } else {
            DVec3::X
        };
        (fb - t_s * fb.dot(t_s)).normalize()
    };
    let w_s = t_s.cross(u_s).normalize();

    let phi = angle_deg.to_radians();
    let u_target = (-phi.cos() * u_d - phi.sin() * n_d).normalize();
    let w_target = t_d.cross(u_target).normalize();

    let rot =
        DMat3::from_cols(t_d, u_target, w_target) * DMat3::from_cols(t_s, u_s, w_s).transpose();

    let r = &piece_ranges[p];
    for vi in r.vert_start..r.vert_end {
        let v = DVec3::new(
            positions[vi * 3],
            positions[vi * 3 + 1],
            positions[vi * 3 + 2],
        );
        let nv = rot * (v - m_s) + m_d;
        positions[vi * 3] = nv.x;
        positions[vi * 3 + 1] = nv.y;
        positions[vi * 3 + 2] = nv.z;
    }

    // For FoldBack (~180° pouch seams), gently offset interior vertices along -n_d so the two
    // layers start with positive enclosed volume and zero coplanar self-intersection.
    if angle_deg.abs() > 165.0 {
        let mut max_perp = 0.0_f64;
        for vi in r.vert_start..r.vert_end {
            let v = DVec3::new(
                positions[vi * 3],
                positions[vi * 3 + 1],
                positions[vi * 3 + 2],
            );
            let perp = (v - m_d).dot(u_target).abs();
            max_perp = max_perp.max(perp);
        }
        if max_perp > 1e-4 {
            let bulge = (max_perp * 0.14).clamp(0.008, 0.025);
            for vi in r.vert_start..r.vert_end {
                if src_seam_set.contains(&vi) {
                    continue;
                }
                let v = DVec3::new(
                    positions[vi * 3],
                    positions[vi * 3 + 1],
                    positions[vi * 3 + 2],
                );
                let frac = ((v - m_d).dot(u_target).abs() / max_perp).clamp(0.0, 1.0);
                let off = -n_d * (bulge * frac);
                positions[vi * 3] += off.x;
                positions[vi * 3 + 1] += off.y;
                positions[vi * 3 + 2] += off.z;
            }
        }
    }

    // Align outward triangle normal continuously with host across the fold angle
    if same_chamber {
        let expected_n = (phi.cos() * n_d - phi.sin() * u_d).normalize();
        let actual_n = piece_avg_normal_near(p, piece_ranges, positions, global_triangles, None);
        if actual_n.dot(expected_n) < 0.0 {
            flip_piece_winding(p, piece_ranges, global_triangles, tri_inv_dm);
        }
    }
    true
}

/// Detect closed longitudinal rings of `N >= 2` unhinted strips sewn side-to-side (e.g. 2-panel
/// split cylinders or 4-panel box tubes with Auto/CurveIn seams) and wrap them smoothly around
/// a zero-gap cylinder so end caps align coaxially and inflation starts crumple-free.
#[allow(clippy::too_many_arguments)]
fn detect_and_wrap_multipanel_tube_rings(
    project: &InflatableProject,
    piece_ranges: &[PieceMeshRange],
    eff_hints: &mut [EffectiveHint],
    global_uv: &[f64],
    positions: &mut [f64],
    global_triangles: &mut [usize],
    tri_inv_dm: &mut [f64],
    vert_piece_idx: &[usize],
    stitches: &[SeamStitch],
    anchored: &mut [bool],
) {
    let n_p = piece_ranges.len();
    if n_p < 2 || stitches.is_empty() {
        return;
    }

    let piece_id_to_range: HashMap<&str, usize> = piece_ranges
        .iter()
        .enumerate()
        .map(|(ri, r)| (r.piece_id.as_str(), ri))
        .collect();
    let all_sides: Vec<Vec<BoundarySide>> = piece_ranges
        .iter()
        .map(|r| get_boundary_sides(&project.pieces[r.piece_idx]))
        .collect();

    let mut has_explicit_fold = vec![false; n_p];
    for seam in &project.seams {
        if !matches!(seam.fold_hint, SeamFoldHint::Auto | SeamFoldHint::CurveIn) {
            for m in &seam.members {
                if let Some(&ri) = piece_id_to_range.get(m.piece_id.as_str()) {
                    has_explicit_fold[ri] = true;
                }
            }
        }
    }

    let eligible: Vec<bool> = (0..n_p)
        .map(|ri| {
            if anchored[ri] || eff_hints[ri].hint.is_some() || has_explicit_fold[ri] {
                return false;
            }
            let pc = &project.pieces[piece_ranges[ri].piece_idx];
            pc.chamber_in.is_some()
                && pc.chamber_out.is_none()
                && !matches!(pc.parametric, ParametricMeta::Circle { .. })
                && all_sides[ri].len() >= 3
        })
        .collect();

    // Directed panel-to-panel seam edges: from (p, side_p) -> (q, side_q, seam_idx)
    #[derive(Clone, Copy)]
    struct PanelEdge {
        from_side: usize,
        to_piece: usize,
        to_side: usize,
        seam_idx: usize,
    }
    let mut adj: Vec<Vec<PanelEdge>> = vec![Vec::new(); n_p];
    for (s_idx, seam) in project.seams.iter().enumerate() {
        if !matches!(seam.fold_hint, SeamFoldHint::Auto | SeamFoldHint::CurveIn) {
            continue;
        }
        if seam.members.len() != 2 {
            continue;
        }
        let (m0, m1) = (&seam.members[0], &seam.members[1]);
        if m0.kind != SeamMemberKind::Boundary || m1.kind != SeamMemberKind::Boundary {
            continue;
        }
        let (Some(&p0), Some(&p1)) = (
            piece_id_to_range.get(m0.piece_id.as_str()),
            piece_id_to_range.get(m1.piece_id.as_str()),
        ) else {
            continue;
        };
        if p0 == p1 || !eligible[p0] || !eligible[p1] {
            continue;
        }
        if project.pieces[piece_ranges[p0].piece_idx].chamber_in
            != project.pieces[piece_ranges[p1].piece_idx].chamber_in
        {
            continue;
        }
        let (Some(s0), Some(s1)) = (m0.side_index, m1.side_index) else {
            continue;
        };
        let Some(bs0) = all_sides[p0].iter().find(|s| s.side_index == s0) else {
            continue;
        };
        let Some(bs1) = all_sides[p1].iter().find(|s| s.side_index == s1) else {
            continue;
        };
        if bs0.is_full_loop || bs1.is_full_loop || bs0.hole_id.is_some() || bs1.hole_id.is_some() {
            continue;
        }
        adj[p0].push(PanelEdge {
            from_side: s0,
            to_piece: p1,
            to_side: s1,
            seam_idx: s_idx,
        });
        adj[p1].push(PanelEdge {
            from_side: s1,
            to_piece: p0,
            to_side: s0,
            seam_idx: s_idx,
        });
    }

    // Check whether entering `ri` at `in_side` and exiting at `out_side` spans horizontally (true)
    // or vertically (false) across opposite sides of the panel.
    let opposite_span_axis = |ri: usize, in_side: usize, out_side: usize| -> Option<bool> {
        if in_side == out_side {
            return None;
        }
        let sa = all_sides[ri].iter().find(|s| s.side_index == in_side)?;
        let sb = all_sides[ri].iter().find(|s| s.side_index == out_side)?;
        let len_max = sa.length_cm.max(sb.length_cm);
        let len_min = sa.length_cm.min(sb.length_cm);
        if len_max < 2.0 || len_min < len_max * 0.65 {
            return None;
        }
        let dx = (sb.midpoint.x - sa.midpoint.x).abs();
        let dy = (sb.midpoint.y - sa.midpoint.y).abs();
        if dx > dy * 1.2 && dx > 2.0 {
            Some(true) // horizontal span -> vertical cylinder (Y axis)
        } else if dy > dx * 1.2 && dy > 2.0 {
            Some(false) // vertical span -> horizontal cylinder (X axis)
        } else {
            None
        }
    };

    let mut used_in_ring = vec![false; n_p];
    for start in 0..n_p {
        if used_in_ring[start] || !eligible[start] || adj[start].len() < 2 {
            continue;
        }
        // Try starting a cycle from each outgoing edge of `start`
        type RingStep = (usize, usize, usize, usize);
        type RingDfsState = (usize, usize, Option<bool>, Vec<RingStep>);
        let mut found_cycle: Option<(bool, Vec<RingStep>)> = None;
        'outer: for &first_e in &adj[start] {
            // DFS state: current piece, entry side, path of (piece, in_side, out_side, out_seam)
            // First step leaves `start` via `first_e.from_side`
            let mut stack: Vec<RingDfsState> = vec![(
                first_e.to_piece,
                first_e.to_side,
                None,
                vec![(start, usize::MAX, first_e.from_side, first_e.seam_idx)],
            )];
            while let Some((cur, cur_in_side, axis_opt, path)) = stack.pop() {
                if path.len() > 10 {
                    continue;
                }
                for &next_e in &adj[cur] {
                    // Never immediately traverse back over the exact same seam we entered on
                    if next_e.seam_idx == path.last().unwrap().3 {
                        continue;
                    }
                    let Some(panel_horiz) = opposite_span_axis(cur, cur_in_side, next_e.from_side)
                    else {
                        continue;
                    };
                    if let Some(ax) = axis_opt
                        && ax != panel_horiz
                    {
                        continue;
                    }
                    if next_e.to_piece == start {
                        // Closing back onto `start`: check `start`'s entry side vs its exit side
                        let start_out = path[0].2;
                        if let Some(start_horiz) =
                            opposite_span_axis(start, next_e.to_side, start_out)
                            && start_horiz == panel_horiz
                        {
                            let mut cycle = path.clone();
                            cycle[0].1 = next_e.to_side;
                            cycle.push((cur, cur_in_side, next_e.from_side, next_e.seam_idx));
                            found_cycle = Some((panel_horiz, cycle));
                            break 'outer;
                        }
                        continue;
                    }
                    if used_in_ring[next_e.to_piece]
                        || path.iter().any(|&(pp, _, _, _)| pp == next_e.to_piece)
                    {
                        continue;
                    }
                    let mut next_path = path.clone();
                    next_path.push((cur, cur_in_side, next_e.from_side, next_e.seam_idx));
                    stack.push((
                        next_e.to_piece,
                        next_e.to_side,
                        Some(panel_horiz),
                        next_path,
                    ));
                }
            }
        }

        let Some((horiz_span, cycle)) = found_cycle else {
            continue;
        };
        let k_len = cycle.len();
        if k_len < 2 {
            continue;
        }

        // Compute per-panel circumferential span & seam-matched axial alignment
        let mut spans_cm = Vec::with_capacity(k_len);
        let mut in_coords_cm = Vec::with_capacity(k_len);
        let mut span_dirs = Vec::with_capacity(k_len);
        let mut axial_dirs = vec![1.0_f64; k_len];
        let mut axial_shifts_cm = vec![0.0_f64; k_len];

        for &(pi, in_s, out_s, _) in &cycle {
            let sa = all_sides[pi].iter().find(|s| s.side_index == in_s).unwrap();
            let sb = all_sides[pi]
                .iter()
                .find(|s| s.side_index == out_s)
                .unwrap();
            let (c_in, c_out) = if horiz_span {
                (sa.midpoint.x, sb.midpoint.x)
            } else {
                (sa.midpoint.y, sb.midpoint.y)
            };
            spans_cm.push((c_out - c_in).abs().max(0.5));
            in_coords_cm.push(c_in);
            span_dirs.push(if c_out >= c_in { 1.0 } else { -1.0 });
        }

        // Propagate axial alignment (y for vertical cylinder, x for horizontal) across seams
        for idx in 1..k_len {
            let prev_p = cycle[idx - 1].0;
            let cur_p = cycle[idx].0;
            let seam_idx = cycle[idx - 1].3;
            let mut prev_ax = Vec::new();
            let mut cur_ax = Vec::new();
            for st in stitches {
                if st.seam_idx != seam_idx {
                    continue;
                }
                let pa = vert_piece_idx[st.v_a];
                let pb = vert_piece_idx[st.v_b];
                let (vp, vc) = if pa == prev_p && pb == cur_p {
                    (st.v_a, st.v_b)
                } else if pb == prev_p && pa == cur_p {
                    (st.v_b, st.v_a)
                } else {
                    continue;
                };
                let ax_p_raw = if horiz_span {
                    global_uv[vp * 2 + 1] * 100.0
                } else {
                    global_uv[vp * 2] * 100.0
                };
                let ax_c_raw = if horiz_span {
                    global_uv[vc * 2 + 1] * 100.0
                } else {
                    global_uv[vc * 2] * 100.0
                };
                prev_ax.push(ax_p_raw * axial_dirs[idx - 1] + axial_shifts_cm[idx - 1]);
                cur_ax.push(ax_c_raw);
            }
            if prev_ax.len() >= 2 {
                let n = prev_ax.len() as f64;
                let mp = prev_ax.iter().sum::<f64>() / n;
                let mc = cur_ax.iter().sum::<f64>() / n;
                let cov: f64 = prev_ax
                    .iter()
                    .zip(&cur_ax)
                    .map(|(&a, &b)| (a - mp) * (b - mc))
                    .sum();
                let dir = if cov >= 0.0 { 1.0 } else { -1.0 };
                axial_dirs[idx] = dir;
                axial_shifts_cm[idx] = mp - dir * mc;
            }
        }

        let total_circ: f64 = spans_cm.iter().sum();
        let radius_cm = total_circ / (2.0 * std::f64::consts::PI);
        if radius_cm < 0.3 {
            continue;
        }

        // Compute centered axial offset across all panels in the ring
        let mut ax_min = f64::INFINITY;
        let mut ax_max = f64::NEG_INFINITY;
        for (idx, &(pi, _, _, _)) in cycle.iter().enumerate() {
            let r = &piece_ranges[pi];
            for vi in r.vert_start..r.vert_end {
                let raw = if horiz_span {
                    global_uv[vi * 2 + 1] * 100.0
                } else {
                    global_uv[vi * 2] * 100.0
                };
                let a = raw * axial_dirs[idx] + axial_shifts_cm[idx];
                ax_min = ax_min.min(a);
                ax_max = ax_max.max(a);
            }
        }
        let ax_center = 0.5 * (ax_min + ax_max);

        let mut theta_acc = 0.0_f64;
        for (idx, &(pi, _, _, _)) in cycle.iter().enumerate() {
            let r = &piece_ranges[pi];
            let c_in = in_coords_cm[idx];
            let s_dir = span_dirs[idx];
            let a_dir = axial_dirs[idx];
            let a_shift = axial_shifts_cm[idx] - ax_center;
            for vi in r.vert_start..r.vert_end {
                let u_cm = global_uv[vi * 2] * 100.0;
                let v_cm = global_uv[vi * 2 + 1] * 100.0;
                if horiz_span {
                    let s_x = (u_cm - c_in) * s_dir;
                    let theta = theta_acc + s_x / radius_cm;
                    positions[vi * 3] = (radius_cm * theta.sin()) * 0.01;
                    positions[vi * 3 + 1] = (v_cm * a_dir + a_shift) * 0.01;
                    positions[vi * 3 + 2] = (radius_cm * theta.cos()) * 0.01;
                } else {
                    let s_y = (v_cm - c_in) * s_dir;
                    let theta = theta_acc + s_y / radius_cm;
                    positions[vi * 3] = (u_cm * a_dir + a_shift) * 0.01;
                    positions[vi * 3 + 1] = (radius_cm * theta.sin()) * 0.01;
                    positions[vi * 3 + 2] = (radius_cm * theta.cos()) * 0.01;
                }
            }
            // Verify strict outward radial triangle normals for this panel
            let mut radial_dot_sum = 0.0_f64;
            for t in r.tri_start..r.tri_end {
                let v0 = global_triangles[t * 3] * 3;
                let v1 = global_triangles[t * 3 + 1] * 3;
                let v2 = global_triangles[t * 3 + 2] * 3;
                let p0 = DVec3::new(positions[v0], positions[v0 + 1], positions[v0 + 2]);
                let p1 = DVec3::new(positions[v1], positions[v1 + 1], positions[v1 + 2]);
                let p2 = DVec3::new(positions[v2], positions[v2 + 1], positions[v2 + 2]);
                let n = (p1 - p0).cross(p2 - p0);
                let c = (p0 + p1 + p2) / 3.0;
                let rad = if horiz_span {
                    DVec3::new(c.x, 0.0, c.z)
                } else {
                    DVec3::new(0.0, c.y, c.z)
                };
                radial_dot_sum += n.dot(rad);
            }
            if radial_dot_sum < 0.0 {
                flip_piece_winding(pi, piece_ranges, global_triangles, tri_inv_dm);
            }

            eff_hints[pi].hint = Some(if horiz_span {
                Init3DHint::Cylinder {
                    radius_cm,
                    origin_cm: [0.0, 0.0, 0.0],
                    angle_offset_rad: theta_acc,
                    y_sign: if a_dir >= 0.0 { 1 } else { -1 },
                    normal_outward: true,
                }
            } else {
                Init3DHint::CylinderX {
                    radius_cm,
                    origin_cm: [0.0, 0.0, 0.0],
                    angle_offset_rad: theta_acc,
                    x_sign: if a_dir >= 0.0 { 1 } else { -1 },
                    normal_outward: true,
                    wrap_y: true,
                }
            });
            anchored[pi] = true;
            used_in_ring[pi] = true;
            theta_acc += spans_cm[idx] / radius_cm;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn align_seam_connected_pieces(
    project: &InflatableProject,
    piece_ranges: &[PieceMeshRange],
    eff_hints: &mut [EffectiveHint],
    global_uv: &[f64],
    positions: &mut [f64],
    global_triangles: &mut [usize],
    tri_inv_dm: &mut [f64],
    vert_piece_idx: &[usize],
    stitches: &[SeamStitch],
) {
    let n_p = piece_ranges.len();
    if n_p < 2 || stitches.is_empty() {
        return;
    }

    let mut anchored: Vec<bool> = eff_hints.iter().map(|h| h.explicit).collect();

    // First detect & cleanly wrap any unhinted multi-panel closed tube rings (2-panel, 3-panel, 4-panel...)
    detect_and_wrap_multipanel_tube_rings(
        project,
        piece_ranges,
        eff_hints,
        global_uv,
        positions,
        global_triangles,
        tri_inv_dm,
        vert_piece_idx,
        stitches,
        &mut anchored,
    );

    if !anchored.iter().any(|&a| a) {
        // Prefer anchoring an auto-detected 3D cylinder (keeps tube upright) before falling back to piece 0
        if let Some(cyl_idx) = eff_hints.iter().position(|h| h.hint.is_some()) {
            anchored[cyl_idx] = true;
        } else {
            anchored[0] = true;
        }
    }

    // Two-tier BFS priority:
    // - When `allow_auto_collinear == false`, place pieces that have an explicit SeamFoldHint or a
    //   well-constrained non-collinear Kabsch fit first (so e.g. end caps wait until all walls of a
    //   box tube are folded into 3D before aligning across the full rim!).
    // - Once no more high-priority pieces can advance, enable `allow_auto_collinear = true` to place
    //   remaining single-edge Auto hinges cleanly at 0° tangent continuation.
    let mut allow_auto_collinear = false;
    let mut pass = 0;
    while pass < n_p * 2 + 4 {
        let mut changed = false;
        pass += 1;
        for p in 0..n_p {
            if anchored[p] {
                continue;
            }
            let mut src = Vec::new();
            let mut dst = Vec::new();
            let mut stitch_pairs: Vec<(usize, usize, usize)> = Vec::new();
            let mut seam_groups: HashMap<(usize, usize), Vec<(usize, usize)>> = HashMap::new();
            for st in stitches {
                let pa = vert_piece_idx[st.v_a];
                let pb = vert_piece_idx[st.v_b];
                if pa == p && pb != p && anchored[pb] {
                    src.push(DVec3::new(
                        positions[st.v_a * 3],
                        positions[st.v_a * 3 + 1],
                        positions[st.v_a * 3 + 2],
                    ));
                    dst.push(DVec3::new(
                        positions[st.v_b * 3],
                        positions[st.v_b * 3 + 1],
                        positions[st.v_b * 3 + 2],
                    ));
                    stitch_pairs.push((st.v_a, st.v_b, pb));
                    seam_groups
                        .entry((st.seam_idx, pb))
                        .or_default()
                        .push((st.v_a, st.v_b));
                } else if pb == p && pa != p && anchored[pa] {
                    src.push(DVec3::new(
                        positions[st.v_b * 3],
                        positions[st.v_b * 3 + 1],
                        positions[st.v_b * 3 + 2],
                    ));
                    dst.push(DVec3::new(
                        positions[st.v_a * 3],
                        positions[st.v_a * 3 + 1],
                        positions[st.v_a * 3 + 2],
                    ));
                    stitch_pairs.push((st.v_b, st.v_a, pa));
                    seam_groups
                        .entry((st.seam_idx, pa))
                        .or_default()
                        .push((st.v_b, st.v_a));
                }
            }
            if src.is_empty() {
                continue;
            }

            // Check if any connecting seam carries an explicit user SeamFoldHint
            let explicit_fold = seam_groups
                .iter()
                .filter_map(|(&(s_idx, host_p), pairs)| {
                    let deg = project.seams.get(s_idx)?.fold_hint.angle_deg()?;
                    Some((pairs.len(), host_p, deg, pairs.as_slice()))
                })
                .max_by_key(|&(cnt, _, _, _)| cnt);

            let rigid_opt = if explicit_fold.is_none() {
                compute_rigid_transform_3d(&src, &dst)
            } else {
                None
            };
            if explicit_fold.is_none() && rigid_opt.is_none() && !allow_auto_collinear {
                continue;
            }

            let r = &piece_ranges[p];
            let mut placed_by_explicit_fold = false;
            if let Some((_, host_p, angle_deg, pairs)) = explicit_fold {
                let same_ch = project.pieces[piece_ranges[p].piece_idx].chamber_in
                    == project.pieces[piece_ranges[host_p].piece_idx].chamber_in;
                if apply_hinge_fold_transform(
                    p,
                    host_p,
                    pairs,
                    angle_deg,
                    same_ch,
                    piece_ranges,
                    positions,
                    global_triangles,
                    tri_inv_dm,
                ) {
                    placed_by_explicit_fold = true;
                    // Preserve mutually consistent user-directed normal orientation on both sides
                    // of the explicit fold hinge against later auto-flip heuristics.
                    eff_hints[p].explicit = true;
                    eff_hints[host_p].explicit = true;
                }
            }

            if !placed_by_explicit_fold {
                if let Some((rot, trans)) = rigid_opt {
                    for vi in r.vert_start..r.vert_end {
                        let v = DVec3::new(
                            positions[vi * 3],
                            positions[vi * 3 + 1],
                            positions[vi * 3 + 2],
                        );
                        let nv = rot * v + trans;
                        positions[vi * 3] = nv.x;
                        positions[vi * 3 + 1] = nv.y;
                        positions[vi * 3 + 2] = nv.z;
                    }

                    // Disambiguate end-to-end curved cylinders that Kabsch could telescope 180° inside host
                    if eff_hints[p].hint.is_some()
                        && seam_groups.len() == 1
                        && let Some((&(_, host_p), pairs)) = seam_groups.iter().next()
                        && eff_hints[host_p].hint.is_some()
                        && pairs.len() >= 3
                    {
                        let inv_k = 1.0 / (pairs.len() as f64);
                        let mut m_d = DVec3::ZERO;
                        for &(_, dv) in pairs {
                            m_d += DVec3::new(
                                positions[dv * 3],
                                positions[dv * 3 + 1],
                                positions[dv * 3 + 2],
                            );
                        }
                        m_d *= inv_k;
                        let c_host = piece_centroid_3d(host_p, piece_ranges, positions);
                        let c_self = piece_centroid_3d(p, piece_ranges, positions);
                        if (c_self - m_d).dot(c_host - m_d) > 1e-4 {
                            // Find rim normal via cross product of two rim chords
                            let p0 = DVec3::new(
                                positions[pairs[0].1 * 3],
                                positions[pairs[0].1 * 3 + 1],
                                positions[pairs[0].1 * 3 + 2],
                            );
                            let p1 = DVec3::new(
                                positions[pairs[pairs.len() / 3].1 * 3],
                                positions[pairs[pairs.len() / 3].1 * 3 + 1],
                                positions[pairs[pairs.len() / 3].1 * 3 + 2],
                            );
                            let p2 = DVec3::new(
                                positions[pairs[(2 * pairs.len()) / 3].1 * 3],
                                positions[pairs[(2 * pairs.len()) / 3].1 * 3 + 1],
                                positions[pairs[(2 * pairs.len()) / 3].1 * 3 + 2],
                            );
                            let rim_n = (p1 - p0).cross(p2 - p0);
                            if rim_n.length_squared() > 1e-10 {
                                let rn = rim_n.normalize();
                                // Reflect across the rim plane and reverse winding so cylinder extends outward
                                for vi in r.vert_start..r.vert_end {
                                    let v = DVec3::new(
                                        positions[vi * 3],
                                        positions[vi * 3 + 1],
                                        positions[vi * 3 + 2],
                                    );
                                    let nv = v - 2.0 * (v - m_d).dot(rn) * rn;
                                    positions[vi * 3] = nv.x;
                                    positions[vi * 3 + 1] = nv.y;
                                    positions[vi * 3 + 2] = nv.z;
                                }
                                flip_piece_winding(p, piece_ranges, global_triangles, tri_inv_dm);
                            }
                        }
                    }

                    // If two flat pieces are sewn together along 2+ seams (e.g. curved 2-panel tube
                    // or flat pillow pouch), Kabsch places them coplanarly with zero volume; gently
                    // puff the two sheets apart along opposing normals while keeping seams closed!
                    if eff_hints[p].hint.is_none() && seam_groups.len() >= 2 {
                        let host_p = stitch_pairs[0].2;
                        if eff_hints[host_p].hint.is_none()
                            && stitch_pairs.iter().all(|&(_, _, hp)| hp == host_p)
                        {
                            let n_host = piece_avg_normal_near(
                                host_p,
                                piece_ranges,
                                positions,
                                global_triangles,
                                None,
                            );
                            let c_host = piece_centroid_3d(host_p, piece_ranges, positions);
                            let mut max_plane_dist = 0.0_f64;
                            let mut min_xy = DVec3::splat(f64::INFINITY);
                            let mut max_xy = DVec3::splat(f64::NEG_INFINITY);
                            for vi in r.vert_start..r.vert_end {
                                let v = DVec3::new(
                                    positions[vi * 3],
                                    positions[vi * 3 + 1],
                                    positions[vi * 3 + 2],
                                );
                                max_plane_dist = max_plane_dist.max((v - c_host).dot(n_host).abs());
                                min_xy = min_xy.min(v);
                                max_xy = max_xy.max(v);
                            }
                            if max_plane_dist < 0.005 {
                                let p_piece = &project.pieces[piece_ranges[p].piece_idx];
                                let is_reinf =
                                    p_piece.chamber_in.is_none() && p_piece.chamber_out.is_none();
                                if is_reinf {
                                    // Unpressurized reinforcement patch on a flat host: offset cleanly
                                    // to the exterior (+1.5 mm along host outward normal) without puffing.
                                    let off = n_host * 0.0015;
                                    for vi in r.vert_start..r.vert_end {
                                        positions[vi * 3] += off.x;
                                        positions[vi * 3 + 1] += off.y;
                                        positions[vi * 3 + 2] += off.z;
                                    }
                                    let n_p = piece_avg_normal_near(
                                        p,
                                        piece_ranges,
                                        positions,
                                        global_triangles,
                                        None,
                                    );
                                    if n_p.dot(n_host) < 0.0 {
                                        flip_piece_winding(
                                            p,
                                            piece_ranges,
                                            global_triangles,
                                            tri_inv_dm,
                                        );
                                    }
                                } else {
                                    let seam_src: HashSet<usize> =
                                        stitch_pairs.iter().map(|&(sv, _, _)| sv).collect();
                                    let seam_dst: HashSet<usize> =
                                        stitch_pairs.iter().map(|&(_, dv, _)| dv).collect();
                                    let span = (max_xy - min_xy).length().max(0.05);
                                    let bulge = (span * 0.04).clamp(0.006, 0.020);
                                    let apply_bulge =
                                        |piece_i: usize,
                                         seam_set: &HashSet<usize>,
                                         dir: DVec3,
                                         pos: &mut [f64]| {
                                            let pr = &piece_ranges[piece_i];
                                            let seam_pts: Vec<DVec3> = seam_set
                                                .iter()
                                                .map(|&vi| {
                                                    DVec3::new(
                                                        pos[vi * 3],
                                                        pos[vi * 3 + 1],
                                                        pos[vi * 3 + 2],
                                                    )
                                                })
                                                .collect();
                                            if seam_pts.is_empty() {
                                                return;
                                            }
                                            let mut max_d = 0.0_f64;
                                            let mut dists =
                                                Vec::with_capacity(pr.vert_end - pr.vert_start);
                                            for vi in pr.vert_start..pr.vert_end {
                                                if seam_set.contains(&vi) {
                                                    dists.push(0.0);
                                                    continue;
                                                }
                                                let v = DVec3::new(
                                                    pos[vi * 3],
                                                    pos[vi * 3 + 1],
                                                    pos[vi * 3 + 2],
                                                );
                                                let mut dmin = f64::INFINITY;
                                                for &sp in &seam_pts {
                                                    dmin = dmin.min((v - sp).length());
                                                }
                                                max_d = max_d.max(dmin);
                                                dists.push(dmin);
                                            }
                                            if max_d > 1e-4 {
                                                for (k, vi) in
                                                    (pr.vert_start..pr.vert_end).enumerate()
                                                {
                                                    let f = (dists[k] / max_d).clamp(0.0, 1.0);
                                                    let off = dir * (bulge * f);
                                                    pos[vi * 3] += off.x;
                                                    pos[vi * 3 + 1] += off.y;
                                                    pos[vi * 3 + 2] += off.z;
                                                }
                                            }
                                        };
                                    apply_bulge(host_p, &seam_dst, n_host, positions);
                                    apply_bulge(p, &seam_src, -n_host, positions);
                                    // Ensure opposing outward normals for the two pouch layers
                                    let n_p = piece_avg_normal_near(
                                        p,
                                        piece_ranges,
                                        positions,
                                        global_triangles,
                                        None,
                                    );
                                    if n_p.dot(n_host) > 0.0 {
                                        flip_piece_winding(
                                            p,
                                            piece_ranges,
                                            global_triangles,
                                            tri_inv_dm,
                                        );
                                    }
                                }
                            }
                        }
                    }
                } else {
                    // Collinear straight-edge hinge: use exact 0° flat continuation instead of
                    // translation-only so sewn flaps/panels extend cleanly without slicing through.
                    let mut placed_collinear = false;
                    if let Some((&(_, host_p), pairs)) =
                        seam_groups.iter().max_by_key(|(_, v)| v.len())
                    {
                        let same_ch = project.pieces[piece_ranges[p].piece_idx].chamber_in
                            == project.pieces[piece_ranges[host_p].piece_idx].chamber_in;
                        placed_collinear = apply_hinge_fold_transform(
                            p,
                            host_p,
                            pairs,
                            0.0,
                            same_ch,
                            piece_ranges,
                            positions,
                            global_triangles,
                            tri_inv_dm,
                        );
                    }
                    if !placed_collinear {
                        let inv_n = 1.0 / (src.len() as f64);
                        let delta = dst.iter().copied().sum::<DVec3>() * inv_n
                            - src.iter().copied().sum::<DVec3>() * inv_n;
                        for vi in r.vert_start..r.vert_end {
                            positions[vi * 3] += delta.x;
                            positions[vi * 3 + 1] += delta.y;
                            positions[vi * 3 + 2] += delta.z;
                        }
                    }
                }
            }
            // If a flat patch spans a curved cylinder/frustum arc, conformally wrap it onto the
            // exterior of the host surface so it starts intersection-free instead of slicing through.
            if !placed_by_explicit_fold {
                let mut rigid_max_gap = 0.0_f64;
                for &(sv, dv, _) in &stitch_pairs {
                    let d = ((positions[sv * 3] - positions[dv * 3]).powi(2)
                        + (positions[sv * 3 + 1] - positions[dv * 3 + 1]).powi(2)
                        + (positions[sv * 3 + 2] - positions[dv * 3 + 2]).powi(2))
                    .sqrt();
                    rigid_max_gap = rigid_max_gap.max(d);
                }
                let _ = try_wrap_patch_onto_cylinder_host(
                    piece_ranges,
                    eff_hints,
                    project,
                    p,
                    &stitch_pairs,
                    global_uv,
                    positions,
                    global_triangles,
                    tri_inv_dm,
                    rigid_max_gap,
                );
            }
            anchored[p] = true;
            changed = true;
            allow_auto_collinear = false;
        }
        if !changed {
            if !allow_auto_collinear {
                allow_auto_collinear = true;
            } else {
                break;
            }
        }
    }
}

/// Refines `Init3DHint::LensCurved` pieces into seam-matched, length-preserving outward elliptical
/// arches after seam stitches & neighbor placements are known.
///
/// Without this, wide bellows lenses (e.g. 28-34 cm lifting-arm lenses on Ø22 cm cylinders) get
/// squashed axially by 9-11x into a flat strip and stretched +50% circumferentially, causing
/// immediate Frame-1 self-contacts and buckling intersections at fine mesh resolutions (`<= 1.2 cm`).
/// Meanwhile zero-gap joints (e.g. knee actuator) keep their tight axial rim (`~2.2 * r_scale`)
/// while relieving interior axial compression into a smooth outward radial dome.
fn refine_lens_curved_arches(
    project: &InflatableProject,
    piece_ranges: &[PieceMeshRange],
    eff_hints: &[EffectiveHint],
    global_uv: &[f64],
    global_positions: &mut [f64],
    vert_piece_idx: &[usize],
    seam_stitches: &[SeamStitch],
) {
    for (p, range) in piece_ranges.iter().enumerate() {
        let Some(Init3DHint::LensCurved {
            origin_cm,
            radius_cm,
            center_angle_rad,
            angular_span_rad,
            radial_offset_cm,
            axis_x,
            rot_euler_deg,
        }) = eff_hints[p].hint
        else {
            continue;
        };
        let piece = &project.pieces[range.piece_idx];
        let b = get_piece_bounds(piece);
        let half_l = (b.width * 0.5).max(1e-4);
        let half_w = (b.height * 0.5).max(1e-4);
        let cx = (b.min_x + b.max_x) * 0.5;
        let cy = (b.min_y + b.max_y) * 0.5;
        let r_base = radius_cm.max(0.05);
        let r_scale = r_base / 15.0;
        let default_ax = 2.2 * r_scale;
        let q_rot = euler_deg_to_quat(rot_euler_deg);
        let origin_vec = DVec3::from_array(origin_cm);
        let ax_dir = q_rot * if axis_x { DVec3::X } else { DVec3::Y };

        // Measure the actual axial half-opening of neighboring seam partners (e.g. miter cuts)
        let mut partner_ax_cm = 0.0_f64;
        for st in seam_stitches {
            let pa = vert_piece_idx[st.v_a];
            let pb = vert_piece_idx[st.v_b];
            let other = if pa == p && pb != p {
                Some(st.v_b)
            } else if pb == p && pa != p {
                Some(st.v_a)
            } else {
                None
            };
            if let Some(ov) = other {
                let ov_cm = DVec3::new(
                    global_positions[ov * 3] * 100.0,
                    global_positions[ov * 3 + 1] * 100.0,
                    global_positions[ov * 3 + 2] * 100.0,
                );
                let d_cm = (ov_cm - origin_vec).dot(ax_dir).abs();
                partner_ax_cm = partner_ax_cm.max(d_cm);
            }
        }

        // Preserve tight zero/small-gap lens placement (e.g. knee actuator, compression <= 5x)
        // and only arch wide/mitered bellows lenses whose default placement would heavily
        // compress (>5x) or open a large axial seam gap (> 1.5x default_ax).
        if partner_ax_cm <= default_ax * 1.5 && half_w <= default_ax * 5.0 {
            continue;
        }

        // Smooth, shear-free outward elliptical arch matched to neighboring miter rim opening:
        // - Opens axial span to `rim_half_ax` (~0.60-0.75x of rest half-width instead of 0.09x),
        //   keeping fine-mesh initial edge lengths >> d_contact with zero Frame-1 self-contacts.
        // - Uses a modest outward radial arch (`<= 2.5 * r_scale`) and a v-INDEPENDENT angular
        //   span scaling (`r_base / r_ref`) so there is zero artificial hoop shear (`dtheta/dv = 0`)
        //   and no oversized initial pocket volume that collapses when Chamber 2 vents.
        // Not `clamp`: on tiny or degenerate lenses `default_ax` can exceed `0.75 * half_w`,
        // and `clamp` panics when min > max.
        let rim_half_ax = partner_ax_cm.max(default_ax).min(0.75 * half_w);
        let arch_h = (2.5 * r_scale).min(0.30 * half_w);
        let r_ref = (r_base + radial_offset_cm + 0.5 * arch_h).max(0.05);
        let eff_span = angular_span_rad * (r_base / r_ref).min(1.0);

        for vi in range.vert_start..range.vert_end {
            let x_cm = global_uv[vi * 2] * 100.0;
            let y_cm = global_uv[vi * 2 + 1] * 100.0;
            let u_norm = ((x_cm - cx) / half_l).clamp(-1.0, 1.0);
            let y_rel = y_cm - cy;
            let y_env = (half_w * (u_norm * std::f64::consts::FRAC_PI_2).cos()).max(y_rel.abs());
            let env_frac = (y_env / half_w).clamp(0.0, 1.0);
            let v_local = if y_env > 1e-6 {
                (y_rel / y_env).clamp(-1.0, 1.0)
            } else {
                0.0
            };
            let arch_ang = v_local * std::f64::consts::FRAC_PI_2;
            let ax_off = (rim_half_ax * env_frac) * arch_ang.sin();
            let r = r_base + radial_offset_cm + (arch_h * env_frac) * arch_ang.cos();
            let theta = center_angle_rad + u_norm * (eff_span * 0.5);
            let local_cm = if axis_x {
                DVec3::new(ax_off, r * theta.cos(), r * theta.sin())
            } else {
                DVec3::new(r * theta.sin(), ax_off, r * theta.cos())
            };
            let world_cm = origin_vec + q_rot * local_cm;
            global_positions[vi * 3] = world_cm.x * 0.01;
            global_positions[vi * 3 + 1] = world_cm.y * 0.01;
            global_positions[vi * 3 + 2] = world_cm.z * 0.01;
        }
    }
}

/// If `piece` is an undeformed parametric circle (all vertices lie within 1.5% of `radius`
/// around their centroid), returns `(center, r_mean, is_ccw)` so boundary resampling places
/// mesh vertices directly on the true circle instead of aliasing straight polygon chords.
fn fit_parametric_circle(piece: &PatternPiece) -> Option<(Vec2, f64, bool)> {
    let ParametricMeta::Circle { radius, .. } = piece.parametric else {
        return None;
    };
    let n = piece.vertices.len();
    if n < 8 || radius <= 1e-6 {
        return None;
    }
    let mut cx = 0.0;
    let mut cy = 0.0;
    for v in &piece.vertices {
        cx += v.x;
        cy += v.y;
    }
    cx /= n as f64;
    cy /= n as f64;
    let mut r_sum = 0.0;
    let mut max_err = 0.0_f64;
    for v in &piece.vertices {
        let r = (v.x - cx).hypot(v.y - cy);
        r_sum += r;
        max_err = max_err.max((r - radius).abs());
    }
    if max_err > radius * 0.015 {
        return None;
    }
    let pts: Vec<Vec2> = piece.vertices.iter().map(|v| Vec2::new(v.x, v.y)).collect();
    let area = polygon_signed_area(&pts);
    if area.abs() < 1e-9 {
        return None;
    }
    Some((Vec2::new(cx, cy), r_sum / (n as f64), area > 0.0))
}

fn sample_circle_side(
    side: &BoundarySide,
    segs: usize,
    center: Vec2,
    r: f64,
    is_ccw: bool,
) -> Vec<Vec2> {
    let p0 = side.points[0];
    let p1 = *side.points.last().unwrap_or(&p0);
    let a0 = (p0.y - center.y).atan2(p0.x - center.x);
    let sweep = if side.is_full_loop {
        if is_ccw {
            std::f64::consts::TAU
        } else {
            -std::f64::consts::TAU
        }
    } else {
        let a1 = (p1.y - center.y).atan2(p1.x - center.x);
        let mut d = a1 - a0;
        if is_ccw {
            while d <= 1e-9 {
                d += std::f64::consts::TAU;
            }
        } else {
            while d >= -1e-9 {
                d -= std::f64::consts::TAU;
            }
        }
        d
    };
    let mut out = Vec::with_capacity(segs + 1);
    for k in 0..=segs {
        if k == 0 {
            out.push(p0);
        } else if k == segs {
            out.push(if side.is_full_loop { p0 } else { p1 });
        } else {
            let a = a0 + sweep * (k as f64) / (segs as f64);
            out.push(Vec2::new(center.x + r * a.cos(), center.y + r * a.sin()));
        }
    }
    out
}

impl SimMesh {
    /// Rest target for each entry of `base_stabilize_vertices`.
    ///
    /// Pinned vertices sewn to each other share one target, their average. Their initial
    /// positions differ by the small modelled seam gap, and pinning both sides to different
    /// points made the stitch and the pin undo each other every iteration: seam force then
    /// grew with substeps x iterations and reported a false "Seam Rip".
    pub fn base_pin_targets(&self) -> Vec<[f64; 3]> {
        let at = |v: usize| std::array::from_fn::<f64, 3, _>(|k| self.init_positions[v * 3 + k]);
        let mut sums: HashMap<usize, ([f64; 3], f64)> = HashMap::new();
        for &v in &self.base_stabilize_vertices {
            let (sum, n) = sums.entry(self.weld_group[v]).or_default();
            let p = at(v);
            for k in 0..3 {
                sum[k] += p[k];
            }
            *n += 1.0;
        }
        self.base_stabilize_vertices
            .iter()
            .map(|&v| {
                let (sum, n) = sums[&self.weld_group[v]];
                if n > 1.0 { sum.map(|c| c / n) } else { at(v) }
            })
            .collect()
    }
}

pub fn build_sim_mesh(project: &InflatableProject) -> SimMesh {
    let requested_cm = project
        .sim_settings
        .mesh_resolution_cm
        .max(MIN_MESH_RESOLUTION_CM);
    let total_area_cm2: f64 = project.pieces.iter().map(get_piece_area).sum();
    let min_safe_h = if total_area_cm2 > 0.0 {
        (2.3 * total_area_cm2 / (MAX_INTERACTIVE_TRIS as f64)).sqrt()
    } else {
        MIN_MESH_RESOLUTION_CM
    };
    let h = requested_cm.max(min_safe_h).max(MIN_MESH_RESOLUTION_CM);
    let was_clamped = h > requested_cm * 1.01;

    let pieces_by_id: HashMap<&str, &PatternPiece> =
        project.pieces.iter().map(|p| (p.id.as_str(), p)).collect();

    // 1. Synchronize segment counts transitively across all seams (fixed-point propagation
    //    ensures two seams sharing a piece side always agree on vertex count with zero open slits).
    let mut boundary_seg_counts: HashMap<(String, usize), usize> = HashMap::new();
    let mut internal_seg_counts: HashMap<(String, String, usize), usize> = HashMap::new();
    let seam_base_segs: Vec<usize> = project
        .seams
        .iter()
        .map(|seam| {
            let mut max_len = 0.0_f64;
            for m in &seam.members {
                if let Some(p) = pieces_by_id.get(m.piece_id.as_str()) {
                    max_len = max_len.max(get_seam_member_length(p, m));
                }
            }
            ((max_len / h).round() as usize).max(3)
        })
        .collect();
    for _pass in 0..=project.seams.len() {
        let mut changed = false;
        for (s_idx, seam) in project.seams.iter().enumerate() {
            let mut segs = seam_base_segs[s_idx];
            for m in &seam.members {
                match m.kind {
                    SeamMemberKind::Boundary => {
                        let key = (m.piece_id.clone(), m.side_index.unwrap_or(0));
                        if let Some(&cur) = boundary_seg_counts.get(&key) {
                            segs = segs.max(cur);
                        }
                    }
                    SeamMemberKind::Internal => {
                        if let Some(lid) = &m.internal_line_id {
                            let key = (m.piece_id.clone(), lid.clone(), m.side_index.unwrap_or(0));
                            if let Some(&cur) = internal_seg_counts.get(&key) {
                                segs = segs.max(cur);
                            }
                        }
                    }
                }
            }
            for m in &seam.members {
                match m.kind {
                    SeamMemberKind::Boundary => {
                        let key = (m.piece_id.clone(), m.side_index.unwrap_or(0));
                        let entry = boundary_seg_counts.entry(key).or_insert(0);
                        if segs > *entry {
                            *entry = segs;
                            changed = true;
                        }
                    }
                    SeamMemberKind::Internal => {
                        if let Some(lid) = &m.internal_line_id {
                            let key = (m.piece_id.clone(), lid.clone(), m.side_index.unwrap_or(0));
                            let entry = internal_seg_counts.entry(key).or_insert(0);
                            if segs > *entry {
                                *entry = segs;
                                changed = true;
                            }
                        }
                    }
                }
            }
        }
        if !changed {
            break;
        }
    }

    // 2. Triangulate every piece
    let mut global_positions: Vec<f64> = Vec::new();
    let mut global_uv: Vec<f64> = Vec::new();
    let mut global_triangles: Vec<usize> = Vec::new();
    let mut tri_piece_idx: Vec<usize> = Vec::new();
    let mut tri_chamber_in: Vec<i32> = Vec::new();
    let mut tri_chamber_out: Vec<i32> = Vec::new();
    let mut vert_piece_idx: Vec<usize> = Vec::new();
    let mut vert_chamber_in: Vec<i32> = Vec::new();
    let mut vert_chamber_out: Vec<i32> = Vec::new();
    let mut piece_ranges: Vec<PieceMeshRange> = Vec::new();
    let mut eff_hints: Vec<EffectiveHint> = Vec::new();

    let mut side_global_verts: HashMap<(String, usize), Vec<usize>> = HashMap::new();
    let mut internal_global_verts: HashMap<(String, String, usize), Vec<usize>> = HashMap::new();
    let mut boundary_edge_set: HashSet<(usize, usize)> = HashSet::new();

    let has_explicit_upper = project
        .pieces
        .iter()
        .any(|p| p.bend_role == Some(BendRole::Upper));

    for (p_idx, piece) in project.pieces.iter().enumerate() {
        let sides = get_boundary_sides(piece);
        if sides.is_empty() {
            continue;
        }
        let eff_hint = resolve_effective_hint(piece, project);
        let range_idx = piece_ranges.len();
        let vert_start = global_positions.len() / 3;
        let tri_start = global_triangles.len() / 3;

        let outer_sides: Vec<&BoundarySide> =
            sides.iter().filter(|s| s.hole_id.is_none()).collect();
        let circle_fit = fit_parametric_circle(piece);
        let mut sampled_boundary: Vec<Vec2> = Vec::new();
        let mut outer_side_local: HashMap<usize, Vec<usize>> = HashMap::new();

        for side in &outer_sides {
            let segs = boundary_seg_counts
                .get(&(piece.id.clone(), side.side_index))
                .copied()
                .unwrap_or_else(|| ((side.length_cm / h).round() as usize).max(3));
            let pts = if let Some((center, r, is_ccw)) = circle_fit {
                sample_circle_side(side, segs, center, r, is_ccw)
            } else {
                sample_polyline(&side.points, segs, false)
            };
            let start_local = sampled_boundary.len();
            let mut local_idxs = Vec::with_capacity(pts.len());
            for (i, &pt) in pts.iter().take(pts.len().saturating_sub(1)).enumerate() {
                sampled_boundary.push(pt);
                local_idxs.push(start_local + i);
            }
            outer_side_local.insert(side.side_index, local_idxs);
        }
        for oi in 0..outer_sides.len() {
            let side = outer_sides[oi];
            let next_side = outer_sides[(oi + 1) % outer_sides.len()];
            let next_start = outer_side_local[&next_side.side_index][0];
            outer_side_local
                .get_mut(&side.side_index)
                .unwrap()
                .push(next_start);
        }

        // Sample cutout hole loops
        let mut sampled_holes: Vec<Vec<Vec2>> = Vec::new();
        let mut hole_side_map: Vec<(usize, usize, Vec<usize>)> = Vec::new();
        if let Some(holes) = &piece.holes {
            for (hi, hole) in holes.iter().enumerate() {
                let h_sides: Vec<&BoundarySide> = sides
                    .iter()
                    .filter(|s| s.hole_id.as_deref() == Some(hole.id.as_str()))
                    .collect();
                let mut loop_pts: Vec<Vec2> = Vec::new();
                let mut h_local: HashMap<usize, Vec<usize>> = HashMap::new();
                for side in &h_sides {
                    let segs = boundary_seg_counts
                        .get(&(piece.id.clone(), side.side_index))
                        .copied()
                        .unwrap_or_else(|| ((side.length_cm / h).round() as usize).max(3));
                    let pts = sample_polyline(&side.points, segs, false);
                    let start_local = loop_pts.len();
                    let mut idxs = Vec::with_capacity(pts.len());
                    for (i, &pt) in pts.iter().take(pts.len().saturating_sub(1)).enumerate() {
                        loop_pts.push(pt);
                        idxs.push(start_local + i);
                    }
                    h_local.insert(side.side_index, idxs);
                }
                for si in 0..h_sides.len() {
                    let side = h_sides[si];
                    let next_side = h_sides[(si + 1) % h_sides.len()];
                    let next_start = h_local[&next_side.side_index][0];
                    let mut list = h_local[&side.side_index].clone();
                    list.push(next_start);
                    hole_side_map.push((hi, side.side_index, list));
                }
                sampled_holes.push(loop_pts);
            }
        }

        // Sample internal sew lines (open polylines, split sub-segments, and closed polygons)
        let mut sampled_internals: Vec<Vec<Vec2>> = Vec::new();
        let mut internal_seg_maps: Vec<(String, Vec<[usize; 3]>)> = Vec::new();
        for iline in &piece.internal_lines {
            let il_segs = get_internal_line_segments(iline);
            let mut combined: Vec<Vec2> = Vec::new();
            let mut seg_ranges: Vec<[usize; 3]> = Vec::new();
            for s in &il_segs {
                let n_s = internal_seg_counts
                    .get(&(piece.id.clone(), iline.id.clone(), s.segment_index))
                    .copied()
                    .unwrap_or_else(|| ((s.length_cm / h).round() as usize).max(3));
                let pts = sample_polyline(&s.points, n_s, false);
                if pts.len() < 2 {
                    continue;
                }
                if combined.is_empty() {
                    let start_pos = 0;
                    combined.extend_from_slice(&pts);
                    let end_pos = combined.len() - 1;
                    seg_ranges.push([s.segment_index, start_pos, end_pos]);
                } else {
                    let start_pos = combined.len() - 1;
                    combined.extend_from_slice(&pts[1..]);
                    let end_pos = combined.len() - 1;
                    seg_ranges.push([s.segment_index, start_pos, end_pos]);
                }
            }
            sampled_internals.push(combined);
            internal_seg_maps.push((iline.id.clone(), seg_ranges));
        }

        let tri_res = triangulate_piece_2d(TriangulationInput {
            boundary: &sampled_boundary,
            holes: &sampled_holes,
            internal_polylines: &sampled_internals,
            resolution_cm: h,
        });

        let c_in = piece.chamber_in.unwrap_or(-1);
        let c_out = piece.chamber_out.unwrap_or(-1);

        for &pt in &tri_res.points {
            let p3 = place_vertex_3d(piece, &eff_hint, pt.x, pt.y, p_idx);
            global_positions.extend_from_slice(&p3);
            global_uv.push(pt.x * 0.01);
            global_uv.push(pt.y * 0.01);
            vert_piece_idx.push(range_idx);
            vert_chamber_in.push(c_in);
            vert_chamber_out.push(c_out);
        }

        // Record boundary edges
        let total_bound = sampled_boundary.len();
        for i in 0..total_bound {
            let a = vert_start + i;
            let b = vert_start + ((i + 1) % total_bound);
            boundary_edge_set.insert(if a < b { (a, b) } else { (b, a) });
        }
        for (side_idx, locals) in outer_side_local {
            side_global_verts.insert(
                (piece.id.clone(), side_idx),
                locals.into_iter().map(|i| vert_start + i).collect(),
            );
        }
        for (hi, side_idx, locals) in hole_side_map {
            if let Some(h_vert_map) = tri_res.hole_vertex_indices.get(hi) {
                let globals: Vec<usize> = locals
                    .into_iter()
                    .filter_map(|li| h_vert_map.get(li).map(|&v| vert_start + v))
                    .collect();
                for k in 0..globals.len().saturating_sub(1) {
                    let a = globals[k];
                    let b = globals[k + 1];
                    boundary_edge_set.insert(if a < b { (a, b) } else { (b, a) });
                }
                side_global_verts.insert((piece.id.clone(), side_idx), globals);
            }
        }
        for (ii, (lid, seg_ranges)) in internal_seg_maps.iter().enumerate() {
            if let Some(iv) = tri_res.internal_line_vertex_indices.get(ii) {
                for &[seg_idx, start_pos, end_pos] in seg_ranges {
                    if end_pos < iv.len() {
                        internal_global_verts.insert(
                            (piece.id.clone(), lid.clone(), seg_idx),
                            iv[start_pos..=end_pos]
                                .iter()
                                .map(|&v| vert_start + v)
                                .collect(),
                        );
                    }
                }
            }
        }

        // Check if cylinder or plane normal flips winding
        let flip_winding = matches!(
            eff_hint.hint,
            Some(
                Init3DHint::Cylinder {
                    normal_outward: false,
                    ..
                } | Init3DHint::CylinderX {
                    normal_outward: false,
                    ..
                } | Init3DHint::Plane {
                    flip_normal: true,
                    ..
                }
            )
        );
        for chunk in tri_res.triangles.as_chunks::<3>().0 {
            if flip_winding {
                global_triangles.push(vert_start + chunk[0]);
                global_triangles.push(vert_start + chunk[2]);
                global_triangles.push(vert_start + chunk[1]);
            } else {
                global_triangles.push(vert_start + chunk[0]);
                global_triangles.push(vert_start + chunk[1]);
                global_triangles.push(vert_start + chunk[2]);
            }
            tri_piece_idx.push(range_idx);
            tri_chamber_in.push(c_in);
            tri_chamber_out.push(c_out);
        }

        let vert_end = global_positions.len() / 3;
        let tri_end = global_triangles.len() / 3;
        let inferred_bend = piece.bend_role.or_else(|| {
            if !has_explicit_upper && piece.name.to_lowercase().contains("upper tube") {
                Some(BendRole::Upper)
            } else {
                None
            }
        });
        piece_ranges.push(PieceMeshRange {
            piece_idx: p_idx,
            piece_id: piece.id.clone(),
            piece_name: piece.name.clone(),
            vert_start,
            vert_end,
            tri_start,
            tri_end,
            chamber_in: piece.chamber_in,
            chamber_out: piece.chamber_out,
            bend_role: inferred_bend,
        });
        eff_hints.push(eff_hint);
    }

    let num_vertices = global_positions.len() / 3;
    let num_triangles = global_triangles.len() / 3;

    // 3. Rest areas, grain-rotated Dm^-1, cloth edges & bending pairs
    let mut tri_rest_area = vec![0.0_f64; num_triangles];
    let mut tri_inv_dm = vec![0.0_f64; num_triangles * 4];
    let mut vert_area = vec![0.0_f64; num_vertices];
    // Map undirected edge `(min, max)` -> `(piece_idx, dir_e0, dir_e1, opp0, area0, Option<(opp1, area1)>)`
    // Preserving triangle 0's directed half-edge `(dir_e0, dir_e1)` guarantees both normals
    // `n1 = (p_e1 - p_e0) × (p_opp0 - p_e0)` and `n2 = (p_opp1 - p_e0) × (p_e1 - p_e0)` point to
    // the same side of the cloth, giving exact zero rest dihedral angle on flat panels.
    type EdgeEntry = (usize, usize, usize, usize, f64, Option<(usize, f64)>);
    let mut edge_map: HashMap<(usize, usize), EdgeEntry> = HashMap::new();

    for t in 0..num_triangles {
        let i0 = global_triangles[t * 3];
        let i1 = global_triangles[t * 3 + 1];
        let i2 = global_triangles[t * 3 + 2];

        let u0 = global_uv[i0 * 2];
        let v0 = global_uv[i0 * 2 + 1];
        let u1 = global_uv[i1 * 2];
        let v1 = global_uv[i1 * 2 + 1];
        let u2 = global_uv[i2 * 2];
        let v2 = global_uv[i2 * 2 + 1];

        let p_range = tri_piece_idx[t];
        let grain_rad = project.pieces[piece_ranges[p_range].piece_idx]
            .grain_angle_deg
            .unwrap_or(0.0)
            .to_radians();
        let cos_g = grain_rad.cos();
        let sin_g = grain_rad.sin();

        let raw_du1 = u1 - u0;
        let raw_dv1 = v1 - v0;
        let raw_du2 = u2 - u0;
        let raw_dv2 = v2 - v0;
        let du1 = raw_du1 * cos_g + raw_dv1 * sin_g;
        let dv1 = -raw_du1 * sin_g + raw_dv1 * cos_g;
        let du2 = raw_du2 * cos_g + raw_dv2 * sin_g;
        let dv2 = -raw_du2 * sin_g + raw_dv2 * cos_g;

        let det = du1 * dv2 - du2 * dv1;
        let area = det.abs() * 0.5;
        tri_rest_area[t] = area;
        vert_area[i0] += area / 3.0;
        vert_area[i1] += area / 3.0;
        vert_area[i2] += area / 3.0;

        if det.abs() > 1e-12 {
            let inv_det = 1.0 / det;
            tri_inv_dm[t * 4] = dv2 * inv_det;
            tri_inv_dm[t * 4 + 1] = -du2 * inv_det;
            tri_inv_dm[t * 4 + 2] = -dv1 * inv_det;
            tri_inv_dm[t * 4 + 3] = du1 * inv_det;
        }

        for (a, b, opp) in [(i0, i1, i2), (i1, i2, i0), (i2, i0, i1)] {
            let key = if a < b { (a, b) } else { (b, a) };
            edge_map
                .entry(key)
                .and_modify(|e| {
                    if e.5.is_none() {
                        e.5 = Some((opp, area));
                    }
                })
                .or_insert((p_range, a, b, opp, area, None));
        }
    }

    let mut cloth_edges = Vec::with_capacity(edge_map.len());
    let mut bending_pairs = Vec::new();
    for (&(v0, v1), &(p_idx, e0, e1, opp0, area0, opp1_opt)) in &edge_map {
        let rest_len_m = (global_uv[v1 * 2] - global_uv[v0 * 2])
            .hypot(global_uv[v1 * 2 + 1] - global_uv[v0 * 2 + 1]);
        if rest_len_m < 1e-7 {
            continue;
        }
        cloth_edges.push(ClothEdge {
            v0,
            v1,
            rest_len_m,
            piece_idx: p_idx,
            is_boundary: boundary_edge_set.contains(&(v0, v1)),
        });
        if let Some((opp1, area1)) = opp1_opt {
            let area_sum = area0 + area1;
            if area_sum > 1e-10 && opp0 != opp1 {
                let geom_weight = (3.0 * rest_len_m * rest_len_m / area_sum).clamp(0.5, 12.0);
                bending_pairs.push(BendingPair {
                    e0,
                    e1,
                    e0_b: e0,
                    e1_b: e1,
                    opp0,
                    opp1,
                    rest_angle: 0.0,
                    geom_weight,
                });
            }
        }
    }
    cloth_edges.sort_unstable_by_key(|e| (e.v0, e.v1));
    bending_pairs.sort_unstable_by_key(|b| (b.e0.min(b.e1), b.e0.max(b.e1)));

    // 4. Seam stitches & Union-Find weld groups
    let mut parent: Vec<usize> = (0..num_vertices).collect();
    let find = |parent: &mut [usize], mut x: usize| -> usize {
        let mut r = x;
        while parent[r] != r {
            r = parent[r];
        }
        while x != r {
            let nxt = parent[x];
            parent[x] = r;
            x = nxt;
        }
        r
    };

    let mut seam_stitches = Vec::new();
    let mut seam_render_edges = Vec::new();
    let mut seam_names = Vec::with_capacity(project.seams.len());
    let mut seam_colors = Vec::with_capacity(project.seams.len());
    // Deduplicate identical (v_a, v_b) stitch pairs across shared seam corners & closed-loop endpoints
    let mut seen_stitch_pairs: HashMap<(usize, usize), usize> = HashMap::new();
    // Candidate 2-panel outer-shell seam pairs for cross-seam bending hinges (built after normal orientation)
    let mut seam_bend_pairs: Vec<(Vec<usize>, Vec<usize>, SeamFoldHint)> = Vec::new();

    for (s_idx, seam) in project.seams.iter().enumerate() {
        seam_names.push(seam.name.clone());
        let display_col = if seam.construction == SeamConstruction::JoinedFold {
            "#5EEAD4".to_string()
        } else {
            seam.color.clone()
        };
        seam_colors.push(display_col);
        let mut member_lists: Vec<Vec<usize>> = Vec::new();
        let mut member_is_boundary: Vec<bool> = Vec::new();
        let mut member_is_outer: Vec<bool> = Vec::new();
        let mut member_has_hint: Vec<bool> = Vec::new();
        let mut avg_len_m = 0.0;
        let mut len_cnt = 0usize;

        for m in &seam.members {
            let list_opt = match m.kind {
                SeamMemberKind::Boundary => {
                    side_global_verts.get(&(m.piece_id.clone(), m.side_index.unwrap_or(0)))
                }
                SeamMemberKind::Internal => m.internal_line_id.as_ref().and_then(|lid| {
                    internal_global_verts.get(&(
                        m.piece_id.clone(),
                        lid.clone(),
                        m.side_index.unwrap_or(0),
                    ))
                }),
            };
            let Some(list) = list_opt else { continue };
            if list.len() < 2 {
                continue;
            }
            let mut vlist = list.clone();
            if m.reverse {
                vlist.reverse();
            }
            let (is_outer, has_hint) = pieces_by_id
                .get(m.piece_id.as_str())
                .map(|p| {
                    (
                        p.chamber_in.is_none() || p.chamber_out.is_none(),
                        p.init3d.is_some(),
                    )
                })
                .unwrap_or((true, false));
            member_lists.push(vlist);
            member_is_boundary.push(m.kind == SeamMemberKind::Boundary);
            member_is_outer.push(is_outer);
            member_has_hint.push(has_hint);
            if let Some(p) = pieces_by_id.get(m.piece_id.as_str()) {
                avg_len_m += get_seam_member_length(p, m) * 0.01;
                len_cnt += 1;
            }
        }
        if member_lists.len() < 2 {
            continue;
        }
        let min_v = member_lists.iter().map(Vec::len).min().unwrap_or(0);
        let spacing_m = if len_cnt > 0 {
            (avg_len_m / (len_cnt as f64)) / ((min_v.saturating_sub(1)).max(1) as f64)
        } else {
            h * 0.01
        };

        // Symmetric massless-hub equivalent topology for k-member seams:
        // All-pairs edges with per-stitch stiffness `k_0 / (k - 1)` is mathematically identical to
        // a symmetric star connecting all k members to a shared massless hub of stiffness `k_0` per
        // member—keeping per-member stiffness constant (no k(k-1)/2 blow-up) while directly coupling
        // every pair of walls (1-hop, zero hub bias at low substeps).
        let n_members = member_lists.len();
        let stiffness_scale = 1.0 / ((n_members - 1).max(1) as f64);
        let mut member_stitch_idx: Vec<Vec<usize>> = vec![Vec::with_capacity(min_v); n_members];
        #[allow(clippy::needless_range_loop)]
        for k in 0..min_v {
            let mut first_for_member = vec![usize::MAX; n_members];
            for a in 0..n_members {
                for b in (a + 1)..n_members {
                    let va = member_lists[a][k];
                    let vb = member_lists[b][k];
                    if va != vb {
                        let key = if va < vb { (va, vb) } else { (vb, va) };
                        let st_idx = if let Some(&existing) = seen_stitch_pairs.get(&key) {
                            existing
                        } else {
                            let idx = seam_stitches.len();
                            seam_stitches.push(SeamStitch {
                                v_a: va,
                                v_b: vb,
                                seam_idx: s_idx,
                                spacing_m,
                                stiffness_scale,
                            });
                            seen_stitch_pairs.insert(key, idx);
                            idx
                        };
                        if first_for_member[a] == usize::MAX {
                            first_for_member[a] = st_idx;
                        }
                        if first_for_member[b] == usize::MAX {
                            first_for_member[b] = st_idx;
                        }
                        let ra = find(&mut parent, va);
                        let rb = find(&mut parent, vb);
                        if ra != rb {
                            parent[rb] = ra;
                        }
                    }
                }
            }
            let fallback_st = seam_stitches.len().saturating_sub(1);
            for m in 0..n_members {
                let si = if first_for_member[m] == usize::MAX {
                    fallback_st
                } else {
                    first_for_member[m]
                };
                member_stitch_idx[m].push(si);
            }
        }
        if !seam_stitches.is_empty() {
            let max_st = seam_stitches.len().saturating_sub(1);
            // Render member 0 for 2-way seams, and all members >= 1 for 3+ way seams so baffle branches appear
            let render_range = if n_members == 2 { 0..1 } else { 0..n_members };
            for m in render_range {
                let m_verts = &member_lists[m];
                for k in 0..min_v.saturating_sub(1) {
                    seam_render_edges.push(SeamRenderEdge {
                        v0: m_verts[k],
                        v1: m_verts[k + 1],
                        seam_idx: s_idx,
                        stitch_idx0: member_stitch_idx[m][k].min(max_st),
                        stitch_idx1: member_stitch_idx[m][k + 1].min(max_st),
                    });
                }
            }
        }

        // Collect 2-member continuous boundary shell pairs for cross-seam bending hinges
        // (skip 3+ piece T-junction / baffle pocket seams, which are structural pocket fold lines).
        if member_lists.len() == 2 && member_is_boundary[0] && member_is_boundary[1] {
            seam_bend_pairs.push((
                member_lists[0][..min_v].to_vec(),
                member_lists[1][..min_v].to_vec(),
                seam.fold_hint,
            ));
        }
    }

    // 4b. Auto-align unhinted / mirrored pieces onto sewn 3D neighbors
    align_seam_connected_pieces(
        project,
        &piece_ranges,
        &mut eff_hints,
        &global_uv,
        &mut global_positions,
        &mut global_triangles,
        &mut tri_inv_dm,
        &vert_piece_idx,
        &seam_stitches,
    );

    // 4b2. Refine LensCurved pieces into seam-matched, length-preserving outward elliptical arches
    // so wide bellows lenses (e.g. 28-34 cm lifting-arm lenses) never initialize with 9-11x axial
    // compression or +50% hoop stretch while zero-gap joints (e.g. knee actuator) keep tight seams.
    refine_lens_curved_arches(
        project,
        &piece_ranges,
        &eff_hints,
        &global_uv,
        &mut global_positions,
        &vert_piece_idx,
        &seam_stitches,
    );

    // 4b3. Mount pitch: rotate the starting model about z through the base-piece centroid.
    let pitch = project.sim_settings.mount_pitch_deg.to_radians();
    if pitch != 0.0 {
        let base_verts: Vec<usize> = piece_ranges
            .iter()
            .filter(|r| project.pieces[r.piece_idx].is_base == Some(true))
            .flat_map(|r| r.vert_start..r.vert_end)
            .collect();
        let (mut cx, mut cy) = (0.0, 0.0);
        if !base_verts.is_empty() {
            for &v in &base_verts {
                cx += global_positions[v * 3];
                cy += global_positions[v * 3 + 1];
            }
            cx /= base_verts.len() as f64;
            cy /= base_verts.len() as f64;
        }
        let (sn, cs) = pitch.sin_cos();
        for p in global_positions.chunks_mut(3) {
            let (dx, dy) = (p[0] - cx, p[1] - cy);
            p[0] = cx + dx * cs - dy * sn;
            p[1] = cy + dx * sn + dy * cs;
        }
    }

    // 4c. Detect sub-regions of pieces enclosed by internal sew lines (e.g. a pouch sewn onto
    // the middle of a larger piece) so triangles inside the loop feel BOTH chamber pressures
    // instead of leaking unbalanced rocket thrust!
    assign_enclosed_chamber_regions(
        project,
        &piece_ranges,
        &global_uv,
        &global_triangles,
        &mut tri_chamber_in,
        &mut tri_chamber_out,
        &mut vert_chamber_in,
        &mut vert_chamber_out,
    );

    // 4d. Ensure unhinted pieces (caps / sewn patches) have outward-pointing normals for their
    // closed chambers so pressure pushes outward symmetrically with zero net thrust.
    orient_unhinted_chamber_pieces(
        project,
        &piece_ranges,
        &eff_hints,
        &global_positions,
        &mut global_triangles,
        &mut tri_inv_dm,
        &tri_chamber_in,
        &tri_chamber_out,
    );

    // 4e. Build cross-seam bending hinges (2× base cloth flexural rigidity across welded
    //     manifold shell seams) so seams do not act as zero-stiffness free pin hinges.
    //     Must run AFTER `orient_unhinted_chamber_pieces` so triangle winding is finalized.
    if !seam_bend_pairs.is_empty() {
        let mut directed_half_edge: HashMap<(usize, usize), (usize, f64)> =
            HashMap::with_capacity(num_triangles * 3);
        for t in 0..num_triangles {
            let i0 = global_triangles[t * 3];
            let i1 = global_triangles[t * 3 + 1];
            let i2 = global_triangles[t * 3 + 2];
            let area = tri_rest_area[t];
            if area <= 1e-10 {
                continue;
            }
            directed_half_edge.entry((i0, i1)).or_insert((i2, area));
            directed_half_edge.entry((i1, i2)).or_insert((i0, area));
            directed_half_edge.entry((i2, i0)).or_insert((i1, area));
        }
        let mut seen_cross_hinges: HashSet<(usize, usize)> = HashSet::new();
        let pos_v3 = |v: usize| -> DVec3 {
            DVec3::new(
                global_positions[v * 3],
                global_positions[v * 3 + 1],
                global_positions[v * 3 + 2],
            )
        };
        let gap_tol = (h * 0.01 * 0.35).max(0.006);
        for (list_a, list_b, fold_hint) in &seam_bend_pairs {
            // Skip explicit 180° FoldBack pouch seams (where flattening to 0° would pry the pouch open)
            if matches!(fold_hint, SeamFoldHint::FoldBack) {
                continue;
            }
            let n_pts = list_a.len().min(list_b.len());
            let mut seam_candidates: Vec<BendingPair> = Vec::with_capacity(n_pts);
            let mut seam_is_smooth = true;
            for k in 0..n_pts.saturating_sub(1) {
                let (a0, a1) = (list_a[k], list_a[k + 1]);
                let (b0, b1) = (list_b[k], list_b[k + 1]);
                if a0 == a1 || b0 == b1 {
                    continue;
                }
                // Match outward half-edge of piece A with opposite outward half-edge of piece B
                let matched = if let (Some(&(opp_a, area_a)), Some(&(opp_b, area_b))) = (
                    directed_half_edge.get(&(a0, a1)),
                    directed_half_edge.get(&(b1, b0)),
                ) {
                    Some((a0, a1, b0, b1, opp_a, opp_b, area_a, area_b))
                } else if let (Some(&(opp_a, area_a)), Some(&(opp_b, area_b))) = (
                    directed_half_edge.get(&(a1, a0)),
                    directed_half_edge.get(&(b0, b1)),
                ) {
                    Some((a1, a0, b1, b0, opp_a, opp_b, area_a, area_b))
                } else {
                    None
                };
                let Some((e0, e1, b_e0, b_e1, opp0, opp1, area_a, area_b)) = matched else {
                    continue;
                };
                if opp0 == opp1
                    || opp0 == e0
                    || opp0 == e1
                    || opp0 == b_e0
                    || opp0 == b_e1
                    || opp1 == e0
                    || opp1 == e1
                    || opp1 == b_e0
                    || opp1 == b_e1
                {
                    continue;
                }
                let pe0 = pos_v3(e0);
                let pe1 = pos_v3(e1);
                let pb0 = pos_v3(b_e0);
                let pb1 = pos_v3(b_e1);
                // Only add flat-rest cross-seam bending hinges on already-closed segments (small init gap)
                // so open-gap darts/cutouts don't get spurious lever arms against stitch zipping.
                let seam_gap = (pe0 - pb0).length().max((pe1 - pb1).length());
                if seam_gap > gap_tol {
                    continue;
                }
                let po0 = pos_v3(opp0);
                // Measure initial dihedral angle on locally welded positions
                let po1_welded = pos_v3(opp1) + (pe0 - pb0);
                let e_vec = pe1 - pe0;
                let n1 = e_vec.cross(po0 - pe0);
                let n2 = (po1_welded - pe0).cross(e_vec);
                let l1 = n1.length();
                let l2 = n2.length();
                if l1 <= 1e-10 || l2 <= 1e-10 {
                    continue;
                }
                let cos_th = (n1.dot(n2) / (l1 * l2)).clamp(-1.0, 1.0);
                // Only apply flat-rest (rest_angle = 0) bending continuity when the ENTIRE seam is
                // smooth (|theta_0| <= ~31°, cos_th >= 0.85 everywhere along the seam). Skipping the
                // whole seam when any segment is angled avoids stiffening only the neutral-axis sides
                // of a 44° miter elbow or 90° end-cap seam.
                if cos_th < 0.85 {
                    seam_is_smooth = false;
                    break;
                }
                let rest_len_m = (global_uv[e1 * 2] - global_uv[e0 * 2])
                    .hypot(global_uv[e1 * 2 + 1] - global_uv[e0 * 2 + 1]);
                let area_sum = area_a + area_b;
                if rest_len_m > 1e-7 && area_sum > 1e-10 {
                    // Seamless C1 cloth flexural continuity across closed smooth shell seams
                    let geom_weight = (3.0 * rest_len_m * rest_len_m / area_sum).clamp(0.5, 12.0);
                    seam_candidates.push(BendingPair {
                        e0,
                        e1,
                        e0_b: b_e0,
                        e1_b: b_e1,
                        opp0,
                        opp1,
                        rest_angle: 0.0,
                        geom_weight,
                    });
                }
            }
            if seam_is_smooth {
                for bp in seam_candidates {
                    let hkey = if bp.e0 < bp.e1 {
                        (bp.e0, bp.e1)
                    } else {
                        (bp.e1, bp.e0)
                    };
                    if seen_cross_hinges.insert(hkey) {
                        bending_pairs.push(bp);
                    }
                }
            }
        }
        bending_pairs.sort_unstable_by_key(|b| (b.e0.min(b.e1), b.e0.max(b.e1)));
    }

    // Compact weld groups & build flat CSR 1-ring exclusion table
    let mut root_to_group: HashMap<usize, usize> = HashMap::new();
    let mut weld_group = vec![0usize; num_vertices];
    for (i, wg) in weld_group.iter_mut().enumerate().take(num_vertices) {
        let r = find(&mut parent, i);
        let next_id = root_to_group.len();
        let g = *root_to_group.entry(r).or_insert(next_id);
        *wg = g;
    }
    let num_groups = root_to_group.len();
    let mut group_adj: Vec<Vec<usize>> = (0..num_groups).map(|g| vec![g]).collect();
    for t in 0..num_triangles {
        let g0 = weld_group[global_triangles[t * 3]];
        let g1 = weld_group[global_triangles[t * 3 + 1]];
        let g2 = weld_group[global_triangles[t * 3 + 2]];
        group_adj[g0].push(g1);
        group_adj[g0].push(g2);
        group_adj[g1].push(g0);
        group_adj[g1].push(g2);
        group_adj[g2].push(g0);
        group_adj[g2].push(g1);
    }
    for adj in &mut group_adj {
        adj.sort_unstable();
        adj.dedup();
    }

    // Flatten per-vertex exclusion list into compact sorted CSR (zero heap allocations during solver!)
    let mut contact_excl_offsets = Vec::with_capacity(num_vertices + 1);
    let mut contact_excl_groups = Vec::with_capacity(num_vertices * 8);
    contact_excl_offsets.push(0);
    for v in 0..num_vertices {
        contact_excl_groups.extend_from_slice(&group_adj[weld_group[v]]);
        contact_excl_offsets.push(contact_excl_groups.len());
    }

    // 5. Build Chamber Closed Surfaces
    let mut chamber_surfaces = Vec::with_capacity(project.chambers.len());
    for ch in &project.chambers {
        let cid = ch.id;
        let mut c_tris = Vec::new();
        let mut c_global = Vec::new();
        for t in 0..num_triangles {
            let c_in = tri_chamber_in[t];
            let c_out = tri_chamber_out[t];
            let i0 = global_triangles[t * 3];
            let i1 = global_triangles[t * 3 + 1];
            let i2 = global_triangles[t * 3 + 2];
            if c_in == cid && c_out != cid {
                c_tris.extend_from_slice(&[i0, i1, i2]);
                c_global.push(t);
            } else if c_out == cid && c_in != cid {
                c_tris.extend_from_slice(&[i0, i2, i1]);
                c_global.push(t);
            }
        }
        chamber_surfaces.push(ChamberSurface {
            chamber_id: cid,
            triangles: c_tris,
            global_tri_indices: c_global,
        });
    }

    let avg_edge_length_m = if !cloth_edges.is_empty() {
        cloth_edges.iter().map(|e| e.rest_len_m).sum::<f64>() / (cloth_edges.len() as f64)
    } else {
        h * 0.01
    };

    // 6. Stabilized base vertices (explicit `is_base` or auto lower cap)
    let mut base_verts = Vec::new();
    let explicit_bases: Vec<&PieceMeshRange> = piece_ranges
        .iter()
        .filter(|r| project.pieces[r.piece_idx].is_base == Some(true))
        .collect();
    let base_tol = (avg_edge_length_m * 0.4).clamp(1e-5, 0.015);
    if !explicit_bases.is_empty() {
        for r in explicit_bases {
            let mut p_min = [f64::INFINITY; 3];
            let mut p_max = [f64::NEG_INFINITY; 3];
            for i in r.vert_start..r.vert_end {
                for k in 0..3 {
                    let c = global_positions[i * 3 + k];
                    p_min[k] = p_min[k].min(c);
                    p_max[k] = p_max[k].max(c);
                }
            }
            let flat_tol = (avg_edge_length_m * 1.5).max(0.03);
            let is_planar = (p_max[0] - p_min[0]) <= flat_tol
                || (p_max[1] - p_min[1]) <= flat_tol
                || (p_max[2] - p_min[2]) <= flat_tol;
            for i in r.vert_start..r.vert_end {
                if is_planar
                    || project.sim_settings.base_vertical_slider
                    || global_positions[i * 3 + 1] <= p_min[1] + base_tol
                {
                    base_verts.push(i);
                }
            }
        }
    } else {
        let auto_bases: Vec<&PieceMeshRange> = piece_ranges
            .iter()
            .filter(|r| {
                let low = r.piece_name.to_lowercase();
                low.contains("lower cap")
                    || low.contains("bottom cap")
                    || r.bend_role == Some(BendRole::Lower)
            })
            .collect();
        if !auto_bases.is_empty() {
            let mut min_y = f64::INFINITY;
            for r in &auto_bases {
                for i in r.vert_start..r.vert_end {
                    min_y = min_y.min(global_positions[i * 3 + 1]);
                }
            }
            for r in &auto_bases {
                for i in r.vert_start..r.vert_end {
                    if global_positions[i * 3 + 1] <= min_y + base_tol {
                        base_verts.push(i);
                    }
                }
            }
        } else if num_vertices > 0 {
            // Fallback for custom user models with no explicit `isBase` piece:
            // anchor the lowest flat cap/rim so enabling "Stabilize Base" always holds the bottom.
            let mut min_y = f64::INFINITY;
            for i in 0..num_vertices {
                min_y = min_y.min(global_positions[i * 3 + 1]);
            }
            let tol = base_tol.max(0.008);
            for i in 0..num_vertices {
                if global_positions[i * 3 + 1] <= min_y + tol {
                    base_verts.push(i);
                }
            }
        }
    }

    let _ = VecDeque::<usize>::new();

    // 7. Pack cache-friendly woven triangle basis & build spatial domain decomposition (1 Rayon barrier/sweep!)
    let mut woven_tris = Vec::with_capacity(num_triangles);
    for (t, &area) in tri_rest_area.iter().enumerate().take(num_triangles) {
        let t3 = t * 3;
        let t4 = t * 4;
        let a1 = tri_inv_dm[t4];
        let b1 = tri_inv_dm[t4 + 1];
        let a2 = tri_inv_dm[t4 + 2];
        let b2 = tri_inv_dm[t4 + 3];
        woven_tris.push(WovenTriData {
            i0: global_triangles[t3],
            i1: global_triangles[t3 + 1],
            i2: global_triangles[t3 + 2],
            a0: -(a1 + a2),
            a1,
            a2,
            b0: -(b1 + b2),
            b1,
            b2,
            inv_area: if area >= 1e-10 { 1.0 / area } else { 0.0 },
        });
    }

    let (vert_domain, vert_rank, num_domains) =
        build_spatial_vertex_domains(&piece_ranges, &global_uv, num_vertices);
    let tri_partition = partition_elements(
        num_domains,
        num_triangles,
        &vert_domain,
        &vert_rank,
        |t, out| {
            out[0] = global_triangles[t * 3];
            out[1] = global_triangles[t * 3 + 1];
            out[2] = global_triangles[t * 3 + 2];
            3
        },
    );
    let edge_partition = partition_elements(
        num_domains,
        cloth_edges.len(),
        &vert_domain,
        &vert_rank,
        |e, out| {
            out[0] = cloth_edges[e].v0;
            out[1] = cloth_edges[e].v1;
            2
        },
    );
    let bend_partition = partition_elements(
        num_domains,
        bending_pairs.len(),
        &vert_domain,
        &vert_rank,
        |b, out| {
            let bp = &bending_pairs[b];
            out[0] = bp.e0;
            out[1] = bp.e1;
            out[2] = bp.opp0;
            out[3] = bp.opp1;
            if bp.e0_b != bp.e0 || bp.e1_b != bp.e1 {
                out[4] = bp.e0_b;
                out[5] = bp.e1_b;
                6
            } else {
                4
            }
        },
    );

    SimMesh {
        num_vertices,
        num_triangles,
        init_positions: global_positions,
        rest_uv: global_uv,
        triangles: global_triangles,
        tri_rest_area,
        tri_inv_dm,
        tri_piece_idx,
        tri_chamber_in,
        tri_chamber_out,
        vert_piece_idx,
        vert_chamber_in,
        vert_chamber_out,
        vert_area,
        cloth_edges,
        bending_pairs,
        woven_tris,
        tri_partition,
        edge_partition,
        bend_partition,
        seam_stitches,
        seam_render_edges,
        seam_names,
        seam_colors,
        piece_ranges,
        weld_group,
        contact_excl_offsets,
        contact_excl_groups,
        chamber_surfaces,
        base_stabilize_vertices: base_verts,
        avg_edge_length_m,
        requested_resolution_cm: requested_cm,
        effective_resolution_cm: h,
        was_resolution_clamped: was_clamped,
    }
}

/// Partition vertices into `K` spatially contiguous strips along each piece's longest UV axis.
/// Each domain can run sequential cache-hot Gauss-Seidel in parallel with a single Rayon barrier,
/// leaving only a thin ~4-7% separator strip between domains.
fn build_spatial_vertex_domains(
    piece_ranges: &[PieceMeshRange],
    global_uv: &[f64],
    num_vertices: usize,
) -> (Vec<usize>, Vec<usize>, usize) {
    // Depends on mesh size only, never on the thread count: the split sets the Gauss-Seidel
    // order, so a per-machine split made the same project buckle differently on each computer.
    let num_domains = if num_vertices < 900 {
        1
    } else {
        (num_vertices / 450).clamp(2, 16)
    };
    let mut ordered_verts: Vec<usize> = Vec::with_capacity(num_vertices);
    for r in piece_ranges {
        let mut min_u = f64::INFINITY;
        let mut max_u = f64::NEG_INFINITY;
        let mut min_v = f64::INFINITY;
        let mut max_v = f64::NEG_INFINITY;
        for vi in r.vert_start..r.vert_end {
            let u = global_uv[vi * 2];
            let v = global_uv[vi * 2 + 1];
            min_u = min_u.min(u);
            max_u = max_u.max(u);
            min_v = min_v.min(v);
            max_v = max_v.max(v);
        }
        let sort_by_u = (max_u - min_u) >= (max_v - min_v);
        let mut p_verts: Vec<usize> = (r.vert_start..r.vert_end).collect();
        p_verts.sort_unstable_by(|&a, &b| {
            let (ka, kb) = if sort_by_u {
                (global_uv[a * 2], global_uv[b * 2])
            } else {
                (global_uv[a * 2 + 1], global_uv[b * 2 + 1])
            };
            ka.total_cmp(&kb)
        });
        ordered_verts.extend(p_verts);
    }
    let mut vert_domain = vec![0usize; num_vertices];
    let mut vert_rank = vec![0usize; num_vertices];
    let n = ordered_verts.len().max(1);
    for (rank, &vi) in ordered_verts.iter().enumerate() {
        vert_rank[vi] = rank;
        vert_domain[vi] = ((rank * num_domains) / n).min(num_domains - 1);
    }
    (vert_domain, vert_rank, num_domains)
}

fn partition_elements<F>(
    num_domains: usize,
    num_elems: usize,
    vert_domain: &[usize],
    vert_rank: &[usize],
    mut verts_of: F,
) -> DomainPartition
where
    F: FnMut(usize, &mut [usize; 6]) -> usize,
{
    if num_domains <= 1 {
        return DomainPartition {
            domains: vec![(0..num_elems).collect()],
            sep_even: Vec::new(),
            sep_odd: Vec::new(),
            sep_tail: Vec::new(),
        };
    }
    let mut domains: Vec<Vec<(usize, usize)>> = (0..num_domains).map(|_| Vec::new()).collect();
    let n_even = num_domains / 2;
    let n_odd = num_domains.saturating_sub(1) / 2;
    let mut sep_even: Vec<Vec<usize>> = (0..n_even).map(|_| Vec::new()).collect();
    let mut sep_odd: Vec<Vec<usize>> = (0..n_odd).map(|_| Vec::new()).collect();
    let mut sep_tail: Vec<usize> = Vec::new();
    let mut vbuf = [0usize; 6];
    for e in 0..num_elems {
        let nv = verts_of(e, &mut vbuf);
        let mut d_min = vert_domain[vbuf[0]];
        let mut d_max = d_min;
        let mut min_rank = vert_rank[vbuf[0]];
        for &v in &vbuf[1..nv] {
            let dv = vert_domain[v];
            d_min = d_min.min(dv);
            d_max = d_max.max(dv);
            min_rank = min_rank.min(vert_rank[v]);
        }
        if d_min == d_max {
            domains[d_min].push((min_rank, e));
        } else if d_max == d_min + 1 {
            if (d_min & 1) == 0 {
                sep_even[d_min / 2].push(e);
            } else {
                sep_odd[d_min / 2].push(e);
            }
        } else {
            sep_tail.push(e);
        }
    }
    let domains: Vec<Vec<usize>> = domains
        .into_iter()
        .map(|mut d| {
            d.sort_unstable_by_key(|&(rank, _)| rank);
            d.into_iter().map(|(_, e)| e).collect()
        })
        .collect();
    sep_even.retain(|b| !b.is_empty());
    sep_odd.retain(|b| !b.is_empty());
    DomainPartition {
        domains,
        sep_even,
        sep_odd,
        sep_tail,
    }
}

/// Intersect two 2D line segments (or slightly extended segments within `ext` cm) to cleanly
/// snap overshooting corners when chaining hand-drawn internal sew lines into a closed loop.
fn intersect_near_corner(a0: Vec2, a1: Vec2, b0: Vec2, b1: Vec2, max_ext_cm: f64) -> Option<Vec2> {
    let dax = a1.x - a0.x;
    let day = a1.y - a0.y;
    let dbx = b1.x - b0.x;
    let dby = b1.y - b0.y;
    let denom = dax * dby - day * dbx;
    if denom.abs() < 1e-8 {
        return None;
    }
    let rx = b0.x - a0.x;
    let ry = b0.y - a0.y;
    let t = (rx * dby - ry * dbx) / denom;
    let u = (rx * day - ry * dax) / denom;
    let len_a = dax.hypot(day).max(1e-6);
    let len_b = dbx.hypot(dby).max(1e-6);
    let ta_min = -max_ext_cm / len_a;
    let ta_max = 1.0 + max_ext_cm / len_a;
    let ub_min = -max_ext_cm / len_b;
    let ub_max = 1.0 + max_ext_cm / len_b;
    if t >= ta_min && t <= ta_max && u >= ub_min && u <= ub_max {
        let p = Vec2::new(a0.x + t * dax, a0.y + t * day);
        if p.dist(a1) <= max_ext_cm && p.dist(b0) <= max_ext_cm {
            return Some(p);
        }
    }
    None
}

/// Reconstruct a closed 2D polygon loop from a set of polylines (e.g. 4 hand-drawn internal
/// sew lines forming a pouch boundary), tolerating small corner gaps or slight overshoots.
fn build_closed_loop_from_polylines(polylines: &[Vec<Vec2>]) -> Option<Vec<Vec2>> {
    let valid: Vec<&Vec<Vec2>> = polylines.iter().filter(|p| p.len() >= 2).collect();
    if valid.is_empty() {
        return None;
    }

    // Single polyline: only forms a closed region if its start & end meet (within tolerance)
    if valid.len() == 1 {
        let p = valid[0];
        let total = polyline_length(p);
        let gap = p.first()?.dist(*p.last()?);
        if p.len() >= 3 && total > 1.0 && gap <= (total * 0.15).max(4.0) {
            let mut poly = p.clone();
            if poly.first().unwrap().dist(*poly.last().unwrap()) < 1e-4 {
                poly.pop();
            }
            if poly.len() >= 3 && polygon_signed_area(&poly).abs() > 1.0 {
                return Some(poly);
            }
        }
        return None;
    }

    // Order polylines into a greedy nearest-endpoint cycle
    let k = valid.len();
    let mut used = vec![false; k];
    let mut ordered: Vec<Vec<Vec2>> = Vec::with_capacity(k);
    ordered.push(valid[0].clone());
    used[0] = true;

    let mut max_gap = 0.0_f64;
    let mut total_len = polyline_length(valid[0]);
    for _ in 1..k {
        let cur_end = *ordered.last().unwrap().last().unwrap();
        let mut best: Option<(usize, bool, f64)> = None; // (idx, reverse, dist)
        for j in 0..k {
            if used[j] {
                continue;
            }
            let d_start = cur_end.dist(valid[j][0]);
            let d_end = cur_end.dist(*valid[j].last().unwrap());
            let (rev, d) = if d_start <= d_end {
                (false, d_start)
            } else {
                (true, d_end)
            };
            if best.is_none_or(|b| d < b.2) {
                best = Some((j, rev, d));
            }
        }
        let (j, rev, gap) = best?;
        used[j] = true;
        max_gap = max_gap.max(gap);
        let mut pts = valid[j].clone();
        if rev {
            pts.reverse();
        }
        total_len += polyline_length(&pts);
        ordered.push(pts);
    }

    let closing_gap = ordered.last().unwrap().last().unwrap().dist(ordered[0][0]);
    max_gap = max_gap.max(closing_gap);

    // Reject open chains that don't actually enclose a region
    let max_allowed_gap = (total_len * 0.25).clamp(4.0, 12.0);
    if total_len < 1.0 || max_gap > max_allowed_gap {
        return None;
    }

    // Snap adjacent corners cleanly if their segments intersect/nearly meet
    let m = ordered.len();
    for i in 0..m {
        let j = (i + 1) % m;
        let a_len = ordered[i].len();
        let a0 = ordered[i][a_len - 2];
        let a1 = ordered[i][a_len - 1];
        let b0 = ordered[j][0];
        let b1 = ordered[j][1];
        if let Some(corner) = intersect_near_corner(a0, a1, b0, b1, 4.0) {
            ordered[i][a_len - 1] = corner;
            ordered[j][0] = corner;
        }
    }

    let mut poly: Vec<Vec2> = Vec::new();
    for seg in ordered {
        for pt in seg {
            if poly.last().is_none_or(|prev| prev.dist(pt) > 1e-3) {
                poly.push(pt);
            }
        }
    }
    if poly.len() >= 2 && poly.first().unwrap().dist(*poly.last().unwrap()) < 1e-3 {
        poly.pop();
    }
    if poly.len() >= 3 && polygon_signed_area(&poly).abs() > 1.0 {
        Some(poly)
    } else {
        None
    }
}

/// When a second chamber (e.g. a pouch patch) is sewn onto the interior of a larger cloth piece
/// via internal sew lines, the cloth inside that sewn loop separates the two chambers while the
/// cloth outside the loop touches atmosphere. Assign `tri_chamber_out` (or `in`) per-triangle
/// inside every enclosed sewn region so both chambers are watertight and exert zero net thrust.
#[allow(clippy::too_many_arguments)]
fn assign_enclosed_chamber_regions(
    project: &InflatableProject,
    piece_ranges: &[PieceMeshRange],
    global_uv: &[f64],
    global_triangles: &[usize],
    tri_chamber_in: &mut [i32],
    tri_chamber_out: &mut [i32],
    vert_chamber_in: &mut [i32],
    vert_chamber_out: &mut [i32],
) {
    let pieces_by_id: HashMap<&str, &PatternPiece> =
        project.pieces.iter().map(|p| (p.id.as_str(), p)).collect();

    for r in piece_ranges {
        let piece = &project.pieces[r.piece_idx];
        if piece.internal_lines.is_empty() {
            continue;
        }
        let p_in = piece.chamber_in.unwrap_or(-1);
        let p_out = piece.chamber_out.unwrap_or(-1);
        // Only needed when exactly one side of the piece is a chamber and the other is open to outside (-1).
        // Pieces with neither side assigned (`Outside / Outside`) are structural reinforcement patches/straps
        // and must never be turned into pressurized chamber walls!
        if (p_in >= 0 && p_out >= 0) || (p_in < 0 && p_out < 0) {
            continue;
        }

        // Group seam polylines on this piece by (foreign chamber, foreign piece) so multiple
        // separate pouches of the same chamber (e.g. series pouch-motor lobes) each close their
        // own enclosed region, with fallback to chamber-wide chaining if multiple foreign pieces
        // share a single enclosed loop.
        type PiecePolylineGroup = (bool, Vec<Vec<Vec2>>);
        let mut piece_polylines: HashMap<(i32, String), PiecePolylineGroup> = HashMap::new();
        let sides = get_boundary_sides(piece);

        for seam in &project.seams {
            let my_members: Vec<&SeamMember> = seam
                .members
                .iter()
                .filter(|m| m.piece_id == piece.id)
                .collect();
            if my_members.is_empty() {
                continue;
            }
            // Find any (foreign chamber, foreign piece) pairs on the other members of this seam
            let mut foreign_targets: Vec<(i32, String)> = Vec::new();
            for other_m in &seam.members {
                if other_m.piece_id == piece.id {
                    continue;
                }
                if let Some(other_p) = pieces_by_id.get(other_m.piece_id.as_str()) {
                    for opt_c in [other_p.chamber_in, other_p.chamber_out] {
                        if let Some(cid) = opt_c
                            && cid != p_in
                            && cid != p_out
                        {
                            let key = (cid, other_p.id.clone());
                            if !foreign_targets.contains(&key) {
                                foreign_targets.push(key);
                            }
                        }
                    }
                }
            }
            for key in foreign_targets {
                let entry = piece_polylines.entry(key).or_insert((false, Vec::new()));
                for mm in &my_members {
                    match mm.kind {
                        SeamMemberKind::Internal => {
                            if let Some(lid) = &mm.internal_line_id
                                && let Some(il) = piece.internal_lines.iter().find(|l| &l.id == lid)
                            {
                                entry.0 = true;
                                let segs = get_internal_line_segments(il);
                                let si = mm.side_index.unwrap_or(0);
                                if let Some(seg) = segs.get(si) {
                                    entry.1.push(seg.points.clone());
                                } else {
                                    entry.1.push(il.points.clone());
                                }
                            }
                        }
                        SeamMemberKind::Boundary => {
                            if let Some(si) = mm.side_index
                                && let Some(s) = sides.iter().find(|s| s.side_index == si)
                            {
                                entry.1.push(s.points.clone());
                            }
                        }
                    }
                }
            }
        }

        let mut enclosed_loops: Vec<(i32, Vec<Vec2>)> = Vec::new();
        let mut fallback_by_cid: HashMap<i32, (bool, Vec<Vec<Vec2>>)> = HashMap::new();
        for ((cid, _other_pid), (has_internal, polylines)) in piece_polylines {
            if has_internal && let Some(loop_poly) = build_closed_loop_from_polylines(&polylines) {
                enclosed_loops.push((cid, loop_poly));
            } else {
                let fb = fallback_by_cid.entry(cid).or_insert((false, Vec::new()));
                fb.0 |= has_internal;
                fb.1.extend(polylines);
            }
        }
        for (cid, (has_internal, polylines)) in fallback_by_cid {
            if has_internal && let Some(loop_poly) = build_closed_loop_from_polylines(&polylines) {
                enclosed_loops.push((cid, loop_poly));
            }
        }

        let assign_to_out = p_out < 0 && p_in >= 0;
        for (target_cid, loop_poly) in enclosed_loops {
            for t in r.tri_start..r.tri_end {
                let i0 = global_triangles[t * 3];
                let i1 = global_triangles[t * 3 + 1];
                let i2 = global_triangles[t * 3 + 2];
                let cx_cm =
                    ((global_uv[i0 * 2] + global_uv[i1 * 2] + global_uv[i2 * 2]) / 3.0) * 100.0;
                let cy_cm =
                    ((global_uv[i0 * 2 + 1] + global_uv[i1 * 2 + 1] + global_uv[i2 * 2 + 1]) / 3.0)
                        * 100.0;
                if is_point_in_polygon(Vec2::new(cx_cm, cy_cm), &loop_poly) {
                    if assign_to_out {
                        tri_chamber_out[t] = target_cid;
                    } else {
                        tri_chamber_in[t] = target_cid;
                    }
                }
            }
            for vi in r.vert_start..r.vert_end {
                let vx_cm = global_uv[vi * 2] * 100.0;
                let vy_cm = global_uv[vi * 2 + 1] * 100.0;
                if is_point_in_polygon(Vec2::new(vx_cm, vy_cm), &loop_poly) {
                    if assign_to_out {
                        vert_chamber_out[vi] = target_cid;
                    } else {
                        vert_chamber_in[vi] = target_cid;
                    }
                }
            }
        }
    }
}

/// Ensure unhinted pieces (e.g. circular end caps or flat pouch patches aligned onto a cylinder)
/// have outward-pointing triangle normals so every closed chamber has balanced pressure forces.
#[allow(clippy::too_many_arguments)]
fn orient_unhinted_chamber_pieces(
    project: &InflatableProject,
    piece_ranges: &[PieceMeshRange],
    eff_hints: &[EffectiveHint],
    global_positions: &[f64],
    global_triangles: &mut [usize],
    tri_inv_dm: &mut [f64],
    tri_chamber_in: &[i32],
    tri_chamber_out: &[i32],
) {
    let n_p = piece_ranges.len();
    let mut flipped = vec![false; n_p];

    let flip_piece = |p_idx: usize,
                      piece_ranges: &[PieceMeshRange],
                      global_triangles: &mut [usize],
                      tri_inv_dm: &mut [f64]| {
        let r = &piece_ranges[p_idx];
        for t in r.tri_start..r.tri_end {
            global_triangles.swap(t * 3 + 1, t * 3 + 2);
            // Preserve exact warp/weft deformation gradient F = [f0, f1] after swapping e1 <-> e2
            tri_inv_dm.swap(t * 4, t * 4 + 2);
            tri_inv_dm.swap(t * 4 + 1, t * 4 + 3);
        }
    };

    for ch in &project.chambers {
        let cid = ch.id;
        // Compute chamber centroid & per-piece oriented vector area contribution
        let mut piece_area_vec = vec![DVec3::ZERO; n_p];
        let mut piece_centroid = vec![DVec3::ZERO; n_p];
        let mut piece_area_sum = vec![0.0_f64; n_p];
        let mut ch_centroid_num = DVec3::ZERO;
        let mut ch_area_sum = 0.0_f64;

        for (pi, r) in piece_ranges.iter().enumerate() {
            for t in r.tri_start..r.tri_end {
                let c_in = tri_chamber_in[t];
                let c_out = tri_chamber_out[t];
                let sign = if c_in == cid && c_out != cid {
                    1.0
                } else if c_out == cid && c_in != cid {
                    -1.0
                } else {
                    continue;
                };
                let (i0, i1, i2) = (
                    global_triangles[t * 3] * 3,
                    global_triangles[t * 3 + 1] * 3,
                    global_triangles[t * 3 + 2] * 3,
                );
                let p0 = DVec3::new(
                    global_positions[i0],
                    global_positions[i0 + 1],
                    global_positions[i0 + 2],
                );
                let p1 = DVec3::new(
                    global_positions[i1],
                    global_positions[i1 + 1],
                    global_positions[i1 + 2],
                );
                let p2 = DVec3::new(
                    global_positions[i2],
                    global_positions[i2 + 1],
                    global_positions[i2 + 2],
                );
                let av = (p1 - p0).cross(p2 - p0) * (0.5 * sign);
                let a_mag = av.length();
                let tc = (p0 + p1 + p2) / 3.0;
                piece_area_vec[pi] += av;
                piece_centroid[pi] += tc * a_mag;
                piece_area_sum[pi] += a_mag;
                ch_centroid_num += tc * a_mag;
                ch_area_sum += a_mag;
            }
        }
        if ch_area_sum < 1e-8 {
            continue;
        }
        let ch_center = ch_centroid_num / ch_area_sum;
        // Net oriented opening vector of already-oriented (explicit / cylinder-hinted) pieces in this chamber.
        let mut anchored_vec = DVec3::ZERO;
        for pi in 0..n_p {
            if eff_hints[pi].explicit || eff_hints[pi].hint.is_some() {
                anchored_vec += piece_area_vec[pi];
            }
        }

        for pi in 0..n_p {
            if flipped[pi] || piece_area_sum[pi] < 1e-8 {
                continue;
            }
            // Only auto-orient unhinted pieces (explicit or cylinder-hinted pieces already have known orientation)
            if eff_hints[pi].explicit || eff_hints[pi].hint.is_some() {
                continue;
            }
            let av = piece_area_vec[pi];
            let pc = piece_centroid[pi] / piece_area_sum[pi];
            let radial = pc - ch_center;

            // If anchored/cylinder pieces leave a clear directional opening aligned with this
            // piece's normal (e.g. an internal-line pouch sewn onto the side of a cylinder, even
            // wrapping >180°), this unhinted patch MUST oppose `anchored_vec` so the chamber's
            // net pressure force sums to zero. Require alignment (|cos| > 0.5) so a perpendicular
            // opening (like a cutout dart on the cylinder wall) never mis-orients an end cap.
            let av_len = av.length();
            let anc_len = anchored_vec.length();
            let aligned_with_opening = av_len > 1e-6
                && anc_len > 0.15 * av_len
                && av.dot(anchored_vec).abs() > 0.5 * av_len * anc_len;
            let should_flip = if aligned_with_opening {
                av.dot(anchored_vec) > 0.0
            } else {
                // Balanced anchored shell or perpendicular opening (e.g. end caps of a cylinder):
                // orient each unhinted cap/face outward away from the chamber centroid.
                radial.length() > 0.02
                    && av_len > 1e-5
                    && radial.dot(av) < -0.2 * radial.length() * av_len
            };

            if should_flip {
                flip_piece(pi, piece_ranges, global_triangles, tri_inv_dm);
                anchored_vec -= av; // flipped contribution now closes the chamber
                flipped[pi] = true;
            } else {
                anchored_vec += av;
                // Mark as oriented so a shared baffle correctly oriented for chamber 1
                // is never erroneously flipped when chamber 2 is processed.
                flipped[pi] = true;
            }
        }
    }
}

/// High-level mode selector for editing a piece's `Init3DHint` in the UI.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Init3DKind {
    Auto,
    Plane,
    Cylinder,
    CylinderX,
    LensCurved,
}

impl Init3DKind {
    pub fn label(self) -> &'static str {
        match self {
            Init3DKind::Auto => "Auto (Seam-Aligned)",
            Init3DKind::Plane => "Plane (Flat)",
            Init3DKind::Cylinder => "Cylinder (Y-Axis)",
            Init3DKind::CylinderX => "Cylinder (X-Axis)",
            Init3DKind::LensCurved => "Lens Curved",
        }
    }

    pub fn short_label(self) -> &'static str {
        match self {
            Init3DKind::Auto => "Auto",
            Init3DKind::Plane => "Plane",
            Init3DKind::Cylinder => "Cyl Y",
            Init3DKind::CylinderX => "Cyl X",
            Init3DKind::LensCurved => "Lens",
        }
    }
}

pub fn init3d_kind(hint: &Option<Init3DHint>) -> Init3DKind {
    match hint {
        None => Init3DKind::Auto,
        Some(Init3DHint::Plane { .. }) => Init3DKind::Plane,
        Some(Init3DHint::Cylinder { .. }) => Init3DKind::Cylinder,
        Some(Init3DHint::CylinderX { .. }) => Init3DKind::CylinderX,
        Some(Init3DHint::LensCurved { .. }) => Init3DKind::LensCurved,
    }
}

/// Compute the 3D centroid (in cm) of a piece's starting vertices in `mesh.init_positions`.
pub fn piece_init_centroid_cm(piece: &PatternPiece, mesh: &SimMesh) -> [f64; 3] {
    if let Some(range) = mesh.piece_ranges.iter().find(|r| r.piece_id == piece.id)
        && range.vert_end > range.vert_start
    {
        let mut sum = [0.0_f64; 3];
        let count = (range.vert_end - range.vert_start) as f64;
        for vi in range.vert_start..range.vert_end {
            sum[0] += mesh.init_positions[vi * 3];
            sum[1] += mesh.init_positions[vi * 3 + 1];
            sum[2] += mesh.init_positions[vi * 3 + 2];
        }
        return [
            (sum[0] / count) * 100.0,
            (sum[1] / count) * 100.0,
            (sum[2] / count) * 100.0,
        ];
    }
    [piece.offset_x, piece.offset_y, 0.0]
}

fn orthonormal_plane_basis(axis_x: [f64; 3], axis_y: [f64; 3]) -> (DVec3, DVec3, DVec3) {
    let mut ax = DVec3::from_array(axis_x);
    if ax.length_squared() < 1e-12 {
        ax = DVec3::X;
    } else {
        ax = ax.normalize();
    }
    let ay_raw = DVec3::from_array(axis_y);
    let mut ay = ay_raw - ax * ay_raw.dot(ax);
    if ay.length_squared() < 1e-12 {
        let fallback = if ax.y.abs() < 0.9 { DVec3::Y } else { DVec3::Z };
        ay = (fallback - ax * fallback.dot(ax)).normalize();
    } else {
        ay = ay.normalize();
    }
    let az = ax.cross(ay).normalize();
    (ax, ay, az)
}

/// Decompose a `Plane`'s `(axis_x, axis_y)` into XYZ Euler angles in degrees.
pub fn plane_axes_to_euler_deg(axis_x: [f64; 3], axis_y: [f64; 3]) -> [f64; 3] {
    let (ax, ay, az) = orthonormal_plane_basis(axis_x, axis_y);
    let q = DQuat::from_mat3(&DMat3::from_cols(ax, ay, az)).normalize();
    let (rx, ry, rz) = q.to_euler(glam::EulerRot::XYZ);
    let clean = |rad: f64| {
        let d = rad.to_degrees();
        if d.abs() < 1e-6 { 0.0 } else { d }
    };
    [clean(rx), clean(ry), clean(rz)]
}

fn euler_deg_to_quat(euler_deg: [f64; 3]) -> DQuat {
    if euler_deg[0].abs() < 1e-12 && euler_deg[1].abs() < 1e-12 && euler_deg[2].abs() < 1e-12 {
        return DQuat::IDENTITY;
    }
    DQuat::from_euler(
        glam::EulerRot::XYZ,
        euler_deg[0].to_radians(),
        euler_deg[1].to_radians(),
        euler_deg[2].to_radians(),
    )
    .normalize()
}

fn quat_to_euler_deg(q: DQuat) -> [f64; 3] {
    let (rx, ry, rz) = q.normalize().to_euler(glam::EulerRot::XYZ);
    let clean = |rad: f64| {
        let d = rad.to_degrees();
        if d.abs() < 1e-6 { 0.0 } else { d }
    };
    [clean(rx), clean(ry), clean(rz)]
}

fn lens_vertices_center_cm(piece: &PatternPiece, hint: &Init3DHint) -> DVec3 {
    if piece.vertices.is_empty() {
        return match hint {
            Init3DHint::LensCurved { origin_cm, .. } => DVec3::from_array(*origin_cm),
            _ => DVec3::ZERO,
        };
    }
    let eff = EffectiveHint {
        hint: Some(hint.clone()),
        taper: None,
        explicit: true,
    };
    let mut sum = DVec3::ZERO;
    for v in &piece.vertices {
        let p = place_vertex_3d(piece, &eff, v.x, v.y, 0);
        sum += DVec3::new(p[0] * 100.0, p[1] * 100.0, p[2] * 100.0);
    }
    sum / (piece.vertices.len() as f64)
}

/// Set a `LensCurved` piece's 3D Euler rotation (XYZ degrees) in place while keeping its 3D centroid fixed.
pub fn set_lens_rotation_in_place(
    piece: &PatternPiece,
    hint: &mut Init3DHint,
    new_euler_deg: [f64; 3],
) {
    let c_before = lens_vertices_center_cm(piece, hint);
    if let Init3DHint::LensCurved {
        origin_cm,
        rot_euler_deg,
        ..
    } = hint
    {
        let q_old = euler_deg_to_quat(*rot_euler_deg);
        let q_new = euler_deg_to_quat(new_euler_deg);
        let dq = (q_new * q_old.inverse()).normalize();
        let o_old = DVec3::from_array(*origin_cm);
        let o_new = c_before + dq * (o_old - c_before);
        *origin_cm = o_new.to_array();
        *rot_euler_deg = new_euler_deg;
    }
}

/// Build orthonormal `(axis_x, axis_y)` vectors from XYZ Euler angles in degrees.
pub fn euler_deg_to_plane_axes(euler_deg: [f64; 3]) -> ([f64; 3], [f64; 3]) {
    let q = DQuat::from_euler(
        glam::EulerRot::XYZ,
        euler_deg[0].to_radians(),
        euler_deg[1].to_radians(),
        euler_deg[2].to_radians(),
    );
    let ax = (q * DVec3::X).normalize();
    let ay = (q * DVec3::Y).normalize();
    (ax.to_array(), ay.to_array())
}

/// Return the 3D position (in cm) of a `Plane` piece's 2D bounding-box center.
pub fn plane_center_cm(
    piece: &PatternPiece,
    origin_cm: [f64; 3],
    axis_x: [f64; 3],
    axis_y: [f64; 3],
) -> [f64; 3] {
    let b = get_piece_bounds(piece);
    let cx = (b.min_x + b.max_x) * 0.5;
    let cy = (b.min_y + b.max_y) * 0.5;
    [
        origin_cm[0] + cx * axis_x[0] + cy * axis_y[0],
        origin_cm[1] + cx * axis_x[1] + cy * axis_y[1],
        origin_cm[2] + cx * axis_x[2] + cy * axis_y[2],
    ]
}

/// Compute `origin_cm` for a `Plane` so that its 2D bounding-box center sits at `center_cm`.
pub fn plane_origin_from_center_cm(
    piece: &PatternPiece,
    center_cm: [f64; 3],
    axis_x: [f64; 3],
    axis_y: [f64; 3],
) -> [f64; 3] {
    let b = get_piece_bounds(piece);
    let cx = (b.min_x + b.max_x) * 0.5;
    let cy = (b.min_y + b.max_y) * 0.5;
    [
        center_cm[0] - cx * axis_x[0] - cy * axis_y[0],
        center_cm[1] - cx * axis_x[1] - cy * axis_y[1],
        center_cm[2] - cx * axis_x[2] - cy * axis_y[2],
    ]
}

/// Infer an explicit `Init3DHint` that reproduces a piece's current starting 3D pose in `mesh`.
pub fn infer_piece_init3d_hint(
    piece: &PatternPiece,
    project: &InflatableProject,
    mesh: &SimMesh,
) -> Init3DHint {
    if let Some(h) = &piece.init3d {
        return h.clone();
    }
    let actual_center = piece_init_centroid_cm(piece, mesh);

    if let Some((mut cyl, _)) = detect_self_closing_cylinder(piece, project) {
        if let Some(range) = mesh.piece_ranges.iter().find(|r| r.piece_id == piece.id)
            && range.vert_end > range.vert_start
        {
            let eff = EffectiveHint {
                hint: Some(cyl.clone()),
                taper: None,
                explicit: true,
            };
            let mut raw_sum = [0.0_f64; 3];
            let count = (range.vert_end - range.vert_start) as f64;
            for vi in range.vert_start..range.vert_end {
                let p = place_vertex_3d(
                    piece,
                    &eff,
                    mesh.rest_uv[vi * 2] * 100.0,
                    mesh.rest_uv[vi * 2 + 1] * 100.0,
                    range.piece_idx,
                );
                raw_sum[0] += p[0] * 100.0;
                raw_sum[1] += p[1] * 100.0;
                raw_sum[2] += p[2] * 100.0;
            }
            let delta = [
                actual_center[0] - raw_sum[0] / count,
                actual_center[1] - raw_sum[1] / count,
                actual_center[2] - raw_sum[2] / count,
            ];
            translate_init3d_hint(&mut cyl, delta);
        }
        return cyl;
    }

    if let Some(range) = mesh.piece_ranges.iter().find(|r| r.piece_id == piece.id)
        && range.vert_end > range.vert_start + 2
    {
        let mut src = Vec::with_capacity(range.vert_end - range.vert_start);
        let mut dst = Vec::with_capacity(range.vert_end - range.vert_start);
        for vi in range.vert_start..range.vert_end {
            src.push(DVec3::new(
                mesh.rest_uv[vi * 2] * 100.0,
                mesh.rest_uv[vi * 2 + 1] * 100.0,
                0.0,
            ));
            dst.push(DVec3::new(
                mesh.init_positions[vi * 3] * 100.0,
                mesh.init_positions[vi * 3 + 1] * 100.0,
                mesh.init_positions[vi * 3 + 2] * 100.0,
            ));
        }
        if let Some((q, trans)) = compute_rigid_transform_3d(&src, &dst) {
            let ax = (q * DVec3::X).normalize();
            let ay = (q * DVec3::Y).normalize();
            let az = ax.cross(ay);

            let mut avg_n = DVec3::ZERO;
            for t in range.tri_start..range.tri_end {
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
                avg_n += (p1 - p0).cross(p2 - p0);
            }
            let flip_normal = avg_n.length_squared() > 1e-16 && avg_n.dot(az) < 0.0;
            return Init3DHint::Plane {
                origin_cm: trans.to_array(),
                axis_x: ax.to_array(),
                axis_y: ay.to_array(),
                flip_normal,
            };
        }
    }

    Init3DHint::Plane {
        origin_cm: plane_origin_from_center_cm(
            piece,
            actual_center,
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
        ),
        axis_x: [1.0, 0.0, 0.0],
        axis_y: [0.0, 1.0, 0.0],
        flip_normal: false,
    }
}

/// Create a default `Init3DHint` for `kind`, anchored near `center_cm`.
pub fn default_init3d_hint_for_kind(
    piece: &PatternPiece,
    kind: Init3DKind,
    center_cm: [f64; 3],
) -> Option<Init3DHint> {
    let b = get_piece_bounds(piece);
    let cy = (b.min_y + b.max_y) * 0.5;
    match kind {
        Init3DKind::Auto => None,
        Init3DKind::Plane => Some(Init3DHint::Plane {
            origin_cm: plane_origin_from_center_cm(
                piece,
                center_cm,
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
            ),
            axis_x: [1.0, 0.0, 0.0],
            axis_y: [0.0, 1.0, 0.0],
            flip_normal: false,
        }),
        Init3DKind::Cylinder => Some(Init3DHint::Cylinder {
            radius_cm: (b.width / (2.0 * std::f64::consts::PI)).max(1.0),
            origin_cm: [center_cm[0], center_cm[1] - cy, center_cm[2]],
            angle_offset_rad: 0.0,
            y_sign: 1,
            normal_outward: true,
        }),
        Init3DKind::CylinderX => Some(Init3DHint::CylinderX {
            radius_cm: (b.width / (2.0 * std::f64::consts::PI)).max(1.0),
            origin_cm: [center_cm[0] - cy, center_cm[1], center_cm[2]],
            angle_offset_rad: 0.0,
            x_sign: 1,
            normal_outward: true,
            wrap_y: false,
        }),
        Init3DKind::LensCurved => Some(Init3DHint::LensCurved {
            radius_cm: (b.width / std::f64::consts::PI).max(2.0),
            origin_cm: center_cm,
            center_angle_rad: 0.0,
            angular_span_rad: std::f64::consts::PI * 0.75,
            radial_offset_cm: 1.5,
            axis_x: false,
            rot_euler_deg: [0.0, 0.0, 0.0],
        }),
    }
}

/// Translate any `Init3DHint` in world space by `delta_cm`.
pub fn translate_init3d_hint(hint: &mut Init3DHint, delta_cm: [f64; 3]) {
    let origin = match hint {
        Init3DHint::Cylinder { origin_cm, .. }
        | Init3DHint::CylinderX { origin_cm, .. }
        | Init3DHint::Plane { origin_cm, .. }
        | Init3DHint::LensCurved { origin_cm, .. } => origin_cm,
    };
    origin[0] += delta_cm[0];
    origin[1] += delta_cm[1];
    origin[2] += delta_cm[2];
}

/// Rotate an `Init3DHint` in place around a world axis (`axis` unit vector, `angle_rad` radians).
/// For `Plane`, rotates around the piece's 3D bounding-box center so the piece spins in place.
/// For `Cylinder`/`CylinderX`/`LensCurved`, adjusts the cylindrical wrap angle when rotated about its axis.
pub fn rotate_init3d_hint(
    piece: &PatternPiece,
    hint: &mut Init3DHint,
    axis: DVec3,
    angle_rad: f64,
) {
    if angle_rad.abs() < 1e-12 || axis.length_squared() < 1e-12 {
        return;
    }
    let axis_n = axis.normalize();
    match hint {
        Init3DHint::Plane {
            origin_cm,
            axis_x,
            axis_y,
            ..
        } => {
            let center = plane_center_cm(piece, *origin_cm, *axis_x, *axis_y);
            let q = DQuat::from_axis_angle(axis_n, angle_rad);
            let (ax, ay, _) = orthonormal_plane_basis(*axis_x, *axis_y);
            let new_ax = (q * ax).normalize();
            let raw_ay = q * ay;
            let new_ay = (raw_ay - new_ax * raw_ay.dot(new_ax)).normalize();
            *axis_x = new_ax.to_array();
            *axis_y = new_ay.to_array();
            *origin_cm = plane_origin_from_center_cm(piece, center, *axis_x, *axis_y);
        }
        Init3DHint::Cylinder {
            angle_offset_rad, ..
        } => {
            if axis_n.y.abs() > 0.5 {
                *angle_offset_rad += angle_rad * axis_n.y.signum();
            }
        }
        Init3DHint::CylinderX {
            angle_offset_rad, ..
        } => {
            if axis_n.x.abs() > 0.5 {
                *angle_offset_rad += angle_rad * axis_n.x.signum();
            }
        }
        Init3DHint::LensCurved { .. } => {
            let c_before = lens_vertices_center_cm(piece, hint);
            let dq = DQuat::from_axis_angle(axis_n, angle_rad);
            if let Init3DHint::LensCurved {
                origin_cm,
                rot_euler_deg,
                ..
            } = hint
            {
                let q_old = euler_deg_to_quat(*rot_euler_deg);
                let q_new = (dq * q_old).normalize();
                let o_old = DVec3::from_array(*origin_cm);
                let o_new = c_before + dq * (o_old - c_before);
                *origin_cm = o_new.to_array();
                *rot_euler_deg = quat_to_euler_deg(q_new);
            }
        }
    }
}
