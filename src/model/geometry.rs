use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::model::types::*;

static ID_COUNTER: AtomicU64 = AtomicU64::new(1);

pub fn gen_id(prefix: &str) -> String {
    let n = ID_COUNTER.fetch_add(1, Ordering::Relaxed);
    format!("{prefix}_{n}")
}

pub fn polyline_length(pts: &[Vec2]) -> f64 {
    let mut total = 0.0;
    for i in 0..pts.len().saturating_sub(1) {
        total += pts[i].dist(pts[i + 1]);
    }
    total
}

pub fn sample_polyline(pts: &[Vec2], num_segments: usize, closed: bool) -> Vec<Vec2> {
    if pts.len() < 2 || num_segments == 0 {
        return pts.to_vec();
    }
    let mut seq = pts.to_vec();
    if closed {
        let first = seq[0];
        let last = *seq.last().unwrap();
        if first.dist(last) > 1e-9 {
            seq.push(first);
        }
    }
    let mut cum = Vec::with_capacity(seq.len());
    cum.push(0.0);
    for i in 1..seq.len() {
        cum.push(cum[i - 1] + seq[i - 1].dist(seq[i]));
    }
    let total = *cum.last().unwrap();
    if total < 1e-9 {
        return vec![seq[0]; num_segments + 1];
    }

    let mut out = Vec::with_capacity(num_segments + 1);
    let mut seg = 0;
    for k in 0..=num_segments {
        let target = if k == num_segments {
            total
        } else {
            total * (k as f64) / (num_segments as f64)
        };
        while seg + 1 < cum.len() - 1 && cum[seg + 1] < target {
            seg += 1;
        }
        let s0 = cum[seg];
        let s1 = cum[seg + 1];
        let t = if s1 - s0 > 1e-12 {
            ((target - s0) / (s1 - s0)).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let a = seq[seg];
        let b = seq[seg + 1];
        out.push(Vec2::new(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t));
    }
    out
}

pub fn polygon_signed_area(pts: &[Vec2]) -> f64 {
    let n = pts.len();
    if n < 3 {
        return 0.0;
    }
    let mut sum = 0.0;
    for i in 0..n {
        let a = pts[i];
        let b = pts[(i + 1) % n];
        sum += a.x * b.y - b.x * a.y;
    }
    sum * 0.5
}

pub fn is_point_in_polygon(pt: Vec2, poly: &[Vec2]) -> bool {
    let mut inside = false;
    let n = poly.len();
    if n < 3 {
        return false;
    }
    let mut j = n - 1;
    for i in 0..n {
        let xi = poly[i].x;
        let yi = poly[i].y;
        let xj = poly[j].x;
        let yj = poly[j].y;
        let intersect = ((yi > pt.y) != (yj > pt.y))
            && (pt.x < (xj - xi) * (pt.y - yi) / (yj - yi + 1e-18) + xi);
        if intersect {
            inside = !inside;
        }
        j = i;
    }
    inside
}

pub fn get_piece_area(piece: &PatternPiece) -> f64 {
    let pts: Vec<Vec2> = piece.vertices.iter().map(|v| Vec2::new(v.x, v.y)).collect();
    let mut area = polygon_signed_area(&pts).abs();
    if let Some(holes) = &piece.holes {
        for h in holes {
            let hpts: Vec<Vec2> = h.vertices.iter().map(|v| Vec2::new(v.x, v.y)).collect();
            area -= polygon_signed_area(&hpts).abs();
        }
    }
    area.max(0.0)
}

#[derive(Debug, Clone, Copy)]
pub struct PieceBounds {
    pub min_x: f64,
    pub max_x: f64,
    pub min_y: f64,
    pub max_y: f64,
    pub width: f64,
    pub height: f64,
}

pub fn get_piece_bounds(piece: &PatternPiece) -> PieceBounds {
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for v in &piece.vertices {
        min_x = min_x.min(v.x);
        max_x = max_x.max(v.x);
        min_y = min_y.min(v.y);
        max_y = max_y.max(v.y);
    }
    if !min_x.is_finite() {
        return PieceBounds {
            min_x: 0.0,
            max_x: 0.0,
            min_y: 0.0,
            max_y: 0.0,
            width: 0.0,
            height: 0.0,
        };
    }
    PieceBounds {
        min_x,
        max_x,
        min_y,
        max_y,
        width: max_x - min_x,
        height: max_y - min_y,
    }
}

pub fn get_piece_centroid(piece: &PatternPiece) -> Vec2 {
    if piece.vertices.is_empty() {
        return Vec2::new(0.0, 0.0);
    }
    let mut sx = 0.0;
    let mut sy = 0.0;
    for v in &piece.vertices {
        sx += v.x;
        sy += v.y;
    }
    let n = piece.vertices.len() as f64;
    Vec2::new(sx / n, sy / n)
}

pub fn get_loop_sides(
    verts: &[PatternVertex],
    start_side_index: usize,
    hole_id: Option<&str>,
    invert_normal: bool,
) -> Vec<BoundarySide> {
    let n = verts.len();
    if n < 3 {
        return Vec::new();
    }
    let mut anchors: Vec<usize> = verts
        .iter()
        .enumerate()
        .filter(|(_, v)| v.is_anchor)
        .map(|(i, _)| i)
        .collect();
    if anchors.is_empty() {
        anchors.push(0);
    }
    let mut sides = Vec::with_capacity(anchors.len());
    for ai in 0..anchors.len() {
        let start_idx = anchors[ai];
        let end_idx = anchors[(ai + 1) % anchors.len()];
        let is_full_loop = anchors.len() == 1;
        let mut idxs = Vec::new();
        let mut pts = Vec::new();
        let mut cur = start_idx;
        let mut guard = 0;
        loop {
            idxs.push(cur);
            pts.push(Vec2::new(verts[cur].x, verts[cur].y));
            cur = (cur + 1) % n;
            guard += 1;
            if cur == end_idx || guard > n + 1 {
                break;
            }
        }
        idxs.push(end_idx);
        pts.push(Vec2::new(verts[end_idx].x, verts[end_idx].y));

        let length_cm = polyline_length(&pts);
        let half = length_cm * 0.5;
        let mut acc = 0.0;
        let mut mid = pts[0];
        let mut normal = Vec2::new(0.0, -1.0);
        for i in 0..pts.len().saturating_sub(1) {
            let a = pts[i];
            let b = pts[i + 1];
            let seg = a.dist(b);
            if acc + seg >= half || i + 2 == pts.len() {
                let t = if seg > 1e-9 {
                    ((half - acc) / seg).clamp(0.0, 1.0)
                } else {
                    0.5
                };
                mid = Vec2::new(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t);
                let dx = b.x - a.x;
                let dy = b.y - a.y;
                let d = dx.hypot(dy).max(1e-9);
                let sign = if invert_normal { -1.0 } else { 1.0 };
                normal = Vec2::new((dy / d) * sign, (-dx / d) * sign);
                break;
            }
            acc += seg;
        }

        sides.push(BoundarySide {
            side_index: start_side_index + ai,
            hole_id: hole_id.map(str::to_string),
            start_vertex_idx: start_idx,
            end_vertex_idx: end_idx,
            vertex_indices: idxs,
            points: pts,
            length_cm,
            midpoint: mid,
            normal,
            is_full_loop,
        });
    }
    sides
}

pub fn get_boundary_sides(piece: &PatternPiece) -> Vec<BoundarySide> {
    let mut sides = get_loop_sides(&piece.vertices, 0, None, false);
    if let Some(holes) = &piece.holes {
        for hole in holes {
            let start = sides.len();
            sides.extend(get_loop_sides(&hole.vertices, start, Some(&hole.id), true));
        }
    }
    sides
}

#[derive(Debug, Clone)]
pub struct InternalSegment {
    pub line_id: String,
    pub segment_index: usize,
    pub start_pt_idx: usize,
    pub end_pt_idx: usize,
    pub point_indices: Vec<usize>,
    pub points: Vec<Vec2>,
    pub length_cm: f64,
    pub midpoint: Vec2,
    pub is_full_loop: bool,
}

pub fn internal_line_length(line: &InternalSewLine) -> f64 {
    let n = line.points.len();
    if n < 2 {
        return 0.0;
    }
    let mut total = polyline_length(&line.points);
    if line.closed && n >= 3 {
        total += line.points[n - 1].dist(line.points[0]);
    }
    total
}

pub fn is_internal_point_anchor(line: &InternalSewLine, pt_idx: usize) -> bool {
    let n = line.points.len();
    if pt_idx >= n || n < 2 {
        return false;
    }
    let is_closed = line.closed && n >= 3;
    if line.point_anchors.len() == n {
        if !is_closed && (pt_idx == 0 || pt_idx + 1 == n) {
            return true;
        }
        if is_closed && !line.point_anchors.iter().any(|&a| a) {
            return pt_idx == 0;
        }
        line.point_anchors[pt_idx]
    } else if is_closed {
        pt_idx == 0
    } else {
        pt_idx == 0 || pt_idx + 1 == n
    }
}

pub fn get_internal_line_anchors(line: &InternalSewLine) -> Vec<usize> {
    let n = line.points.len();
    if n < 2 {
        return Vec::new();
    }
    let is_closed = line.closed && n >= 3;
    let mut anchors: Vec<usize> = (0..n)
        .filter(|&i| is_internal_point_anchor(line, i))
        .collect();
    if is_closed {
        if anchors.is_empty() {
            anchors.push(0);
        }
    } else {
        if anchors.first() != Some(&0) {
            anchors.insert(0, 0);
        }
        if anchors.last() != Some(&(n - 1)) {
            anchors.push(n - 1);
        }
    }
    anchors
}

pub fn get_internal_line_segments(line: &InternalSewLine) -> Vec<InternalSegment> {
    let n = line.points.len();
    if n < 2 {
        return Vec::new();
    }
    let is_closed = line.closed && n >= 3;
    let anchors = get_internal_line_anchors(line);
    let seg_count = if is_closed {
        anchors.len()
    } else {
        anchors.len().saturating_sub(1)
    };
    let mut out = Vec::with_capacity(seg_count);
    for si in 0..seg_count {
        let start_idx = anchors[si];
        let end_idx = if is_closed {
            anchors[(si + 1) % anchors.len()]
        } else {
            anchors[si + 1]
        };
        let is_full_loop = is_closed && anchors.len() == 1;
        let mut idxs = Vec::new();
        let mut pts = Vec::new();
        if is_closed {
            let mut cur = start_idx;
            let mut guard = 0;
            loop {
                idxs.push(cur);
                pts.push(line.points[cur]);
                cur = (cur + 1) % n;
                guard += 1;
                if cur == end_idx || guard > n + 1 {
                    break;
                }
            }
            idxs.push(end_idx);
            pts.push(line.points[end_idx]);
        } else {
            for i in start_idx..=end_idx {
                idxs.push(i);
                pts.push(line.points[i]);
            }
        }
        let length_cm = polyline_length(&pts);
        let half = length_cm * 0.5;
        let mut acc = 0.0;
        let mut mid = pts[0];
        for i in 0..pts.len().saturating_sub(1) {
            let a = pts[i];
            let b = pts[i + 1];
            let seg = a.dist(b);
            if acc + seg >= half || i + 2 == pts.len() {
                let t = if seg > 1e-9 {
                    ((half - acc) / seg).clamp(0.0, 1.0)
                } else {
                    0.5
                };
                mid = Vec2::new(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t);
                break;
            }
            acc += seg;
        }
        out.push(InternalSegment {
            line_id: line.id.clone(),
            segment_index: si,
            start_pt_idx: start_idx,
            end_pt_idx: end_idx,
            point_indices: idxs,
            points: pts,
            length_cm,
            midpoint: mid,
            is_full_loop,
        });
    }
    out
}

pub fn point_along_internal_segment(seg: &InternalSegment, frac: f64) -> (Vec2, usize) {
    let f = frac.clamp(0.05, 0.95);
    let target = seg.length_cm * f;
    let mut acc = 0.0;
    for i in 0..seg.points.len().saturating_sub(1) {
        let a = seg.points[i];
        let b = seg.points[i + 1];
        let slen = a.dist(b);
        if acc + slen >= target || i + 2 == seg.points.len() {
            let t = if slen > 1e-9 {
                ((target - acc) / slen).clamp(0.0, 1.0)
            } else {
                0.5
            };
            let pt = Vec2::new(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t);
            return (pt, seg.point_indices[i] + 1);
        }
        acc += slen;
    }
    (seg.midpoint, seg.start_pt_idx + 1)
}

pub fn get_seam_member_length(piece: &PatternPiece, member: &SeamMember) -> f64 {
    match member.kind {
        SeamMemberKind::Boundary => {
            let sides = get_boundary_sides(piece);
            sides
                .iter()
                .find(|s| s.side_index == member.side_index.unwrap_or(0))
                .map(|s| s.length_cm)
                .unwrap_or(0.0)
        }
        SeamMemberKind::Internal => piece
            .internal_lines
            .iter()
            .find(|l| Some(&l.id) == member.internal_line_id.as_ref())
            .map(|l| {
                let segs = get_internal_line_segments(l);
                let si = member.side_index.unwrap_or(0);
                segs.get(si)
                    .map(|s| s.length_cm)
                    .unwrap_or_else(|| internal_line_length(l))
            })
            .unwrap_or(0.0),
    }
}

#[allow(clippy::too_many_arguments)]
pub fn create_rectangle_piece(
    id: Option<&str>,
    name: &str,
    width: f64,
    height: f64,
    offset_x: f64,
    offset_y: f64,
    chamber_in: Option<i32>,
    chamber_out: Option<i32>,
) -> PatternPiece {
    PatternPiece {
        id: id.map(str::to_string).unwrap_or_else(|| gen_id("piece")),
        name: name.into(),
        offset_x,
        offset_y,
        vertices: vec![
            PatternVertex {
                id: gen_id("v"),
                x: 0.0,
                y: 0.0,
                is_anchor: true,
            },
            PatternVertex {
                id: gen_id("v"),
                x: width,
                y: 0.0,
                is_anchor: true,
            },
            PatternVertex {
                id: gen_id("v"),
                x: width,
                y: height,
                is_anchor: true,
            },
            PatternVertex {
                id: gen_id("v"),
                x: 0.0,
                y: height,
                is_anchor: true,
            },
        ],
        holes: None,
        internal_lines: Vec::new(),
        chamber_in,
        chamber_out,
        parametric: ParametricMeta::Rect { width, height },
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
}

#[allow(clippy::too_many_arguments)]
pub fn create_circle_piece(
    id: Option<&str>,
    name: &str,
    radius: f64,
    segments: usize,
    offset_x: f64,
    offset_y: f64,
    chamber_in: Option<i32>,
    chamber_out: Option<i32>,
) -> PatternPiece {
    let segs = segments.max(12);
    let mut vertices = Vec::with_capacity(segs);
    for i in 0..segs {
        let a = (2.0 * std::f64::consts::PI * (i as f64)) / (segs as f64);
        vertices.push(PatternVertex {
            id: gen_id("v"),
            x: (radius * a.cos() * 10000.0).round() / 10000.0,
            y: (radius * a.sin() * 10000.0).round() / 10000.0,
            is_anchor: i == 0,
        });
    }
    PatternPiece {
        id: id.map(str::to_string).unwrap_or_else(|| gen_id("piece")),
        name: name.into(),
        offset_x,
        offset_y,
        vertices,
        holes: None,
        internal_lines: Vec::new(),
        chamber_in,
        chamber_out,
        parametric: ParametricMeta::Circle {
            radius,
            segments: segs,
        },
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
}

#[allow(clippy::too_many_arguments)]
pub fn create_half_disc_piece(
    id: Option<&str>,
    name: &str,
    radius: f64,
    segments: usize,
    offset_x: f64,
    offset_y: f64,
    chamber_in: Option<i32>,
    chamber_out: Option<i32>,
) -> PatternPiece {
    let segs = segments.max(8);
    let mut vertices = Vec::with_capacity(segs + 1);
    vertices.push(PatternVertex {
        id: gen_id("v"),
        x: -radius,
        y: 0.0,
        is_anchor: true,
    });
    vertices.push(PatternVertex {
        id: gen_id("v"),
        x: radius,
        y: 0.0,
        is_anchor: true,
    });
    for i in 1..segs {
        let a = (std::f64::consts::PI * (i as f64)) / (segs as f64);
        vertices.push(PatternVertex {
            id: gen_id("v"),
            x: (radius * a.cos() * 10000.0).round() / 10000.0,
            y: (radius * a.sin() * 10000.0).round() / 10000.0,
            is_anchor: false,
        });
    }
    PatternPiece {
        id: id.map(str::to_string).unwrap_or_else(|| gen_id("piece")),
        name: name.into(),
        offset_x,
        offset_y,
        vertices,
        holes: None,
        internal_lines: Vec::new(),
        chamber_in,
        chamber_out,
        parametric: ParametricMeta::HalfDisc {
            radius,
            segments: segs,
        },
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
}

#[allow(clippy::too_many_arguments)]
pub fn create_lens_piece(
    id: Option<&str>,
    name: &str,
    length: f64,
    width: f64,
    segments: usize,
    offset_x: f64,
    offset_y: f64,
    chamber_in: Option<i32>,
    chamber_out: Option<i32>,
) -> PatternPiece {
    let segs = segments.max(8);
    let half_l = length * 0.5;
    let half_w = width * 0.5;
    let mut vertices = Vec::with_capacity(segs * 2);

    // Bottom arc: (-half_l, 0) -> (+half_l, 0)
    for i in 0..segs {
        let t = (i as f64) / (segs as f64);
        let x = -half_l + length * t;
        let y = -half_w * (std::f64::consts::PI * t).sin();
        vertices.push(PatternVertex {
            id: gen_id("v"),
            x: (x * 10000.0).round() / 10000.0,
            y: (y * 10000.0).round() / 10000.0,
            is_anchor: i == 0,
        });
    }
    // Top arc: (+half_l, 0) -> (-half_l, 0)
    for i in 0..segs {
        let t = (i as f64) / (segs as f64);
        let x = half_l - length * t;
        let y = half_w * (std::f64::consts::PI * t).sin();
        vertices.push(PatternVertex {
            id: gen_id("v"),
            x: (x * 10000.0).round() / 10000.0,
            y: (y * 10000.0).round() / 10000.0,
            is_anchor: i == 0,
        });
    }
    PatternPiece {
        id: id.map(str::to_string).unwrap_or_else(|| gen_id("piece")),
        name: name.into(),
        offset_x,
        offset_y,
        vertices,
        holes: None,
        internal_lines: Vec::new(),
        chamber_in,
        chamber_out,
        parametric: ParametricMeta::Lens {
            length,
            width,
            segments: segs,
        },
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
}

/// Create a spherical balloon gore panel (diameter `diameter_cm`, split into `num_gores` panels)
/// with 2 anchor poles (south & north) so the left and right curved edges are each one sewable side.
#[allow(clippy::too_many_arguments)]
pub fn create_gore_piece(
    id: Option<&str>,
    name: &str,
    diameter_cm: f64,
    num_gores: usize,
    segments: usize,
    offset_x: f64,
    offset_y: f64,
    chamber_in: Option<i32>,
    chamber_out: Option<i32>,
) -> PatternPiece {
    let n_gores = num_gores.max(3) as f64;
    let segs = segments.max(6);
    let half_w = std::f64::consts::PI * diameter_cm / (2.0 * n_gores);
    let mut vertices = Vec::with_capacity(segs * 2);

    // Right arc: south pole (-PI/2) -> north pole (+PI/2)
    for i in 0..=segs {
        let lat = -std::f64::consts::FRAC_PI_2 + std::f64::consts::PI * (i as f64) / (segs as f64);
        let x = if i == 0 || i == segs {
            0.0
        } else {
            half_w * lat.cos()
        };
        let y = lat * diameter_cm * 0.5;
        vertices.push(PatternVertex {
            id: gen_id("v"),
            x: (x * 10000.0).round() / 10000.0,
            y: (y * 10000.0).round() / 10000.0,
            is_anchor: i == 0 || i == segs,
        });
    }
    // Left arc: north pole -> south pole (excluding both poles)
    for i in (1..segs).rev() {
        let lat = -std::f64::consts::FRAC_PI_2 + std::f64::consts::PI * (i as f64) / (segs as f64);
        let x = -half_w * lat.cos();
        let y = lat * diameter_cm * 0.5;
        vertices.push(PatternVertex {
            id: gen_id("v"),
            x: (x * 10000.0).round() / 10000.0,
            y: (y * 10000.0).round() / 10000.0,
            is_anchor: false,
        });
    }

    PatternPiece {
        id: id.map(str::to_string).unwrap_or_else(|| gen_id("piece")),
        name: name.into(),
        offset_x,
        offset_y,
        vertices,
        holes: None,
        internal_lines: Vec::new(),
        chamber_in,
        chamber_out,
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
}

pub fn mirror_point_across_axis(pt: Vec2, cfg: SelfSymmetryConfig) -> Vec2 {
    match cfg.axis {
        SelfSymmetryAxis::X => Vec2::new(2.0 * cfg.coord - pt.x, pt.y),
        SelfSymmetryAxis::Y => Vec2::new(pt.x, 2.0 * cfg.coord - pt.y),
        SelfSymmetryAxis::XY => Vec2::new(
            2.0 * cfg.x_coord().unwrap_or(cfg.coord) - pt.x,
            2.0 * cfg.y_coord().unwrap_or(cfg.coord) - pt.y,
        ),
    }
}

/// Returns all distinct symmetry-transformed counterparts of `pt` under `cfg`
/// (up to 1 for X or Y, up to 3 for XY), excluding `pt` itself and duplicates within `min_dist`.
pub fn self_symmetry_mirror_points(pt: Vec2, cfg: SelfSymmetryConfig, min_dist: f64) -> Vec<Vec2> {
    let mut raw = Vec::with_capacity(3);
    if let Some(cx) = cfg.x_coord() {
        raw.push(Vec2::new(2.0 * cx - pt.x, pt.y));
    }
    if let Some(cy) = cfg.y_coord() {
        raw.push(Vec2::new(pt.x, 2.0 * cy - pt.y));
    }
    if let (Some(cx), Some(cy)) = (cfg.x_coord(), cfg.y_coord()) {
        raw.push(Vec2::new(2.0 * cx - pt.x, 2.0 * cy - pt.y));
    }
    let mut out = Vec::with_capacity(3);
    for cand in raw {
        if cand.dist(pt) <= min_dist {
            continue;
        }
        if out
            .iter()
            .any(|existing: &Vec2| existing.dist(cand) <= min_dist)
        {
            continue;
        }
        out.push(cand);
    }
    out
}

/// For vertex `idx` in `verts` under `cfg`, returns `(on_x, on_y, partners)` where
/// each partner is `(partner_idx, flip_x, flip_y)`.
pub fn find_self_symmetry_partners(
    verts: &[PatternVertex],
    idx: usize,
    cfg: SelfSymmetryConfig,
    tol: f64,
) -> (bool, bool, Vec<(usize, bool, bool)>) {
    let Some(v) = verts.get(idx) else {
        return (false, false, Vec::new());
    };
    let cx = cfg.x_coord();
    let cy = cfg.y_coord();
    let on_x = cx.is_some_and(|x| (v.x - x).abs() < 0.15);
    let on_y = cy.is_some_and(|y| (v.y - y).abs() < 0.15);

    let mut transforms: Vec<(bool, bool, Vec2)> = Vec::with_capacity(3);
    if let Some(x) = cx
        && !on_x
    {
        transforms.push((true, false, Vec2::new(2.0 * x - v.x, v.y)));
    }
    if let Some(y) = cy
        && !on_y
    {
        transforms.push((false, true, Vec2::new(v.x, 2.0 * y - v.y)));
    }
    if let (Some(x), Some(y)) = (cx, cy)
        && !on_x
        && !on_y
    {
        transforms.push((true, true, Vec2::new(2.0 * x - v.x, 2.0 * y - v.y)));
    }

    if transforms.is_empty() {
        return (on_x, on_y, Vec::new());
    }

    let mut candidates: Vec<(f64, usize, usize)> = Vec::new();
    for (ti, &(_, _, target)) in transforms.iter().enumerate() {
        for (i, cand) in verts.iter().enumerate() {
            if i == idx {
                continue;
            }
            let d = Vec2::new(cand.x, cand.y).dist(target);
            if d < tol {
                candidates.push((d, ti, i));
            }
        }
    }
    candidates.sort_by(|a, b| a.0.total_cmp(&b.0));

    let mut used_t = [false; 3];
    let mut used_v = HashSet::new();
    let mut matched = Vec::new();
    for (_, ti, vi) in candidates {
        if used_t[ti] || used_v.contains(&vi) {
            continue;
        }
        used_t[ti] = true;
        used_v.insert(vi);
        let (fx, fy, _) = transforms[ti];
        matched.push((vi, fx, fy));
    }

    (on_x, on_y, matched)
}

pub fn find_mirrored_vertex_idx(
    verts: &[PatternVertex],
    idx: usize,
    cfg: SelfSymmetryConfig,
    tol: f64,
) -> Option<usize> {
    let v = verts.get(idx)?;
    let target = mirror_point_across_axis(Vec2::new(v.x, v.y), cfg);
    let mut best_i = None;
    let mut best_d = tol;
    for (i, cand) in verts.iter().enumerate() {
        if i == idx {
            continue;
        }
        let d = Vec2::new(cand.x, cand.y).dist(target);
        if d < best_d {
            best_d = d;
            best_i = Some(i);
        }
    }
    best_i
}

fn move_loop_vertex_with_self_symmetry(
    verts: &mut [PatternVertex],
    vertex_idx: usize,
    new_x: f64,
    new_y: f64,
    sym: Option<SelfSymmetryConfig>,
) {
    if vertex_idx >= verts.len() {
        return;
    }
    if let Some(sym) = sym {
        let (on_x, on_y, partners) = find_self_symmetry_partners(verts, vertex_idx, sym, 1.5);
        let fx = if on_x {
            sym.x_coord().unwrap_or(new_x)
        } else {
            new_x
        };
        let fy = if on_y {
            sym.y_coord().unwrap_or(new_y)
        } else {
            new_y
        };
        verts[vertex_idx].x = fx;
        verts[vertex_idx].y = fy;
        for (pi, flip_x, flip_y) in partners {
            let mx = if flip_x {
                2.0 * sym.x_coord().unwrap_or(0.0) - fx
            } else {
                fx
            };
            let my = if flip_y {
                2.0 * sym.y_coord().unwrap_or(0.0) - fy
            } else {
                fy
            };
            verts[pi].x = mx;
            verts[pi].y = my;
        }
    } else {
        verts[vertex_idx].x = new_x;
        verts[vertex_idx].y = new_y;
    }
}

pub fn move_vertex_with_self_symmetry(
    piece: &PatternPiece,
    vertex_idx: usize,
    new_x: f64,
    new_y: f64,
) -> PatternPiece {
    let mut next = piece.clone();
    if vertex_idx >= next.vertices.len() {
        return next;
    }
    let sym = next.self_symmetry;
    move_loop_vertex_with_self_symmetry(&mut next.vertices, vertex_idx, new_x, new_y, sym);
    next.parametric = ParametricMeta::Polygon;
    next
}

pub fn point_along_side(side: &BoundarySide, frac: f64) -> (Vec2, usize) {
    let f = frac.clamp(0.05, 0.95);
    let target = side.length_cm * f;
    let mut acc = 0.0;
    for i in 0..side.points.len().saturating_sub(1) {
        let a = side.points[i];
        let b = side.points[i + 1];
        let seg = a.dist(b);
        if acc + seg >= target || i + 2 == side.points.len() {
            let t = if seg > 1e-9 {
                ((target - acc) / seg).clamp(0.0, 1.0)
            } else {
                0.5
            };
            let pt = Vec2::new(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t);
            return (pt, side.vertex_indices[i] + 1);
        }
        acc += seg;
    }
    (side.midpoint, side.start_vertex_idx + 1)
}

fn remap_seams_after_side_split(
    seams: &[Seam],
    piece_id: &str,
    split_side_idx: usize,
) -> Vec<Seam> {
    seams
        .iter()
        .map(|s| {
            let mut ns = s.clone();
            for m in &mut ns.members {
                if m.piece_id == piece_id
                    && m.kind == SeamMemberKind::Boundary
                    && let Some(si) = m.side_index
                    && si > split_side_idx
                {
                    m.side_index = Some(si + 1);
                }
            }
            ns
        })
        .collect()
}

pub fn split_side_with_remap(
    project: &InflatableProject,
    piece_id: &str,
    side_index: usize,
    frac: f64,
) -> InflatableProject {
    let mut next = project.clone();
    let Some(p_idx) = next.pieces.iter().position(|p| p.id == piece_id) else {
        return next;
    };
    let sides = get_boundary_sides(&next.pieces[p_idx]);
    let Some(side) = sides.iter().find(|s| s.side_index == side_index) else {
        return next;
    };
    let (pt, insert_at) = point_along_side(side, frac);
    if let Some(hid) = &side.hole_id {
        let hid = hid.clone();
        if let Some(holes) = &mut next.pieces[p_idx].holes
            && let Some(hole) = holes.iter_mut().find(|h| h.id == hid)
        {
            let insert_pos = insert_at.min(hole.vertices.len());
            hole.vertices.insert(
                insert_pos,
                PatternVertex {
                    id: gen_id("hv"),
                    x: (pt.x * 100.0).round() / 100.0,
                    y: (pt.y * 100.0).round() / 100.0,
                    is_anchor: true,
                },
            );
            next.seams = remap_seams_after_side_split(&next.seams, piece_id, side_index);
        }
        if let Some(sym) = next.pieces[p_idx].self_symmetry {
            for mp in self_symmetry_mirror_points(pt, sym, 0.3) {
                let already_near = next.pieces[p_idx]
                    .holes
                    .as_ref()
                    .and_then(|hs| hs.iter().find(|h| h.id == hid))
                    .is_some_and(|h| {
                        h.vertices
                            .iter()
                            .any(|v| Vec2::new(v.x, v.y).dist(mp) <= 0.3)
                    });
                if already_near {
                    continue;
                }
                let updated_sides = get_boundary_sides(&next.pieces[p_idx]);
                if let Some((m_side_idx, m_ins, dist)) =
                    find_closest_side_insertion(&updated_sides, mp, Some(&hid))
                    && dist < 0.5
                    && let Some(holes) = &mut next.pieces[p_idx].holes
                    && let Some(hole) = holes.iter_mut().find(|h| h.id == hid)
                {
                    let pos = m_ins.min(hole.vertices.len());
                    hole.vertices.insert(
                        pos,
                        PatternVertex {
                            id: gen_id("hv"),
                            x: (mp.x * 100.0).round() / 100.0,
                            y: (mp.y * 100.0).round() / 100.0,
                            is_anchor: true,
                        },
                    );
                    next.seams = remap_seams_after_side_split(&next.seams, piece_id, m_side_idx);
                }
            }
        }
        return propagate_symmetry(&next, piece_id);
    }
    let insert_pos = insert_at.min(next.pieces[p_idx].vertices.len());
    next.pieces[p_idx].vertices.insert(
        insert_pos,
        PatternVertex {
            id: gen_id("v"),
            x: (pt.x * 100.0).round() / 100.0,
            y: (pt.y * 100.0).round() / 100.0,
            is_anchor: true,
        },
    );
    next.pieces[p_idx].parametric = ParametricMeta::Polygon;
    next.seams = remap_seams_after_side_split(&next.seams, piece_id, side_index);

    // Mirror split if self-symmetry is enabled (X, Y, or both XY)
    if let Some(sym) = next.pieces[p_idx].self_symmetry {
        for mp in self_symmetry_mirror_points(pt, sym, 0.3) {
            if next.pieces[p_idx]
                .vertices
                .iter()
                .any(|v| Vec2::new(v.x, v.y).dist(mp) <= 0.3)
            {
                continue;
            }
            let updated_sides = get_boundary_sides(&next.pieces[p_idx]);
            if let Some((m_side_idx, m_ins, _)) =
                find_closest_side_insertion(&updated_sides, mp, None)
            {
                let pos = m_ins.min(next.pieces[p_idx].vertices.len());
                next.pieces[p_idx].vertices.insert(
                    pos,
                    PatternVertex {
                        id: gen_id("v"),
                        x: (mp.x * 100.0).round() / 100.0,
                        y: (mp.y * 100.0).round() / 100.0,
                        is_anchor: true,
                    },
                );
                next.seams = remap_seams_after_side_split(&next.seams, piece_id, m_side_idx);
            }
        }
    }
    propagate_symmetry(&next, piece_id)
}

pub fn add_curve_point_on_side(
    project: &InflatableProject,
    piece_id: &str,
    side_index: usize,
    frac: f64,
) -> InflatableProject {
    let mut next = project.clone();
    let Some(p_idx) = next.pieces.iter().position(|p| p.id == piece_id) else {
        return next;
    };
    let sides = get_boundary_sides(&next.pieces[p_idx]);
    let Some(side) = sides.iter().find(|s| s.side_index == side_index) else {
        return next;
    };
    let (pt, insert_at) = point_along_side(side, frac);
    if let Some(hid) = &side.hole_id {
        let hid = hid.clone();
        if let Some(holes) = &mut next.pieces[p_idx].holes
            && let Some(hole) = holes.iter_mut().find(|h| h.id == hid)
        {
            let insert_pos = insert_at.min(hole.vertices.len());
            hole.vertices.insert(
                insert_pos,
                PatternVertex {
                    id: gen_id("hv"),
                    x: (pt.x * 100.0).round() / 100.0,
                    y: (pt.y * 100.0).round() / 100.0,
                    is_anchor: false,
                },
            );
        }
        if let Some(sym) = next.pieces[p_idx].self_symmetry {
            for mp in self_symmetry_mirror_points(pt, sym, 0.3) {
                let already_near = next.pieces[p_idx]
                    .holes
                    .as_ref()
                    .and_then(|hs| hs.iter().find(|h| h.id == hid))
                    .is_some_and(|h| {
                        h.vertices
                            .iter()
                            .any(|v| Vec2::new(v.x, v.y).dist(mp) <= 0.3)
                    });
                if already_near {
                    continue;
                }
                let updated_sides = get_boundary_sides(&next.pieces[p_idx]);
                if let Some((_, m_ins, dist)) =
                    find_closest_side_insertion(&updated_sides, mp, Some(&hid))
                    && dist < 0.5
                    && let Some(holes) = &mut next.pieces[p_idx].holes
                    && let Some(hole) = holes.iter_mut().find(|h| h.id == hid)
                {
                    let pos = m_ins.min(hole.vertices.len());
                    hole.vertices.insert(
                        pos,
                        PatternVertex {
                            id: gen_id("hv"),
                            x: (mp.x * 100.0).round() / 100.0,
                            y: (mp.y * 100.0).round() / 100.0,
                            is_anchor: false,
                        },
                    );
                }
            }
        }
        let orig_piece = project.pieces[p_idx].clone();
        propagate_seam_symmetry_for_piece(&mut next, piece_id, Some(&orig_piece));
        return propagate_symmetry(&next, piece_id);
    }
    let insert_pos = insert_at.min(next.pieces[p_idx].vertices.len());
    next.pieces[p_idx].vertices.insert(
        insert_pos,
        PatternVertex {
            id: gen_id("v"),
            x: (pt.x * 100.0).round() / 100.0,
            y: (pt.y * 100.0).round() / 100.0,
            is_anchor: false,
        },
    );
    next.pieces[p_idx].parametric = ParametricMeta::Polygon;

    if let Some(sym) = next.pieces[p_idx].self_symmetry {
        for mp in self_symmetry_mirror_points(pt, sym, 0.3) {
            if next.pieces[p_idx]
                .vertices
                .iter()
                .any(|v| Vec2::new(v.x, v.y).dist(mp) <= 0.3)
            {
                continue;
            }
            let updated_sides = get_boundary_sides(&next.pieces[p_idx]);
            if let Some((_, m_ins, _)) = find_closest_side_insertion(&updated_sides, mp, None) {
                let pos = m_ins.min(next.pieces[p_idx].vertices.len());
                next.pieces[p_idx].vertices.insert(
                    pos,
                    PatternVertex {
                        id: gen_id("v"),
                        x: (mp.x * 100.0).round() / 100.0,
                        y: (mp.y * 100.0).round() / 100.0,
                        is_anchor: false,
                    },
                );
            }
        }
    }
    let orig_piece = project.pieces[p_idx].clone();
    propagate_seam_symmetry_for_piece(&mut next, piece_id, Some(&orig_piece));
    propagate_symmetry(&next, piece_id)
}

fn find_closest_side_insertion(
    sides: &[BoundarySide],
    target: Vec2,
    hole_id: Option<&str>,
) -> Option<(usize, usize, f64)> {
    let mut best: Option<(usize, usize, f64)> = None;
    for s in sides {
        if s.hole_id.as_deref() != hole_id || s.length_cm < 1e-6 {
            continue;
        }
        for i in 0..s.points.len().saturating_sub(1) {
            let a = s.points[i];
            let b = s.points[i + 1];
            let dx = b.x - a.x;
            let dy = b.y - a.y;
            let len_sq = dx * dx + dy * dy;
            let t = if len_sq > 1e-12 {
                (((target.x - a.x) * dx + (target.y - a.y) * dy) / len_sq).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let proj = Vec2::new(a.x + dx * t, a.y + dy * t);
            let d = proj.dist(target);
            if best.is_none_or(|(_, _, bd)| d < bd) {
                best = Some((s.side_index, s.vertex_indices[i] + 1, d));
            }
        }
    }
    best
}

pub fn find_closest_outer_side_point(sides: &[BoundarySide], target: Vec2) -> Option<(usize, f64)> {
    let mut best_side = None;
    let mut best_frac = 0.5;
    let mut best_dist = f64::INFINITY;
    for s in sides {
        if s.hole_id.is_some() || s.length_cm < 1e-6 {
            continue;
        }
        let mut acc = 0.0;
        for i in 0..s.points.len().saturating_sub(1) {
            let a = s.points[i];
            let b = s.points[i + 1];
            let dx = b.x - a.x;
            let dy = b.y - a.y;
            let len_sq = dx * dx + dy * dy;
            let t = if len_sq > 1e-12 {
                (((target.x - a.x) * dx + (target.y - a.y) * dy) / len_sq).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let proj = Vec2::new(a.x + dx * t, a.y + dy * t);
            let d = proj.dist(target);
            if d < best_dist {
                best_dist = d;
                best_side = Some(s.side_index);
                best_frac = (acc + len_sq.sqrt() * t) / s.length_cm;
            }
            acc += len_sq.sqrt();
        }
    }
    best_side.map(|si| (si, best_frac))
}

pub fn remove_vertex_with_remap(
    project: &InflatableProject,
    piece_id: &str,
    vertex_idx: usize,
) -> InflatableProject {
    let mut next = project.clone();
    let Some(p_idx) = next.pieces.iter().position(|p| p.id == piece_id) else {
        return next;
    };
    if next.pieces[p_idx].vertices.len() <= 3 || vertex_idx >= next.pieces[p_idx].vertices.len() {
        return next;
    }
    let was_anchor = next.pieces[p_idx].vertices[vertex_idx].is_anchor;
    let anchor_count = next.pieces[p_idx]
        .vertices
        .iter()
        .filter(|v| v.is_anchor)
        .count();
    if was_anchor && anchor_count <= 1 {
        return next;
    }

    let mut to_remove = vec![vertex_idx];
    if let Some(sym) = next.pieces[p_idx].self_symmetry {
        let (_, _, partners) =
            find_self_symmetry_partners(&next.pieces[p_idx].vertices, vertex_idx, sym, 1.5);
        let mut candidate = to_remove.clone();
        for (pi, _, _) in partners {
            candidate.push(pi);
        }
        candidate.sort_unstable();
        candidate.dedup();
        let removed_anchors = candidate
            .iter()
            .filter(|&&i| next.pieces[p_idx].vertices[i].is_anchor)
            .count();
        if next.pieces[p_idx].vertices.len() >= candidate.len() + 3
            && anchor_count > removed_anchors
        {
            to_remove = candidate;
        }
    }
    to_remove.sort_unstable();
    to_remove.dedup();
    for &idx in to_remove.iter().rev() {
        let rm_anchor = next.pieces[p_idx].vertices[idx].is_anchor;
        let anchor_ord = next.pieces[p_idx].vertices[..idx]
            .iter()
            .filter(|v| v.is_anchor)
            .count();
        next.pieces[p_idx].vertices.remove(idx);
        if rm_anchor {
            for s in &mut next.seams {
                for m in &mut s.members {
                    if m.piece_id == piece_id
                        && m.kind == SeamMemberKind::Boundary
                        && let Some(si) = m.side_index
                        && si > anchor_ord
                    {
                        m.side_index = Some(si - 1);
                    }
                }
            }
        }
    }
    next.pieces[p_idx].parametric = ParametricMeta::Polygon;
    let orig_piece = project.pieces[p_idx].clone();
    propagate_seam_symmetry_for_piece(&mut next, piece_id, Some(&orig_piece));
    propagate_symmetry(&next, piece_id)
}

pub fn scale_init3d(hint: &Option<Init3DHint>, factor: f64) -> Option<Init3DHint> {
    hint.as_ref().map(|h| match h {
        Init3DHint::Cylinder {
            radius_cm,
            origin_cm,
            angle_offset_rad,
            y_sign,
            normal_outward,
        } => Init3DHint::Cylinder {
            radius_cm: radius_cm * factor,
            origin_cm: [
                origin_cm[0] * factor,
                origin_cm[1] * factor,
                origin_cm[2] * factor,
            ],
            angle_offset_rad: *angle_offset_rad,
            y_sign: *y_sign,
            normal_outward: *normal_outward,
        },
        Init3DHint::CylinderX {
            radius_cm,
            origin_cm,
            angle_offset_rad,
            x_sign,
            normal_outward,
            wrap_y,
        } => Init3DHint::CylinderX {
            radius_cm: radius_cm * factor,
            origin_cm: [
                origin_cm[0] * factor,
                origin_cm[1] * factor,
                origin_cm[2] * factor,
            ],
            angle_offset_rad: *angle_offset_rad,
            x_sign: *x_sign,
            normal_outward: *normal_outward,
            wrap_y: *wrap_y,
        },
        Init3DHint::Plane {
            origin_cm,
            axis_x,
            axis_y,
            flip_normal,
        } => Init3DHint::Plane {
            origin_cm: [
                origin_cm[0] * factor,
                origin_cm[1] * factor,
                origin_cm[2] * factor,
            ],
            axis_x: *axis_x,
            axis_y: *axis_y,
            flip_normal: *flip_normal,
        },
        Init3DHint::LensCurved {
            origin_cm,
            radius_cm,
            center_angle_rad,
            angular_span_rad,
            radial_offset_cm,
            axis_x,
            rot_euler_deg,
        } => Init3DHint::LensCurved {
            origin_cm: [
                origin_cm[0] * factor,
                origin_cm[1] * factor,
                origin_cm[2] * factor,
            ],
            radius_cm: radius_cm * factor,
            center_angle_rad: *center_angle_rad,
            angular_span_rad: *angular_span_rad,
            radial_offset_cm: radial_offset_cm * factor,
            axis_x: *axis_x,
            rot_euler_deg: *rot_euler_deg,
        },
    })
}

/// Returns a hint that places local 2D point `q + (sx, sy)` where `hint` placed `q`.
pub fn shift_init3d_local(hint: &Option<Init3DHint>, sx: f64, sy: f64) -> Option<Init3DHint> {
    let mut h = hint.clone()?;
    match &mut h {
        Init3DHint::Cylinder {
            radius_cm,
            origin_cm,
            angle_offset_rad,
            y_sign,
            ..
        } => {
            *angle_offset_rad -= sx / radius_cm.max(0.05);
            origin_cm[1] -= *y_sign as f64 * sy;
        }
        Init3DHint::CylinderX {
            radius_cm,
            origin_cm,
            angle_offset_rad,
            x_sign,
            wrap_y,
            ..
        } => {
            let r = radius_cm.max(0.05);
            if *wrap_y {
                *angle_offset_rad -= sy / r;
                origin_cm[0] -= *x_sign as f64 * sx;
            } else {
                *angle_offset_rad -= sx / r;
                origin_cm[0] -= *x_sign as f64 * sy;
            }
        }
        Init3DHint::Plane {
            origin_cm,
            axis_x,
            axis_y,
            ..
        } => {
            for k in 0..3 {
                origin_cm[k] -= sx * axis_x[k] + sy * axis_y[k];
            }
        }
        Init3DHint::LensCurved { .. } => {}
    }
    Some(h)
}

pub fn scale_piece_xy(piece: &PatternPiece, factor_x: f64, factor_y: f64) -> PatternPiece {
    let fx = factor_x.clamp(0.05, 20.0);
    let fy = factor_y.clamp(0.05, 20.0);
    let is_uniform = (fx - fy).abs() < 1e-6;
    let mut next = piece.clone();
    let c = get_piece_centroid(piece);
    for v in &mut next.vertices {
        v.x = c.x + (v.x - c.x) * fx;
        v.y = c.y + (v.y - c.y) * fy;
    }
    if let Some(holes) = &mut next.holes {
        for h in holes {
            for v in &mut h.vertices {
                v.x = c.x + (v.x - c.x) * fx;
                v.y = c.y + (v.y - c.y) * fy;
            }
        }
    }
    for l in &mut next.internal_lines {
        for pt in &mut l.points {
            pt.x = c.x + (pt.x - c.x) * fx;
            pt.y = c.y + (pt.y - c.y) * fy;
        }
    }
    if let Some(sym) = &mut next.self_symmetry {
        match sym.axis {
            SelfSymmetryAxis::X => sym.coord = c.x + (sym.coord - c.x) * fx,
            SelfSymmetryAxis::Y => sym.coord = c.y + (sym.coord - c.y) * fy,
            SelfSymmetryAxis::XY => {
                sym.coord = c.x + (sym.coord - c.x) * fx;
                let cy = sym.coord_y.unwrap_or(c.y);
                sym.coord_y = Some(c.y + (cy - c.y) * fy);
            }
        }
    }
    if is_uniform {
        // 2D scales about the centroid but `scale_init3d` scales about the local origin.
        let scaled = scale_init3d(&next.init3d, fx);
        next.init3d = shift_init3d_local(&scaled, c.x * (1.0 - fx), c.y * (1.0 - fy));
        match &mut next.parametric {
            ParametricMeta::Circle { radius, .. } => *radius *= fx,
            ParametricMeta::HalfDisc { radius, .. } => *radius *= fx,
            ParametricMeta::Rect { width, height } => {
                *width *= fx;
                *height *= fy;
            }
            ParametricMeta::Lens { length, width, .. } => {
                *length *= fx;
                *width *= fy;
            }
            ParametricMeta::Polygon => {}
        }
    } else {
        next.parametric = ParametricMeta::Polygon;
    }
    next
}

pub fn scale_piece_uniform(piece: &PatternPiece, factor: f64) -> PatternPiece {
    scale_piece_xy(piece, factor, factor)
}

pub fn rotate_piece(piece: &PatternPiece, delta_deg: f64) -> PatternPiece {
    let rad = delta_deg.to_radians();
    let cos = rad.cos();
    let sin = rad.sin();
    let c = get_piece_centroid(piece);
    let rot = |x: f64, y: f64| -> (f64, f64) {
        let dx = x - c.x;
        let dy = y - c.y;
        (c.x + dx * cos - dy * sin, c.y + dx * sin + dy * cos)
    };
    let mut next = piece.clone();
    for v in &mut next.vertices {
        let (nx, ny) = rot(v.x, v.y);
        v.x = nx;
        v.y = ny;
    }
    if let Some(holes) = &mut next.holes {
        for h in holes {
            for v in &mut h.vertices {
                let (nx, ny) = rot(v.x, v.y);
                v.x = nx;
                v.y = ny;
            }
        }
    }
    for l in &mut next.internal_lines {
        for pt in &mut l.points {
            let (nx, ny) = rot(pt.x, pt.y);
            pt.x = nx;
            pt.y = ny;
        }
    }
    let new_grain = (piece.grain_angle_deg.unwrap_or(0.0) + delta_deg).rem_euclid(180.0);
    let norm_grain = if new_grain >= 90.0 {
        new_grain - 180.0
    } else {
        new_grain
    };
    next.grain_angle_deg = if norm_grain.abs() < 1e-6 && piece.grain_angle_deg.is_none() {
        None
    } else {
        Some(norm_grain)
    };
    next.parametric = ParametricMeta::Polygon;
    next
}

pub fn apply_symmetry_transform(
    source: &PatternPiece,
    target: &PatternPiece,
    mode: SymmetryMode,
) -> PatternPiece {
    let mut next = target.clone();
    let src_b = get_piece_bounds(source);
    let tgt_b = get_piece_bounds(target);
    let scale_ratio = if tgt_b.width > 1e-4 {
        src_b.width / tgt_b.width
    } else {
        1.0
    };
    match mode {
        SymmetryMode::Equal => {
            next.vertices = source.vertices.clone();
            next.holes = source.holes.clone();
            next.internal_lines = source.internal_lines.clone();
            next.parametric = source.parametric.clone();
        }
        SymmetryMode::MirrorX => {
            let cx = (src_b.min_x + src_b.max_x) * 0.5;
            next.vertices = source
                .vertices
                .iter()
                .rev()
                .map(|v| PatternVertex {
                    id: v.id.clone(),
                    x: 2.0 * cx - v.x,
                    y: v.y,
                    is_anchor: v.is_anchor,
                })
                .collect();
            next.holes = source.holes.as_ref().map(|hs| {
                hs.iter()
                    .map(|h| PatternHole {
                        id: h.id.clone(),
                        name: h.name.clone(),
                        vertices: h
                            .vertices
                            .iter()
                            .rev()
                            .map(|v| PatternVertex {
                                id: v.id.clone(),
                                x: 2.0 * cx - v.x,
                                y: v.y,
                                is_anchor: v.is_anchor,
                            })
                            .collect(),
                        symmetry_link: h.symmetry_link.as_ref().map(|l| SymmetryLink {
                            target_piece_id: l.target_piece_id.clone(),
                            mode: l.mode.compose(SymmetryMode::MirrorX),
                        }),
                    })
                    .collect()
            });
            next.internal_lines = source
                .internal_lines
                .iter()
                .map(|l| InternalSewLine {
                    id: l.id.clone(),
                    name: l.name.clone(),
                    points: l
                        .points
                        .iter()
                        .map(|p| Vec2::new(2.0 * cx - p.x, p.y))
                        .collect(),
                    closed: l.closed,
                    point_anchors: l.point_anchors.clone(),
                    is_fold_line: l.is_fold_line,
                })
                .collect();
            next.parametric = ParametricMeta::Polygon;
        }
        SymmetryMode::MirrorY => {
            let cy = (src_b.min_y + src_b.max_y) * 0.5;
            next.vertices = source
                .vertices
                .iter()
                .rev()
                .map(|v| PatternVertex {
                    id: v.id.clone(),
                    x: v.x,
                    y: 2.0 * cy - v.y,
                    is_anchor: v.is_anchor,
                })
                .collect();
            next.holes = source.holes.as_ref().map(|hs| {
                hs.iter()
                    .map(|h| PatternHole {
                        id: h.id.clone(),
                        name: h.name.clone(),
                        vertices: h
                            .vertices
                            .iter()
                            .rev()
                            .map(|v| PatternVertex {
                                id: v.id.clone(),
                                x: v.x,
                                y: 2.0 * cy - v.y,
                                is_anchor: v.is_anchor,
                            })
                            .collect(),
                        symmetry_link: h.symmetry_link.as_ref().map(|l| SymmetryLink {
                            target_piece_id: l.target_piece_id.clone(),
                            mode: l.mode.compose(SymmetryMode::MirrorY),
                        }),
                    })
                    .collect()
            });
            next.internal_lines = source
                .internal_lines
                .iter()
                .map(|l| InternalSewLine {
                    id: l.id.clone(),
                    name: l.name.clone(),
                    points: l
                        .points
                        .iter()
                        .map(|p| Vec2::new(p.x, 2.0 * cy - p.y))
                        .collect(),
                    closed: l.closed,
                    point_anchors: l.point_anchors.clone(),
                    is_fold_line: l.is_fold_line,
                })
                .collect();
            next.parametric = ParametricMeta::Polygon;
        }
        SymmetryMode::MirrorXY => {
            let cx = (src_b.min_x + src_b.max_x) * 0.5;
            let cy = (src_b.min_y + src_b.max_y) * 0.5;
            // Reflecting across both X and Y preserves winding order (det = +1)
            next.vertices = source
                .vertices
                .iter()
                .map(|v| PatternVertex {
                    id: v.id.clone(),
                    x: 2.0 * cx - v.x,
                    y: 2.0 * cy - v.y,
                    is_anchor: v.is_anchor,
                })
                .collect();
            next.holes = source.holes.as_ref().map(|hs| {
                hs.iter()
                    .map(|h| PatternHole {
                        id: h.id.clone(),
                        name: h.name.clone(),
                        vertices: h
                            .vertices
                            .iter()
                            .map(|v| PatternVertex {
                                id: v.id.clone(),
                                x: 2.0 * cx - v.x,
                                y: 2.0 * cy - v.y,
                                is_anchor: v.is_anchor,
                            })
                            .collect(),
                        symmetry_link: h.symmetry_link.as_ref().map(|l| SymmetryLink {
                            target_piece_id: l.target_piece_id.clone(),
                            mode: l.mode.compose(SymmetryMode::MirrorXY),
                        }),
                    })
                    .collect()
            });
            next.internal_lines = source
                .internal_lines
                .iter()
                .map(|l| InternalSewLine {
                    id: l.id.clone(),
                    name: l.name.clone(),
                    points: l
                        .points
                        .iter()
                        .map(|p| Vec2::new(2.0 * cx - p.x, 2.0 * cy - p.y))
                        .collect(),
                    closed: l.closed,
                    point_anchors: l.point_anchors.clone(),
                    is_fold_line: l.is_fold_line,
                })
                .collect();
            next.parametric = ParametricMeta::Polygon;
        }
    }
    if (scale_ratio - 1.0).abs() > 1e-4 && next.init3d.is_some() {
        next.init3d = scale_init3d(&next.init3d, scale_ratio);
    }
    next.seam_allowance_cm = source.seam_allowance_cm;
    if matches!(mode, SymmetryMode::Equal | SymmetryMode::MirrorXY) {
        next.side_seam_allowance_cm = source.side_seam_allowance_cm.clone();
        next.grain_angle_deg = source.grain_angle_deg;
    } else {
        // MirrorX / MirrorY reflects the weave axis (cos g, sin g) -> angle -g (mod 180°)
        next.grain_angle_deg = source.grain_angle_deg.map(|g| {
            let ng = (-g).rem_euclid(180.0);
            if ng >= 90.0 { ng - 180.0 } else { ng }
        });
    }
    next
}

pub fn create_symmetry_copy(source: &PatternPiece, mode: SymmetryMode) -> PatternPiece {
    let b = get_piece_bounds(source);
    let mut copy = apply_symmetry_transform(source, source, mode);
    copy.id = gen_id("piece");
    let suffix = match mode {
        SymmetryMode::Equal => "Copy",
        SymmetryMode::MirrorX => "Mirror X",
        SymmetryMode::MirrorY => "Mirror Y",
        SymmetryMode::MirrorXY => "Mirror XY",
    };
    copy.name = format!("{} ({suffix})", source.name);
    copy.offset_x = source.offset_x + b.width + 8.0;
    copy.offset_y = source.offset_y;
    copy.symmetry_link = Some(SymmetryLink {
        target_piece_id: source.id.clone(),
        mode,
    });
    copy.init3d = None;
    copy.is_base = None;
    copy.patch_link = None;
    copy
}

fn loop_bounds_center(verts: &[PatternVertex]) -> Vec2 {
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for v in verts {
        min_x = min_x.min(v.x);
        max_x = max_x.max(v.x);
        min_y = min_y.min(v.y);
        max_y = max_y.max(v.y);
    }
    if !min_x.is_finite() {
        Vec2::new(0.0, 0.0)
    } else {
        Vec2::new((min_x + max_x) * 0.5, (min_y + max_y) * 0.5)
    }
}

fn transform_loop_vertices_centered(
    src_verts: &[PatternVertex],
    dst_center: Vec2,
    mode: SymmetryMode,
    id_prefix: &str,
    existing_verts: &[PatternVertex],
    ensure_positive_area: bool,
) -> Vec<PatternVertex> {
    if src_verts.is_empty() {
        return Vec::new();
    }
    let src_c = loop_bounds_center(src_verts);
    let src_cx = src_c.x;
    let src_cy = src_c.y;

    let mut out: Vec<PatternVertex> = match mode {
        SymmetryMode::Equal | SymmetryMode::MirrorXY => src_verts
            .iter()
            .enumerate()
            .map(|(i, v)| {
                let dx = v.x - src_cx;
                let dy = v.y - src_cy;
                let (rx, ry) = if mode == SymmetryMode::Equal {
                    (dx, dy)
                } else {
                    (-dx, -dy)
                };
                PatternVertex {
                    id: existing_verts
                        .get(i)
                        .map(|ev| ev.id.clone())
                        .unwrap_or_else(|| gen_id(id_prefix)),
                    x: dst_center.x + rx,
                    y: dst_center.y + ry,
                    is_anchor: v.is_anchor,
                }
            })
            .collect(),
        SymmetryMode::MirrorX | SymmetryMode::MirrorY => src_verts
            .iter()
            .rev()
            .enumerate()
            .map(|(i, v)| {
                let dx = v.x - src_cx;
                let dy = v.y - src_cy;
                let (rx, ry) = if mode == SymmetryMode::MirrorX {
                    (-dx, dy)
                } else {
                    (dx, -dy)
                };
                PatternVertex {
                    id: existing_verts
                        .get(i)
                        .map(|ev| ev.id.clone())
                        .unwrap_or_else(|| gen_id(id_prefix)),
                    x: dst_center.x + rx,
                    y: dst_center.y + ry,
                    is_anchor: v.is_anchor,
                }
            })
            .collect(),
    };
    if ensure_positive_area {
        let pts: Vec<Vec2> = out.iter().map(|v| Vec2::new(v.x, v.y)).collect();
        if polygon_signed_area(&pts) < 0.0 {
            out.reverse();
        }
    }
    out
}

fn vertices_match_approx(a: &[PatternVertex], b: &[PatternVertex], tol: f64) -> bool {
    if a.len() != b.len() {
        return false;
    }
    a.iter().zip(b.iter()).all(|(va, vb)| {
        va.is_anchor == vb.is_anchor && (va.x - vb.x).abs() <= tol && (va.y - vb.y).abs() <= tol
    })
}

fn remap_seams_after_loop_side_count_change(
    seams: &mut [Seam],
    piece_id: &str,
    loop_first_side: usize,
    old_side_count: usize,
    new_side_count: usize,
) {
    if old_side_count == new_side_count || old_side_count == 0 {
        return;
    }
    let old_end = loop_first_side + old_side_count;
    let delta = new_side_count as isize - old_side_count as isize;
    for s in seams {
        for m in &mut s.members {
            if m.piece_id == piece_id
                && m.kind == SeamMemberKind::Boundary
                && let Some(si) = m.side_index
            {
                if si >= old_end {
                    m.side_index = Some((si as isize + delta).max(0) as usize);
                } else if si >= loop_first_side && si - loop_first_side >= new_side_count {
                    m.side_index = Some(loop_first_side + new_side_count.saturating_sub(1));
                }
            }
        }
    }
}

pub fn apply_hole_symmetry_from_piece(
    source_piece: &PatternPiece,
    hole: &PatternHole,
    mode: SymmetryMode,
) -> PatternHole {
    let mut next = hole.clone();
    let dst_center = loop_bounds_center(&hole.vertices);
    next.vertices = transform_loop_vertices_centered(
        &source_piece.vertices,
        dst_center,
        mode,
        "hv",
        &hole.vertices,
        true,
    );
    next
}

pub fn apply_piece_symmetry_from_hole(
    source_hole: &PatternHole,
    target_piece: &PatternPiece,
    mode: SymmetryMode,
) -> PatternPiece {
    let mut next = target_piece.clone();
    let src_b = get_hole_bounds(source_hole);
    let tgt_b = get_piece_bounds(target_piece);
    let scale_ratio = if tgt_b.width > 1e-4 {
        src_b.width / tgt_b.width
    } else {
        1.0
    };
    let dst_center = loop_bounds_center(&target_piece.vertices);
    next.vertices = transform_loop_vertices_centered(
        &source_hole.vertices,
        dst_center,
        mode,
        "v",
        &target_piece.vertices,
        false,
    );
    next.parametric = ParametricMeta::Polygon;
    if (scale_ratio - 1.0).abs() > 1e-4 && next.init3d.is_some() {
        next.init3d = scale_init3d(&next.init3d, scale_ratio);
    }
    next
}

pub fn propagate_symmetry(
    project: &InflatableProject,
    changed_piece_id: &str,
) -> InflatableProject {
    let mut next = project.clone();
    let mut visited_pieces: HashSet<String> = HashSet::new();
    let mut visited_holes: HashSet<(String, String)> = HashSet::new();
    let mut queue = VecDeque::new();
    visited_pieces.insert(changed_piece_id.to_string());
    queue.push_back(changed_piece_id.to_string());

    while let Some(src_id) = queue.pop_front() {
        let Some(src_piece) = next.pieces.iter().find(|p| p.id == src_id).cloned() else {
            continue;
        };

        // 1. Propagate piece <-> linked piece copies
        for i in 0..next.pieces.len() {
            let pid = next.pieces[i].id.clone();
            if visited_pieces.contains(&pid) {
                continue;
            }
            let linked_mode = if let Some(link) = &next.pieces[i].symmetry_link {
                if link.target_piece_id == src_id {
                    Some(link.mode)
                } else {
                    None
                }
            } else if let Some(slink) = &src_piece.symmetry_link {
                if slink.target_piece_id == pid {
                    Some(slink.mode)
                } else {
                    None
                }
            } else {
                None
            };
            if let Some(mode) = linked_mode {
                next.pieces[i] = apply_symmetry_transform(&src_piece, &next.pieces[i], mode);
                visited_pieces.insert(pid.clone());
                queue.push_back(pid);
            }
        }

        // 2. Propagate src_piece -> any cutout holes linked to src_id (preserving each hole's centroid)
        for i in 0..next.pieces.len() {
            let pid = next.pieces[i].id.clone();
            let hole_ids_to_sync: Vec<(String, SymmetryMode)> = next.pieces[i]
                .holes
                .as_ref()
                .map(|hs| {
                    hs.iter()
                        .filter_map(|h| {
                            let link = h.symmetry_link.as_ref()?;
                            if link.target_piece_id == src_id
                                && !visited_holes.contains(&(pid.clone(), h.id.clone()))
                            {
                                Some((h.id.clone(), link.mode))
                            } else {
                                None
                            }
                        })
                        .collect()
                })
                .unwrap_or_default();

            if hole_ids_to_sync.is_empty() {
                continue;
            }
            let mut piece_modified = false;
            for (hid, mode) in hole_ids_to_sync {
                let old_sides = get_boundary_sides(&next.pieces[i]);
                let hole_sides: Vec<usize> = old_sides
                    .iter()
                    .filter(|s| s.hole_id.as_deref() == Some(hid.as_str()))
                    .map(|s| s.side_index)
                    .collect();
                let loop_first = hole_sides.first().copied().unwrap_or(0);
                let old_cnt = hole_sides.len();

                let mut new_cnt = old_cnt;
                if let Some(holes) = &mut next.pieces[i].holes
                    && let Some(h) = holes.iter_mut().find(|h| h.id == hid)
                {
                    let updated = apply_hole_symmetry_from_piece(&src_piece, h, mode);
                    if !vertices_match_approx(&h.vertices, &updated.vertices, 1e-6) {
                        *h = updated;
                        new_cnt = h.vertices.iter().filter(|v| v.is_anchor).count().max(1);
                        piece_modified = true;
                    }
                }
                if new_cnt != old_cnt {
                    remap_seams_after_loop_side_count_change(
                        &mut next.seams,
                        &pid,
                        loop_first,
                        old_cnt,
                        new_cnt,
                    );
                }
                visited_holes.insert((pid.clone(), hid));
            }
            if piece_modified && !visited_pieces.contains(&pid) {
                visited_pieces.insert(pid.clone());
                queue.push_back(pid);
            }
        }

        // 3. Propagate modified cutout holes on src_piece -> their linked cutter pieces
        if let Some(src_holes) = &src_piece.holes {
            for hole in src_holes {
                let Some(link) = &hole.symmetry_link else {
                    continue;
                };
                if visited_pieces.contains(&link.target_piece_id)
                    || visited_holes.contains(&(src_id.clone(), hole.id.clone()))
                {
                    continue;
                }
                let Some(t_idx) = next
                    .pieces
                    .iter()
                    .position(|p| p.id == link.target_piece_id)
                else {
                    continue;
                };
                // Only push hole -> piece when the hole's centered shape actually differs
                // (so translating a hole or editing the host piece's outer boundary won't disturb the cutter)
                let expected = apply_hole_symmetry_from_piece(&next.pieces[t_idx], hole, link.mode);
                if vertices_match_approx(&hole.vertices, &expected.vertices, 1e-4) {
                    continue;
                }
                let old_outer_cnt = next.pieces[t_idx]
                    .vertices
                    .iter()
                    .filter(|v| v.is_anchor)
                    .count()
                    .max(1);
                next.pieces[t_idx] =
                    apply_piece_symmetry_from_hole(hole, &next.pieces[t_idx], link.mode);
                let new_outer_cnt = next.pieces[t_idx]
                    .vertices
                    .iter()
                    .filter(|v| v.is_anchor)
                    .count()
                    .max(1);
                if new_outer_cnt != old_outer_cnt {
                    remap_seams_after_loop_side_count_change(
                        &mut next.seams,
                        &link.target_piece_id,
                        0,
                        old_outer_cnt,
                        new_outer_cnt,
                    );
                }
                visited_holes.insert((src_id.clone(), hole.id.clone()));
                visited_pieces.insert(link.target_piece_id.clone());
                queue.push_back(link.target_piece_id.clone());
            }
        }
    }
    let changed_ids: Vec<String> = visited_pieces.into_iter().collect();
    crate::model::patch::sync_linked_patches(&mut next, &changed_ids);
    next
}

pub fn propagate_seam_lengths(
    project: &InflatableProject,
    changed_piece_id: &str,
) -> InflatableProject {
    let mut next = propagate_symmetry(project, changed_piece_id);
    let mut visited = HashSet::new();
    let mut queue = VecDeque::new();
    visited.insert(changed_piece_id.to_string());
    queue.push_back(changed_piece_id.to_string());

    while let Some(src_id) = queue.pop_front() {
        let Some(src_piece) = next.pieces.iter().find(|p| p.id == src_id).cloned() else {
            continue;
        };
        let seams_snapshot = next.seams.clone();
        for seam in &seams_snapshot {
            if !(seam.lock_length || next.global_lock_seam_lengths) {
                continue;
            }
            let Some(src_m) = seam.members.iter().find(|m| m.piece_id == src_id) else {
                continue;
            };
            let target_len = get_seam_member_length(&src_piece, src_m);
            if target_len < 1e-4 {
                continue;
            }
            for m in &seam.members {
                if m.piece_id == src_id || visited.contains(&m.piece_id) {
                    continue;
                }
                if let Some(p_idx) = next.pieces.iter().position(|p| p.id == m.piece_id) {
                    let cur_len = get_seam_member_length(&next.pieces[p_idx], m);
                    if cur_len > 1e-4 && (cur_len - target_len).abs() > 1e-3 {
                        let ratio = target_len / cur_len;
                        next.pieces[p_idx] = scale_piece_uniform(&next.pieces[p_idx], ratio);
                        visited.insert(m.piece_id.clone());
                        queue.push_back(m.piece_id.clone());
                        next = propagate_symmetry(&next, &m.piece_id);
                    }
                }
            }
        }
    }
    next
}

/// Which endpoint(s) of a partner seam edge stay anchored when the seam chord length changes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SeamEndpointAnchor {
    /// Keep the partner edge's midpoint fixed and adjust both ends symmetrically.
    CenterMidpoint,
    /// Keep the partner edge's stitch-start (`q_0`) fixed and move `q_end`.
    AnchorStart,
    /// Keep the partner edge's stitch-end (`q_end`) fixed and move `q_0`.
    AnchorEnd,
}

#[derive(Debug, Clone)]
struct SeamMemberFrame {
    /// Polyline points in stitch-aligned order (reversed when `member.reverse == true`).
    points_aligned: Vec<Vec2>,
    /// Unit tangent along chord from `points_aligned[0]` to `points_aligned[last]`.
    tangent: Vec2,
    /// Unit normal orthogonal to `tangent`, pointing outward from the piece cloth
    /// (invariant to `member.reverse` for boundary/hole sides).
    outward_normal: Vec2,
    chord_len: f64,
    is_full_loop: bool,
}

fn extract_seam_member_frame(piece: &PatternPiece, member: &SeamMember) -> Option<SeamMemberFrame> {
    let (raw_pts, outward_sign, is_full_loop) = match member.kind {
        SeamMemberKind::Boundary => {
            let sides = get_boundary_sides(piece);
            let side = sides
                .into_iter()
                .find(|s| s.side_index == member.side_index.unwrap_or(0))?;
            let loop_area = if let Some(hid) = &side.hole_id {
                piece
                    .holes
                    .as_ref()
                    .and_then(|hs| hs.iter().find(|h| &h.id == hid))
                    .map(|h| {
                        let pts: Vec<Vec2> =
                            h.vertices.iter().map(|v| Vec2::new(v.x, v.y)).collect();
                        polygon_signed_area(&pts)
                    })
                    .unwrap_or(1.0)
            } else {
                let pts: Vec<Vec2> = piece
                    .vertices
                    .iter()
                    .map(|v| Vec2::new(v.x, v.y))
                    .collect();
                polygon_signed_area(&pts)
            };
            // For CCW outer boundary (area >= 0), right-hand of raw edge (dy, -dx) is outward.
            // Flip for CW winding or for hole boundaries (where outward = into the hole).
            let ccw_sign = if loop_area >= 0.0 { 1.0 } else { -1.0 };
            let hole_sign = if side.hole_id.is_some() { -1.0 } else { 1.0 };
            (side.points, ccw_sign * hole_sign, side.is_full_loop)
        }
        SeamMemberKind::Internal => {
            let lid = member.internal_line_id.as_deref()?;
            let iline = piece.internal_lines.iter().find(|l| l.id == lid)?;
            let segs = get_internal_line_segments(iline);
            let sidx = member.side_index.unwrap_or(0);
            let seg = segs.into_iter().find(|s| s.segment_index == sidx)?;
            (seg.points, 1.0, seg.is_full_loop)
        }
    };

    if raw_pts.len() < 2 {
        return None;
    }
    let raw_first = raw_pts[0];
    let raw_last = *raw_pts.last().unwrap();
    let raw_dx = raw_last.x - raw_first.x;
    let raw_dy = raw_last.y - raw_first.y;
    let chord_len = raw_dx.hypot(raw_dy);
    if chord_len < 1e-6 || is_full_loop {
        return Some(SeamMemberFrame {
            points_aligned: if member.reverse {
                raw_pts.into_iter().rev().collect()
            } else {
                raw_pts
            },
            tangent: Vec2::new(1.0, 0.0),
            outward_normal: Vec2::new(0.0, -1.0),
            chord_len,
            is_full_loop,
        });
    }

    let raw_tx = raw_dx / chord_len;
    let raw_ty = raw_dy / chord_len;
    let outward_normal = Vec2::new(raw_ty * outward_sign, -raw_tx * outward_sign);

    let (points_aligned, tangent) = if member.reverse {
        (
            raw_pts.into_iter().rev().collect(),
            Vec2::new(-raw_tx, -raw_ty),
        )
    } else {
        (raw_pts, Vec2::new(raw_tx, raw_ty))
    };

    Some(SeamMemberFrame {
        points_aligned,
        tangent,
        outward_normal,
        chord_len,
        is_full_loop,
    })
}

fn polylines_approx_equal(a: &[Vec2], b: &[Vec2], tol: f64) -> bool {
    a.len() == b.len() && a.iter().zip(b.iter()).all(|(p, q)| p.dist(*q) <= tol)
}

fn splice_loop_side_vertices(
    verts: &mut Vec<PatternVertex>,
    start_idx: usize,
    end_idx: usize,
    raw_pts: &[Vec2],
    id_prefix: &str,
) -> bool {
    let n = verts.len();
    if n < 2 || raw_pts.len() < 2 || start_idx >= n || end_idx >= n || start_idx == end_idx {
        return false;
    }
    verts[start_idx].x = raw_pts[0].x;
    verts[start_idx].y = raw_pts[0].y;
    verts[end_idx].x = raw_pts[raw_pts.len() - 1].x;
    verts[end_idx].y = raw_pts[raw_pts.len() - 1].y;

    // Collect existing interior vertex IDs in loop order so IDs remain stable across drags.
    let mut old_ids: Vec<String> = Vec::new();
    let mut cur = (start_idx + 1) % n;
    let mut guard = 0;
    while cur != end_idx && guard < n {
        old_ids.push(verts[cur].id.clone());
        cur = (cur + 1) % n;
        guard += 1;
    }

    let new_interior: Vec<PatternVertex> = raw_pts[1..raw_pts.len() - 1]
        .iter()
        .enumerate()
        .map(|(k, pt)| PatternVertex {
            id: old_ids
                .get(k)
                .cloned()
                .unwrap_or_else(|| gen_id(id_prefix)),
            x: pt.x,
            y: pt.y,
            is_anchor: false,
        })
        .collect();

    if start_idx < end_idx {
        verts.splice((start_idx + 1)..end_idx, new_interior);
    } else {
        // Wrapping side from last anchor (start_idx) back to first anchor (end_idx).
        // Remove tail (start_idx + 1)..n first, then head 0..end_idx, then append new interior.
        verts.truncate(start_idx + 1);
        if end_idx > 0 {
            verts.drain(0..end_idx);
        }
        verts.extend(new_interior);
    }
    true
}

fn write_seam_member_points(
    piece: &mut PatternPiece,
    member: &SeamMember,
    points_aligned: &[Vec2],
) -> bool {
    if points_aligned.len() < 2 {
        return false;
    }
    let raw_pts: Vec<Vec2> = if member.reverse {
        points_aligned.iter().rev().copied().collect()
    } else {
        points_aligned.to_vec()
    };

    match member.kind {
        SeamMemberKind::Boundary => {
            let sides = get_boundary_sides(piece);
            let Some(side) = sides
                .into_iter()
                .find(|s| s.side_index == member.side_index.unwrap_or(0))
            else {
                return false;
            };
            if side.is_full_loop {
                return false;
            }
            if let Some(hid) = &side.hole_id {
                let Some(holes) = piece.holes.as_mut() else {
                    return false;
                };
                let Some(hole) = holes.iter_mut().find(|h| &h.id == hid) else {
                    return false;
                };
                splice_loop_side_vertices(
                    &mut hole.vertices,
                    side.start_vertex_idx,
                    side.end_vertex_idx,
                    &raw_pts,
                    "hv",
                )
            } else {
                splice_loop_side_vertices(
                    &mut piece.vertices,
                    side.start_vertex_idx,
                    side.end_vertex_idx,
                    &raw_pts,
                    "v",
                )
            }
        }
        SeamMemberKind::Internal => {
            let Some(lid) = member.internal_line_id.as_deref() else {
                return false;
            };
            let Some(iline) = piece.internal_lines.iter_mut().find(|l| l.id == lid) else {
                return false;
            };
            let segs = get_internal_line_segments(iline);
            let sidx = member.side_index.unwrap_or(0);
            let Some(seg) = segs.into_iter().find(|s| s.segment_index == sidx) else {
                return false;
            };
            if seg.is_full_loop || seg.start_pt_idx == seg.end_pt_idx {
                return false;
            }
            let n = iline.points.len();
            if seg.start_pt_idx >= n || seg.end_pt_idx >= n {
                return false;
            }
            let had_anchors = iline.point_anchors.len() == n;
            iline.points[seg.start_pt_idx] = raw_pts[0];
            iline.points[seg.end_pt_idx] = raw_pts[raw_pts.len() - 1];
            let interior_pts: Vec<Vec2> = raw_pts[1..raw_pts.len() - 1].to_vec();
            let interior_count = interior_pts.len();
            if seg.start_pt_idx < seg.end_pt_idx {
                iline
                    .points
                    .splice((seg.start_pt_idx + 1)..seg.end_pt_idx, interior_pts);
                if had_anchors {
                    iline.point_anchors.splice(
                        (seg.start_pt_idx + 1)..seg.end_pt_idx,
                        std::iter::repeat_n(false, interior_count),
                    );
                }
            } else if iline.closed {
                iline.points.truncate(seg.start_pt_idx + 1);
                if seg.end_pt_idx > 0 {
                    iline.points.drain(0..seg.end_pt_idx);
                }
                iline.points.extend(interior_pts);
                if had_anchors {
                    iline.point_anchors.truncate(seg.start_pt_idx + 1);
                    if seg.end_pt_idx > 0 {
                        iline.point_anchors.drain(0..seg.end_pt_idx);
                    }
                    iline
                        .point_anchors
                        .extend(std::iter::repeat_n(false, interior_count));
                }
            } else {
                return false;
            }
            true
        }
    }
}

/// Synchronize all partner members of `project.seams[seam_idx]` to match `source_member_idx`
/// in each member's local chord/outward-normal frame (seam-only vertex symmetry).
/// Returns the IDs of any pieces whose vertices were modified.
pub fn sync_seam_member_shape(
    project: &mut InflatableProject,
    seam_idx: usize,
    source_member_idx: usize,
    endpoint_anchor: SeamEndpointAnchor,
) -> Vec<String> {
    let Some(seam) = project.seams.get(seam_idx).cloned() else {
        return Vec::new();
    };
    let normal_sign = match seam.symmetry {
        SeamSymmetryMode::Off => return Vec::new(),
        SeamSymmetryMode::MirrorOutward => 1.0,
        SeamSymmetryMode::NestedOpposite => -1.0,
    };
    let Some(src_member) = seam.members.get(source_member_idx) else {
        return Vec::new();
    };
    let Some(src_piece) = project.pieces.iter().find(|p| p.id == src_member.piece_id) else {
        return Vec::new();
    };
    let Some(src_frame) = extract_seam_member_frame(src_piece, src_member) else {
        return Vec::new();
    };
    if src_frame.is_full_loop || src_frame.chord_len < 1e-6 || src_frame.points_aligned.len() < 2 {
        return Vec::new();
    }

    let p0 = src_frame.points_aligned[0];
    let ls = src_frame.chord_len;
    let ts = src_frame.tangent;
    let ns = src_frame.outward_normal;

    // Local chord coordinates (u along tangent, v along outward normal) for interior vertices.
    let local_interior: Vec<(f64, f64)> = src_frame.points_aligned
        [1..src_frame.points_aligned.len() - 1]
        .iter()
        .map(|p| {
            let d = Vec2::new(p.x - p0.x, p.y - p0.y);
            let u = d.x * ts.x + d.y * ts.y;
            let v = d.x * ns.x + d.y * ns.y;
            (u, v)
        })
        .collect();

    let mut modified_pieces: Vec<String> = Vec::new();
    for (ti, tgt_member) in seam.members.iter().enumerate() {
        if ti == source_member_idx {
            continue;
        }
        let Some(p_idx) = project.pieces.iter().position(|p| p.id == tgt_member.piece_id) else {
            continue;
        };
        let Some(tgt_frame) = extract_seam_member_frame(&project.pieces[p_idx], tgt_member) else {
            continue;
        };
        if tgt_frame.is_full_loop
            || tgt_frame.chord_len < 1e-6
            || tgt_frame.points_aligned.len() < 2
        {
            continue;
        }

        let q0_old = tgt_frame.points_aligned[0];
        let q1_old = *tgt_frame.points_aligned.last().unwrap();
        let tt = tgt_frame.tangent;
        let nt = tgt_frame.outward_normal;

        let (q0_new, q1_new) = match endpoint_anchor {
            SeamEndpointAnchor::AnchorStart => (
                q0_old,
                Vec2::new(q0_old.x + ls * tt.x, q0_old.y + ls * tt.y),
            ),
            SeamEndpointAnchor::AnchorEnd => (
                Vec2::new(q1_old.x - ls * tt.x, q1_old.y - ls * tt.y),
                q1_old,
            ),
            SeamEndpointAnchor::CenterMidpoint => {
                let mid = Vec2::new((q0_old.x + q1_old.x) * 0.5, (q0_old.y + q1_old.y) * 0.5);
                let half = ls * 0.5;
                (
                    Vec2::new(mid.x - half * tt.x, mid.y - half * tt.y),
                    Vec2::new(mid.x + half * tt.x, mid.y + half * tt.y),
                )
            }
        };

        let mut new_aligned = Vec::with_capacity(local_interior.len() + 2);
        new_aligned.push(q0_new);
        for &(u, v) in &local_interior {
            let vn = v * normal_sign;
            new_aligned.push(Vec2::new(
                q0_new.x + u * tt.x + vn * nt.x,
                q0_new.y + u * tt.y + vn * nt.y,
            ));
        }
        new_aligned.push(q1_new);

        if !polylines_approx_equal(&tgt_frame.points_aligned, &new_aligned, 1e-6)
            && write_seam_member_points(&mut project.pieces[p_idx], tgt_member, &new_aligned)
            && !modified_pieces.iter().any(|id| id == &tgt_member.piece_id)
        {
            modified_pieces.push(tgt_member.piece_id.clone());
        }
    }

    modified_pieces
}

/// Propagate seam-only vertex symmetry for any symmetric seams touched by `changed_piece_id`.
///
/// When `orig_piece` is provided, only seams whose member polyline on `changed_piece_id`
/// actually changed are synced, and single-endpoint drags anchor the partner's stationary end.
/// Also propagates piece-level symmetry links and linked patches for any modified partner pieces.
pub fn propagate_seam_symmetry_for_piece(
    project: &mut InflatableProject,
    changed_piece_id: &str,
    orig_piece: Option<&PatternPiece>,
) -> Vec<String> {
    let mut visited_seams: HashSet<String> = HashSet::new();
    let mut all_modified: Vec<String> = Vec::new();
    let mut queue: VecDeque<(String, Option<PatternPiece>)> = VecDeque::new();
    queue.push_back((changed_piece_id.to_string(), orig_piece.cloned()));

    while let Some((cur_pid, cur_orig)) = queue.pop_front() {
        let Some(cur_piece) = project.pieces.iter().find(|p| p.id == cur_pid).cloned() else {
            continue;
        };

        let seam_count = project.seams.len();
        for si in 0..seam_count {
            let seam = project.seams[si].clone();
            if seam.symmetry.is_off() || visited_seams.contains(&seam.id) {
                continue;
            }
            let member_indices: Vec<usize> = seam
                .members
                .iter()
                .enumerate()
                .filter_map(|(mi, m)| (m.piece_id == cur_pid).then_some(mi))
                .collect();
            if member_indices.is_empty() {
                continue;
            }

            // Pick the source member on `cur_pid` that actually changed (if `cur_orig` is known).
            let mut chosen: Option<(usize, SeamEndpointAnchor)> = None;
            if let Some(orig) = cur_orig.as_ref() {
                for &mi in &member_indices {
                    let m = &seam.members[mi];
                    let Some(old_f) = extract_seam_member_frame(orig, m) else {
                        continue;
                    };
                    let Some(new_f) = extract_seam_member_frame(&cur_piece, m) else {
                        continue;
                    };
                    if !polylines_approx_equal(&old_f.points_aligned, &new_f.points_aligned, 1e-6) {
                        let start_moved =
                            old_f.points_aligned[0].dist(new_f.points_aligned[0]) > 1e-6;
                        let end_moved = old_f
                            .points_aligned
                            .last()
                            .unwrap()
                            .dist(*new_f.points_aligned.last().unwrap())
                            > 1e-6;
                        let anchor = match (start_moved, end_moved) {
                            (false, true) => SeamEndpointAnchor::AnchorStart,
                            (true, false) => SeamEndpointAnchor::AnchorEnd,
                            _ => SeamEndpointAnchor::CenterMidpoint,
                        };
                        chosen = Some((mi, anchor));
                        break;
                    }
                }
            } else {
                chosen = Some((member_indices[0], SeamEndpointAnchor::CenterMidpoint));
            }

            let Some((src_mi, anchor)) = chosen else {
                continue;
            };
            visited_seams.insert(seam.id.clone());

            // Snapshot partner pieces before syncing so downstream chained seams know what changed.
            let pre_partners: HashMap<String, PatternPiece> = seam
                .members
                .iter()
                .enumerate()
                .filter(|&(mi, _)| mi != src_mi)
                .filter_map(|(_, m)| {
                    project
                        .pieces
                        .iter()
                        .find(|p| p.id == m.piece_id)
                        .map(|p| (m.piece_id.clone(), p.clone()))
                })
                .collect();

            let modified = sync_seam_member_shape(project, si, src_mi, anchor);
            for mpid in modified {
                if !all_modified.iter().any(|id| id == &mpid) {
                    all_modified.push(mpid.clone());
                }
                if mpid != cur_pid {
                    let pre = pre_partners.get(&mpid).cloned();
                    queue.push_back((mpid, pre));
                }
            }
        }
    }

    // Propagate piece-level symmetry links & linked patches for every partner piece modified by seam sync.
    for mpid in &all_modified {
        if mpid != changed_piece_id {
            *project = propagate_symmetry(project, mpid);
        }
    }
    all_modified
}

pub fn does_piece_overlap_piece(a: &PatternPiece, b: &PatternPiece) -> bool {
    let ab = get_piece_bounds(a);
    let bb = get_piece_bounds(b);
    let a_min_x = a.offset_x + ab.min_x;
    let a_max_x = a.offset_x + ab.max_x;
    let a_min_y = a.offset_y + ab.min_y;
    let a_max_y = a.offset_y + ab.max_y;
    let b_min_x = b.offset_x + bb.min_x;
    let b_max_x = b.offset_x + bb.max_x;
    let b_min_y = b.offset_y + bb.min_y;
    let b_max_y = b.offset_y + bb.max_y;
    !(a_max_x < b_min_x || b_max_x < a_min_x || a_max_y < b_min_y || b_max_y < a_min_y)
}

pub fn cut_hole_with_piece(
    target: &PatternPiece,
    cutter: &PatternPiece,
) -> Result<(PatternPiece, usize), String> {
    let outer: Vec<Vec2> = target
        .vertices
        .iter()
        .map(|v| Vec2::new(v.x, v.y))
        .collect();
    let dx = cutter.offset_x - target.offset_x;
    let dy = cutter.offset_y - target.offset_y;

    let mut hole_verts: Vec<PatternVertex> = cutter
        .vertices
        .iter()
        .map(|v| PatternVertex {
            id: gen_id("hv"),
            x: v.x + dx,
            y: v.y + dy,
            is_anchor: v.is_anchor,
        })
        .collect();

    let mut inside_cnt = 0;
    for v in &hole_verts {
        if is_point_in_polygon(Vec2::new(v.x, v.y), &outer) {
            inside_cnt += 1;
        }
    }
    if inside_cnt == 0 {
        return Err(
            "Move the cutter shape on top of the target piece before punching a cutout hole."
                .into(),
        );
    }
    if inside_cnt < hole_verts.len() {
        return Err(
            "The entire cutter shape must lie inside the target piece boundary to punch a clean hole."
                .into(),
        );
    }

    let pts: Vec<Vec2> = hole_verts.iter().map(|v| Vec2::new(v.x, v.y)).collect();
    if polygon_signed_area(&pts) < 0.0 {
        hole_verts.reverse();
    }

    let first_hole_side_index = get_boundary_sides(target).len();
    let mut next = target.clone();
    let mut holes = next.holes.unwrap_or_default();
    holes.push(PatternHole {
        id: gen_id("hole"),
        name: format!("{} Cutout", cutter.name),
        vertices: hole_verts,
        symmetry_link: Some(SymmetryLink {
            target_piece_id: cutter.id.clone(),
            mode: SymmetryMode::Equal,
        }),
    });
    next.holes = Some(holes);
    next.parametric = ParametricMeta::Polygon;
    Ok((next, first_hole_side_index))
}

pub fn remove_hole_from_piece(
    project: &InflatableProject,
    piece_id: &str,
    hole_id: &str,
) -> InflatableProject {
    let mut next = project.clone();
    let Some(p_idx) = next.pieces.iter().position(|p| p.id == piece_id) else {
        return next;
    };
    let old_sides = get_boundary_sides(&next.pieces[p_idx]);
    let removed_indices: HashSet<usize> = old_sides
        .iter()
        .filter(|s| s.hole_id.as_deref() == Some(hole_id))
        .map(|s| s.side_index)
        .collect();
    let mut new_holes = next.pieces[p_idx].holes.clone().unwrap_or_default();
    new_holes.retain(|h| h.id != hole_id);
    next.pieces[p_idx].holes = if new_holes.is_empty() {
        None
    } else {
        Some(new_holes)
    };

    let mut side_remap = HashMap::new();
    let mut new_i = 0usize;
    for s in &old_sides {
        if !removed_indices.contains(&s.side_index) {
            side_remap.insert(s.side_index, new_i);
            new_i += 1;
        }
    }
    for seam in &mut next.seams {
        seam.members.retain(|m| {
            !(m.piece_id == piece_id
                && m.kind == SeamMemberKind::Boundary
                && removed_indices.contains(&m.side_index.unwrap_or(0)))
        });
        for m in &mut seam.members {
            if m.piece_id == piece_id
                && m.kind == SeamMemberKind::Boundary
                && let Some(si) = m.side_index
                && let Some(&mapped) = side_remap.get(&si)
            {
                m.side_index = Some(mapped);
            }
        }
    }
    next.seams.retain(|s| s.members.len() >= 2);
    propagate_symmetry(&next, piece_id)
}

pub fn get_piece_perimeter(piece: &PatternPiece) -> f64 {
    let n = piece.vertices.len();
    if n < 2 {
        return 0.0;
    }
    let mut total = 0.0;
    for i in 0..n {
        let a = &piece.vertices[i];
        let b = &piece.vertices[(i + 1) % n];
        total += (b.x - a.x).hypot(b.y - a.y);
    }
    total
}

pub fn resize_piece_to_dimensions(
    piece: &PatternPiece,
    target_w: f64,
    target_h: f64,
) -> PatternPiece {
    let b = get_piece_bounds(piece);
    let fx = if b.width > 1e-5 {
        (target_w.max(0.5) / b.width).clamp(0.05, 20.0)
    } else {
        1.0
    };
    let fy = if b.height > 1e-5 {
        (target_h.max(0.5) / b.height).clamp(0.05, 20.0)
    } else {
        1.0
    };
    let mut scaled = scale_piece_xy(piece, fx, fy);
    match (&piece.parametric, &mut scaled.parametric) {
        (ParametricMeta::Rect { .. }, _) => {
            let nb = get_piece_bounds(&scaled);
            scaled.parametric = ParametricMeta::Rect {
                width: nb.width,
                height: nb.height,
            };
        }
        (ParametricMeta::Lens { segments, .. }, _) => {
            let nb = get_piece_bounds(&scaled);
            scaled.parametric = ParametricMeta::Lens {
                length: nb.width,
                width: nb.height,
                segments: *segments,
            };
        }
        _ => {}
    }
    scaled
}

pub fn resize_piece_to_match_length(
    piece: &PatternPiece,
    side_index: Option<usize>,
    target_length_cm: f64,
) -> PatternPiece {
    if target_length_cm <= 1e-4 {
        return piece.clone();
    }
    let cur_len = match side_index {
        None => get_piece_perimeter(piece),
        Some(si) => get_boundary_sides(piece)
            .into_iter()
            .find(|s| s.side_index == si)
            .map(|s| s.length_cm)
            .unwrap_or(0.0),
    };
    if cur_len <= 1e-4 {
        return piece.clone();
    }
    let ratio = (target_length_cm / cur_len).clamp(0.05, 20.0);
    scale_piece_uniform(piece, ratio)
}

pub fn add_internal_sew_line_ex(
    piece: &mut PatternPiece,
    name: String,
    points: Vec<Vec2>,
    closed: bool,
    point_anchors: Vec<bool>,
) -> String {
    let id = gen_id("iline");
    let eff_closed = closed && points.len() >= 3;
    piece.internal_lines.push(InternalSewLine {
        id: id.clone(),
        name,
        points,
        closed: eff_closed,
        point_anchors,
        is_fold_line: false,
    });
    id
}

pub fn add_internal_sew_line(piece: &mut PatternPiece, name: String, points: Vec<Vec2>) -> String {
    add_internal_sew_line_ex(piece, name, points, false, Vec::new())
}

pub fn remove_internal_sew_line(
    project: &InflatableProject,
    piece_id: &str,
    line_id: &str,
) -> InflatableProject {
    let mut next = project.clone();
    if let Some(piece) = next.pieces.iter_mut().find(|p| p.id == piece_id) {
        piece.internal_lines.retain(|l| l.id != line_id);
    }
    for seam in &mut next.seams {
        seam.members.retain(|m| {
            !(m.piece_id == piece_id
                && m.kind == SeamMemberKind::Internal
                && m.internal_line_id.as_deref() == Some(line_id))
        });
    }
    next.seams.retain(|s| s.members.len() >= 2);
    propagate_symmetry(&next, piece_id)
}

/// Ear-clipping triangulation for arbitrary simple (possibly concave) 2D polygons.
/// Returns vertex index triples into `pts`.
pub fn triangulate_polygon_earclip(pts: &[Vec2]) -> Vec<[usize; 3]> {
    let n = pts.len();
    if n < 3 {
        return Vec::new();
    }
    if n == 3 {
        return vec![[0, 1, 2]];
    }

    let ccw = polygon_signed_area(pts) >= 0.0;
    let mut indices: Vec<usize> = if ccw {
        (0..n).collect()
    } else {
        (0..n).rev().collect()
    };

    let cross = |a: Vec2, b: Vec2, c: Vec2| -> f64 {
        (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x)
    };
    let pt_in_tri = |p: Vec2, a: Vec2, b: Vec2, c: Vec2| -> bool {
        let c1 = cross(a, b, p);
        let c2 = cross(b, c, p);
        let c3 = cross(c, a, p);
        c1 >= -1e-9 && c2 >= -1e-9 && c3 >= -1e-9
    };

    let mut tris = Vec::with_capacity(n - 2);
    let mut guard = 0usize;
    let max_guard = n * n + 8;

    while indices.len() > 3 && guard < max_guard {
        guard += 1;
        let m = indices.len();
        let mut clipped = false;
        for i in 0..m {
            let prev = indices[(i + m - 1) % m];
            let curr = indices[i];
            let next = indices[(i + 1) % m];
            let a = pts[prev];
            let b = pts[curr];
            let c = pts[next];
            if cross(a, b, c) <= 1e-10 {
                continue;
            }
            let mut has_inside = false;
            for &k in &indices {
                if k == prev || k == curr || k == next {
                    continue;
                }
                if pt_in_tri(pts[k], a, b, c) {
                    has_inside = true;
                    break;
                }
            }
            if !has_inside {
                tris.push([prev, curr, next]);
                indices.remove(i);
                clipped = true;
                break;
            }
        }
        if !clipped {
            // Degenerate/collinear fallback: clip best positive-area corner
            let mut best_i = 0;
            let mut best_area = f64::NEG_INFINITY;
            for i in 0..m {
                let a = pts[indices[(i + m - 1) % m]];
                let b = pts[indices[i]];
                let c = pts[indices[(i + 1) % m]];
                let ar = cross(a, b, c);
                if ar > best_area {
                    best_area = ar;
                    best_i = i;
                }
            }
            let prev = indices[(best_i + m - 1) % m];
            let curr = indices[best_i];
            let next = indices[(best_i + 1) % m];
            tris.push([prev, curr, next]);
            indices.remove(best_i);
        }
    }
    if indices.len() == 3 {
        tris.push([indices[0], indices[1], indices[2]]);
    }
    tris
}

pub fn get_hole_bounds(hole: &PatternHole) -> PieceBounds {
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for v in &hole.vertices {
        min_x = min_x.min(v.x);
        max_x = max_x.max(v.x);
        min_y = min_y.min(v.y);
        max_y = max_y.max(v.y);
    }
    if !min_x.is_finite() {
        return PieceBounds {
            min_x: 0.0,
            max_x: 0.0,
            min_y: 0.0,
            max_y: 0.0,
            width: 0.0,
            height: 0.0,
        };
    }
    PieceBounds {
        min_x,
        max_x,
        min_y,
        max_y,
        width: max_x - min_x,
        height: max_y - min_y,
    }
}

pub fn get_hole_centroid(hole: &PatternHole) -> Vec2 {
    if hole.vertices.is_empty() {
        return Vec2::new(0.0, 0.0);
    }
    let (mut sx, mut sy) = (0.0, 0.0);
    for v in &hole.vertices {
        sx += v.x;
        sy += v.y;
    }
    let n = hole.vertices.len() as f64;
    Vec2::new(sx / n, sy / n)
}

pub fn get_hole_perimeter(hole: &PatternHole) -> f64 {
    let n = hole.vertices.len();
    if n < 2 {
        return 0.0;
    }
    let mut total = 0.0;
    for i in 0..n {
        let a = &hole.vertices[i];
        let b = &hole.vertices[(i + 1) % n];
        total += (b.x - a.x).hypot(b.y - a.y);
    }
    total
}

pub fn move_hole_vertex_with_self_symmetry(
    piece: &PatternPiece,
    hole_id: &str,
    vertex_idx: usize,
    new_x: f64,
    new_y: f64,
) -> PatternPiece {
    let mut next = piece.clone();
    let sym = next.self_symmetry;
    if let Some(holes) = &mut next.holes
        && let Some(hole) = holes.iter_mut().find(|h| h.id == hole_id)
        && vertex_idx < hole.vertices.len()
    {
        move_loop_vertex_with_self_symmetry(&mut hole.vertices, vertex_idx, new_x, new_y, sym);
    }
    next
}

pub fn translate_hole(piece: &PatternPiece, hole_id: &str, dx: f64, dy: f64) -> PatternPiece {
    let mut next = piece.clone();
    if let Some(holes) = &mut next.holes
        && let Some(hole) = holes.iter_mut().find(|h| h.id == hole_id)
    {
        for v in &mut hole.vertices {
            v.x += dx;
            v.y += dy;
        }
    }
    next
}

pub fn scale_hole_xy(
    piece: &PatternPiece,
    hole_id: &str,
    factor_x: f64,
    factor_y: f64,
) -> PatternPiece {
    let fx = factor_x.clamp(0.05, 20.0);
    let fy = factor_y.clamp(0.05, 20.0);
    let mut next = piece.clone();
    if let Some(holes) = &mut next.holes
        && let Some(hole) = holes.iter_mut().find(|h| h.id == hole_id)
    {
        let c = get_hole_centroid(hole);
        for v in &mut hole.vertices {
            v.x = c.x + (v.x - c.x) * fx;
            v.y = c.y + (v.y - c.y) * fy;
        }
    }
    next
}

pub fn rotate_hole(piece: &PatternPiece, hole_id: &str, delta_deg: f64) -> PatternPiece {
    let rad = delta_deg.to_radians();
    let cos = rad.cos();
    let sin = rad.sin();
    let mut next = piece.clone();
    if let Some(holes) = &mut next.holes
        && let Some(hole) = holes.iter_mut().find(|h| h.id == hole_id)
    {
        let c = get_hole_centroid(hole);
        for v in &mut hole.vertices {
            let dx = v.x - c.x;
            let dy = v.y - c.y;
            v.x = c.x + dx * cos - dy * sin;
            v.y = c.y + dx * sin + dy * cos;
        }
    }
    next
}

pub fn remove_hole_vertex_with_remap(
    project: &InflatableProject,
    piece_id: &str,
    hole_id: &str,
    vertex_idx: usize,
) -> InflatableProject {
    let mut next = project.clone();
    let Some(p_idx) = next.pieces.iter().position(|p| p.id == piece_id) else {
        return next;
    };
    let old_sides = get_boundary_sides(&next.pieces[p_idx]);
    let hole_first_side = old_sides
        .iter()
        .find(|s| s.hole_id.as_deref() == Some(hole_id))
        .map(|s| s.side_index)
        .unwrap_or(0);

    let sym = next.pieces[p_idx].self_symmetry;
    let Some(holes) = &mut next.pieces[p_idx].holes else {
        return next;
    };
    let Some(hole) = holes.iter_mut().find(|h| h.id == hole_id) else {
        return next;
    };
    if hole.vertices.len() <= 3 || vertex_idx >= hole.vertices.len() {
        return next;
    }
    let was_anchor = hole.vertices[vertex_idx].is_anchor;
    let anchor_count = hole.vertices.iter().filter(|v| v.is_anchor).count();
    if was_anchor && anchor_count <= 1 {
        return next;
    }

    let mut to_remove = vec![vertex_idx];
    if let Some(sym) = sym {
        let (_, _, partners) = find_self_symmetry_partners(&hole.vertices, vertex_idx, sym, 1.5);
        let mut candidate = to_remove.clone();
        for (pi, _, _) in partners {
            candidate.push(pi);
        }
        candidate.sort_unstable();
        candidate.dedup();
        let removed_anchors = candidate
            .iter()
            .filter(|&&i| hole.vertices[i].is_anchor)
            .count();
        if hole.vertices.len() >= candidate.len() + 3 && anchor_count > removed_anchors {
            to_remove = candidate;
        }
    }
    to_remove.sort_unstable();
    to_remove.dedup();

    for &idx in to_remove.iter().rev() {
        let rm_anchor = hole.vertices[idx].is_anchor;
        let anchor_ord_in_hole = hole.vertices[..idx].iter().filter(|v| v.is_anchor).count();
        let removed_side_global = hole_first_side + anchor_ord_in_hole;
        hole.vertices.remove(idx);

        if rm_anchor {
            for s in &mut next.seams {
                for m in &mut s.members {
                    if m.piece_id == piece_id
                        && m.kind == SeamMemberKind::Boundary
                        && let Some(si) = m.side_index
                        && si > removed_side_global
                    {
                        m.side_index = Some(si - 1);
                    }
                }
            }
        }
    }
    let orig_piece = project.pieces[p_idx].clone();
    propagate_seam_symmetry_for_piece(&mut next, piece_id, Some(&orig_piece));
    propagate_symmetry(&next, piece_id)
}

pub fn move_internal_line_point(
    piece: &PatternPiece,
    line_id: &str,
    pt_idx: usize,
    new_x: f64,
    new_y: f64,
) -> PatternPiece {
    let mut next = piece.clone();
    if let Some(line) = next.internal_lines.iter_mut().find(|l| l.id == line_id)
        && pt_idx < line.points.len()
    {
        line.points[pt_idx] = Vec2::new(new_x, new_y);
    }
    next
}

pub fn translate_internal_line(
    piece: &PatternPiece,
    line_id: &str,
    dx: f64,
    dy: f64,
) -> PatternPiece {
    let mut next = piece.clone();
    if let Some(line) = next.internal_lines.iter_mut().find(|l| l.id == line_id) {
        for pt in &mut line.points {
            pt.x += dx;
            pt.y += dy;
        }
    }
    next
}

pub(crate) fn ensure_internal_point_anchors(line: &mut InternalSewLine) {
    let n = line.points.len();
    if line.point_anchors.len() != n {
        line.point_anchors = (0..n).map(|i| is_internal_point_anchor(line, i)).collect();
    }
}

fn remap_internal_seams_after_split(
    seams: &mut [Seam],
    piece_id: &str,
    line_id: &str,
    split_segment_idx: usize,
) {
    for s in seams {
        for m in &mut s.members {
            if m.piece_id == piece_id
                && m.kind == SeamMemberKind::Internal
                && m.internal_line_id.as_deref() == Some(line_id)
            {
                let si = m.side_index.unwrap_or(0);
                if si > split_segment_idx {
                    m.side_index = Some(si + 1);
                }
            }
        }
    }
}

fn remap_internal_seams_after_merge(
    seams: &mut [Seam],
    piece_id: &str,
    line_id: &str,
    merged_after_seg: usize,
) {
    for s in seams {
        for m in &mut s.members {
            if m.piece_id == piece_id
                && m.kind == SeamMemberKind::Internal
                && m.internal_line_id.as_deref() == Some(line_id)
            {
                let si = m.side_index.unwrap_or(0);
                if si > merged_after_seg {
                    m.side_index = Some(si - 1);
                }
            }
        }
    }
}

fn find_closest_internal_segment_insertion(
    segs: &[InternalSegment],
    target: Vec2,
) -> Option<(usize, usize, f64)> {
    let mut best: Option<(usize, usize, f64)> = None;
    for s in segs {
        if s.length_cm < 1e-6 {
            continue;
        }
        for i in 0..s.points.len().saturating_sub(1) {
            let a = s.points[i];
            let b = s.points[i + 1];
            let dx = b.x - a.x;
            let dy = b.y - a.y;
            let len_sq = dx * dx + dy * dy;
            let t = if len_sq > 1e-12 {
                (((target.x - a.x) * dx + (target.y - a.y) * dy) / len_sq).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let proj = Vec2::new(a.x + dx * t, a.y + dy * t);
            let d = proj.dist(target);
            if best.is_none_or(|(_, _, bd)| d < bd) {
                best = Some((s.segment_index, s.point_indices[i] + 1, d));
            }
        }
    }
    best
}

pub fn split_internal_line_with_remap(
    project: &InflatableProject,
    piece_id: &str,
    line_id: &str,
    segment_index: usize,
    frac: f64,
) -> InflatableProject {
    let mut next = project.clone();
    let Some(p_idx) = next.pieces.iter().position(|p| p.id == piece_id) else {
        return next;
    };
    let Some(l_idx) = next.pieces[p_idx]
        .internal_lines
        .iter()
        .position(|l| l.id == line_id)
    else {
        return next;
    };
    let segs = get_internal_line_segments(&next.pieces[p_idx].internal_lines[l_idx]);
    let Some(seg) = segs.get(segment_index) else {
        return next;
    };
    let (pt, insert_at) = point_along_internal_segment(seg, frac);
    let rounded = Vec2::new(
        (pt.x * 100.0).round() / 100.0,
        (pt.y * 100.0).round() / 100.0,
    );
    {
        let line = &mut next.pieces[p_idx].internal_lines[l_idx];
        ensure_internal_point_anchors(line);
        let insert_pos = insert_at.min(line.points.len());
        line.points.insert(insert_pos, rounded);
        line.point_anchors.insert(insert_pos, true);
    }
    remap_internal_seams_after_split(&mut next.seams, piece_id, line_id, segment_index);

    // Mirror split onto symmetric counterpart along the same internal line if self-symmetry is active
    if let Some(sym) = next.pieces[p_idx].self_symmetry {
        for mp in self_symmetry_mirror_points(pt, sym, 0.3) {
            let already_near = next.pieces[p_idx].internal_lines[l_idx]
                .points
                .iter()
                .any(|p| p.dist(mp) <= 0.3);
            if already_near {
                continue;
            }
            let updated_segs =
                get_internal_line_segments(&next.pieces[p_idx].internal_lines[l_idx]);
            if let Some((m_seg_idx, m_ins, dist)) =
                find_closest_internal_segment_insertion(&updated_segs, mp)
                && dist < 0.5
            {
                let line = &mut next.pieces[p_idx].internal_lines[l_idx];
                ensure_internal_point_anchors(line);
                let pos = m_ins.min(line.points.len());
                line.points.insert(
                    pos,
                    Vec2::new(
                        (mp.x * 100.0).round() / 100.0,
                        (mp.y * 100.0).round() / 100.0,
                    ),
                );
                line.point_anchors.insert(pos, true);
                remap_internal_seams_after_split(&mut next.seams, piece_id, line_id, m_seg_idx);
            }
        }
    }
    propagate_symmetry(&next, piece_id)
}

pub fn add_curve_point_on_internal_segment(
    project: &InflatableProject,
    piece_id: &str,
    line_id: &str,
    segment_index: usize,
    frac: f64,
) -> InflatableProject {
    let mut next = project.clone();
    let Some(p_idx) = next.pieces.iter().position(|p| p.id == piece_id) else {
        return next;
    };
    let Some(l_idx) = next.pieces[p_idx]
        .internal_lines
        .iter()
        .position(|l| l.id == line_id)
    else {
        return next;
    };
    let segs = get_internal_line_segments(&next.pieces[p_idx].internal_lines[l_idx]);
    let Some(seg) = segs.get(segment_index) else {
        return next;
    };
    let (pt, insert_at) = point_along_internal_segment(seg, frac);
    let rounded = Vec2::new(
        (pt.x * 100.0).round() / 100.0,
        (pt.y * 100.0).round() / 100.0,
    );
    {
        let line = &mut next.pieces[p_idx].internal_lines[l_idx];
        let had_anchors = line.point_anchors.len() == line.points.len();
        let insert_pos = insert_at.min(line.points.len());
        line.points.insert(insert_pos, rounded);
        if had_anchors {
            line.point_anchors.insert(insert_pos, false);
        }
    }

    if let Some(sym) = next.pieces[p_idx].self_symmetry {
        for mp in self_symmetry_mirror_points(pt, sym, 0.3) {
            let already_near = next.pieces[p_idx].internal_lines[l_idx]
                .points
                .iter()
                .any(|p| p.dist(mp) <= 0.3);
            if already_near {
                continue;
            }
            let updated_segs =
                get_internal_line_segments(&next.pieces[p_idx].internal_lines[l_idx]);
            if let Some((_, m_ins, dist)) =
                find_closest_internal_segment_insertion(&updated_segs, mp)
                && dist < 0.5
            {
                let line = &mut next.pieces[p_idx].internal_lines[l_idx];
                let had_anchors = line.point_anchors.len() == line.points.len();
                let pos = m_ins.min(line.points.len());
                line.points.insert(
                    pos,
                    Vec2::new(
                        (mp.x * 100.0).round() / 100.0,
                        (mp.y * 100.0).round() / 100.0,
                    ),
                );
                if had_anchors {
                    line.point_anchors.insert(pos, false);
                }
            }
        }
    }
    let orig_piece = project.pieces[p_idx].clone();
    propagate_seam_symmetry_for_piece(&mut next, piece_id, Some(&orig_piece));
    propagate_symmetry(&next, piece_id)
}

pub fn toggle_internal_line_point_anchor(
    project: &InflatableProject,
    piece_id: &str,
    line_id: &str,
    pt_idx: usize,
) -> InflatableProject {
    let mut next = project.clone();
    let Some(p_idx) = next.pieces.iter().position(|p| p.id == piece_id) else {
        return next;
    };
    let Some(l_idx) = next.pieces[p_idx]
        .internal_lines
        .iter()
        .position(|l| l.id == line_id)
    else {
        return next;
    };
    let n = next.pieces[p_idx].internal_lines[l_idx].points.len();
    if pt_idx >= n || n < 2 {
        return next;
    }
    let is_closed = next.pieces[p_idx].internal_lines[l_idx].closed && n >= 3;
    if !is_closed && (pt_idx == 0 || pt_idx + 1 == n) {
        return next;
    }
    let was_anchor = is_internal_point_anchor(&next.pieces[p_idx].internal_lines[l_idx], pt_idx);
    let anchors_before = get_internal_line_anchors(&next.pieces[p_idx].internal_lines[l_idx]);
    if is_closed && was_anchor && anchors_before.len() <= 1 {
        return next;
    }

    if was_anchor {
        let anchor_ord = anchors_before
            .iter()
            .position(|&a| a == pt_idx)
            .unwrap_or(0);
        let line = &mut next.pieces[p_idx].internal_lines[l_idx];
        ensure_internal_point_anchors(line);
        line.point_anchors[pt_idx] = false;
        let merged_after = if is_closed {
            anchor_ord
        } else {
            anchor_ord.saturating_sub(1)
        };
        remap_internal_seams_after_merge(&mut next.seams, piece_id, line_id, merged_after);
    } else {
        let segs_before = get_internal_line_segments(&next.pieces[p_idx].internal_lines[l_idx]);
        let containing_seg = segs_before
            .iter()
            .find(|s| {
                s.point_indices
                    .iter()
                    .skip(1)
                    .take(s.point_indices.len().saturating_sub(2))
                    .any(|&i| i == pt_idx)
            })
            .map(|s| s.segment_index)
            .unwrap_or(0);
        let line = &mut next.pieces[p_idx].internal_lines[l_idx];
        ensure_internal_point_anchors(line);
        line.point_anchors[pt_idx] = true;
        remap_internal_seams_after_split(&mut next.seams, piece_id, line_id, containing_seg);
    }
    propagate_symmetry(&next, piece_id)
}

pub fn set_internal_line_closed(
    project: &InflatableProject,
    piece_id: &str,
    line_id: &str,
    closed: bool,
) -> InflatableProject {
    let mut next = project.clone();
    let Some(p_idx) = next.pieces.iter().position(|p| p.id == piece_id) else {
        return next;
    };
    let Some(line) = next.pieces[p_idx]
        .internal_lines
        .iter_mut()
        .find(|l| l.id == line_id)
    else {
        return next;
    };
    if closed && line.points.len() < 3 {
        return next;
    }
    line.closed = closed;
    if !line.point_anchors.is_empty() {
        ensure_internal_point_anchors(line);
        if closed {
            if !line.point_anchors.iter().any(|&a| a) && !line.point_anchors.is_empty() {
                line.point_anchors[0] = true;
            }
        } else if let Some(first) = line.point_anchors.first_mut() {
            *first = true;
            if let Some(last) = line.point_anchors.last_mut() {
                *last = true;
            }
        }
    }
    let max_seg = get_internal_line_segments(line).len().saturating_sub(1);
    for s in &mut next.seams {
        for m in &mut s.members {
            if m.piece_id == piece_id
                && m.kind == SeamMemberKind::Internal
                && m.internal_line_id.as_deref() == Some(line_id)
                && let Some(si) = m.side_index
                && si > max_seg
            {
                m.side_index = Some(max_seg);
            }
        }
    }
    propagate_symmetry(&next, piece_id)
}

pub fn set_all_internal_line_anchors(
    project: &InflatableProject,
    piece_id: &str,
    line_id: &str,
    split_all: bool,
) -> InflatableProject {
    let mut next = project.clone();
    let Some(p_idx) = next.pieces.iter().position(|p| p.id == piece_id) else {
        return next;
    };
    let Some(line) = next.pieces[p_idx]
        .internal_lines
        .iter_mut()
        .find(|l| l.id == line_id)
    else {
        return next;
    };
    let n = line.points.len();
    if n < 2 {
        return next;
    }
    if split_all {
        line.point_anchors = vec![true; n];
    } else {
        line.point_anchors.clear();
        for s in &mut next.seams {
            for m in &mut s.members {
                if m.piece_id == piece_id
                    && m.kind == SeamMemberKind::Internal
                    && m.internal_line_id.as_deref() == Some(line_id)
                {
                    m.side_index = None;
                }
            }
        }
    }
    propagate_symmetry(&next, piece_id)
}

pub fn insert_point_on_internal_line(
    project: &InflatableProject,
    piece_id: &str,
    line_id: &str,
    seg_idx: usize,
    pt: Vec2,
) -> InflatableProject {
    let mut next = project.clone();
    if let Some(piece) = next.pieces.iter_mut().find(|p| p.id == piece_id)
        && let Some(line) = piece.internal_lines.iter_mut().find(|l| l.id == line_id)
    {
        let had_anchors = line.point_anchors.len() == line.points.len();
        let insert_pos = (seg_idx + 1).min(line.points.len());
        line.points.insert(
            insert_pos,
            Vec2::new(
                (pt.x * 100.0).round() / 100.0,
                (pt.y * 100.0).round() / 100.0,
            ),
        );
        if had_anchors {
            line.point_anchors.insert(insert_pos, false);
        }
    }
    propagate_symmetry(&next, piece_id)
}

pub fn remove_point_from_internal_line(
    project: &InflatableProject,
    piece_id: &str,
    line_id: &str,
    pt_idx: usize,
) -> InflatableProject {
    let mut next = project.clone();
    let Some(p_idx) = next.pieces.iter().position(|p| p.id == piece_id) else {
        return next;
    };
    let Some(l_idx) = next.pieces[p_idx]
        .internal_lines
        .iter()
        .position(|l| l.id == line_id)
    else {
        return next;
    };
    let line_snap = next.pieces[p_idx].internal_lines[l_idx].clone();
    let n = line_snap.points.len();
    let min_pts = if line_snap.closed { 3 } else { 2 };
    if n <= min_pts || pt_idx >= n {
        return next;
    }

    let was_anchor = is_internal_point_anchor(&line_snap, pt_idx);
    let anchors_before = get_internal_line_anchors(&line_snap);
    let old_seg_count = get_internal_line_segments(&line_snap).len();

    let line = &mut next.pieces[p_idx].internal_lines[l_idx];
    let had_anchors = line.point_anchors.len() == n;
    line.points.remove(pt_idx);
    if had_anchors {
        line.point_anchors.remove(pt_idx);
        if line.closed {
            if !line.point_anchors.iter().any(|&a| a) && !line.point_anchors.is_empty() {
                line.point_anchors[0] = true;
            }
        } else {
            if let Some(first) = line.point_anchors.first_mut() {
                *first = true;
            }
            if let Some(last) = line.point_anchors.last_mut() {
                *last = true;
            }
        }
    }
    let new_seg_count = get_internal_line_segments(line).len();
    if was_anchor && new_seg_count < old_seg_count {
        let anchor_ord = anchors_before
            .iter()
            .position(|&a| a == pt_idx)
            .unwrap_or(0);
        let merged_after = if line_snap.closed {
            anchor_ord
        } else {
            anchor_ord.saturating_sub(1)
        };
        remap_internal_seams_after_merge(&mut next.seams, piece_id, line_id, merged_after);
    }
    let orig_piece = project.pieces[p_idx].clone();
    propagate_seam_symmetry_for_piece(&mut next, piece_id, Some(&orig_piece));
    propagate_symmetry(&next, piece_id)
}

pub fn scale_internal_line_to_length(
    piece: &PatternPiece,
    line_id: &str,
    target_len_cm: f64,
) -> PatternPiece {
    let mut next = piece.clone();
    if target_len_cm <= 0.1 {
        return next;
    }
    if let Some(line) = next.internal_lines.iter_mut().find(|l| l.id == line_id) {
        let cur = internal_line_length(line);
        if cur > 1e-4 {
            let ratio = (target_len_cm / cur).clamp(0.05, 20.0);
            let n = line.points.len() as f64;
            let cx = line.points.iter().map(|p| p.x).sum::<f64>() / n;
            let cy = line.points.iter().map(|p| p.y).sum::<f64>() / n;
            for p in &mut line.points {
                p.x = cx + (p.x - cx) * ratio;
                p.y = cy + (p.y - cy) * ratio;
            }
        }
    }
    next
}

// ============================================================================
// 2D Seam Allowance & Cut-Line Offset Geometry
// ============================================================================

#[derive(Debug, Clone)]
pub struct PieceCutOutline {
    /// Closed outer cut polygon in local piece coordinates (cm)
    pub outer_cut: Vec<Vec2>,
    /// Closed inner cut polygons for each hole `(hole_id, cut_pts)` in local piece coordinates (cm)
    pub hole_cuts: Vec<(String, Vec<Vec2>)>,
    /// Tailor's alignment notch ticks `[sew_vertex, cut_edge_point]` at anchor corners (cm)
    pub notches: Vec<[Vec2; 2]>,
    /// True if at least one side on this piece has a positive seam allowance (> 0 cm)
    pub has_allowance: bool,
}

/// Returns the piece-level default seam allowance in cm (piece override or project default).
pub fn get_piece_default_allowance_cm(project: &InflatableProject, piece: &PatternPiece) -> f64 {
    piece
        .seam_allowance_cm
        .unwrap_or(project.default_seam_allowance_cm)
        .max(0.0)
}

/// Returns the effective seam allowance in cm for a specific boundary `side_index` of `piece`.
pub fn get_piece_side_allowance_cm(
    project: &InflatableProject,
    piece: &PatternPiece,
    side_index: usize,
) -> f64 {
    piece
        .side_seam_allowance_cm
        .get(&side_index)
        .copied()
        .unwrap_or_else(|| get_piece_default_allowance_cm(project, piece))
        .max(0.0)
}

/// Returns true if boundary `side_index` of `piece_id` participates in at least one seam.
pub fn is_piece_side_sewn(project: &InflatableProject, piece_id: &str, side_index: usize) -> bool {
    project.seams.iter().any(|s| {
        s.members.iter().any(|m| {
            m.piece_id == piece_id
                && m.kind == SeamMemberKind::Boundary
                && m.side_index == Some(side_index)
        })
    })
}

/// Configures `piece.side_seam_allowance_cm` so sewn boundary edges use the piece/project
/// default allowance and unsewn free edges have `0.0 cm` allowance.
pub fn set_piece_allowance_sewn_edges_only(project: &mut InflatableProject, piece_idx: usize) {
    let Some(piece) = project.pieces.get(piece_idx) else {
        return;
    };
    let pid = piece.id.clone();
    let base_allow = get_piece_default_allowance_cm(project, piece);
    let sides = get_boundary_sides(piece);
    let mut map = std::collections::BTreeMap::new();
    for s in &sides {
        if !is_piece_side_sewn(project, &pid, s.side_index) {
            map.insert(s.side_index, 0.0);
        } else if base_allow > 0.0 {
            map.insert(s.side_index, base_allow);
        }
    }
    if let Some(p_mut) = project.pieces.get_mut(piece_idx) {
        p_mut.side_seam_allowance_cm = map;
    }
}

fn compute_loop_cut_outline(
    verts: &[PatternVertex],
    start_side_index: usize,
    is_hole: bool,
    max_inward_cm: f64,
    piece: &PatternPiece,
    project: &InflatableProject,
) -> (Vec<Vec2>, Vec<[Vec2; 2]>, bool) {
    let n = verts.len();
    let pts: Vec<Vec2> = verts.iter().map(|v| Vec2::new(v.x, v.y)).collect();
    if n < 3 {
        return (pts, Vec::new(), false);
    }

    // Map each polygon segment i -> (i+1)%n to its boundary side_index
    let anchors: Vec<usize> = verts
        .iter()
        .enumerate()
        .filter(|(_, v)| v.is_anchor)
        .map(|(i, _)| i)
        .collect();
    let mut seg_side = vec![start_side_index; n];
    if anchors.len() > 1 {
        for ai in 0..anchors.len() {
            let s_idx = start_side_index + ai;
            let start_v = anchors[ai];
            let end_v = anchors[(ai + 1) % anchors.len()];
            let mut cur = start_v;
            let mut guard = 0;
            while cur != end_v && guard <= n {
                seg_side[cur] = s_idx;
                cur = (cur + 1) % n;
                guard += 1;
            }
        }
    }

    // Determine outward normal direction (or inward into hole if is_hole == true)
    let area = polygon_signed_area(&pts);
    // For CCW (area >= 0), outward normal of (dx, dy) is (+dy/L, -dx/L).
    // For CW  (area <  0), outward normal of (dx, dy) is (-dy/L, +dx/L).
    let base_sign = if area >= 0.0 { 1.0 } else { -1.0 };
    let sign = if is_hole { -base_sign } else { base_sign };

    let mut tangents = Vec::with_capacity(n);
    let mut normals = Vec::with_capacity(n);
    let mut allowances = Vec::with_capacity(n);
    let mut any_allowance = false;

    for i in 0..n {
        let a = pts[i];
        let b = pts[(i + 1) % n];
        let dx = b.x - a.x;
        let dy = b.y - a.y;
        let len = dx.hypot(dy).max(1e-9);
        let tx = dx / len;
        let ty = dy / len;
        let nx = (dy / len) * sign;
        let ny = (-dx / len) * sign;
        tangents.push(Vec2::new(tx, ty));
        normals.push(Vec2::new(nx, ny));

        let mut d = get_piece_side_allowance_cm(project, piece, seg_side[i]);
        if is_hole {
            // By default, only offset hole edges inward if explicitly overridden on that hole side
            // or if the hole side is sewn into a seam; clamp so the hole cannot invert.
            let hole_side_idx = seg_side[i];
            let explicit_or_sewn = piece.side_seam_allowance_cm.contains_key(&hole_side_idx)
                || is_piece_side_sewn(project, &piece.id, hole_side_idx);
            if !explicit_or_sewn {
                d = 0.0;
            } else {
                d = d.min(max_inward_cm);
            }
        }
        if d > 1e-5 {
            any_allowance = true;
        }
        allowances.push(d);
    }

    if !any_allowance {
        return (pts, Vec::new(), false);
    }

    let mut cut_pts = Vec::with_capacity(n + 4);
    let mut notches = Vec::new();
    let miter_limit_ratio = 2.2;

    for i in 0..n {
        let prev = (i + n - 1) % n;
        let p = pts[i];
        let d_prev = allowances[prev];
        let d_curr = allowances[i];
        let n_prev = normals[prev];
        let n_curr = normals[i];
        let t_prev = tangents[prev];
        let t_curr = tangents[i];

        if d_prev <= 1e-6 && d_curr <= 1e-6 {
            cut_pts.push(p);
            continue;
        }

        let a = Vec2::new(p.x + n_prev.x * d_prev, p.y + n_prev.y * d_prev);
        let b = Vec2::new(p.x + n_curr.x * d_curr, p.y + n_curr.y * d_curr);
        let denom = t_prev.x * t_curr.y - t_prev.y * t_curr.x;
        let d_max = d_prev.max(d_curr);

        if denom.abs() > 1e-3 {
            let u = ((b.x - a.x) * t_curr.y - (b.y - a.y) * t_curr.x) / denom;
            let miter = Vec2::new(a.x + t_prev.x * u, a.y + t_prev.y * u);
            let miter_dist = p.dist(miter);

            if miter_dist <= miter_limit_ratio * d_max {
                cut_pts.push(miter);
                if verts[i].is_anchor {
                    notches.push([p, miter]);
                }
            } else {
                // Acute corner miter-limit bevel
                cut_pts.push(a);
                if a.dist(b) > 1e-4 {
                    cut_pts.push(b);
                }
                if verts[i].is_anchor {
                    let mid = Vec2::new((a.x + b.x) * 0.5, (a.y + b.y) * 0.5);
                    notches.push([p, mid]);
                }
            }
        } else if (d_prev - d_curr).abs() > 1e-4 {
            // Step transition between two different allowances along a collinear/smooth edge
            cut_pts.push(a);
            cut_pts.push(b);
            if verts[i].is_anchor {
                let outer_pt = if d_prev >= d_curr { a } else { b };
                notches.push([p, outer_pt]);
            }
        } else {
            let mid = Vec2::new((a.x + b.x) * 0.5, (a.y + b.y) * 0.5);
            cut_pts.push(mid);
            if verts[i].is_anchor {
                notches.push([p, mid]);
            }
        }
    }

    (cut_pts, notches, true)
}

/// Computes the 2D outer cut contour, hole cut contours, and tailor's alignment notches
/// for `piece` given the project's default and per-piece/per-side seam allowances.
pub fn compute_piece_cut_outline(
    piece: &PatternPiece,
    project: &InflatableProject,
) -> PieceCutOutline {
    let outer_anchor_cnt = piece.vertices.iter().filter(|v| v.is_anchor).count().max(1);
    let (outer_cut, mut notches, mut has_allowance) =
        compute_loop_cut_outline(&piece.vertices, 0, false, f64::INFINITY, piece, project);

    let mut hole_cuts = Vec::new();
    let mut next_side_idx = outer_anchor_cnt;
    if let Some(holes) = &piece.holes {
        for hole in holes {
            let hb = get_hole_bounds(hole);
            let max_inward = (hb.width.min(hb.height) * 0.42).max(0.0);
            let h_anchors = hole.vertices.iter().filter(|v| v.is_anchor).count().max(1);
            let (h_cut, h_notches, h_has) = compute_loop_cut_outline(
                &hole.vertices,
                next_side_idx,
                true,
                max_inward,
                piece,
                project,
            );
            if h_has {
                has_allowance = true;
                notches.extend(h_notches);
            }
            hole_cuts.push((hole.id.clone(), h_cut));
            next_side_idx += h_anchors;
        }
    }

    PieceCutOutline {
        outer_cut,
        hole_cuts,
        notches,
        has_allowance,
    }
}

pub fn get_cut_outline_bounds(cut: &PieceCutOutline) -> PieceBounds {
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for p in &cut.outer_cut {
        min_x = min_x.min(p.x);
        max_x = max_x.max(p.x);
        min_y = min_y.min(p.y);
        max_y = max_y.max(p.y);
    }
    if !min_x.is_finite() {
        return PieceBounds {
            min_x: 0.0,
            max_x: 0.0,
            min_y: 0.0,
            max_y: 0.0,
            width: 0.0,
            height: 0.0,
        };
    }
    PieceBounds {
        min_x,
        max_x,
        min_y,
        max_y,
        width: max_x - min_x,
        height: max_y - min_y,
    }
}

pub fn get_cut_outline_area(cut: &PieceCutOutline) -> f64 {
    let mut area = polygon_signed_area(&cut.outer_cut).abs();
    for (_, h_pts) in &cut.hole_cuts {
        area -= polygon_signed_area(h_pts).abs();
    }
    area.max(0.0)
}
