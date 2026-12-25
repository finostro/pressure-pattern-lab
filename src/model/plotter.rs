use std::fmt::Write as _;
use std::path::Path;

use crate::model::fabrication::{build_fabrication_project, resolve_seam_construction};
use crate::model::geometry::*;
use crate::model::types::*;

fn xml_escape(s: &str) -> String {
    s.replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&apos;")
}

/// Area-weighted polygon centroid (shoelace formula), so curved edges with many
/// vertices do not pull labels and grainlines off-center toward one boundary.
fn piece_area_centroid(piece: &PatternPiece) -> Vec2 {
    let n = piece.vertices.len();
    if n < 3 {
        return get_piece_centroid(piece);
    }
    let mut a2 = 0.0;
    let mut cx = 0.0;
    let mut cy = 0.0;
    for i in 0..n {
        let p0 = &piece.vertices[i];
        let p1 = &piece.vertices[(i + 1) % n];
        let cross = p0.x * p1.y - p1.x * p0.y;
        a2 += cross;
        cx += (p0.x + p1.x) * cross;
        cy += (p0.y + p1.y) * cross;
    }
    if a2.abs() < 1e-6 {
        return get_piece_centroid(piece);
    }
    Vec2::new(cx / (3.0 * a2), cy / (3.0 * a2))
}

struct PlotBoundsMm {
    min_x_cm: f64,
    min_y_cm: f64,
    max_y_cm: f64,
    margin_mm: f64,
    width_mm: f64,
    height_mm: f64,
}

fn compute_plot_bounds(project: &InflatableProject) -> PlotBoundsMm {
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;

    for piece in &project.pieces {
        let cut = compute_piece_cut_outline(piece, project);
        for p in &cut.outer_cut {
            let wx = piece.offset_x + p.x;
            let wy = piece.offset_y + p.y;
            min_x = min_x.min(wx);
            max_x = max_x.max(wx);
            min_y = min_y.min(wy);
            max_y = max_y.max(wy);
        }
        for v in &piece.vertices {
            let wx = piece.offset_x + v.x;
            let wy = piece.offset_y + v.y;
            min_x = min_x.min(wx);
            max_x = max_x.max(wx);
            min_y = min_y.min(wy);
            max_y = max_y.max(wy);
        }
    }

    if !min_x.is_finite() {
        min_x = 0.0;
        max_x = 20.0;
        min_y = 0.0;
        max_y = 20.0;
    }

    let margin_mm = 20.0;
    let footer_mm = 26.0;
    let span_x_mm = ((max_x - min_x) * 10.0).max(120.0);
    let span_y_mm = ((max_y - min_y) * 10.0).max(60.0);
    let width_mm = span_x_mm + margin_mm * 2.0;
    let height_mm = span_y_mm + margin_mm * 2.0 + footer_mm;

    PlotBoundsMm {
        min_x_cm: min_x,
        min_y_cm: min_y,
        max_y_cm: max_y,
        margin_mm,
        width_mm,
        height_mm,
    }
}

/// Export the project's 2D pattern pieces (with seam allowance cut lines, sew lines,
/// internal sew lines, fold/join lines, alignment notches, grainlines, top-stitch/reversed
/// seam guide, and 1:1 scale bar) to an exact 1:1 physical-scale SVG document (`1 SVG user unit = 1 mm`).
///
/// Any seams marked `SeamConstruction::JoinedFold` are automatically merged non-destructively
/// into continuous cut pieces with dashed fold/reference lines.
pub fn export_project_to_svg(project: &InflatableProject) -> String {
    let fab = build_fabrication_project(project);
    export_prepared_project_to_svg(&fab.project)
}

fn export_prepared_project_to_svg(project: &InflatableProject) -> String {
    let b = compute_plot_bounds(project);
    let to_svg_x = |wx_cm: f64| -> f64 { (wx_cm - b.min_x_cm) * 10.0 + b.margin_mm };
    let to_svg_y = |wy_cm: f64| -> f64 { (b.max_y_cm - wy_cm) * 10.0 + b.margin_mm };

    let mut cut_outer_svg = String::new();
    let mut cut_holes_svg = String::new();
    let mut sew_line_svg = String::new();
    let mut internal_sew_svg = String::new();
    let mut fold_lines_svg = String::new();
    let mut notches_svg = String::new();
    let mut grain_svg = String::new();
    let mut labels_svg = String::new();
    let mut seam_guide_svg = String::new();

    for piece in &project.pieces {
        let cut = compute_piece_cut_outline(piece, project);

        // 1. Outer Cut Line (CUT_OUTER)
        if cut.outer_cut.len() >= 3 {
            let mut d = String::new();
            for (i, p) in cut.outer_cut.iter().enumerate() {
                let sx = to_svg_x(piece.offset_x + p.x);
                let sy = to_svg_y(piece.offset_y + p.y);
                if i == 0 {
                    let _ = write!(d, "M {sx:.3} {sy:.3}");
                } else {
                    let _ = write!(d, " L {sx:.3} {sy:.3}");
                }
            }
            d.push_str(" Z");
            let _ = writeln!(
                cut_outer_svg,
                "    <path id=\"cut_{}\" d=\"{d}\" />",
                xml_escape(&piece.id)
            );
        }

        // 2. Outer Sew Line (SEW_LINE)
        if piece.vertices.len() >= 3 {
            let mut d = String::new();
            for (i, v) in piece.vertices.iter().enumerate() {
                let sx = to_svg_x(piece.offset_x + v.x);
                let sy = to_svg_y(piece.offset_y + v.y);
                if i == 0 {
                    let _ = write!(d, "M {sx:.3} {sy:.3}");
                } else {
                    let _ = write!(d, " L {sx:.3} {sy:.3}");
                }
            }
            d.push_str(" Z");
            let _ = writeln!(
                sew_line_svg,
                "    <path id=\"sew_{}\" d=\"{d}\" />",
                xml_escape(&piece.id)
            );
        }

        // 3. Hole Cut Lines (CUT_HOLES) & Hole Sew Lines
        if let Some(holes) = &piece.holes {
            for (hi, hole) in holes.iter().enumerate() {
                let cut_pts = cut
                    .hole_cuts
                    .get(hi)
                    .map(|(_, pts)| pts.as_slice())
                    .unwrap_or(&[]);
                if cut_pts.len() >= 3 {
                    let mut d = String::new();
                    for (i, p) in cut_pts.iter().enumerate() {
                        let sx = to_svg_x(piece.offset_x + p.x);
                        let sy = to_svg_y(piece.offset_y + p.y);
                        if i == 0 {
                            let _ = write!(d, "M {sx:.3} {sy:.3}");
                        } else {
                            let _ = write!(d, " L {sx:.3} {sy:.3}");
                        }
                    }
                    d.push_str(" Z");
                    let _ = writeln!(
                        cut_holes_svg,
                        "    <path id=\"cut_hole_{}_{}\" d=\"{d}\" />",
                        xml_escape(&piece.id),
                        xml_escape(&hole.id)
                    );
                }
                if hole.vertices.len() >= 3 {
                    let mut d = String::new();
                    for (i, v) in hole.vertices.iter().enumerate() {
                        let sx = to_svg_x(piece.offset_x + v.x);
                        let sy = to_svg_y(piece.offset_y + v.y);
                        if i == 0 {
                            let _ = write!(d, "M {sx:.3} {sy:.3}");
                        } else {
                            let _ = write!(d, " L {sx:.3} {sy:.3}");
                        }
                    }
                    d.push_str(" Z");
                    let _ = writeln!(
                        sew_line_svg,
                        "    <path id=\"sew_hole_{}_{}\" d=\"{d}\" />",
                        xml_escape(&piece.id),
                        xml_escape(&hole.id)
                    );
                }
            }
        }

        // 4. Internal Sew Lines (INTERNAL_SEW_LINES) & Continuous Fold/Join Lines (FOLD_LINES)
        for iline in &piece.internal_lines {
            if iline.points.len() >= 2 {
                let mut d = String::new();
                for (i, p) in iline.points.iter().enumerate() {
                    let sx = to_svg_x(piece.offset_x + p.x);
                    let sy = to_svg_y(piece.offset_y + p.y);
                    if i == 0 {
                        let _ = write!(d, "M {sx:.3} {sy:.3}");
                    } else {
                        let _ = write!(d, " L {sx:.3} {sy:.3}");
                    }
                }
                if iline.closed && iline.points.len() >= 3 {
                    d.push_str(" Z");
                }
                if iline.is_fold_line {
                    let _ = writeln!(
                        fold_lines_svg,
                        "    <path id=\"fold_{}_{}\" d=\"{d}\" />",
                        xml_escape(&piece.id),
                        xml_escape(&iline.id)
                    );
                    let mid = iline.points[iline.points.len() / 2];
                    let fx = to_svg_x(piece.offset_x + mid.x);
                    let fy = to_svg_y(piece.offset_y + mid.y) - 2.2;
                    let _ = writeln!(
                        labels_svg,
                        "    <text x=\"{fx:.2}\" y=\"{fy:.2}\" fill=\"#0F766E\" text-anchor=\"middle\" font-size=\"2.7\" font-weight=\"bold\">{}</text>",
                        xml_escape(&iline.name)
                    );
                } else {
                    let _ = writeln!(
                        internal_sew_svg,
                        "    <path id=\"iline_{}_{}\" d=\"{d}\" />",
                        xml_escape(&piece.id),
                        xml_escape(&iline.id)
                    );
                }
            }
        }

        // 5. Tailor's Alignment Notches (ALIGNMENT_NOTCHES)
        for [p_sew, p_cut] in &cut.notches {
            let x1 = to_svg_x(piece.offset_x + p_sew.x);
            let y1 = to_svg_y(piece.offset_y + p_sew.y);
            let x2 = to_svg_x(piece.offset_x + p_cut.x);
            let y2 = to_svg_y(piece.offset_y + p_cut.y);
            let _ = writeln!(
                notches_svg,
                "    <line x1=\"{x1:.3}\" y1=\"{y1:.3}\" x2=\"{x2:.3}\" y2=\"{y2:.3}\" />"
            );
        }

        // 6. Warp Grainline Arrow & Piece Annotation (GRAINLINES & LABELS_AND_SCALE)
        let pb = get_piece_bounds(piece);
        let cb = get_cut_outline_bounds(&cut);
        let c = piece_area_centroid(piece);
        let cx = to_svg_x(piece.offset_x + c.x);
        let cy = to_svg_y(piece.offset_y + c.y);

        let g_rad = piece.grain_angle_deg.unwrap_or(0.0).to_radians();
        let dx = -g_rad.sin();
        let dy = g_rad.cos();
        let half_len_cm = (pb.width.min(pb.height) * 0.22).clamp(1.8, 8.0);
        let gx0 = to_svg_x(piece.offset_x + c.x - dx * half_len_cm);
        let gy0 = to_svg_y(piece.offset_y + c.y - dy * half_len_cm);
        let gx1 = to_svg_x(piece.offset_x + c.x + dx * half_len_cm);
        let gy1 = to_svg_y(piece.offset_y + c.y + dy * half_len_cm);
        let _ = writeln!(
            grain_svg,
            "    <line x1=\"{gx0:.3}\" y1=\"{gy0:.3}\" x2=\"{gx1:.3}\" y2=\"{gy1:.3}\" />"
        );

        let def_allow = get_piece_default_allowance_cm(project, piece);
        let allow_txt = if piece.side_seam_allowance_cm.is_empty() {
            format!("+{def_allow:.2} cm allowance")
        } else {
            format!("+{def_allow:.2} cm (custom sides)")
        };
        if pb.width < 12.0 {
            let _ = writeln!(
                labels_svg,
                "    <text x=\"{cx:.2}\" y=\"{:.2}\" text-anchor=\"middle\" font-size=\"2.4\" font-weight=\"bold\">{}</text>",
                cy - 2.2,
                xml_escape(&piece.name)
            );
            let _ = writeln!(
                labels_svg,
                "    <text x=\"{cx:.2}\" y=\"{:.2}\" text-anchor=\"middle\" font-size=\"2.1\">{:.1}x{:.1}cm (cut {:.1}x{:.1})</text>",
                cy + 1.8,
                pb.width,
                pb.height,
                cb.width,
                cb.height
            );
        } else {
            let _ = writeln!(
                labels_svg,
                "    <text x=\"{cx:.2}\" y=\"{:.2}\" text-anchor=\"middle\" font-weight=\"bold\">{}</text>",
                cy - 3.5,
                xml_escape(&piece.name)
            );
            let _ = writeln!(
                labels_svg,
                "    <text x=\"{cx:.2}\" y=\"{:.2}\" text-anchor=\"middle\">Sew: {:.1}x{:.1} cm | Cut: {:.1}x{:.1} cm ({allow_txt})</text>",
                cy + 2.5,
                pb.width,
                pb.height,
                cb.width,
                cb.height
            );
        }
    }

    // 7. 2D CAD Seam Pairing Guide (SEAM_GUIDE: color-coded sew edges,
    //    stitch-direction arrows, and in-piece seam IDs)
    let polyline_mid_tangent = |pts: &[Vec2], reverse: bool| -> (Vec2, Vec2) {
        if pts.len() < 2 {
            return (
                pts.first().copied().unwrap_or(Vec2::new(0.0, 0.0)),
                Vec2::new(1.0, 0.0),
            );
        }
        let total = polyline_length(pts);
        let half = total * 0.5;
        let mut acc = 0.0;
        for i in 0..pts.len() - 1 {
            let a = pts[i];
            let b = pts[i + 1];
            let seg = a.dist(b);
            if acc + seg >= half || i + 2 == pts.len() {
                let t = if seg > 1e-9 {
                    ((half - acc) / seg).clamp(0.0, 1.0)
                } else {
                    0.5
                };
                let mid = Vec2::new(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t);
                let dx = b.x - a.x;
                let dy = b.y - a.y;
                let d = dx.hypot(dy).max(1e-9);
                let dir = if reverse { -1.0 } else { 1.0 };
                return (mid, Vec2::new((dx / d) * dir, (dy / d) * dir));
            }
            acc += seg;
        }
        (pts[0], Vec2::new(1.0, 0.0))
    };

    for (si, seam) in project.seams.iter().enumerate() {
        let seam_tag = format!("S{}", si + 1);
        let resolved_constr = resolve_seam_construction(project, seam);
        let constr_tag = resolved_constr.badge_tag();
        let col = if seam.color.starts_with('#') {
            seam.color.as_str()
        } else {
            "#2563EB"
        };
        let short_name: String = seam
            .name
            .replace(" Seam", "")
            .replace(" Cylinder", " Cyl")
            .replace(" Pocket 3-Way", " 3-Way")
            .replace("Pocket Walls Hinge", "Wall Hinge")
            .chars()
            .take(18)
            .collect();

        for m in &seam.members {
            let Some(piece) = project.pieces.iter().find(|p| p.id == m.piece_id) else {
                continue;
            };
            let (pts, normal, length_cm, is_full_loop, is_hole): (
                Vec<Vec2>,
                Vec2,
                f64,
                bool,
                bool,
            ) = match m.kind {
                SeamMemberKind::Boundary => {
                    let Some(side_idx) = m.side_index else {
                        continue;
                    };
                    let Some(side) = get_boundary_sides(piece)
                        .into_iter()
                        .find(|s| s.side_index == side_idx)
                    else {
                        continue;
                    };
                    (
                        side.points,
                        side.normal,
                        side.length_cm,
                        side.is_full_loop,
                        side.hole_id.is_some(),
                    )
                }
                SeamMemberKind::Internal => {
                    let Some(lid) = m.internal_line_id.as_ref() else {
                        continue;
                    };
                    let Some(il) = piece.internal_lines.iter().find(|l| &l.id == lid) else {
                        continue;
                    };
                    let segs = get_internal_line_segments(il);
                    let Some(seg) = segs.get(m.side_index.unwrap_or(0)) else {
                        continue;
                    };
                    (
                        seg.points.clone(),
                        Vec2::new(0.0, 1.0),
                        seg.length_cm,
                        false,
                        false,
                    )
                }
            };
            if pts.len() < 2 {
                continue;
            }

            // Colored seam-line overlay styled by construction type:
            // - TopStitched: long-dash primary line + fine 3.5 mm inset parallel top-stitch track
            // - Reversed (No Top-Stitch): bold short-dot/dash line (single track)
            let mut d = String::new();
            for (i, p) in pts.iter().enumerate() {
                let sx = to_svg_x(piece.offset_x + p.x);
                let sy = to_svg_y(piece.offset_y + p.y);
                if i == 0 {
                    let _ = write!(d, "M {sx:.3} {sy:.3}");
                } else {
                    let _ = write!(d, " L {sx:.3} {sy:.3}");
                }
            }
            let (sw, dash) = match resolved_constr {
                SeamConstruction::Reversed => ("0.95", "1.8,1.8"),
                _ => ("0.70", "4.5,1.6"),
            };
            let _ = writeln!(
                seam_guide_svg,
                "    <path d=\"{d}\" fill=\"none\" stroke=\"{col}\" stroke-width=\"{sw}\" stroke-dasharray=\"{dash}\" />"
            );
            // Draw parallel inner top-stitch track (3.5 mm inside sew line) for TopStitched outer boundary seams
            if resolved_constr == SeamConstruction::TopStitched
                && m.kind == SeamMemberKind::Boundary
                && !is_hole
                && pts.len() >= 2
            {
                let inset_cm = 0.35;
                let mut d_ts = String::new();
                for i in 0..pts.len() {
                    let prev = pts[i.saturating_sub(1)];
                    let next = pts[(i + 1).min(pts.len() - 1)];
                    let tx = next.x - prev.x;
                    let ty = next.y - prev.y;
                    let tl = tx.hypot(ty).max(1e-9);
                    // CCW outer boundary -> inward normal is (-ty/tl, tx/tl)
                    let in_x = -ty / tl;
                    let in_y = tx / tl;
                    let sx = to_svg_x(piece.offset_x + pts[i].x + in_x * inset_cm);
                    let sy = to_svg_y(piece.offset_y + pts[i].y + in_y * inset_cm);
                    if i == 0 {
                        let _ = write!(d_ts, "M {sx:.3} {sy:.3}");
                    } else {
                        let _ = write!(d_ts, " L {sx:.3} {sy:.3}");
                    }
                }
                let _ = writeln!(
                    seam_guide_svg,
                    "    <path d=\"{d_ts}\" fill=\"none\" stroke=\"{col}\" stroke-width=\"0.35\" stroke-dasharray=\"2.2,1.6\" opacity=\"0.80\" />"
                );
            }

            // Stitch direction arrowhead centered at midpoint
            let (mid_local, tang_world) = polyline_mid_tangent(&pts, m.reverse);
            let mx = to_svg_x(piece.offset_x + mid_local.x);
            let my = to_svg_y(piece.offset_y + mid_local.y);

            // Convert world tangent & normal to SVG screen directions (SVG Y is inverted)
            let tx = tang_world.x;
            let ty = -tang_world.y;
            let px = -ty;
            let py = tx;
            let tip_x = mx + tx * 3.4;
            let tip_y = my + ty * 3.4;
            let base_x = mx - tx * 2.4;
            let base_y = my - ty * 2.4;
            let p1x = base_x + px * 2.1;
            let p1y = base_y + py * 2.1;
            let p2x = base_x - px * 2.1;
            let p2y = base_y - py * 2.1;
            let _ = writeln!(
                seam_guide_svg,
                "    <polygon points=\"{tip_x:.2},{tip_y:.2} {p1x:.2},{p1y:.2} {p2x:.2},{p2y:.2}\" fill=\"{col}\" stroke=\"none\" />"
            );

            // In-piece seam badge inset cleanly inside the sew line (stays on the cut piece!)
            // For full-loop circular caps, place the badge cleanly near the 12-o'clock inner rim
            // so it never collides with the centered piece caption.
            let (lx, ly, anchor) = if is_hole {
                let mut h_min_x = f64::INFINITY;
                let mut h_max_x = f64::NEG_INFINITY;
                let mut h_max_y = f64::NEG_INFINITY;
                for p in &pts {
                    h_min_x = h_min_x.min(p.x);
                    h_max_x = h_max_x.max(p.x);
                    h_max_y = h_max_y.max(p.y);
                }
                let cx = to_svg_x(piece.offset_x + 0.5 * (h_min_x + h_max_x));
                let top_y = to_svg_y(piece.offset_y + h_max_y + 0.55);
                (cx, top_y, "middle")
            } else if is_full_loop {
                let pb = get_piece_bounds(piece);
                let cx = to_svg_x(piece.offset_x + 0.5 * (pb.min_x + pb.max_x));
                let top_y = to_svg_y(piece.offset_y + pb.max_y - 2.4);
                (cx, top_y, "middle")
            } else {
                let inset_cm = if normal.x.abs() > 0.5 { 1.3 } else { 2.0 };
                let lx = to_svg_x(piece.offset_x + mid_local.x - normal.x * inset_cm);
                let ly = to_svg_y(piece.offset_y + mid_local.y - normal.y * inset_cm) + 1.0;
                let anchor = if normal.x < -0.5 {
                    "start"
                } else if normal.x > 0.5 {
                    "end"
                } else {
                    "middle"
                };
                (lx, ly, anchor)
            };
            let badge_txt = if length_cm >= 12.0 {
                format!("{seam_tag} [{constr_tag}] {short_name}")
            } else {
                format!("{seam_tag} [{constr_tag}]")
            };
            let _ = writeln!(
                seam_guide_svg,
                "    <text x=\"{lx:.2}\" y=\"{ly:.2}\" fill=\"{col}\" text-anchor=\"{anchor}\" font-family=\"monospace\" font-size=\"3.1\" font-weight=\"bold\">{}</text>",
                xml_escape(&badge_txt)
            );
        }
    }

    // 8. 1:1 Calibration Scale Bar (100 mm = 10.0 cm) in footer
    let bar_x0 = b.margin_mm;
    let bar_x1 = b.margin_mm + 100.0;
    let bar_y = b.height_mm - 10.0;
    let _ = writeln!(
        labels_svg,
        "    <line x1=\"{bar_x0:.2}\" y1=\"{bar_y:.2}\" x2=\"{bar_x1:.2}\" y2=\"{bar_y:.2}\" stroke=\"#111827\" stroke-width=\"0.6\" />"
    );
    let _ = writeln!(
        labels_svg,
        "    <line x1=\"{bar_x0:.2}\" y1=\"{:.2}\" x2=\"{bar_x0:.2}\" y2=\"{:.2}\" stroke=\"#111827\" stroke-width=\"0.6\" />",
        bar_y - 2.5,
        bar_y + 2.5
    );
    let _ = writeln!(
        labels_svg,
        "    <line x1=\"{bar_x1:.2}\" y1=\"{:.2}\" x2=\"{bar_x1:.2}\" y2=\"{:.2}\" stroke=\"#111827\" stroke-width=\"0.6\" />",
        bar_y - 2.5,
        bar_y + 2.5
    );
    let _ = writeln!(
        labels_svg,
        "    <text x=\"{:.2}\" y=\"{:.2}\" text-anchor=\"start\">100 mm (10.0 cm) 1:1 Scale Check — {} ({})</text>",
        bar_x0,
        bar_y - 3.5,
        xml_escape(&project.name),
        xml_escape(&project.material.name)
    );
    let _ = writeln!(
        labels_svg,
        "    <text x=\"{:.2}\" y=\"{:.2}\" text-anchor=\"start\" font-size=\"2.9\" fill=\"#475569\">Seam Key: [TS] Top-Stitch / Flat-Fell (double track) | [REV] Reversed / Inside-Out (NO top-stitch) | Dash-Dot = Fold / Joined Cloth</text>",
        bar_x0,
        bar_y + 5.5
    );

    format!(
        r##"<?xml version="1.0" encoding="UTF-8"?>
<!-- Pressure Pattern Lab 1:1 Plotter Export (Units: millimeters, 1 user unit = 1 mm) -->
<!-- Layers: CUT_OUTER (red solid), CUT_HOLES (red solid), SEW_LINE (blue dashed), FOLD_LINES (teal dash-dot), INTERNAL_SEW_LINES (magenta dashed), ALIGNMENT_NOTCHES (orange), SEAM_GUIDE (color-coded [TS] top-stitched vs [REV] reversed seams) -->
<svg xmlns="http://www.w3.org/2000/svg"
     width="{w:.3}mm" height="{h:.3}mm"
     viewBox="0 0 {w:.3} {h:.3}">
  <g id="CUT_OUTER" fill="none" stroke="#DC2626" stroke-width="0.40" stroke-linejoin="round">
{cut_outer_svg}  </g>
  <g id="CUT_HOLES" fill="none" stroke="#DC2626" stroke-width="0.40" stroke-linejoin="round">
{cut_holes_svg}  </g>
  <g id="SEW_LINE" fill="none" stroke="#2563EB" stroke-width="0.28" stroke-dasharray="2.5,1.5">
{sew_line_svg}  </g>
  <g id="SEAM_GUIDE" fill="none">
{seam_guide_svg}  </g>
  <g id="FOLD_LINES" fill="none" stroke="#0F766E" stroke-width="0.45" stroke-dasharray="7.0,2.5,1.5,2.5">
{fold_lines_svg}  </g>
  <g id="INTERNAL_SEW_LINES" fill="none" stroke="#DB2777" stroke-width="0.32" stroke-dasharray="2.0,1.5">
{internal_sew_svg}  </g>
  <g id="ALIGNMENT_NOTCHES" fill="none" stroke="#EA580C" stroke-width="0.35">
{notches_svg}  </g>
  <g id="GRAINLINES" fill="none" stroke="#0D9488" stroke-width="0.30">
{grain_svg}  </g>
  <g id="LABELS_AND_SCALE" fill="#1E293B" font-family="monospace" font-size="3.6">
{labels_svg}  </g>
</svg>
"##,
        w = b.width_mm,
        h = b.height_mm
    )
}

fn write_dxf_polyline(
    out: &mut String,
    layer: &str,
    pts_cm: &[Vec2],
    offset_x_cm: f64,
    offset_y_cm: f64,
    closed: bool,
) {
    if pts_cm.len() < 2 {
        return;
    }
    let n = pts_cm.len();
    let count = if closed { n } else { n - 1 };
    for i in 0..count {
        let a = pts_cm[i];
        let b = pts_cm[(i + 1) % n];
        let x1 = (offset_x_cm + a.x) * 10.0;
        let y1 = (offset_y_cm + a.y) * 10.0;
        let x2 = (offset_x_cm + b.x) * 10.0;
        let y2 = (offset_y_cm + b.y) * 10.0;
        let _ = write!(
            out,
            "0\nLINE\n8\n{layer}\n10\n{x1:.4}\n20\n{y1:.4}\n30\n0.0\n11\n{x2:.4}\n21\n{y2:.4}\n31\n0.0\n"
        );
    }
}

fn write_dxf_text(out: &mut String, layer: &str, x_mm: f64, y_mm: f64, height_mm: f64, text: &str) {
    let clean: String = text
        .chars()
        .map(|c| {
            if c.is_ascii() && c != '\n' && c != '\r' {
                c
            } else {
                ' '
            }
        })
        .collect();
    let _ = write!(
        out,
        "0\nTEXT\n8\n{layer}\n10\n{x_mm:.4}\n20\n{y_mm:.4}\n30\n0.0\n40\n{height_mm:.2}\n1\n{clean}\n"
    );
}

/// Export the project's 2D pattern pieces (with seam allowance cut lines, sew lines,
/// internal sew lines, fold/join lines, alignment notches, grainlines, seam construction tags,
/// and 1:1 scale bar) to an AutoCAD R12 (`AC1009`) ASCII DXF file in physical millimeters
/// (`1 DXF unit = 1 mm`).
///
/// Any seams marked `SeamConstruction::JoinedFold` are automatically merged non-destructively
/// into continuous cut pieces with fold/reference lines on the `FOLD_LINES` layer.
pub fn export_project_to_dxf(project: &InflatableProject) -> String {
    let fab = build_fabrication_project(project);
    export_prepared_project_to_dxf(&fab.project)
}

fn export_prepared_project_to_dxf(project: &InflatableProject) -> String {
    let b = compute_plot_bounds(project);
    let mut out = String::with_capacity(16_384);

    // HEADER section (AC1009 / AutoCAD R12, metric millimeters)
    let _ = write!(
        out,
        "0\nSECTION\n2\nHEADER\n9\n$ACADVER\n1\nAC1009\n9\n$INSUNITS\n70\n4\n9\n$MEASUREMENT\n70\n1\n0\nENDSEC\n"
    );

    // TABLES section with dedicated cutter/plotter layers
    let _ = write!(out, "0\nSECTION\n2\nTABLES\n0\nTABLE\n2\nLAYER\n70\n8\n");
    let layers = [
        ("CUT_OUTER", 1),    // Red: Outer cut boundary (with seam allowance)
        ("CUT_HOLES", 1),    // Red: Inner hole cut boundary
        ("SEW_LINE", 5),     // Blue: Original pattern sew/stitch line
        ("FOLD_LINES", 4),   // Cyan: Continuous fabric fold / joined seam reference lines
        ("INTERNAL_SEW", 6), // Magenta: Internal sew lines
        ("NOTCHES", 30),     // Orange: Tailor's alignment notches
        ("GRAINLINE", 3),    // Green: Fabric warp grain direction
        ("LABELS", 7),       // White/Black: Piece annotations, [TS]/[REV] tags & 100mm scale bar
    ];
    for (name, color) in layers {
        let _ = write!(
            out,
            "0\nLAYER\n2\n{name}\n70\n0\n62\n{color}\n6\nCONTINUOUS\n"
        );
    }
    let _ = write!(out, "0\nENDTAB\n0\nENDSEC\n");

    // ENTITIES section
    let _ = write!(out, "0\nSECTION\n2\nENTITIES\n");

    for piece in &project.pieces {
        let cut = compute_piece_cut_outline(piece, project);

        // 1. Outer Cut Line (CUT_OUTER)
        write_dxf_polyline(
            &mut out,
            "CUT_OUTER",
            &cut.outer_cut,
            piece.offset_x,
            piece.offset_y,
            true,
        );

        // 2. Outer Sew Line (SEW_LINE)
        let sew_pts: Vec<Vec2> = piece.vertices.iter().map(|v| Vec2::new(v.x, v.y)).collect();
        write_dxf_polyline(
            &mut out,
            "SEW_LINE",
            &sew_pts,
            piece.offset_x,
            piece.offset_y,
            true,
        );

        // 3. Hole Cut & Sew Lines
        if let Some(holes) = &piece.holes {
            for (hi, hole) in holes.iter().enumerate() {
                if let Some((_, h_cut)) = cut.hole_cuts.get(hi) {
                    write_dxf_polyline(
                        &mut out,
                        "CUT_HOLES",
                        h_cut,
                        piece.offset_x,
                        piece.offset_y,
                        true,
                    );
                }
                let h_sew: Vec<Vec2> = hole.vertices.iter().map(|v| Vec2::new(v.x, v.y)).collect();
                write_dxf_polyline(
                    &mut out,
                    "SEW_LINE",
                    &h_sew,
                    piece.offset_x,
                    piece.offset_y,
                    true,
                );
            }
        }

        // 4. Internal Sew Lines (INTERNAL_SEW) & Fold/Join Lines (FOLD_LINES)
        for iline in &piece.internal_lines {
            let layer = if iline.is_fold_line {
                "FOLD_LINES"
            } else {
                "INTERNAL_SEW"
            };
            write_dxf_polyline(
                &mut out,
                layer,
                &iline.points,
                piece.offset_x,
                piece.offset_y,
                iline.closed && iline.points.len() >= 3,
            );
            if iline.is_fold_line && iline.points.len() >= 2 {
                let mid = iline.points[iline.points.len() / 2];
                write_dxf_text(
                    &mut out,
                    "LABELS",
                    (piece.offset_x + mid.x) * 10.0,
                    (piece.offset_y + mid.y) * 10.0 + 2.0,
                    2.8,
                    &iline.name,
                );
            }
        }

        // 5. Alignment Notches (NOTCHES)
        for [p_sew, p_cut] in &cut.notches {
            write_dxf_polyline(
                &mut out,
                "NOTCHES",
                &[*p_sew, *p_cut],
                piece.offset_x,
                piece.offset_y,
                false,
            );
        }

        // 6. Grainline Arrow & Text Labels
        let pb = get_piece_bounds(piece);
        let cb = get_cut_outline_bounds(&cut);
        let c = piece_area_centroid(piece);
        let g_rad = piece.grain_angle_deg.unwrap_or(0.0).to_radians();
        let dx = -g_rad.sin();
        let dy = g_rad.cos();
        let half_len_cm = (pb.width.min(pb.height) * 0.22).clamp(1.8, 8.0);
        let g0 = Vec2::new(c.x - dx * half_len_cm, c.y - dy * half_len_cm);
        let g1 = Vec2::new(c.x + dx * half_len_cm, c.y + dy * half_len_cm);
        write_dxf_polyline(
            &mut out,
            "GRAINLINE",
            &[g0, g1],
            piece.offset_x,
            piece.offset_y,
            false,
        );

        let cx_mm = (piece.offset_x + c.x) * 10.0;
        let cy_mm = (piece.offset_y + c.y) * 10.0;
        let def_allow = get_piece_default_allowance_cm(project, piece);
        write_dxf_text(
            &mut out,
            "LABELS",
            cx_mm - 20.0,
            cy_mm + 2.0,
            4.0,
            &piece.name,
        );
        write_dxf_text(
            &mut out,
            "LABELS",
            cx_mm - 35.0,
            cy_mm - 4.0,
            3.0,
            &format!(
                "Sew {:.1}x{:.1}cm | Cut {:.1}x{:.1}cm (+{def_allow:.2}cm)",
                pb.width, pb.height, cb.width, cb.height
            ),
        );
    }

    // 6b. Seam construction tags ([TS] Top-Stitched vs [REV] Reversed / No Top-Stitch)
    for (si, seam) in project.seams.iter().enumerate() {
        let resolved = resolve_seam_construction(project, seam);
        let tag = format!("S{} [{}]", si + 1, resolved.badge_tag());
        for m in &seam.members {
            let Some(piece) = project.pieces.iter().find(|p| p.id == m.piece_id) else {
                continue;
            };
            if m.kind != SeamMemberKind::Boundary {
                continue;
            }
            let Some(side_idx) = m.side_index else {
                continue;
            };
            let Some(side) = get_boundary_sides(piece)
                .into_iter()
                .find(|s| s.side_index == side_idx)
            else {
                continue;
            };
            let inset = if side.is_full_loop { 0.0 } else { 1.4 };
            let lx = (piece.offset_x + side.midpoint.x - side.normal.x * inset) * 10.0;
            let ly = (piece.offset_y + side.midpoint.y - side.normal.y * inset) * 10.0;
            write_dxf_text(&mut out, "LABELS", lx, ly, 2.8, &tag);
        }
    }

    // 7. 100 mm (10.0 cm) 1:1 Calibration Scale Bar below pieces
    let scale_x_cm = b.min_x_cm;
    let scale_y_cm = b.min_y_cm - 4.0;
    write_dxf_polyline(
        &mut out,
        "LABELS",
        &[Vec2::new(0.0, 0.0), Vec2::new(10.0, 0.0)],
        scale_x_cm,
        scale_y_cm,
        false,
    );
    write_dxf_text(
        &mut out,
        "LABELS",
        scale_x_cm * 10.0,
        scale_y_cm * 10.0 - 5.0,
        3.5,
        &format!(
            "100 mm (10.0 cm) 1:1 Scale Check - {} | [TS]=Top-Stitch [REV]=Reversed(No TS) FOLD_LINES=Joined",
            project.name
        ),
    );

    let _ = write!(out, "0\nENDSEC\n0\nEOF\n");
    out
}

/// Writes a 1:1 plotter file (`.svg` or `.dxf`, determined by path extension) to disk.
/// Automatically joins any seams marked `SeamConstruction::JoinedFold` non-destructively.
pub fn save_plotter_file(path: &Path, project: &InflatableProject) -> Result<String, String> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("svg")
        .to_ascii_lowercase();
    let fab = build_fabrication_project(project);
    let (content, fmt_label) = if ext == "dxf" {
        (export_prepared_project_to_dxf(&fab.project), "DXF (1:1 mm)")
    } else {
        (export_prepared_project_to_svg(&fab.project), "SVG (1:1 mm)")
    };
    crate::model::storage::write_file_atomic(path, content.as_bytes())
        .map_err(|e| format!("Plot export write error: {e}"))?;
    let join_note = if fab.joined_count > 0 {
        format!(", {} joined seam(s) merged", fab.joined_count)
    } else {
        String::new()
    };
    let warn_note = if fab.warnings.is_empty() {
        String::new()
    } else {
        format!(" [{} warning(s)]", fab.warnings.len())
    };
    Ok(format!(
        "Exported {fmt_label} plot ({} pieces{join_note}, default +{:.2} cm allowance) to {}{warn_note}",
        fab.project.pieces.len(),
        fab.project.default_seam_allowance_cm,
        path.display()
    ))
}
