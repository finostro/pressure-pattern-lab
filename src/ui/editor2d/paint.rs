use eframe::egui::{self, Color32, Pos2, Rect, Stroke, Vec2 as EguiVec2};

use crate::model::geometry::*;
use crate::model::types::*;
use crate::ui::colormap::{RIP_RGB, parse_hex_color32, safety_factor_rgb, scalar_to_rgb_with};
use crate::ui::editor2d::actions::compute_active_patch_preview;
use crate::ui::editor2d::canvas::{
    CanvasCtx, paint_clamped_pill, paint_dashed_segment, paint_dashed_segment_phase, paint_diamond,
    paint_filled_polygon, paint_polyline_direction_arrow,
};
use crate::ui::editor2d::hit_test::{
    EdgeHit, FrameHits, HoveredHandle, RESIZE_HANDLE_OFFSET_PX, resize_handle_positions,
};
use crate::ui::editor2d::snap::{SNAP_RADIUS_PX, SnapCtx, SnapGuide, apply_snap_local};
use crate::ui::editor2d::vertex::{vertex_group_bounds, vertex_group_gizmo_handles};
use crate::ui::editor2d::{Editor2DCache, EditorTool, PatternEditorState, PatternStressOverlay};
use crate::ui::icons::{self, IconKind};
use crate::ui::outcome::Selection;
use crate::ui::theme;
use crate::ui::viewport3d::{ColorMode3D, ISECT_BASE_RGB, ISECT_HIT_RGB};

fn paint_piece_stress_overlay(
    ctx: &CanvasCtx<'_>,
    piece: &PatternPiece,
    ov: &PatternStressOverlay<'_>,
) {
    let Some(range) = ov.mesh.piece_ranges.iter().find(|r| r.piece_id == piece.id) else {
        return;
    };
    let n_local = range.vert_end.saturating_sub(range.vert_start);
    if n_local < 3 || range.tri_end <= range.tri_start {
        return;
    }
    let snap = ov.snapshot;
    if snap.vert_strain_pct.len() < range.vert_end
        || snap.vert_tension_n_per_cm.len() < range.vert_end
        || snap.vert_util.len() < range.vert_end
    {
        return;
    }

    let mut mesh = egui::Mesh::default();
    mesh.vertices.reserve(n_local);
    mesh.indices.reserve((range.tri_end - range.tri_start) * 3);

    let high_strain = ov.high_strain_pct.max(1.0) as f32;
    let cloth_break = ov.cloth_break_n_per_cm.max(1.0) as f32;
    let effective_mode = match ov.color_mode {
        ColorMode3D::Chamber => ColorMode3D::SafetyFactor,
        other => other,
    };

    for vi in range.vert_start..range.vert_end {
        let u_cm = ov.mesh.rest_uv[vi * 2] * 100.0;
        let v_cm = ov.mesh.rest_uv[vi * 2 + 1] * 100.0;
        let pos = ctx.world_to_screen(piece.offset_x + u_cm, piece.offset_y + v_cm);
        let strain = snap.vert_strain_pct[vi];
        let tension = snap.vert_tension_n_per_cm[vi];
        let util = snap.vert_util[vi];
        let rgb = match effective_mode {
            ColorMode3D::Strain => scalar_to_rgb_with(strain / high_strain, ov.colormap),
            ColorMode3D::Tension => {
                if util >= 1.0 {
                    RIP_RGB
                } else {
                    scalar_to_rgb_with((tension / cloth_break).min(0.999), ov.colormap)
                }
            }
            ColorMode3D::SafetyFactor | ColorMode3D::Chamber => safety_factor_rgb(util),
            ColorMode3D::Intersections if snap.vert_isect.get(vi).copied().unwrap_or(false) => {
                ISECT_HIT_RGB
            }
            ColorMode3D::Intersections => ISECT_BASE_RGB,
        };
        let color = Color32::from_rgba_unmultiplied(
            (rgb[0].clamp(0.0, 1.0) * 255.0) as u8,
            (rgb[1].clamp(0.0, 1.0) * 255.0) as u8,
            (rgb[2].clamp(0.0, 1.0) * 255.0) as u8,
            215,
        );
        mesh.vertices.push(egui::epaint::Vertex {
            pos,
            uv: egui::epaint::WHITE_UV,
            color,
        });
    }

    for t in range.tri_start..range.tri_end {
        let i0 = ov.mesh.triangles[t * 3];
        let i1 = ov.mesh.triangles[t * 3 + 1];
        let i2 = ov.mesh.triangles[t * 3 + 2];
        if i0 >= range.vert_start
            && i0 < range.vert_end
            && i1 >= range.vert_start
            && i1 < range.vert_end
            && i2 >= range.vert_start
            && i2 < range.vert_end
        {
            mesh.indices.push((i0 - range.vert_start) as u32);
            mesh.indices.push((i1 - range.vert_start) as u32);
            mesh.indices.push((i2 - range.vert_start) as u32);
        }
    }

    if !mesh.indices.is_empty() {
        ctx.painter.add(egui::Shape::mesh(mesh));
    }
}

#[allow(clippy::too_many_arguments)]
pub fn paint_scene(
    ui: &egui::Ui,
    ctx: &CanvasCtx<'_>,
    project: &InflatableProject,
    cache: &Editor2DCache,
    selection: &Selection,
    highlighted_seam_id: Option<&str>,
    state: &PatternEditorState,
    hits: &FrameHits,
    hover_pos: Option<Pos2>,
    step_cm: f64,
    shift_down: bool,
    active_guides: &mut Vec<SnapGuide>,
    box_select_rect: Option<Rect>,
    hint_bar_bottom: f32,
    stress_overlay: Option<&PatternStressOverlay<'_>>,
) {
    let pal = ctx.palette;
    let time_s = ui.input(|i| i.time) as f32;
    let dash_phase = time_s * 24.0;
    if !state.pending_sew_members.is_empty() {
        ui.ctx().request_repaint();
    }

    let ortho_on = project.material.is_orthotropic();
    let effective_snap = project.snap_to_grid && !shift_down && project.grid_size_cm > 0.0;
    let effective_center_snap = state.snap_to_center && !shift_down;

    // 1. Draw all pattern pieces
    for piece in &project.pieces {
        let is_primary = selection.primary() == Some(piece.id.as_str());
        let is_selected = selection.is_selected(&piece.id);
        let is_hovered_piece = hits.piece_id.as_deref() == Some(piece.id.as_str())
            && !is_selected
            && state.drag.is_none();
        let is_divider = piece.chamber_in.is_some() && piece.chamber_out.is_some();
        let is_patch = piece.chamber_in.is_none() && piece.chamber_out.is_none();

        let fill_alpha = if is_primary {
            76
        } else if is_selected {
            64
        } else if is_hovered_piece {
            56
        } else {
            42
        };

        let chamber_col = if is_divider {
            Color32::from_rgba_unmultiplied(
                pal.divider_wall.r(),
                pal.divider_wall.g(),
                pal.divider_wall.b(),
                fill_alpha,
            )
        } else if is_patch {
            Color32::from_rgba_unmultiplied(
                pal.ok.r(),
                pal.ok.g(),
                pal.ok.b(),
                fill_alpha.saturating_sub(6),
            )
        } else {
            project
                .chambers
                .iter()
                .find(|c| Some(c.id) == piece.chamber_in || Some(c.id) == piece.chamber_out)
                .map(|c| parse_hex_color32(&c.color, fill_alpha))
                .unwrap_or_else(|| {
                    Color32::from_rgba_unmultiplied(
                        pal.piece_fill.r(),
                        pal.piece_fill.g(),
                        pal.piece_fill.b(),
                        fill_alpha,
                    )
                })
        };

        let screen_pts: Vec<Pos2> = piece
            .vertices
            .iter()
            .map(|v| ctx.world_to_screen(piece.offset_x + v.x, piece.offset_y + v.y))
            .collect();

        // Cut allowance band (real translucent alpha — no drafting-board bg-color hack! A1)
        let cut_outline = if project.show_seam_allowance {
            cache.cut_outlines.get(&piece.id)
        } else {
            None
        };
        if let Some(cut) = cut_outline
            && cut.has_allowance
            && cut.outer_cut.len() >= 3
        {
            let cut_screen_pts: Vec<Pos2> = cut
                .outer_cut
                .iter()
                .map(|p| ctx.world_to_screen(piece.offset_x + p.x, piece.offset_y + p.y))
                .collect();
            let band_alpha = if is_selected { 34 } else { 18 };
            let band_fill =
                Color32::from_rgba_unmultiplied(pal.ok.r(), pal.ok.g(), pal.ok.b(), band_alpha);
            paint_filled_polygon(ctx.painter, &cut_screen_pts, band_fill);

            let cut_stroke = Stroke::new(
                if is_selected { 1.75 } else { 1.25 },
                if is_selected {
                    pal.ok
                } else {
                    Color32::from_rgba_unmultiplied(pal.ok.r(), pal.ok.g(), pal.ok.b(), 175)
                },
            );
            let n_cut = cut_screen_pts.len();
            for i in 0..n_cut {
                paint_dashed_segment(
                    ctx.painter,
                    cut_screen_pts[i],
                    cut_screen_pts[(i + 1) % n_cut],
                    6.0,
                    4.0,
                    cut_stroke,
                );
            }

            // Alignment notches (high-contrast white/dark on selected so yellow isn't overloaded — A1)
            let notch_stroke = Stroke::new(
                if is_selected { 1.6 } else { 1.2 },
                if is_selected { pal.notch } else { pal.cut_line },
            );
            for [p_sew, p_cut] in &cut.notches {
                let s0 = ctx.world_to_screen(piece.offset_x + p_sew.x, piece.offset_y + p_sew.y);
                let s1 = ctx.world_to_screen(piece.offset_x + p_cut.x, piece.offset_y + p_cut.y);
                ctx.painter.line_segment([s0, s1], notch_stroke);
            }
        }

        // Piece interior fill (and optional live 3D stress/strain heatmap overlay)
        paint_filled_polygon(ctx.painter, &screen_pts, chamber_col);
        if state.show_stress_overlay
            && let Some(ov) = stress_overlay
        {
            paint_piece_stress_overlay(ctx, piece, ov);
        }

        // Cutout holes (real translucent dark/light hole fill, theme-aware — A1)
        if let Some(holes) = &piece.holes {
            for (hi, hole) in holes.iter().enumerate() {
                let hpts: Vec<Pos2> = hole
                    .vertices
                    .iter()
                    .map(|v| ctx.world_to_screen(piece.offset_x + v.x, piece.offset_y + v.y))
                    .collect();
                paint_filled_polygon(ctx.painter, &hpts, pal.hole_fill);
                for i in 0..hpts.len() {
                    ctx.painter.line_segment(
                        [hpts[i], hpts[(i + 1) % hpts.len()]],
                        Stroke::new(1.5, pal.hole_stroke),
                    );
                }
                if hole.symmetry_link.is_some() {
                    let hb = get_hole_bounds(hole);
                    let z = ctx.zoom as f64;
                    if hb.width * z >= 46.0 && hb.height * z >= 18.0 {
                        let hc = get_hole_centroid(hole);
                        let hcs = ctx.world_to_screen(piece.offset_x + hc.x, piece.offset_y + hc.y);
                        ctx.painter.text(
                            hcs,
                            egui::Align2::CENTER_CENTER,
                            "Linked",
                            theme::font_small(),
                            pal.curve_point,
                        );
                    }
                }
                if let Some(cut) = cut_outline
                    && let Some((_, h_cut)) = cut.hole_cuts.get(hi)
                    && h_cut.len() >= 3
                    && h_cut.len() == hole.vertices.len()
                {
                    let h_cut_s: Vec<Pos2> = h_cut
                        .iter()
                        .map(|p| ctx.world_to_screen(piece.offset_x + p.x, piece.offset_y + p.y))
                        .collect();
                    let hs = Stroke::new(
                        1.25,
                        Color32::from_rgba_unmultiplied(pal.ok.r(), pal.ok.g(), pal.ok.b(), 200),
                    );
                    for i in 0..h_cut_s.len() {
                        paint_dashed_segment(
                            ctx.painter,
                            h_cut_s[i],
                            h_cut_s[(i + 1) % h_cut_s.len()],
                            5.0,
                            3.5,
                            hs,
                        );
                    }
                }
            }
        }

        // Boundary sides (cached per revision — C2!)
        if let Some(sides) = cache.boundary_sides.get(&piece.id) {
            for side in sides {
                let spts: Vec<Pos2> = side
                    .points
                    .iter()
                    .map(|p| ctx.world_to_screen(piece.offset_x + p.x, piece.offset_y + p.y))
                    .collect();
                let pending_entry = state.pending_sew_members.iter().find(|m| {
                    m.piece_id == piece.id
                        && m.kind == SeamMemberKind::Boundary
                        && m.side_index == Some(side.side_index)
                });
                let is_hovered_edge = matches!(
                    &hits.edge,
                    Some(EdgeHit::Boundary { piece_id, side_index, .. })
                        if piece_id == &piece.id && *side_index == side.side_index
                );
                let hl_dir = cache
                    .hl_boundary
                    .get(&(piece.id.clone(), side.side_index))
                    .copied();

                if hl_dir.is_some() {
                    // Cyan glow underlay + solid cyan (A1)
                    let glow = Stroke::new(8.5, pal.seam_highlight_glow);
                    let solid = Stroke::new(3.8, pal.seam_highlight);
                    for w in spts.windows(2) {
                        ctx.painter.line_segment([w[0], w[1]], glow);
                        ctx.painter.line_segment([w[0], w[1]], solid);
                    }
                } else if pending_entry.is_some() {
                    // Animated dashed amber for pending sew (A1)
                    let dash_stroke = Stroke::new(3.5, pal.seam_pending);
                    for w in spts.windows(2) {
                        paint_dashed_segment_phase(
                            ctx.painter,
                            w[0],
                            w[1],
                            8.0,
                            4.5,
                            dash_phase,
                            dash_stroke,
                        );
                    }
                } else {
                    let seam_key = (piece.id.clone(), side.side_index);
                    let seam_constr = cache.side_seam_construction.get(&seam_key).copied();
                    let stroke = if is_hovered_edge {
                        Stroke::new(3.3, pal.accent)
                    } else if let Some(&sc) = cache.side_seam_color.get(&seam_key) {
                        let c = if seam_constr == Some(SeamConstruction::JoinedFold) {
                            Color32::from_rgb(13, 148, 136)
                        } else {
                            sc
                        };
                        Stroke::new(if is_selected { 2.8 } else { 2.2 }, c)
                    } else if is_primary {
                        Stroke::new(2.3, pal.piece_selected)
                    } else if is_selected {
                        Stroke::new(2.2, pal.piece_multi_selected)
                    } else if is_hovered_piece {
                        Stroke::new(2.1, pal.piece_hover)
                    } else {
                        Stroke::new(1.5, pal.piece_stroke)
                    };
                    match seam_constr {
                        Some(SeamConstruction::JoinedFold) if !is_hovered_edge => {
                            for w in spts.windows(2) {
                                paint_dashed_segment(ctx.painter, w[0], w[1], 7.0, 4.0, stroke);
                            }
                        }
                        Some(SeamConstruction::Reversed) if !is_hovered_edge => {
                            for w in spts.windows(2) {
                                paint_dashed_segment(ctx.painter, w[0], w[1], 3.5, 3.0, stroke);
                            }
                        }
                        _ => {
                            for w in spts.windows(2) {
                                ctx.painter.line_segment([w[0], w[1]], stroke);
                            }
                            // Subtle inner top-stitch parallel track for TopStitched outer edges
                            if seam_constr == Some(SeamConstruction::TopStitched)
                                && !is_hovered_edge
                                && side.hole_id.is_none()
                                && ctx.zoom >= 5.0
                                && side.points.len() >= 2
                            {
                                let ts_col = stroke.color.linear_multiply(0.75);
                                let ts_stroke = Stroke::new(1.1, ts_col);
                                let inset_cm = 0.35;
                                let ts_pts: Vec<Pos2> = (0..side.points.len())
                                    .map(|i| {
                                        let prev = side.points[i.saturating_sub(1)];
                                        let next = side.points[(i + 1).min(side.points.len() - 1)];
                                        let tx = next.x - prev.x;
                                        let ty = next.y - prev.y;
                                        let tl = tx.hypot(ty).max(1e-9);
                                        let in_x = -ty / tl;
                                        let in_y = tx / tl;
                                        ctx.world_to_screen(
                                            piece.offset_x + side.points[i].x + in_x * inset_cm,
                                            piece.offset_y + side.points[i].y + in_y * inset_cm,
                                        )
                                    })
                                    .collect();
                                for w in ts_pts.windows(2) {
                                    paint_dashed_segment(
                                        ctx.painter,
                                        w[0],
                                        w[1],
                                        4.0,
                                        3.0,
                                        ts_stroke,
                                    );
                                }
                            }
                        }
                    }
                }

                // Direction arrows
                if let Some(rev) = hl_dir {
                    paint_polyline_direction_arrow(ctx.painter, &spts, rev, pal.notch);
                } else if let Some(pm) = pending_entry {
                    paint_polyline_direction_arrow(ctx.painter, &spts, pm.reverse, pal.notch);
                } else if is_hovered_edge && state.tool == EditorTool::Sew {
                    let preview_rev = !state.pending_sew_members.is_empty();
                    paint_polyline_direction_arrow(
                        ctx.painter,
                        &spts,
                        preview_rev,
                        pal.accent_soft,
                    );
                }

                // Seam-only symmetry visual indicator badge at edge midpoint
                if cache
                    .side_seam_symmetry
                    .contains_key(&(piece.id.clone(), side.side_index))
                    && side.length_cm * (ctx.zoom as f64) > 22.0
                {
                    let sp_mid = ctx.world_to_screen(
                        piece.offset_x + side.midpoint.x,
                        piece.offset_y + side.midpoint.y,
                    );
                    let badge_r = Rect::from_center_size(sp_mid, EguiVec2::splat(14.0));
                    ctx.painter.rect(
                        badge_r,
                        3.0,
                        pal.pill_bg,
                        Stroke::new(1.0, pal.seam_sym_badge),
                        egui::StrokeKind::Inside,
                    );
                    icons::paint_icon(
                        ctx.painter,
                        badge_r.shrink(2.0),
                        IconKind::SeamSymmetry,
                        pal.seam_sym_badge,
                    );
                }

                // Side length labels with " cm" unit (E8) and >= 11 px font (A4)
                if (is_selected || is_hovered_edge) && side.length_cm * (ctx.zoom as f64) > 36.0 {
                    let side_allow = get_piece_side_allowance_cm(project, piece, side.side_index);
                    let label_offset = if project.show_seam_allowance {
                        2.0 + side_allow
                    } else {
                        2.0
                    };
                    let mp = ctx.world_to_screen(
                        piece.offset_x + side.midpoint.x + side.normal.x * label_offset,
                        piece.offset_y + side.midpoint.y + side.normal.y * label_offset,
                    );
                    let has_side_override =
                        piece.side_seam_allowance_cm.contains_key(&side.side_index);
                    let side_txt =
                        if project.show_seam_allowance && (has_side_override || is_hovered_edge) {
                            format!("{:.1} cm (+{:.1})", side.length_cm, side_allow)
                        } else {
                            format!("{:.1} cm", side.length_cm)
                        };
                    let txt_col = if is_hovered_edge {
                        pal.accent
                    } else if has_side_override {
                        pal.ok
                    } else {
                        pal.text_primary
                    };
                    ctx.painter.text(
                        mp,
                        egui::Align2::CENTER_CENTER,
                        side_txt,
                        theme::font_mono_small(),
                        txt_col,
                    );
                }
            }
        }

        // Internal sew lines & closed polygons
        for iline in &piece.internal_lines {
            let il_segs = get_internal_line_segments(iline);
            let mut last_stroke_col = pal.internal_line;
            for seg in &il_segs {
                let spts: Vec<Pos2> = seg
                    .points
                    .iter()
                    .map(|p| ctx.world_to_screen(piece.offset_x + p.x, piece.offset_y + p.y))
                    .collect();
                let seg_key = (piece.id.clone(), iline.id.clone(), seg.segment_index);
                let pending_entry = state.pending_sew_members.iter().find(|m| {
                    m.piece_id == piece.id
                        && m.kind == SeamMemberKind::Internal
                        && m.internal_line_id.as_deref() == Some(iline.id.as_str())
                        && m.side_index.unwrap_or(0) == seg.segment_index
                });
                let is_hovered_seg = matches!(
                    &hits.edge,
                    Some(EdgeHit::Internal { piece_id, line_id, segment_index, .. })
                        if piece_id == &piece.id
                            && line_id == &iline.id
                            && *segment_index == seg.segment_index
                );
                let hl_dir = cache.hl_internal.get(&seg_key).copied();

                if hl_dir.is_some() {
                    let glow = Stroke::new(8.5, pal.seam_highlight_glow);
                    let solid = Stroke::new(3.8, pal.seam_highlight);
                    for w in spts.windows(2) {
                        ctx.painter.line_segment([w[0], w[1]], glow);
                        ctx.painter.line_segment([w[0], w[1]], solid);
                    }
                    last_stroke_col = pal.seam_highlight;
                } else if pending_entry.is_some() {
                    let dash_stroke = Stroke::new(3.5, pal.seam_pending);
                    for w in spts.windows(2) {
                        paint_dashed_segment_phase(
                            ctx.painter,
                            w[0],
                            w[1],
                            8.0,
                            4.5,
                            dash_phase,
                            dash_stroke,
                        );
                    }
                    last_stroke_col = pal.seam_pending;
                } else {
                    let fold_col = Color32::from_rgb(15, 118, 110);
                    let stroke = if is_hovered_seg {
                        Stroke::new(3.3, pal.accent)
                    } else if iline.is_fold_line {
                        Stroke::new(2.0, fold_col)
                    } else if let Some(&sc) = cache.internal_seam_color.get(&seg_key) {
                        Stroke::new(2.6, sc)
                    } else {
                        Stroke::new(2.2, pal.internal_line)
                    };
                    last_stroke_col = stroke.color;
                    if iline.is_fold_line && !is_hovered_seg {
                        for w in spts.windows(2) {
                            paint_dashed_segment(ctx.painter, w[0], w[1], 9.0, 4.5, stroke);
                        }
                    } else {
                        for w in spts.windows(2) {
                            ctx.painter.line_segment([w[0], w[1]], stroke);
                        }
                    }
                }

                if cache.internal_seam_symmetry.contains_key(&seg_key)
                    && seg.length_cm * (ctx.zoom as f64) > 22.0
                {
                    let sp_mid = ctx.world_to_screen(
                        piece.offset_x + seg.midpoint.x,
                        piece.offset_y + seg.midpoint.y,
                    );
                    let badge_r = Rect::from_center_size(sp_mid, EguiVec2::splat(14.0));
                    ctx.painter.rect(
                        badge_r,
                        3.0,
                        pal.pill_bg,
                        Stroke::new(1.0, pal.seam_sym_badge),
                        egui::StrokeKind::Inside,
                    );
                    icons::paint_icon(
                        ctx.painter,
                        badge_r.shrink(2.0),
                        IconKind::SeamSymmetry,
                        pal.seam_sym_badge,
                    );
                }
                if (is_selected || iline.is_fold_line)
                    && spts.len() >= 2
                    && seg.length_cm * (ctx.zoom as f64) > 36.0
                {
                    let mp = ctx.world_to_screen(
                        piece.offset_x + seg.midpoint.x,
                        piece.offset_y + seg.midpoint.y,
                    ) + EguiVec2::new(0.0, -11.0);
                    let (lbl, col) = if iline.is_fold_line {
                        (
                            format!("FOLD ({:.1} cm)", seg.length_cm),
                            Color32::from_rgb(15, 118, 110),
                        )
                    } else {
                        (format!("{:.1} cm", seg.length_cm), pal.internal_line)
                    };
                    ctx.painter.text(
                        mp,
                        egui::Align2::CENTER_CENTER,
                        lbl,
                        theme::font_mono_small(),
                        col,
                    );
                }
                if let Some(rev) = hl_dir {
                    paint_polyline_direction_arrow(ctx.painter, &spts, rev, pal.notch);
                } else if let Some(pm) = pending_entry {
                    paint_polyline_direction_arrow(ctx.painter, &spts, pm.reverse, pal.notch);
                } else if is_hovered_seg && state.tool == EditorTool::Sew {
                    let preview_rev = !state.pending_sew_members.is_empty();
                    paint_polyline_direction_arrow(
                        ctx.painter,
                        &spts,
                        preview_rev,
                        pal.accent_soft,
                    );
                }
            }
            for (pi, p) in iline.points.iter().enumerate() {
                let pt = ctx.world_to_screen(piece.offset_x + p.x, piece.offset_y + p.y);
                let is_anchor = is_internal_point_anchor(iline, pi);
                if is_selected || state.tool == EditorTool::Vertex {
                    if is_anchor {
                        let r = Rect::from_center_size(pt, EguiVec2::splat(8.5));
                        ctx.painter.rect_filled(r, 1.5, pal.internal_line);
                        ctx.painter.rect_stroke(
                            r,
                            1.5,
                            Stroke::new(1.3, pal.vertex_stroke),
                            egui::StrokeKind::Middle,
                        );
                    } else {
                        // Violet diamond for curve points (A1)
                        paint_diamond(
                            ctx.painter,
                            pt,
                            5.2,
                            pal.curve_point,
                            Stroke::new(1.2, pal.vertex_stroke),
                        );
                    }
                } else if is_anchor {
                    ctx.painter.rect_filled(
                        Rect::from_center_size(pt, EguiVec2::splat(5.5)),
                        1.0,
                        last_stroke_col,
                    );
                } else {
                    paint_diamond(ctx.painter, pt, 3.5, pal.curve_point, Stroke::NONE);
                }
            }
        }

        // Self-symmetry axis lines
        let b = get_piece_bounds(piece);
        if let Some(sym) = piece.self_symmetry {
            let sym_color = pal.curve_point;
            if let Some(cx) = sym.x_coord() {
                let p0 = ctx.world_to_screen(piece.offset_x + cx, piece.offset_y + b.min_y - 3.0);
                let p1 = ctx.world_to_screen(piece.offset_x + cx, piece.offset_y + b.max_y + 3.0);
                paint_dashed_segment(ctx.painter, p0, p1, 6.0, 4.0, Stroke::new(1.5, sym_color));
            }
            if let Some(cy) = sym.y_coord() {
                let p0 = ctx.world_to_screen(piece.offset_x + b.min_x - 3.0, piece.offset_y + cy);
                let p1 = ctx.world_to_screen(piece.offset_x + b.max_x + 3.0, piece.offset_y + cy);
                paint_dashed_segment(ctx.painter, p0, p1, 6.0, 4.0, Stroke::new(1.5, sym_color));
            }
            if let (Some(cx), Some(cy)) = (sym.x_coord(), sym.y_coord()) {
                let center_s = ctx.world_to_screen(piece.offset_x + cx, piece.offset_y + cy);
                ctx.painter.circle_filled(center_s, 3.0, sym_color);
            }
        }

        // Warp grainline arrow
        let c = get_piece_centroid(piece);
        if ortho_on && b.width.min(b.height) > 4.0 {
            let g_rad = piece.grain_angle_deg.unwrap_or(0.0).to_radians();
            let dx = -g_rad.sin();
            let dy = g_rad.cos();
            let half_len = (b.width.min(b.height) * 0.22).clamp(2.5, 9.0);
            let a = ctx.world_to_screen(
                piece.offset_x + c.x - dx * half_len,
                piece.offset_y + c.y - dy * half_len,
            );
            let b_pt = ctx.world_to_screen(
                piece.offset_x + c.x + dx * half_len,
                piece.offset_y + c.y + dy * half_len,
            );
            let g_col = if piece.grain_angle_deg.unwrap_or(0.0).abs() > 0.5 {
                pal.snap_guide
            } else {
                Color32::from_rgba_unmultiplied(
                    pal.text_muted.r(),
                    pal.text_muted.g(),
                    pal.text_muted.b(),
                    135,
                )
            };
            ctx.painter.line_segment([a, b_pt], Stroke::new(1.4, g_col));
            let dir = (b_pt - a).normalized();
            let perp = EguiVec2::new(-dir.y, dir.x);
            let ah = 5.0;
            ctx.painter.line_segment(
                [b_pt, b_pt - dir * ah + perp * 3.0],
                Stroke::new(1.4, g_col),
            );
            ctx.painter.line_segment(
                [b_pt, b_pt - dir * ah - perp * 3.0],
                Stroke::new(1.4, g_col),
            );
            ctx.painter
                .line_segment([a, a + dir * ah + perp * 3.0], Stroke::new(1.4, g_col));
            ctx.painter
                .line_segment([a, a + dir * ah - perp * 3.0], Stroke::new(1.4, g_col));
        }

        // Level-of-detail piece labels (E8):
        // Hide below 60 px on-screen bbox, abbreviate below 120 px, full above 120 px.
        let px_w = (b.width as f32) * ctx.zoom;
        let px_h = (b.height as f32) * ctx.zoom;
        let min_dim = px_w.min(px_h);
        if px_w >= 60.0 && px_h >= 28.0 {
            let center_s = ctx.world_to_screen(piece.offset_x + c.x, piece.offset_y + c.y);
            if px_w < 120.0 || min_dim < 44.0 {
                // Abbreviated label only
                let short_name: String = if piece.name.chars().count() > 14 {
                    format!("{}…", piece.name.chars().take(13).collect::<String>())
                } else {
                    piece.name.clone()
                };
                ctx.painter.text(
                    center_s,
                    egui::Align2::CENTER_CENTER,
                    short_name,
                    theme::font_small(),
                    if is_selected {
                        pal.text_primary
                    } else {
                        pal.text_muted
                    },
                );
            } else {
                let mut subtitle = format!("{:.1}×{:.1} cm", b.width, b.height);
                if let Some(cut) = cut_outline
                    && cut.has_allowance
                {
                    let def_a = get_piece_default_allowance_cm(project, piece);
                    subtitle.push_str(&format!(" (+{def_a:.1} cut)"));
                }
                if piece.is_base == Some(true) {
                    subtitle.push_str(" · Base");
                }
                if is_divider {
                    subtitle.push_str(" · Wall");
                }
                if piece.symmetry_link.is_some() {
                    subtitle.push_str(" · Linked");
                }
                let gdeg = piece.grain_angle_deg.unwrap_or(0.0);
                if ortho_on && gdeg.abs() > 0.5 {
                    if (gdeg.abs() - 45.0).abs() < 0.5 {
                        subtitle.push_str(" · 45° Bias");
                    } else {
                        subtitle.push_str(&format!(" · {gdeg:.0}° Grain"));
                    }
                }
                ctx.painter.text(
                    center_s - EguiVec2::new(0.0, 8.0),
                    egui::Align2::CENTER_CENTER,
                    &piece.name,
                    theme::font_label(),
                    if is_selected {
                        pal.text_primary
                    } else {
                        pal.text_muted
                    },
                );
                ctx.painter.text(
                    center_s + EguiVec2::new(0.0, 8.0),
                    egui::Align2::CENTER_CENTER,
                    subtitle,
                    theme::font_mono_small(),
                    pal.text_weak,
                );
            }
        }

        // Mounted payload weights (orange theme color — A1)
        for w in &project.weights {
            if w.piece_id != piece.id {
                continue;
            }
            let is_w_selected = selection.weight_id.as_deref() == Some(w.id.as_str());
            let wp = ctx.world_to_screen(piece.offset_x + w.x, piece.offset_y + w.y);
            let pad_px = (w.radius_cm as f32 * ctx.zoom).max(6.0);
            let base_col = if w.enabled { pal.weight } else { pal.text_weak };
            let fill_col = Color32::from_rgba_unmultiplied(
                base_col.r(),
                base_col.g(),
                base_col.b(),
                if is_w_selected { 60 } else { 32 },
            );
            ctx.painter.circle_filled(wp, pad_px, fill_col);
            ctx.painter.circle_stroke(
                wp,
                pad_px,
                Stroke::new(if is_w_selected { 2.2 } else { 1.4 }, base_col),
            );
            ctx.painter.circle_filled(wp, 6.5, base_col);
            ctx.painter.circle_stroke(
                wp,
                6.5,
                Stroke::new(
                    1.5,
                    if is_w_selected {
                        pal.accent
                    } else {
                        pal.weight_stroke
                    },
                ),
            );
            ctx.painter.text(
                wp + EguiVec2::new(0.0, -15.0),
                egui::Align2::CENTER_CENTER,
                format!("{} ({:.1} kg)", w.name, w.mass_kg),
                theme::font_mono_small(),
                if w.enabled {
                    pal.weight
                } else {
                    pal.text_muted
                },
            );
        }

        // Vertex handles (in Vertex mode, show all pieces' vertices clearly; otherwise selected + hovered piece)
        let in_vertex_mode = state.tool == EditorTool::Vertex;
        if is_selected || is_hovered_piece || in_vertex_mode {
            let show_full = is_selected || in_vertex_mode;
            let alpha = if show_full { 255 } else { 160 };
            for v in &piece.vertices {
                let sp = ctx.world_to_screen(piece.offset_x + v.x, piece.offset_y + v.y);
                if v.is_anchor {
                    let r = Rect::from_center_size(
                        sp,
                        EguiVec2::splat(if show_full { 7.5 } else { 5.5 }),
                    );
                    ctx.painter.rect_filled(
                        r,
                        1.5,
                        Color32::from_rgba_unmultiplied(
                            pal.handle_fill.r(),
                            pal.handle_fill.g(),
                            pal.handle_fill.b(),
                            alpha,
                        ),
                    );
                    if show_full {
                        ctx.painter.rect_stroke(
                            r,
                            1.5,
                            Stroke::new(1.0, pal.handle_stroke),
                            egui::StrokeKind::Middle,
                        );
                    }
                } else {
                    // Violet diamond for curve vertices (A1)
                    paint_diamond(
                        ctx.painter,
                        sp,
                        if show_full { 5.0 } else { 3.8 },
                        Color32::from_rgba_unmultiplied(
                            pal.curve_point.r(),
                            pal.curve_point.g(),
                            pal.curve_point.b(),
                            alpha,
                        ),
                        Stroke::new(1.0, pal.vertex_stroke),
                    );
                }
            }
            if show_full && let Some(holes) = &piece.holes {
                for hole in holes {
                    for v in &hole.vertices {
                        let sp = ctx.world_to_screen(piece.offset_x + v.x, piece.offset_y + v.y);
                        if v.is_anchor {
                            let hr = Rect::from_center_size(sp, EguiVec2::splat(7.0));
                            ctx.painter.rect_filled(hr, 1.5, pal.hole_stroke);
                            ctx.painter.rect_stroke(
                                hr,
                                1.5,
                                Stroke::new(1.0, pal.vertex_stroke),
                                egui::StrokeKind::Middle,
                            );
                        } else {
                            paint_diamond(
                                ctx.painter,
                                sp,
                                4.5,
                                pal.curve_point,
                                Stroke::new(1.0, pal.hole_stroke),
                            );
                        }
                    }
                }
            }

            // Corner resize handles on primary selected piece (only when single selection)
            if is_primary && selection.len() <= 1 && state.tool == EditorTool::Select {
                let box_min =
                    ctx.world_to_screen(piece.offset_x + b.min_x, piece.offset_y + b.max_y);
                let box_max =
                    ctx.world_to_screen(piece.offset_x + b.max_x, piece.offset_y + b.min_y);
                let o = RESIZE_HANDLE_OFFSET_PX;
                let expanded_rect = Rect::from_min_max(
                    Pos2::new(box_min.x - o, box_min.y - o),
                    Pos2::new(box_max.x + o, box_max.y + o),
                );
                ctx.painter.rect_stroke(
                    expanded_rect,
                    0.0,
                    Stroke::new(
                        1.0,
                        Color32::from_rgba_unmultiplied(
                            pal.accent.r(),
                            pal.accent.g(),
                            pal.accent.b(),
                            85,
                        ),
                    ),
                    egui::StrokeKind::Middle,
                );
                for sp in resize_handle_positions(ctx.rect, ctx.pan, ctx.zoom, piece, &b) {
                    let hr = Rect::from_center_size(sp, EguiVec2::splat(8.0));
                    ctx.painter.rect_filled(hr, 1.5, pal.vertex_fill);
                    ctx.painter.rect_stroke(
                        hr,
                        1.5,
                        Stroke::new(1.5, pal.accent),
                        egui::StrokeKind::Middle,
                    );
                }
            }
        }
    }

    // Hover ring on active Select or Vertex handle (works for any piece — E2!)
    if matches!(state.tool, EditorTool::Select | EditorTool::Vertex)
        && state.drag.is_none()
        && let Some(hh) = &hits.handle
    {
        let (sp, ring_col) = match hh {
            HoveredHandle::OuterVertex { screen_pos, .. } => (*screen_pos, pal.accent),
            HoveredHandle::HoleVertex { screen_pos, .. } => (*screen_pos, pal.hole_stroke),
            HoveredHandle::InternalPoint { screen_pos, .. } => (*screen_pos, pal.internal_line),
            HoveredHandle::ResizeCorner { screen_pos, .. } => (*screen_pos, pal.piece_selected),
            HoveredHandle::Weight { screen_pos, .. } => (*screen_pos, pal.weight),
        };
        if state.tool == EditorTool::Select
            || !matches!(
                hh,
                HoveredHandle::ResizeCorner { .. } | HoveredHandle::Weight { .. }
            )
        {
            ctx.painter
                .circle_stroke(sp, 9.5, Stroke::new(2.0, ring_col));
            ctx.painter.circle_filled(
                sp,
                9.5,
                Color32::from_rgba_unmultiplied(ring_col.r(), ring_col.g(), ring_col.b(), 38),
            );
        }
    }

    // Selected vertices highlight & group transform gizmo in Vertex Mode
    if !state.selected_vertices.is_empty() {
        for vref in &state.selected_vertices {
            if let Some(w) = vref.world_pos(project) {
                let sp = ctx.world_to_screen(w.x, w.y);
                ctx.painter.circle_filled(
                    sp,
                    9.0,
                    Color32::from_rgba_unmultiplied(
                        pal.vertex_selected_fill.r(),
                        pal.vertex_selected_fill.g(),
                        pal.vertex_selected_fill.b(),
                        55,
                    ),
                );
                ctx.painter.circle_filled(sp, 5.2, pal.vertex_selected_fill);
                ctx.painter
                    .circle_stroke(sp, 5.2, Stroke::new(1.8, pal.vertex_selected_ring));
            }
        }

        if state.tool == EditorTool::Vertex
            && state.selected_vertices.len() >= 2
            && let Some(b) = vertex_group_bounds(project, &state.selected_vertices)
        {
            let (corners, rot_knob, box_rect) =
                vertex_group_gizmo_handles(ctx.rect, ctx.pan, ctx.zoom, &b);
            let box_stroke = Stroke::new(
                1.2,
                Color32::from_rgba_unmultiplied(
                    pal.accent.r(),
                    pal.accent.g(),
                    pal.accent.b(),
                    165,
                ),
            );
            // Dashed selection bounding box
            paint_dashed_segment(
                ctx.painter,
                box_rect.left_top(),
                box_rect.right_top(),
                5.0,
                4.0,
                box_stroke,
            );
            paint_dashed_segment(
                ctx.painter,
                box_rect.right_top(),
                box_rect.right_bottom(),
                5.0,
                4.0,
                box_stroke,
            );
            paint_dashed_segment(
                ctx.painter,
                box_rect.right_bottom(),
                box_rect.left_bottom(),
                5.0,
                4.0,
                box_stroke,
            );
            paint_dashed_segment(
                ctx.painter,
                box_rect.left_bottom(),
                box_rect.left_top(),
                5.0,
                4.0,
                box_stroke,
            );

            // Centroid crosshair
            let cs = ctx.world_to_screen(b.centroid.x, b.centroid.y);
            ctx.painter.line_segment(
                [cs - EguiVec2::new(6.0, 0.0), cs + EguiVec2::new(6.0, 0.0)],
                Stroke::new(1.3, pal.accent),
            );
            ctx.painter.line_segment(
                [cs - EguiVec2::new(0.0, 6.0), cs + EguiVec2::new(0.0, 6.0)],
                Stroke::new(1.3, pal.accent),
            );
            ctx.painter
                .circle_stroke(cs, 3.5, Stroke::new(1.2, pal.accent));

            // 4 corner scale handles
            for cpos in corners {
                let hr = Rect::from_center_size(cpos, EguiVec2::splat(8.5));
                ctx.painter.rect_filled(hr, 2.0, pal.vertex_fill);
                ctx.painter.rect_stroke(
                    hr,
                    2.0,
                    Stroke::new(1.6, pal.accent),
                    egui::StrokeKind::Middle,
                );
            }

            // Top rotation stem & circular rotation knob
            let top_mid = Pos2::new(box_rect.center().x, box_rect.min.y);
            ctx.painter
                .line_segment([top_mid, rot_knob], Stroke::new(1.4, pal.accent));
            ctx.painter.circle_filled(rot_knob, 5.2, pal.vertex_fill);
            ctx.painter
                .circle_stroke(rot_knob, 5.2, Stroke::new(1.8, pal.accent));
        }
    }

    // 2. Stitch connection links across pieces (uses cached boundary sides — C2)
    let member_screen_midpoint = |m: &SeamMember| -> Option<Pos2> {
        let piece = project.pieces.iter().find(|p| p.id == m.piece_id)?;
        match m.kind {
            SeamMemberKind::Boundary => {
                let si = m.side_index?;
                let side = cache
                    .boundary_sides
                    .get(&piece.id)?
                    .iter()
                    .find(|s| s.side_index == si)?;
                Some(ctx.world_to_screen(
                    piece.offset_x + side.midpoint.x,
                    piece.offset_y + side.midpoint.y,
                ))
            }
            SeamMemberKind::Internal => {
                let lid = m.internal_line_id.as_ref()?;
                let il = piece.internal_lines.iter().find(|l| &l.id == lid)?;
                let segs = get_internal_line_segments(il);
                let seg = segs.get(m.side_index.unwrap_or(0))?;
                Some(ctx.world_to_screen(
                    piece.offset_x + seg.midpoint.x,
                    piece.offset_y + seg.midpoint.y,
                ))
            }
        }
    };

    if state.show_stitch_links {
        for seam in &project.seams {
            let is_hl = highlighted_seam_id == Some(seam.id.as_str());
            let resolved_constr =
                crate::model::fabrication::resolve_seam_construction(project, seam);
            let mut mpts = Vec::with_capacity(seam.members.len());
            for m in &seam.members {
                if let Some(sp) = member_screen_midpoint(m) {
                    mpts.push(sp);
                }
            }
            if mpts.len() >= 2 {
                let col = if is_hl {
                    pal.seam_highlight
                } else if resolved_constr == SeamConstruction::JoinedFold {
                    Color32::from_rgba_unmultiplied(13, 148, 136, 190)
                } else {
                    parse_hex_color32(&seam.color, 130)
                };
                let stroke = Stroke::new(if is_hl { 2.2 } else { 1.3 }, col);
                let (dash, gap) = match resolved_constr {
                    SeamConstruction::JoinedFold => (8.0, 3.0),
                    SeamConstruction::Reversed => (2.5, 3.0),
                    _ => (4.5, 4.0),
                };
                for i in 1..mpts.len() {
                    paint_dashed_segment(ctx.painter, mpts[0], mpts[i], dash, gap, stroke);
                }
                for &sp in &mpts {
                    ctx.painter
                        .circle_filled(sp, if is_hl { 3.5 } else { 2.4 }, col);
                }
                if is_hl || resolved_constr != SeamConstruction::TopStitched {
                    let mid =
                        Pos2::new(0.5 * (mpts[0].x + mpts[1].x), 0.5 * (mpts[0].y + mpts[1].y));
                    let tag_col = match resolved_constr {
                        SeamConstruction::JoinedFold => Color32::from_rgb(13, 148, 136),
                        SeamConstruction::Reversed => pal.warn,
                        _ => col,
                    };
                    ctx.painter.text(
                        mid,
                        egui::Align2::CENTER_CENTER,
                        resolved_constr.badge_tag(),
                        theme::font_mono_small(),
                        tag_col,
                    );
                }
            }
        }
    }

    // Animated dashed amber link between pending sew edges
    if state.tool == EditorTool::Sew && state.pending_sew_members.len() >= 2 {
        let mut ppts = Vec::new();
        for m in &state.pending_sew_members {
            if let Some(sp) = member_screen_midpoint(m) {
                ppts.push(sp);
            }
        }
        let stroke = Stroke::new(2.0, pal.seam_pending);
        for w in ppts.windows(2) {
            paint_dashed_segment_phase(ctx.painter, w[0], w[1], 6.0, 4.0, dash_phase, stroke);
        }
    }

    // 3. In-progress internal sew line preview (using unified world snapping — E4)
    if state.tool == EditorTool::DrawInternalLine {
        if let Some(pid) = &state.drawing_internal_piece_id {
            if let Some(piece) = project.pieces.iter().find(|p| &p.id == pid) {
                let mut spts: Vec<Pos2> = state
                    .drawing_internal_points
                    .iter()
                    .map(|p| ctx.world_to_screen(piece.offset_x + p.x, piece.offset_y + p.y))
                    .collect();
                let mut hovering_close = false;
                if let Some(hp) = hover_pos {
                    if spts.len() >= 3 && spts[0].distance(hp) <= 10.0 {
                        hovering_close = true;
                        spts.push(spts[0]);
                    } else {
                        let w = ctx.screen_to_world(hp);
                        let local = Vec2::new(w.x - piece.offset_x, w.y - piece.offset_y);
                        let sctx = SnapCtx {
                            grid_enabled: effective_snap,
                            grid_size_cm: project.grid_size_cm,
                            center_enabled: effective_center_snap,
                            vertex_enabled: state.snap_to_vertices && !shift_down,
                            bypass: shift_down,
                            zoom_px_per_cm: ctx.zoom,
                            all_pieces: &project.pieces,
                            active_piece: Some(piece),
                            exclude_vertex: None,
                        };
                        let (snapped, _) = apply_snap_local(local, piece, &sctx, active_guides);
                        spts.push(ctx.world_to_screen(
                            piece.offset_x + snapped.x,
                            piece.offset_y + snapped.y,
                        ));
                    }
                }
                for w in spts.windows(2) {
                    ctx.painter
                        .line_segment([w[0], w[1]], Stroke::new(2.2, pal.internal_line_preview));
                }
                if hovering_close && let Some(&p0) = spts.first() {
                    ctx.painter
                        .circle_stroke(p0, 9.0, Stroke::new(2.0, pal.snap_guide));
                    ctx.painter.text(
                        p0 + EguiVec2::new(0.0, -16.0),
                        egui::Align2::CENTER_CENTER,
                        "Close Polygon",
                        theme::font_mono_small(),
                        pal.snap_guide,
                    );
                }
                for &pt in &spts {
                    ctx.painter.circle_filled(pt, 3.5, pal.vertex_fill);
                    ctx.painter
                        .circle_stroke(pt, 3.5, Stroke::new(1.2, pal.internal_line_preview));
                }
            }
        } else if let Some(hp) = hover_pos
            && let Some(pid) = &hits.piece_id
            && let Some(piece) = project.pieces.iter().find(|p| &p.id == pid)
        {
            let w = ctx.screen_to_world(hp);
            let local = Vec2::new(w.x - piece.offset_x, w.y - piece.offset_y);
            let sctx = SnapCtx {
                grid_enabled: effective_snap,
                grid_size_cm: project.grid_size_cm,
                center_enabled: effective_center_snap,
                vertex_enabled: state.snap_to_vertices && !shift_down,
                bypass: shift_down,
                zoom_px_per_cm: ctx.zoom,
                all_pieces: &project.pieces,
                active_piece: Some(piece),
                exclude_vertex: None,
            };
            let (snapped, _) = apply_snap_local(local, piece, &sctx, active_guides);
            let sp = ctx.world_to_screen(piece.offset_x + snapped.x, piece.offset_y + snapped.y);
            ctx.painter.circle_filled(sp, 4.5, pal.internal_line);
            ctx.painter
                .circle_stroke(sp, 4.5, Stroke::new(1.3, pal.vertex_stroke));
        }
    }

    // 4. Weight tool ghost preview + snap guides before clicking (E9!)
    if state.tool == EditorTool::MountWeight
        && let Some(hp) = hover_pos
        && let Some(pid) = &hits.piece_id
        && let Some(piece) = project.pieces.iter().find(|p| &p.id == pid)
    {
        let w = ctx.screen_to_world(hp);
        let local = Vec2::new(w.x - piece.offset_x, w.y - piece.offset_y);
        let sctx = SnapCtx {
            grid_enabled: effective_snap,
            grid_size_cm: project.grid_size_cm,
            center_enabled: effective_center_snap,
            vertex_enabled: state.snap_to_vertices && !shift_down,
            bypass: shift_down,
            zoom_px_per_cm: ctx.zoom,
            all_pieces: &project.pieces,
            active_piece: Some(piece),
            exclude_vertex: None,
        };
        let (snapped, tag) = apply_snap_local(local, piece, &sctx, active_guides);
        let sp = ctx.world_to_screen(piece.offset_x + snapped.x, piece.offset_y + snapped.y);
        let pad_px = (3.0_f32 * ctx.zoom).max(6.0);
        let ghost_col =
            Color32::from_rgba_unmultiplied(pal.weight.r(), pal.weight.g(), pal.weight.b(), 150);
        let ghost_fill =
            Color32::from_rgba_unmultiplied(pal.weight.r(), pal.weight.g(), pal.weight.b(), 28);
        ctx.painter.circle_filled(sp, pad_px, ghost_fill);
        ctx.painter
            .circle_stroke(sp, pad_px, Stroke::new(1.4, ghost_col));
        ctx.painter.circle_filled(sp, 5.5, ghost_col);
        let tag_str = tag.map(|t| format!(" · {}", t.label())).unwrap_or_default();
        paint_clamped_pill(
            ctx.painter,
            ctx.rect,
            sp + EguiVec2::new(10.0, -26.0),
            format!("+ Weight ({:.1}, {:.1}) cm{tag_str}", snapped.x, snapped.y),
            theme::font_mono_small(),
            pal.weight,
            pal.pill_bg,
            pal.pill_border,
        );
    }

    // 4b. Reinforcement Patch tool: editable handles on existing linked patch outlines + live placement ghost
    if state.tool == EditorTool::ReinforcementPatch {
        let mut hovering_linked_handle = false;
        for piece in &project.pieces {
            for iline in &piece.internal_lines {
                if crate::model::patch::find_patch_for_host_outline(project, &piece.id, &iline.id)
                    .is_none()
                {
                    continue;
                }
                for (pi, pt) in iline.points.iter().enumerate() {
                    let sp = ctx.world_to_screen(piece.offset_x + pt.x, piece.offset_y + pt.y);
                    let is_hov = matches!(
                        &hits.handle,
                        Some(HoveredHandle::InternalPoint { piece_id, line_id, pt_idx, .. })
                            if piece_id == &piece.id && line_id == &iline.id && *pt_idx == pi
                    );
                    if is_hov {
                        hovering_linked_handle = true;
                        ctx.painter.circle_filled(sp, 6.5, pal.ok);
                        ctx.painter
                            .circle_stroke(sp, 6.5, Stroke::new(1.8, pal.vertex_stroke));
                        paint_clamped_pill(
                            ctx.painter,
                            ctx.rect,
                            sp + EguiVec2::new(10.0, -24.0),
                            "Drag corner to reshape linked patch (2/3: Split/Curve)".to_string(),
                            theme::font_mono_small(),
                            pal.ok,
                            pal.pill_bg,
                            pal.pill_border,
                        );
                    } else {
                        ctx.painter.circle_filled(sp, 4.2, pal.vertex_fill);
                        ctx.painter.circle_stroke(sp, 4.2, Stroke::new(1.5, pal.ok));
                    }
                }
            }
        }

        if !hovering_linked_handle
            && state.drag.is_none()
            && let Some(hp) = hover_pos
            && let Some((preview, snap_tag)) = compute_active_patch_preview(
                project,
                &cache.boundary_sides,
                state,
                hits,
                ctx.rect,
                hp,
                shift_down,
                active_guides,
            )
        {
            for fp in &preview.footprints {
                let Some(host) = project.pieces.iter().find(|p| p.id == fp.piece_id) else {
                    continue;
                };
                let base_col = if fp.fits_inside { pal.ok } else { pal.warn };
                let fill_col =
                    Color32::from_rgba_unmultiplied(base_col.r(), base_col.g(), base_col.b(), 52);
                let stroke_col =
                    Color32::from_rgba_unmultiplied(base_col.r(), base_col.g(), base_col.b(), 235);
                let poly_s: Vec<Pos2> = fp
                    .outline
                    .iter()
                    .map(|p| ctx.world_to_screen(host.offset_x + p.x, host.offset_y + p.y))
                    .collect();
                if poly_s.len() >= 3 {
                    paint_filled_polygon(ctx.painter, &poly_s, fill_col);
                }
                for line in &fp.stitch_lines {
                    let spts: Vec<Pos2> = line
                        .iter()
                        .map(|p| ctx.world_to_screen(host.offset_x + p.x, host.offset_y + p.y))
                        .collect();
                    for w in spts.windows(2) {
                        paint_dashed_segment(
                            ctx.painter,
                            w[0],
                            w[1],
                            5.5,
                            3.5,
                            Stroke::new(2.0, stroke_col),
                        );
                    }
                }
            }
            let all_fit = preview.footprints.iter().all(|f| f.fits_inside);
            let snap_suffix = if snap_tag.is_empty() {
                String::new()
            } else {
                format!(" · {snap_tag}")
            };
            let warn_suffix = if all_fit { "" } else { " (clamped)" };
            let label = if let Some(sname) = &preview.seam_name {
                format!(
                    "Bridge '{}' · {:.1}×{:.1} cm · {}{snap_suffix}{warn_suffix}",
                    sname,
                    preview.effective_width_cm,
                    preview.effective_height_cm,
                    state.patch_spec.stitch.label(),
                )
            } else {
                let host_name = preview
                    .footprints
                    .first()
                    .and_then(|f| project.pieces.iter().find(|p| p.id == f.piece_id))
                    .map(|p| p.name.as_str())
                    .unwrap_or("piece");
                format!(
                    "Patch on '{}' · {:.1}×{:.1} cm · {}{snap_suffix}{warn_suffix}",
                    host_name,
                    preview.effective_width_cm,
                    preview.effective_height_cm,
                    state.patch_spec.stitch.label(),
                )
            };
            paint_clamped_pill(
                ctx.painter,
                ctx.rect,
                hp + EguiVec2::new(12.0, -28.0),
                label,
                theme::font_mono_small(),
                if all_fit { pal.ok } else { pal.warn },
                pal.pill_bg,
                pal.pill_border,
            );
        }
    }

    // 5. Split / Curve / Sew hover preview dot & dynamically sized clamped pill (E8)
    if matches!(
        state.tool,
        EditorTool::SplitEdge | EditorTool::AddCurvePoint | EditorTool::Sew
    ) && let Some(hit) = &hits.edge
    {
        paint_edge_hover_preview(ctx, project, cache, state.tool, hit, effective_center_snap);
    }

    // 6. Box selection rectangle (E5)
    if let Some(brect) = box_select_rect {
        ctx.painter.rect_filled(brect, 2.0, pal.box_select_fill);
        ctx.painter.rect_stroke(
            brect,
            2.0,
            Stroke::new(1.5, pal.box_select_stroke),
            egui::StrokeKind::Middle,
        );
    }

    // 7. Live drag / resize badge pill (positioned cleanly below the floating hint bar, dynamic width — E8)
    if let Some(label) = &state.live_resize_label {
        let top_y = (hint_bar_bottom + 6.0).max(ctx.rect.min.y + 12.0);
        paint_clamped_pill(
            ctx.painter,
            ctx.rect,
            Pos2::new(ctx.rect.min.x + 10.0, top_y),
            label.clone(),
            theme::font_mono_small(),
            pal.accent,
            pal.pill_bg,
            pal.pill_border,
        );
    }

    // 8. Bottom HUD pills: dynamically sized & stacked vertically if they would overlap (E8)
    let snap_txt = if effective_snap {
        format!(
            "Grid: {step_cm:.0} cm · Snap: {:.1} cm",
            project.grid_size_cm
        )
    } else if project.snap_to_grid && shift_down {
        format!("Grid: {step_cm:.0} cm · Snap bypassed (Shift)")
    } else {
        format!("Grid: {step_cm:.0} cm · Free")
    };
    let left_galley =
        ctx.painter
            .layout_no_wrap(snap_txt.clone(), theme::font_mono_small(), pal.text_muted);
    let left_w = left_galley.size().x + 16.0;
    let left_h = left_galley.size().y + 8.0;
    let left_y = ctx.rect.max.y - left_h - 6.0;
    let left_rect = paint_clamped_pill(
        ctx.painter,
        ctx.rect,
        Pos2::new(ctx.rect.min.x + 8.0, left_y),
        snap_txt,
        theme::font_mono_small(),
        pal.text_muted,
        pal.pill_bg,
        pal.pill_border,
    );

    if let Some(hp) = hover_pos {
        let w = ctx.screen_to_world(hp);
        let coord_txt = format!("X:{:6.1}  Y:{:6.1} cm", w.x, w.y);
        let rg =
            ctx.painter
                .layout_no_wrap(coord_txt.clone(), theme::font_mono_small(), pal.pill_text);
        let rw = rg.size().x + 16.0;
        let rh = rg.size().y + 8.0;
        let would_overlap = (ctx.rect.width() - 24.0) < (left_w + rw + 8.0);
        let right_pos = if would_overlap {
            Pos2::new(ctx.rect.min.x + 8.0, left_rect.min.y - rh - 4.0)
        } else {
            Pos2::new(ctx.rect.max.x - rw - 8.0, ctx.rect.max.y - rh - 6.0)
        };
        paint_clamped_pill(
            ctx.painter,
            ctx.rect,
            right_pos,
            coord_txt,
            theme::font_mono_small(),
            pal.pill_text,
            pal.pill_bg,
            pal.pill_border,
        );
    }
}

fn paint_edge_hover_preview(
    ctx: &CanvasCtx<'_>,
    project: &InflatableProject,
    cache: &Editor2DCache,
    tool: EditorTool,
    hit: &EdgeHit,
    effective_center_snap: bool,
) {
    let pal = ctx.palette;
    match hit {
        EdgeHit::Boundary {
            piece_id,
            side_index,
            frac,
            side_length_cm,
            proj_world,
            ..
        } => {
            let mut eff_frac = *frac;
            let mut eff_world = *proj_world;
            let mut snapped_mid = false;
            if effective_center_snap
                && matches!(tool, EditorTool::SplitEdge | EditorTool::AddCurvePoint)
                && ((eff_frac - 0.5).abs() * side_length_cm) * (ctx.zoom as f64)
                    <= SNAP_RADIUS_PX as f64
            {
                eff_frac = 0.5;
                snapped_mid = true;
                if let Some(piece) = project.pieces.iter().find(|p| p.id == *piece_id)
                    && let Some(side) = cache
                        .boundary_sides
                        .get(piece_id)
                        .and_then(|s| s.iter().find(|s| s.side_index == *side_index))
                {
                    let (mp, _) = point_along_side(side, 0.5);
                    eff_world = Vec2::new(piece.offset_x + mp.x, piece.offset_y + mp.y);
                }
            }
            let sp = ctx.world_to_screen(eff_world.x, eff_world.y);
            let (lbl, col) = match tool {
                EditorTool::SplitEdge | EditorTool::AddCurvePoint => {
                    let col = if snapped_mid {
                        pal.snap_guide
                    } else if tool == EditorTool::SplitEdge {
                        pal.weight
                    } else {
                        pal.curve_point
                    };
                    if snapped_mid {
                        ctx.painter.circle_stroke(sp, 9.0, Stroke::new(1.5, col));
                    }
                    if tool == EditorTool::AddCurvePoint {
                        paint_diamond(
                            ctx.painter,
                            sp,
                            5.5,
                            col,
                            Stroke::new(1.5, pal.vertex_stroke),
                        );
                    } else {
                        ctx.painter.circle_filled(sp, 5.0, col);
                        ctx.painter
                            .circle_stroke(sp, 5.0, Stroke::new(1.5, pal.vertex_stroke));
                    }
                    let l1 = side_length_cm * eff_frac;
                    let l2 = side_length_cm * (1.0 - eff_frac);
                    let lbl = match (tool, snapped_mid) {
                        (EditorTool::SplitEdge, true) => format!("Split MID: {l1:.1} | {l2:.1} cm"),
                        (EditorTool::SplitEdge, false) => format!("Split: {l1:.1} | {l2:.1} cm"),
                        (_, true) => format!("Curve MID @ {l1:.1} cm"),
                        (_, false) => format!("Curve pt @ {l1:.1} cm"),
                    };
                    (lbl, col)
                }
                EditorTool::Sew => (
                    format!("Edge #{side_index}: {side_length_cm:.1} cm"),
                    pal.accent,
                ),
                _ => return,
            };
            paint_clamped_pill(
                ctx.painter,
                ctx.rect,
                sp + EguiVec2::new(10.0, -26.0),
                lbl,
                theme::font_mono_small(),
                col,
                pal.pill_bg,
                pal.pill_border,
            );
        }
        EdgeHit::Internal {
            piece_id,
            line_id,
            segment_index,
            frac,
            line_length_cm,
            proj_world,
            ..
        } => {
            let mut eff_frac = *frac;
            let mut eff_world = *proj_world;
            let mut snapped_mid = false;
            if effective_center_snap
                && matches!(tool, EditorTool::SplitEdge | EditorTool::AddCurvePoint)
                && ((eff_frac - 0.5).abs() * line_length_cm) * (ctx.zoom as f64)
                    <= SNAP_RADIUS_PX as f64
            {
                eff_frac = 0.5;
                snapped_mid = true;
                if let Some(piece) = project.pieces.iter().find(|p| p.id == *piece_id)
                    && let Some(il) = piece.internal_lines.iter().find(|l| l.id == *line_id)
                    && let Some(seg) = get_internal_line_segments(il).get(*segment_index)
                {
                    let (mp, _) = point_along_internal_segment(seg, 0.5);
                    eff_world = Vec2::new(piece.offset_x + mp.x, piece.offset_y + mp.y);
                }
            }
            let sp = ctx.world_to_screen(eff_world.x, eff_world.y);
            let (lbl, col) = match tool {
                EditorTool::SplitEdge | EditorTool::AddCurvePoint => {
                    let col = if snapped_mid {
                        pal.snap_guide
                    } else if tool == EditorTool::SplitEdge {
                        pal.weight
                    } else {
                        pal.curve_point
                    };
                    if snapped_mid {
                        ctx.painter.circle_stroke(sp, 9.0, Stroke::new(1.5, col));
                    }
                    ctx.painter.circle_filled(sp, 5.0, col);
                    ctx.painter
                        .circle_stroke(sp, 5.0, Stroke::new(1.5, pal.vertex_stroke));
                    let l1 = line_length_cm * eff_frac;
                    let l2 = line_length_cm * (1.0 - eff_frac);
                    let lbl = match (tool, snapped_mid) {
                        (EditorTool::SplitEdge, true) => format!("Split MID: {l1:.1} | {l2:.1} cm"),
                        (EditorTool::SplitEdge, false) => format!("Split: {l1:.1} | {l2:.1} cm"),
                        (_, true) => format!("Curve MID @ {l1:.1} cm"),
                        (_, false) => format!("Curve pt @ {l1:.1} cm"),
                    };
                    (lbl, col)
                }
                _ => (
                    format!("Internal #{segment_index}: {line_length_cm:.1} cm"),
                    pal.internal_line,
                ),
            };
            paint_clamped_pill(
                ctx.painter,
                ctx.rect,
                sp + EguiVec2::new(10.0, -26.0),
                lbl,
                theme::font_mono_small(),
                col,
                pal.pill_bg,
                pal.pill_border,
            );
        }
    }
}
