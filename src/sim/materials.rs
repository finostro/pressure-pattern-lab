use crate::model::fabrication::{effective_seam_break_n_per_cm, resolve_seam_construction};
use crate::model::types::{FabricMaterial, InflatableProject, SeamConstruction};
use crate::sim::mesher::SimMesh;

/// Solver-ready constants of one fabric. Index 0 of a `MaterialTable` is always `project.material`.
#[derive(Debug, Clone, Copy)]
pub struct MatParams {
    pub e_warp: f64,
    pub e_weft: f64,
    pub g_bias: f64,
    pub g_lock: f64,
    pub sin_lock: f64,
    /// Strain where the J-curve toe ends (warp / weft), and toe modulus fraction.
    pub warp_crimp: f64,
    pub weft_crimp: f64,
    pub toe_ratio: f64,
    /// Strip break strengths in N/cm.
    pub s_warp: f64,
    pub s_weft: f64,
    /// Base plain-seam break strength in N/cm.
    pub seam_break_n_per_cm: f64,
    pub gsm_kg: f64,
    /// Flexural rigidity (N·m) for curvature that bends warp / weft yarns.
    pub b_warp: f64,
    pub b_weft: f64,
    /// Seam opening stiffness per unit seam length (N/m² = (N/m)/m).
    pub seam_k_per_m: f64,
    /// Seam slip yield onset opening (m); 0.0 = linear elastic.
    pub seam_slip_gap_m: f64,
    /// Seam micro-leakage equivalent orifice area per meter of seam length (m²/m).
    pub seam_leak_m2_per_m: f64,
    /// Surface Coulomb friction coefficient μ (floor / press plate / contact).
    pub friction_mu: f64,
}

pub fn e_warp_of(m: &FabricMaterial) -> f64 {
    (m.tensile_stiffness_n_per_mm * 1000.0).max(15_000.0)
}

/// Physical cloth contact separation thickness (m) derived from `material.thickness_mm`
/// (`4 * t` = two fabric layers + crease/loft clearance, clamped to `[0.5 mm, 3.5 mm]` and `0.35 * avg_edge`).
pub fn contact_thickness_m(m: &FabricMaterial, avg_edge_m: f64) -> f64 {
    let phys = (m.thickness_mm * 1e-3 * 4.0).clamp(0.0005, 0.0035);
    phys.min((avg_edge_m * 0.35).max(1e-5))
}

fn bending_rigidity(e: f64, m: &FabricMaterial, factor: f64) -> f64 {
    let t_m = (m.thickness_mm * 1e-3).clamp(3e-5, 5e-3);
    (e * t_m * t_m / 11.0 * 0.20 * factor).max(2.0e-6 * factor)
}

impl MatParams {
    pub fn from_material(m: &FabricMaterial) -> Self {
        let e_warp = e_warp_of(m);
        Self {
            e_warp,
            e_weft: e_warp * m.weft_ratio(),
            g_bias: e_warp * m.bias_ratio(),
            g_lock: e_warp * 0.65,
            sin_lock: m.shear_lock().to_radians().sin(),
            warp_crimp: m.warp_crimp(),
            weft_crimp: m.weft_crimp(),
            toe_ratio: m.toe_ratio(),
            s_warp: m.cloth_break_strength_n_per_cm.max(1.0),
            s_weft: m.weft_break_strength(),
            seam_break_n_per_cm: m.seam_break_strength_n_per_cm.max(1.0),
            gsm_kg: (m.areal_density_gsm * 1e-3).max(0.04),
            b_warp: bending_rigidity(e_warp, m, m.bending_factor),
            b_weft: bending_rigidity(e_warp, m, m.weft_bending()),
            seam_k_per_m: m.seam_k_per_m(),
            seam_slip_gap_m: m.seam_slip_gap_m(),
            seam_leak_m2_per_m: m.seam_leak_area_m2_per_m(),
            friction_mu: m.friction_mu(),
        }
    }

    /// Strength-normalized load of a woven triangle from its weft (`n_u`), warp (`n_v`) and
    /// principal (`n_p`) tensions. Equals `n_p / S` when both directions share strength `S`.
    pub fn utilization(&self, n_u: f64, n_v: f64, n_p: f64) -> f64 {
        (n_v / self.s_warp)
            .max(n_u / self.s_weft)
            .max(n_p / self.s_warp.max(self.s_weft))
    }
}

/// Per-element material assignment shared by the CPU and GPU solvers.
pub struct MaterialTable {
    pub mats: Vec<MatParams>,
    pub tri_mat: Vec<u32>,
    pub edge_mat: Vec<u32>,
    /// Isotropic-mode edge stiffness multiplier (E_piece / E_project).
    pub edge_scale: Vec<f64>,
    /// Bending hinge stiffness multiplier (B_hinge / B_project_warp).
    pub hinge_scale: Vec<f64>,
    /// Real nodal fabric mass in kg.
    pub vert_true_mass: Vec<f64>,
    /// Per-vertex surface Coulomb friction coefficient μ from each vertex's piece material.
    pub vert_friction_mu: Vec<f64>,
    /// Per-piece-range material index (matches `mesh.piece_ranges`).
    pub range_mat: Vec<u32>,
    /// Per-stitch stiffness in N/m (`k_line * spacing_m * stiffness_scale`), resolution-independent.
    pub stitch_k: Vec<f64>,
    /// Per-stitch slip yield onset gap in meters (`0.0` = linear elastic).
    pub stitch_slip_gap: Vec<f64>,
    /// Per-stitch effective seam break strength in N/cm (`0.0` = `JoinedFold` continuous cloth,
    /// excluded from seam rip/slip/leak checks).
    pub stitch_break_n_per_cm: Vec<f64>,
    /// Per-stitch minimum adjacent cloth break strength in N/cm (warp/weft across both pieces),
    /// used when evaluating `JoinedFold` continuous-cloth folds in Tension / Safety Factor views.
    pub stitch_cloth_break_n_per_cm: Vec<f64>,
}

impl MaterialTable {
    pub fn build(project: &InflatableProject, mesh: &SimMesh) -> Self {
        let mut materials: Vec<&FabricMaterial> = vec![&project.material];
        let range_mat: Vec<u32> = mesh
            .piece_ranges
            .iter()
            .map(|r| {
                let Some(m) = project
                    .pieces
                    .get(r.piece_idx)
                    .and_then(|p| p.material_override.as_ref())
                else {
                    return 0;
                };
                if let Some(k) = materials.iter().position(|x| *x == m) {
                    k as u32
                } else {
                    materials.push(m);
                    (materials.len() - 1) as u32
                }
            })
            .collect();
        let mats: Vec<MatParams> = materials
            .iter()
            .map(|m| MatParams::from_material(m))
            .collect();
        let mat_of_range = |r: usize| range_mat.get(r).copied().unwrap_or(0) as usize;

        let tri_mat: Vec<u32> = mesh
            .tri_piece_idx
            .iter()
            .map(|&r| mat_of_range(r) as u32)
            .collect();

        let e_ref = mats[0].e_warp;
        let edge_mat: Vec<u32> = mesh
            .cloth_edges
            .iter()
            .map(|ed| mat_of_range(ed.piece_idx) as u32)
            .collect();
        let edge_scale = edge_mat
            .iter()
            .map(|&m| mats[m as usize].e_warp / e_ref)
            .collect();

        let grain: Vec<(f64, f64)> = mesh
            .piece_ranges
            .iter()
            .map(|r| {
                let g = project
                    .pieces
                    .get(r.piece_idx)
                    .and_then(|p| p.grain_angle_deg)
                    .unwrap_or(0.0)
                    .to_radians();
                (g.cos(), g.sin())
            })
            .collect();
        let uv = &mesh.rest_uv;
        // Hinge edge along weft (u) bends the warp yarns that cross it, and vice versa.
        let side_b = |a: usize, b: usize| -> f64 {
            let r = mesh.vert_piece_idx[a];
            let m = &mats[mat_of_range(r)];
            let (c, s) = grain.get(r).copied().unwrap_or((1.0, 0.0));
            let du0 = uv[b * 2] - uv[a * 2];
            let dv0 = uv[b * 2 + 1] - uv[a * 2 + 1];
            let du = du0 * c + dv0 * s;
            let dv = -du0 * s + dv0 * c;
            let l2 = du * du + dv * dv;
            if l2 < 1e-18 {
                return m.b_warp;
            }
            (m.b_warp * du * du + m.b_weft * dv * dv) / l2
        };
        let b_ref = mats[0].b_warp.max(1e-12);
        let hinge_scale = mesh
            .bending_pairs
            .iter()
            .map(|bp| {
                let b_a = side_b(bp.e0, bp.e1);
                let b = if bp.e0_b != bp.e0 || bp.e1_b != bp.e1 {
                    0.5 * (b_a + side_b(bp.e0_b, bp.e1_b))
                } else {
                    b_a
                };
                b / b_ref
            })
            .collect();

        let mut gsm_area = vec![0.0; mesh.num_vertices];
        let mut area = vec![0.0; mesh.num_vertices];
        for (t, &m) in tri_mat.iter().enumerate() {
            let a = mesh.tri_rest_area[t] / 3.0;
            for k in 0..3 {
                let v = mesh.triangles[t * 3 + k];
                gsm_area[v] += a * mats[m as usize].gsm_kg;
                area[v] += a;
            }
        }
        let vert_true_mass = (0..mesh.num_vertices)
            .map(|v| {
                let gsm = if area[v] > 0.0 {
                    gsm_area[v] / area[v]
                } else {
                    mats[0].gsm_kg
                };
                (mesh.vert_area[v].max(1e-5) * gsm).max(1e-6)
            })
            .collect();
        let vert_friction_mu = (0..mesh.num_vertices)
            .map(|v| mats[mat_of_range(mesh.vert_piece_idx[v])].friction_mu)
            .collect();

        let mut stitch_k = Vec::with_capacity(mesh.seam_stitches.len());
        let mut stitch_slip_gap = Vec::with_capacity(mesh.seam_stitches.len());
        let mut stitch_break_n_per_cm = Vec::with_capacity(mesh.seam_stitches.len());
        let mut stitch_cloth_break_n_per_cm = Vec::with_capacity(mesh.seam_stitches.len());
        let piece_mat_for_range = |r_idx: usize| -> &FabricMaterial {
            mesh.piece_ranges
                .get(r_idx)
                .and_then(|r| project.pieces.get(r.piece_idx))
                .and_then(|p| p.material_override.as_ref())
                .unwrap_or(&project.material)
        };
        for st in &mesh.seam_stitches {
            let ra = mesh.vert_piece_idx[st.v_a];
            let rb = mesh.vert_piece_idx[st.v_b];
            let ma = &mats[mat_of_range(ra)];
            let mb = &mats[mat_of_range(rb)];
            let resolved = project
                .seams
                .get(st.seam_idx)
                .map(|s| resolve_seam_construction(project, s))
                .unwrap_or(SeamConstruction::Reversed);

            let (k_st, slip, eff_break) = if resolved == SeamConstruction::JoinedFold {
                // Continuous cloth across a print-joined fold: rigid weld, zero seam slip,
                // excluded from sewn-seam rip checks (cloth membrane check still applies).
                let k_line = ma.seam_k_per_m.max(mb.seam_k_per_m).max(6.0e7);
                let k_st = (k_line * st.spacing_m.max(1e-4) * st.stiffness_scale.max(0.1)).max(1.0);
                (k_st, 0.0, 0.0)
            } else {
                let k_line = (2.0 * ma.seam_k_per_m * mb.seam_k_per_m)
                    / (ma.seam_k_per_m + mb.seam_k_per_m).max(1.0);
                let k_st = (k_line * st.spacing_m.max(1e-4) * st.stiffness_scale.max(0.1)).max(1.0);
                let slip = match (ma.seam_slip_gap_m > 0.0, mb.seam_slip_gap_m > 0.0) {
                    (true, true) => ma.seam_slip_gap_m.min(mb.seam_slip_gap_m),
                    (true, false) => ma.seam_slip_gap_m,
                    (false, true) => mb.seam_slip_gap_m,
                    (false, false) => 0.0,
                };
                let ba = effective_seam_break_n_per_cm(piece_mat_for_range(ra), resolved)
                    .unwrap_or(ma.seam_break_n_per_cm);
                let bb = effective_seam_break_n_per_cm(piece_mat_for_range(rb), resolved)
                    .unwrap_or(mb.seam_break_n_per_cm);
                (k_st, slip, ba.min(bb).max(1.0))
            };
            let cloth_brk = ma
                .s_warp
                .min(ma.s_weft)
                .min(mb.s_warp.min(mb.s_weft))
                .max(1.0);
            stitch_k.push(k_st);
            stitch_slip_gap.push(slip);
            stitch_break_n_per_cm.push(eff_break);
            stitch_cloth_break_n_per_cm.push(cloth_brk);
        }

        Self {
            mats,
            tri_mat,
            edge_mat,
            edge_scale,
            hinge_scale,
            vert_true_mass,
            vert_friction_mu,
            range_mat,
            stitch_k,
            stitch_slip_gap,
            stitch_break_n_per_cm,
            stitch_cloth_break_n_per_cm,
        }
    }

    pub fn is_uniform(&self) -> bool {
        self.mats.len() == 1
    }

    /// Equivalent leakage orifice diameter (m) for chamber `chamber_id` combining any chamber
    /// pinhole leak (`Chamber::leak_orifice_mm`) and exterior seam micro-leakage (`seam_leak_mm2_per_m`).
    pub fn chamber_leak_diam_m(
        &self,
        project: &InflatableProject,
        mesh: &SimMesh,
        chamber_id: i32,
    ) -> f64 {
        let mut area_m2 = 0.0_f64;
        if let Some(ch) = project.chambers.iter().find(|c| c.id == chamber_id)
            && let Some(d_mm) = ch.leak_orifice_mm
            && d_mm > 0.0
        {
            let d = d_mm * 1e-3;
            area_m2 += 0.25 * std::f64::consts::PI * d * d;
        }
        let touches_ext = |r_idx: usize| -> bool {
            mesh.piece_ranges.get(r_idx).is_some_and(|r| {
                (r.chamber_in == Some(chamber_id) && r.chamber_out.is_none())
                    || (r.chamber_out == Some(chamber_id) && r.chamber_in.is_none())
            })
        };
        for (s_idx, st) in mesh.seam_stitches.iter().enumerate() {
            if self
                .stitch_break_n_per_cm
                .get(s_idx)
                .copied()
                .unwrap_or(1.0)
                <= 0.0
            {
                continue; // JoinedFold continuous cloth has zero sewn-seam micro-leakage
            }
            let ra = mesh.vert_piece_idx[st.v_a];
            let rb = mesh.vert_piece_idx[st.v_b];
            if touches_ext(ra) || touches_ext(rb) {
                let ma = &self.mats[self.range_mat.get(ra).copied().unwrap_or(0) as usize];
                let mb = &self.mats[self.range_mat.get(rb).copied().unwrap_or(0) as usize];
                let leak_per_m = 0.5 * (ma.seam_leak_m2_per_m + mb.seam_leak_m2_per_m);
                if leak_per_m > 0.0 {
                    area_m2 += st.spacing_m * leak_per_m * st.stiffness_scale.max(0.1);
                }
            }
        }
        if area_m2 > 0.0 {
            (4.0 * area_m2 / std::f64::consts::PI).sqrt()
        } else {
            0.0
        }
    }

    /// Rest surface area (m²) of chamber `chamber_id` for physical V/A thermal relaxation `tau`.
    pub fn chamber_surface_area_m2(mesh: &SimMesh, chamber_id: i32) -> f64 {
        let Some(surf) = mesh
            .chamber_surfaces
            .iter()
            .find(|s| s.chamber_id == chamber_id)
        else {
            return 0.0;
        };
        surf.global_tri_indices
            .iter()
            .filter_map(|&ti| mesh.tri_rest_area.get(ti))
            .sum()
    }
}

/// Physical characteristic averaging radius (m) for mesh-independent failure metrics (~1.0–1.5 cm
/// gauge length: tent kernel FWHM = R = 1.5 cm matches real yarn/stitch load-sharing zones).
pub const FAILURE_CHAR_RADIUS_M: f64 = 0.015;

/// Precomputed rest-space area/length-weighted CSR averaging kernels for cloth vertices and seam
/// stitches, shared identically by CPU and GPU so safety factors converge across mesh resolutions.
pub struct FailureAvgKernel {
    pub cloth_offsets: Vec<u32>,
    pub cloth_nbrs: Vec<u32>,
    pub cloth_weights: Vec<f32>,
    pub seam_offsets: Vec<u32>,
    pub seam_nbrs: Vec<u32>,
    pub seam_weights: Vec<f32>,
}

impl FailureAvgKernel {
    pub fn build(mesh: &SimMesh) -> Self {
        use std::collections::HashMap;
        let r = FAILURE_CHAR_RADIUS_M;
        let r_sq = r * r;
        let inv_r = 1.0 / r;
        let n_v = mesh.num_vertices;
        let n_s = mesh.seam_stitches.len();

        // 1. Per-piece 2D rest-UV spatial grid for cloth characteristic-length area averaging
        let mut cloth_offsets = Vec::with_capacity(n_v + 1);
        let mut cloth_nbrs: Vec<u32> = Vec::with_capacity(n_v * 4);
        let mut cloth_weights: Vec<f32> = Vec::with_capacity(n_v * 4);
        cloth_offsets.push(0);

        let mut piece_grids: Vec<HashMap<(i32, i32), Vec<usize>>> = (0..mesh.piece_ranges.len())
            .map(|_| HashMap::new())
            .collect();
        for (p_idx, pr) in mesh.piece_ranges.iter().enumerate() {
            let grid = &mut piece_grids[p_idx];
            for v in pr.vert_start..pr.vert_end {
                let cx = (mesh.rest_uv[v * 2] * inv_r).floor() as i32;
                let cy = (mesh.rest_uv[v * 2 + 1] * inv_r).floor() as i32;
                grid.entry((cx, cy)).or_default().push(v);
            }
        }

        let mut cands: Vec<(f64, usize, f64)> = Vec::with_capacity(32);
        for v in 0..n_v {
            let p_idx = mesh.vert_piece_idx[v];
            let uv_x = mesh.rest_uv[v * 2];
            let uv_y = mesh.rest_uv[v * 2 + 1];
            let cx = (uv_x * inv_r).floor() as i32;
            let cy = (uv_y * inv_r).floor() as i32;
            cands.clear();
            if let Some(grid) = piece_grids.get(p_idx) {
                for dx in -1..=1 {
                    for dy in -1..=1 {
                        if let Some(bucket) = grid.get(&(cx + dx, cy + dy)) {
                            for &u in bucket {
                                let du = mesh.rest_uv[u * 2] - uv_x;
                                let dv = mesh.rest_uv[u * 2 + 1] - uv_y;
                                let d2 = du * du + dv * dv;
                                if d2 < r_sq {
                                    let d = d2.sqrt();
                                    let w = mesh.vert_area[u].max(1e-8) * (1.0 - d * inv_r);
                                    if w > 0.0 {
                                        cands.push((d, u, w));
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if cands.is_empty() {
                cloth_nbrs.push(v as u32);
                cloth_weights.push(1.0);
            } else {
                // Deterministic order & bounded degree on ultra-fine meshes
                if cands.len() > 64 {
                    cands.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
                    cands.truncate(64);
                } else {
                    cands.sort_unstable_by_key(|c| c.1);
                }
                let w_sum: f64 = cands.iter().map(|c| c.2).sum();
                let inv_sum = if w_sum > 0.0 { 1.0 / w_sum } else { 1.0 };
                for &(_, u, w) in &cands {
                    cloth_nbrs.push(u as u32);
                    cloth_weights.push((w * inv_sum) as f32);
                }
            }
            cloth_offsets.push(cloth_nbrs.len() as u32);
        }

        // 2. Per-(seam_idx, piece_a, piece_b) 1D rest-UV arc-length averaging along each seam
        let mut seam_groups: HashMap<(usize, usize, usize), Vec<usize>> = HashMap::new();
        for (s, st) in mesh.seam_stitches.iter().enumerate() {
            let key = (
                st.seam_idx,
                mesh.vert_piece_idx[st.v_a],
                mesh.vert_piece_idx[st.v_b],
            );
            seam_groups.entry(key).or_default().push(s);
        }

        let mut seam_offsets = Vec::with_capacity(n_s + 1);
        let mut seam_nbrs: Vec<u32> = Vec::with_capacity(n_s * 3);
        let mut seam_weights: Vec<f32> = Vec::with_capacity(n_s * 3);
        seam_offsets.push(0);

        for (s, st) in mesh.seam_stitches.iter().enumerate() {
            let key = (
                st.seam_idx,
                mesh.vert_piece_idx[st.v_a],
                mesh.vert_piece_idx[st.v_b],
            );
            let uv_x = mesh.rest_uv[st.v_a * 2];
            let uv_y = mesh.rest_uv[st.v_a * 2 + 1];
            cands.clear();
            if let Some(group) = seam_groups.get(&key) {
                for &j in group {
                    let st_j = &mesh.seam_stitches[j];
                    let du = mesh.rest_uv[st_j.v_a * 2] - uv_x;
                    let dv = mesh.rest_uv[st_j.v_a * 2 + 1] - uv_y;
                    let d2 = du * du + dv * dv;
                    if d2 < r_sq {
                        let d = d2.sqrt();
                        let w = st_j.spacing_m.max(1e-5) * (1.0 - d * inv_r);
                        if w > 0.0 {
                            cands.push((d, j, w));
                        }
                    }
                }
            }
            if cands.is_empty() {
                seam_nbrs.push(s as u32);
                seam_weights.push(1.0);
            } else {
                if cands.len() > 32 {
                    cands.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
                    cands.truncate(32);
                } else {
                    cands.sort_unstable_by_key(|c| c.1);
                }
                let w_sum: f64 = cands.iter().map(|c| c.2).sum();
                let inv_sum = if w_sum > 0.0 { 1.0 / w_sum } else { 1.0 };
                for &(_, j, w) in &cands {
                    seam_nbrs.push(j as u32);
                    seam_weights.push((w * inv_sum) as f32);
                }
            }
            seam_offsets.push(seam_nbrs.len() as u32);
        }

        Self {
            cloth_offsets,
            cloth_nbrs,
            cloth_weights,
            seam_offsets,
            seam_nbrs,
            seam_weights,
        }
    }

    /// Pack CSR `[offsets (n+1), nbrs (nnz), bitcast<u32>(weights) (nnz)]` for GPU upload.
    pub fn pack_cloth_u32(&self) -> Vec<u32> {
        let mut out = Vec::with_capacity(self.cloth_offsets.len() + self.cloth_nbrs.len() * 2);
        out.extend_from_slice(&self.cloth_offsets);
        out.extend_from_slice(&self.cloth_nbrs);
        out.extend(self.cloth_weights.iter().map(|w| w.to_bits()));
        if out.is_empty() {
            out.push(0);
        }
        out
    }

    pub fn pack_seam_u32(&self) -> Vec<u32> {
        let mut out = Vec::with_capacity(self.seam_offsets.len() + self.seam_nbrs.len() * 2);
        out.extend_from_slice(&self.seam_offsets);
        out.extend_from_slice(&self.seam_nbrs);
        out.extend(self.seam_weights.iter().map(|w| w.to_bits()));
        if out.is_empty() {
            out.push(0);
        }
        out
    }

    /// Evaluate area-averaged max cloth tension & utilization over the characteristic length.
    pub fn max_cloth_averaged(&self, vert_tens: &[f64], vert_util: &[f64]) -> (f64, f64) {
        let n_v = vert_tens.len();
        let mut max_t = 0.0_f64;
        let mut max_u = 0.0_f64;
        for i in 0..n_v {
            let s = self.cloth_offsets[i] as usize;
            let e = self.cloth_offsets[i + 1] as usize;
            let mut ts = 0.0_f64;
            let mut us = 0.0_f64;
            for k in s..e {
                let u = self.cloth_nbrs[k] as usize;
                let w = self.cloth_weights[k] as f64;
                ts += vert_tens[u] * w;
                us += vert_util[u] * w;
            }
            max_t = max_t.max(ts);
            max_u = max_u.max(us);
        }
        (max_t, max_u)
    }

    /// Evaluate length-averaged max seam tension over the characteristic length.
    pub fn max_seam_averaged(&self, stitch_tens: &[f64]) -> f64 {
        let n_s = stitch_tens.len();
        let mut max_st = 0.0_f64;
        for i in 0..n_s {
            let s = self.seam_offsets[i] as usize;
            let e = self.seam_offsets[i + 1] as usize;
            let mut ts = 0.0_f64;
            for k in s..e {
                let j = self.seam_nbrs[k] as usize;
                let w = self.seam_weights[k] as f64;
                ts += stitch_tens[j] * w;
            }
            max_st = max_st.max(ts);
        }
        max_st
    }

    /// Evaluate length-averaged and peak sewn-seam tension and strength utilization,
    /// excluding continuous-cloth `JoinedFold` stitches (`stitch_break[i] <= 0.0`).
    ///
    /// Returns `(avg_max_tens, avg_max_util, peak_tens, peak_util)`.
    pub fn max_seam_averaged_with_util(
        &self,
        stitch_tens: &[f64],
        stitch_break: &[f64],
    ) -> (f64, f64, f64, f64) {
        let n_s = stitch_tens.len();
        let mut avg_max_t = 0.0_f64;
        let mut avg_max_u = 0.0_f64;
        let mut peak_t = 0.0_f64;
        let mut peak_u = 0.0_f64;
        for i in 0..n_s {
            let brk = stitch_break.get(i).copied().unwrap_or(0.0);
            if brk <= 0.0 {
                continue;
            }
            let rt = stitch_tens[i].max(0.0);
            peak_t = peak_t.max(rt);
            peak_u = peak_u.max(rt / brk);

            let s = self.seam_offsets[i] as usize;
            let e = self.seam_offsets[i + 1] as usize;
            let mut ts = 0.0_f64;
            for k in s..e {
                let j = self.seam_nbrs[k] as usize;
                let w = self.seam_weights[k] as f64;
                ts += stitch_tens[j] * w;
            }
            avg_max_t = avg_max_t.max(ts);
            avg_max_u = avg_max_u.max(ts / brk);
        }
        (avg_max_t, avg_max_u, peak_t, peak_u)
    }
}
