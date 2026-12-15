use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Vec2 {
    pub x: f64,
    pub y: f64,
}

impl Vec2 {
    pub const fn new(x: f64, y: f64) -> Self {
        Self { x, y }
    }
    pub fn dist(self, other: Self) -> f64 {
        (self.x - other.x).hypot(self.y - other.y)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FabricMaterial {
    pub id: String,
    pub name: String,
    pub description: String,
    /// In-plane warp membrane stiffness E_warp * t in N/mm (typical woven denim ~140 N/mm)
    pub tensile_stiffness_n_per_mm: f64,
    /// Areal density in g/m^2
    pub areal_density_gsm: f64,
    /// Fabric thickness in mm
    pub thickness_mm: f64,
    /// Seam break strength in N/cm (typical lockstitch denim seam ~190 N/cm)
    pub seam_break_strength_n_per_cm: f64,
    /// Ultimate cloth membrane tensile break strength in N/cm
    pub cloth_break_strength_n_per_cm: f64,
    /// Reference high-strain threshold in % for strain colormap
    pub high_strain_pct: f64,
    /// Relative bending stiffness factor (0 = pure membrane, 1 = stiff canvas)
    pub bending_factor: f64,
    /// Enable orthotropic woven cloth model (stiff warp/weft yarns + stretchy 45° diagonal bias)
    #[serde(default = "default_true_opt")]
    pub orthotropic_enabled: Option<bool>,
    /// Weft tensile stiffness as a fraction of warp stiffness (0.75–1.0 for woven cloth)
    #[serde(default)]
    pub weft_stiffness_ratio: Option<f64>,
    /// Diagonal bias shear stiffness G_bias / E_warp (0.05–0.20 = stretchy woven bias; 0.50 = isotropic)
    #[serde(default)]
    pub bias_shear_ratio: Option<f64>,
    /// Weave trellis locking angle in degrees (typically 30°–42°) where scissoring yarns jam
    #[serde(default)]
    pub shear_lock_deg: Option<f64>,
    /// Fabric-on-fabric Coulomb friction coefficient μ (0.15 = slick silnylon, 0.45 = cotton denim)
    #[serde(default)]
    pub contact_friction: Option<f64>,
    /// Weft strip break strength in N/cm (defaults to `cloth_break_strength_n_per_cm`, which is warp)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weft_break_strength_n_per_cm: Option<f64>,
    /// Weft bending factor (defaults to `bending_factor`, which is warp)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weft_bending_factor: Option<f64>,
    /// J-curve crimp (toe) region extent in % strain along warp; 0 = linear
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub warp_crimp_pct: Option<f64>,
    /// J-curve crimp (toe) region extent in % strain along weft; 0 = linear
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weft_crimp_pct: Option<f64>,
    /// Toe-region modulus as a fraction of the yarn modulus (1.0 = linear)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub toe_stiffness_ratio: Option<f64>,
    /// Seam opening stiffness per unit seam length in (N/cm)/mm; None = rigid watertight weld (600 (N/cm)/mm = 6e7 N/m²)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seam_stiffness_n_per_cm_per_mm: Option<f64>,
    /// Seam-slip yield onset tension in N/cm (above this, seam compliance softens to 0.15× stiffness); None = linear elastic
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seam_slip_n_per_cm: Option<f64>,
    /// Seam micro-leakage equivalent orifice area per meter of seam length (mm²/m); None = airtight
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seam_leak_mm2_per_m: Option<f64>,
}

fn default_true_opt() -> Option<bool> {
    Some(true)
}

impl FabricMaterial {
    pub fn is_orthotropic(&self) -> bool {
        self.orthotropic_enabled.unwrap_or(true)
    }
    pub fn weft_ratio(&self) -> f64 {
        self.weft_stiffness_ratio.unwrap_or(0.92).clamp(0.25, 1.5)
    }
    pub fn bias_ratio(&self) -> f64 {
        self.bias_shear_ratio.unwrap_or(0.14).clamp(0.015, 0.60)
    }
    pub fn shear_lock(&self) -> f64 {
        self.shear_lock_deg.unwrap_or(35.0).clamp(12.0, 65.0)
    }
    pub fn weft_break_strength(&self) -> f64 {
        self.weft_break_strength_n_per_cm
            .unwrap_or(self.cloth_break_strength_n_per_cm)
            .max(1.0)
    }
    pub fn weft_bending(&self) -> f64 {
        self.weft_bending_factor
            .unwrap_or(self.bending_factor)
            .max(0.0)
    }
    pub fn warp_crimp(&self) -> f64 {
        self.warp_crimp_pct.unwrap_or(0.0).clamp(0.0, 20.0) * 0.01
    }
    pub fn weft_crimp(&self) -> f64 {
        self.weft_crimp_pct.unwrap_or(0.0).clamp(0.0, 20.0) * 0.01
    }
    pub fn toe_ratio(&self) -> f64 {
        self.toe_stiffness_ratio.unwrap_or(1.0).clamp(0.02, 1.0)
    }
    /// Seam line stiffness in N/m² (`1 (N/cm)/mm = 1e5 N/m²`). Default 600 (N/cm)/mm = 6e7 N/m².
    pub fn seam_k_per_m(&self) -> f64 {
        self.seam_stiffness_n_per_cm_per_mm
            .unwrap_or(600.0)
            .clamp(0.5, 50_000.0)
            * 1.0e5
    }
    /// Seam slip onset opening in meters (`0.0` = purely elastic).
    pub fn seam_slip_gap_m(&self) -> f64 {
        match self.seam_slip_n_per_cm {
            Some(t) if t > 0.0 => (t * 100.0) / self.seam_k_per_m(),
            _ => 0.0,
        }
    }
    /// Equivalent seam leakage orifice area per meter of seam length (m²/m).
    pub fn seam_leak_area_m2_per_m(&self) -> f64 {
        self.seam_leak_mm2_per_m.unwrap_or(0.0).max(0.0) * 1.0e-6
    }
    pub fn friction_mu(&self) -> f64 {
        if let Some(mu) = self.contact_friction {
            return mu.clamp(0.0, 1.5);
        }
        if self.id.contains("silnylon") {
            0.18
        } else if self.id.contains("ripstop") {
            0.28
        } else if self.id.contains("tpu") {
            0.36
        } else if self.id.contains("rubber") {
            1.1
        } else {
            0.42
        }
    }
}

pub fn fabric_presets() -> Vec<FabricMaterial> {
    vec![
        FabricMaterial {
            id: "denim-12oz".into(),
            name: "Denim (12 oz)".into(),
            description: "Non-stretch 3/1 cotton twill (~405 gsm) sewable on a household machine; ISO 13934-1 strip ~125 N/cm, lockstitch seam ~75 N/cm".into(),
            tensile_stiffness_n_per_mm: 140.0,
            areal_density_gsm: 405.0,
            thickness_mm: 0.85,
            seam_break_strength_n_per_cm: 75.0,
            cloth_break_strength_n_per_cm: 125.0,
            high_strain_pct: 4.0,
            bending_factor: 0.35,
            orthotropic_enabled: Some(true),
            weft_stiffness_ratio: Some(0.80),
            bias_shear_ratio: Some(0.14),
            shear_lock_deg: Some(35.0),
            contact_friction: Some(0.45),
            weft_break_strength_n_per_cm: None,
            weft_bending_factor: None,
            warp_crimp_pct: None,
            weft_crimp_pct: None,
            toe_stiffness_ratio: None,
            seam_stiffness_n_per_cm_per_mm: None,
            seam_slip_n_per_cm: None,
            seam_leak_mm2_per_m: None,
        },
        FabricMaterial {
            id: "ripstop-nylon-70d".into(),
            name: "Ripstop Nylon (70D)".into(),
            description: "Lightweight PU-coated 70D ripstop nylon (~70 gsm); strip break ~100 N/cm, sewn seam ~55 N/cm".into(),
            tensile_stiffness_n_per_mm: 70.0,
            areal_density_gsm: 70.0,
            thickness_mm: 0.13,
            seam_break_strength_n_per_cm: 55.0,
            cloth_break_strength_n_per_cm: 100.0,
            high_strain_pct: 5.0,
            bending_factor: 0.12,
            orthotropic_enabled: Some(true),
            weft_stiffness_ratio: Some(0.95),
            bias_shear_ratio: Some(0.09),
            shear_lock_deg: Some(38.0),
            contact_friction: Some(0.28),
            weft_break_strength_n_per_cm: None,
            weft_bending_factor: None,
            warp_crimp_pct: None,
            weft_crimp_pct: None,
            toe_stiffness_ratio: None,
            seam_stiffness_n_per_cm_per_mm: None,
            seam_slip_n_per_cm: None,
            seam_leak_mm2_per_m: None,
        },
        FabricMaterial {
            id: "tpu-nylon-210d".into(),
            name: "TPU-Coated Nylon (210D)".into(),
            description: "Airtight heat-sealable inflatable robotics/packraft fabric (~240 gsm); strip break ~190 N/cm, lap weld/sewn+taped ~120 N/cm".into(),
            tensile_stiffness_n_per_mm: 160.0,
            areal_density_gsm: 240.0,
            thickness_mm: 0.32,
            seam_break_strength_n_per_cm: 120.0,
            cloth_break_strength_n_per_cm: 190.0,
            high_strain_pct: 3.5,
            bending_factor: 0.28,
            orthotropic_enabled: Some(true),
            weft_stiffness_ratio: Some(0.92),
            bias_shear_ratio: Some(0.18),
            shear_lock_deg: Some(32.0),
            contact_friction: Some(0.36),
            weft_break_strength_n_per_cm: None,
            weft_bending_factor: None,
            warp_crimp_pct: None,
            weft_crimp_pct: None,
            toe_stiffness_ratio: None,
            seam_stiffness_n_per_cm_per_mm: None,
            seam_slip_n_per_cm: None,
            seam_leak_mm2_per_m: None,
        },
        FabricMaterial {
            id: "cotton-duck-10oz".into(),
            name: "Cotton Duck Canvas (10 oz)".into(),
            description: "Tight plain-weave cotton duck (~340 gsm), balanced warp/weft; strip break ~105 N/cm, lockstitch seam ~65 N/cm".into(),
            tensile_stiffness_n_per_mm: 125.0,
            areal_density_gsm: 340.0,
            thickness_mm: 0.65,
            seam_break_strength_n_per_cm: 65.0,
            cloth_break_strength_n_per_cm: 105.0,
            high_strain_pct: 4.0,
            bending_factor: 0.30,
            orthotropic_enabled: Some(true),
            weft_stiffness_ratio: Some(0.88),
            bias_shear_ratio: Some(0.12),
            shear_lock_deg: Some(34.0),
            contact_friction: Some(0.42),
            weft_break_strength_n_per_cm: None,
            weft_bending_factor: None,
            warp_crimp_pct: None,
            weft_crimp_pct: None,
            toe_stiffness_ratio: None,
            seam_stiffness_n_per_cm_per_mm: None,
            seam_slip_n_per_cm: None,
            seam_leak_mm2_per_m: None,
        },
        FabricMaterial {
            id: "silnylon-30d".into(),
            name: "Silnylon (30D)".into(),
            description: "Ultralight silicone-impregnated 30D nylon (~46 gsm); strip break ~75 N/cm, sewn seam ~38 N/cm (slip-limited)".into(),
            tensile_stiffness_n_per_mm: 42.0,
            areal_density_gsm: 46.0,
            thickness_mm: 0.06,
            seam_break_strength_n_per_cm: 38.0,
            cloth_break_strength_n_per_cm: 75.0,
            high_strain_pct: 6.0,
            bending_factor: 0.08,
            orthotropic_enabled: Some(true),
            weft_stiffness_ratio: Some(0.95),
            bias_shear_ratio: Some(0.07),
            shear_lock_deg: Some(40.0),
            contact_friction: Some(0.18),
            weft_break_strength_n_per_cm: None,
            weft_bending_factor: None,
            warp_crimp_pct: None,
            weft_crimp_pct: None,
            toe_stiffness_ratio: None,
            seam_stiffness_n_per_cm_per_mm: None,
            seam_slip_n_per_cm: None,
            seam_leak_mm2_per_m: None,
        },
        FabricMaterial {
            id: "rubber-grip-patch".into(),
            name: "Rubber Grip Patch (0.55 mm)".into(),
            description: "High-friction vulcanized rubber / neoprene-coated grip patch (~600 gsm, 0.55 mm) bonded or sewn to feet and contact surfaces; floor μ ≈ 1.1".into(),
            tensile_stiffness_n_per_mm: 150.0,
            areal_density_gsm: 600.0,
            thickness_mm: 0.55,
            seam_break_strength_n_per_cm: 120.0,
            cloth_break_strength_n_per_cm: 190.0,
            high_strain_pct: 4.5,
            bending_factor: 0.38,
            orthotropic_enabled: Some(true),
            weft_stiffness_ratio: Some(1.0),
            bias_shear_ratio: Some(0.32),
            shear_lock_deg: Some(42.0),
            contact_friction: Some(1.1),
            weft_break_strength_n_per_cm: None,
            weft_bending_factor: None,
            warp_crimp_pct: None,
            weft_crimp_pct: None,
            toe_stiffness_ratio: None,
            seam_stiffness_n_per_cm_per_mm: None,
            seam_slip_n_per_cm: None,
            seam_leak_mm2_per_m: None,
        },
    ]
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PatternVertex {
    pub id: String,
    pub x: f64,
    pub y: f64,
    pub is_anchor: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct InternalSewLine {
    pub id: String,
    pub name: String,
    pub points: Vec<Vec2>,
    #[serde(default, skip_serializing_if = "is_false")]
    pub closed: bool,
    /// Optional per-point anchor flags (parallel to `points` when non-empty).
    /// Anchors split the internal sew line into independently sewable sub-segments,
    /// while non-anchor points act as smooth curve control points within a segment.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub point_anchors: Vec<bool>,
    /// True when this line marks a continuous fabric fold/join reference line (no seam/stitching)
    /// created by joining two pieces for printing/fabrication.
    #[serde(default, skip_serializing_if = "is_false")]
    pub is_fold_line: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PatternHole {
    pub id: String,
    pub name: String,
    pub vertices: Vec<PatternVertex>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub symmetry_link: Option<SymmetryLink>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SelfSymmetryAxis {
    X,
    Y,
    #[serde(rename = "xy")]
    XY,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SelfSymmetryConfig {
    pub axis: SelfSymmetryAxis,
    pub coord: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coord_y: Option<f64>,
}

impl SelfSymmetryConfig {
    pub fn x_coord(&self) -> Option<f64> {
        match self.axis {
            SelfSymmetryAxis::X | SelfSymmetryAxis::XY => Some(self.coord),
            SelfSymmetryAxis::Y => None,
        }
    }

    pub fn y_coord(&self) -> Option<f64> {
        match self.axis {
            SelfSymmetryAxis::X => None,
            SelfSymmetryAxis::Y => Some(self.coord),
            SelfSymmetryAxis::XY => Some(self.coord_y.unwrap_or(self.coord)),
        }
    }

    pub fn has_x(&self) -> bool {
        matches!(self.axis, SelfSymmetryAxis::X | SelfSymmetryAxis::XY)
    }

    pub fn has_y(&self) -> bool {
        matches!(self.axis, SelfSymmetryAxis::Y | SelfSymmetryAxis::XY)
    }

    pub fn from_axes(x: Option<f64>, y: Option<f64>) -> Option<Self> {
        match (x, y) {
            (Some(cx), Some(cy)) => Some(Self {
                axis: SelfSymmetryAxis::XY,
                coord: cx,
                coord_y: Some(cy),
            }),
            (Some(cx), None) => Some(Self {
                axis: SelfSymmetryAxis::X,
                coord: cx,
                coord_y: None,
            }),
            (None, Some(cy)) => Some(Self {
                axis: SelfSymmetryAxis::Y,
                coord: cy,
                coord_y: None,
            }),
            (None, None) => None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum SymmetryMode {
    #[serde(rename = "equal")]
    Equal,
    #[serde(rename = "mirror-x")]
    MirrorX,
    #[serde(rename = "mirror-y")]
    MirrorY,
    #[serde(rename = "mirror-xy")]
    MirrorXY,
}

impl SymmetryMode {
    /// Composes two axis-aligned symmetry reflections (Klein four-group).
    pub fn compose(self, other: Self) -> Self {
        let fx = matches!(self, Self::MirrorX | Self::MirrorXY)
            ^ matches!(other, Self::MirrorX | Self::MirrorXY);
        let fy = matches!(self, Self::MirrorY | Self::MirrorXY)
            ^ matches!(other, Self::MirrorY | Self::MirrorXY);
        match (fx, fy) {
            (false, false) => Self::Equal,
            (true, false) => Self::MirrorX,
            (false, true) => Self::MirrorY,
            (true, true) => Self::MirrorXY,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SymmetryLink {
    pub target_piece_id: String,
    pub mode: SymmetryMode,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type")]
pub enum ParametricMeta {
    #[serde(rename = "circle")]
    Circle { radius: f64, segments: usize },
    #[serde(rename = "rect")]
    Rect { width: f64, height: f64 },
    #[serde(rename = "half-disc")]
    HalfDisc { radius: f64, segments: usize },
    #[serde(rename = "lens")]
    Lens {
        length: f64,
        width: f64,
        segments: usize,
    },
    #[serde(rename = "polygon")]
    Polygon,
}

fn is_false(v: &bool) -> bool {
    !*v
}

fn is_zero_f64(v: &f64) -> bool {
    *v == 0.0
}

fn is_zero_euler(v: &[f64; 3]) -> bool {
    v[0].abs() < 1e-9 && v[1].abs() < 1e-9 && v[2].abs() < 1e-9
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind")]
pub enum Init3DHint {
    #[serde(rename = "cylinder", rename_all = "camelCase")]
    Cylinder {
        radius_cm: f64,
        origin_cm: [f64; 3],
        angle_offset_rad: f64,
        y_sign: i32,
        normal_outward: bool,
    },
    #[serde(rename = "cylinder-x", rename_all = "camelCase")]
    CylinderX {
        radius_cm: f64,
        origin_cm: [f64; 3],
        angle_offset_rad: f64,
        x_sign: i32,
        normal_outward: bool,
        /// When true, the piece's 2D Y axis wraps around the cylinder circumference and 2D X runs along world X.
        #[serde(default, skip_serializing_if = "is_false")]
        wrap_y: bool,
    },
    #[serde(rename = "plane", rename_all = "camelCase")]
    Plane {
        origin_cm: [f64; 3],
        axis_x: [f64; 3],
        axis_y: [f64; 3],
        #[serde(default, skip_serializing_if = "is_false")]
        flip_normal: bool,
    },
    #[serde(rename = "lens-curved", rename_all = "camelCase")]
    LensCurved {
        origin_cm: [f64; 3],
        radius_cm: f64,
        center_angle_rad: f64,
        angular_span_rad: f64,
        radial_offset_cm: f64,
        /// When true, wraps around a horizontal X-axis cylinder (`CylinderX`) instead of vertical Y-axis.
        #[serde(default, skip_serializing_if = "is_false")]
        axis_x: bool,
        /// Optional 3D XYZ Euler rotation in degrees applied around `origin_cm` (default `[0, 0, 0]`).
        #[serde(default, skip_serializing_if = "is_zero_euler")]
        rot_euler_deg: [f64; 3],
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum PatchStitchKind {
    BoxX,
    Cross,
    PerimeterOnly,
}

impl PatchStitchKind {
    pub fn label(self) -> &'static str {
        match self {
            Self::BoxX => "Box-X",
            Self::Cross => "Cross (+)",
            Self::PerimeterOnly => "Perimeter",
        }
    }
}

/// Live parametric link between a reinforcement patch piece and the internal sew lines
/// on its host cloth piece(s), keeping the patch shape, stitch lines, and seams synchronized
/// whenever either the host sew lines or the patch piece is edited.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "kebab-case")]
pub enum PatchLink {
    #[serde(rename_all = "camelCase")]
    Interior {
        host_piece_id: String,
        host_outline_line_id: String,
        stitch: PatchStitchKind,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        host_stitch_line_ids: Vec<String>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        patch_stitch_line_ids: Vec<String>,
    },
    #[serde(rename_all = "camelCase")]
    SeamBridge {
        #[serde(default, skip_serializing_if = "String::is_empty")]
        bridged_seam_id: String,
        piece_a_id: String,
        side_a_index: usize,
        side_a_reverse: bool,
        outline_a_line_id: String,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        stitch_a_line_ids: Vec<String>,
        piece_b_id: String,
        side_b_index: usize,
        side_b_reverse: bool,
        outline_b_line_id: String,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        stitch_b_line_ids: Vec<String>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        patch_stitch_a_line_ids: Vec<String>,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        patch_stitch_b_line_ids: Vec<String>,
        stitch: PatchStitchKind,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum BendRole {
    Upper,
    Lower,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PatternPiece {
    pub id: String,
    pub name: String,
    pub offset_x: f64,
    pub offset_y: f64,
    pub vertices: Vec<PatternVertex>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub holes: Option<Vec<PatternHole>>,
    #[serde(default)]
    pub internal_lines: Vec<InternalSewLine>,
    pub chamber_in: Option<i32>,
    pub chamber_out: Option<i32>,
    pub parametric: ParametricMeta,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub symmetry_link: Option<SymmetryLink>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub self_symmetry: Option<SelfSymmetryConfig>,
    #[serde(rename = "init3D", default, skip_serializing_if = "Option::is_none")]
    pub init3d: Option<Init3DHint>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bend_role: Option<BendRole>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub is_base: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub grain_angle_deg: Option<f64>,
    /// Optional per-piece seam allowance override in cm (falls back to `project.default_seam_allowance_cm`)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seam_allowance_cm: Option<f64>,
    /// Optional per-side seam allowance override in cm (`side_index -> allowance_cm`)
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub side_seam_allowance_cm: std::collections::BTreeMap<usize, f64>,
    /// Optional per-piece fabric (falls back to `project.material`)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub material_override: Option<FabricMaterial>,
    /// Optional live reinforcement-patch link to host cloth internal sew line(s)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub patch_link: Option<PatchLink>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum SeamMemberKind {
    Boundary,
    Internal,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SeamMember {
    pub piece_id: String,
    pub kind: SeamMemberKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub side_index: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub internal_line_id: Option<String>,
    pub reverse: bool,
}

/// Hints the 3D starting dihedral fold direction of the second cloth across a seam
/// relative to the first cloth's tangent plane and outward normal.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, Default)]
#[serde(tag = "kind", rename_all = "kebab-case")]
pub enum SeamFoldHint {
    /// Automatically infer 3D orientation from geometry / neighboring seams.
    #[default]
    Auto,
    /// Cloth continues straight in the same tangent plane (0 deg fold), e.g. lengthening a tube.
    Flat,
    /// Cloth curves inward toward the chamber interior (+45 deg), e.g. multi-panel round tubes.
    CurveIn,
    /// Cloth turns 90 deg inward toward the chamber interior (+90 deg), e.g. box corners or end caps.
    CornerIn,
    /// Cloth turns 90 deg outward away from the chamber (-90 deg), e.g. external gussets/flanges.
    CornerOut,
    /// Cloth folds back parallel on the opposite side of the chamber (180 deg), e.g. pouches/pillows.
    FoldBack,
    /// Explicit dihedral fold angle in degrees (-180..+180; positive folds inward toward chamber).
    Custom {
        #[serde(rename = "angleDeg")]
        angle_deg: f64,
    },
}

impl SeamFoldHint {
    pub fn is_auto(&self) -> bool {
        matches!(self, Self::Auto)
    }

    pub fn angle_deg(self) -> Option<f64> {
        match self {
            Self::Auto => None,
            Self::Flat => Some(0.0),
            Self::CurveIn => Some(45.0),
            Self::CornerIn => Some(90.0),
            Self::CornerOut => Some(-90.0),
            Self::FoldBack => Some(180.0),
            Self::Custom { angle_deg } => Some(angle_deg.clamp(-180.0, 180.0)),
        }
    }

    pub fn short_label(self) -> &'static str {
        match self {
            Self::Auto => "Auto",
            Self::Flat => "Flat (0°)",
            Self::CurveIn => "Curve In (+45°)",
            Self::CornerIn => "Corner In (+90°)",
            Self::CornerOut => "Corner Out (-90°)",
            Self::FoldBack => "Fold Back (180°)",
            Self::Custom { .. } => "Custom",
        }
    }
}

/// Fabrication / sewing construction method for a seam.
///
/// Controls three things consistently across the 2D editor, 1:1 plotter export, and 3D solver:
/// - **Printing / pattern layout**: `JoinedFold` merges the two flat-compatible pieces into one
///   continuous cut pattern with a fold/reference line (eliminating the physical seam).
/// - **Sewing sequence & machine access**: distinguishes open seams that can be flat-felled /
///   top-stitched (`TopStitched`) from blind/closing seams that must be sewn right-sides-together
///   and reversed (`Reversed`, e.g., long cylinder tube seams).
/// - **Simulation seam strength**: `JoinedFold` behaves as continuous cloth (no seam rip, slip,
///   or micro-leakage); `TopStitched` carries a ~25% strength bonus over plain `Reversed` lockstitch
///   (capped at cloth break strength).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "kebab-case")]
pub enum SeamConstruction {
    /// Automatically infer from seam topology: self-seams (rolling a piece into a closed tube/sleeve)
    /// resolve to `Reversed`; open multi-piece seams resolve to `TopStitched`.
    #[default]
    Auto,
    /// Open seam accessible flat under the machine — can be pressed & top-stitched / flat-felled.
    TopStitched,
    /// Blind / closing seam sewn inside-out and reversed — cannot be top-stitched (e.g. long tube seam).
    Reversed,
    /// Continuous cloth / fold: pieces are joined into one cut piece on export (no physical seam).
    JoinedFold,
}

impl SeamConstruction {
    pub fn is_auto(&self) -> bool {
        matches!(self, Self::Auto)
    }

    pub fn short_label(self) -> &'static str {
        match self {
            Self::Auto => "Auto",
            Self::TopStitched => "Top-Stitched",
            Self::Reversed => "Reversed (No TS)",
            Self::JoinedFold => "Joined / Fold",
        }
    }

    pub fn badge_tag(self) -> &'static str {
        match self {
            Self::Auto => "AUTO",
            Self::TopStitched => "TS",
            Self::Reversed => "REV",
            Self::JoinedFold => "FOLD",
        }
    }
}

/// Seam-only vertex symmetry mode: synchronizes vertex shape & length solely across the
/// edges belonging to this seam, leaving the rest of each joined piece independent.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "kebab-case")]
pub enum SeamSymmetryMode {
    /// No automatic vertex synchronization across seam members.
    #[default]
    Off,
    /// Outward curvature on one piece mirrors as outward curvature on partner piece(s)
    /// (e.g. symmetric clamshell halves or matching gusset edges).
    MirrorOutward,
    /// Outward curvature on one piece maps as inward curvature on partner piece(s)
    /// (e.g. convex tab sewn into a concave recess).
    NestedOpposite,
}

impl SeamSymmetryMode {
    pub fn is_off(&self) -> bool {
        matches!(self, Self::Off)
    }

    pub fn short_label(self) -> &'static str {
        match self {
            Self::Off => "Off",
            Self::MirrorOutward => "Mirror (Outward)",
            Self::NestedOpposite => "Nested (Opposite)",
        }
    }

    pub fn badge_tag(self) -> &'static str {
        match self {
            Self::Off => "",
            Self::MirrorOutward => "SYM",
            Self::NestedOpposite => "SYM-N",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Seam {
    pub id: String,
    pub name: String,
    pub members: Vec<SeamMember>,
    pub lock_length: bool,
    pub color: String,
    #[serde(default, skip_serializing_if = "SeamFoldHint::is_auto")]
    pub fold_hint: SeamFoldHint,
    #[serde(default, skip_serializing_if = "SeamConstruction::is_auto")]
    pub construction: SeamConstruction,
    #[serde(default, skip_serializing_if = "SeamSymmetryMode::is_off")]
    pub symmetry: SeamSymmetryMode,
}

fn default_valve_orifice_mm() -> f64 {
    2.0
}

fn default_hose_inner_diam_mm() -> f64 {
    4.0
}

fn default_hose_length_m() -> f64 {
    1.0
}

fn default_reservoir_pressure_kpa() -> f64 {
    200.0
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Chamber {
    pub id: i32,
    pub name: String,
    #[serde(rename = "pressureKPa")]
    pub pressure_kpa: f64,
    pub color: String,
    /// When true, chamber volume is closed (sealed) and Ideal Gas Law (P_abs * V = m * R * T)
    /// updates live pressure dynamically as volume deforms or solenoid valves add/vent air.
    #[serde(default)]
    pub sealed: bool,
    /// Solenoid valve orifice inner diameter (mm)
    #[serde(default = "default_valve_orifice_mm")]
    pub valve_orifice_mm: f64,
    /// Supply/exhaust pneumatic hose inner diameter (mm)
    #[serde(default = "default_hose_inner_diam_mm")]
    pub hose_inner_diam_mm: f64,
    /// Pneumatic hose length (m)
    #[serde(default = "default_hose_length_m")]
    pub hose_length_m: f64,
    /// Optional chamber pinhole/fitting leakage equivalent orifice diameter (mm); None = airtight
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub leak_orifice_mm: Option<f64>,
}

impl Default for Chamber {
    fn default() -> Self {
        Self {
            id: 1,
            name: "Chamber 1".into(),
            pressure_kpa: 0.0,
            color: "#2563EB".into(),
            sealed: false,
            valve_orifice_mm: default_valve_orifice_mm(),
            hose_inner_diam_mm: default_hose_inner_diam_mm(),
            hose_length_m: default_hose_length_m(),
            leak_orifice_mm: None,
        }
    }
}

impl Chamber {
    pub fn new(
        id: i32,
        name: impl Into<String>,
        pressure_kpa: f64,
        color: impl Into<String>,
    ) -> Self {
        Self {
            id,
            name: name.into(),
            pressure_kpa,
            color: color.into(),
            ..Self::default()
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SimSettings {
    pub contact_enabled: bool,
    pub settle_before_contact: bool,
    pub settle_steps: usize,
    pub floor_enabled: bool,
    pub press_plate_enabled: bool,
    pub press_plate_load_n: f64,
    /// Optional square press-plate footprint width in cm (`0.0` = full-width infinite plate).
    #[serde(default, skip_serializing_if = "is_zero_f64")]
    pub press_plate_size_cm: f64,
    pub mesh_resolution_cm: f64,
    pub gravity_enabled: bool,
    pub stabilize_base: bool,
    /// Shared compressed-air supply reservoir gauge pressure (kPa) feeding solenoid inlet valves
    #[serde(default = "default_reservoir_pressure_kpa")]
    pub reservoir_pressure_kpa: f64,
    /// Toggleable True-Time Dynamics mode: drops inertial mass scaling 4× (120× -> 30×),
    /// relaxes artificial global damping in favor of physical aerodynamic drag, and runs 2× substeps
    /// (preserving exact XPBD convergence N_sub * sqrt(m) = const).
    #[serde(default)]
    pub true_time_dynamics: bool,
    /// Optional finite supply reservoir tank volume (liters); None = infinite constant-pressure supply.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reservoir_volume_l: Option<f64>,
    /// Optional compressor free-air delivery (L/min) recharging a finite supply tank up to `reservoir_pressure_kpa`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub compressor_flow_lpm: Option<f64>,
    /// Optional solenoid valve spool response time constant (ms); None = instant opening/closing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub valve_response_ms: Option<f64>,
    /// When true, non-sealed (Regulated) chambers are driven by a proportional regulator through
    /// their physical valve orifice, hose, and supply reservoir instead of an instant pressure ramp.
    #[serde(default, skip_serializing_if = "is_false")]
    pub regulated_flow_limited: bool,
    /// Extra floor drop (cm) below the lowest initial vertex.
    #[serde(default, skip_serializing_if = "is_zero_f64")]
    pub floor_offset_cm: f64,
    /// When true, all `is_base` vertices move as one rigid body that can only translate vertically
    /// (models a body kept upright by other legs).
    #[serde(default, skip_serializing_if = "is_false")]
    pub base_vertical_slider: bool,
    /// Rotates the whole starting model about the z axis through the base-piece centroid (deg, + = counter-clockwise, so a model built along +x with -45 points 45° down).
    #[serde(default, skip_serializing_if = "is_zero_f64")]
    pub mount_pitch_deg: f64,
}

impl Default for SimSettings {
    fn default() -> Self {
        Self {
            contact_enabled: true,
            settle_before_contact: false,
            settle_steps: 90,
            floor_enabled: false,
            press_plate_enabled: false,
            press_plate_load_n: 50.0,
            press_plate_size_cm: 0.0,
            mesh_resolution_cm: 3.0,
            gravity_enabled: false,
            stabilize_base: true,
            reservoir_pressure_kpa: default_reservoir_pressure_kpa(),
            true_time_dynamics: false,
            reservoir_volume_l: None,
            compressor_flow_lpm: None,
            valve_response_ms: None,
            regulated_flow_limited: false,
            floor_offset_cm: 0.0,
            base_vertical_slider: false,
            mount_pitch_deg: 0.0,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct MountedWeight {
    pub id: String,
    pub name: String,
    pub piece_id: String,
    /// Local 2D pattern coordinates (cm) on `piece_id`
    pub x: f64,
    pub y: f64,
    /// Patch attachment radius (cm) over which the load is distributed on the cloth
    #[serde(default = "default_weight_radius_cm")]
    pub radius_cm: f64,
    /// Payload mass in kilograms (downward force = mass_kg * 9.81 N along -Y)
    pub mass_kg: f64,
    #[serde(default = "default_true")]
    pub enabled: bool,
}

fn default_weight_radius_cm() -> f64 {
    3.0
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct InflatableProject {
    pub version: u32,
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    pub material: FabricMaterial,
    pub chambers: Vec<Chamber>,
    pub pieces: Vec<PatternPiece>,
    pub seams: Vec<Seam>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub weights: Vec<MountedWeight>,
    pub sim_settings: SimSettings,
    #[serde(default)]
    pub snap_to_grid: bool,
    #[serde(default = "default_grid_cm")]
    pub grid_size_cm: f64,
    #[serde(default)]
    pub global_lock_seam_lengths: bool,
    /// Global default seam allowance around each pattern piece in cm (default 1.5 cm = 15 mm)
    #[serde(default = "default_seam_allowance_cm")]
    pub default_seam_allowance_cm: f64,
    /// Whether to display the cut seam allowance contour around pieces in the 2D editor
    #[serde(default = "default_true")]
    pub show_seam_allowance: bool,
}

fn default_grid_cm() -> f64 {
    1.0
}

pub fn default_seam_allowance_cm() -> f64 {
    1.5
}

#[derive(Debug, Clone)]
pub struct BoundarySide {
    pub side_index: usize,
    pub hole_id: Option<String>,
    pub start_vertex_idx: usize,
    pub end_vertex_idx: usize,
    pub vertex_indices: Vec<usize>,
    pub points: Vec<Vec2>,
    pub length_cm: f64,
    pub midpoint: Vec2,
    pub normal: Vec2,
    pub is_full_loop: bool,
}
