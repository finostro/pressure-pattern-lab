use eframe::egui::Color32;
use serde::{Deserialize, Serialize};

/// Scientific colormap choices (identical math on CPU and WGSL GPU).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum ColormapKind {
    #[default]
    Turbo,
    Viridis,
    Cividis,
}

impl ColormapKind {
    pub const ALL: [ColormapKind; 3] = [
        ColormapKind::Turbo,
        ColormapKind::Viridis,
        ColormapKind::Cividis,
    ];

    pub fn as_u32(self) -> u32 {
        match self {
            ColormapKind::Turbo => 0,
            ColormapKind::Viridis => 1,
            ColormapKind::Cividis => 2,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            ColormapKind::Turbo => "Turbo",
            ColormapKind::Viridis => "Viridis (CVD-safe)",
            ColormapKind::Cividis => "Cividis (CVD-safe)",
        }
    }
}

/// Checked hex RGB parser. Returns `None` on malformed strings.
pub fn parse_hex_rgb_checked(hex: &str) -> Option<[f32; 3]> {
    let s = hex.trim().trim_start_matches('#');
    if s.len() != 6 {
        return None;
    }
    let r = u8::from_str_radix(&s[0..2], 16).ok()?;
    let g = u8::from_str_radix(&s[2..4], 16).ok()?;
    let b = u8::from_str_radix(&s[4..6], 16).ok()?;
    Some([r as f32 / 255.0, g as f32 / 255.0, b as f32 / 255.0])
}

/// Parse a `#RRGGBB` string; falls back to visible magenta and logs a warning if invalid.
pub fn parse_hex_rgb(hex: &str) -> [f32; 3] {
    match parse_hex_rgb_checked(hex) {
        Some(rgb) => rgb,
        None => {
            eprintln!("Pressure Pattern Lab: invalid hex color '{hex}', using magenta fallback");
            [1.0, 0.0, 1.0]
        }
    }
}

pub fn parse_hex_color32(hex: &str, alpha: u8) -> Color32 {
    let [r, g, b] = parse_hex_rgb(hex);
    Color32::from_rgba_unmultiplied(
        (r * 255.0) as u8,
        (g * 255.0) as u8,
        (b * 255.0) as u8,
        alpha,
    )
}

#[inline]
fn poly5(x: f32, c: [f32; 6]) -> f32 {
    (((((c[5] * x + c[4]) * x + c[3]) * x + c[2]) * x + c[1]) * x + c[0]).clamp(0.0, 1.0)
}

/// Turbo perceptually-improved rainbow (Anton Mikhailov 5th-degree polynomial).
/// Matches `scalar_to_rgb_cmap` in `src/sim/gpu_shaders.wgsl` bit-for-bit.
#[allow(clippy::excessive_precision)]
pub fn turbo_rgb(t: f32) -> [f32; 3] {
    let x = t.clamp(0.0, 1.0);
    [
        poly5(
            x,
            [
                0.13572138,
                4.61539260,
                -42.66032258,
                132.13108234,
                -152.94239396,
                59.28637943,
            ],
        ),
        poly5(
            x,
            [
                0.09140261,
                2.19418839,
                4.84296658,
                -14.18503333,
                4.27729857,
                2.82956604,
            ],
        ),
        poly5(
            x,
            [
                0.10667330,
                12.64194608,
                -60.58204836,
                110.36276771,
                -89.90310912,
                27.34824973,
            ],
        ),
    ]
}

/// Viridis perceptually uniform, colorblind-safe colormap (5th-degree polynomial).
/// Matches `scalar_to_rgb_cmap` in `src/sim/gpu_shaders.wgsl`.
#[allow(clippy::excessive_precision)]
pub fn viridis_rgb(t: f32) -> [f32; 3] {
    let x = t.clamp(0.0, 1.0);
    [
        poly5(
            x,
            [
                0.277727327,
                0.105093043,
                -0.330861829,
                -4.634230499,
                6.228269936,
                -0.663042900,
            ],
        ),
        poly5(
            x,
            [
                0.005407345,
                1.404613530,
                0.214847559,
                -5.799100973,
                14.179933367,
                -9.092849907,
            ],
        ),
        poly5(
            x,
            [
                0.334099805,
                1.384590163,
                0.095095163,
                -19.332440956,
                56.690552601,
                -39.000596776,
            ],
        ),
    ]
}

/// Cividis colorblind-optimized blue-to-yellow colormap (5th-degree polynomial).
/// Matches `scalar_to_rgb_cmap` in `src/sim/gpu_shaders.wgsl`.
pub fn cividis_rgb(t: f32) -> [f32; 3] {
    let x = t.clamp(0.0, 1.0);
    [
        poly5(
            x,
            [
                -0.025216, 0.562135, 0.996401, -0.822959, 0.514231, -0.231438,
            ],
        ),
        poly5(
            x,
            [0.130417, 0.654032, 0.123027, 0.014933, 0.020964, -0.024189],
        ),
        poly5(
            x,
            [0.305525, 0.946529, -2.999935, 4.101146, -2.536434, 0.422757],
        ),
    ]
}

/// Evaluate scalar `t in [0, 1]` using the specified colormap.
pub fn scalar_to_rgb_with(t: f32, cmap: ColormapKind) -> [f32; 3] {
    match cmap {
        ColormapKind::Turbo => turbo_rgb(t),
        ColormapKind::Viridis => viridis_rgb(t),
        ColormapKind::Cividis => cividis_rgb(t),
    }
}

/// Reserved "will rip" color (load ≥ break strength); absent from all colormaps.
pub const RIP_RGB: [f32; 3] = [1.0, 0.0, 1.0];

/// Like `scalar_to_rgb_with`, but `t >= 1` (at or above break) maps to `RIP_RGB`.
pub fn heat_rgb(t: f32, cmap: ColormapKind) -> [f32; 3] {
    if t >= 1.0 {
        RIP_RGB
    } else {
        scalar_to_rgb_with(t, cmap)
    }
}

#[inline]
fn lerp_rgb(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    let f = t.clamp(0.0, 1.0);
    [
        a[0] + (b[0] - a[0]) * f,
        a[1] + (b[1] - a[1]) * f,
        a[2] + (b[2] - a[2]) * f,
    ]
}

/// Engineering Safety Factor colormap from local utilization `util = 1.0 / SF`.
/// Matches `safety_factor_rgb` in `src/sim/gpu_shaders.wgsl` bit-for-bit:
/// - `util >= 1.0` (`SF <= 1.0`): magenta `RIP_RGB` (will rip)
/// - `0.6667..1.0` (`SF 1.5 -> 1.0`): amber/orange -> crimson red (marginal -> break)
/// - `0.50..0.6667` (`SF 2.0 -> 1.5`): yellow -> amber/orange
/// - `0.3333..0.50` (`SF 3.0 -> 2.0`): emerald green -> yellow
/// - `0.20..0.3333` (`SF 5.0 -> 3.0`): cool teal-blue -> emerald green
/// - `0.0..0.20` (`SF >= 5.0`): deep blue -> cool teal-blue (high margin)
pub fn safety_factor_rgb(util: f32) -> [f32; 3] {
    if util >= 1.0 {
        return RIP_RGB;
    }
    let u = util.max(0.0);
    const DEEP_BLUE: [f32; 3] = [0.10, 0.34, 0.64];
    const TEAL_BLUE: [f32; 3] = [0.12, 0.54, 0.78];
    const GREEN: [f32; 3] = [0.16, 0.78, 0.35];
    const YELLOW: [f32; 3] = [0.95, 0.85, 0.16];
    const ORANGE: [f32; 3] = [0.97, 0.55, 0.10];
    const RED: [f32; 3] = [0.90, 0.14, 0.14];

    if u < 0.20 {
        lerp_rgb(DEEP_BLUE, TEAL_BLUE, u / 0.20)
    } else if u < (1.0 / 3.0) {
        lerp_rgb(TEAL_BLUE, GREEN, (u - 0.20) / ((1.0 / 3.0) - 0.20))
    } else if u < 0.50 {
        lerp_rgb(GREEN, YELLOW, (u - (1.0 / 3.0)) / (0.50 - (1.0 / 3.0)))
    } else if u < (2.0 / 3.0) {
        lerp_rgb(YELLOW, ORANGE, (u - 0.50) / ((2.0 / 3.0) - 0.50))
    } else {
        lerp_rgb(ORANGE, RED, (u - (2.0 / 3.0)) / (1.0 - (2.0 / 3.0)))
    }
}

/// Default colormap helper (Turbo).
pub fn scalar_to_rgb(t: f32) -> [f32; 3] {
    turbo_rgb(t)
}

/// Round a positive upper bound up to a clean legend tick (`1, 2, 2.5, 5, 10 × 10^k`).
pub fn nice_max(v: f64) -> f64 {
    if !(v.is_finite() && v > 0.0) {
        return 1.0;
    }
    let e = 10.0_f64.powf(v.log10().floor());
    let m = v / e;
    let n = if m <= 1.0 {
        1.0
    } else if m <= 2.0 {
        2.0
    } else if m <= 2.5 {
        2.5
    } else if m <= 5.0 {
        5.0
    } else {
        10.0
    };
    n * e
}
