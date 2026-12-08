//! Element energies with analytic gradients and Hessians. Constitutive laws match the XPBD solver
//! (`project_woven_triangles`, `project_cloth_edges`, `project_bending_pairs`).

use super::ad::{Sc, vcross, vdot, vsub};
use super::dense::{dot, norm, project_psd, sub};
use crate::sim::materials::MatParams;
use crate::sim::mesher::WovenTriData;

/// Small tension-field regularization ratio in compression (0.05% of tensile modulus).
/// Real thin fabrics cannot sustain significant in-plane compression; a larger floor (e.g. 1.5%)
/// generates artificial compressive forces strong enough to buckle compressed seams into
/// mesh-scale sawtooth wrinkles on coarse meshes, while 0.0 leaves slack regions singular.
pub const COMP_RATIO: f64 = 0.0005;

#[derive(Clone, Copy, Debug)]
pub struct MemMat {
    pub e_u: f64,
    pub e_v: f64,
    pub crimp_u: f64,
    pub crimp_v: f64,
    pub toe: f64,
    pub g: f64,
    pub g_lock: f64,
    pub sin_lock: f64,
}

impl MemMat {
    pub fn from_params(m: &MatParams) -> Self {
        Self {
            e_u: m.e_weft,
            e_v: m.e_warp,
            crimp_u: m.weft_crimp,
            crimp_v: m.warp_crimp,
            toe: m.toe_ratio,
            g: m.g_bias,
            g_lock: m.g_lock,
            sin_lock: m.sin_lock,
        }
    }
}

/// Yarn energy density per unit area vs. strain: J-curve in tension, 1.5% floor in compression.
/// Returns (φ, φ', φ'').
pub fn yarn(eps: f64, e: f64, crimp: f64, toe: f64) -> (f64, f64, f64) {
    if eps < 0.0 {
        let k = COMP_RATIO * e;
        (0.5 * k * eps * eps, k * eps, k)
    } else if toe < 1.0 && eps < crimp {
        let k = toe * e;
        (0.5 * k * eps * eps, k * eps, k)
    } else if toe < 1.0 {
        let off = crimp * (1.0 - toe);
        let tc = toe * crimp;
        let base = 0.5 * toe * e * crimp * crimp - 0.5 * e * tc * tc;
        let d = eps - off;
        (base + 0.5 * e * d * d, e * d, e)
    } else {
        (0.5 * e * eps * eps, e * eps, e)
    }
}

/// Trellis shear with symmetric lock beyond `±sin_lock`. Returns (φ, φ', φ'').
pub fn shear(cs: f64, m: &MemMat) -> (f64, f64, f64) {
    let (mut f, mut d1, mut d2) = (0.5 * m.g * cs * cs, m.g * cs, m.g);
    let over = if cs > m.sin_lock {
        cs - m.sin_lock
    } else if cs < -m.sin_lock {
        cs + m.sin_lock
    } else {
        0.0
    };
    if over != 0.0 {
        f += 0.5 * m.g_lock * over * over;
        d1 += m.g_lock * over;
        d2 += m.g_lock;
    }
    (f, d1, d2)
}

pub struct MemStress {
    pub n_u: f64,
    pub n_v: f64,
    pub n_s: f64,
}

fn tri_w(x: &[[f64; 3]; 3], wt: &WovenTriData) -> ([f64; 3], [f64; 3]) {
    let a = [wt.a0, wt.a1, wt.a2];
    let b = [wt.b0, wt.b1, wt.b2];
    let mut wu = [0.0; 3];
    let mut wv = [0.0; 3];
    for i in 0..3 {
        for c in 0..3 {
            wu[c] += a[i] * x[i][c];
            wv[c] += b[i] * x[i][c];
        }
    }
    (wu, wv)
}

/// Membrane stress resultants (N/m) of a woven triangle.
pub fn membrane_stress(x: &[[f64; 3]; 3], wt: &WovenTriData, m: &MemMat) -> MemStress {
    let (wu, wv) = tri_w(x, wt);
    let eps_u = norm(wu) - 1.0;
    let eps_v = norm(wv) - 1.0;
    MemStress {
        n_u: yarn(eps_u, m.e_u, m.crimp_u, m.toe).1,
        n_v: yarn(eps_v, m.e_v, m.crimp_v, m.toe).1,
        n_s: shear(dot(wu, wv), m).1,
    }
}

pub type G9 = [f64; 9];
pub type H9 = [[f64; 9]; 9];

/// Orthotropic woven membrane energy of one triangle. With `project`, the Hessian is PSD.
pub fn membrane(
    x: &[[f64; 3]; 3],
    wt: &WovenTriData,
    m: &MemMat,
    want_h: bool,
    project: bool,
) -> (f64, G9, H9) {
    let mut g = [0.0; 9];
    let mut h = [[0.0; 9]; 9];
    if wt.inv_area == 0.0 {
        return (0.0, g, h);
    }
    let area = 1.0 / wt.inv_area;
    let (wu, wv) = tri_w(x, wt);
    let lu = norm(wu).max(1e-12);
    let lv = norm(wv).max(1e-12);
    let (fu, du, ddu) = yarn(lu - 1.0, m.e_u, m.crimp_u, m.toe);
    let (fv, dv, ddv) = yarn(lv - 1.0, m.e_v, m.crimp_v, m.toe);
    let cs = dot(wu, wv);
    let (fs, ds, dds) = shear(cs, m);
    let e = area * (fu + fv + fs);

    let mut gw = [0.0; 6];
    for c in 0..3 {
        gw[c] = area * (du * wu[c] / lu + ds * wv[c]);
        gw[3 + c] = area * (dv * wv[c] / lv + ds * wu[c]);
    }
    let a = [wt.a0, wt.a1, wt.a2];
    let b = [wt.b0, wt.b1, wt.b2];
    for i in 0..3 {
        for c in 0..3 {
            g[i * 3 + c] = a[i] * gw[c] + b[i] * gw[3 + c];
        }
    }
    if !want_h {
        return (e, g, h);
    }

    let mut hw = [[0.0; 6]; 6];
    let hu = [wu[0] / lu, wu[1] / lu, wu[2] / lu];
    let hv = [wv[0] / lv, wv[1] / lv, wv[2] / lv];
    let tu = du / lu;
    let tv = dv / lv;
    let (tu, tv) = if project {
        (tu.max(0.0), tv.max(0.0))
    } else {
        (tu, tv)
    };
    for r in 0..3 {
        for c in 0..3 {
            let id = if r == c { 1.0 } else { 0.0 };
            hw[r][c] =
                area * (ddu * hu[r] * hu[c] + tu * (id - hu[r] * hu[c]) + dds * wv[r] * wv[c]);
            hw[3 + r][3 + c] =
                area * (ddv * hv[r] * hv[c] + tv * (id - hv[r] * hv[c]) + dds * wu[r] * wu[c]);
            let uv = area * (dds * wv[r] * wu[c] + ds * id);
            hw[r][3 + c] = uv;
            hw[3 + c][r] = uv;
        }
    }
    if project {
        project_psd(&mut hw);
    }
    let coef = |i: usize, p: usize| if p == 0 { a[i] } else { b[i] };
    for i in 0..3 {
        for j in 0..3 {
            for p in 0..2 {
                for q in 0..2 {
                    let s = coef(i, p) * coef(j, q);
                    if s == 0.0 {
                        continue;
                    }
                    for r in 0..3 {
                        for c in 0..3 {
                            h[i * 3 + r][j * 3 + c] += s * hw[p * 3 + r][q * 3 + c];
                        }
                    }
                }
            }
        }
    }
    (e, g, h)
}

pub type G6 = [f64; 6];
pub type H6 = [[f64; 6]; 6];

/// Isotropic edge spring with 1.5% compression stiffness.
pub fn edge_spring(
    xa: [f64; 3],
    xb: [f64; 3],
    rest: f64,
    k: f64,
    want_h: bool,
    project: bool,
) -> (f64, G6, H6) {
    let mut g = [0.0; 6];
    let mut h = [[0.0; 6]; 6];
    let d = sub(xb, xa);
    let l = norm(d).max(1e-12);
    let c = l - rest;
    let kk = if c > 0.0 { k } else { COMP_RATIO * k };
    let e = 0.5 * kk * c * c;
    let n = [d[0] / l, d[1] / l, d[2] / l];
    for i in 0..3 {
        g[3 + i] = kk * c * n[i];
        g[i] = -g[3 + i];
    }
    if !want_h {
        return (e, g, h);
    }
    let t = kk * c / l;
    let t = if project { t.max(0.0) } else { t };
    for r in 0..3 {
        for cc in 0..3 {
            let id = if r == cc { 1.0 } else { 0.0 };
            let v = kk * n[r] * n[cc] + t * (id - n[r] * n[cc]);
            h[r][cc] = v;
            h[3 + r][3 + cc] = v;
            h[r][3 + cc] = -v;
            h[3 + r][cc] = -v;
        }
    }
    (e, g, h)
}

pub type G12 = [f64; 12];
pub type H12 = [[f64; 12]; 12];

/// Signed dihedral angle of hinge `(e0, e1, o0, o1)`, same convention as XPBD bending.
pub fn dihedral<S: Sc>(e0: [S; 3], e1: [S; 3], o0: [S; 3], o1: [S; 3]) -> S {
    let e = vsub(e1, e0);
    let n1 = vcross(e, vsub(o0, e0));
    let n2 = vcross(vsub(o1, e0), e);
    let el = vdot(e, e).sqrt();
    let s = vdot(vcross(n2, n1), e) / el;
    let c = vdot(n1, n2);
    s.atan2(c)
}

/// Dihedral angle and its closed-form gradient over `[e0, e1, o0, o1]`: the opposite vertices move
/// along their face normals scaled by |e|/|n|², and the edge vertices take the reaction split by
/// where the opposite vertices project onto the edge.
pub fn dihedral_grad(x: &[[f64; 3]; 4]) -> (f64, G12) {
    let e = sub(x[1], x[0]);
    let n1 = super::dense::cross(e, sub(x[2], x[0]));
    let n2 = super::dense::cross(sub(x[3], x[0]), e);
    let el2 = dot(e, e);
    let el = el2.sqrt();
    let th = (dot(super::dense::cross(n2, n1), e) / el).atan2(dot(n1, n2));
    let go0 = super::dense::scale(n1, el / dot(n1, n1));
    let go1 = super::dense::scale(n2, el / dot(n2, n2));
    let t0 = dot(sub(x[2], x[0]), e) / el2;
    let t1 = dot(sub(x[3], x[0]), e) / el2;
    let mut g = [0.0; 12];
    for k in 0..3 {
        g[k] = -(1.0 - t0) * go0[k] - (1.0 - t1) * go1[k];
        g[3 + k] = -t0 * go0[k] - t1 * go1[k];
        g[6 + k] = go0[k];
        g[9 + k] = go1[k];
    }
    (th, g)
}

fn wrap_angle(a: f64) -> f64 {
    let two_pi = std::f64::consts::TAU;
    let mut r = a % two_pi;
    if r > std::f64::consts::PI {
        r -= two_pi;
    } else if r < -std::f64::consts::PI {
        r += two_pi;
    }
    r
}

fn hinge_degenerate(x: &[[f64; 3]; 4]) -> bool {
    let e = sub(x[1], x[0]);
    let n1 = super::dense::cross(e, sub(x[2], x[0]));
    let n2 = super::dense::cross(sub(x[3], x[0]), e);
    let el2 = dot(e, e);
    el2 < 1e-16 || dot(n1, n1) < 1e-20 * el2 * el2 || dot(n2, n2) < 1e-20 * el2 * el2
}

pub fn hinge_energy(x: &[[f64; 3]; 4], rest: f64, k: f64) -> f64 {
    if hinge_degenerate(x) {
        return 0.0;
    }
    let d = wrap_angle(dihedral::<f64>(x[0], x[1], x[2], x[3]) - rest);
    0.5 * k * d * d
}

/// Discrete-shell hinge energy `½ k (θ − θ0)²` over `[e0, e1, o0, o1]`. The Hessian is the
/// Gauss–Newton term `k ∇θ ∇θᵀ` (PSD); dropping `k (θ − θ0) ∇²θ` costs no iterations on the
/// benchmarks and avoids second-order AD, which dominated assembly.
pub fn hinge(x: &[[f64; 3]; 4], rest: f64, k: f64, want_h: bool) -> (f64, G12, H12) {
    let mut g = [0.0; 12];
    let mut h = [[0.0; 12]; 12];
    if hinge_degenerate(x) {
        return (0.0, g, h);
    }
    let (th, gt) = dihedral_grad(x);
    let d = wrap_angle(th - rest);
    for i in 0..12 {
        g[i] = k * d * gt[i];
    }
    if want_h {
        for i in 0..12 {
            for j in 0..12 {
                h[i][j] = k * gt[i] * gt[j];
            }
        }
    }
    (0.5 * k * d * d, g, h)
}

/// Signed tetra volume `(x0−c)·((x1−c)×(x2−c))/6` with its gradient and (constant-in-c) Hessian.
pub fn tet_volume(c: [f64; 3], x: &[[f64; 3]; 3]) -> (f64, G9) {
    let a0 = sub(x[0], c);
    let a1 = sub(x[1], c);
    let a2 = sub(x[2], c);
    let g0 = super::dense::cross(a1, a2);
    let g1 = super::dense::cross(a2, a0);
    let g2 = super::dense::cross(a0, a1);
    let v = dot(a0, g0) / 6.0;
    let mut g = [0.0; 9];
    for k in 0..3 {
        g[k] = g0[k] / 6.0;
        g[3 + k] = g1[k] / 6.0;
        g[6 + k] = g2[k] / 6.0;
    }
    (v, g)
}

/// Hessian of `tet_volume` scaled by `w`.
pub fn tet_volume_hess(c: [f64; 3], x: &[[f64; 3]; 3], w: f64, project: bool) -> H9 {
    let a = [sub(x[0], c), sub(x[1], c), sub(x[2], c)];
    let mut h = [[0.0; 9]; 9];
    // H_{ij} = −[a_k]×/6 for cyclic (i, j, k); H_{ji} = its transpose.
    for (i, j, k) in [(0usize, 1usize, 2usize), (1, 2, 0), (2, 0, 1)] {
        let v = a[k];
        let skew = [[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]];
        for r in 0..3 {
            for cc in 0..3 {
                let val = -w * skew[r][cc] / 6.0;
                h[i * 3 + r][j * 3 + cc] = val;
                h[j * 3 + cc][i * 3 + r] = val;
            }
        }
    }
    if project {
        project_psd(&mut h);
    }
    h
}
