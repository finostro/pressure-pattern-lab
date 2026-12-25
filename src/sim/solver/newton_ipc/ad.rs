//! Second-order forward-mode automatic differentiation (value, gradient, Hessian) for small
//! element energies whose closed-form Hessians are error-prone (dihedral angle, IPC distances).

use std::ops::{Add, Div, Mul, Neg, Sub};

#[derive(Clone, Copy, Debug)]
pub struct HD<const N: usize> {
    pub v: f64,
    pub g: [f64; N],
    pub h: [[f64; N]; N],
}

impl<const N: usize> HD<N> {
    pub fn cst(v: f64) -> Self {
        Self {
            v,
            g: [0.0; N],
            h: [[0.0; N]; N],
        }
    }

    pub fn var(v: f64, i: usize) -> Self {
        let mut r = Self::cst(v);
        r.g[i] = 1.0;
        r
    }

    /// Applies a scalar function with derivatives `d1`, `d2` at `self.v`.
    pub fn chain(self, v: f64, d1: f64, d2: f64) -> Self {
        let mut r = Self::cst(v);
        for i in 0..N {
            r.g[i] = d1 * self.g[i];
        }
        for i in 0..N {
            let gi = d2 * self.g[i];
            for j in 0..N {
                r.h[i][j] = d1 * self.h[i][j] + gi * self.g[j];
            }
        }
        r
    }

    pub fn sqrt(self) -> Self {
        let s = self.v.sqrt();
        self.chain(s, 0.5 / s, -0.25 / (s * self.v))
    }

    pub fn recip(self) -> Self {
        let r = 1.0 / self.v;
        self.chain(r, -r * r, 2.0 * r * r * r)
    }

    pub fn scale(self, s: f64) -> Self {
        let mut r = self;
        r.v *= s;
        for (g, row) in r.g.iter_mut().zip(r.h.iter_mut()) {
            *g *= s;
            for h in row.iter_mut() {
                *h *= s;
            }
        }
        r
    }

    /// `atan2(y, x)` with `self = y`.
    pub fn atan2(self, x: Self) -> Self {
        let y = self;
        let r2 = x.v * x.v + y.v * y.v;
        let fy = x.v / r2;
        let fx = -y.v / r2;
        let r4 = r2 * r2;
        let fyy = -2.0 * x.v * y.v / r4;
        let fxx = -fyy;
        let fxy = (y.v * y.v - x.v * x.v) / r4;
        let mut r = Self::cst(y.v.atan2(x.v));
        for i in 0..N {
            r.g[i] = fy * y.g[i] + fx * x.g[i];
        }
        for i in 0..N {
            for j in 0..N {
                r.h[i][j] = fy * y.h[i][j]
                    + fx * x.h[i][j]
                    + fyy * y.g[i] * y.g[j]
                    + fxx * x.g[i] * x.g[j]
                    + fxy * (x.g[i] * y.g[j] + y.g[i] * x.g[j]);
            }
        }
        r
    }
}

impl<const N: usize> Add for HD<N> {
    type Output = Self;
    fn add(mut self, o: Self) -> Self {
        self.v += o.v;
        for i in 0..N {
            self.g[i] += o.g[i];
            for j in 0..N {
                self.h[i][j] += o.h[i][j];
            }
        }
        self
    }
}

impl<const N: usize> Sub for HD<N> {
    type Output = Self;
    fn sub(mut self, o: Self) -> Self {
        self.v -= o.v;
        for i in 0..N {
            self.g[i] -= o.g[i];
            for j in 0..N {
                self.h[i][j] -= o.h[i][j];
            }
        }
        self
    }
}

impl<const N: usize> Neg for HD<N> {
    type Output = Self;
    fn neg(self) -> Self {
        self.scale(-1.0)
    }
}

impl<const N: usize> Mul for HD<N> {
    type Output = Self;
    fn mul(self, o: Self) -> Self {
        let mut r = Self::cst(self.v * o.v);
        for i in 0..N {
            r.g[i] = self.v * o.g[i] + o.v * self.g[i];
        }
        for i in 0..N {
            for j in 0..N {
                r.h[i][j] = self.v * o.h[i][j]
                    + o.v * self.h[i][j]
                    + self.g[i] * o.g[j]
                    + o.g[i] * self.g[j];
            }
        }
        r
    }
}

impl<const N: usize> Div for HD<N> {
    type Output = Self;
    #[allow(clippy::suspicious_arithmetic_impl)]
    fn div(self, o: Self) -> Self {
        self * o.recip()
    }
}

/// Scalar usable by the generic distance/energy formulas: plain `f64` or an `HD` number.
pub trait Sc:
    Copy + Add<Output = Self> + Sub<Output = Self> + Mul<Output = Self> + Div<Output = Self>
{
    fn c(v: f64) -> Self;
    fn val(&self) -> f64;
    fn sqrt(self) -> Self;
    fn atan2(self, x: Self) -> Self;
}

impl Sc for f64 {
    fn c(v: f64) -> Self {
        v
    }
    fn val(&self) -> f64 {
        *self
    }
    fn sqrt(self) -> Self {
        f64::sqrt(self)
    }
    fn atan2(self, x: Self) -> Self {
        f64::atan2(self, x)
    }
}

impl<const N: usize> Sc for HD<N> {
    fn c(v: f64) -> Self {
        HD::cst(v)
    }
    fn val(&self) -> f64 {
        self.v
    }
    fn sqrt(self) -> Self {
        HD::sqrt(self)
    }
    fn atan2(self, x: Self) -> Self {
        HD::atan2(self, x)
    }
}

pub fn vsub<S: Sc>(a: [S; 3], b: [S; 3]) -> [S; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

pub fn vdot<S: Sc>(a: [S; 3], b: [S; 3]) -> S {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

pub fn vcross<S: Sc>(a: [S; 3], b: [S; 3]) -> [S; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// Lifts `pts` (each 3 coordinates) into independent AD variables numbered consecutively.
pub fn lift<const N: usize, const K: usize>(pts: [[f64; 3]; K]) -> [[HD<N>; 3]; K] {
    let mut out = [[HD::cst(0.0); 3]; K];
    for (k, p) in pts.iter().enumerate() {
        for c in 0..3 {
            out[k][c] = HD::var(p[c], k * 3 + c);
        }
    }
    out
}
