//! Small dense helpers: 3-vectors and symmetric PSD projection.

pub fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

pub fn add(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

pub fn scale(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

pub fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

pub fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

pub fn norm(a: [f64; 3]) -> f64 {
    dot(a, a).sqrt()
}

/// Cyclic Jacobi eigen-decomposition of a symmetric matrix. Returns (eigenvalues, eigenvectors as columns).
pub fn sym_eigen<const N: usize>(m: &[[f64; N]; N]) -> ([f64; N], [[f64; N]; N]) {
    let mut a = *m;
    let mut v = [[0.0; N]; N];
    for (i, row) in v.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    let scale: f64 = a.iter().flatten().map(|x| x * x).sum::<f64>().sqrt();
    if scale == 0.0 {
        return ([0.0; N], v);
    }
    for _ in 0..60 {
        let mut off = 0.0;
        for (i, row) in a.iter().enumerate() {
            for &val in &row[(i + 1)..N] {
                off += val * val;
            }
        }
        if off.sqrt() <= 1e-15 * scale {
            break;
        }
        for p in 0..N {
            for q in (p + 1)..N {
                let apq = a[p][q];
                if apq.abs() <= 1e-300 {
                    continue;
                }
                let theta = (a[q][q] - a[p][p]) / (2.0 * apq);
                let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                let t = if theta == 0.0 { 1.0 } else { t };
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for row in a.iter_mut() {
                    let akp = row[p];
                    let akq = row[q];
                    row[p] = c * akp - s * akq;
                    row[q] = s * akp + c * akq;
                }
                let (left, right) = a.split_at_mut(q);
                for (apk, aqk) in left[p].iter_mut().zip(right[0].iter_mut()) {
                    let old_p = *apk;
                    let old_q = *aqk;
                    *apk = c * old_p - s * old_q;
                    *aqk = s * old_p + c * old_q;
                }
                for row in v.iter_mut() {
                    let vkp = row[p];
                    let vkq = row[q];
                    row[p] = c * vkp - s * vkq;
                    row[q] = s * vkp + c * vkq;
                }
            }
        }
    }
    let mut w = [0.0; N];
    for i in 0..N {
        w[i] = a[i][i];
    }
    (w, v)
}

/// Clamps negative eigenvalues of a symmetric matrix to zero in place.
pub fn project_psd<const N: usize>(m: &mut [[f64; N]; N]) {
    let (w, v) = sym_eigen(m);
    if w.iter().all(|&x| x >= 0.0) {
        return;
    }
    for i in 0..N {
        for j in i..N {
            let mut s = 0.0;
            for k in 0..N {
                if w[k] > 0.0 {
                    s += w[k] * v[i][k] * v[j][k];
                }
            }
            m[i][j] = s;
            m[j][i] = s;
        }
    }
}
