//! 3×3-block sparse symmetric system, factorized with `faer`'s sparse Cholesky. The symbolic
//! factorization is reused while the block pattern is unchanged. Rank-one sealed-gas terms are
//! applied with the Woodbury identity and never assembled.

use std::collections::HashMap;
use std::sync::Arc;

use faer::dyn_stack::{MemBuffer, MemStack};
use faer::perm::PermRef;
use faer::sparse::linalg::amd;
use faer::sparse::linalg::cholesky::{
    CholeskySymbolicParams, LltRef, SymbolicCholesky, SymmetricOrdering,
    factorize_symbolic_cholesky,
};
use faer::sparse::{Argsort, Pair, SparseColMat, SymbolicSparseColMat};
use faer::{Conj, Mat, Par, Side};

type SymbolicCache = (
    SymbolicSparseColMat<usize>,
    Argsort<usize>,
    Arc<SymbolicCholesky<usize>>,
);

pub struct BlockPattern {
    /// Lower-triangle block coordinates (row >= col) over free nodes.
    pub blocks: Vec<(u32, u32)>,
    pub map: HashMap<(u32, u32), u32>,
    n: usize,
    sym: Option<SymbolicCache>,
}

impl BlockPattern {
    pub fn new(n_free_nodes: usize) -> Self {
        let mut p = Self {
            blocks: Vec::new(),
            map: HashMap::new(),
            n: n_free_nodes,
            sym: None,
        };
        for i in 0..n_free_nodes as u32 {
            p.insert(i, i);
        }
        p
    }

    /// Adds block (a, b) in either order; returns true if the pattern grew.
    pub fn insert(&mut self, a: u32, b: u32) -> bool {
        let key = if a >= b { (a, b) } else { (b, a) };
        if self.map.contains_key(&key) {
            return false;
        }
        self.map.insert(key, self.blocks.len() as u32);
        self.blocks.push(key);
        self.sym = None;
        true
    }

    pub fn slot(&self, a: u32, b: u32) -> Option<(usize, bool)> {
        if a >= b {
            self.map.get(&(a, b)).map(|&s| (s as usize, false))
        } else {
            self.map.get(&(b, a)).map(|&s| (s as usize, true))
        }
    }

    fn scalar_pairs(&self) -> Vec<Pair<usize, usize>> {
        let mut out = Vec::with_capacity(self.blocks.len() * 9);
        for &(r, c) in &self.blocks {
            for i in 0..3 {
                for j in 0..3 {
                    if r == c && j > i {
                        continue;
                    }
                    out.push(Pair::new(r as usize * 3 + i, c as usize * 3 + j));
                }
            }
        }
        out
    }

    /// AMD on the node graph, expanded to the 3 DOFs per node so supernodes keep whole blocks.
    fn node_ordering(&self) -> Result<(Vec<usize>, Vec<usize>), String> {
        let n = self.n;
        let pairs: Vec<Pair<usize, usize>> = self
            .blocks
            .iter()
            .map(|&(r, c)| Pair::new(r as usize, c as usize))
            .collect();
        let (g, _) = SymbolicSparseColMat::try_new_from_indices(n, n, &pairs)
            .map_err(|e| format!("{e:?}"))?;
        let mut fwd = vec![0usize; n];
        let mut inv = vec![0usize; n];
        let mut mem =
            MemBuffer::try_new(amd::order_maybe_unsorted_scratch::<usize>(n, pairs.len()))
                .map_err(|e| format!("{e:?}"))?;
        amd::order_maybe_unsorted(
            &mut fwd,
            &mut inv,
            g.as_ref(),
            Default::default(),
            MemStack::new(&mut mem),
        )
        .map_err(|e| format!("{e:?}"))?;
        let fwd3: Vec<usize> = fwd
            .iter()
            .flat_map(|&f| [f * 3, f * 3 + 1, f * 3 + 2])
            .collect();
        let mut inv3 = vec![0usize; n * 3];
        for (i, &f) in fwd3.iter().enumerate() {
            inv3[f] = i;
        }
        Ok((fwd3, inv3))
    }

    fn ensure_symbolic(&mut self) -> Result<(), String> {
        if self.sym.is_some() {
            return Ok(());
        }
        let n = self.n * 3;
        let (sym, argsort) = SymbolicSparseColMat::try_new_from_indices(n, n, &self.scalar_pairs())
            .map_err(|e| format!("{e:?}"))?;
        let (fwd, inv) = self.node_ordering()?;
        let perm = PermRef::new_checked(&fwd, &inv, n);
        let chol = factorize_symbolic_cholesky(
            sym.as_ref(),
            Side::Lower,
            SymmetricOrdering::Custom(perm),
            CholeskySymbolicParams::default(),
        )
        .map_err(|e| format!("{e:?}"))?;
        self.sym = Some((sym, argsort, Arc::new(chol)));
        Ok(())
    }

    /// Nonzeros in the Cholesky factor (after `factorize`).
    pub fn factor_nnz(&self) -> usize {
        self.sym.as_ref().map_or(0, |s| s.2.len_val())
    }

    /// Factorizes `blocks + diag(shift)`; `vals` is indexed like `self.blocks`.
    pub fn factorize(&mut self, vals: &[[[f64; 3]; 3]], shift: &[f64]) -> Result<Factor, String> {
        self.ensure_symbolic()?;
        let (sym, argsort, chol) = self.sym.as_ref().unwrap();
        let mut v = Vec::with_capacity(self.blocks.len() * 9);
        for (&(r, c), blk) in self.blocks.iter().zip(vals.iter()) {
            for (i, row) in blk.iter().enumerate() {
                for (j, &val) in row.iter().enumerate() {
                    if r == c && j > i {
                        continue;
                    }
                    let mut x = val;
                    if r == c && i == j {
                        x += shift[r as usize * 3 + i];
                    }
                    v.push(x);
                }
            }
        }
        let mat = SparseColMat::<usize, f64>::new_from_argsort(sym.clone(), argsort, &v)
            .map_err(|e| format!("{e:?}"))?;
        let mut l = vec![0.0; chol.len_val()];
        // faer's parallel supernodal path is slower than sequential at these sizes (≤ 35k DOFs).
        let mut mem = MemBuffer::try_new(
            chol.factorize_numeric_llt_scratch::<f64>(Par::Seq, Default::default()),
        )
        .map_err(|e| format!("{e:?}"))?;
        chol.factorize_numeric_llt(
            &mut l,
            mat.as_ref(),
            Side::Lower,
            Default::default(),
            Par::Seq,
            MemStack::new(&mut mem),
            Default::default(),
        )
        .map_err(|e| format!("{e:?}"))?;
        Ok(Factor {
            chol: chol.clone(),
            l,
            n: self.n * 3,
        })
    }
}

pub struct Factor {
    chol: Arc<SymbolicCholesky<usize>>,
    l: Vec<f64>,
    n: usize,
}

impl Factor {
    /// Solves `(A + Σ w_k u_k u_kᵀ) x = b`.
    pub fn solve(&self, b: &[f64], rank1: &[(f64, Vec<f64>)]) -> Vec<f64> {
        let k = rank1.len();
        let mut rhs =
            Mat::<f64>::from_fn(
                self.n,
                1 + k,
                |i, j| if j == 0 { b[i] } else { rank1[j - 1].1[i] },
            );
        let mut mem = MemBuffer::new(self.chol.solve_in_place_scratch::<f64>(1 + k, Par::Seq));
        LltRef::new(&self.chol, &self.l).solve_in_place_with_conj(
            Conj::No,
            rhs.as_mut(),
            Par::Seq,
            MemStack::new(&mut mem),
        );
        let mut x: Vec<f64> = (0..self.n).map(|i| rhs[(i, 0)]).collect();
        if k == 0 {
            return x;
        }
        // (W⁻¹ + Uᵀ Z) y = Uᵀ x, then x -= Z y.
        let mut m = vec![vec![0.0; k]; k];
        let mut r = vec![0.0; k];
        for a in 0..k {
            let ua = &rank1[a].1;
            for c in 0..k {
                m[a][c] = (0..self.n).map(|i| ua[i] * rhs[(i, 1 + c)]).sum();
            }
            m[a][a] += 1.0 / rank1[a].0.max(1e-300);
            r[a] = (0..self.n).map(|i| ua[i] * x[i]).sum();
        }
        let y = dense_solve(m, r);
        for (c, yc) in y.iter().enumerate() {
            for (i, xi) in x.iter_mut().enumerate() {
                *xi -= rhs[(i, 1 + c)] * yc;
            }
        }
        x
    }
}

fn dense_solve(mut m: Vec<Vec<f64>>, mut r: Vec<f64>) -> Vec<f64> {
    let n = r.len();
    for col in 0..n {
        let piv = (col..n)
            .max_by(|&a, &b| m[a][col].abs().total_cmp(&m[b][col].abs()))
            .unwrap();
        m.swap(col, piv);
        r.swap(col, piv);
        let d = m[col][col];
        if d.abs() < 1e-300 {
            continue;
        }
        let (top, bot) = m.split_at_mut(col + 1);
        let pivot_row = &top[col];
        for (row_off, row_slice) in bot.iter_mut().enumerate() {
            let row = col + 1 + row_off;
            let f = row_slice[col] / d;
            for (dst, &src) in row_slice[col..n].iter_mut().zip(&pivot_row[col..n]) {
                *dst -= f * src;
            }
            r[row] -= f * r[col];
        }
    }
    let mut x = vec![0.0; n];
    for row in (0..n).rev() {
        let s: f64 = ((row + 1)..n).map(|c| m[row][c] * x[c]).sum();
        x[row] = if m[row][row].abs() > 1e-300 {
            (r[row] - s) / m[row][row]
        } else {
            0.0
        };
    }
    x
}
