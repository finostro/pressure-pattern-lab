# Plan C — Static Newton + IPC Barrier Contact Solver ("Newton-IPC")

**Branch:** `feature/c-newton-ipc` · **Worktree:** `../inflatacad-rs-c` · **Status file:** `docs/solver_plans/STATUS_C.md`

## Goal

Add a reference-grade **quasi-static equilibrium solver**, selectable in the GUI as **Newton-IPC**, for validation and benchmarks (du Pasquier DP-0/DP-1, Barlow, Fichter). It finds the energy minimum directly. Its results do not depend on iteration count, and the contact barrier guarantees that no layer passes through another. It is not meant to be real-time. Each GUI frame advances the solve within a time budget and shows convergence.

**References:**
- Li et al., *Incremental Potential Contact*, ACM TOG 2020
- Li, Kaufman, Jiang, *Codimensional IPC*, ACM TOG 2021
- Li et al., *Additive CCD*, ACM TOG 2021
- IPC Toolkit (MIT), whose distance and barrier derivatives can be ported
- literature review §3, §4.1 and §7

## Hook

`src/sim/solver/newton_ipc.rs`:
- `step_newton_ipc(&mut self, frame_dt, substeps, iterations) -> bool`, called from `InflatableSolver::step` when `SolverMethod::NewtonIpc` is selected.
- Set `NEWTON_IPC_AVAILABLE = true` when M2 passes.
- Put submodules in `src/sim/solver/newton_ipc/*.rs`.
- Add a `newton_state: Option<NewtonState>` field to `InflatableSolver`; this is the one allowed edit to the struct and its `new()`.

**Dependency:** add `faer` to `Cargo.toml` for sparse Cholesky / LDLᵀ. This is plan C's only change to `Cargo.toml`.

**FFI to ipctk is rejected:** it needs a C++ toolchain in CI (`.github/workflows/ci.yml`) and on all three OSes. Port the closed-form distance functions and their derivatives to Rust instead.

## Formulation

Minimize over the degrees of freedom `x`, at load factor `s ∈ [0, 1]`:

```
E(x) = Ψ_membrane + Ψ_bend + Ψ_gravity
     − s·p·V(x)            regulated chambers
     − n R T ln V(x)       sealed chambers (isothermal per solve)
     + κ·Σ b(d_k(x))       IPC barrier, d̂ = contact_thickness_m
     + Ψ_floor/plate       barrier against planes
     [+ ½·(M/h²)‖x − x̃‖²]  optional inertia regularizer
```

Notes:
- **Degrees of freedom:** merge welded seam vertices (`mesh.weld_group` / stitch pairs) into single DOFs.
  - Seam tension = internal force across the seam line, from each side's triangle forces. This is exact at equilibrium.
  - Fix `stabilize_base` / base vertices as Dirichlet DOFs.
- **Membrane and bending:** the same constitutive law as XPBD and plan B:
  - orthotropic warp/weft stretch with the J-curve, 1.5% compression floor, trellis shear plus lock
  - dihedral hinge with `hinge_scale`
  - analytic gradients and Hessians
- **Pressure Hessian:** `−p·∂²V` has off-diagonal skew blocks per triangle and is indefinite. Assemble it, then PSD-project per element.
  - Sealed: `nRT(g gᵀ/V² − H_V/V)`. The dense rank-one `g gᵀ` is handled by Sherman–Morrison on the factored sparse matrix. Do not assemble it.
- **Start from flat panels:** the problem is singular at `s = 0` with no out-of-plane stiffness. Use pressure **continuation** (`s` from 0 to 1 in load steps) plus the inertia regularizer with large `h` (about 0.05–0.2 s). Drop the regularizer for the final steps at `s = 1`.
- **Barrier:** `b(d) = −(d − d̂)² ln(d/d̂)` for `d < d̂`.
  - Point–triangle and edge–edge distances, with mollified edge–edge for near-parallel edges.
  - Adaptive κ as in IPC.
  - Candidate pairs from the existing spatial hash (or A's `contact.rs` after merging).
- **Line search:** limit each step to the largest `α` that is crossing-free by ACCD, then Armijo backtracking. Converge when `‖∇E‖∞ < tol·(p·avg_edge²)` and the Newton decrement is small.
- **Friction:** not in v1. Statics on a pinned base don't need it. Add IPC lazy friction in M6 if the floor or plate need sliding.

## Steps / milestones

### M0 — Foundations
- DOF map with welds and Dirichlet constraints.
- Element energy, gradient and Hessian for membrane and bending.
- **Finite-difference gradient and Hessian checks** for every term (relative error < 1e-6).

### M1 — Newton loop
- Sparse assembly with `faer` Cholesky (LDLᵀ fallback), PSD projection, Armijo line search.
- Load continuation, convergence telemetry.
- GUI behavior: each `step_newton_ipc` call runs Newton iterations up to a time budget (about 50 ms) and updates `positions`, so the viewport shows progress.
- Telemetry fields: residual (reuse `convergence_residual`), load factor, line-search α, active barrier count, and a "converged" flag. Show them in the inspector. The `inspector.rs` edit is small; record it in the STATUS file.

### M2 — Pressure and gas
- `−pV` and `−nRT ln V` with the Hessians above.
- Write tensions and `tri_util` per triangle from the converged stress, so safety factors work.
- Set `NEWTON_IPC_AVAILABLE = true`.
- **Tests:**
  - Barlow hoop and axial within 1%
  - `tube.json` volume within 0.5% of analytic
  - Boyle's law < 0.1%
  - Niiyama pouch contraction within 3% of 36.3%

### M3 — Bending and gravity
- **Test:** pressurized cantilever vs. Fichter within 5% (XPBD Balanced is +79%); gravity sag vs. analytic.

### M4 — IPC contact
- Barrier, ACCD-filtered line search, floor and plate planes.
- **Tests:**
  - zero intersections on the knee preset and the two-concentric-tube case (same as plan A test 1); report contact pressure against the analytic split
  - press-plate force balance within 0.5%

### M5 — Benchmarks
- Mesh-convergence table of peak tension and safety factor on `tube.json`, 2.5 → 0.5 cm. This is the reference for Item 8 and for plans A and B.
- du Pasquier DP-0, and DP-1 if the pattern is available (`docs/literature/du-pasquier-2023/`).

### M6 (optional)
- Lazy IPC friction.
- Strain-limit barrier (C-IPC).
- Performance work: reuse the symbolic factorization, warm starts.

## Acceptance

- "Newton-IPC" in the GUI converges on `tube.json`, the knee preset and the 50 cm lifting arm. It shows progress and the converged flag, with no crossings.
- The M0–M4 tests pass in `src/tests_newton_ipc.rs`, and the existing suite stays green.
- `STATUS_C.md` has the reference table (Barlow, Fichter, Boyle, mesh convergence) that plans A and B are compared against.

## Risks

| Risk | Mitigation |
|---|---|
| Buckling and wrinkling make the energy non-convex, so Newton stalls | Continuation plus the inertia regularizer; PSD projection; report the load factor reached |
| Barrier stiffness on thin layers (d̂ ≈ 1 mm) gives ill-conditioning | Adaptive κ; d̂ from `contact_thickness_m`; LDLᵀ fallback |
| Cost on fine meshes (≥ 20k DOFs) | Offline use is acceptable; reuse the symbolic factorization; time budget per frame |
| Rank-one sealed-gas term breaks sparsity | Sherman–Morrison; never assemble it |
