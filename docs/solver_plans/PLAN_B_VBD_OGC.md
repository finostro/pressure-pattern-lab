# Plan B — Vertex Block Descent + Offset Geometric Contact Solver ("VBD")

**Branch:** `feature/b-vbd-ogc` · **Worktree:** `../inflatacad-rs-b` · **Status file:** `docs/solver_plans/STATUS_B.md`

## Goal

Add a second dynamic solver, selectable in the GUI as **VBD**, that:

- minimizes the implicit-Euler incremental potential with **real mass** (no 30–120× mass scaling, no mass floor, no frame damping beyond physical Rayleigh damping)
- converges to the true energy minimum, so it does not get softer at low iteration counts like XPBD
- handles contact with **OGC** (no crossings by construction, no CCD)
- keeps all existing telemetry (volumes, tensions, safety factors, gas, valves) so the UI works unchanged

The first deliverable runs on the CPU (rayon over vertex colors). A GPU port is a later milestone.

**References:**
- Chen, Liu, Yang, Yuksel, *Vertex Block Descent*, ACM TOG 43(4) 2024
- Chen et al., *Offset Geometric Contact*, ACM TOG 44(4) 2025
- literature review §2.5 and §3

## Hook

`src/sim/solver/vbd.rs`:
- `step_vbd(&mut self, frame_dt, substeps, iterations) -> bool` is called from `InflatableSolver::step` when `SolverMethod::Vbd` is selected.
- Return `true` once implemented.
- Set `VBD_AVAILABLE = true` when M2 passes.
- Put larger code in `src/sim/solver/vbd/*.rs` (declare with `mod` in `vbd.rs`). These are child modules of `solver`, so private fields are accessible.

**Reuse, don't duplicate:**
- `self.mesh`: `tri_inv_dm`, `tri_rest_area`, `rest_uv`, `bending_pairs`, `seam_stitches`, `weld_group`, `vert_area`, chamber tags
- `self.mat_table`: `MatParams` per triangle (moduli, J-curve, strengths, bending), `hinge_scale`, `vert_true_mass`
- gas: `step_chamber_gas_substeps`, `p_table`, valves
- `positions`, `prev_positions`, `velocities`, and all telemetry fields

## Steps / milestones

### M0 — Skeleton
- Build a greedy **vertex coloring**: vertices that share a triangle, hinge or stitch get different colors. Cache it per mesh. Add a `vbd_state: Option<VbdState>` field to `InflatableSolver`; this is the one allowed edit to the struct and its `new()`.
- **Seams: merge welded vertices into one degree of freedom** using `mesh.weld_group` / stitch pairs.
  - This removes the stiffest constraint class, which helps convergence a lot.
  - Seam tension is then read from the internal force across the seam line: the sum of membrane forces from each side's triangles.
  - Keep stiff stitch springs as a fallback for seams that start out open.
- Integration step:
  - `y = x + h·v + h²·g`
  - per color: for each vertex, `x_i ← x_i − H_i⁻¹ g_i` (3×3 block, SPD-projected)
  - then `v = (x − x_prev)/h`
  - `h = frame_dt/substeps`, and `iterations` VBD sweeps per step

### M1 — Membrane and bending energies (matching XPBD constitutive behavior)
- Per triangle, use the deformation gradient from `tri_inv_dm`.
  - Warp/weft stretch energy `½·k·(|F·a| − 1 − offset)²`, using the bilinear J-curve from `MatParams` (`MatSolve::branch` in `solver.rs` holds the reference logic).
  - Compression floor at 1.5%.
  - Trellis shear with `g_bias` plus a lock beyond `sin_lock`.
- Per-vertex gradient and 3×3 Hessian contributions. Use the Gauss–Newton or PSD-projected Hessian.
- Dihedral hinge bending energy with `B·hinge_scale·geom_weight`, including cross-seam hinges.
- Rayleigh damping `k_d·H_i·(x_i − x_i^t)/h`, as in the VBD paper.
- **Test:** uniaxial orthotropic Hooke (warp/weft/bias) within 2%; J-curve strain matches `verify_per_piece_material_jcurve…` within 2%.

### M2 — Pressure, gas and boundary conditions
- Regulated pressure is the potential `−p·V`.
  - Per-vertex gradient: `−p·Σ (area-weighted normal)/3` over incident triangles, using welded positions.
  - **The per-vertex Hessian block of V is zero** (V is linear in each single vertex), so pressure is a force only.
- Sealed chambers: `−nRT·ln V`. Its per-vertex block is `nRT·g_i g_iᵀ / V²` (rank one, PSD).
- Update V after each color sweep, or once per iteration. Document which.
- Couple to `step_chamber_gas_substeps` once per substep.
- Floor, press plate and `stabilize_base`: as energies or hard projections per vertex.
- `stabilize_base` should be a **hard pin** (fixed degrees of freedom), not a partial snap (handoff §1c #2).
- Telemetry: fill volumes, pressures, flow, and `tri_lambdas` or tensions so `compute_cloth_strain_and_tension` works.
  - Preferred: add a VBD readout that writes the per-triangle `(n_u, n_v, n_p)` tensions from stress, plus `tri_util`.
- Set `VBD_AVAILABLE = true`.
- **Tests:**
  - Barlow hoop and axial tension on the cylinder test geometry within 2%
  - `tube.json` volume within 1% of the XPBD Validation preset
  - sealed Boyle's-law error < 0.5%

### M3 — OGC contact
- Offset geometry: vertex–face and edge–edge contact energies, active within `d = contact_thickness_m`, with orthogonal contact forces.
- Per-vertex conservative displacement bound `b_v` from distances to nearby primitives. Clamp each vertex update, and re-detect when a bound saturates (as in the OGC paper).
- Friction: IPC-style lagged smoothed Coulomb on the tangential relative displacement.
- **Tests:** knee preset and the two-concentric-tube case (same geometry as plan A test 1) have zero intersections over the whole run; press-plate force balance within 1%.

### M4 — Real-time dynamics check
- Free fall of a sheet with gravity on: center-of-mass acceleration within 1% of g (XPBD gives g/30 to g/1000).
- Pressurized cantilever (`horizontal_cantilever_tube.json`): tip deflection vs. Fichter. Target within 10% at the default iteration budget (XPBD Balanced is +79%).
- Report the first natural frequency of the cantilever, from a ring-down, against the Euler–Bernoulli estimate. Informational only.

### M5 — Performance and iteration budget
- Map the GUI quality presets to (substeps, iterations) for VBD. A separate mapping is allowed inside `vbd.rs`, but don't change `SimQuality`.
- Add Chebyshev acceleration (VBD paper §4).
- Report ms/frame on `tube.json` (2 cm, 1 cm) and the knee preset versus XPBD CPU.

### M6 (optional, after merge) — GPU port
Per-color WGSL kernels. This becomes its own plan once the CPU version is validated.

## Acceptance

- Selecting "VBD" in the GUI runs the knee preset, `tube.json` and the lifting arm without crashes or visible crossings.
- The M1–M4 tests pass in `src/tests_vbd.rs`, and the full existing suite stays green (XPBD unchanged).
- `STATUS_B.md` has a table comparing VBD and XPBD: accuracy (Barlow, cantilever, Boyle, peak-tension mesh convergence) and cost.

## Risks

| Risk | Mitigation |
|---|---|
| Stiff membrane (E·t ≈ 4·10⁴ N/m) vs. soft bending: slow convergence | Weld merging (M0), Chebyshev (M5), substeps; report iterations to reach residual < 1e-6 |
| Pressure follower load is non-conservative on open surfaces | All chambers are closed (welded); check the per-chamber net force and torque is about 0 (Lit. analysis N1) |
| Real-mass dynamics expose the startup flat-panel snap | Physical pressure ramp only (valve/regulator), no artificial envelope; document any added ramp |
| Tension readout differs from XPBD λ readout | Readout from stress; compare with XPBD Validation on `tube.json` (median tension within 3%) |
