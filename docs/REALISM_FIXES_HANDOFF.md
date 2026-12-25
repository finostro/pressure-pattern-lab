# Simulation Realism Fixes — Handoff

**Date:** 2026-11-27  
**Reference Docs:**
- [`docs/SIMULATION_REALISM_REPORT.md`](SIMULATION_REALISM_REPORT.md) — Revision 2, §13 priority order
- [`docs/SIMULATION_REALISM_REPORT_ANALYSIS.md`](SIMULATION_REALISM_REPORT_ANALYSIS.md) — companion audit of the original report

---

## 1. Current Status — Green Build & 59 / 59 Tests Passing (Items 1–4, 6, 8–13 Complete)

**Done:** §13 Items 1, 2, 3, 4, 6 (except warp–weft coupling), 8, 9, 10, 11, 12, and 13, plus all correctness bugs from the companion audit.  
**Skipped:** Item 5 (True-Time Dynamics semantics — user decision).  
**Blocked:** Item 7 (Physical preset calibration — awaiting real lab measurements from the user; no fabricated data).

- **Last verified test run:** `cargo test --release -- --test-threads=2` → **`59 passed; 0 failed`** (240.7 s, including all headless Vulkan GPU tests).
- **No partial work in progress.**
- **Note on running GPU tests:** Headless Vulkan works directly in the standard environment (`XDG_RUNTIME_DIR` stderr warnings are benign). Running with `--test-threads=2` avoids Vulkan queue contention across heavy GPU tests.
- **Not run:** `cargo fmt`, because the tree was not rustfmt-clean to begin with.

---

## 1b. Independent Review of Items 1–3 & 13 (2026-11-27, second agent)

- **Full suite:** first run 50/51. `verify_gpu_120cm_2chamber_lifting_arm_valves` failed with `ov_u1 = 0.0304 L` (limit 0.01). Rerun alone 3×: all passed, but the results move between runs (DOWN2 −38.1 to −42.3 cm, seam SF 0.98 to 1.03) **using `step_sync`**. So the GPU path is still **not bit-deterministic**. The parity test's "strict determinism" check only allows ±0.02 SF/L over 90 frames, which hides divergence over long runs with contacts. Contact accumulation uses fixed-point atomics, so the source is still unknown (candidates: hash-bucket append order feeding any order-dependent pass, or `max_contacts` truncation). Treat that test as flaky under load.
- **Verified correct by reading the code:**
  - The GPU per-substep gas update matches CPU `step_chamber_gas_substeps` line for line, including the inflate cap.
  - Readback slots are harvested oldest-first.
  - The cross-seam hinge uses the welded-midpoint inverse mass `wa·wb/(wa+wb)` = 1/(ma+mb), and both lips move by the same dx, so momentum is conserved.
  - Disabling all 105 cross-seam hinges on `tube.json` does not change the result, so the hinges are not behind the drift below.
- **Nit:** the T-junction comment says all-pairs with `k/(n−1)` is "mathematically identical" to a massless hub. The Y–Δ equivalent is `k_hub/n`. The code actually keeps per-member stiffness constant, which is a defensible choice, but the claim is not exact.

## 1c. Item 4 — Done (Validation preset + stabilization disclosure)

Modified: `src/ui/prefs.rs`, `src/ui/app.rs`, `src/ui/inspector.rs`, `src/sim/solver.rs`, `src/sim/gpu_solver.rs`, `src/tests.rs`

- `SimQuality::Validation` = 96×6 with the startup envelope and backtracking off (`stabilization_enabled()`), applied on both backends via `set_stabilization_modes` (new on GPU) at startup, on rebuild, and on preset change.
- `SimTelemetry` gains:
  - `stabilization_flags` (`STAB_STARTUP`, `STAB_BACKTRACK`, `STAB_COOLDOWN`, `STAB_DISP_CLAMP`, `STAB_SPEED_CLAMP`, plus `stabilization_reasons()`)
  - `convergence_residual`: max |Δx| in the final iteration ÷ mean edge length; CPU only, NaN on GPU
  - `effective_mass_ratio`
- The inspector shows a "⚠ Stabilized: …" badge and a residual/inertia line.
- A separate `stabilization_modified_physics: bool` was not added: a nonzero `stabilization_flags` means the same thing.
- The displacement and speed clamps are **kept but reported**, not disabled. Clamp firing is recorded through `AtomicBool`s inside the parallel clamp loops and accumulated per attempt.
- On GPU, `stabilization_flags()` is derived from solver state (step count, cooldown, last backtrack), and clamp flags are not reported.
- A residual-driven iteration count was **not** implemented; the residual is only reported.
- Test: `verify_validation_mode_disables_stabilization_and_reports_residual` (tube.json, 2 cm). Analytic V = 7.27 L; Balanced gives 7.49 L (residual 1e-2), Validation gives 7.43 L (residual 6e-6).
- **New realism findings from Validation mode** (not fixed; add to report):
  1. **The speed clamp fires every frame at steady state in Balanced** (`tube.json`, 0.5 cm), so it is acting as hidden damping.
  2. **`stabilize_base` is a per-iteration partial snap** (0.75/0.95 toward the initial pose, `solver.rs` `project_floor_and_base` and the iteration loop, mirrored on GPU). The pin gets stiffer with substeps×iterations, and the adjacent stitch λ absorbs the fight. On `tube.json` (0.5 cm) the cap seam reads 22 → 33 → 92 → 183 N/cm for 36×2 → 96×2 → 96×6 → 144×6, which flags a false "Seam Rip". With `stabilize_base = false` it stays at about 20 N/cm. **Fixed:** the growth came from the two sewn lips being pinned to points about 0.15 mm apart (the modelled seam gap), so stitch and pin undid each other every iteration. Pinned vertices sewn together now share one averaged target (`SimMesh::base_pin_targets`, used by the CPU, GPU and Newton solvers). The partial snap itself is unchanged. Guarded by `pinned_base_seam_tension_does_not_grow_with_solver_effort`.
  3. **Balanced is under-converged on fine meshes:** tube.json at 0.5 cm has median strain 3.8% (36×2) vs 1.6% (96×6), against about 1% analytic hoop strain. The default preset makes fabric roughly 2–3× too soft at fine resolution.
  4. **At 0.5 cm and ≥ 96 substeps, `tube.json` settles at 6.4 L**, below its unstretched 7.07 L. It also slowly rotates as a rigid body (no gravity, no base), so spurious angular momentum is being injected. At 48 substeps it settles at 7.49 L, straight. Root cause not found. The first-frame volume drop grows with substeps (7.05 → 6.41 L at frame 1).

## 1d. Item 5 — Skipped by user decision (2026-11-27)

## 1e. Item 6 — Done (except warp–weft coupling)

Modified: `src/sim/materials.rs` (new), `src/sim/mod.rs`, `src/model/types.rs` (plus every `FabricMaterial`/`PatternPiece` literal in `src`), `src/sim/solver.rs`, `src/sim/gpu_solver.rs`, `src/sim/gpu_shaders.wgsl`, `src/ui/inspector.rs`, `src/tests.rs`

- **New module `src/sim/materials.rs`** (`MaterialTable`, `MatParams`), built from the project + mesh and shared by CPU and GPU. It provides:
  - per-triangle material index
  - per-edge isotropic stiffness scale
  - per-hinge bending scale
  - real nodal mass (area-weighted gsm, same formula as before for single-material projects)
- **New `FabricMaterial` fields**, all `Option` with `serde(default)`, so old JSON loads unchanged:
  - `weft_break_strength_n_per_cm`
  - `weft_bending_factor`
  - `warp_crimp_pct` and `weft_crimp_pct`
  - `toe_stiffness_ratio`
- **New `PatternPiece.material_override: Option<FabricMaterial>`.**
- **J-curve:** bilinear. Toe modulus `toe·E` up to the crimp strain, then `E` with rest offset `crimp·(1−toe)`, so λ (force) is continuous at the knee. CPU uses `MatSolve::branch`; WGSL uses `jcurve_branch`. Isotropic (edge) mode has no J-curve.
- **Directional bending:** the hinge rigidity is `B_warp·du² + B_weft·dv²` over the edge length squared, in the grain frame. Cross-seam hinges average the two sides. The result is baked into `geom_weight` on GPU; on CPU it is the `hinge_scale` multiplier.
- **Directional / per-piece strength:**
  - Per-triangle utilization is `max(n_warp/S_warp, n_weft/S_weft, n_principal/max(S))` (EMA, area-weighted to vertices), and cloth SF = 1 / max utilization. This equals the old `S/T` when the strengths are equal.
  - On GPU this uses `TriLambdaGpu.tri_util` and atomic slot 128 (`STATE_ATOMIC_COUNT` 132), reduced in `gather_vert_strain_tension`, which now has 8 storage bindings — the wgpu default limit.
  - Seam strength stays project-level.
- **GPU:**
  - `WovenTriGpu._pad` is now `mat: u32`.
  - `mat_buf` (`MatGpu` ratios relative to material 0) is woven binding 5.
  - `bends_buf` is stored and re-uploaded on live updates.
  - The bend clamp moved to upload time: `max(gw,0.5)·scale`.
- **UI:**
  - The project fabric grid gains Weft Break, Weft/Warp Bending, Crimp, and Toe Stiffness.
  - The piece inspector has a "Piece Fabric" combo (Project or a preset) plus editable stiffness, gsm, strength, and woven rows.
- **Tests:**
  - `verify_per_piece_material_jcurve_directional_strength_and_bending` (CPU): J-curve 1.264% vs 1.25% exact; override E/2 1.003% vs 1.0%; weak-weft SF drops 4× only when the load is along the weft; hinge scales match the formula exactly.
  - `verify_gpu_vs_cpu_per_piece_material_and_jcurve_parity` (multi-material, J-curved tube): CPU 7.900 L, SF 3.42; GPU 7.907 L, SF 3.26.
- **Not done:** warp–weft Poisson/crimp interchange coupling. Presets remain linear, because calibrating them needs lab data (Item 7).

## 2. Completed Work (Items 1, 2, 3, 13 & Audit Bugs)

### Item 1 & Item 13 — GPU Solver Parity, Telemetry & Async Readback
Modified: `src/sim/gpu_shaders.wgsl`, `src/sim/gpu_solver.rs`, `src/tests.rs`

1. **Non-finite / NaN detection on GPU:** Added `ST_NON_FINITE = 127u` in `state_atomic`; cleared in `frame_reset_telemetry`, set in `build_render_verts` via `!(abs(p.x) < 1e6)` before WGSL clamping, and checked in `is_gpu_instability_detected`.
2. **Ordered double-buffered async readback harvest:** Added `frame_seq`, `frame_dt`, `next_readback_seq`, `last_harvested_seq`, and `harvest_ready_slots_in_order()` (oldest `frame_seq` first, rejecting stale generations/sequences) used in both `step_async` and `step_sync`. Extended `step_async` startup sync guard to `step_count < 24` so the 20-frame startup ramp is deterministic.
3. **GPU-owned live sealed gas + per-substep valve/hose flow:**
   - Split GPU-owned `LiveGasGpu` (`p_gauge_pa, air_mass_kg, temp_k, last_vol_m3, flow_accum_kg`) from read-only `GasCtrlGpu` (`gas_ctrl_buf`, binding 4 of `bg_gas`), with `frame_init_sealed_gas` shader and `STATE_F32_COUNT = 136` (`[104..136]` for `flow_accum_kg`).
   - Replaced stale frame-level CPU valve flow and the unphysical 25%/substep vent dump with exact per-substep WGSL `gpu_orifice_mass_flow_kg_s`, `gpu_hose_pressure_drop_pa`, and `gpu_coupled_valve_hose_flow_kg_s` (ISO 6358 + Darcy–Weisbach + 24-step bisection) in `update_sealed_gas_substep`, matching CPU's inflate cap `res_pa.max(350_000.0)`.
   - Zeroes `state_f32_gas[40 + vol_slot]` when `!sealed_active` so `apply_telemetry_snapshot` never overwrites regulated ramp pressures.
4. **Indirect-gated contact stitch pass:** Expanded `indirect_dispatch_buf` to `(3 + stitch_color_slots.len()) * 4` `u32`s; `prepare_contact_indirect` zeroes stitch dispatch workgroups when `cnt == 0`, and `gpu_solver.rs` dispatches `project_stitches` in contact round 0 via `dispatch_workgroups_indirect`.
5. **GPU isotropic cloth tension & SF:** Added `else` branch in `eval_tri_strain_tension` computing `(e_iso * eps_max) / 100.0` (0.75/0.25 EMA) instead of reporting `0.0 N/cm` / `SF = 99.9`.
6. **VRAM checkpointing & lowest-`crumple_score` fallback:** Checkpointed `tri_lambdas_buf`, `stitches_buf`, `edges_buf`, `live_gas_buf` (`ckpt_*_buf`) and restored `last_volumes` on rollback; cleared `edges_buf` in `reset()`; added CPU-matching lowest-`crumple_score` retry fallback in `step_sync`.
7. **Arbitrary chamber IDs on GPU:** Mapped arbitrary chamber IDs (`>= 32`) densely to GPU slots `0..32` via `chamber_slot_map`.
8. **Parity regression test:** Added `verify_gpu_vs_cpu_peak_tension_sf_and_isotropic_parity` in `src/tests.rs` (verifies `tube.json` volume/cloth/seam/SF parity, GPU isotropic tension > 5 N/cm, `step_sync` determinism, and `step_async` parity on 50 cm lifting arm) and re-verified `verify_lifting_arm_high_res_and_true_time_mass_scaling` passes cleanly.

### Item 2 — Seams, Cross-Seam Bending & Multi-Way T-Junctions
Modified: `src/sim/mesher.rs`, `src/sim/solver.rs`, `src/sim/gpu_solver.rs`, `src/sim/gpu_shaders.wgsl`, `src/model/presets.rs`

1. **6-vertex welded-edge cross-seam bending hinges:** Added `e0_b, e1_b` to `BendingPair` (`BendGpu` on GPU, replacing `_p0, _p1`; `partition_elements` widened to `[usize; 6]` and GPU `bend_verts` graph coloring includes `e0_b, e1_b`). Both `solver.rs` and `gpu_shaders.wgsl` evaluate the dihedral on welded midpoints with combined inverse mass `we = (wa * wb) / (wa + wb)` and displace both seam lips identically (zero stitch shear, exact momentum conservation). Applied to smooth 2-member boundary shell seams (whole-seam `cos_th >= 0.85`, per-segment initial gap `<= (h*0.01*0.35).max(0.006)`, skipping `FoldBack`, 90° caps, and 44° miter seams) with `1.0×` base cloth `geom_weight`.
2. **Symmetric multi-way T-junction stiffness & per-seam resultant force reporting:**
   - Replaced over-stiffened `k(k-1)/2` clique weights with massless-hub-equivalent `SeamStitch.stiffness_scale = 1.0 / (n_members - 1)` (`eff_alpha = seam_alpha / stiffness_scale` on CPU & GPU), rendered all member branches in `seam_render_edges` for 3+ way seams.
   - Accumulated vector stitch forces per unique `(seam_idx, vertex)` multi-way node (`stitch_mw_nodes` on CPU; `StitchGpu.node_a / node_b` + `clear_seam_force_accum` / `accum_multiway_seam_forces` reusing `delta_fixed_buf` and clearing it after `update_stitch_tensions` on GPU). Accumulating per `(seam_idx, vertex)` avoids ~2× under-reporting on baffle T-junctions *and* prevents 2× double-counting at bellows lens tips where two distinct 3-way seams share a corner vertex.
3. **Transitive seam segment counts & stitch dedup:** Converted `boundary_seg_counts` / `internal_seg_counts` to a fixed-point loop (`mesher.rs:1957-2022`) and deduplicated `(min(va, vb), max(va, vb))` stitches across shared corners & closed loops (`seen_stitch_pairs`).
4. **Shared-baffle normal flip bug:** Set `flipped[pi] = true` in the `else` branch of `orient_unhinted_chamber_pieces` (`mesher.rs:3493`) so a shared divider correctly oriented for Chamber 1 cannot be erroneously flipped when Chamber 2 is processed.
5. **Pre-intersecting `create_knee_actuator_preset()` `init3d` pose:** In `src/model/presets.rs`, `upper_tube` (`y_min = -2.0 cm`) and `lower_tube` (`y_max = +1.5 cm`) started penetrating `upper_wall` (`+0.7 cm`) and `lower_wall` (`-0.7 cm`) with 30 initial intersections. Adjusted `init3d` vertical offsets of `upper_tube`/`upper_cap` (`+5.5 cm`) and `lower_tube`/`lower_cap` (`-5.0 cm`) (2D patterns untouched). Result: `verify_gpu_vs_cpu_knee_actuator_contacts_and_bend` now achieves `GPU 37.9° vs CPU 38.8°`, `V1 4.31 vs 4.33 L`, `Isect 0/0`.

### Item 3 & Audit Small Fixes
Modified: `src/sim/solver.rs`, `src/sim/gpu_solver.rs`, `src/model/geometry.rs`, `src/ui/inspector.rs`, `src/tests.rs`

1. Unified isotropic `edge_stiffness` formula across `InflatableSolver::new()`, `update_live_parameters()`, and `GpuInflatableSolver::new()`.
2. Removed 32-chamber ID cap in CPU `solver.rs` (`p_table` and `sealed_flow_accum` dynamically sized `Vec<f64>`).
3. Checkpointed `tri_tension_n_per_cm`, `stitch_tension_n_per_cm`, and `edge_tension_n_per_cm` on CPU `SolverCheckpoint` and backtrack `best_*`.
4. Fixed stale `"15×"` comment in `solver.rs::step()` to `"30× effective mass = 4× lighter"`.
5. Fixed `grain_angle_deg` updates in `geometry.rs::rotate_piece` (`+delta_deg`, wrapped to `[-90, 90)`) and `apply_symmetry_transform` (copy for `Equal`/`MirrorXY`, negate for `MirrorX`/`MirrorY`).
6. Fixed contradictory `"True-Time Dynamics"` tooltip in `src/ui/inspector.rs:1818`.
7. Added unit test `verify_cross_seam_bending_star_tjunction_and_small_fixes` in `src/tests.rs`.

---

## 3. Remaining Work — Suggested Order (§13 Items 4–12)

Continue in the exact priority order of `docs/SIMULATION_REALISM_REPORT.md` §13:

### Item 4 — `"Validation"` Quality Preset & Stabilization Disclosure *(DONE — see §1c)*
- **Files:** `src/ui/prefs.rs` (`SimQuality`), `src/ui/app.rs` (selector + stepping loop), `src/ui/inspector.rs` / `src/ui/status.rs` (badge/indicator), `src/sim/solver.rs`, `src/sim/gpu_solver.rs` (`SimTelemetry`).
- **Scope:**
  - Add `SimQuality::Validation` variant (disables startup boosts `startup_stabilization_enabled = false`, disables adaptive backtracking `adaptive_backtracking_enabled = false`, disables artificial displacement/seam clamps when clean, uses high substeps/iters).
  - Add residual-based convergence check on CPU (iterate up to max iterations until max constraint/position residual `< tol`, expose `convergence_residual` in `SimTelemetry`; on GPU run high substeps/iters and compute/report final residual or delta norm).
  - Add `stabilization_modified_physics: bool` (and active stabilization reason/flags: startup ramp, backtrack cooldown, displacement clamp, mass floor) to `SimTelemetry` and surface a clear UI badge when stabilization altered physics.
  - Keep existing `Fast / Balanced / Accurate / Ultra` defaults unchanged so existing tests/UI stay backward-compatible.

### Item 5 — Fix True-Time Dynamics Semantics *(SKIPPED by user for now)*
- **Files:** `src/sim/solver.rs` (`lines 1081, 1475, 2011, 2286, 2383`), `src/sim/gpu_solver.rs` (`lines 811, 2816, 3140, 3448, 3532`), `src/ui/inspector.rs` (`line 1814`).
- **Scope:**
  - Decide (or confirm with user if needed) between:
    - **Option A (True physical dynamics):** Use real nodal mass (`mass_mult = 1.0`, no linear `min_eff_mass` floor), remove `inv_mass_scale` distortion (especially on mounted payloads `bound_weights`!), drop artificial frame damping (keep physical Rayleigh + aero drag), and scale substeps high enough for explicit/XPBD CFL stability (primarily targeting GPU or high-substep CPU). Watch existing tests: `verify_all_six_realism_upgrades_cpu_and_gpu`, `verify_lifting_arm_high_res_and_true_time_mass_scaling`, `verify_gpu_120cm_2chamber_lifting_arm_valves` all exercise `true_time_dynamics = true`.
    - **Option B (Honest rename):** Keep current 30× accelerated mode, fix payload `inv_mass_scale` distortion, and rename the UI toggle to `"Faster Dynamics (30× mass)"` with accurate tooltip.

### Item 6 — Nonlinear Biaxial Fabric Law, Per-Direction Bending/Strength & Per-Piece Materials *(DONE except coupling — see §1e)*
- **Files:** `src/model/types.rs` (`FabricMaterial`, `PatternPiece`), `src/sim/mesher.rs`, `src/sim/solver.rs`, `src/sim/gpu_solver.rs`, `src/sim/gpu_shaders.wgsl`, `src/ui/inspector.rs`.
- **Scope:**
  - Add optional `#[serde(default)]` fields on `FabricMaterial` (preserving backward-compatible JSON parsing!) for:
    - Nonlinear J-curve stiffness (low-strain crimp/toe modulus → high-strain yarn modulus, piecewise or exponential) per warp/weft direction + warp–weft Poisson/crimp interchange coupling.
    - Separate warp & weft bending factors and directional failure strengths (`warp_break_strength`, `weft_break_strength`).
  - Add optional `material_override: Option<FabricMaterial>` (or `material_id`) on `PatternPiece`, baked per-triangle into CPU `WovenTriData` and GPU triangle buffers so multi-material designs (e.g. ripstop shell + TPU/webbing baffle) work natively.

### Item 7 — Physical Preset Calibration *(Requires External Lab Data)*
- **Note for next owner:** Do **not** fabricate lab test measurements. Flag to the user that ISO 13934-1 strip, KES-F bending, and biaxial/physical actuator measurements need to be supplied (or cited from published datasheet specs) before recalibrating `fabric_presets()` and adding physical validation benchmarks.

### Item 8 — Mesh-Independent Failure Metric *(DONE)*
Modified: `src/sim/materials.rs`, `src/sim/solver.rs`, `src/sim/gpu_solver.rs`, `src/sim/gpu_shaders.wgsl`, `src/ui/inspector.rs`, `src/tests.rs`

- Added `FAILURE_CHAR_RADIUS_M = 0.015` (1.5 cm tent kernel, FWHM = 1.5 cm) and `FailureAvgKernel` in `materials.rs`, building per-piece 2D rest-UV area-weighted cloth CSR kernels (capped at 64 neighbors) and per-`(seam_idx, piece_a, piece_b)` 1D `spacing_m`-weighted seam CSR kernels (capped at 32 neighbors), shared identically between CPU and GPU.
- Added `peak_nodal_cloth_tension_n_per_cm`, `peak_nodal_seam_tension_n_per_cm`, and `peak_nodal_safety_factor` to `SimTelemetry`; primary `max_cloth_tension_n_per_cm`, `max_seam_tension_n_per_cm`, and safety factors now report the 1.5 cm characteristic-length averaged design metric while raw nodal peaks remain visible in telemetry & Inspector hover tooltips.
- On GPU, added `bg_failure_avg` (5 storage bindings, respecting wgpu's 8-storage-buffer limit) with `smooth_cloth_failure_metric` and `smooth_seam_failure_metric` plus atomic slots `ST_PEAK_CLOTH_TENS = 129`, `ST_PEAK_SEAM_TENS = 130`, `ST_PEAK_CLOTH_UTIL = 131`.
- **Test (`verify_mesh_independent_failure_metric_cpu_and_gpu`):** On `samples/tube.json` across `2.5 → 1.5 → 1.0 cm`, cloth spread dropped from `22.0%` (raw nodal) to `9.4%` (1.5 cm averaged), seam spread `7.5%`, and GPU matched CPU within `2.5%` on all four metrics.

### Item 9 — Seam Stiffness Per Unit Length & Optional Seam Compliance/Leakage *(DONE)*
Modified: `src/model/types.rs`, `src/sim/materials.rs`, `src/sim/pneumatics.rs`, `src/sim/solver.rs`, `src/sim/gpu_solver.rs`, `src/sim/gpu_shaders.wgsl`, `src/tests.rs`

- Added optional `#[serde(default)]` fields on `FabricMaterial` (`seam_stiffness_n_per_cm_per_mm`, `seam_slip_n_per_cm`, `seam_leak_mm2_per_m`) and `Chamber` (`leak_orifice_mm`).
- Scaled per-stitch stiffness linearly with stitch spacing: `k_stitch = k_line * spacing_m * stiffness_scale` (default `600 (N/cm)/mm = 6e7 N/m²`, matching the original `1.2e6 N/m` at 2 cm spacing while staying mesh-resolution-independent).
- Added force-continuous bilinear seam-slip softening (`0.15×` stiffness above `seam_slip_n_per_cm`) and equivalent chamber + exterior seam micro-leakage orifice (`leak_diam_m`) in both CPU `pneumatics.rs` and GPU `update_sealed_gas_substep`.
- **Test (`verify_seam_stiffness_per_unit_length_slip_and_leakage_cpu_and_gpu`):** Compliant seam opening stayed resolution-independent (`0.800 mm` at 2.5 cm vs `0.883 mm` at 1.25 cm), slip @ 5 N/cm widened opening `3.2×`, and sealed leakage matched CPU (`39.99 → 33.51 kPa`) vs GPU (`39.99 → 33.35 kPa`, 0.48% error).

### Item 10 — Thermodynamics & Vacuum Support *(DONE)*
Modified: `src/sim/pneumatics.rs`, `src/sim/materials.rs`, `src/sim/solver.rs`, `src/sim/gpu_solver.rs`, `src/sim/gpu_shaders.wgsl`, `src/ui/inspector.rs`, `src/tests.rs`

- Replaced ad-hoc fill/vent mixing factors with exact open-system first-law fill enthalpy (`h_in = c_p * T_res`, `m_next * T_next = m_prev * T + gamma * T_res * dm`) and isentropic vent expansion (`T_next = T * (m_next / m_prev)^(gamma - 1)` with `gamma - 1 = 0.4`), plus closed-form adiabatic equilibrium mass clamps (`m_eq` accounting for fill heating / vent cooling so high-flow valves never ping-pong across target pressure).
- Replaced hardcoded `0.35 s` thermal relaxation with physical $V/A$-scaled `tau = clamp((m * c_v) / (H_WALL * A_surface), 0.05, 60.0)` using each chamber's rest surface area (`H_WALL = 25 W/(m²·K)`).
- Parameterized ISO 6358 orifice and Darcy–Weisbach hose equations by live upstream temperature (`T_air` on fill, `T_ch` on vent), added physical `hose → valve` vent ordering (`coupled_hose_valve_vent_flow_kg_s`), and enabled negative gauge pressures down to `MIN_GAUGE_PA = -95 kPa` across CPU, GPU, and Inspector sliders.
- **Test (`verify_thermodynamics_vent_ordering_and_vacuum_cpu_and_gpu`):** Fill heating (`324.17 K` vs `324.31 K` exact), vent cooling (`279.57 K` vs `279.54 K` exact), hose→valve vent ordering (`3.012` vs `3.345 g/s`), $V/A$ thermal scaling, and CPU/GPU regulated & sealed vacuum parity (`6.54 g / -0.32 kPa` vs `6.55 g / -0.31 kPa`).

### Item 11 — Pneumatic System Model *(DONE)*
Modified: `src/model/types.rs`, `src/sim/pneumatics.rs`, `src/sim/solver.rs`, `src/sim/gpu_solver.rs`, `src/sim/gpu_shaders.wgsl`, `src/tests.rs`

- Added optional `#[serde(default)]` fields on `SimSettings`: `reservoir_volume_l`, `compressor_flow_lpm`, `valve_response_ms`, and `regulated_flow_limited`.
- Added `ReservoirState` (finite supply tank depletion + backpressure-tapered compressor recharge curve, infinite when `volume_l` is `None`), first-order signed solenoid spool lag (`spool_pos` with `valve_tau_s`), and optional proportional flow-limited regulator mode driving non-sealed chambers through their real valve orifice, hose, and supply reservoir on both CPU and GPU.
- **Test (`verify_pneumatic_system_reservoir_valve_lag_and_regulator_cpu_and_gpu`):** 120 ms valve lag delays 0.15 s pulse (`4.96` vs `11.36 kPa`), finite 2 L tank draws down and recharges via 24 L/min compressor with tight CPU/GPU parity (CPU `120.6 → 128.2 kPa`, GPU `120.1 → 127.5 kPa`, chamber `33.07` vs `32.90 kPa`).

### Item 12 — Contact Thickness, Substep Friction & Internal Air Buoyancy/Weight *(DONE)*
Modified: `src/sim/materials.rs`, `src/sim/solver.rs`, `src/sim/gpu_solver.rs`, `src/sim/gpu_shaders.wgsl`, `src/tests.rs`

- Replaced `0.15 * avg_edge` contact thickness with `contact_thickness_m(material, avg_edge)` derived from `material.thickness_mm` (`4 * t` in `[0.5 mm, 3.5 mm]`, bounded by `0.35 * avg_edge`), and replaced the hardcoded 1.5 cm press-plate floor clearance with `d_contact.max(0.001)`.
- Replaced per-iteration `0.85^iters` floor velocity shrink with physical XPBD Coulomb tangential friction (`mu * dp_n`) on **both** the floor and press plate applied strictly **once per substep** (`it == 0`) on CPU and GPU.
- Added exact divergence-theorem hydrostatic internal gas weight and ambient-air Archimedes buoyancy under gravity (`net_p -= (rho_in - rho_out) * g * y_tri`) in both CPU pressure assembly and GPU `compute_pressure_tris`.
- **Test (`verify_contact_thickness_substep_friction_and_air_buoyancy_cpu_and_gpu`):** Verified thickness scaling (`1.28 mm` TPU vs `3.40 mm` Denim), iteration-independent Coulomb floor+plate friction (`34.6 cm` at `mu=0` vs `2.59 / 2.06 cm` at `mu=0.6` for `2 / 6` iters), hot-air buoyancy vs cold compressed-air weight on CPU (`-0.351` vs `-0.699 cm`), and compressed-air weight on GPU (`-1.76 mm` lower at 20 kPa vs 1 kPa).

### Remaining Items
- **Item 5** — Skipped by user decision.
- **Item 7** — Blocked on user-supplied lab test data (ISO 13934-1 strip, KES-F bending, biaxial inflation, physical actuator measurements).
- **Optional follow-ups noted in §1c:** warp–weft Poisson/crimp coupling (Item 6), and GPU contact bit-determinism under heavy load (§1b).

---

## 4. Key Gotchas & Lessons Learned (Read Before Editing)

1. **Always keep CPU (`solver.rs`) and GPU (`gpu_solver.rs` + `gpu_shaders.wgsl`) in lockstep** for every physics change; structs shared via `bytemuck::Pod` must stay 16-byte aligned and match WGSL layouts field-for-field.
2. **GPU `delta_fixed_buf` is reused** by `accum_multiway_seam_forces` / `update_stitch_tensions` at post-frame — **always** keep the trailing `clear_seam_force_accum` pass so `delta_fixed_buf` is zeroed before the next frame's `contact_project_accum`.
3. **Cross-seam bending hinges must move BOTH seam lips (`e0, e0_b` and `e1, e1_b`)** with combined inverse mass `we = (wa * wb) / (wa + wb)`, and must skip non-smooth seams (`cos_th < 0.85` anywhere on the seam) so 44° miter seams and 90° end caps never get partial flat-rest straightening torque.
4. **3-way T-junctions must stay symmetric (1-hop all-pairs with `stiffness_scale = 1 / (k - 1)`)** — star topology picking a cloth vertex as hub leaves the other two walls 2 hops apart and breaks low-substep bending.
5. **Backward-compatible JSON:** Always put `#[serde(default)]` on any new fields added to `InflatableProject`, `SimSettings`, `FabricMaterial`, `PatternPiece`, `Chamber`, or `Seam` so all existing `samples/*.json` files deserialize cleanly.
6. **Verify with `cargo test --release`** after each milestone; several tests (`verify_tube_crumpling_prevention_and_backtracking_cpu_and_gpu`, `verify_knee_v2_clean_init_and_stability_cpu`, `verify_horizontal_cantilever_bending_vs_fichter_theory`, `verify_gpu_vs_cpu_knee_actuator_contacts_and_bend`, `verify_lifting_arm_high_res_and_true_time_mass_scaling`, `verify_gpu_120cm_2chamber_lifting_arm_valves`) are sensitive cross-checks of both CPU and GPU physics.
