# Plan A — Fix Contact Inside the XPBD Solver

**Branch:** `feature/a-xpbd-contact` · **Worktree:** `../inflatacad-rs-a` · **Status file:** `docs/solver_plans/STATUS_A.md`

## Goal

Make fabric–fabric contact correct under pressure in the existing XPBD solver, on both CPU and GPU. The target case is pressurized multilayer contact (bladder inside a sleeve, stacked layers, baffles):

- no layer passes through another
- the gap equals the physical thickness
- contact forces are readable
- no global backtracking is needed

## Current state (read before starting)

**CPU** (`src/sim/solver.rs`):
- `detect_vt_and_ee_contacts`: swept-AABB spatial hash, vertex–triangle and edge–edge proximity, cubic CCD (`vt_ccd_crossing`, `ee_ccd_crossing`).
  - Which side a pair is on comes from heuristics: chamber in/out labels, `n_dot < -0.15`, `capture_sq = 0.028²`, recovery down to −2.5 cm.
- `project_contact_list`: Jacobi-averaged hard position projection, relax 0.85, `pen.min(0.015)`, position-level Coulomb friction. No force multiplier, so **no contact force**.
- `detect_and_project_contacts`: runs **after** the constraint iterations, every `contact_stride` substeps (about 18–36 times per frame), with 2×4 projection passes.
  - Membrane, pressure and seams never see contact, so pressure re-penetrates on the next substep.
- Recovery: global backtracking (`ov.*`, `crumple_score`, intersection counts) plus displacement and speed clamps.
- Thickness: `contact_thickness_m(material, avg_edge)` in `materials.rs` (Item 12: 4·t clamped to [0.5, 3.5] mm and ≤ 0.35·edge).
  - Intersection counting (`count_mesh_intersections_*`) still uses `0.15·avg_edge`.

**GPU** (`gpu_shaders.wgsl`):
- Kernels: `contact_detect`, `contact_detect_ee`, `contact_project_accum`, `contact_apply_pos`, `contact_damp_vel_accum`, `contact_apply_vel`.
- Deltas are summed through fixed-point atomics in `delta_fixed_buf`, which is also reused for seam forces (handoff gotcha #2). The order is non-deterministic (handoff §1b).

## Steps

### A1 — Contact as XPBD inequality constraints inside the iteration loop
- Split detection from projection.
  - Detect once per contact substep, using a **capture radius** `r_q` larger than the enforcement distance `d`: `r_q = d + 2·max expected displacement per substep`.
  - Keep the contact list until the next detection.
- Project the list **inside every Gauss–Seidel iteration**, after stitches and before floor/base.
  - Each contact gets a force multiplier `λ_n ≥ 0` with compliance about 0 (or `α_c` tiny), and the constraint `C = n·(x_v − x_tri) − d ≥ 0`.
  - Reset λ each substep.
- Friction: XPBD Coulomb with `|Δx_t| ≤ μ·λ_n·w`, applied once per substep (after the last iteration) from the accumulated `λ_n`.
- Remove the `0.015` penetration clamp and the separate 2×4 Jacobi passes.
- Readouts:
  - per-vertex contact force `λ_n/dt²`
  - telemetry: `contact_count`, `max_contact_pressure_kpa` (force ÷ vertex area), `max_penetration_mm`

### A2 — Thickness and detection radius
- Enforcement distance: `contact_thickness_m`. Re-check that 4·t is right for two layers. It may be 2·t plus a margin; document the choice.
- Use the same distance in intersection counting and the GPU.
- Make the capture radius a separate parameter from the enforcement distance.

### A3 — OGC-style displacement bounds (replaces CCD and backtracking in the hot path)
Reference: Chen et al. 2025, *Offset Geometric Contact*.
- At each detection, compute for every vertex `b_v = γ · min(dist to any non-adjacent primitive within r_q, r_q)`, with γ ≈ 0.4.
- Within an iteration, clamp each vertex's displacement accumulated since detection to `b_v`.
- If any vertex hits its bound, re-detect early (next substep) and raise the contact frequency.
- This guarantees no crossing between detections, so it can replace CCD in the hot path.
- Afterwards, gate the intersection-driven backtracking and the global `max_step_disp` / `max_speed` clamps behind a setting.
  - Default: off when the bounds are on.
  - Keep them reported in `stabilization_flags` (Item 4) if they still fire.

### A4 — Persistent contact side memory
- Once the state has no crossings (A3), the side of a vertex–triangle pair is the sign of its signed distance at first detection.
- Store `(vertex, triangle) → sign` (and the same for edge–edge) in a hash map keyed per substep. Carry entries forward while the pair stays within `r_q`.
- Delete the chamber-label and `n_dot` heuristics and the 2.5 cm recovery window.
- Keep one **explicit** fail-safe for states that already intersect at load (initial poses). Untangling per Baraff et al. 2003, or local impact zones, is preferred over global backtracking.

### A5 — GPU parity and determinism
- Port A1–A4 to WGSL. Contacts must be projected inside the iteration loop, which needs contact coloring or Jacobi with averaging.
- Make the accumulation deterministic:
  - Either sort contacts by `(vertex, primitive)` before accumulating,
  - or switch from scatter atomics to a per-vertex gather (CSR of contacts per vertex).
- Stop sharing `delta_fixed_buf` with seam-force accumulation, or keep the clear pass, per handoff gotcha #2.

### A6 — Move shared code to `src/sim/contact.rs`
Distance primitives, signed distance, displacement bounds and side memory should live there, so plans B and C can reuse them after merging.

## Tests (`src/tests_contact.rs`)

1. **Two concentric tubes** (bladder in sleeve): inner pressurized to 20 kPa, outer open.
   - Zero intersections for the whole run.
   - Gap = enforcement distance ± 10%.
   - Contact pressure over the conforming region within 10% of the inner pressure minus the inner wall's own hoop share. Derive the analytic split first and document it.
2. **Stack of 3 sheets under the press plate:** total contact force = plate force ± 2%; no crossing.
3. **Pinched fold:** fold a sheet onto itself under pressure; no crossing at Balanced quality.
4. **Determinism (GPU):** two `step_sync` runs of the knee preset are bit-identical over 120 frames.
5. **Regression:** the full `cargo test --release` stays green, in particular the crumpling, backtracking, knee contact and lifting-arm tests. If a threshold changes, document why in `STATUS_A.md`.
6. **Stabilization:** with A3 on, Balanced on `tube.json` and the knee preset reports no `STAB_BACKTRACK` after startup.

## Acceptance

- Tests 1–6 pass on CPU; 1, 2 and 4 also on GPU.
- Contact force is visible in telemetry and the inspector.
  - The UI edit is a small addition to `inspector.rs`. Record it in the STATUS file.
- Frame time at Balanced is within 1.3× of current `main` on the knee preset (CPU and GPU).

## Risks

- **In-loop contact cost:** detection stays per contact substep, and only projection moves into the loop.
- **Displacement bounds stall fast inflation:** OGC re-detects when bounds saturate. Measure how often it re-detects.
- **Existing tests tuned to backtracking may shift:** update thresholds only with physical justification.
