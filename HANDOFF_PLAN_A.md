# Plan A Handoff — XPBD Contact + OGC Bounds (`inflatacad-rs-a`)

**Worktree:** `/home/felipe-inostroza/Downloads/inflatacad-rs-source/inflatacad-rs-a`  
**Branch:** `feature/a-xpbd-contact`  
**Plan & Rules:** [PLAN_A_XPBD_CONTACT.md](file:///home/felipe-inostroza/Downloads/inflatacad-rs-source/inflatacad-rs-a/docs/solver_plans/PLAN_A_XPBD_CONTACT.md), [README.md](file:///home/felipe-inostroza/Downloads/inflatacad-rs-source/inflatacad-rs-a/docs/solver_plans/README.md), [STATUS_A.md](file:///home/felipe-inostroza/Downloads/inflatacad-rs-source/inflatacad-rs-a/docs/solver_plans/STATUS_A.md)

---

## 1. Current Git Status

| Status | File | State |
|---|---|---|
| `??` | [src/sim/contact.rs](file:///home/felipe-inostroza/Downloads/inflatacad-rs-source/inflatacad-rs-a/src/sim/contact.rs) | **Complete & benchmark-verified** (A1–A4 + A6 shared contact primitives, sparse `FlatSpatialHash`, `ContactSideMemory`, OGC bounds, Signorini XPBD + Coulomb friction, Baraff flood-fill untangling) |
| `M` | [src/sim/mod.rs](file:///home/felipe-inostroza/Downloads/inflatacad-rs-source/inflatacad-rs-a/src/sim/mod.rs) | **Complete** (`pub mod contact;`) |
| `M` | [src/sim/solver.rs](file:///home/felipe-inostroza/Downloads/inflatacad-rs-source/inflatacad-rs-a/src/sim/solver.rs) | **Complete & benchmark-verified** (Full CPU A1–A4 + A6 integration) |
| `M` | [src/sim/gpu_shaders.wgsl](file:///home/felipe-inostroza/Downloads/inflatacad-rs-source/inflatacad-rs-a/src/sim/gpu_shaders.wgsl) | **Complete** (All A1–A5 WGSL kernels, race-free per-owner side memory, per-vertex sorted CSR gather, OGC indirect redetect, telemetry) |
| `M` | [src/sim/gpu_solver.rs](file:///home/felipe-inostroza/Downloads/inflatacad-rs-source/inflatacad-rs-a/src/sim/gpu_solver.rs) | **~95% complete** (Lines 1–5050 done, including `record_step_commands`. Only the final ~500 lines remain: `maybe_untangle_on_contact_init`, `harvest_readback_slot`, `apply_telemetry_snapshot`, `step_async`/`step_sync`, `readback_vert_contact_forces`, `get_telemetry`) |
| `M` | [src/tests_contact.rs](file:///home/felipe-inostroza/Downloads/inflatacad-rs-source/inflatacad-rs-a/src/tests_contact.rs) | **In progress** (Has `bench_knee_balanced_timing`; needs Tests 1–6) |
| `??` | [docs/solver_plans/STATUS_A.md](file:///home/felipe-inostroza/Downloads/inflatacad-rs-source/inflatacad-rs-a/docs/solver_plans/STATUS_A.md) | **Draft** (Needs final update with GPU benchmarks, test results, and shared-file edit log) |
| — | [src/ui/inspector.rs](file:///home/felipe-inostroza/Downloads/inflatacad-rs-source/inflatacad-rs-a/src/ui/inspector.rs) | **Not started** (Needs one small additive contact-force telemetry row) |

---

## 2. Verified Baselines & CPU Results

### Unmodified `main` Baseline (120 frames, `create_knee_actuator_preset()`, Balanced `36×2`)
- **CPU (`main`):** `76.336 ms/frame` (`tris=3082`, `bt=7`, `isect=0`, `contacts=35`, `bend=22.78°`; uncontended non-contact CPU physics = `25.791 ms/frame`).
  - **1.3× CPU target:** `<= 99.2 ms/frame`.
- **GPU sync (`main`):** `45.476 ms/frame` (`tris=3082`, `bt=17`, `isect=5`, `contacts=236`, `bend=23.53°`).
  - **1.3× GPU target:** `<= 59.1 ms/frame`.

### Current CPU (`feature/a-xpbd-contact`) on Knee Preset (120 frames, Balanced `36×2`)
- **`bt=0`**, **`isect=0`**, `contacts=251`, `ogc_redet=5`, `F=544.1 N`, `Pmax=47.79 kPa`, `pen=0.109 mm`, `bend=24.86°`.
- Ratio `cpu_ms / no_con = 2.16×` (corresponds to **`~55.7 ms/frame`** uncontended vs `76.3 ms/frame` on `main`, well under `99.2 ms/frame`).

---

## 3. Immediate Next Steps (In Exact Order)

### Step 1: Finish the Last ~500 Lines of [src/sim/gpu_solver.rs](file:///home/felipe-inostroza/Downloads/inflatacad-rs-source/inflatacad-rs-a/src/sim/gpu_solver.rs) (Lines ~5050–5700)
Everything through `record_step_commands` is already edited and wired. Complete these remaining functions:
1. **`maybe_untangle_on_contact_init(&mut self)`** (helper called at start of `step_sync` and `step_async` before creating `encoder`):
   - Compute `contact_allowed`, `d_contact = enforcement_thickness_m(&self.material, avg_edge)`, and `post_seam_zip_init` (matching `record_step_commands`).
   - Only when `(contact_allowed && !self.contact_was_allowed && self.init_intersection_count > 0) || (post_seam_zip_init && self.last_intersection_count > 0)`:
     - Read back `vec4s = self.readback_vec4_buffer(&self.pos_buf, n_v)`.
     - Extract `pos64`, run `untangle_initial_intersections(&self.mesh, &mut pos64, &self.inv_mass, d_contact, &mut tri_aabb, &mut sh)`.
     - Write updated `pos_buf` (preserving `vec4s[i][3]` = `base_inv_mass`), `prev_pos_buf` (with `.w = self.mesh.vert_area[i] as f32`), and `contact_detect_pos_buf`.
2. **`harvest_readback_slot` & `apply_telemetry_snapshot`**:
   - Pass `slot.frame_substeps` into `apply_telemetry_snapshot(..., frame_substeps: usize)`.
   - Set `slot.frame_substeps = sub_eff` (in `step_async`) and `slot.frame_substeps = s_sub` (in `step_sync`).
   - Harvest new `state_atomic` indices (132..139):
     ```rust
     self.last_total_contact_force_n =
         (atomic_vals[132].max(0) as f64) / (1000.0 * (frame_substeps.max(1) as f64));
     self.last_max_contact_pressure_kpa = f32::from_bits(atomic_vals[133].max(0) as u32) as f64;
     self.last_max_penetration_mm = f32::from_bits(atomic_vals[134].max(0) as u32) as f64;
     self.last_step_disp_clamped = atomic_vals[135] != 0;
     self.last_step_speed_clamped = atomic_vals[136] != 0;
     let redets = atomic_vals[138].max(0) as usize;
     self.ogc_redetect_count += redets;
     self.ogc_saturated_last_frame = redets > 0;
     ```
3. **`pub fn readback_vert_contact_forces(&self) -> Vec<[f64; 3]>`**:
   - Read `self.vert_contact_force_buf` via `self.readback_vec4_buffer(&self.vert_contact_force_buf, self.mesh.num_vertices)` and return `[v[0] as f64, v[1] as f64, v[2] as f64]`.
4. **`get_telemetry(&self)`**:
   - Wire `total_contact_force_n: self.last_total_contact_force_n`, `max_contact_pressure_kpa: self.last_max_contact_pressure_kpa`, `max_penetration_mm: self.last_max_penetration_mm`.

### Step 2: Compile & Benchmark CPU + GPU Knee Preset
> [!IMPORTANT]
> **Mandatory Lock Protocol (Rule 8):** Compile **without** holding `/tmp/inflatacad-gpu.lock`, then run GPU/benchmark/full-suite tests **under** `flock /tmp/inflatacad-gpu.lock`. Never delete `/tmp/inflatacad-gpu.lock`.

```bash
# 1. Compile without lock
cargo test --release --no-run --manifest-path /home/felipe-inostroza/Downloads/inflatacad-rs-source/inflatacad-rs-a/Cargo.toml

# 2. Run benchmark under lock
cd /home/felipe-inostroza/Downloads/inflatacad-rs-source/inflatacad-rs-a && \
flock /tmp/inflatacad-gpu.lock cargo test --release bench_knee_balanced_timing -- --nocapture
```
Verify GPU `isect = 0`, `bt = 0`, `ms/frame <= 59.1 ms`, CPU `ms/frame <= 99.2 ms`, and realistic contact force/pressure/penetration on both CPU and GPU.

### Step 3: Add Contact Readout in [src/ui/inspector.rs](file:///home/felipe-inostroza/Downloads/inflatacad-rs-source/inflatacad-rs-a/src/ui/inspector.rs)
- Around `Status & Telemetry` (~line 580), add one small additive readout showing `contact_count`, `total_contact_force_n` (N), `max_contact_pressure_kpa` (kPa), and `max_penetration_mm` (mm).
- Record this shared-file edit in `STATUS_A.md`.

### Step 4: Implement Acceptance Tests 1–6 in [src/tests_contact.rs](file:///home/felipe-inostroza/Downloads/inflatacad-rs-source/inflatacad-rs-a/src/tests_contact.rs) & Run Full Suite
Remove the temporary `no_con` timing block and implement all Plan A tests:
1. **Concentric tubes** (inner 20 kPa, outer open, CPU + GPU): 0 intersections, mid-section radial gap `= d ± 10%`, conforming contact pressure within `10%` of analytic hoop-equilibrium split `p_c = P_in - (E_θ,1 / (λ_z,1 R_1)) · ε_θ,1`.
2. **Stack of 3 sheets under press plate** (CPU + GPU): interface contact force `= plate force ± 2%`, 0 crossings.
3. **Pinched fold under pressure** (Balanced, CPU): 0 crossings.
4. **GPU determinism**: two independent `GpuInflatableSolver` `step_sync` runs of `create_knee_actuator_preset()` over 120 frames produce bit-identical `readback_positions()` (`a.to_bits() == b.to_bits()`).
5. **Full `cargo test --release`** green (run under `flock /tmp/inflatacad-gpu.lock`). Watch `verify_knee_v3_initial_backtracking_and_zero_step1_tunneling` in `src/tests.rs` — if CPU previously asserted `t2.backtrack_count >= 1` without `|| t2.intersection_count == 0`, align with GPU only if needed and document in `STATUS_A.md`.
6. **Stabilization**: Balanced (`36×2`) on `samples/tube.json` and knee preset with A3 on reports `(stabilization_flags & STAB_BACKTRACK) == 0` after startup (`step > 24`).
7. **Frame-time benchmark**: knee preset at Balanced within `1.3×` of `main` on CPU (`<= 99.2 ms`) and GPU (`<= 59.1 ms`).

### Step 5: Finalize [docs/solver_plans/STATUS_A.md](file:///home/felipe-inostroza/Downloads/inflatacad-rs-source/inflatacad-rs-a/docs/solver_plans/STATUS_A.md)
- Document A1–A6 completion, `4·t` enforcement thickness rationale, concentric-tube analytic pressure split derivation, OGC re-detection stats, CPU/GPU benchmarks vs `main`, full test results, and exact shared-file edits (`src/sim/mod.rs`, `src/ui/inspector.rs`, and `src/tests.rs` if touched).
- Verify `git status` and `git diff --stat` respect all ownership boundaries (never touch `vbd.rs`, `newton_ipc.rs`, `tests_vbd.rs`, `tests_newton_ipc.rs`, `Cargo.toml`, `materials.rs`, `mesher.rs`, `src/model/**`).

---

## 4. Key Architectural Invariants (Do Not Break)
- **Exact OGC Active-Set Candidate Filter (`dist <= 5.2 * eff_d`):** Under `OGC_GAMMA = 0.4`, `dist(t) >= 0.2 * dist` before next detection, so pairs with `dist > 5.2 * eff_d` cannot touch. They still update `ogc_bounds` and carry `side_mem` forward across `r_query`, without entering `candidates`.
- **Never skip `ogc_bounds` within `r_query`** for same-piece or seam-adjacent pairs, and **never cull `signed_sep > d_target + 0.0012`** inside `refresh_substep_constraints`.
- **GPU Bind Group Layout Invariants:**
  - `hash_clear`: `&[&bgl_hash]` (no `bgl_dispatch`).
  - `hash_count`: `&[&bgl_hash, &bgl_dispatch]` (`slot_flag_zero` -> `pad = 0.5 * r_query`; `slot_flag_two` -> `pad = 1e-4` for `detect_mesh_intersections`).
  - `contact_eval_vert_deg`: `&[&bgl_contact_solve, &bgl_dispatch]` (`slot_flag_zero` -> `c.active != 0u`; `slot_flag_one` -> `c.lambda_n > 0.0`).
- **Bit-Deterministic GPU Contact:** Per-owner fixed-slot side memory (`side_mem_vt_buf` 32/vert, `side_mem_ee_buf` 32/edge) + per-vertex CSR sorted by `(key_hi, key_lo, corner)` + scatter-free `f32` gathers. `delta_fixed_buf` is no longer used by contacts.
