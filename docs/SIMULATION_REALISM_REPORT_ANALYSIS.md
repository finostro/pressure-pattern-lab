# InflataCAD Simulation Realism Report — Critical Analysis & Gap Audit

**Target document:** [SIMULATION_REALISM_REPORT.md](./SIMULATION_REALISM_REPORT.md)  
**Audit scope:** Full verification of all claims and CPU benchmarks in the original report (`cargo test --release`, 2026-11-26), plus an expanded static audit of files omitted or only lightly covered by the original report: [gpu_shaders.wgsl](../src/sim/gpu_shaders.wgsl), [gpu_solver.rs](../src/sim/gpu_solver.rs), [mesher.rs](../src/sim/mesher.rs), [triangulate.rs](../src/sim/triangulate.rs), [geometry.rs](../src/model/geometry.rs), [validation.rs](../src/model/validation.rs), [inspector.rs](../src/ui/inspector.rs), [solver.rs](../src/sim/solver.rs), [pneumatics.rs](../src/sim/pneumatics.rs), [types.rs](../src/model/types.rs), and [tests.rs](../src/tests.rs).

---

## Executive Verdict

[SIMULATION_REALISM_REPORT.md](./SIMULATION_REALISM_REPORT.md) gives a **mostly accurate and well-grounded assessment of the CPU solver's core physics**. Its high-level conclusion—that InflataCAD is a quasi-static XPBD form-finding tool rather than a time-accurate structural simulator—is right, and **every single CPU benchmark number in §10 reproduces to the last digit**.

However, the audit found **two classes of gaps**:

1. **Inaccuracies, understatements, and one major misdiagnosis in the existing report:**
   - Inertia scaling is understated (`30–360×`): `min_eff_mass` pushes lightweight fabrics and fine meshes to **`~970–2,900×`** real mass, and `inv_mass_scale` also distorts **heavy payload inertia** above 20 kPa (and omits `fine_inertia_restore`).
   - "Rayleigh edge damping" is not stiffness-proportional Rayleigh damping, and floor tangential damping is `0.85^iterations` **per substep** (not a single `0.85` factor), making floor friction preset-dependent and nearly sticky.
   - The failing GPU test (`verify_lifting_arm_high_res_and_true_time_mass_scaling`, `SF = 0.91`) is attributed purely to mesh sensitivity/design margin, missing **severe GPU-only bugs** in `step_async` and contact stitch dispatch.
2. **Large missing areas absent from the report:**
   - **GPU vs. CPU solver parity (`gpu_shaders.wgsl` was not audited at all):** backwards double-buffered async readback harvesting, unconditional extra stitch projection, broken isotropic cloth tension (`SF = 99.9`), frame-level valve flow with a 25%/substep vent-dump hack, `N×` weaker contact velocity friction, broken `NaN`/`Inf` checks, and `atomic<i32>` overflow limits.
   - **Seams, topology & cross-seam bending:** every seam is a **0-stiffness pin hinge**; 3-way T-junction cliques **under-report baffle seam tension by up to ~2×**; shared-side multi-seam desync can leave gaping unsewn slits; duplicate stitches occur at corners and closed loops.
   - **Material, geometry & modeling gaps:** single global `FabricMaterial` per project (no strain-limiting layers), isotropic failure criteria on orthotropic cloth/seams, grain-angle rotation/mirror bugs, `vol_m3.abs()` hiding chamber inversion, shared-baffle double-flip normal bug, missing air weight/buoyancy, non-isometric 3D initialization pre-strain/volume, and brittle `stabilize_base` name-sniffing and orientation checks.

---

## Part 1 — Verification of Claims in `SIMULATION_REALISM_REPORT.md`

### 1.1 Confirmed Accurate

| Report section | Verification status | Notes |
|---|---|---|
| §1 Numerical method & presets | ✅ Verified | `SimQuality::Balanced` = `36×2` at `frame_dt = 1/60 s` ([prefs.rs:38-45](../src/ui/prefs.rs#L38-L45), [app.rs:1439-1443](../src/ui/app.rs#L1439-L1443)). |
| §2 Doc drift (`15×` vs `30×`) | ✅ Verified | Stale comment at [solver.rs:1959-1961](../src/sim/solver.rs#L1959-L1961). Furthermore, the UI tooltip at [inspector.rs:1818](../src/ui/inspector.rs#L1818) contradicts itself (*"Uses 30× inertial mass scaling ... so transient motion and aerodynamic drag behave physically"*). |
| §4 Bending parameter table | ✅ Verified | Recomputed all 5 presets from [solver.rs:2302-2305](../src/sim/solver.rs#L2302-L2305) and [types.rs:88-176](../src/model/types.rs#L88-L176): Denim `6.44e-4`, TPU 210D `8.34e-5`, Cotton duck `2.88e-4`, Ripstop 70D `2.58e-6`, Silnylon 30D `2.20e-7` N·m. |
| §6 Pneumatics heuristics | ✅ Verified | `1.04·T_amb` ([pneumatics.rs:250](../src/sim/pneumatics.rs#L250)), `(m/m₀)^0.12` ([pneumatics.rs:253](../src/sim/pneumatics.rs#L253)), fixed `τ = 0.35 s` ([pneumatics.rs:14](../src/sim/pneumatics.rs#L14)), ambient `RT_AIR` in orifice ([pneumatics.rs:93-107](../src/sim/pneumatics.rs#L93-L107)), `P_gauge ≥ 0` ([pneumatics.rs:82](../src/sim/pneumatics.rs#L82)), Darcy–Weisbach hose ([pneumatics.rs:113-132](../src/sim/pneumatics.rs#L113-L132)). |
| §7 Press-plate contact area | ✅ Verified | Diagnosis is sharper than the test comment in [tests.rs:1742](../src/tests.rs#L1742): summing full `vert_area` for rim vertices overestimates the contact patch (`124.5 vs 80.0 cm²` at 25 kPa; `70.4 vs 33.3 cm²` at 60 kPa). |
| §10 All CPU benchmarks | ✅ Verified | Fresh `cargo test --release` run reproduced every reported value identically (Barlow `31.43 N/cm` / `3.24%` / `1.73%` / `2.66%`; Hooke `0.515/0.676/1.095%`; sealed PV `0.1608%`; press plate `50.0/200.0 N`; Niiyama `34.7%`; cantilever `0.88 cm` Balanced / `0.63 cm` Accurate; `tube.json` `17.3 → 17.2 → 22.0 N/cm`). |

### 1.2 Inaccurate, Understated, or Misdiagnosed Claims

| # | Report claim | Actual code behavior | Impact of correction |
|---|---|---|---|
| 1 | **Summary & §2:** *"inertia is scaled up by 30–360×"*, *"`inv_mass_scale = 1 / max(P_max/20 kPa, 1)`"*, *"fabric falls at g/30 to g/120"* | [solver.rs:1075-1088](../src/sim/solver.rs#L1075-L1088) floors nodal mass at `min_eff_mass = (0.035 * scale_ref).max(0.005)`, which scales **linearly** with `avg_edge` while `true_mass` scales **quadratically** (`vert_area ∝ avg_edge²`). Also [solver.rs:2216-2230](../src/sim/solver.rs#L2216-L2230) puts `fine_inertia_restore` (up to `2.5×` on meshes `< 2.5 cm` with `substeps > cfl_base`) in the numerator of `inv_mass_scale`. | For **Silnylon 30D** at 3 cm mesh (`true_mass ≈ 3.6e-5 kg` vs `min_eff_mass = 0.035 kg`), inertia scaling is **~970×** (and **~2,900×** at 60 kPa). Even heavy Denim at 1 cm mesh hits **~330×** before pressure scaling. Free-fall drops below **`g/1000`**. |
| 2 | **§2 (line 57):** *"Heavy payloads have roughly the right inertia, so the fabric-to-payload ratio is skewed."* | Payload mass is folded into `inv_mass[i]` ([solver.rs:1335-1354](../src/sim/solver.rs#L1335-L1354)), which is still multiplied by `inv_mass_scale` during symplectic Euler prediction ([solver.rs:2588](../src/sim/solver.rs#L2588), [2609](../src/sim/solver.rs#L2609)). | Above 20 kPa, heavy payloads do **not** have the right inertia: at 60 kPa they are **3× too heavy inertially**; on fine meshes with high substeps, `fine_inertia_restore` can make payloads up to **2.5× lighter** than real mass. |
| 3 | **§2 (line 54):** *"Rayleigh edge damping β ≈ 0.16"* | [solver.rs:2320-2322](../src/sim/solver.rs#L2320-L2322) computes `rayleigh_beta = ((0.16 + ov.rayleigh_extra) * damp_stride / substeps).min(0.55)` (~0.027 per call, ~6–7 calls/frame). [apply_rayleigh_damping](../src/sim/solver.rs#L3071-L3111) never multiplies by stiffness `E` or `dt` and ignores `inv_mass_scale`. | This is **not** stiffness-proportional Rayleigh damping ($\mathbf{C} = \beta\mathbf{K}$); it is a stiffness-independent axial relative-velocity damper acting along anisotropic hex-grid edges. |
| 4 | **§7 (line 146):** *"Floor: Each penetrating vertex keeps 85% of its tangential motion, whatever the normal force."* | The `0.85` damping runs **inside `for it in 0..iterations`** inside every substep ([solver.rs:2689-2701](../src/sim/solver.rs#L2689-L2701)). | A sliding vertex retains `0.85^iterations` **per substep** (`0.85^72 ≈ 8×10⁻⁶` per frame at Balanced!), making floor "friction" strongly preset-dependent and nearly sticky. On GPU, post-contact floor passes apply 2 extra `0.85` factors (`0.85^(iterations+2)`, [gpu_solver.rs:3773-3777](../src/sim/gpu_solver.rs#L3773-L3777)). |
| 5 | **§8 (line 156), §10 (line 189), §12 (line 219):** Attributes failing `verify_lifting_arm_high_res_and_true_time_mass_scaling` (`SF = 0.91`) solely to mesh sensitivity/design margin and suggests retuning the sample or test. | That test runs `GpuInflatableSolver::step_async` with **sealed chambers** and **`contact_enabled = true`** ([tests.rs:7393-7419](../src/tests.rs#L7393-L7419)). | Directly hits two **GPU-only bugs**: backwards async readback harvesting ([gpu_solver.rs:4147-4149](../src/sim/gpu_solver.rs#L4147-L4149)) rewinding sealed gas state by 2 frames, and an unconditional extra `project_stitches` pass on every contact-check substep ([gpu_solver.rs:3760-3767](../src/sim/gpu_solver.rs#L3760-L3767)) inflating `stitch_lambda` / lowering `seam_sf`. |
| 6 | **§2 (line 56) & §9 (line 166):** Payload ramp listed, but fabric gravity ramp and mass floors missed. | `ext_load_scale` also multiplies **fabric gravity** (`g_eff = 9.81 * ext_load_scale`, [solver.rs:2556-2561](../src/sim/solver.rs#L2556-L2561)) whenever mounted weights exist on a pressurized project. `gsm_kg` is floored at `0.04` (40 gsm) and `vert_area` at `1e-5 m²` ([solver.rs:1074-1085](../src/sim/solver.rs#L1074-L1085)). | Fabric gravity fades in with payloads; ultralight films (<40 gsm) and tiny sliver/sub-5 mm triangles gain phantom static weight. |
| 7 | **§7 (line 149):** *"Aerodynamic drag ... The effect is minor."* | Quadratic drag (`Cd = 1.28`) uses real air density against 120–1000× inflated nodal inertia ([solver.rs:2500-2538](../src/sim/solver.rs#L2500-L2538)). | Drag only *appears* minor because inertia is inflated. For real 46–70 gsm inflatables, aerodynamic drag and added air mass are major; moreover, applying `Cd = 1.28` to every triangle double-counts front and back faces of closed shells as well as internal walls. |
| 8 | **§7 (line 147):** Press plate limitations incomplete. | [solver.rs:2636-2638](../src/sim/solver.rs#L2636-L2638), [2704-2725](../src/sim/solver.rs#L2704-L2725) | In addition to not tilting, the press plate is **completely frictionless**, updates vertices sequentially (index-order bias), and enforces a hardcoded **1.5 cm minimum gap** above `floor_y` (preventing full compression of thin pouches). |
| 9 | **§3 (line 83) & Summary (line 16):** Minor wording/numeric nits. | Linear cloth break strain across the 5 presets is **8.4–17.9%** (5.4–9.0% for seams), vs "7–18%". Cantilever error is global **beam/membrane XPBD convergence** (axial + shear), not local fabric dihedral bending stiffness `B`. | Small clarifications that prevent conflating continuum beam bending with local cloth flexural rigidity. |

---

## Part 2 — Missing Realism Issues & Bugs

### A. GPU vs. CPU Solver Divergences & GPU-Only Bugs (Major Omission)

Although [gpu_shaders.wgsl:5](../src/sim/gpu_shaders.wgsl#L5) claims full parity with the CPU solver, [gpu_shaders.wgsl](../src/sim/gpu_shaders.wgsl) was excluded from the original report's scope. The GPU solver diverges from CPU in critical ways:

1. **Backwards double-buffered async readback harvest (`CRITICAL`)** — [gpu_solver.rs:4147-4149](../src/sim/gpu_solver.rs#L4147-L4149), [4196-4202](../src/sim/gpu_solver.rs#L4196-L4202), [4244](../src/sim/gpu_solver.rs#L4244)
   - `step_async` copies frame `N` into `cur = readback_cursor` and flips `readback_cursor = si ^ 1`. When both readback slots are in flight (normal for heavy meshes or tight loops once `step_count >= 8`), `prev = readback_cursor ^ 1` holds **frame `N+1` (newer)** and `cur = readback_cursor` holds **frame `N` (older)**.
   - Line 4149 executes `self.harvest_readback_slot(prev) | self.harvest_readback_slot(cur)` (non-short-circuiting `|`), harvesting **frame `N+1` first** and immediately **overwriting** all telemetry, `chamber_gas` (`air_mass_kg`, `temp_k`, `last_volume_m3`), `effective_pressures_pa`, `last_volumes`, `last_max_strain`, `last_intersection_count`, and `press_plate_y` with **frame `N`**.
   - Because `record_step_commands` unconditionally uploads CPU `chamber_gas` back to GPU every frame ([gpu_solver.rs:3441-3443](../src/sim/gpu_solver.rs#L3441-L3443)), this **rewinds sealed-chamber gas state by 2 frames**, injecting spurious adiabatic temperature/pressure spikes (`T *= (V_frameN / V_frameN+2)^0.4`) and blinding backtracking to instabilities in the newer frame.

2. **Unconditional extra `project_stitches` pass on contact-check substeps (`HIGH`)** — [gpu_solver.rs:3751-3778](../src/sim/gpu_solver.rs#L3751-L3778) vs CPU [solver.rs:4058-4068](../src/sim/solver.rs#L4058-L4068)
   - Inside `if run_contacts && n_t > 0` (always true on the final substep whenever `contact_allowed` is enabled), contact/floor/base passes use `dispatch_workgroups_indirect` (0 workgroups when `contact_count == 0`), but `project_stitches` uses **unconditional `dispatch_workgroups`** ([gpu_solver.rs:3760-3767](../src/sim/gpu_solver.rs#L3760-L3767)).
   - Even with zero contacts, GPU runs an extra stitch projection on the final substep right before `update_stitch_tensions`—without following membrane/base/floor projections—perturbing `stitch_lambda`, `max_seam_tension_n_per_cm`, and `seam_sf`.

3. **Isotropic fabric mode reports zero cloth tension & `SF = 99.9` on GPU (`HIGH`)** — [gpu_shaders.wgsl:1071-1080](../src/sim/gpu_shaders.wgsl#L1071-L1080), [1161-1168](../src/sim/gpu_shaders.wgsl#L1161-L1168), [2352-2376](../src/sim/gpu_shaders.wgsl#L2352-L2376)
   - When `orthotropic_enabled = false`, `update_edge_tensions` writes `edges_rw[e].tension_n_per_cm`, but `edges_buf` is never read by vertex stress gathering, rendering, or telemetry; `eval_tri_strain_tension` skips updating `tri_tension`, leaving `max_cloth_tension_n_per_cm = 0.0` and `cloth_safety_factor = 99.9`.

4. **GPU valve/hose flow is NOT solved per substep + 25%/substep vent-dump hack (`HIGH`)** — [gpu_solver.rs:3378-3405](../src/sim/gpu_solver.rs#L3378-L3405), [gpu_shaders.wgsl:2733-2772](../src/sim/gpu_shaders.wgsl#L2733-L2772)
   - Unlike CPU (which evaluates `step_chamber_gas_substeps` on every substep at live volume), GPU integrates a single frame-level `dm_frame` on CPU at **stale constant volume `v_eff`** and feeds constant `dm_per_sub` to the shader. Rapidly inflating collapsed chambers hit `m_res(v_eff)` immediately and starve for the rest of the frame.
   - During venting (`valve_dir < 0`), [gpu_shaders.wgsl:2746-2753](../src/sim/gpu_shaders.wgsl#L2746-L2753) dumps displaced mass on volume squeeze and—whenever `dm_per_sub > -1e-10`—dumps **25% of excess air mass every substep** (`0.75^36 = 3.2e-5` remaining in one frame), completely ignoring valve orifice and hose restriction.
   - During inflation (`valve_dir > 0`), GPU hard-clamps `p_gauge <= res_pa` even under external crushing ([gpu_shaders.wgsl:2771](../src/sim/gpu_shaders.wgsl#L2771)), unlike CPU's `res_pa.max(350_000.0)`.

5. **Contact velocity damping & velocity-level Coulomb friction are `N×` weaker on GPU (`MEDIUM-HIGH`)** — [gpu_shaders.wgsl:2279-2332](../src/sim/gpu_shaders.wgsl#L2279-L2332) vs CPU [solver.rs:2803-2862](../src/sim/solver.rs#L2803-L2862)
   - CPU applies velocity contact impulses sequentially (Gauss–Seidel); GPU uses a single weighted-Jacobi pass dividing by `wt_norm = max(sum(|w_k|), 1.0)`. Vertices in `N` simultaneous fold contacts receive `1/N` of CPU's normal damping and tangential friction.

6. **Additional GPU reliability, precision & overflow divergences (`MEDIUM`)**
   - **Broken `NaN`/`Inf` detection ([gpu_solver.rs:3057-3059](../src/sim/gpu_solver.rs#L3057-L3059)):** Only checks `last_max_strain.is_finite()`, but WGSL `min(max(..., 0.0), 100.0)` ([gpu_shaders.wgsl:1066-1067](../src/sim/gpu_shaders.wgsl#L1066-L1067)) turns `NaN`/`Inf` into finite bounds.
   - **Backtracking differences:** GPU has no "keep lowest `crumple_score`" fallback ([gpu_solver.rs:4171-4192](../src/sim/gpu_solver.rs#L4171-L4192), [4353-4360](../src/sim/gpu_solver.rs#L4353-L4360)), fails to restore `self.last_volumes` on rollback ([gpu_solver.rs:3020-3051](../src/sim/gpu_solver.rs#L3020-L3051)), and in `step_async` consumes caller frames for retries.
   - **Fixed-point `atomic<i32>` wraparound:** Chamber volume (`VOL_FIXED_SCALE = 1e6`) wraps modulo $2^{32}$ at **`±2.147 m³`** and clips single tetrahedra > 100 L ([gpu_shaders.wgsl:2468-2472](../src/sim/gpu_shaders.wgsl#L2468-L2472)); press-plate numerator (`PLATE_NUM_SCALE = 1e9`) wraps at **`2.147 kg·m`** ([gpu_shaders.wgsl:1331-1334](../src/sim/gpu_shaders.wgsl#L1331-L1334)).
   - **Press-plate divergences ([gpu_shaders.wgsl:1315-1366](../src/sim/gpu_shaders.wgsl#L1315-L1366)):** Single-substep force readout (vs. frame average on CPU), final-iteration-only contact area count (can undercount to `0.0`), and ghost-mass momentum error for vertices caught between `py` and `py + dy`.
   - **Silent collision truncation & `f32` limits:** Fixed `max_hash_entries` / `max_contacts` silently drop contacts (dense VT can starve EE, [gpu_solver.rs:1255-1256](../src/sim/gpu_solver.rs#L1255-L1256)); no mid-frame CCD stride tightening on first impact; `f32` EE parallel threshold `1e-12` ([gpu_shaders.wgsl:413](../src/sim/gpu_shaders.wgsl#L413)) degrades on fine meshes; `overlap_liters` is hardcoded to `0.0` ([gpu_solver.rs:4482](../src/sim/gpu_solver.rs#L4482)).

---

### B. Seams, Topology & Bending Across Seams

1. **Zero bending stiffness across every seam (`HIGH`)** — [mesher.rs:2288-2330](../src/sim/mesher.rs#L2288-L2330)
   - `BendingPair`s are built only between triangles sharing global vertex indices within the same piece. Because sewn pieces (and even self-closing seams like cylinder longitudinal seams and darts) use disjoint vertex indices welded by `seam_stitches`, **every seam is a 0-stiffness pin hinge**.
   - In reality, sewn/welded seams contain 2–4 fabric layers plus stitch/weld bead and are **2–8× stiffer in bending** than base cloth. Modeling them as free hinges creates unphysical preferential creases along every seam under low pressure, deflation, or buckling.

2. **3-way T-junction all-pairs clique seams under-report baffle tension (`HIGH`)** — [mesher.rs:2401-2431](../src/sim/mesher.rs#L2401-L2431)
   - Multi-member seams emit $\binom{k}{2}$ stitches per vertex (`for a in 0..m { for b in (a+1)..m }` → 3 stitches for a T-junction, 6 for an X-junction).
   - Effective weld stiffness scales quadratically as $k(k-1)/2$, and load distribution across the redundant triangle `(A–B, B–C, C–A)` is statically indeterminate. Because a baffle's pull splits across two stitches (`A–C`, `B–C`), per-stitch readout ([solver.rs:2910-2915](../src/sim/solver.rs#L2910-L2915)) can **under-report true baffle seam tension by up to ~2×** (overestimating seam SF by up to 2×).
   - `seam_render_edges` ([mesher.rs:2421-2431](../src/sim/mesher.rs#L2421-L2431)) only reads `first_stitch[k]` (pair `(0,1)`), so the 3D heatmap hides baffle stitches `(0,2)` and `(1,2)`.

3. **Shared-side multi-seam segment desync leaves open seam slits (`HIGH` bug)** — [mesher.rs:1949-1980](../src/sim/mesher.rs#L1949-L1980), [2391-2420](../src/sim/mesher.rs#L2391-L2420)
   - `boundary_seg_counts` takes `.max(segs)` in a single non-transitive pass, while stitching iterates `0..min_v`. If Side S of Piece A participates in Seam 1 (with a 10 cm side → 4 segs) and Seam 2 (with a 30 cm side → 10 segs), Side S gets 11 vertices and Seam 1 zips only `A[0..5]` to `B[0..5]`, leaving 60% of Side S unsewn to Piece B.

4. **Duplicate stitches at corners and closed-loop endpoints (`MEDIUM`)** — [mesher.rs:2033-2041](../src/sim/mesher.rs#L2033-L2041), [2399-2420](../src/sim/mesher.rs#L2399-L2420)
   - No `(va, vb)` stitch deduplication exists. Shared corners across adjacent seams and closed-loop seams (`v[0] == v[min_v - 1]`, e.g., circular cylinder caps) emit duplicate stitches, doubling local stiffness and splitting reported corner tension. Also, `spacing_m` ([mesher.rs:2383-2396](../src/sim/mesher.rs#L2383-L2396)) uses unresampled CAD polyline length instead of meshed chord length, biasing reported `N/cm` on curved/mismatched seams.

5. **Seam allowance mass omitted (`LOW-MEDIUM`)** — [geometry.rs:3118-3414](../src/model/geometry.rs#L3118-L3414)
   - Beyond unmodeled seam stiffening noted in the original report, `mesher.rs` ignores `seam_allowance_cm`, omitting 10–25% of actual fabric weight on small/segmented actuators with 1.5 cm allowances.

---

### C. Fabric Constitutive, Failure & Pattern-Transform Gaps

1. **Single global `FabricMaterial` per project (`HIGH` modeling limit)** — [types.rs:649](../src/model/types.rs#L649)
   - No per-piece materials or per-seam strength/stiffness overrides exist. Users cannot model inextensible strain-limiting spines/layers (a core mechanism in soft bending actuators) or mixed heavy-canvas + lightweight-ripstop assemblies.

2. **Isotropic failure criterion on orthotropic cloth and seams (`MEDIUM-HIGH`)** — [solver.rs:4195-4200](../src/sim/solver.rs#L4195-L4200), [4296-4306](../src/sim/solver.rs#L4296-L4306)
   - A single scalar `cloth_break_strength_n_per_cm` is compared against Mohr's circle maximum principal tension regardless of direction, ignoring warp vs. weft vs. bias strength anisotropy. Similarly, `stitch_lambda` takes the 3D force magnitude, treating perpendicular seam peel identically to parallel in-plane seam shear.

3. **Woven shear-lock simultaneous update & finite-strain coupling (`MEDIUM`)** — [solver.rs:3324-3371](../src/sim/solver.rs#L3324-L3371)
   - Bias shear `d_ls` and shear-lock `d_lock` are both computed from the same `cs` and `denom_s` before updating positions and summed (`d_tot = d_ls + d_lock`)—equivalent to Jacobi-summing two collinear constraints, which can overshoot when both are stiff.
   - `C_s = w_u · w_v` scales with `|w_u||w_v|`, so shear locking triggers slightly earlier under high biaxial tension.

4. **Isotropic fallback stiffness mismatch (`MEDIUM` bug)** — [solver.rs:1091-1092](../src/sim/solver.rs#L1091-L1092) vs [1516-1520](../src/sim/solver.rs#L1516-L1520)
   - `new()` initializes `edge_stiffness = e_iso * 1.15`, whereas `update_live_parameters()` overwrites it with `e_iso * (0.85 * avg_edge / rest_len)`. Any live parameter edit silently softens isotropic fabrics by ~26% (on top of triangle-spring mesh anisotropy and emergent Poisson ratio `ν ≈ 1/3`).

5. **Un-checkpointed tension EMAs & last-substep sampling (`MEDIUM`)** — [solver.rs:1558-1608](../src/sim/solver.rs#L1558-L1608), [2910-2915](../src/sim/solver.rs#L2910-L2915), [4062](../src/sim/solver.rs#L4062), [4193-4201](../src/sim/solver.rs#L4193-L4201)
   - Neither CPU nor GPU checkpoints `tri_tension` or `stitch_tension` before backtracking, so failed/exploding retry attempts pollute the `0.75/0.25` EMA. Additionally, readouts sample only the **last substep's** `lambda` (and on CPU, `detect_and_project_contacts` adds an extra `project_stitches` call on active contact substeps, accumulating extra `stitch_lambda`).

6. **Grain-angle (`grain_angle_deg`) bugs in 2D pattern transforms (`MEDIUM` bug)** — [geometry.rs:1413-1447](../src/model/geometry.rs#L1413-L1447), [1469-1659](../src/model/geometry.rs#L1469-L1659)
   - `rotate_piece` rotates piece geometry without rotating `grain_angle_deg`, shifting the weave relative to the piece.
   - `apply_symmetry_transform` (`MirrorX` / `MirrorY`) and `create_symmetry_copy` do not negate `grain_angle_deg`, breaking left/right orthotropic symmetry on bias-cut patterns.

---

### D. Chambers, Volume, Normals & Pneumatics

1. **`vol_m3.abs()` hides chamber inversion; open surfaces break volume & pressure (`HIGH`)** — [solver.rs:1367-1387](../src/sim/solver.rs#L1367-L1387), [validation.rs:28-138](../src/model/validation.rs#L28-L138)
   - `compute_chamber_volume_m3` takes `.abs()` of the origin-based signed tetrahedral sum: an inverted chamber reports positive volume while pressure applies inward suction.
   - `validate_project` never checks watertightness (unsewn edges, unsewn holes, missing caps) and is purely advisory. On an open surface, origin-relative volume is **not translation-invariant** (corrupting sealed-gas `PV = mRT`) and produces unbalanced "rocket thrust". Even on closed meshes, volume is computed on unwelded `positions` rather than `pressure_positions`.

2. **Heuristic normal orientation & shared-baffle double-flip bug (`HIGH` bug)** — [mesher.rs:3219-3259](../src/sim/mesher.rs#L3219-L3259)
   - `orient_unhinted_chamber_pieces` relies on centroid radial dot products (failing on concave/L/U/toroidal chambers and central baffles with `radial.length() <= 0.02`).
   - `flipped[pi] = true` is set **only** inside `if should_flip`, not in the `else` branch. A shared baffle (`chamber_in = C1, chamber_out = C2`) that is already correctly oriented for `C1` keeps `flipped[pi] == false` and can be **erroneously flipped** when `C2` is processed.
   - Explicit fold hinges skip baffle normal alignment when `piece.chamber_in != host.chamber_in` yet still mark the baffle `explicit = true`, exempting it from auto-orientation ([mesher.rs:1058](../src/sim/mesher.rs#L1058), [1563-1580](../src/sim/mesher.rs#L1563-L1580)).

3. **Fragile internal-line enclosed-region detection (`MEDIUM`)** — [mesher.rs:2841-3126](../src/sim/mesher.rs#L2841-L3126)
   - Skips pieces with both `chamber_in` and `chamber_out` set (blocking 3-chamber attachments, line 3002), closes endpoint gaps up to **4–12 cm** (falsely closing open C/U-shaped lines, line 2884), assumes attachments lie on `chamber_out` (misassigning interior pouches, line 3094), and cannot split a continuous outer piece with a straight transverse baffle line.

4. **Missing internal air weight, buoyancy & added fluid mass (`MEDIUM`)**
   - When `gravity_enabled = true`, compressed air mass is ignored. At 50–200 kPa gauge, the net buoyancy-adjusted weight of excess compressed air in a 100 L chamber is **~59–235 g**—comparable to or heavier than a 30D silnylon or 70D ripstop envelope. Surrounding air added mass (significant for lightweight shells) is also omitted.

5. **Additional pneumatic & chamber-ID edge cases (`LOW-MEDIUM`)**
   - **Reversed hose/orifice order on Vent ([pneumatics.rs:218-224](../src/sim/pneumatics.rs#L218-L224)):** Calls `coupled_valve_hose_flow_kg_s` (orifice upstream, hose downstream) for venting too, instead of `Chamber → Hose → Valve → Atmosphere`, shifting hose density and choking onset for long/thin hoses.
   - **Closed-mode mass creation floor ([pneumatics.rs:242](../src/sim/pneumatics.rs#L242)):** `m_next = m_next.max(m_atm * 0.05)` violates mass conservation if a sealed chamber expands enough that `P_abs < 0.05·P_atm`.
   - **Hardcoded 32-chamber ID cap ([solver.rs:2342-2347](../src/sim/solver.rs#L2342-L2347)):** `p_table = [0.0; 32]` silently zeroes pressure for any chamber with `id >= 32`.
   - **No inter-chamber orifices / perforated baffles;** same-chamber tension webs (`chamber_in == chamber_out`) are rejected as an `Error` by [validation.rs:46-57](../src/model/validation.rs#L46-L57) even though the solver handles `net_p = 0` cleanly.

---

### E. Meshing, 3D Initialization, Contacts & Boundary Conditions

1. **Mesh quality, anisotropy & silent coarsening (`MEDIUM-HIGH`)** — [triangulate.rs:162-245](../src/sim/triangulate.rs#L162-L245), [317-390](../src/sim/triangulate.rs#L317-L390), [mesher.rs:9-10](../src/sim/mesher.rs#L9-L10), [1933-1959](../src/sim/mesher.rs#L1933-L1959), [2645](../src/sim/mesher.rs#L2645)
   - Fixed 0°/60°/120° hex Steiner grid biases crease/wrinkle orientations; gaps narrower than `0.84·h` receive zero Steiner points (long slivers); short sides forced to `max(3)` segments create high-aspect slivers; no quality refinement or post-Sloan Delaunay restoration; Sloan edge recovery stops silently at 32 passes.
   - Internal sew lines greedily snap onto nearby vertices within `0.15·h` (interior) or `0.28·h` (endpoints — up to **0.84 cm** UV distortion at `h = 3 cm`) and can merge two consecutive samples onto one vertex, collapsing a partner seam edge to zero length.
   - `MAX_INTERACTIVE_TRIS = 60_000` silently coarsens large structures (e.g., ≥6.2 cm on a 100 m² structure).
   - Degenerate triangles (`area < 1e-10 m²`) set `woven_tris.inv_area = 0.0`, silently disabling membrane stiffness while keeping pressure and contact loads.

2. **Non-isometric 3D initialization (`MEDIUM`)** — [mesher.rs:385-417](../src/sim/mesher.rs#L385-L417), [587-843](../src/sim/mesher.rs#L587-L843), [1034-1055](../src/sim/mesher.rs#L1034-L1055), [1656-1930](../src/sim/mesher.rs#L1656-L1930)
   - Flat 2-panel pouch puffing (`6–20 mm`), `FoldBack` offsets (`≤25 mm`), affine cylinder patch wrapping, `LensCurved` compression, and un-foreshortened frustums bake in initial strain, bias buckling direction, and create **invented initial air volume** that alters trapped air mass when `sealed = true`.

3. **Brittle `stabilize_base` selection & over-constraint (`MEDIUM-HIGH`)** — [mesher.rs:2556-2622](../src/sim/mesher.rs#L2556-L2622)
   - Explicit `is_base` uses an axis-aligned AABB `is_planar` check: a **tilted flat base** fails `is_planar` and pins only its single lowest corner, while an axis-aligned base pins **every vertex** of the cap, blocking end-cap doming and creating artificial seam stress concentrations.
   - Without `is_base`, boundary conditions depend on **piece name-sniffing** (`"lower cap"`, `"bottom cap"`, `"upper tube"`). If neither matches (with `stabilize_base: true` on by default), a global `min_y` fallback glues the entire bottom meridian of horizontal tubes/beams in mid-air.

4. **Mounted payload limitations (`MEDIUM`)** — [solver.rs:1272-1355](../src/sim/solver.rs#L1272-L1355), [validation.rs:71-83](../src/model/validation.rs#L71-L83)
   - Applied as independent `-Y` point forces on free vertices—no rigid mounting plate, moment transfer/rotational inertia, patch stiffening, or collision volume.
   - Kernel weights (`0.25 + 0.75 * (1 - d²/r²)`) are not area-weighted (skewing load center toward dense boundary meshes), truncate at seam boundaries, fall back to a **single-vertex stress singularity** when `radius_cm < h`, and are not bounds-checked against piece polygons/holes.

5. **Self-contact & determinism gaps (`MEDIUM`)**
   - **Unconstrained non-stride substeps ([solver.rs:2646](../src/sim/solver.rs#L2646), [2731](../src/sim/solver.rs#L2731)):** `self.contacts` is cleared every substep but only detected every `contact_stride` substeps (`active_contact_stride = 2` at Balanced, or `substeps/6` before first contact), allowing surfaces to drift together between checks.
   - **Velocity Coulomb friction skipped for sliding/resting contact ([solver.rs:2819](../src/sim/solver.rs#L2819)):** `if rel_vn >= -1e-9 { continue; }` skips velocity friction unless surfaces are actively approaching (leaving only position-level friction).
   - **2-ring T-junction exclusion ([mesher.rs:2488-2521](../src/sim/mesher.rs#L2488-L2521)):** Leaves a `~2h` contact-free zone around every baffle-to-outer-wall junction.
   - **Core-count non-determinism ([mesher.rs:2734](../src/sim/mesher.rs#L2734)):** `build_spatial_vertex_domains` partitions Gauss–Seidel domains by `rayon::current_num_threads()`, causing buckling/wrinkling trajectories to differ across machines. **Fixed:** the split now depends on vertex count only; guarded by `cpu_results_do_not_depend_on_thread_count`.
   - **Fabric slipping through itself when crushed:** **Fixed:** a triangle squashed nearly flat let its corner slide over its own opposite edge and out through the next triangle. Detection skipped that pair, so there was no movement bound. `slip_edge` in `contact.rs` (mirrored in `gpu_shaders.wgsl`) now bounds it, and the bound towards the closest partner no longer has a `0.25·d` floor. Guarded by `contact_pinched_fold_balanced_cpu` and `contact_pinched_fold_gpu`.

---

## Part 3 — Amended Priority Recommendations

Before investing in major constitutive upgrades from §12 of [SIMULATION_REALISM_REPORT.md](./SIMULATION_REALISM_REPORT.md), several **concrete correctness bugs** discovered in this audit should jump to the top of the queue:

### Tier 1 — Immediate correctness bugfixes (high impact, low effort)
1. **Fix GPU `step_async` double-buffered readback harvest order** (`harvest_readback_slot(cur)` before `prev`, or track per-slot frame IDs) and **switch GPU `project_stitches` inside the contact block to indirect dispatch** (skip when `contact_count == 0`). Re-run `verify_lifting_arm_high_res_and_true_time_mass_scaling` afterward to separate true design margin from GPU bugs.
2. **Fix GPU isotropic tension reporting** (bind/read `edges_buf` or compute isotropic triangle tension), **GPU `NaN`/`Inf` detection** (explicit `is_nan`/`is_inf` atomic flag before clamping), **GPU backtrack `last_volumes` restore**, and **remove the 25%/substep vent-dump hack** (solve orifice+hose flow per substep in the shader or sub-integrate accurately).
3. **Fix meshing & topology bugs:**
   - Set `flipped[pi] = true` (or a `visited[pi]` flag) in the `else` branch of `orient_unhinted_chamber_pieces` so shared baffles are never flipped twice; move toward half-edge normal propagation.
   - Make `boundary_seg_counts` transitive across shared sides (or split sides at seam endpoints) and deduplicate `(va, vb)` stitches at corners and closed loops.
   - Fix `grain_angle_deg` updates in `rotate_piece` and `apply_symmetry_transform` (`MirrorX`/`MirrorY`).
   - Fix isotropic `edge_stiffness` formula mismatch between `InflatableSolver::new()` and `update_live_parameters()`.
   - Checkpoint `tri_tension` / `stitch_tension` EMAs on backtrack; stop using `vol_m3.abs()` to hide inverted chambers (track signed volume + watertight validation).

### Tier 2 — Structural & boundary realism fixes (medium effort)
4. **Fix 3-way T-junction seam modeling & reporting:** Replace all-pairs $\binom{k}{2}$ cliques with a star/hub or non-redundant stitch topology (or report resultant per-member nodal seam force per unit length) and display all members in 3D seam heatmaps.
5. **Add cross-seam bending hinges** (at least 1–4× base cloth flexural rigidity across welded seam edges) so seams stop behaving as 0-stiffness pin hinges.
6. **Support per-piece `FabricMaterial` overrides** (enabling strain-limiting spines/layers and hybrid-fabric actuators) and **directional failure metrics** (warp/weft/bias cloth strengths, peel vs. shear seam strengths).
7. **Replace brittle `stabilize_base` heuristics** with explicit plane/vertex boundary conditions (checking true PCA planarity instead of AABB, eliminating name-sniffing, and allowing radial expansion / end-cap doming), plus **Coulomb friction on floor and press plate** (removing the `0.85^iterations` per-substep loop and the hardcoded 1.5 cm plate-to-floor stop).

### Tier 3 — Physics & validation roadmap (aligning with original §12)
8. **Validation quality preset** (residual-based convergence, no hidden ramps/clamps/backtracking, explicit UI banner whenever stabilization modified physics).
9. **True-Time mass & dynamics cleanup:** Remove `min_eff_mass` quadratic mismatch, `inv_mass_scale` distortion of payloads, and `30×` scaling (or rename the toggle and fix the contradictory UI tooltip); add internal compressed-air weight and buoyancy under gravity.
10. **Nonlinear biaxial J-curve fabric law, physical preset calibration, and proper pneumatic thermodynamics** (including correct `Hose → Orifice` ordering during venting, energy-balanced filling/venting, chamber `V/A` thermal time constant, negative gauge pressure support, and GPU `i32` overflow-safe reductions).
