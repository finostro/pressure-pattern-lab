# Stress Telemetry, Failure Prediction & Singularity Analysis Report

**Scope:** Investigation of premature and mesh-dependent `FAILURE PREDICTED` (`SF < 1.0`) warnings on the multi-chamber lifting-arm designs (`samples/lifting_arm_*.json`), diagnostic criteria to distinguish real structural hotspots from simulator artifacts, and the proposed simulator telemetry solution (Option 2).

**Related files:** [solver.rs](../src/sim/solver.rs), [gpu_solver.rs](../src/sim/gpu_solver.rs), [gpu_shaders.wgsl](../src/sim/gpu_shaders.wgsl), [mesher.rs](../src/sim/mesher.rs), [inspector.rs](../src/ui/inspector.rs), [presets.rs](../src/model/presets.rs), [SIMULATION_REALISM_REPORT.md](SIMULATION_REALISM_REPORT.md).

---

## 1. Executive Summary

After fixing the high-resolution mesh-collapse bugs (lens arch initialization, `fine_inertia_restore` double-counting, seam-cap throttling, and CCD scaling), the lifting-arm designs inflate and actuate cleanly with zero intersections down to `1.0 cm` mesh resolution (`22,092` triangles). However, the simulator still displays **`FAILURE PREDICTED`** (`will_break = true`, `SF < 1.0`) — sometimes as early as frame 8 before inflation even begins, and increasingly severely as mesh resolution is refined.

Per-vertex and per-seam diagnostics show that this is **not** a single cause, but **two separate phenomena acting together**:

1. **Simulator & telemetry artifacts (false / mesh-dependent alarms):**
   - `will_break` is evaluated during zero-pressure startup seam-zipping (`P1 = 0, P2 = 0`), turning an initial 3D pose gap (`8.15 cm`) into a frame-8 `Cloth Tear (SF = 0.95)` before pressure turns on.
   - Peak stress is taken from the raw **single worst vertex / single worst stitch** (`F_corner / spacing_m`). At a sharp re-entrant corner, refining the mesh shrinks `spacing_m` ($\propto h$) while the corner force remains finite, causing reported tension to diverge as $1/h$ (`104 → 146 → 243 N/cm`).
2. **Real structural stress concentrations in the lifting-arm patterns:**
   - Across **95% of the arm**, stress is well within limits (`SF = 3–15×`).
   - At the **sharp 4-way re-entrant miter hinge corner** (where `Top Hinge Seam`, the 3-way pocket seams, the baffle-wall hinge seam, and the cylinder seam all terminate at one point), a real concentrated load of **`~220–330 N`** enters the notch tip — rising from `112 N/cm` at `P1 = 20 kPa, P2 = 0` to `157 N/cm` (`SF = 0.76`) at `P2 = 39–57 kPa` against the `120 N/cm` seam break limit of 210D TPU-coated nylon.
   - Additionally, `arm_bottom_lens` has a **+16.1% (Model A) to +31.1% (Model B)** seam arc-length mismatch along the 3-way pocket seams, adding localized end-stitch loading.

Because both effects occur at the exact same corner, simply suppressing or smoothing everything would risk hiding real tear points. This report defines an engineering method to distinguish real hotspots from simulator bugs, and proposes a **physical cohesive-gauge telemetry design** that eliminates startup and $1/h$ mesh artifacts while preserving truthful detection of genuine structural failure.

---

## 2. Measured Evidence

All lifting-arm samples use **TPU-Coated Nylon (210D)** (`cloth_break = 190 N/cm`, `seam_break = 120 N/cm`, `tensile_stiffness = 160 N/mm`, `true_time_dynamics = true`).

### 2.1 GPU UI Default (`step_async`, Balanced `36 substeps × 2 iters`, 120 frames)

| Sample | Res (cm) | Failing Frames | First Fail Frame & Cause | Steady Cloth Peak (`SF`) | Steady Seam Peak (`SF`) |
|---|---|---|---|---|---|
| `120cm Model A (±22°)` | `2.5` | `4 / 120` | `f=36` Seam Rip (`127.9 N/cm`, `SF=0.94`) | `106 N/cm` (`1.79×`) | `90 N/cm` (`1.34×`) |
| `120cm Model A (±22°)` | `1.0` | **`97 / 120`** | **`f=8` Cloth Tear at `P=0` (`201.0 N/cm`, `SF=0.95`)** | **`224–247 N/cm` (`0.77–0.85×`)** | **`195–243 N/cm` (`0.49–0.62×`)** |
| `120cm Model B (±10°)` | `2.5` | `45 / 120` | `f=29` Seam Rip (`137.2 N/cm`, `SF=0.87`) | `131–147 N/cm` (`1.30–1.45×`) | `118–171 N/cm` (`0.70–1.02×`) |
| `50cm Model A (±22°)` | `1.6` | `9 / 120` | `f=27` Seam Rip (`162.6 N/cm`, `SF=0.74`) | `76 N/cm` (`2.51×`) | `64 N/cm` (`1.88×`) |

### 2.2 CPU Spatial Breakdown (`120cm Model A`, `24 substeps × 2 iters`)

Inspecting `p50`, `p95`, and `max` across all vertices and stitches exposes the sharp localization and mesh scaling:

| Case / Frame | Pressures (`P1 / P2`) | Cloth `p50 / p95 / max` (N/cm) | Worst Cloth Vertex | Seam `p50 / p95 / max` (N/cm) | Worst Stitch (`spacing`) | Corner Force $T_{\max} \cdot h$ |
|---|---|---|---|---|---|---|
| `res=2.5`, `f=2` | `0.0 / 0.0 kPa` | `5.5 / 23.3 / 114.8` | `arm_dist_tube (69.1, -0.8)` | `3.4 / 24.6 / 52.2` | `Top Hinge Seam` (`2.44 cm`) | `127 N` (zip shock) |
| `res=2.5`, `f=30` | `19.9 / 0.0 kPa` | `21.5 / 26.5 / 136.5` | `arm_dist_tube (69.1, -0.8)` | `9.3 / 39.8 / 112.2` | `Top Hinge Seam` (`2.44 cm`) | `274 N` |
| `res=2.5`, `f=60` | `19.1 / 0.0 kPa` | `21.3 / 28.4 / 143.0` | `arm_dist_tube (69.1, -0.8)` | `10.8 / 34.2 / 136.8` (`SF=0.88`) | `Top Hinge Seam` (`2.44 cm`) | `334 N` |
| `res=1.5`, `f=30` | `17.8 / 0.9 kPa` | `20.2 / 24.8 / 159.1` | `arm_dist_tube (69.1, -0.8)` | `8.2 / 25.5 / 145.7` (`SF=0.82`) | `Top Hinge Seam` (`1.51 cm`) | `220 N` |
| `res=1.0`, `f=50` (GPU) | `12.9 / 0.0 kPa` | `— / — / 220.3` (`SF=0.86`) | hinge corner | `— / — / 243.1` (`SF=0.49`) | `Top Hinge Seam` (`~1.00 cm`) | `243 N` |
| `res=2.5`, `f=90` (lift) | `24.3 / 39.2 kPa` | `27.4 / 38.2 / 151.9` | `arm_prox_tube (30.7, 18.8)` | `12.9 / 35.1 / 157.0` (`SF=0.76`) | `Top Hinge Seam` (`2.44 cm`) | `383 N` |

**Key takeaway from the table:**
- Bulk cloth tension (`p50 ≈ 20.5 N/cm`, `p95 ≈ 25–28 N/cm`) and bulk seam tension (`p50 ≈ 8–11 N/cm`, `p95 ≈ 25–40 N/cm`) are **completely resolution-independent**.
- The **integrated corner force** ($F_{\text{corner}} = T_{\max} \cdot \text{spacing}$) stays in a consistent **`~220–380 N`** band across `2.5 cm`, `1.5 cm`, and `1.0 cm`, while dividing by `spacing_m` drives `T_max` up from `112` to `243 N/cm`.

### 2.3 Pre-Simulation Pattern Geometry Audit

| Sample | `Top Hinge` mismatch | `Pocket Walls Hinge` mismatch | `3-Way Pocket` mismatch (`arm_bottom_lens` vs tube/wall) | Initial 3D `Pocket Walls Hinge` gap |
|---|---|---|---|---|
| `120cm Model A (±22°)` | `0.0%` | `0.0%` | **`+16.1%`** (`46.46` vs `40.06 cm`) | `8.15 cm` (`max_seam_gap = 8.95 cm`) |
| `120cm Model B (±10°)` | `0.0%` | `0.0%` | **`+31.1%`** (`50.70` vs `38.72 cm`) | `4.81 cm` |
| `50cm Model A (±22°)` | `0.0%` | `0.0%` | **`+15.9%`** (`31.62` vs `27.31 cm`) | `6.10 cm` |
| `50cm Model B (±10°)` | `0.0%` | `0.0%` | **`+30.6%`** (`34.43` vs `26.40 cm`) | `3.28 cm` |

---

## 3. How to Tell a Real Design Hotspot from a Simulator Bug

Use these four checks whenever the simulator reports `FAILURE PREDICTED`:

### Check 1: Zero-Load & Pressure-Scaling Test (`P = 0` vs. `P > 0`, Settled `v ≈ 0`)
- **Simulator / startup artifact:** Failure triggers while `P = 0` or during a transient high-velocity frame (`step_count < seam_close_steps`, or right after a backtrack retry). Because XPBD nodal mass is scaled `30×–120×`, dynamic accelerations during gap closing generate artificial inertial Lagrange multipliers $F_{\text{inertia}} = m_{\text{scaled}} a$.
- **Real design stress:** Stress persists after velocities settle (`v ≈ 0`) and scales proportionally with pressure $P$ and external payload.

### Check 2: Mesh-Refinement ($h$-Convergence) Test (`2.5 cm → 1.5 cm → 1.0 cm`)

| Behavior as mesh size $h$ shrinks | Diagnosis |
|---|---|
| `p50`, `p95`, and `max` all converge to constants | **Real smooth stress** (e.g., `samples/tube.json`: seam max is `18.9 → 17.9 → 19.1 N/cm`). |
| `p50` & `p95` converge; single-point `max` diverges as $1/h$ or $1/\sqrt{h}$; **integrated corner force $T_{\max} \cdot h$ stays constant** | **Real geometric singularity** (a sharp zero-radius V-notch / 4-way seam corner carrying a finite concentrated point load). Both the notch load *and* the $1/h$ readout divergence are real. |
| `p50`/`p95` diverge with $h$, CPU ≠ GPU, or a lone sliver triangle spikes with zero neighbor tension | **Simulator / solver bug** (e.g., the `fine_inertia_restore` bug fixed previously). |

### Check 3: Analytical Equilibrium Sanity Check
Compare the solver's integrated force against basic statics:
- On the 120 cm arm (`R = 0.11 m`), Chamber 1 axial end-cap force at `20 kPa` is $P_1 \pi R^2 = 760\text{ N}$.
- During lift at `P2 = 57 kPa`, the bottom bellows pushes the two internal baffle walls (`A ≈ 0.025 m²`) apart with $F_{\text{bellows}} \approx 1{,}425\text{ N}$, reacted entirely in tension across the `31.8 cm` `Top Hinge Seam` (`~45 N/cm` average, peaking `3×–4×` at the two sharp miter ends → **`~135–180 N/cm`**).
- This confirms the `137–157 N/cm` reading at the `Top Hinge Seam` ends is **physically grounded**, not a solver hallucination.

### Check 4: Spatial Footprint & Physical Cohesive Gauge
Real woven fabric and sewn/welded seams do not fail at a mathematical zero-width point; yarns and seam tape redistribute load over a physical **cohesive / tear-zone length** $L_c \approx 1.5\text{–}2.0\text{ cm}$ (matching ASTM D1683 / ISO 13935 strip test widths).
- Averaging load over a fixed physical **`2.0 cm` gauge**:
  - **1-vertex numerical glitches** disappear.
  - **Real distributed overloads** remain unchanged across all resolutions.
  - **Real sharp notches** carrying `240–330 N` converge to a mesh-independent **`120–165 N/cm`** regardless of whether `h = 2.5 cm`, `1.5 cm`, `1.0 cm`, or `0.5 cm` — truthfully flagging `SF ≤ 1.0` without exploding to `500+ N/cm` on fine meshes.

---

## 4. Current Simulator Telemetry Gaps

Examining the current implementation highlights four concrete gaps:

1. **No startup settling guard:** `get_telemetry()` in [solver.rs](../src/sim/solver.rs#L4296-L4320) and [gpu_solver.rs](../src/sim/gpu_solver.rs#L3977-L4045) computes `will_break` identically on frame 1 (while `P = 0` and open 3D seams are zipping shut) as at steady state. Furthermore, the `0.75 / 0.25` EMA on `tri_tension` and `stitch_tension_n_per_cm` ([gpu_shaders.wgsl:885](../src/sim/gpu_shaders.wgsl#L885), [gpu_shaders.wgsl:1079](../src/sim/gpu_shaders.wgsl#L1079)) lets frame-1/2 startup shocks linger into early inflation.
2. **Mesh-dependent single-stitch seam readout:** `update_stitch_tensions` ([gpu_shaders.wgsl:879-886](../src/sim/gpu_shaders.wgsl#L879-L886)) computes `f_n / (st.spacing_m * 100.0)` independently per stitch, and `reduce_stitch_telemetry` ([gpu_shaders.wgsl:2476-2481](../src/sim/gpu_shaders.wgsl#L2476-L2481)) takes the raw global maximum. As `spacing_m` shrinks with mesh resolution, any corner stitch carrying a finite point load diverges as $1/h$.
3. **1-ring only cloth nodal recovery:** `gather_vert_strain_tension` ([gpu_shaders.wgsl:2352-2376](../src/sim/gpu_shaders.wgsl#L2352-L2376)) and `compute_cloth_strain_and_tension` ([solver.rs:4139-4229](../src/sim/solver.rs#L4139-L4229)) average over a vertex's immediate 1-ring triangles. The 1-ring radius shrinks linearly with $h$, so a V-notch tip vertex still diverges as $1/\sqrt{h}$ when refining the mesh.
4. **Opaque UI failure banner:** [inspector.rs:247-263](../src/ui/inspector.rs#L247-L263) displays `"✖ FAILURE PREDICTED: Seam Rip (SF 0.62×)"` without saying *which* seam/piece is failing, whether it is still settling at startup, or whether `p95` across the rest of the structure is safe (`SF > 3×`).

---

## 5. Proposed Solution (Option 2: Resolution-Independent Stress Telemetry)

The goal is to eliminate startup and $1/h$ mesh-refinement artifacts **without ever masking genuine high-stress design points**.

### 5.1 Suppress & Reset Startup Seam-Zip Transients
- Add a `is_settling: bool` field to `SimTelemetry` (true while `step_count < seam_close_steps + 2` and all chambers are still near `0 kPa` / zipping initial 3D gaps).
- When `step_count == seam_close_steps` (the exact frame seam zipping finishes and pressure begins ramping), zero the EMA tension buffers (`tri_tension`, `vert_tension_n_per_cm`, `stitch_tension_n_per_cm`) on both CPU and GPU so zero-pressure zipping impulses never bleed into pressurized telemetry.
- While `is_settling` is true, report `will_break = false` and `failure_mode = "Settling..."` in the Inspector instead of a red `FAILURE PREDICTED` banner.

### 5.2 Physical Cohesive-Gauge Seam Tension (`L_gauge = 2.0 cm`)
Instead of reading a single stitch's `F_i / spacing_i` directly as the global failure peak:
- During meshing ([mesher.rs](../src/sim/mesher.rs)), stitches are already emitted in ordered chains along each seam pair `(seam_idx, pair_idx, k = 0..min_v)`.
- For every stitch $k$ in a chain, precompute a fixed contiguous index window `[k_lo..=k_hi]` along that same chain whose combined physical length $\sum_{j=k_{\text{lo}}}^{k_{\text{hi}}} \text{spacing}_j \ge L_{\text{gauge}}$ (`2.0 cm`, clamped to the chain bounds).
- Compute cohesive-gauge seam tension:
  $$T_{\text{seam}}^{\text{gauge}}(k) = \frac{\sum_{j=k_{\text{lo}}}^{k_{\text{hi}}} F_j}{\max\left(\sum_{j=k_{\text{lo}}}^{k_{\text{hi}}} \text{spacing}_j,\; L_{\text{gauge}}\right)}$$
  *(Note: dividing by $\max(\sum \text{spacing}_j, L_{\text{gauge}})$ ensures even a very short seam $< 2\text{ cm}$ doesn't blow up while keeping uniform long seams exact.)*
- **Properties:**
  - At coarse resolution (`spacing >= 2.0 cm`), the window is 1 stitch — **identical to current behavior**.
  - On a uniform cylinder seam (`tube.json`), averaging identical neighboring stitches gives the **exact Barlow tension** at every resolution.
  - At a sharp notch carrying `240–330 N`, refining `2.5 → 1.5 → 1.0 → 0.5 cm` sums the 1, 2, 3, or 5 stitches inside the `2.0 cm` tear zone and converges smoothly to **`~120–165 N/cm`** instead of diverging to `243 → 500 N/cm`.
- **GPU implementation:** Store `(win_start: u32, win_end: u32, win_len_cm: f32)` per stitch (or a tiny secondary pass over `stitches_rw`) and reduce `max` over `T_seam_gauge` in `reduce_stitch_telemetry`. Zero extra readbacks and negligible cost (`< 0.02 ms`).

### 5.3 Physical Cohesive-Radius Cloth Tension (`R_gauge = 1.5 cm`)
- For meshes with `avg_edge < 0.015 m` (finer than `1.5 cm`), perform $k = \lceil 0.015 / h \rceil - 1$ (clamped to `0..=2`) area-weighted Laplacian smoothing passes over `vert_tension_n_per_cm` across connected interior/same-piece neighbors before computing `max_cloth_tension_n_per_cm` (keeping `vert_strain` unsmoothed for visual strain inspection if desired, or smoothing both consistently).
- At `res >= 1.5 cm`, `k = 0` (exact current 1-ring area-weighted recovery).
- At `res = 1.0 cm` or `0.8 cm`, `k = 1..2` gives a constant `~1.5–2.0 cm` physical averaging patch: uniform membrane fields stay exact (constant fields are fixed points of area-weighted averaging), 1-triangle sliver spikes dampen out, and real corner tear zones converge cleanly with $h$.

### 5.4 Diagnostic Context in `SimTelemetry` & Inspector UI
Extend `SimTelemetry` ([solver.rs](../src/sim/solver.rs#L885-L911)) and the Inspector panel ([inspector.rs](../src/ui/inspector.rs#L246-L263), [inspector.rs:431-460](../src/ui/inspector.rs#L431-L460)) to report:
- `p95_cloth_tension_n_per_cm` and `p95_seam_tension_n_per_cm` (bulk structural load).
- `worst_cloth_piece_name` and `worst_seam_name` (exact hotspot identification, e.g., `Seam Rip on "Top Hinge Seam"`).
- A **hotspot concentration indicator** when `peak > 3.0 × p95`:
  - E.g. `✖ FAILURE PREDICTED: Seam Rip on "Top Hinge Seam" (SF 0.78×) — localized corner concentration (95% of seams ≤ 35 N/cm, SF 3.4×)`.
- Clicking/hovering the hotspot name can reuse the existing `highlighted_seam_idx` uniform ([gpu_shaders.wgsl:2513](../src/sim/gpu_shaders.wgsl#L2513)) to highlight the failing seam directly in the 3D viewport.

### 5.5 Verification Plan
Add automated tests in [tests.rs](../src/tests.rs) verifying all four properties:
1. **Zero-pressure startup silence:** No `will_break` reported during `P = 0` seam-zip frames on `120cm Model A` at `res = 1.0 cm`.
2. **Smooth-field exactness:** `verify_tube_json_resolution_independent_safety_factors` (`2.5 / 1.5 / 1.0 cm`) continues to match analytical Barlow hoop & seam tension within `< 5%`.
3. **Notch $h$-convergence (no $1/h$ blow-up, no hidden failure):** On `120cm Model A`, gauge-averaged peak seam & cloth tensions across `2.5 cm`, `1.5 cm`, and `1.0 cm` stay within `±20%` of each other (instead of jumping `2.2×`), while still flagging the real `Top Hinge Seam` overload under `P2 = 40–57 kPa` lift.
4. **CPU / GPU telemetry parity:** `max_cloth_tension_n_per_cm`, `max_seam_tension_n_per_cm`, and `overall_safety_factor` match between CPU and GPU within `15%`.

---

## 6. Follow-Up: Lifting-Arm Design Fixes (Option 1)

Once Option 2 telemetry is in place, any remaining `SF < 1.0` readout on the lifting arms will represent genuine structural overload at the miter hinge. Addressing those design issues in [presets.rs](../src/model/presets.rs) and `samples/lifting_arm_*.json` would involve:
1. **Matching `arm_bottom_lens` arc length** to the miter tube/baffle seam (`0%` mismatch instead of `+16.1%` / `+31.1%`).
2. **Closing the `8.15 cm` initial 3D gap** between `arm_prox_wall` and `arm_dist_wall` at `Pocket Walls Hinge Seam` so the arm starts near its assembled geometry.
3. **Relieving the 4-way hinge corner load** (wider top hinge arc / radiused transition, lower `P2` lift pressure, or higher-rated RF-welded seam / heavier fabric preset such as 420D/Cordura for a 120 cm 2 kg cantilever).
