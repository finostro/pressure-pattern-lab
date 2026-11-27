# InflataCAD Simulation Realism Report

**Scope:** Static review of the physics in [solver.rs](../src/sim/solver.rs), [pneumatics.rs](../src/sim/pneumatics.rs), [mesher.rs](../src/sim/mesher.rs) and [types.rs](../src/model/types.rs). I also ran the main physics benchmarks in [tests.rs](../src/tests.rs) on the CPU solver (`cargo test --release`, 2026-11-26). The numbers below come from that run. The GPU solver ([gpu_solver.rs](../src/sim/gpu_solver.rs), [gpu_shaders.wgsl](../src/sim/gpu_shaders.wgsl)) is covered only in §9, and only for the items I checked.

> [!NOTE]
> **Revision 2 (2026-11-26).** This version corrects four errors in the first version and adds the GPU solver (§9), which the first version missed. The errors were the inertia range, payload inertia, floor friction, and the diagnosis of the failing lifting-arm test. [SIMULATION_REALISM_REPORT_ANALYSIS.md](./SIMULATION_REALISM_REPORT_ANALYSIS.md) raised them. I checked each item taken from it against the code, and ran an extra CPU-vs-GPU test. Items I did not check are labeled as such.

## Summary

InflataCAD is a **position-based (XPBD) quasi-static form-finding tool**, not a time-accurate structural simulator. It predicts these things well:

- the **inflated shape** of sewn, low-stretch fabric chambers
- **membrane tensions from pressure** (Barlow hoop/axial), within about 1–5%
- **sealed-chamber gas behavior** (Boyle's law, choked/subsonic valve flow)

It is less reliable for these:

- **dynamics and timing** of the structure: inertia is scaled up by 30× to about 1000×, and more on light fabrics, fine meshes and high pressure
- **bending-dominated response**: deflection depends on solver quality, up to 1.8× too soft at the default setting
- **failure prediction**: peak tensions depend on the mesh, and nothing actually tears or leaks
- **real fabric behavior**: the material is linear, with no crimp J-curve, Poisson coupling, creep or hysteresis
- **the GPU solver**: it is the default backend on hardware GPUs, but it has bugs the CPU solver doesn't have, and its results change from run to run (§9)

Many stability tricks change the physics while they are active: startup ramps, backtracking retries with 8× bending, velocity and displacement clamps, and mass that grows with pressure. Final static results are mostly unaffected. The path taken to reach them is not physical.

### Realism scorecard

| Area | Rating | One-line verdict |
|---|---|---|
| Inflated geometry (form-finding) | 🟢 Good | Flat 2D rest state, orthotropic membrane, follower pressure; Niiyama pouch within ~2–4% |
| Membrane stress from pressure | 🟢 Good | Barlow hoop tension within 1.5%; uniaxial Hooke's law within 3% |
| Sealed gas / Boyle's law | 🟢 Good | PV conserved to 0.16% |
| Valve + hose flow | 🟡 Fair | Correct ISO 6358 orifice; hose is incompressible Darcy–Weisbach; reservoir is ideal |
| Gas thermodynamics | 🟡 Fair/heuristic | Adiabatic compression is right; filling and venting temperatures use invented constants |
| Fabric constitutive model | 🟡 Fair | Linear orthotropic with shear lock; no J-curve, Poisson, viscoelasticity or coating |
| Bending stiffness | 🟠 Weak | Plate formula × fudge factors; isotropic; 6–20× too stiff for denim |
| Structural bending (beam) response | 🟠 Weak | 1.27–1.79× softer than Fichter theory, depending on quality preset |
| Dynamics / time accuracy | 🔴 Poor | Mass scaled 30× to about 1000× (mass floor), heavy damping, speed clamps |
| Gravity on fabric | 🔴 Poor (dynamics) / 🟢 (statics) | Static load is correct; fabric falls at g/30 down to about g/1000 |
| Seams | 🟠 Weak | Zero-length welds that act as free hinges (no bending across them); seams joining 3+ pieces stitch every pair; stiffness depends on mesh |
| Contact & friction | 🟡 Fair | Solid CCD; contact thickness depends on mesh, not fabric thickness; floor is close to sticky |
| Failure / safety factors | 🟠 Weak | Peak tension changes about 25% across meshes; nothing actually fails |
| GPU solver parity | 🔴 Poor | Differs from CPU by up to 35% in peak tension; safety factor varies from run to run; valve flow handled differently |

---

## 1. Numerical method

- **Integrator:** XPBD with substeps (symplectic Euler predict, Gauss–Seidel/graph-colored projection, velocity from position change). The app runs `frame_dt = 1/60 s` with the **Balanced** preset by default (36 substeps × 2 iterations) ([prefs.rs:38-45](../src/ui/prefs.rs#L38-L45), [app.rs:1439-1443](../src/ui/app.rs#L1439-L1443)).
- **Statics:** At convergence, XPBD force balance does not depend on mass. That is why static shapes and tensions are good even though the inertia is not physical.
- **Convergence:** Results still depend on the substep and iteration count (see the cantilever benchmark). XPBD is softer when not fully converged, so **Balanced is noticeably more compliant than Accurate or Ultra**.

## 2. Inertia, damping and time realism — the biggest gap

| Mechanism | Code | Effect |
|---|---|---|
| Nodal mass × **120** (quasi-static) or × **30** ("True-Time") | [solver.rs:1076-1088](../src/sim/solver.rs#L1076-L1088) | Natural frequencies drop √120 ≈ 11× (√30 ≈ 5.5× in True-Time). "True-Time" is still not real time. |
| Minimum nodal mass `max(0.035·edge/3 cm, 0.005) kg`. It scales linearly with edge length, while real nodal mass scales with edge length squared. | [solver.rs:1078-1088](../src/sim/solver.rs#L1078-L1088) | For light fabrics and fine meshes the floor dominates. Silnylon on a 3 cm mesh is **about 970×** real mass; denim on a 1 cm mesh is about 330×. |
| `inv_mass_scale = fine_inertia_restore / max(P_max/20 kPa, 1)` | [solver.rs:2216-2230](../src/sim/solver.rs#L2216-L2230) | Mass grows with chamber pressure (3× at 60 kPa, so silnylon reaches about 2900×). On fine meshes with many substeps, `fine_inertia_restore` lightens it again by up to 2.5×. |
| Per-frame velocity damping 0.85 (or 0.985), plus an edge damper (`β ≈ 0.16` spread over about 6 calls per frame) | [solver.rs:2313-2322](../src/sim/solver.rs#L2313-L2322), [3071-3111](../src/sim/solver.rs#L3071-L3111) | Quasi-static mode keeps 0.85⁶⁰ ≈ 6·10⁻⁵ of its velocity per second, which is overdamped. The edge damper damps relative velocity along each edge regardless of stiffness, so it is not true stiffness-proportional Rayleigh damping. |
| Speed clamp `max(40·edge, 2.5 m/s)` and per-substep displacement clamp | [solver.rs:2239](../src/sim/solver.rs#L2239), [2268](../src/sim/solver.rs#L2268) | Limits snap-through, falling and fast inflation. |
| Gravity force = `true_mass·g`, but inertia uses the scaled mass | [solver.rs:2556-2561](../src/sim/solver.rs#L2556-L2561) | Fabric accelerates at **g/120** (g/30 in True-Time), and below **g/1000** where the mass floor dominates. Static sag is still correct. When payloads are mounted on a pressurized project, fabric gravity also fades in with the payload ramp. |
| Payload weights add real mass | [solver.rs:1335-1354](../src/sim/solver.rs#L1335-L1354) | The added mass is still multiplied by `inv_mass_scale`, so payload inertia is only right below 20 kPa. At 60 kPa it is 3× too heavy, and on fine meshes it can be up to 2.5× too light. |
| Compressed air in the chambers | — | Air weight and buoyancy are ignored under gravity. This is not negligible for large chambers made of light fabric. |
| Press plate has a fixed 1.5 kg effective mass | [solver.rs:2323](../src/sim/solver.rs#L2323) | Plate dynamics are not physical. Static force is checked to ±0.1 N. |

**Consequence:** Oscillation, overshoot, impact, swing and speed of motion cannot be trusted. Inflation *timing* is only plausible when valve or hose flow limits it (seconds) rather than structural dynamics. In that case the gas model uses real `dt`.

Doc drift: the comment in `step()` says "15× effective mass = 8× lighter", but the code uses 30× ([solver.rs:1959-1961](../src/sim/solver.rs#L1959-L1961)).

## 3. Fabric membrane model

**What's modeled** ([solver.rs:3175-3388](../src/sim/solver.rs#L3175-L3388)):

- Separate warp and weft stretch constraints, `C = |∂x/∂u| − 1`, with compliance based on per-area stiffness `E_2D` (N/m).
- Compression stiffness is 1.5% of tension. This is a reasonable tension-field stand-in for wrinkling.
- Trellis shear `C = w_u·w_v` with `G_bias`, plus a stiff lock (`0.65·E_warp`) past the shear-lock angle. This is qualitatively right for woven cloth.
- Per-piece grain angle, with the flat 2D pattern as the rest state. This is the right choice for sewn developable panels.

**Gaps:**

| Missing effect | Why it matters |
|---|---|
| Nonlinear J-curve from crimp interchange | Real woven fabric is soft at low strain and stiff later. Linear `E` overestimates low-pressure stiffness and underestimates high-load stiffness. |
| Biaxial (warp/weft) coupling, Poisson | Inflated fabric is biaxially loaded, and crimp interchange strongly changes the hoop/axial split. The model has none. |
| Viscoelasticity, creep, hysteresis, plastic set | Sustained pressure grows the inflatable over time, and repeated cycles drift. Neither is modeled. |
| Coating / laminate layer | TPU or PU coatings add shear and bending stiffness and make the fabric airtight. They appear only through the preset numbers. |
| Stiffness floor `E ≥ 15 kN/m` | [solver.rs:2302](../src/sim/solver.rs#L2302) silently clamps very stretchy fabrics. Knits and elastane are outside the model. |
| One material per project | There is no per-piece material, so a strain-limiting layer or a mixed-fabric actuator can't be modeled. |

**Bug in the isotropic (non-orthotropic) mode:** `new()` sets edge stiffness to `1.15·E` ([solver.rs:1091-1092](../src/sim/solver.rs#L1091-L1092)), while `update_live_parameters()` sets it to `E·clamp(0.85·avg_edge/rest_len)` ([solver.rs:1516-1520](../src/sim/solver.rs#L1516-L1520)). Any live edit therefore changes stiffness (about −26% for a typical edge).

**Preset sanity:** Membrane stiffnesses of 42–160 N/mm and break strengths of 75–190 N/cm are plausible orders of magnitude for those fabrics ([types.rs:88-176](../src/model/types.rs#L88-L176)). Because the model is linear, strain at break comes out at 7–18%. That is lower than the 15–35% typical of measured strip tests.

## 4. Bending

Bending uses an XPBD signed-dihedral discrete-shell constraint with geometric weight `3l²/(A₁+A₂)` ([solver.rs:2977-3069](../src/sim/solver.rs#L2977-L3069), [mesher.rs:2319](../src/sim/mesher.rs#L2319)). The method is sound. The parameters are not:

- `B = E_2D·t²/11 × 0.20 × bending_factor` ([solver.rs:2304](../src/sim/solver.rs#L2304)) applies a continuum plate formula to fabric. Fabric bending comes from yarn mobility, not the continuum, so the factor is hand-tuned. Rough comparison with typical KES-F ranges:

  | Preset | Sim B (N·m) | Typical measured B (N·m, approx.) |
  |---|---|---|
  | Denim 405 gsm | ~6.4·10⁻⁴ | ~3·10⁻⁵ – 1·10⁻⁴ (**6–20× too stiff**) |
  | TPU-coated 210D | ~8·10⁻⁵ | ~1–3·10⁻⁵ (3–8× too stiff) |
  | Cotton duck | ~2.9·10⁻⁴ | ~1–3·10⁻⁴ (plausible) |
  | Ripstop 70D | ~2.6·10⁻⁶ | ~1–5·10⁻⁶ (plausible) |
  | Silnylon 30D | ~2.2·10⁻⁷ | ~5·10⁻⁷ – 1·10⁻⁶ (slightly soft) |

- Bending is isotropic. Real fabric bends differently along warp, weft and bias.
- Each hinge correction is clamped to ±0.6 rad ([solver.rs:3018](../src/sim/solver.rs#L3018)), and the constraint runs only about 6 times per frame. Sharp creases get softened.
- `bend_boost` raises bending stiffness up to **4× during the first 24 frames** and up to **8× during backtrack retries** ([solver.rs:1974-1983](../src/sim/solver.rs#L1974-L1983), [2046-2081](../src/sim/solver.rs#L2046-L2081)). The final state can depend on load history.

For pressurized structures, membrane tension dominates bending, so the bending errors mostly affect wrinkle and crease patterns and the response of **unpressurized or low-pressure** parts.

## 5. Seams

- A seam is a zero-length XPBD point weld with a fixed `k = 1.2·10⁶ N/m` **per stitch vertex**, not per unit length ([solver.rs:2295](../src/sim/solver.rs#L2295)). Effective seam stiffness therefore scales with mesh density.
- `max_gap` clamps the constraint error to help seams zip closed at startup ([solver.rs:2250-2267](../src/sim/solver.rs#L2250-L2267)).
- Pressure is computed on welded mean positions, which prevents phantom thrust through slits. This is a good choice.
- **No bending stiffness across seams.** Bending hinges are built only from triangles that share vertex indices ([mesher.rs:2288-2330](../src/sim/mesher.rs#L2288-L2330)). Sewn pieces have separate vertices joined by stitches, so every seam is a free hinge. Real seams have 2–4 layers and are *stiffer* in bending than the base cloth. At low pressure, during deflation or under buckling, the model creases preferentially along seams.
- **Seams joining 3+ pieces stitch every pair together** ([mesher.rs:2399-2420](../src/sim/mesher.rs#L2399-L2420)). A T-junction gets 3 stitches per point, so stiffness grows as k(k−1)/2 and the load split between stitches is indeterminate. Per-stitch tension readouts at baffle junctions are therefore unreliable, and the analysis doc estimates under-reporting of up to about 2×. The 3D seam heatmap draws only the first pair.
- **Not modeled:** seam allowance bulk, mass and stiffening, stitch slippage, seam puckering, needle-hole or seam leakage, and lap versus French versus welded seam types.
- *Reported by the analysis doc, not checked by me:* duplicate stitches at corners and closed loops, and seam segment-count mismatches between seams that share a side, which can leave part of the side unsewn.

## 6. Pneumatics

**Two very different modes:**

1. **Regulated (the default, `sealed = false`).** Pressure is a setpoint that converges 16% per frame ([solver.rs:2192](../src/sim/solver.rs#L2192)). This is an ideal regulator with infinite flow and no flow physics.
2. **Sealed or valve-driven.** Air mass is tracked per chamber and updated every substep ([pneumatics.rs:177-269](../src/sim/pneumatics.rs#L177-L269)).

**Accurate in sealed/valve mode:**

- Ideal gas `PV = mRT`, with mass conserved (0.16% PV error in the test).
- ISO 6358 / Saint-Venant orifice flow with choking at 0.528 and `Cd = 0.65`.
- Hose friction in series with the valve: laminar 64/Re, Blasius turbulent, a blended transition, minor loss K = 1.5, solved by bisection.
- Follower pressure loads on the deformed geometry, and net differential pressure on shared divider walls.

**Simplified or heuristic:**

| Item | Code | Issue |
|---|---|---|
| Hose friction | [pneumatics.rs:110-133](../src/sim/pneumatics.rs#L110-L133) | Incompressible Darcy–Weisbach at mean density. Long or thin hoses with large pressure drop need Fanno flow. |
| Orifice temperature | [pneumatics.rs:93-106](../src/sim/pneumatics.rs#L93-L106) | Always uses ambient `RT`, even when venting hot or cold chamber gas. |
| Filling temperature | [pneumatics.rs:250](../src/sim/pneumatics.rs#L250) | Incoming air is fixed at 1.04·T_amb. Adiabatic filling from a reservoir heats toward γ·T₀ (≈410 K) before wall cooling. |
| Venting temperature | [pneumatics.rs:253](../src/sim/pneumatics.rs#L253) | `T *= (m/m₀)^0.12` is an invented constant. The isentropic exponent would be γ−1 = 0.4. |
| Wall heat transfer | [pneumatics.rs:14](../src/sim/pneumatics.rs#L14) | One fixed τ = 0.35 s for every chamber size. Real τ grows with volume/area, often to seconds for liter-scale chambers. |
| Temperature clamp | [pneumatics.rs:81](../src/sim/pneumatics.rs#L81) | T is clamped to [0.65, 1.75]·T_amb. |
| No vacuum | [pneumatics.rs:82](../src/sim/pneumatics.rs#L82) | Gauge pressure is clamped at ≥ 0, so vacuum or negative-pressure actuators cannot be simulated. |
| Reservoir | — | Infinite, constant pressure. No compressor capacity, regulator droop or tank depletion. |
| Valve | — | Opens and closes instantly. Solenoids typically take 5–30 ms, and there is no proportional valve or hose dead volume. |
| Leakage | — | Fabric, seams and fittings are perfectly airtight. |
| Pressure cap | [solver.rs:2374](../src/sim/solver.rs#L2374) | Sealed pressure is clamped to `max(reservoir, 350 kPa)`. |
| Vent flow order | [pneumatics.rs:218-224](../src/sim/pneumatics.rs#L218-L224) | Venting reuses the inflate path (orifice, then hose) instead of chamber → hose → valve → atmosphere. This shifts where choking starts on long, thin hoses. |
| Minimum air mass | [pneumatics.rs:242](../src/sim/pneumatics.rs#L242) | A closed chamber never drops below 5% of atmospheric air mass. This creates mass only in extreme expansion. |
| Chamber ID limit | [solver.rs:2342-2347](../src/sim/solver.rs#L2342-L2347) | Pressures are stored in a 32-entry table, so chambers with ID ≥ 32 silently get zero pressure. |

## 7. Contact, friction, boundaries

- **Self-contact:** Vertex–triangle and edge–edge proximity with cubic CCD and a spatial hash. This is a robust approach. Contact thickness is `0.15·edge`, capped at 3.5 mm ([solver.rs:2237](../src/sim/solver.rs#L2237)). It comes from the mesh size, not the fabric thickness, so stacked layers sit at gaps that change with resolution.
- **Fabric friction:** Coulomb, with per-material μ (0.18–0.45). Plausible.
- **Floor:** Not Coulomb. The tangential scale of 0.85 is applied inside the iteration loop, on every substep where a vertex penetrates ([solver.rs:2689-2700](../src/sim/solver.rs#L2689-L2700)). A sliding vertex keeps at most 0.85³⁶ ≈ 0.3% of its motion per frame at Balanced, so the floor is **close to sticky**, and the result depends on the quality preset.
- **Press plate:** An infinite rigid plane that cannot tilt and has no friction. A hard-coded stop keeps it 1.5 cm above the floor, which prevents full compression of thin pouches.
- **`stabilize_base`** (on by default): Pulls anchor vertices 75–95% back to their start position each iteration. This is a soft kinematic clamp, not a fixed boundary with measured reactions.
- **Aerodynamic drag:** Quadratic, Cd = 1.28 on every triangle, including internal walls surrounded by air on both sides. It looks minor only because inertia is inflated. For a real 46–70 gsm inflatable, drag and the added mass of the surrounding air are significant.
- **Press-plate contact area:** 124.5 cm² against the theoretical F/P = 80 cm² (60 kPa: 70 vs 33 cm²). The vertex-area count overestimates the contact patch, so treat this readout as an upper bound.

## 8. Failure and safety factors

- Safety factor = break strength / peak principal tension, with tension taken from the XPBD multipliers via Mohr's circle ([solver.rs:4188-4200](../src/sim/solver.rs#L4188-L4200), [4296-4320](../src/sim/solver.rs#L4296-L4320)). Averaged tension is accurate.
- **Peak tension depends on the mesh.** In `tube.json`, max cloth tension is 17.3 → 17.2 → 22.0 N/cm and max strain 5.7 → 6.2 → 8.5% as the mesh goes from 2.5 → 1.5 → 1.0 cm. Median tension stays stable at 13.4–13.9 N/cm.
- The 50 cm lifting-arm test (`verify_lifting_arm_high_res_and_true_time_mass_scaling`, GPU, 1 cm mesh) is **flaky**. Across three runs it failed with SF 0.91, passed, then failed with SF 0.62. The CPU solver on the same scenario gives SF 1.14, limited by the seams. So the failure is mainly GPU nondeterminism (§9), not the design. The CPU margin is still thin.
- The failure criterion is isotropic. A single cloth strength is compared with the peak principal tension in any direction, and seam strength is compared with the 3D stitch force, so peel and shear are treated the same.
- **No failure progression:** nothing tears, seams don't rip, and nothing leaks. There is also no fatigue or cyclic-load model.
- Tension readouts are smoothed with an EMA (0.75/0.25) across frames, which hides short peaks. They are not checkpointed, so failed backtrack attempts still feed into the average.

## 9. GPU solver

The app picks the GPU solver whenever a hardware GPU is present ([app.rs:222](../src/ui/app.rs#L222)), so **most interactive results come from it**, not from the CPU solver the benchmarks above test. The shader comment claims parity with the CPU solver. It does not have it.

**Measured** (lifting arm 50 cm model A, Balanced 36×2, 120 frames, my temporary probe test):

| Mesh | Solver | Volume | Cloth SF | Seam SF | Max cloth tension | Max seam tension |
|---|---|---|---|---|---|---|
| 2 cm | CPU | 7.85 L | 1.69 | 1.48 | 112.4 N/cm | 81.0 N/cm |
| 2 cm | GPU | 7.83 L | 2.29 | 1.60 | 83.0 N/cm | 74.9 N/cm |
| 1 cm | CPU | 8.26 L | 1.84 | 1.14 | 103.3 N/cm | 104.8 N/cm |
| 1 cm | GPU | 8.11 L | 1.71 | 1.61 | 111.1 N/cm | 74.4 N/cm |

Volumes agree within 2%, but peak tensions differ by up to 35% and seam SF by up to 41%. Separately, the same GPU test gave overall SF 0.91, then a pass, then 0.62 across three runs (§8).

**Checked in the code:**

| Issue | Code | Effect |
|---|---|---|
| Async readback harvest order | [gpu_solver.rs:4147-4149](../src/sim/gpu_solver.rs#L4147-L4149), [4196-4244](../src/sim/gpu_solver.rs#L4196-L4244) | When both readback slots finish in the same poll, the newer frame is harvested first and then overwritten by the older one. Chamber gas state (mass, temperature, last volume) is uploaded back to the GPU each frame, so sealed-chamber state can roll back. This depends on timing, which fits the flaky results. |
| Extra seam projection on contact substeps | [gpu_solver.rs:3751-3778](../src/sim/gpu_solver.rs#L3751-L3778) | Contact, floor and base passes use indirect dispatch, which does nothing when there are no contacts. The seam pass uses a direct dispatch, so it always runs. That adds a seam projection the CPU doesn't have and changes seam tension. |
| Valve flow solved once per frame | [gpu_solver.rs:3378-3405](../src/sim/gpu_solver.rs#L3378-L3405) | The CPU computes valve and hose flow at a fixed frame-start volume and passes a constant mass change per substep to the GPU. The CPU solver instead updates flow every substep at the live volume. |
| Vent dump fallback | [gpu_shaders.wgsl:2741-2753](../src/sim/gpu_shaders.wgsl#L2741-L2753) | While venting, if the frame-level flow is about zero, the shader removes 25% of the excess air every substep (almost all of it within one frame), bypassing the orifice and hose model. It also takes extra mass out when the volume shrinks. |
| Inflate pressure cap | [gpu_solver.rs:3394](../src/sim/gpu_solver.rs#L3394) | During inflation, pressure is capped at the reservoir pressure. On the CPU the cap is `max(reservoir, 350 kPa)`, so crushing a chamber while inflating behaves differently. |

**Reported by the analysis doc, not checked by me:**

- Isotropic mode reports zero cloth tension (SF 99.9) on GPU.
- Contact damping and friction are weaker under weighted-Jacobi averaging.
- NaN detection is defeated by clamping.
- There is no "keep the best attempt" fallback when backtracking.
- Fixed-point `atomic<i32>` overflow limits on volume (about 2.1 m³) and plate sums.
- Contacts are silently dropped when buffers are full.
- `overlap_liters` is always 0.

## 10. Stability tricks that change the physics

| Trick | Code | Physical side-effect |
|---|---|---|
| Startup envelope (24 frames) | [solver.rs:1974-1983](../src/sim/solver.rs#L1974-L1983) | Extra damping and up to 4× bending |
| Pressure ramp (20 frames) and seam-zip delay | [solver.rs:2186-2196](../src/sim/solver.rs#L2186-L2196) | Early-time behavior is not physical |
| Payload load ramp | [solver.rs:2279-2293](../src/sim/solver.rs#L2279-L2293) | Weights fade in |
| Crumple / intersection backtracking | [solver.rs:2000-2129](../src/sim/solver.rs#L2000-L2129) | Retries use 20–65% pressure ramp, damping down to 0.35, bending up to 8×. If every retry fails, the "least bad" state is kept. |
| Recovery cooldown (6 frames) | [solver.rs:1986-1993](../src/sim/solver.rs#L1986-L1993) | Extra damping and bending after each backtrack |

These are reasonable for an interactive CAD tool. The problem is that they are invisible to users. Beyond `backtrack_count`, the UI does not mark which results came from modified physics.

## 11. Validation evidence

Results from my run of the main benchmarks (CPU, release):

| Benchmark | Sim | Reference | Error | Verdict |
|---|---|---|---|---|
| Barlow hoop tension (cylinder, `verify_pressurized_cylinder_barlow_hoop_axial_and_seams`) | 31.43 N/cm | 30.97 N/cm | +1.5% | 🟢 |
| Barlow hoop strain | 3.24% | 3.10% | +4.5% | 🟢 |
| Axial continuum strain | 1.73% | 1.55% | +12% | 🟡 |
| Axial end-to-end elongation | 2.66% | 1.55% | +72% (end-cap effects) | 🟠 |
| Uniaxial Hooke 0° / 90° / 45° (`verify_uniaxial_orthotropic_hookes_law_exact`) | 0.515 / 0.676 / 1.095% | 0.500 / 0.667 / 1.125% | ≤3% | 🟢 |
| Sealed PV conservation (`verify_sealed_ideal_gas_law_and_solenoid_valves_cpu`) | 0.16% error | 0 | — | 🟢 |
| Press-plate force balance (`verify_press_plate_hydrostatic_equilibrium`) | 50.0 / 200.0 N | 50 / 200 N | <0.1% | 🟢 |
| Niiyama pouch contraction (`verify_pouch_motor_niiyama_geometry`) | 34.7% | 36.3% (2D limit) | −4% | 🟢 |
| Cantilever tip deflection, Balanced 36×2 (default) | 0.88 cm | 0.495 cm (Fichter) | **+79%** | 🟠 |
| Cantilever tip deflection, Accurate 48×3 | 0.63 cm | 0.495 cm | +27% | 🟡 |
| Tube peak tension, 2.5 → 1.0 cm mesh (`verify_tube_json_resolution_independent_safety_factors`) | 17.3 → 22.0 N/cm | — | +27% drift | 🟠 |
| Lifting arm 50 cm, 1 cm mesh (GPU, `verify_lifting_arm_high_res_and_true_time_mass_scaling`) | SF 0.91 / pass / 0.62 over 3 runs | test expects > 1.0 | **flaky** | 🔴 |
| Same scenario on CPU (temporary probe test) | SF 1.14 (seam) | > 1.0 | passes, thin margin | 🟡 |

**Caveat:** Every benchmark is *verification* against analytic theory that uses the simulator's own material inputs. None is *validation* against physical measurements. No test checks whether the presets match real fabrics, or compares bending angle, blocked force or inflation time with a built actuator.

## 12. What to trust

| Use case | Trust level |
|---|---|
| Checking that a pattern sews into the intended inflated shape | ✅ High |
| Relative comparisons between designs (A vs B) at the same mesh and quality | ✅ High |
| Membrane and seam tension under steady pressure (mean values) | ✅ High |
| Pressure–volume behavior of sealed chambers | ✅ High |
| Bend angle of pressurized actuators | ⚠️ Medium. Compare at Accurate/Ultra quality and check mesh convergence. |
| Valve and hose inflation time | ⚠️ Medium. Order of magnitude only. |
| Load capacity and deflection under payloads | ⚠️ Low–medium. Up to 1.8× too soft at the default quality. |
| Burst / safety factor near 1 | ❌ Low. Depends on the mesh and the material model; seam tension at 3+ piece junctions is unreliable. |
| Any peak tension or SF from the GPU backend | ❌ Low. Cross-check on CPU until §9 is fixed. |
| Seam-line creasing at low pressure or when deflated | ❌ Low. Seams act as free hinges. |
| Dynamic motion: speed, oscillation, impact, falling | ❌ Not physical |
| Vacuum actuators, stretchy knits, creep, cyclic fatigue | ❌ Not supported |

## 13. Recommendations (priority order)

**Correctness bugs first** (cheap, and they affect results the user sees today):

1. **GPU parity:** harvest readback slots oldest-first, or tag each slot with its frame ID. Skip the seam pass inside the contact block when there are no contacts (indirect dispatch). Solve valve flow per substep and remove the 25% vent dump. Use the same inflate pressure cap as the CPU. Then add a CPU-vs-GPU parity test on peak tension and SF, not just volume.
2. **Seams:** add bending hinges across welded seam edges (1–4× cloth rigidity). Replace all-pairs stitching at 3+ piece seams with a hub or non-redundant topology, and report the resultant seam force per member.
3. **Small fixes:** make the isotropic edge stiffness the same in `new()` and `update_live_parameters()`; remove the 32-chamber limit; checkpoint the tension EMAs on backtrack.

**Physics and validation:**

4. **Add a "Validation" quality preset** that turns off startup boosts, backtracking and clamps. Run to a residual-based convergence check, not a fixed iteration count, and flag results produced while stabilization was active.
5. **Fix the meaning of True-Time:** use real nodal mass (no multiplier, no linear mass floor), drop `inv_mass_scale` (which also distorts payload inertia) and frame damping, and pay for it with more substeps or GPU. Otherwise rename the mode ("Faster dynamics") and fix its tooltip.
6. **Nonlinear biaxial fabric law:** piecewise or exponential J-curve per yarn direction plus warp–weft coupling, fit to strip and biaxial test data. Add per-direction bending, per-piece materials, and direction-dependent strengths.
7. **Calibrate presets against measured data** (ISO 13934-1 strip, KES-F bending, biaxial inflation). Add physical validation cases (bend angle vs pressure, blocked force) using the existing sample actuators.
8. **Mesh-independent failure metric:** report SF from area-averaged tension over a characteristic length (for example 1 cm) and show the mesh-convergence spread.
9. **Seam stiffness per unit length** (`k ∝ stitch spacing`), with optional seam compliance or slip and leakage rates.
10. **Thermodynamics:** use the proper energy balance for filling (`h_in = c_p·T_res`) and isentropic venting, set τ from chamber V/A, use upstream temperature in the orifice equation, order vent flow as hose → valve, and allow negative gauge pressure.
11. **Pneumatic system:** finite reservoir or compressor curve, valve response time, and a regulator model. Make regulated mode flow-limited too (optional).
12. **Contact and boundaries:** contact thickness from `material.thickness_mm` instead of edge length, and Coulomb friction on the floor and plate applied once per substep, not per iteration. Add air weight and buoyancy under gravity.
13. Fix the stale "15×" comment in `step()`. Once item 1 is done, re-run `verify_lifting_arm_high_res_and_true_time_mass_scaling` to separate real design margin from GPU noise.
