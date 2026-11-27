# InflataCAD vs. the Cloth-Simulation Literature

**Date:** 2026-11-27
**Inputs:**
- [`literature/cloth-simulation-review.md`](literature/cloth-simulation-review.md), cited below as "the review", with its reference numbers [n]
- [`SIMULATION_REALISM_REPORT.md`](SIMULATION_REALISM_REPORT.md) (rev. 2), cited as "the realism report"
- [`REALISM_FIXES_HANDOFF.md`](REALISM_FIXES_HANDOFF.md)
- The current source

The review's citations were not independently checked. Statements about other tools come from the review.

---

## 0. Summary

**Where InflataCAD sits.** It is an **XPBD cloth simulator**, the same family as Houdini Vellum [15, 22]. On top of that it adds:

- an **airbag-style control-volume gas model** (pV = mRT per chamber, ISO 6358 valves, hose losses) [32, 33]
- **flat-panel rest states with sewn seams**, as in Skouras et al. [14]

No other tool in the review combines a 2D pattern CAD, a per-chamber gas and valve network, and interactive GPU simulation.

**Main weaknesses against the literature:**

1. **Solver class.** It uses XPBD, not an energy-minimizing implicit solver (Newton/IPC, VBD, Projective Dynamics). For stiff membranes with soft bending, XPBD converges slowly. This is the root cause of the realism report's softness findings:
   - the cantilever is 1.27–1.79× too soft
   - Balanced reaches 3.8% strain where about 1% is expected
2. **Contact has no guarantees.** It uses proximity constraints with CCD, with a thickness set by mesh size. The review rates this class as likely to "leak under pressure" for nested bladder/sleeve contact (§3). IPC, C-IPC and OGC are penetration-free by construction [10, 11].
3. **No external validation.** Every benchmark is checked against theory using the simulator's own inputs, and none against physical or Abaqus results. The review's validation ladder (§7.4) is only at rung 1.

**What the review confirms InflataCAD already does right:**

- follower pressure on the deformed surface
- a tension-field-like compression floor for wrinkles
- discrete-shell hinge bending
- stitch-constraint seams
- orthotropic membrane with grain angle
- (since Item 6) piecewise-linear anisotropic stretch and bending, the model class of Wang et al. [29]

**How the realism report holds up.** The review supports most of its findings. Three adjustments follow:

- Contact should be rated **lower** for bladder/sleeve use.
- The **integrator class** should be named as a root cause, not only the preset.
- The unexplained **rigid-body drift** in `tube.json` (handoff §1c #4) matches a known failure mode of pressurized bodies [55].

---

## 1. Model-by-model comparison

| Component | Literature state of the art | InflataCAD (current) | Gap | Verdict |
|---|---|---|---|---|
| **Time integration** | Implicit Euler as an incremental potential solved by Newton with line search (IPC) [10, 23]; VBD [16]; Projective Dynamics [19] | XPBD substeps with Gauss–Seidel/graph coloring [15]; fixed iteration count; residual only reported (Item 4) | No energy is minimized, so convergence depends on budget. Stiff membrane plus soft bending is the ill-conditioned case named in review §1.1 | 🟠 |
| **Membrane** | Orthotropic StVK/neo-Hookean, or fitted piecewise-linear anisotropic [29, 30]; strain-limit barrier (C-IPC) [10] | Warp/weft stretch plus trellis shear and shear lock; bilinear J-curve per yarn direction; per-piece materials (Item 6) | No warp–weft (Poisson/crimp-interchange) coupling; no hard strain limit; parameters not fitted to data | 🟡 → 🟢 once calibrated |
| **Wrinkling** | Tension field theory, i.e. zero compressive stiffness [14, 34]; or adaptive remeshing [39] | Compression stiffness is 1.5% of tension | Same idea as tension field theory. No remeshing, so wrinkle wavelength depends on the mesh | 🟢 |
| **Bending** | Discrete shells / quadratic or cubic hinge [37, 38] | Signed-dihedral hinge with weight `3l²/(A₁+A₂)`; directional `B_warp·du²+B_weft·dv²` (Item 6); cross-seam hinges (Item 2) | Same model class. Corrections clamped to ±0.6 rad and boosted by the startup ramp and backtracking (realism report §4, §10). B uses a plate formula, not measured data | 🟡 |
| **Seams** | FEM: tie constraints [25]. Garment simulators: stitch constraints, then merge or keep as stiff springs (review §4.3) | Zero-length XPBD welds; T-junctions use symmetric all-pairs with k/(n−1) | Per-stitch stiffness depends on the mesh (Item 9). No seam-allowance bulk, slip, or modeled leak path | 🟡 |
| **Pressure load** | Uniform follower pressure [20, 21]; −p·V or −nRT·ln V potential (review §4.1); volume target (Vellum) [22] | Follower force p·A·n on welded mean positions; volume from the divergence theorem | Matches option 1 of review §4.1. It is not written as a potential, which is fine for XPBD. Volumes agree with analytic values to about 2–3% | 🟢 |
| **Gas / control volume** | Airbag UP/CV: pV = mRT with inflow and vents [31–33]; Abaqus `*FLUID CAVITY` / `*FLUID FLUX` [46] | Sealed mode: per-chamber mass and temperature, ISO 6358 choked/subsonic flow, Darcy–Weisbach hose, per-substep update on CPU and GPU | Matches the airbag-code class, and is more detailed on valves and hoses than Vellum, SOFA or MuJoCo (none have a native gas law, per the review). Thermodynamic constants are ad hoc (Item 10) | 🟢/🟡 |
| **Bladder vs. sleeve** | Pressure applied to the sleeve when the bladder conforms; explicit bladder plus contact otherwise (review §4.2) | Chambers are fabric shells, which is the "pressure on sleeve" approach. A nested bladder needs pressurized multilayer contact | The explicit-bladder case is untested and falls in the contact class the review warns against | 🟠 for nested bladders |
| **Self-contact** | Bridson 2002: repulsion + CCD + impact zones [5]; untangling [27]; IPC/C-IPC barriers [10]; OGC [11] | Vertex–triangle and edge–edge proximity constraints, cubic CCD, spatial hash, intersection counting, then **global backtracking** with extra bending and damping | Closest to Bridson 2002 without impact zones. Backtracking is a coarse global fail-safe. Thickness is `0.15·edge` capped at 3.5 mm, not the fabric thickness (0.05–0.2 mm, review §3). No penetration-free guarantee | 🟠 |
| **Friction** | Lagged smoothed Coulomb (IPC); Signorini–Coulomb (DiffCloth) [36] | Cloth–cloth contact: Coulomb capped at μ·\|jₙ\|. Floor: 0.85 per iteration, which is close to sticky | Floor friction is not physical (Item 12) | 🟡 |
| **Dynamics** | Implicit Euler with real mass is unconditionally stable [16, 23] | Mass ×30–120 plus a mass floor; frame damping; speed and displacement clamps | XPBD needs these crutches; implicit potential solvers do not. Item 5 is skipped | 🔴 |
| **Failure** | Not covered by the review | SF from strength utilization with per-direction strengths (Item 6). Characteristic-length averaging is in progress (Item 8; `FailureAvgKernel`, R = 1.5 cm, being edited by another session, not verified here) | — | 🟡 |
| **GPU** | Newton/VBD + OGC: penetration-free at ~30 FPS [17, 54]; libuipc GPU IPC [13]; StiffGIPC [43] | wgpu port of the same XPBD; parity tests pass; **not deterministic** (handoff §1b) | Comparable speed class. Weaker guarantees and determinism | 🟡 |
| **Validation** | Ladder: sleeve radius vs. hoop result → joint angle vs. Abaqus and bench → blocked torque → full arm (review §7.4); du Pasquier et al. validated at 10/20/30 kPa [24] | Rung 1 is passed against theory (Barlow +1.5%, Niiyama −4%). No rung 2–4 data | Biggest credibility gap | 🔴 |

---

## 2. Findings the literature explains or sharpens

### 2.1 Under-convergence is a solver-class property, not only a preset
- **Observations:**
  - Balanced (36×2) is 2–3× too soft on fine meshes (handoff §1c #3).
  - The cantilever is +79% (Balanced) and +27% (Accurate) too soft.
  - Seam tension climbs with substeps×iterations when `stabilize_base` is on (handoff §1c #2).
- **Literature:**
  - XPBD with a fixed budget converges to a softer state [15].
  - Gauss–Seidel slows down on stiff-membrane cloth (review §1.1).
  - Newton/IPC and VBD minimize the variational energy, so the static answer does not depend on iteration count [16, 23].
- **Implication:** The quasi-static form-finding use case would benefit most from a **static energy-minimization path**: membrane + bending + −p·V or −nRT·ln V + seams, solved by Newton with line search. XPBD can stay as the interactive previewer. The Validation preset (Item 4) is a stopgap: at 96×6 it reaches a residual of 6·10⁻⁶ on `tube.json` at 2 cm, but not on fine meshes.

### 2.2 Rigid-body drift of unpinned pressurized bodies
- **Observation:** At 0.5 cm with ≥96 substeps, `tube.json` drifts as a rigid body, rotates, and settles at 6.4 L, below its unstretched 7.07 L. Root cause unknown (handoff §1c #4).
- **Literature:** SOFA and Vellum users report the same drift and rotation from asymmetric pressure forces [22, 55]. The advice is to pin the body or check that normals and orientation are consistent.
- **Concrete diagnostic:** For a closed surface, Σ p·Aᵢ·nᵢ = 0 and Σ rᵢ × p·Aᵢ·nᵢ = 0. Log the net pressure force and torque per chamber each substep. A nonzero sum points to one of:
  - flipped triangles
  - unwelded slits at seams
  - forces applied at welded mean positions but distributed unevenly between the two lips
- This diagnostic is cheap and should be done before the remaining items.

### 2.3 Contact is rated too high for the bladder/sleeve case
- The realism report rated contact "🟡 Fair — solid CCD".
- The review's requirements for nested pressurized contact (§3) are:
  1. a thickness offset equal to the real thickness
  2. robust self-contact in folds
  3. friction
- **InflataCAD misses (1).** Its thickness scales with the mesh, so stacked layers sit 1.5–3.5 mm apart instead of 0.05–0.2 mm.
- **(2) is only met heuristically**, through backtracking.
- For a bladder-in-sleeve design, the rating should be **🟠**. Item 12 (contact thickness from `thickness_mm`) moves up in priority for that use case.

### 2.4 Material model now matches the data-driven class, but has no data
- Item 6 brought InflataCAD up to Wang et al.'s model type [29]: piecewise-linear anisotropic stretch plus directional bending.
- The review's material-ID protocol (warp/weft/bias uniaxial plus cantilever bending, §2.6 and §7.5) maps one-to-one onto the new fields:
  - `warp_crimp_pct`, `weft_crimp_pct`, `toe_stiffness_ratio`
  - `weft_break_strength_n_per_cm`
  - `bending_factor`, `weft_bending_factor`
- This is Item 7, still blocked on lab data.
- **LDPE bladders** (review §7.5) yield at low strain. InflataCAD is elastic only, so it will under-predict permanent growth. Add this to the realism report's "not supported" list.

### 2.5 Wrinkles and mesh dependence
- The compression floor is the right coarse model [14, 34].
- The literature fix for wrinkle resolution is adaptive remeshing [39]. InflataCAD uses fixed meshes, so wrinkle and crease patterns, and the stress concentrations at them, stay mesh-dependent.
- Item 8 (averaged SF) is the correct mitigation for failure metrics, but it does not fix wrinkle geometry.

---

## 3. Tool positioning

| Tool (from the review) | Pattern → inflation workflow | Gas/valve network | Contact guarantee | Quantitative statics | Real dynamics | Interactive |
|---|---|---|---|---|---|---|
| **InflataCAD** | ✅ native (2D CAD, seams, grain) | ✅ per chamber, ISO 6358 + hose | ❌ proximity + CCD + backtrack | 🟢 membrane, 🟠 bending | ❌ | ✅ GPU |
| Abaqus / LS-DYNA | ❌ manual | ✅ fluid cavity / CV | ✅ general contact | ✅ reference | ✅ | ❌ |
| libuipc / ipctk | ❌ | ❌ write your own −pV | ✅ barrier | ✅ if you build it | ✅ | ⚠️ |
| Newton (VBD + OGC) | ❌ | ❌ write a kernel | ✅ OGC | 🟡 experimental | ✅ | ✅ |
| SOFA + SoftRobots | ❌ | ⚠️ pressure constraint, inverse control | 🟡 | 🟡 | 🟡 | ⚠️ |
| Houdini Vellum | ⚠️ | ⚠️ volume/pressure constraint | 🟡 | ❌ "not quantitative" | ❌ | ✅ |
| MuJoCo flex | ❌ | ❌ | 🟡 | ❌ | ✅ (rigid) | ✅ |

**Niche:** InflataCAD is a design-iteration tool, the "your tool" role in review §7. Its value is the integrated pattern, seam and gas workflow, which no listed open tool provides. It should not compete with Abaqus on validation-grade numbers or with Newton on dynamics. It should be **cross-checked** against them.

---

## 4. How our realism analysis compares to the review

| Review topic | Covered by the realism report? | Comment |
|---|---|---|
| Codimensional, nearly inextensible, ill-conditioned (§1.1) | Partly (§1, §11 convergence) | Named the symptom, not the solver-class cause → §2.1 above |
| Nested pressurized contact (§1.2) | Partly (§7) | Rated too high for bladder/sleeve → §2.3 |
| Follower pressure / volume coupling (§1.3) | ✅ (§6) | Consistent |
| Seams and flat panels (§1.4) | ✅ (§5), and fixed further in Item 2 | Consistent |
| Wrinkling / tension field (§1.5) | ✅ (§3) | Consistent; remeshing not mentioned → §2.5 |
| Material ID protocol (§2.6) | ✅ (Item 7) | Consistent; LDPE plasticity added → §2.4 |
| Validation ladder (§7.4) | ✅ (§11 caveat) | The review gives a concrete external source [24] → §5 |
| Drift of unpinned pressurized bodies (§5 notes) | ❌ | Explains handoff §1c #4 → §2.2 |
| Failure / safety factor, GPU parity, stabilization tricks, thermodynamics | ✅ in detail | **Not covered by the review.** The realism report is more code-specific here and stands on its own |

---

## 5. Recommendations (combined with realism report §13)

Status: Items 1–4, 6 and 13 are done; Item 5 is skipped; Item 7 is blocked on data; Items 8 and 9 appear to be in progress in another session.

| Priority | Action | Source | Effort |
|---|---|---|---|
| **N1** | Add a per-chamber net pressure **force/torque balance diagnostic**, then fix the drift and the sub-rest volume (handoff §1c #4) | §2.2, [55] | Small |
| **N2** | Replace the `stabilize_base` per-iteration snap with a hard pin or a fixed-compliance attachment (handoff §1c #2) | Realism finding | Small |
| **N3** | **External validation from published data:** reproduce the du Pasquier et al. bending actuators at 10/20/30 kPa [24] as sample projects and benchmarks. This partly unblocks Item 7 without in-house lab tests, once the paper's geometry and material data are confirmed | Review §6, §7.4 | Medium |
| **N4** | Move Item 12 (contact thickness from `thickness_mm`, Coulomb floor once per substep) ahead of Items 10–11 if bladder-in-sleeve designs are a target | §2.3 | Medium |
| **N5** | **Export to Abaqus `.inp`** (mesh, orthotropic shell, ties for seams, `*FLUID CAVITY`) for one-click cross-checks, as in the review's "pragmatic split" | Review §7 | Medium |
| **N6** | Add a **static Newton energy-minimization solve** for the Validation preset (same energies, plus −nRT·ln V for sealed chambers) | §2.1, [10, 16, 23] | Large |
| **N7** | Optional IPC-style barrier contact or strain limit. ipctk is C++/Python, so it would need FFI or a Rust port. Alternatively, an OGC-style offset with displacement bounds [11] fits the existing GPU XPBD pipeline better | §2.3 | Large |
| — | Items 7–12 otherwise unchanged. Add elasto-plastic or yield behavior for LDPE bladders to the scope of Item 6 or 7 | §2.4 | — |
