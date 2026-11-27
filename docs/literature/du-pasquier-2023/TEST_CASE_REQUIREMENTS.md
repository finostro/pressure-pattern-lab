# du Pasquier et al. 2023 — Data Needed to Build InflataCAD Validation Cases

**Date:** 2026-11-27
**Purpose:** Item N3 of [`../../LITERATURE_BASED_ANALISYS.md`](../../LITERATURE_BASED_ANALISYS.md): reproduce published inflated-beam bending actuators as InflataCAD sample projects and benchmarks.

**Sources (both read in full from arXiv):**

| Tag | Reference |
|---|---|
| **[dP]** | C. du Pasquier, S. Jeong, A. M. Okamura, "Finite Element Modeling of Pneumatic Bending Actuators for Inflated-Beam Robots," *IEEE RA-L* 8(11), pp. 7416–7423, 2023. DOI 10.1109/LRA.2023.3320010. arXiv:2306.04048v2. |
| **[K]** | A. M. Kübler, C. du Pasquier, A. Low, et al., "A Comparison of Pneumatic Actuators for Soft Growing Vine Robots," *Soft Robotics*, 2023/24. DOI 10.1089/soro.2023.0169. arXiv:2305.00967v3. Same lab and prototypes; [dP] thanks Kübler for the sPAM/PM, cPAM and fPAM measurements, so [dP]'s experimental data very likely comes from [K]. |

[dP] says its FE models are "available at http://www.vinerobots.org". The site's publications page links only the DOI and a general "View All Papers" Google Drive folder ([link](https://drive.google.com/drive/folders/1pZi6Rfqg3074jagXz4jurA__hFaS5NP4?usp=sharing), not opened). **No Abaqus `.cae`/`.inp`, CAD, or data file was found.**

Legend: ✅ stated in a source · 🔶 inferred (reasoning given) · ❌ not stated, must be obtained

---

## 1. What a test case needs, and what we have

### 1.1 Common inflated beam (IBR / "vine body")

| Item | Value | Status | Notes |
|---|---|---|---|
| Diameter | 80 mm | ✅ [dP] Table II, [K] §3 | |
| Length | 360 mm in [dP]; 420 mm body with 360 mm actuated line in [K] | ⚠️ conflict | 🔶 [dP] probably models only the actuated 360 mm. Confirm. |
| Material | 70D ripstop nylon, one-sided TPU coating (Quest Outfitters) | ✅ | |
| Pressure | 2 kPa, held constant ([dP] FE and protocol); 1.75 kPa ([K]) | ⚠️ conflict | Run both. |
| Base boundary | "Pinned" lines (red in [dP] Fig. 2); encastre gave the same result | ✅ / ❌ | Which end and which edges is shown only in the figure image. 🔶 Base ring at x = 0, tip free. |
| Tip closure | — | ❌ | Fixed-length test vine. Tip is probably tied or capped; affects the end-cap axial load. |
| Orientation / gravity | Horizontal; gravity negligible ([K] Fig. 6, [dP] §III-D) | ✅ | Run with gravity off. |
| Seam of the body tube | — | ❌ | Longitudinal weld location relative to the actuator line is unknown. |

### 1.2 Actuators ([dP] Table II; all W = 60 mm, all on one line along the beam)

| | sPAM / PM | cPAM | ePAM | fPAM |
|---|---|---|---|---|
| Mechanism | External pouch chain, 2-layer welds | Integrated; body is the bottom layer; side folds; 2- and 4-layer welds | Two cylindrical bodies welded in a pattern | Single tube of 45°-bias silicone nylon, glued |
| Width `W` | 60 mm ✅ | 60 mm ✅ | 60 mm ✅ | 60 mm flat, so D = 2W/π = 38.2 mm ✅ [K] Eq. 3 |
| Pouch length `L0` | 60 mm ✅ | 60 mm ✅ | 60 mm ✅ | 300 mm (single tube) ✅ |
| Pouch count | 🔶 6 (= 360/60; [dP] places 6 markers "at the middle of each actuator pouch") | 🔶 6 | 🔶 6 | 1 |
| Fold length `f` | — | 24 mm ✅ ([dP] Table II; [K] rule f = 8 mm per 20 mm L0, f ≤ W/2) | — | — |
| Pouch pitch / gap | ❌ | ❌ | ❌ | — |
| Weld line widths | ❌ | ❌ | ❌ | — |
| Air channel between pouches | ❌ | ❌ | ❌ | — |
| Attachment | 3M transfer tape "at the center of the pouch motor" ✅; tape width ❌ | Welded to body ✅ | Welded ✅ | Silpoxy glue line ✅; width ❌; modeled as composite surface |
| Material | 70D TPU nylon | 70D TPU nylon | 70D TPU nylon | 30D silicone ripstop (Rockywoods) |
| Pre-stretch | — | — | — | ε_ps ≈ 0.20 when glued ([K] fit: 0.203 / 0.198 / 0.207 for W = 20 / 40 / 60). Whether [dP]'s FE includes it is ❌. |
| Flat pattern | ❌ | ❌ | ❌ | 🔶 rectangle 2W × 300 mm, or two 60 mm layers |

**Biggest gap:** the flat 2D cut patterns. Pitch, weld widths, channel geometry, cPAM fold layout, and ePAM weld pattern exist only in [dP] Fig. 2 and [K] Fig. 3 (images), in the earlier fabrication papers ([K] refs 12, 16, 19; [dP] refs 12, 13, 15, 17), or with the authors.

### 1.3 Materials ([dP] Table I, ASTM D882, Instron 5565, 20 × 350 mm strips, 250 mm gauge, 5 specimens per direction)

| | TPU-coated 70D nylon | Silicone-coated 30D nylon |
|---|---|---|
| Model thickness | 200 µm ✅ | 50 µm ✅ |
| E0 / E45 / E90 | 215 / – / 201 MPa ✅ | 96.5 / 4.05 / 120 MPa ✅ |
| **InflataCAD `tensile_stiffness_n_per_mm`** (E0·t) | **43.0** | **4.83** |
| `weft_stiffness_ratio` (E90/E0) | 0.935 | 1.24 |
| `bias_shear_ratio` (G12/E0) | ❌ (no E45). Assume preset default and sweep. | 🔶 0.0107: from 1/E45 = ¼(1/E0 + 1/E90 + 1/G − 2ν/E0) with ν = 0, G ≈ 1.03 MPa |
| Constitutive model used in FE | Neo-Hookean, C10 = 50.3 (MPa implied), D10 = 0, fitted to 0° and 90° data | Abaqus `*FABRIC` with measured warp/fill curves; shear curve from the 45° bias-extension test via [dP] Eqs. 2–3; valid to about 24% strain |
| Areal density | ❌ | ❌ |
| Poisson ratio | ❌ | ❌ |
| Break / weld strength | ❌ | ❌ |
| Raw stress–strain curves | Figure only ([dP] Fig. 1 shows the 45° curve of the silicone fabric) | Figure only |

Notes:
- Neo-Hookean C10 = 50.3 MPa gives E = 6·C10 ≈ 302 MPa, which does not match Table I (215 MPa). The FE used the hyperelastic fit. Test both stiffness values.
- [K] fits E·t = 3046 / 1421 / 1084 N/m for the fPAM (W = 20 / 40 / 60). [dP] Table I gives 4825 N/m. These are different identification methods, so expect a spread.
- Areal density only matters for gravity or dynamics, which are off here. Any preset gsm is acceptable for statics.

### 1.4 Loading and solution ([dP] §III-A)

- Beam pressure ramps 0 → 2 kPa over 0–0.1 s and is then held.
- Actuator pressure ramps 0 → p_max over 0.1–1.1 s (Abaqus smooth 5th-order step).
- Each p_max (10, 20, 30 kPa) is a separate run.
- Abaqus/Explicit, dynamic, with kinetic energy below 1% of total, i.e. quasi-static.
- Mesh: 4 mm on the beam, 1 mm on the actuators. Results are sensitive for cPAM/ePAM: about 20% across 0.5–4 mm. Finer meshes buckle more deeply.
- Contact: Abaqus General Contact with a 0.01 mm initial gap. **Friction coefficient ❌.**
- Welds and tape: Tie constraints.
- Element type, mass scaling, damping: ❌.
- InflataCAD mapping: use the Validation preset, sealed off, regulated pressures per chamber, `stabilize_base` off with the base ring pinned.

### 1.5 Measured outputs available as numbers

**[dP] Table III** (FE accuracy, and experimental maximum vertical displacement at 30 kPa):

| Actuator | FE acc. 10 kPa | 20 kPa | 30 kPa | **Exp. d_max @ 30 kPa** |
|---|---|---|---|---|
| sPAM/PM | 96.4% | 95.8% | 94.3% | **67.5 mm** |
| cPAM | 87.1% | 97.0% | 97.3% | **159.7 mm** |
| ePAM | 80.7% | 92.1% | 94.9% | **119.4 mm** |
| fPAM | 97.6% | 97.3% | 96.7% | **67.2 mm** |

- Text ratios: cPAM/ePAM = 1.34 and cPAM/(sPAM, fPAM) = 2.37. Both are consistent with the table.
- cPAM is very sensitive at low pressure: in the FE, going from 10 to 13 kPa raises d_max by about 30% ([dP] Fig. 5).
- **Accuracy metric:** a = 1 − mean((y_FEA − y_EXP)/y_FEA)². Because the error is squared, a = 94% still allows about 24% RMS relative error. Use the same metric so results compare like for like, but do not read 94% as "6% error".
- d_max is a "vertical displacement" along the beam centerline vs. length (Fig. 4, x-axis 0–350 mm). 🔶 It is taken at the free tip.

**[K] (W/L sweep, 1.75 kPa body):**
- Table 2 gives eversion pressures (not simulatable: InflataCAD has no eversion).
- Table 3 gives analytic-model errors.
- cPAM theoretical maximum is 2.6°/cm for an 80 mm body.
- The 4.8 m demonstrator with W60×L60 cPAMs reaches about 2.0°/cm.
- Infeasible or non-bending combinations: PM W20×L40/L60 "nb"; cPAM W20×L40/L60 and W40×L60 "nf".
- cPAM f values: 8 mm (L0 = 20), 16 mm (L0 = 40), 24 mm (L0 = 60).

**Figure-only data (❌ as numbers):**
- [dP] Fig. 4: displacement-vs-length curves, experiment and FE, 10/20/30 kPa, all 4 actuators.
- [K] Fig. 7: bend per length vs. pressure up to 40 kPa, rise time, and blocked lateral tip force, for every W/L.
- Both can be digitized (e.g. WebPlotDigitizer). Digitized values must be labeled as such in tests.

---

## 2. Analytic cross-check ([K] Eqs. 4–16)

[`kubler_analytic_model.py`](kubler_analytic_model.py) implements [K]'s equations for the cPAM and pouch-motor models with W = L0 = 60 mm and 6 pouches. The script's tip deflection is an extra assumption (constant-curvature arc over 360 mm), not part of [K].

| p (kPa) | cPAM °/cm | cPAM tip dy | PM °/cm | PM tip dy |
|---|---|---|---|---|
| 10 | 1.22 | 132 mm | 0.75 | 83 mm |
| 20 | 1.94 | 194 mm | 1.30 | 139 mm |
| 30 | 2.27 | 216 mm | 1.60 | 166 mm |

Computed with p_vine = 2 kPa. At 1.75 kPa the values are slightly higher.

Compared with the experiment at 30 kPa, the model **over-predicts**: 216 vs. 159.7 mm for the cPAM, and 166 vs. 67.5 mm for the PM. [K] itself reports e = 0.102 for cPAM W60×L60 and e = 0.355 for PM W60×L60, and says the ideal-pouch model "fails to predict the convergence for large pouch motors". **Use these numbers as upper bounds and trend checks, not as pass criteria.**

---

## 3. Proposed InflataCAD test cases

| ID | Case | Pass criterion (proposal) | Blockers |
|---|---|---|---|
| **DP-0** | Beam alone at 2 kPa | Straight; hoop tension p·r = 0.80 N/cm, axial 0.40 N/cm; strain ≈ 0.19% | None. Can be built now. |
| **DP-1** | cPAM W60×L60, f = 24, 6 cells, 10/20/30 kPa | Tip dy at 30 kPa within ±25% of 159.7 mm; monotonic in p; below the analytic 216 mm; ≤ 2.6°/cm | Flat pattern of the fold (§1.2); 4-layer welds map to 3-way seams (supported) |
| **DP-2** | sPAM/PM W60×L60, 6 pouches, taped at pouch centers | 67.5 mm ± 25% at 30 kPa | Pitch, channel and tape width. InflataCAD has **no area bond**; approximate with an internal-line seam between the pouch centerline and the body. |
| **DP-3** | ePAM W60×L60 | 119.4 mm ± 25%; ratio cPAM/ePAM ≈ 1.34 | Weld pattern essentially unknown (see Abrar et al., ICRA 2021) |
| **DP-4** | fPAM W60, 300 mm, 45° grain, glued line | 67.2 mm ± 25% | **InflataCAD limits** (below) |
| **DP-R** | Relative ranking at 30 kPa | cPAM > ePAM > sPAM ≈ fPAM | Needs DP-1…4 |

The ±25% tolerance is a proposal. It matches the about 24% RMS implied by [dP]'s own 94% accuracy and the mesh sensitivity it reports.

**InflataCAD limits these cases expose (add to the realism backlog):**
1. **Stiffness floor:** `e_warp_of` clamps to ≥ 15 N/mm (`src/sim/materials.rs`). The fPAM fabric is 4.83 N/mm, so it would be **3.1× too stiff**.
2. **Bias floor:** `bias_ratio()` clamps to ≥ 0.015 (`src/model/types.rs`). The fPAM needs about 0.011, so its shear would be about 40% too stiff. fPAM actuation is driven by bias shear.
3. **Large-strain nonlinear shear:** fPAM contraction is 20–30%. InflataCAD shear is linear plus a lock angle; `*FABRIC` uses the measured curve.
4. **Pre-stretched attachment:** InflataCAD has no pre-stretch option. 🔶 It might be emulated by sewing a shorter fPAM pattern edge to a longer body line, if seams allow unequal lengths. Unverified.
5. **Area bonds (tape/glue):** only line seams exist.
6. **Buckling-driven cases (cPAM, ePAM):** fine meshes are needed (1 mm actuator mesh in [dP]), and results depend on the mesh. This is exactly where InflataCAD's convergence and wrinkle limits apply (`LITERATURE_BASED_ANALISYS.md` §2.1, §2.5).

**Recommended order:**
1. DP-0
2. DP-1 (best documented; cPAM dimensions follow [K]'s fold rules)
3. DP-2
4. DP-4, after fixing limits 1–2
5. DP-3, last

---

## 4. What to request (authors or the vinerobots.org Drive folder)

1. The Abaqus `.cae`/`.inp` files [dP] says are open source. These would answer every ❌ in §1.
2. Flat cut patterns, or dimensioned [dP] Fig. 2 / [K] Fig. 3, with pouch pitch, weld widths, channel geometry, tape and glue widths, and the cPAM fold layout.
3. Raw stress–strain data for 0°/45°/90° (both fabrics), and areal densities.
4. Raw marker data behind [dP] Fig. 4 and [K] Fig. 7 (bending, rise time, blocked force).
5. Tip closure, body seam position, which ends are pinned, and whether the fPAM FE includes pre-stretch.
6. Contact friction coefficient and element type.
