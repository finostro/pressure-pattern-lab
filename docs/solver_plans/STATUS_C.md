# STATUS — Plan C (Newton-IPC)

## Done
- M0: `newton_ipc/{ad,dense,elements,contact,linsolve,model}.rs`. DOF map merges weld groups and fixes base nodes. Membrane (orthotropic J-curve, compression floor, shear plus lock), iso edges, hinge (2nd-order AD), pressure (per-chamber tet volume), sealed gas (`−nRT ln V + P_atm V`, Woodbury), gravity/weights, floor/plate barriers, IPC PT/EE barrier with mollifier, ACCD, swept hash broad phase. FD tests: all terms < 1e-6 rel.
- M1: LM-damped Newton (true Hessian; PSD-projected fallback when Cholesky fails), trust-ratio μ update, displacement cap, CCD-limited Armijo line search, load continuation, time budget per `step`, telemetry (`SimTelemetry::newton_ipc`).
  - faer must run `Par::Seq`: the rayon path was ~20x slower at these sizes.
- M2: `NEWTON_IPC_AVAILABLE = true`. Tensions, `tri_util`, seam tension written back. Inspector shows converged/load factor, ‖∇E‖, iterations, α, active barriers, min gap. Material changes trigger a rebuild.
- M3: Fichter cantilever and gravity sag.
- M4: contact exclusion is standard IPC (pairs sharing a node only). An earlier 1-ring exclusion let sharp seam folds cross (knee: 0 → 62 crossings).
- M5: `tube.json` mesh-convergence table. du Pasquier DP-0/1 are blocked: no cut pattern available (`docs/literature/du-pasquier-2023/TEST_CASE_REQUIREMENTS.md`).

- Post-M5 improvements:
  - **Direct solve first:** a fresh solve starts at full load. Load ramping only runs as a fallback (after a stall, or 400 iterations). Knee 270 → 147 iterations, arm 50 cm 500 → 213, pouch 75 → 21, `tube.json` 0.5 cm 30 → 18 (23.9 → 15.4 s).
  - **Hinges:** closed-form dihedral gradient and a Gauss–Newton Hessian `k ∇θ∇θᵀ`, replacing second-order AD (265 ms → ~2 ms per evaluation at 0.5 cm, single-threaded). Iterations stay the same or drop.
  - **Assembly:** pattern slot lookups and block extraction run in the parallel element loop; only the adds are serial.
  - **Factorization:** faer's low-level Cholesky API with AMD on the node graph and explicit `Par::Seq`. faer's multithreaded factorization measured 3–6× slower at 1 and 0.5 cm. The factorization (12M nonzeros in L at 0.5 cm, ~0.5 s) is now the bottleneck.
  - **Seam tension at k-way junctions** (`junction_split`): the panel forces at a weld node are split over its stitches as a stiffness-weighted least-squares flow, instead of each stitch reporting a panel's full force. 2-way seams are unchanged. Lifting arm 50 cm at 1.6 cm: SF 1.06 → 1.68. The hinge-corner value still grows with refinement (design seam 71 → 99 N/cm, 1.6 → 0.7 cm): there is a real concentrated force of about 100 N at that corner, so its averaged value depends on the 1.5 cm averaging length (shared `FailureAvgKernel`, unchanged).

## Reference results (`cargo test --release tests_newton_ipc::`, CPU only)
| Test | Result |
|---|---|
| Barlow cylinder (3.5 cm) | 12 iters, 0.3 s; hoop tension −0.33%, hoop strain −0.3%, axial continuum −0.2%, seam +0.2% (nominal tensions) |
| Capped cylinder mid-section (1.5 cm) | area +0.06% vs Barlow. Total volume is −2.1% vs ideal cylinder + caps: the caps hold the ends below the free radius |
| Niiyama pouch (2.5 cm) | contraction 36.43% vs 36.34% |
| Press plate, regulated 25 kPa, 50 N | contact force 50.000 N (< 0.005%) |
| Boyle, sealed, plate 50 → 200 N | p 25.00 → 27.61 kPa, V 3.995 → 3.914 L, pV error 4e-16 |
| Fichter cantilever, 1 kg (1 cm) | 0.540 cm vs 0.495 cm (**+9.1%**; +11.5% at 2 cm; XPBD Balanced +79%). Plan target 5% not met |
| Gravity sag (1 cm) | 0.0212 cm vs 0.0202 cm (+4.6%) |
| Concentric tubes (bladder 20 kPa in open sleeve) | 0 crossings; gap 2.81 mm in (0, d̂ = 3.4 mm); bladder radius −0.05%; contact pressure 10.14 vs 10.46 kPa analytic (−3.1%) |
| Knee preset | converges, 147 iters / ~7 s, 0 crossings |
| Lifting arm 50 cm | converges, 213 iters / ~8 s, 0 crossings |

Notes:
- Barlow tensions are nominal (per rest length). Exact values use n_hoop = p·r·(1+ε_axial).
- The XPBD pouch test pairs seams 16 cm apart (bottom panel not mirrored). The Newton test mirrors the bottom panel.
- `tube.json` is not a clean Barlow case: the tube gathers into its top cap (−3.9% hoop strain at that seam), so the volume check uses the capped cylinder instead.
- Fichter gap: refinement 2 → 1 cm moves it +11.5% → +9.1%. At 1.4 cm the excess stays +10–14% whether shear is stiffened (bias 0.6) or E is ×4, so it is not a shear-only error. Cause not identified (candidates: root-cap compliance, which beam theory ignores; slow mesh convergence).

### Mesh convergence, `tube.json` (20 kPa, regulated)
| h (cm) | verts | iters | solve (s) | V (L) | cloth (N/cm) | seam (N/cm) | peak node cloth | peak node seam | SF overall | SF peak node |
|---|---|---|---|---|---|---|---|---|---|---|
| 2.5 | 520 | 12 | 0.14 | 7.3920 | 16.06 | 13.63 | 16.06 | 13.63 | 5.50 | 5.50 |
| 2.0 | 794 | 13 | 0.19 | 7.4329 | 16.50 | 13.62 | 17.56 | 13.62 | 5.51 | 5.51 |
| 1.5 | 1370 | 13 | 0.43 | 7.4603 | 15.67 | 13.49 | 15.67 | 13.49 | 5.56 | 5.56 |
| 1.0 | 2970 | 15 | 1.47 | 7.4821 | 15.61 | 13.41 | 15.72 | 13.50 | 5.59 | 5.55 |
| 0.7 | 5950 | 16 | 4.65 | 7.4910 | 15.66 | 13.39 | 15.76 | 13.49 | 5.60 | 5.56 |
| 0.5 | 11482 | 18 | 15.38 | 7.4951 | 15.65 | 13.38 | 15.76 | 13.44 | 5.61 | 5.58 |

Design cloth tension and SF are within 0.3% from 1.5 cm down. Timings were taken with another session using ~7 of 16 cores. Reproduce with `cargo test --release tests_newton_ipc::newton_m5 -- --ignored --nocapture`.

Full suite under `flock /tmp/inflatacad-gpu.lock cargo test --release`: 77 passed, 0 failed, 17 ignored (185 s).

## Edits to shared files
- `Cargo.toml`: `faer 0.24` (sparse-linalg).
- `solver.rs`: `pub(crate) mod newton_ipc`, re-export `NewtonIpcTelemetry`, `newton_state` field + init, `SimTelemetry::newton_ipc` field.
- `gpu_solver.rs`: `newton_ipc: None` in its `SimTelemetry`.
- `ui/inspector.rs`: Newton-IPC status block in the simulation panel (only shown when `tel.newton_ipc` is `Some`).

## Next
- Fichter: close the +9% gap (plan target 5%).
- Factorization dominates at ≤ 0.7 cm: reuse the factor as a PCG preconditioner across nearby iterations, or use a nested-dissection ordering.
- Seam metric at multi-seam corners: a fixed-length force average in the shared kernel (affects XPBD output too, so not changed here).
- Adaptive κ for contact-heavy cases (knee/arm still bounce between contact sets for ~100 iterations).
- M6 (optional): lazy friction, strain-limit barrier.
