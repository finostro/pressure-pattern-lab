# Cloth Simulation for Fabric‑Sleeve + Bladder Actuators — Literature Review

*Prepared 27 Nov 2026 for the fabric soft‑robot test arm (pneumatic bladders inside sewn fabric sleeves) and the planned 2D‑pattern → inflation design tool.*

---

## 0. TL;DR

| Question | Short answer |
|---|---|
| Best *validated* tool for a sleeve + bladder today | **Abaqus/Explicit** or **LS‑DYNA** (shell elements, anisotropic fabric material, uniform‑pressure / fluid‑cavity gas model). This is the route used to validate inflated‑beam and fabric pneumatic actuators [24, 25, 26]. |
| Best *open‑source, robust contact* option | **IPC family**: C‑IPC [10], **libuipc** (GPU, Python/C++) [13], **IPC Toolkit** (`pip install ipctk`) to bolt barrier contact onto your own solver [12]. Penetration‑free by construction, models cloth thickness and strain limits. |
| Best *fast / GPU / robotics* option | **NVIDIA Newton** (Warp) with its **VBD** cloth solver [16, 17, 18]; the contact model **OGC** [11] gives penetration‑free cloth without CCD. Experimental but moving fast. |
| Best for *control / inverse models* | **SOFA + SoftRobots** (`SurfacePressureConstraint` / `SurfacePressureActuator`) [20, 21]. Strong on pressure‑driven control, weaker on cloth‑on‑cloth contact. |
| Quick visual prototyping | **Houdini Vellum** (XPBD) balloon = cloth constraints + pressure constraint [22]. Not quantitative. |
| Cloth‑specific collision strategies? | Yes — a whole lineage: repulsion + CCD + impact zones [5, 6, 7] → simultaneous/asynchronous contact [8, 9] → untangling [27] → barrier‑based IPC/C‑IPC [10] → offset geometric contact (OGC) [11]. See §3. |
| Recommended path for your own tool | Energy‑based implicit Euler (incremental potential) with: anisotropic membrane + strain‑limit barrier, hinge bending, **pressure as a potential (−pV or gas law)**, seams as stitching constraints, IPC‑style contact with thickness offset. Prototype with `ipctk`; validate one case against Abaqus/Explicit. See §5. |

---

## 1. What makes a sleeve + bladder hard to simulate

1. **Codimensional, nearly inextensible material.** Woven/coated fabrics (TPU‑coated nylon, ripstop) are stiff in tension, near zero in compression, and very soft in bending. Stiff membrane + soft bending = ill‑conditioned systems, membrane locking and wrinkling instabilities. Cloth is also strongly nonlinear and anisotropic because of its weave [29].
2. **Two nested thin surfaces in persistent, pressurised contact.** The bladder is pressed against the sleeve over large areas, with excess bladder material folding onto itself. This is the worst case for collision handling: tight, sliding, self‑contacting, multilayer contact.
3. **Pressure is a follower load / volume coupling.** Pressure acts normal to the deforming surface, and for a closed gas volume it couples to volume (pV = mRT). This is how airbag codes model it [32, 33].
4. **Seams and patterns.** The rest state is a set of flat 2D panels stitched along edges, so the simulator must start from flat panels and enforce seams.
5. **Wrinkling.** Inflated inextensible membranes wrinkle in compressive regions; resolving every wrinkle needs a very fine mesh, so coarse models use *tension field theory* (zero compressive stress) [14, 34].

---

## 2. Cloth simulation literature: the main model families

### 2.1 Particle / mass‑spring models
- Provot's mass‑spring model and its deformation constraints were an early workhorse; Baraff & Witkin's *Large Steps in Cloth Simulation* (1998) introduced implicit integration that made stiff cloth practical [1, 2].
- Mass‑spring is fast and flexible and still widely used for real‑time cloth [3], but its stiffness parameters don't map cleanly to measured material constants.

### 2.2 Position‑based dynamics (PBD / XPBD)
- PBD works directly on positions through constraint projections; the survey by Bender et al. covers the family [4].
- **XPBD** (Macklin et al. 2016) fixed PBD's iteration‑count‑ and time‑step‑dependent stiffness, making compliance physically meaningful [15]. Houdini Vellum and NVIDIA Flex are built on this lineage.
- Limitation: everything must be expressed as linearly compliant constraints, which excludes many data‑driven cloth energies (recent work tries to relax this) [35].

### 2.3 Projective Dynamics (PD)
- A local/global implicit Euler solver that bridges nodal FEM and PBD; it handles solids, cloth and shells [19].
- Basis of **DiffCloth**, a differentiable cloth simulator with dry frictional contact, used for system ID and inverse design [36] — relevant if you want gradients for pattern optimisation.

### 2.4 FEM membranes and shells (accuracy‑first)
- Membrane: triangle StVK / neo‑Hookean / orthotropic models; bending: discrete hinge models.
- **Discrete Shells** (Grinspun et al. 2003) showed that a geometric shell model can be dropped into a standard cloth simulator [37]; quadratic and cubic hinge models followed and remain the graphics standard. C‑IPC and ARCSim each use one of these hinge‑type bending models [38].
- Engineering FEM (Abaqus, LS‑DYNA, COMSOL) uses continuum shells with anisotropic laminae. COMSOL's membrane wrinkling option is built on tension field theory [34].

### 2.5 Modern variational / GPU solvers
- **Vertex Block Descent (VBD, 2024)**: block‑coordinate descent on the implicit‑Euler variational energy, using vertex‑level Gauss–Seidel. It stays unconditionally stable, fits a fixed compute budget by capping iterations, and was shown at 100M+ DoFs with ~1M active collisions [16].
- **Adaptive remeshing (ARCSim)**: refines and coarsens anisotropic triangles to follow wrinkles and creases [39]. This is useful for resolving bladder folds only where they appear.

### 2.6 Material parameters (sim‑to‑real)
- Most cloth simulators use linear, isotropic, hand‑tuned stiffness. Wang et al. proposed piecewise‑linear anisotropic stretch/bend models with an inexpensive measurement rig [29].
- Miguel et al. captured full 3D force/deformation data and fitted springs, soft constraints and StVK to it [30].
- → For your TPU‑coated nylon vs LDPE decision: do uniaxial tests in warp, weft and bias directions, plus a cantilever bending test, and fit an orthotropic membrane plus a bending stiffness.

---

## 3. Cloth‑specific collision strategies

Cloth needs special treatment because it is thin: once it penetrates, it ends up on the wrong side, and repulsion forces then hold it there [5]. Every point is on the surface, so any point can collide with any other in a single step.

| Strategy | Key idea | Guarantees / trade‑offs | Refs |
|---|---|---|---|
| **Repulsion forces + thickness** | Proximity springs/impulses between point–triangle and edge–edge pairs within a thickness *h* | Cheap and smooth, but not robust at high velocity | [5, 6] |
| **Continuous collision detection (CCD)** | Solve for the time of impact along linear vertex trajectories (cubic coplanarity test) | Catches tunnelling; floating‑point robustness matters. Provot's early version didn't handle rounding errors, so intersections could still slip through [6] | [6, 7] |
| **Impact zones (fail‑safe)** | Group colliding vertices and move them rigidly | Always resolves, but rigidifies the region → artifacts | [6, 7] |
| **Bridson–Fedkiw–Anderson 2002** | Repulsions for most contacts + robust geometric CCD + impact zones; works with any internal cloth dynamics and models true thickness and friction | Classic production pipeline; first scheme claiming no dynamic self‑interference | [5] |
| **Simultaneous collisions (Harmon et al. 2008)** | Inelastic projection in configuration space. Its fail‑safe cancels impact but keeps sliding, reducing artificial dissipation | Better friction/sliding in tight contact | [8, 40] |
| **Asynchronous Contact Mechanics** | Each element/force integrates at its own time step; kinetic data structures + nested barrier potentials | Safe, momentum‑preserving, but expensive | [9] |
| **Untangling (Baraff, Witkin, Kass 2003)** | Accept intersections and repair them via global intersection analysis | Robust recovery; not penetration‑free | [27] |
| **GPU repulsion (Wu et al. 2020)** | Safe, fast repulsion for GPU self‑collision | Real‑time; looser guarantees | [41] |
| **IPC / C‑IPC (barrier potentials)** | Smooth log‑barrier contact energy inside an implicit‑Euler minimisation, with CCD‑filtered line search. **C‑IPC** adds a C² strain‑limit barrier and distance offsets so shell mid‑surfaces never come closer than the thickness | Intersection‑free, strain limits satisfied at every step; slow, with variable cost | [10, 12, 42] |
| **GPU IPC variants** | StiffGIPC (MAS preconditioner, cubic strain‑limit energy for stiff membranes like cloth), penetration‑free PD on GPU | 10× speed‑ups over prior GPU IPC | [43, 44] |
| **Offset Geometric Contact (OGC, 2025)** | Offset each face along its normal (orthogonal contact forces) and bound each vertex's displacement so no CCD is needed | Penetration‑free, purely local/GPU‑parallel; 50 cloth layers on an RTX 4090 at ms‑scale per step | [11, 45] |

**Supporting machinery:** BVH or spatial‑hash broad phase; minimum‑distance primitives (point–triangle, edge–edge); friction via lagged smoothed Coulomb (IPC) or Signorini–Coulomb projection (DiffCloth).

**For the bladder–sleeve problem:** you need (i) a thickness offset (fabric ≈ 0.2 mm, film ≈ 0.05–0.1 mm), (ii) robust self‑contact for bladder folds, and (iii) friction. Barrier methods (C‑IPC / libuipc / ipctk) or OGC are the strongest fit. Penalty/repulsion‑only schemes will leak under pressure.

---

## 4. Modelling pressure and the bladder

### 4.1 Pressure load options
1. **Uniform follower pressure.** Force on each triangle = p · area · normal, split equally among its vertices. This is exactly how SOFA's SurfacePressureConstraint builds its Jacobian [20, 21]. A common simplification is to skip the bladder and apply this pressure to the sleeve's inner surface. Fabric‑actuator FEM studies routinely do this, e.g. Abaqus/Explicit with anisotropic laminate shells under homogeneous pressure [26].
2. **Volume‑preserving / volume‑target constraint.** Houdini Vellum's balloon stores the rest volume and pushes outward uniformly to maintain it, so squeezing one area bulges another [22].
3. **Control volume (gas law).** Airbag codes treat each chamber as having uniform pressure and temperature governed by pV = mRT, with inflow and vents [32, 33]. LS‑DYNA also offers ALE and particle (CPM) gas models [31]. Abaqus has `*FLUID CAVITY` with `*FLUID FLUX` for flow‑rate‑driven inflation [46].
4. **Full FSI (CFD).** Only needed for fast transients or flow through narrow channels [47]. Overkill for a slow pneumatic arm.

**Energy form (for variational solvers).** For a closed triangulated surface, V = Σ (1/6) xᵢ·(xⱼ × xₖ), and ∂V/∂xᵢ = (area‑weighted normal)/3.
- Constant pressure: add **E = −p·V**.
- Fixed gas mass, isothermal: add **E = −nRT·ln V**.
- Either term drops straight into IPC/VBD/PD as one more potential. This is how to put the pressure–volume law of each of your 6 (later 26) compartments into the same solve.

### 4.2 Explicit bladder vs "pressure on sleeve"
| Approach | When valid | Cost |
|---|---|---|
| Pressure applied directly to sleeve | Bladder oversized, conforms fully, carries ~no load | Cheap; standard in FSPA papers [26, 24] |
| Explicit bladder + sleeve with contact | Bladder undersized or stretchy (LDPE can yield), friction/slip matters, folds affect stroke, or you want to predict bladder wear | Needs robust self‑ and mutual‑contact (§3) |

### 4.3 Seams
- Engineering FEM: tie constraints on welded or sewn regions, e.g. du Pasquier et al. for fabric PAMs [25].
- Graphics/garment: stitch constraints that pull matching pattern‑edge vertices together, then merge or keep them as stiff springs.
- Inflatable design (Skouras et al. 2014): user‑drawn seams, flat‑panel optimisation, and coarse tension‑field simulation [14].

---

## 5. Tools compared for the fabric sleeve + bladder

| Tool | Cloth model | Contact | Pressure | Open? | Fit for this project |
|---|---|---|---|---|---|
| **Abaqus/Explicit** | Continuum shells, anisotropic lamina | General contact, self‑contact | Pressure loads, `*FLUID CAVITY` | Commercial | ★★★★★ validation; used for inflated‑beam robot actuators validated at 10–30 kPa [24, 25] |
| **LS‑DYNA** | Fabric shells, `*MAT_FABRIC` | Robust airbag folding contact | UP/CV, ALE, CPM | Commercial | ★★★★★ for folded bladders; airbag‑grade [31, 32, 48] |
| **libuipc** | FEM shells, rods, solids, rigid | GPU IPC, penetration‑free friction | Probably custom energy needed (unverified) | Open (C++/Python) | ★★★★ research‑grade robust contact [13] |
| **C‑IPC / IPC Toolkit (ipctk)** | Bring your own (toolkit) | Barrier + CCD + friction | Add −pV energy yourself | Open (MIT) | ★★★★ best for *your own* tool [10, 12] |
| **NVIDIA Newton (Warp)** | XPBD, VBD, Style3D cloth | Penetration‑free VBD cloth demos; MuJoCo‑Warp for rigid robot | Write a Warp kernel | Open (Linux Foundation) | ★★★★ GPU, differentiable, robot coupling; VBD still experimental [17, 18, 49] |
| **SOFA + SoftRobots** | Mostly FEM solids; triangle FEM possible | Constraint‑based (LCP) | `SurfacePressureConstraint`, inverse actuators | Open | ★★★ control/inverse design; cloth contact weaker [20, 21] |
| **MuJoCo flex** | dim=2 flex with shell elasticity | Native flex collisions | No native pressure | Open | ★★ system‑level arm models [50, 51] |
| **Houdini Vellum** | XPBD | PBD collisions | Pressure constraint | Commercial (Apprentice free) | ★★ visualisation [22] |
| **ARCSim** | FEM + adaptive remeshing | Bridson‑style | Not built in | Open (old) | ★★ reference [39] |
| **DiffCloth** | Projective Dynamics | Signorini–Coulomb | Not built in | Open | ★★ gradients for inverse design [36] |
| **Lumped‑parameter models** | Discs + springs + threads | N/A | Analytic | — | ★★★ real‑time control of the arm [52] |

### Notes
- **Newton** is co‑developed by NVIDIA, Google DeepMind and Disney Research under the Linux Foundation, with solvers including XPBD, VBD, MuJoCo, Featherstone and Style3D [49, 53]. NVIDIA reports its GPU VBD Franka‑cloth demo runs at ~30 FPS on an RTX 4090 with penetration‑free contact, >300× faster than GPU‑IPC [54]. In Isaac Lab, VBD is listed as experimental [18].
- **SOFA caveat:** users report unpinned pressurised bodies drifting or rotating from asymmetric pressure forces [55]. Vellum users report the same [22]. Pin something, or check that your normals and triangle orientations are consistent.
- **MuJoCo:** flex supports 1D/2D/3D simplicial complexes for rope, cloth and volumes [51]. Recent releases added implicit integration for flex [50]. There is no native gas‑pressure model.

---

## 6. Relevant soft‑robotics and inflatable‑design work

- **Skouras et al. 2012/2014** — rubber balloon and inflatable design: inverse design of flat panels and seams so the inflated shape matches a target, using tension‑field coarse simulation [14, 56].
- **Panetta et al. 2021** — inverse design of surface‑based inflatables: two inextensible sheets fused along curves, inflation simulation inside a gradient‑based optimiser [57]. A follow‑up uses numerical homogenisation of unit cells [58].
- **Nguyen & Zhang 2020** — FEM simulation and design tool for fabric soft pneumatic actuators (FSPAs) for wearables [59].
- **du Pasquier, Jeong, Okamura 2023** — Abaqus/Explicit FE model of pneumatic bending actuators on inflated‑beam robots, validated across four actuator types at 10/20/30 kPa [24, 25].
- **Simatos et al. 2025** — unified taxonomy and spring‑based framework for soft inflatable fabric actuators [60].
- **Tanaka et al. 2024** — FSPA inverse design with nonlinear shell FEM deployment simulation in the optimisation loop [61].
- **Lumped dynamic model of fabric‑reinforced inflatable robots** (discs, springs, threads) for real‑time use [52].

---

## 7. Recommendation for the 2D‑pattern → inflation design tool

**Architecture (quasi‑static first, dynamics later):**
1. **Geometry.** 2D panels → triangulate (e.g. `triangle`/`gmsh`) → seams as vertex‑pair stitch constraints. Merge vertices after a "sewing" pre‑solve.
2. **Energies** (minimise E(x) per load step, or the incremental potential for dynamics):
   - Orthotropic membrane (StVK or fitted piecewise‑linear) with a **strain‑limit barrier** (C‑IPC style) [10]. Optionally use a tension‑field relaxed energy for coarse meshes [14, 34].
   - Discrete hinge bending [37, 38].
   - **Pressure potential per compartment:** −p·V (pressure‑controlled) or −nRT·ln V (mass‑controlled).
   - **Contact:** IPC barrier + friction from `ipctk` (thickness offset via its `dhat`/offset parameters) [12].
   - Gravity and payload.
3. **Solver.** Newton with SPD Hessian projection and CCD‑filtered line search (the IPC recipe). Later, switch to GPU via libuipc or Newton/VBD + OGC if speed matters.
4. **Validation ladder.**
   1. Single straight sleeve: radius vs pressure, compared with the analytic thin‑wall hoop result.
   2. One bending joint: angle vs pressure, compared with an Abaqus/Explicit run and a bench test.
   3. Blocked torque/force.
   4. The full test arm (shoulder 3 × 120°, elbow 2 opposing, gripper).
5. **Material ID.** Uniaxial warp/weft/bias + cantilever bending tests [29, 30]. If LDPE stays, account for its low yield strain: an elastic model will under‑predict permanent bladder growth.

**Pragmatic split:** your tool (IPC‑based, open) for design iteration; Abaqus/LS‑DYNA for one or two validation cases; MuJoCo/Newton rigid‑link model with pressure→torque maps fitted from either one for control and RL.

---

## References

1. Provot, X. (1995). *Deformation constraints in a mass‑spring model to describe rigid cloth behavior.* Graphics Interface, 147–154.
2. Baraff, D., Witkin, A. (1998). *Large Steps in Cloth Simulation.* SIGGRAPH '98, 43–54.
3. Mozafary, V., Payvandy, P. (2016). *Study and comparison techniques in fabric simulation using mass spring model.* Int. J. Clothing Sci. & Tech. 28(5). https://www.emerald.com/ijcst/article/28/5/634/149634
4. Bender, J., Müller, M., Otaduy, M.A., Teschner, M., Macklin, M. (2014). *A Survey on Position‑Based Simulation Methods in Computer Graphics.* CGF. https://doi.org/10.1111/cgf.12346
5. Bridson, R., Fedkiw, R., Anderson, J. (2002). *Robust Treatment of Collisions, Contact and Friction for Cloth Animation.* ACM TOG 21(3), 594–603. https://www.cs.ubc.ca/~rbridson/docs/cloth2002.pdf
6. Provot, X. (1997). *Collision and Self‑Collision Handling in Cloth Model Dedicated to Design Garments.* Computer Animation & Simulation '97, 177–189. https://doi.org/10.1007/978-3-7091-6874-5_13
7. Bridson, R. — UBC CPSC 533d lecture notes, *Cloth collisions.* https://www.cs.ubc.ca/~rbridson/courses/533d/oct6_cloth_collisions.pdf
8. Harmon, D., Vouga, E., Tamstorf, R., Grinspun, E. (2008). *Robust Treatment of Simultaneous Collisions.* ACM TOG 27(3). https://www.cs.columbia.edu/cg/pdfs/RTSC.pdf
9. Harmon, D., Vouga, E., Smith, B., Tamstorf, R., Grinspun, E. (2009). *Asynchronous Contact Mechanics.* ACM TOG (SIGGRAPH). https://www.cs.columbia.edu/cg/ACM/
10. Li, M., Kaufman, D.M., Jiang, C. (2021). *Codimensional Incremental Potential Contact.* ACM TOG 40(4):170. https://arxiv.org/abs/2012.04457
11. Chen, A.H., Hsu, J., Liu, Z., Macklin, M., Yang, Y., Yuksel, C. (2025). *Offset Geometric Contact.* ACM TOG 44(4):160. https://graphics.cs.utah.edu/research/projects/ogc/
12. Ferguson, Z. et al. *IPC Toolkit.* https://github.com/ipc-sim/ipc-toolkit (PyPI: `ipctk`). Original IPC: Li, M. et al. (2020) *Incremental Potential Contact*, ACM TOG 39(4):49.
13. Huang, K., Lu, X., et al. *libuipc: Library of Unified Incremental Potential Contact.* https://spirimirror.github.io/libuipc-doc
14. Skouras, M., Thomaszewski, B., Kaufmann, P., Garg, A., Bickel, B., Grinspun, E., Gross, M. (2014). *Designing Inflatable Structures.* ACM TOG (SIGGRAPH). https://studios.disneyresearch.com/2014/07/27/designing-inflatable-structures/
15. Macklin, M., Müller, M., Chentanez, N. (2016). *XPBD: Position‑Based Simulation of Compliant Constrained Dynamics.* MIG '16. https://doi.org/10.1145/2994258.2994272
16. Chen, A.H., Liu, Z., Yang, Y., Yuksel, C. (2024). *Vertex Block Descent.* ACM TOG 43(4):116. https://arxiv.org/abs/2403.06321
17. Newton physics engine. https://github.com/newton-physics/newton
18. Isaac Lab docs — *Newton backend / VBD solver.* https://docs.nvidia.com/isaaclab/isaac-lab/vbd-solver
19. Bouaziz, S., Martin, S., Liu, T., Kavan, L., Pauly, M. (2014). *Projective Dynamics.* ACM TOG 33(4):154. https://doi.org/10.1145/2601097.2601116
20. SoftRobots plugin — *Surface Pressure Constraint.* https://project.inria.fr/softrobot/?p=262
21. SoftRobots plugin — *Surface Pressure Actuator.* https://project.inria.fr/softrobot/?p=248
22. SideFX Houdini — *Vellum Balloon / Pressure constraints.* https://www.sidefx.com/docs/houdini/shelf/vellumballoon.html
23. Li, M., Ferguson, Z., Schneider, T., Langlois, T., Zorin, D., Panozzo, D., Jiang, C., Kaufman, D.M. (2020). *Incremental Potential Contact: Intersection‑ and Inversion‑free Large Deformation Dynamics.* ACM TOG 39(4):49.
24. du Pasquier, C., Jeong, S., Okamura, A.M. (2023). *Finite Element Modeling of Pneumatic Bending Actuators for Inflated‑Beam Robots.* IEEE RA‑L 8(11). https://arxiv.org/abs/2306.04048
25. Same work, Abaqus/Explicit modelling details (shells, Tie constraints). https://arxiv.org/pdf/2306.04048
26. *Volume Transfer: A New Design Concept for Fabric‑Based Pneumatic Exosuits* (2024). https://arxiv.org/pdf/2401.05881
27. Baraff, D., Witkin, A., Kass, M. (2003). *Untangling Cloth.* ACM TOG 22(3), 862–870.
28. Bridson, R., Marino, S., Fedkiw, R. (2003). *Simulation of Clothing with Folds and Wrinkles.* SCA 2003. https://www.cs.ubc.ca/~rbridson/docs/cloth2003.pdf
29. Wang, H., O'Brien, J.F., Ramamoorthi, R. (2011). *Data‑Driven Elastic Models for Cloth: Modeling and Measurement.* ACM TOG 30(4). https://wanghmin.github.io/publication/wang-2011-dde
30. Miguel, E. et al. (2012). *Data‑Driven Estimation of Cloth Simulation Models.* CGF 31(2). https://cdfg.mit.edu/assets/files/DataDrivenCloth-EG2012.pdf
31. DYNAmore — *Airbag modeling in LS‑DYNA (UP/CV, ALE, CPM).* https://lsdyna.ansys.com/wp-content/uploads/2025/02/201009_dynamore-express__airbag-modeling.pdf
32. Altair Radioss — *Driver airbag example (uniform pressure, pV = mRT).* https://help.altair.com/hwsolvers/rad/topics/solvers/rad/airbag_example_r.htm
33. LS‑DYNA examples — *Airbag deploys into cylinder (control volume).* https://lsdyna.ansys.com/?p=7254
34. COMSOL Structural Mechanics — *Membrane wrinkling (tension field theory).* https://doc.comsol.com/6.4/doc/com.comsol.help.sme/sme_ug_theory.06.143.html
35. *Towards Generalized Position‑Based Dynamics* (2025). https://arxiv.org/abs/2511.23131
36. Li, Y., Du, T., Wu, K., Xu, J., Matusik, W. (2022). *DiffCloth: Differentiable Cloth Simulation with Dry Frictional Contact.* ACM TOG. https://doi.org/10.1145/3527660
37. Grinspun, E., Hirani, A., Desbrun, M., Schröder, P. (2003). *Discrete Shells.* SCA 2003. https://multires.caltech.edu/pubs/DS-CDROM
38. Liang, Q. (2025). *Corotational Hinge‑based Thin Plates/Shells* (review of hinge bending models). https://arxiv.org/abs/2502.10872
39. Narain, R., Samii, A., O'Brien, J.F. (2012). *Adaptive Anisotropic Remeshing for Cloth Simulation.* ACM TOG 31(6). ARCSim: https://graphics.berkeley.edu/resources/ARCSim/
40. Harmon et al. (2008), ACM DL entry. https://dx.doi.org/10.1145/1360612.1360622
41. Wu, L., Wu, B., Yang, Y., Wang, H. (2020). *A Safe and Fast Repulsion Method for GPU‑based Cloth Self Collisions.* ACM TOG 40(1). https://doi.org/10.1145/3430025
42. IPC reference implementation. https://github.com/ipc-sim/IPC
43. Huang, K. et al. (2024/25). *StiffGIPC: Advancing GPU IPC for Stiff Affine‑Deformable Simulation.* https://arxiv.org/abs/2411.06224
44. Lan, L., Ma, G., Yang, Y. et al. (2022). *Penetration‑free Projective Dynamics on the GPU.* ACM TOG. https://par.nsf.gov/servlets/purl/10346671
45. *Simulation Methods for Multiphysics Phenomena in Visual Computing* (2026 STAR; IPC accelerations and OGC). https://arxiv.org/pdf/2610.09822
46. *Snapping Actuators with Asymmetric and Sequenced Motion* (2026; Abaqus `*FLUID CAVITY`/`*FLUID FLUX`). https://arxiv.org/pdf/2602.18421
47. Maruthavanan, D., Seibel, A., Schlattmann, J. (2021). *Fluid‑Structure Interaction Modelling of a Soft Pneumatic Actuator.* Actuators 10(7):163. https://doi.org/10.3390/act10070163
48. Hirth, A., Haufe, A., Olovsson, L. (2007). *Airbag Simulation with LS‑DYNA: Past–Present–Future.* 6th European LS‑DYNA Conf. https://www.dynalook.com/conferences/european-conf-2007/airbag-simulation-with-ls-dyna-past-2013-present.pdf
49. Newton docs overview (solver list). https://github.com/newton-physics/newton
50. MuJoCo changelog (flex implicit integration). https://mujoco.readthedocs.io/en/3.7.0/changelog.html
51. MuJoCo 3 announcement (flex deformables). https://github.com/google-deepmind/mujoco/discussions/1101
52. *Lumped‑parameter dynamic model for fabric‑reinforced inflatable soft robots* (NSF PAR). https://par.nsf.gov/servlets/purl/10386622
53. NVIDIA Technical Blog — *Train a quadruped locomotion policy and simulate cloth manipulation with Isaac Lab and Newton.* https://developer.nvidia.com/blog/train-a-quadruped-locomotion-policy-and-simulate-cloth-manipulation-with-nvidia-isaac-lab-and-newton
54. Same blog (Chinese edition, Franka‑cloth VBD performance figures). https://developer.nvidia.com/zh-cn/blog/train-a-quadruped-locomotion-policy-and-simulate-cloth-manipulation-with-nvidia-isaac-lab-and-newton-2
55. SOFA forum — *Pneumatic actuator using SurfacePressureConstraint* (rotation of unpinned body). https://www.sofa-framework.org/?p=15527
56. Skouras, M., Thomaszewski, B., Bickel, B., Gross, M. (2012). *Computational Design of Rubber Balloons.* CGF 31(2). https://doi.org/10.1111/j.1467-8659.2012.03064.x
57. Panetta, J., Isvoranu, F., Chen, T., Siéfert, E., Roman, B., Pauly, M. (2021). *Computational Inverse Design of Surface‑based Inflatables.* ACM TOG 40(4). https://doi.org/10.1145/3450626.3459789
58. Ren, Y., Panetta, J., et al. *Computational Homogenization for Inverse Design of Surface‑based Inflatables.* https://infoscience.epfl.ch/record/311157
59. Nguyen, P.H., Zhang, W. (2020). *Design and Computational Modeling of Fabric Soft Pneumatic Actuators for Wearable Assistive Devices.* Sci. Rep. 10. https://doi.org/10.1038/s41598-020-65003-2
60. Simatos, O., Tsintzira, K., Chatziathanasiou, G.M., Polygerinos, P. (2025). *A unified framework for soft inflatable fabric actuators.* Sci. Rep. https://doi.org/10.1038/s41598-025-25643-8
61. Tanaka, M., Song, Y., Nomura, T. (2024). *Fabric soft pneumatic actuators with programmable Turing pattern textures.* Sci. Rep. https://doi.org/10.1038/s41598-024-69450-z
