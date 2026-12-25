# Pressure Pattern Lab

**Pressure Pattern Lab** is an integrated 2D pattern drafting CAD tool, 1:1 plotter/cutter exporter, and real-time 3D pneumatic & woven-cloth physics simulator for designing inflatable soft robots, pouch actuators, and pressurized fabric structures.

---

## Features

### 1. 2D Pattern CAD, Seam Drafting & Reinforcement Patches
- **Pattern Primitives & Freeform Editing:** Create and edit rectangles, circles, half-disc divider walls, lenses, and arbitrary polygons in centimeter scale with adaptive metric grid and midpoint/centerline snapping.
- **Topology & Seam Construction:** Split boundary edges into independently sewable segments, insert curve control points, punch boolean cutout holes, and draw internal sew lines across pieces to form pouch motors and baffles.
- **Multi-Way Seams & Symmetry:** Stitch 2-way and $N$-way seams between outer boundaries, hole rims, and internal sew lines with directional visual arrows, dashed 2D stitch connection links, automatic seam-length matching, self-symmetry axes, and linked symmetric piece copies.
- **Live Parametric Reinforcement Patches:** Place unpressurized interior or seam-bridging structural patches (Rectangle, Octagon, or Oval) with **Box-X**, **Cross (+)**, or **Perimeter** stitch patterns. Patches stay parametrically linked to their host sew outlines so edits propagate automatically across 2D patterns and 3D meshes.

### 2. Seam Construction, Fabrication Joining & 1:1 Plotter Export (SVG / DXF)
- **Seam Construction Modes & Auto-Join:** Tag seams as **Auto**, **Top-Stitched (`[TS]`)**, **Reversed (`[REV]`)**, or **Joined / Fold (`[FOLD]`)**. Flat-compatible `Joined / Fold` seams automatically merge adjacent pieces into continuous cut patterns with fold reference lines (`FOLD_LINES`), eliminating physical seam slip, micro-leakage, and seam-rip failure in simulation.
- **Live Cut-Line Offset Geometry:** Visualize and adjust global, per-piece, and per-edge seam allowances directly in the 2D drafting view. Includes acute-angle miter-limit beveling, a 1-click **Sewn Edges Only** filter (setting $0\text{ cm}$ on free edges), and perpendicular tailor's alignment notches at seam anchors.
- **1:1 Physical-Scale Fabrication Files:** Export patterns in exact millimeter scale to:
  - **SVG (`*.svg`)** and **AutoCAD R12 DXF (`*.dxf`)** with dedicated layers for outer cut paths (`CUT_OUTER`), hole cut paths (`CUT_HOLES`), stitch lines (`SEW_LINE`), internal sew lines (`INTERNAL_SEW`), fold lines (`FOLD_LINES`), alignment notches (`NOTCHES`), warp grainlines (`GRAINLINE`), seam construction tags (`[TS]`/`[REV]`), and a `100 mm (10.0 cm)` physical scale verification bar.

### 3. Orthotropic Woven-Cloth Mechanics
- **Anisotropic Continuum Membrane Model:** Models distinct warp and weft yarn tensile stiffnesses ($E_{\text{warp}}, E_{\text{weft}}$), diagonal $45^\circ$ bias trellis shear stiffness ($G_{\text{bias}}$), and nonlinear weave shear-locking ($\gamma_{\text{lock}}$), with per-piece warp grain orientation.
- **Material Library:** Includes presets for *Denim (12 oz)*, *Ripstop Nylon (70D)*, *TPU-Coated Nylon (210D)*, *Cotton Duck Canvas (10 oz)*, and *Silnylon (30D)*, with editable stiffness, areal density, thickness, and cloth/seam breaking strengths.

### 4. Multi-Chamber Pneumatics, Ideal Gas Law & Solenoid Valves
- **Multi-Chamber Pressure & Internal Divider Walls:** Assign independent internal and external chamber IDs to every piece to simulate multi-compartment actuators and shared internal walls.
- **Closed-Volume Ideal Gas Law ($P_{\text{abs}} V = m R_{\text{air}} T$):** Seal chambers before applying external loads so trapped air mass is conserved and internal gauge pressure dynamically responds to volume deformation.
- **Compressible Solenoid Valve & Hose Simulation:** Actuate chambers live using push-to-hold **+ Inflate** and **- Vent** solenoid buttons connected to an adjustable compressed-air reservoir (default $200\text{ kPa}$). Models choked/subsonic compressible orifice mass flow (ISO 6358 / Saint-Venant–Wantzel) coupled in series with Darcy–Weisbach laminar/turbulent hose friction across configurable valve orifice diameters, hose inner diameters, and hose lengths.

### 5. Dual Physics Solvers, Self/Chamber Contact & Safety Telemetry
- **Real-Time XPBD Solver (CPU Rayon & wgpu GPU):** Substepped Extended Position Based Dynamics with Offset Geometric Contact (OGC) displacement bounds, Signorini inequality contact projection, Coulomb friction, and Baraff untangling to prevent single-chamber self-folding and multi-chamber interpenetration.
- **Static Newton–IPC Solver (CPU Validation):** Direct sparse Cholesky Newton solver with Incremental Potential Contact (IPC) barriers, ACCD line search, and sealed-gas Woodbury updates for high-accuracy static equilibrium and structural validation.
- **External Loading & Benchmarking:** Mount distributed payload weights anywhere on a piece, toggle gravity ($9.81\text{ m/s}^2$), anchor stabilized base pieces, or compress actuators between a fixed floor plane and a weighted press plate.
- **Structural Safety & Live Telemetry:** Inspect real-time 3D colormaps for chamber assignment, cloth strain ($\%$), and principal membrane & seam tension ($\text{N/cm}$), with continuous cloth-tear vs. seam-rip burst safety factors, chamber volumes, contact forces/pressures, bend angle, real-time factor (RTF), and rolling pressure/bending sparklines.

---

## Included Presets & Example Projects

Built-in presets (accessible from the **Presets** menu) and sample project files in [`samples/`](samples):
- **Reference Bending Actuator (T2)** — Two-chamber cylindrical pouch-motor bending actuator. Opens by default: raise Chamber 2's pressure to bend it.
- **Knee Actuator (T1)** & [`samples/knee_v2.json`](samples/knee_v2.json) / [`samples/knee_v3.json`](samples/knee_v3.json) — Two-chamber bending knee joint with an expandable secondary actuator pocket.
- **2-Chamber Pneumatic Lifting Arms** ([`samples/lifting_arm_50cm_modelA_22deg.json`](samples/lifting_arm_50cm_modelA_22deg.json), [`samples/lifting_arm_50cm_modelB_10deg.json`](samples/lifting_arm_50cm_modelB_10deg.json), [`samples/lifting_arm_120cm.json`](samples/lifting_arm_120cm.json), and [`samples/50cm_2-chamber_lifting_arm_with_patch.json`](samples/50cm_2-chamber_lifting_arm_with_patch.json)) — Multi-chamber lifting arms with mitered hinge pockets, payload weights, and live-linked reinforcement patches (with 1:1 plotter exports in [`samples/plotting/`](samples/plotting)).
- **Horizontal Cantilever Tube** ([`samples/horizontal_cantilever_tube.json`](samples/horizontal_cantilever_tube.json)) — Horizontally mounted pressurized beam with a tip test weight for benchmarking against Fichter / Comer–Levy pressurized Timoshenko beam theory.
- **Bending Tube** ([`samples/bending_tube.json`](samples/bending_tube.json)) & **Pressurized Cylinder** ([`samples/tube.json`](samples/tube.json)).
- **Simple Inflatable Pillow** — Two-panel cushion for floor, press-plate, and $45^\circ$ bias stretch testing.

---

## Building & Running

### Prerequisites
- Rust toolchain (`rustc` / `cargo` **1.95+**, edition 2024) and a Vulkan / Metal / DX12 compatible graphics driver.
- **Linux (Debian / Ubuntu):** install the GTK3 and windowing development libraries required by `eframe` and `rfd`:
  ```bash
  sudo apt-get install libgtk-3-dev libxkbcommon-dev libwayland-dev libx11-dev libxi-dev libgl1-mesa-dev pkg-config
  ```

### Run the Application
```bash
cargo run --release
```

### Run the Verification & Physics Benchmark Suite
```bash
cargo test --release -- --test-threads=1
```

GPU solver tests return early when no headless Vulkan/Metal/DX12 adapter is found. Set `PPL_REQUIRE_GPU=1` to make a missing adapter fail the run instead. On a Linux machine without a GPU, install Mesa's software Vulkan driver (lavapipe, `sudo apt-get install mesa-vulkan-drivers`) to run them, as CI does.

---

## Controls & Shortcuts

| Context | Input | Action |
| :--- | :--- | :--- |
| **Global** | `Space` | Play / Pause physics simulation |
| **Global** | `Ctrl+S` / `Ctrl+Shift+S` | Save / Save As project |
| **Global** | `Ctrl+O` / `Ctrl+N` | Open project / New Blank project |
| **Global** | `Ctrl+Z` / `Ctrl+Shift+Z` | Undo / Redo pattern or project edit |
| **Global** | `Ctrl+1` / `2` / `3` | Switch workspace (`Pattern`, `Simulate`, `Split`) |
| **Global** | `F1` | Show Keyboard Shortcuts |
| **Global** | `Q` / `A` (`[` / `]`) | Hold Inflate / Vent selected chamber (cycle chamber) |
| **2D Editor** | `1` – `7` | Switch tool (`Select`, `Split`, `+ Curve`, `Sew Line`, `Sew`, `Weight`, `Patch`) |
| **2D Editor** | `Middle / Right Drag` | Pan 2D drafting canvas |
| **2D Editor** | `Scroll Wheel` | Zoom 2D canvas around cursor |
| **2D Editor** | `F` / `Home` / `Ctrl+0` | Fit 2D pattern to view |
| **2D Editor** | `Shift` (hold) | Temporarily bypass grid & midpoint snapping (or multi-select / box-select) |
| **2D Editor** | `Ctrl` (hold while resizing) | Free non-uniform $X / Y$ bounding-box resize |
| **2D Editor (`Select`)** | `Right-Click` | Context menu (delete/anchor vertex, split/toggle edge allowance, duplicate/delete piece) |
| **2D Editor (`Select`)** | `Shift + Right-Click` on edge | Split edge at exact midpoint ($50\%$) |
| **2D Editor (`Sew`)** | `Enter` or `Right-Click` | Create seam from queued edges |
| **2D Editor (`Sew`)** | `F` | Flip stitch direction of last queued edge |
| **2D Editor (`Sew Line`)** | `Enter` or `Right-Click` | Finish drawing internal sew line |
| **3D Viewport** | `Left Drag` | Orbit camera |
| **3D Viewport** | `Middle / Right Drag` | Pan 3D camera |
| **3D Viewport** | `Scroll Wheel` | Zoom 3D camera around cursor |
| **3D Viewport** | `F` / Double-Click | Frame selected piece (or all) / focus clicked surface |
| **3D Viewport (`Pose 3D`)** | `Left Click` on piece | Select piece for 3D starting-position editing |
| **3D Viewport (`Pose 3D`)** | `Left Drag` on X/Y/Z handle | Move or rotate piece's 3D starting pose (hold `Ctrl` to snap 0.5 cm / 15°, `Esc` to cancel) |

---

## Contributing

Contributions, bug reports, and physics validation cases are welcome. Before opening a pull request, please verify formatting, lints, and tests pass:

```bash
cargo fmt --all -- --check
cargo clippy --all-targets --all-features -- -D warnings
cargo test --release -- --test-threads=1
```

---

## License

Pressure Pattern Lab is licensed under the **GNU Affero General Public License v3.0 or later** (`AGPL-3.0-or-later`). See [LICENSE](LICENSE) for the full text.
