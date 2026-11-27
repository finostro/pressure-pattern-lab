# Solver Plans — Parallel Work Coordination

Three plans, one feature branch and one git worktree each. They follow from [`../LITERATURE_BASED_ANALISYS.md`](../LITERATURE_BASED_ANALISYS.md) and the contact discussion of 2026-11-27.

| Plan | Branch | Worktree | Goal |
|---|---|---|---|
| [A](PLAN_A_XPBD_CONTACT.md) | `feature/a-xpbd-contact` | `../inflatacad-rs-a` | Fix contact inside the existing XPBD solver (CPU + GPU) |
| [B](PLAN_B_VBD_OGC.md) | `feature/b-vbd-ogc` | `../inflatacad-rs-b` | New **VBD + OGC** solver, selectable in the GUI as "VBD" |
| [C](PLAN_C_NEWTON_IPC.md) | `feature/c-newton-ipc` | `../inflatacad-rs-c` | New **static Newton + IPC** solver, selectable in the GUI as "Newton-IPC" |

## Scaffolding already on `main`

- **`SolverMethod`** (`src/sim/solver_method.rs`): `Xpbd | Vbd | NewtonIpc`. It has labels, `supports_gpu()`, and `is_available()`.
- **`InflatableSolver::step`** dispatches to `step_vbd` (`src/sim/solver/vbd.rs`) and `step_newton_ipc` (`src/sim/solver/newton_ipc.rs`). Each returns `false` until implemented, and `step` then falls back to XPBD.
  - Both are **child modules of `solver`**, so they can read and write `InflatableSolver`'s private fields.
  - Each exposes a `*_AVAILABLE` const. Set it to `true` when the method is usable; the GUI shows "(not implemented)" until then.
- **GUI:**
  - A "Solver" combo next to the Quality combo, persisted in `UiPrefs::solver_method`.
  - Choosing VBD or Newton-IPC forces the CPU backend and disables the GPU toggle.
  - Switching rebuilds the solver.
- **Per-branch test files:** `src/tests_contact.rs` (A), `src/tests_vbd.rs` (B) and `src/tests_newton_ipc.rs` (C), already registered in `main.rs`.

## Rules for the three agents

1. **File ownership** (keeps merges clean):

   | Path | Owner |
   |---|---|
   | contact functions in `solver.rs` (`detect_vt_and_ee_contacts`, `project_contact_list`, `detect_and_project_contacts`, contact scheduling in the substep loop), the contact parts of `gpu_solver.rs` and `gpu_shaders.wgsl`, new `src/sim/contact.rs`, `src/tests_contact.rs` | A |
   | `src/sim/solver/vbd.rs`, `src/sim/solver/vbd/**`, `src/tests_vbd.rs` | B |
   | `src/sim/solver/newton_ipc.rs`, `src/sim/solver/newton_ipc/**`, `src/tests_newton_ipc.rs`, `faer` in `Cargo.toml` | C |
   | `docs/solver_plans/STATUS_<A\|B\|C>.md` | each branch its own |

2. **Do not edit** `src/tests.rs`, `src/ui/**`, `src/model/**`, `mesher.rs` or `materials.rs`, except for small additive changes that are unavoidable.
   - If you must, add new functions rather than changing existing ones, and record the change in your STATUS file.
   - B and C must not change XPBD behavior. The existing suite (`cargo test --release`) must stay green on every branch.
3. **B and C reuse shared state.** That means the mesh, `MaterialTable`, gas model (`step_chamber_gas_substeps`), positions, velocities and telemetry fields. The viewport, inspector and safety factors then work without UI changes. If you need a new shared helper, put it in your own module first; it can be extracted after merging.
4. **Merge order:** A first (smallest, touches existing code), then B and C rebase onto `main`. B and C may copy A's `contact.rs` helpers after A merges, but should not depend on A before then.
5. **Keep `docs/solver_plans/STATUS_<X>.md` updated:** what is done, test results, next step, and any edits to shared files.
6. **Project conventions** (from `CLAUDE.md`):
   - Be concise.
   - No comments unless needed to understand the code.
   - New serialized fields use `#[serde(default)]`.
   - CPU and GPU stay in lockstep for XPBD changes (plan A).
7. **Build output:** each worktree builds its own `target/` (about 6 GB). Two release builds at once are fine; three may compete for CPU.
8. **GPU and benchmark lock (mandatory).** All agents share one GPU, and parallel runs make GPU tests and timing numbers flaky. Any test run that may touch the GPU must hold the shared lock `/tmp/inflatacad-gpu.lock`. That includes every full-suite run and every performance or ms/frame measurement. GPU tests can't be picked out by name: some tests without "gpu" in the name still create a `GpuInflatableSolver`.
   - Compile first, **without** the lock, so the lock is held only while tests run:
     ```bash
     cargo test --release --no-run
     ```
   - Then run under the lock. `flock` blocks until the other agent releases it:
     ```bash
     flock /tmp/inflatacad-gpu.lock cargo test --release
     flock /tmp/inflatacad-gpu.lock cargo test --release <gpu_or_benchmark_test_name>
     ```
   - The lock is not needed for CPU-only tests in your own test module, for example `cargo test --release tests_vbd::`. That is only true if none of them creates a `GpuInflatableSolver`/`GpuContext` or measures timing.
   - Never hold the lock while editing or compiling, and never delete the lock file.
   - If a GPU test fails, rerun it once under the lock before treating it as a regression. `verify_gpu_120cm_2chamber_lifting_arm_valves` is known to be flaky (`REALISM_FIXES_HANDOFF.md` §1b).
