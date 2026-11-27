# InflataCAD: UI Improvement Plan (Handoff)

| | |
|---|---|
| **Author** | Antigravity (from the UI review of 2026-11-25) |
| **Date** | 2026-11-26 |
| **Source review** | [ui_review.md](UI_REVIEW.md) |
| **Repo** | repository root |
| **Stack** | Rust 2024 (toolchain 1.99.1), eframe/egui **0.37** with the wgpu renderer, glam, rfd, serde |

> [!IMPORTANT]
> The git repository has **no commits yet** (`git log` reports "branch main has no commits"). Do task **F0** before anything else so every later change can be reviewed and reverted.

---

## 1. How to use this document

- Tasks have IDs (`F*`, `B*`, `L*`, `E*`, `V*`, `A*`, `C*`). Use one branch or PR per task, named after the ID (e.g. `ui/B1-pan-fix`).
- Each task lists: **Problem → Where → Steps → Done when → Size**.
  - Size: **S** is under half a day, **M** is 1–2 days, **L** is 3–5 days.
- Line numbers point to the current source and **will drift** once edits start. Search for the quoted symbol if a line has moved.
- Do the phases in order. Tasks inside a phase can run in parallel unless the dependency graph (§10) says otherwise.

---

## 2. Codebase primer (read first)

### 2.1 UI files

| File | Lines | Role |
|---|---|---|
| [src/ui/app.rs](../src/ui/app.rs) | 919 | `InflataCadApp`: top bar, status bar, keyboard shortcuts, panel layout, undo/redo, solver ownership (`ActiveSolver` = GPU or CPU) |
| [src/ui/editor2d.rs](../src/ui/editor2d.rs) | 3336 | 2D pattern canvas. `render_pattern_editor_2d` (L684) is **one ~2650-line function**. State lives in `PatternEditorState` (L109); output in `Editor2DOutput` (L208). |
| [src/ui/inspector.rs](../src/ui/inspector.rs) | 3646 | `render_pattern_inspector_panel` (L74, left) and `render_sim_inspector_panel` (L113, right). State in `InspectorState` (L25); output in `InspectorOutput` (L61). |
| [src/ui/viewport3d.rs](../src/ui/viewport3d.rs) | 2377 | wgpu 3D view: `OrbitCamera` (L47), pipelines, toolbar overlay, legend, pose gizmo. Entry point `render_viewport_3d` (L1673); output in `Viewport3DOutput` (L1458). |
| [src/ui/colormap.rs](../src/ui/colormap.rs) | 50 | Color helpers: hex parsing and a 5-stop colormap |

### 2.2 What happens each frame (`InflataCadApp::ui`, app.rs L329-918)

1. Keyboard shortcuts (L333-376).
2. Simulation step if running (L379-397).
3. Top bar, then the bottom status bar.
4. `pre_edit_snapshot = self.project.clone()` (L699). **The whole project is cloned on every frame.**
5. Left panels: the 2D editor, then the pattern inspector. Right panel: the sim inspector.
6. Each panel returns flags: `project_changed`, `commit_history`, `history_snapshot`, `rebuild_mesh`, `live_sim_update` and `status_msg`. `app.rs` merges these by hand.
7. Then `push_history`, then `rebuild_solver` or `update_live_parameters`.
8. Central panel: the 3D viewport, which returns its own `Viewport3DOutput`.

### 2.3 Key invariants (don't break these)

- **Undo:** a multi-frame drag must produce **one** history entry. The panel returns `history_snapshot = Some(pre_drag_state)` when the drag ends. See editor2d L2785-2812 and inspector `pending_pose_snapshot`.
- **Rebuild vs live update:** topology or geometry changes need `rebuild_mesh`, which recreates the solver and is expensive. Material, pressure and load changes only need `live_sim_update`.
- **Sealed chambers:** `app.rs` L837-843 writes the solver's live pressure back into `project.chambers[i].pressure_kpa` on every frame (relevant to **B7**).
- `propagate_symmetry(project, &piece_id)` and `propagate_seam_lengths(...)` (in `model/geometry.rs`) must be called after any geometry edit on a piece that has symmetry links or locked seams.

### 2.4 Build and test

```bash
cargo build --release
cargo run --release
# Physics + CAD test suite (slow; must run single-threaded):
cargo test --release -- --test-threads=1
# Fast check while iterating:
cargo check && cargo clippy --all-targets
```

- Tests live in [src/tests.rs](../src/tests.rs) (6172 lines, mostly physics).
- `ui_cad_helpers_and_chamber_overlap_measurement` (L630) is the closest thing to a UI test.
- **New pure helper functions (camera math, snapping, file-path logic) should get unit tests.** egui drawing code is checked by hand using the QA checklist in §11.

### 2.5 egui 0.37 APIs you will need

| Need | API |
|---|---|
| Shortcuts | `ui.input_mut(\|i\| i.consume_shortcut(&KeyboardShortcut::new(Modifiers::COMMAND, Key::S)))` |
| Window close interception | `ctx.input(\|i\| i.viewport().close_requested())` + `ctx.send_viewport_cmd(ViewportCommand::CancelClose)` |
| Window title | `ctx.send_viewport_cmd(ViewportCommand::Title(..))` |
| Trackpad pinch | `i.zoom_delta()` |
| Drag press position | `i.pointer.press_origin()` |
| Persistence | eframe feature `persistence`, `App::save(&mut self, storage)`, `eframe::get_value` / `eframe::set_value` |
| Context menu | `response.context_menu(\|ui\| { … })` |
| Panels | `egui::Panel::left/right/top/bottom` (already used) |

---

## 3. Conventions for all tasks

1. **No new hard-coded colors.** Once **F2** lands, use `theme::palette(ui)`. Until then, add a `// TODO(theme)` comment.
2. **Every user-visible message** goes through the new `StatusMsg` (**F3**), with a severity level.
3. **Every action that changes the project** must set `project_changed`, plus `commit_history` when it's a discrete action. Debounce slider drags with `drag_stopped()`.
4. **Show units on every number**: use `" cm"` with a leading space, consistently.
5. **No internal spec codes in UI text** ("K4", "P3", "P6").
6. **Run `cargo clippy` with no new warnings**, and keep the existing test suite passing.

---

## Phase 0: Foundation (enables everything else)

### F0. Baseline commit and smoke run (S)
- **Steps:**
  1. Check `.gitignore` covers `target/`.
  2. `git add -A && git commit -m "Baseline before UI work"`.
  3. `cargo build --release`.
  4. Run the app, load every preset, and take a screenshot of each panel. Save them under `docs/ui-baseline/` for before/after comparison.
- **Done when:** a commit exists, the build passes, and the screenshots are saved.

### F1. Unified panel outcome (`UiOutcome`) (M)
- **Problem:** `Editor2DOutput`, `InspectorOutput` and `Viewport3DOutput` duplicate the same fields, and app.rs merges them with three copy-pasted blocks (L723-740, L755-776, L800-815, L880-904).
- **Steps:**
  1. Create `src/ui/outcome.rs`:
     ```rust
     #[derive(Default)]
     pub struct UiOutcome {
         pub project_changed: bool,
         pub commit_history: bool,
         pub history_snapshot: Option<InflatableProject>,
         pub rebuild_mesh: bool,
         pub live_sim_update: bool,
         pub reset_sim: bool,
         pub pause_sim: bool,
         pub status: Option<StatusMsg>,          // from F3
         pub valve_commands: Vec<(i32, ValveAction)>,
         pub highlighted_seam_id: Option<Option<String>>, // Some(x) = set
     }
     impl UiOutcome { pub fn merge(&mut self, other: UiOutcome) { /* OR bools, keep FIRST snapshot, append valves, last status wins */ } }
     ```
  2. Make the three render functions return `UiOutcome`, or keep them as type aliases during migration.
  3. Replace the merge blocks in app.rs with a single `apply_outcome(&mut self, out, ctx)`.
- **Done when:** app.rs has one place that applies outcomes, and behavior is unchanged (undo granularity, rebuild vs live update).

### F2. Theme module (`src/ui/theme.rs`) (M)
- **Problem:** about 200 `Color32::from_rgb` literals (editor2d 87, inspector 70, viewport3d 33, app 7) built from about 7 repeated Tailwind tones. Dark-only.
- **Steps:**
  1. Define a semantic palette:
     ```rust
     pub struct Palette {
         pub accent: Color32, pub ok: Color32, pub warn: Color32, pub err: Color32,
         pub text_muted: Color32, pub text_weak: Color32,
         pub canvas_bg: Color32, pub grid_minor: Color32, pub grid_major: Color32,
         pub piece_fill: Color32, pub piece_stroke: Color32, pub piece_selected: Color32,
         pub seam_default: Color32, pub seam_highlight: Color32, pub seam_pending: Color32,
         pub curve_point: Color32, pub snap_guide: Color32, pub weight: Color32,
         pub cut_line: Color32, pub notch: Color32, pub divider_wall: Color32,
     }
     pub fn palette(ui: &egui::Ui) -> &'static Palette { if ui.visuals().dark_mode { &DARK } else { &LIGHT } }
     ```
  2. Move the panel fill from app.rs L166-168 into `theme::apply(ctx, dark: bool)`.
  3. Set `ctx.style_mut()` text styles here too. This is the hook for **A4** (minimum small text size).
  4. **Do not migrate call sites in this task** (that's **A1**). Only build the module and use it for new code.
- **Done when:** the module exists, app.rs calls `theme::apply`, and `LIGHT` has values with ≥ 4.5:1 text contrast.

### F3. Status messages with severity, toasts and log (M)
- **Problem:** every message is a plain `String` in a gray status bar (app.rs L680-697). Errors look identical to successes, and messages never expire.
- **Steps:**
  1. `pub enum Severity { Info, Success, Warn, Error }` and `pub struct StatusMsg { text: String, severity: Severity, at: Instant }`.
  2. Add helpers `StatusMsg::info(..)` / `::error(..)` etc.
  3. Convert every `status_msg = Some(String)` in the panels:
     - `Err(e)` branches become `error`
     - export/save successes become `success`
     - everything else becomes `info`.
     - `grep -n "status_msg\|status_message" src/ui/*.rs`
  4. Status bar: icon plus colored text from the palette. Keep the last 50 messages in a `VecDeque`. Clicking the status text opens a "Message log" window.
  5. **Error and Warn** messages also show a toast in the top-right corner of the central panel (`egui::Area`). It auto-dismisses after 6 s and has an × button.
- **Done when:**
  - a failed load (try an invalid JSON file) shows a red toast and a red status line
  - a successful save shows green
  - the log window lists the history.

### F4. Extract shared 2D editor helpers (S–M)
- **Problem:** seam commit is copied 3 times (editor2d L963-982, L1100-1117, L3179-3195) and internal-line finishing 4 times. The copies have drifted (see **B2**).
- **Steps:** add free functions in editor2d.rs (or a new `editor2d/actions.rs`):
  - `fn finish_internal_line(state, project, selected, out)`: adds the line, **calls `propagate_symmetry`**, and sets the flags and message.
  - `fn commit_pending_seam(state, project, out)`: one message format that always includes the fold hint.
  - `fn apply_snap(pt, ctx: &SnapCtx) -> (Vec2, Option<SnapTag>)`: replaces the snap/mid-tag block pasted 7 times (L2447-2470 and others).

  Then replace every copy with a call.
- **Done when:** `grep -c add_internal_sew_line src/ui/editor2d.rs` is 1, and the button, Enter and right-click give identical results.

---

## Phase 1: P0 bugs and correctness

### B1. 3D pan broken at non-zero pitch (S)
- **Where:** viewport3d.rs L1908-1917.
- **Steps:**
  ```rust
  let (s, u, _f) = camera.basis();
  let world_per_px = 2.0 * camera.distance * (FOV_Y * 0.5).tan() / rect.height();
  camera.target -= s * (d.x * world_per_px);
  camera.target += u * (d.y * world_per_px);
  ```
  - Make the 42° FOV (L115) a `pub const FOV_Y`.
  - Fix the **Top-view degeneracy** while you're here. `basis()` uses `f.cross(Vec3::Y)`, which degenerates at pitch ±90°. Compute `s` from yaw instead: `s = Vec3::new(yaw.cos(), 0, -yaw.sin())` and `u = s.cross(f)`. Then Top can use pitch π/2 instead of 1.42 (L66-85), and the pitch clamp (L1906) can go to ±1.5707.
- **Test:** unit-test that after a pan of N px, the projected screen position of `target` moves by N px (±1) at pitch 0, 0.8 and 1.5.
- **Done when:** the model stays under the cursor while panning in Iso, Front and Top.

### B2. Internal line skips symmetry with Enter or right-click (S, needs F4)
- **Where:** editor2d.rs L1087-1097 (Enter), L3162-3172 (right-click) vs L1010-1020 (button).
- **Steps:** covered by **F4**. Add a test: create a symmetric pair, finish a line via each path, and assert the mirror piece got the line.
- **Done when:** the test passes for all 3 finish paths.

### B3. 3D toolbar click-blocking rect is hard-coded (S)
- **Where:** viewport3d.rs L1724-1728 (fixed 740×32), used at L1754, 1758, 1887.
- **Steps:**
  1. Add `last_hud_rect: Option<Rect>` to `Viewport3DCache`.
  2. Where the toolbar is drawn (~L2151-2210), store `frame.show(..).response.rect`.
  3. Use last frame's rect for the exclusion, falling back to the current heuristic on the first frame.
  4. Do the same for the legend and triad rects (needed by **V8**).
- **Done when:**
  - clicking just right of a short toolbar picks the piece behind it
  - on a narrow window where the toolbar wraps to 2 rows, clicks on row 2 don't pass through to the gizmo.

### B4. 2D canvas jumps when switching tools (S)
- **Where:** editor2d.rs L1056 (`available_rect_before_wrap()`), hint rows L913-1054, allowance controls L814.
- **Steps:** choose one:
  - **(a, preferred)** Draw the Sew and Int. Line hint rows as a floating `egui::Area` anchored to the top of the canvas. They then take no layout space.
  - **(b)** Reserve a fixed-height row (`ui.allocate_ui(vec2(w, ROW_H), ..)`) that is always present, even when empty.
- **Done when:** pressing 1→5→4→1 repeatedly doesn't move the drawing by even 1 px.

### B5. Right-click allowance toggle is invisible when allowance is hidden (S)
- **Where:** editor2d.rs L3276-3302.
- **Steps:** add the guard `if project.show_seam_allowance { toggle } else { status info: "Enable 'Cut Allowance' to edit per-edge allowance" }`. If **E3** lands first, add the menu item disabled, with a hover reason instead.
- **Done when:** with allowance hidden, right-clicking an edge doesn't change the data.

### B6. Slider ranges don't match the limits (S)
- **Where:** inspector.rs L557-564 (reservoir 20–500 vs 0–1000), L666-672 (pressure 0–80 vs 250), L1317-1325 (weight 0–25 vs 200).
- **Steps:**
  - Pick one physically sensible range per value and use it for **both** the slider and the clamp.
  - Use `.clamping(SliderClamping::Never)` plus `.logarithmic(true)` for wide ranges like the weight.
  - Or use a `DragValue::range()` next to a short slider.
  - Proposed ranges, to confirm with the product owner (§12): reservoir 0–1000 kPa (log), chamber 0–250 kPa, weight 0–200 kg (log).
- **Done when:** typing the maximum value puts the slider handle at the maximum position.

### B7. Pressure setpoints are lost (M, data-model change)
- **Where:** inspector.rs L537-548 (Vent All), L617 ("0" button), L580 (Seal All), L692-711 (hold-to-inflate/vent); app.rs L837-843 (write-back).
- **Root cause:** `Chamber.pressure_kpa` (model/types.rs L527) holds both the **user setpoint** and the **live sealed pressure**.
- **Steps:**
  1. Keep `pressure_kpa` as the **setpoint**, which is what gets serialized.
  2. Stop writing the live value into the project at app.rs L837-843. Read live pressure from `telemetry.volumes[..].pressure_kpa` wherever the UI shows it.
  3. Check that the solver reads the sealed state from its own internal state rather than from `project.chambers[].pressure_kpa`. Look at `update_live_parameters` in `sim/solver.rs` and `sim/gpu_solver.rs`.
  4. Make "Vent All", "0" and "Seal All" discrete undoable actions (`commit_history = true`).
  5. Hold-to-inflate/vent must **not** change the setpoint. Show the live pressure next to the setpoint slider: "Set 20.0 kPa · Live 18.7 kPa".
  6. Rename the "0" button to "Vent", with a tooltip.
- **Risk:** sealed-chamber behavior in the tests (`verify_*` in tests.rs). Run the full suite.
- **Done when:**
  - holding Inflate, then releasing, then Ctrl+Z restores the setpoint
  - a saved file contains the setpoint, not the transient live value
  - tests pass.

### B8. File workflow: Save, Open, dirty prompts, title (M)
- **Where:** app.rs L430-541.
- **Steps:**
  1. Add `current_path: Option<PathBuf>` to `InflataCadApp`.
     - Set it on Open and Save As.
     - Clear it on New or preset load.
     - "Save" writes directly when the path is set, and otherwise behaves like Save As.
  2. Shortcuts: **Ctrl+S** Save, **Ctrl+Shift+S** Save As, **Ctrl+O** Open, **Ctrl+N** New. Use `consume_shortcut` so they work even while a text field has focus, which is expected for Ctrl+S.
  3. **Unsaved-changes guard.** Add `pending_action: Option<PendingAction>` (`LoadPreset(fn)`, `OpenFile`, `New`, `Quit`). When `is_dirty`, show a modal (`egui::Modal`, or a centered `Window`) with **Save / Don't Save / Cancel**.
  4. **Window close.** In `ui()`, if `close_requested()` and `is_dirty`, send `ViewportCommand::CancelClose` and open the modal with `PendingAction::Quit`. On confirm, send `ViewportCommand::Close`.
  5. **Title:** update only when it changes: `"{file_name or project.name}{*} — InflataCAD"`.
  6. Extract `fn save_to(&mut self, path)` and `fn open_dialog(&mut self)` to remove the 3 copied save blocks (L484-499, L528-541).
  7. `rfd` dialogs block the UI thread. That's acceptable for now; note it in §13.
- **Test:** unit-test the path and dirty state machine with a fake save function if it's practical. Otherwise follow the manual QA checklist.
- **Done when:**
  - the second Ctrl+S on an already-saved project doesn't open a dialog
  - closing with unsaved edits prompts
  - the title shows `*` when dirty.

### B9. Shortcut scoping (S)
- **Where:** app.rs L333-376.
- **Steps:**
  1. Handle tool keys **1–6, Delete and F** only when `show_2d_panel`. Ideally also only when the pointer was last over the 2D panel: store `last_hovered_region` from each panel's `response.hovered()`.
  2. **Space:** use `consume_key(Modifiers::NONE, Key::Space)` so a focused button isn't also activated. Skip it when a widget has focus (`ctx.memory(|m| m.focused().is_some())`).
  3. Replace the `else if` chain with independent `consume_*` calls.
  4. Keep a single table `const SHORTCUTS: &[(&str, &str)]` and reuse it for the status bar hint and the Help window (**L1**).
- **Done when:**
  - with the 2D panel hidden, pressing "3" does nothing
  - Space with the Reset button focused only toggles play.

### B10. Grid toggle and size aren't dirty or undoable (S)
- **Where:** editor2d.rs L768-777 vs Cut Allowance L790-796.
- **Steps:** set `project_changed` and `commit_history` on change, using `drag_stopped` for the size DragValue.
- **Done when:** toggling Grid marks the file dirty and can be undone.

---

## Phase 2: Layout and information architecture

### L1. Menu structure and Help (M)
- **Where:** app.rs top bar L402-677.
- **Steps:**
  1. Replace the ad-hoc buttons with an `egui::MenuBar` containing:
     - **File:** New (Ctrl+N), Open… (Ctrl+O), Open Recent ▸ (needs **L4**), Save (Ctrl+S), Save As… (Ctrl+Shift+S), Export SVG…, Export DXF…, Quit.
     - **Edit:** Undo, Redo, Delete Piece.
     - **View:** 2D Pattern, Pattern Inspector, Sim Panel, Workspace ▸ (needs **L3**), Theme ▸ Dark/Light (needs **A1**), Reset Layout.
     - **Presets:** the existing list (move "New Blank Project" to File).
     - **Help:** Keyboard Shortcuts (F1), About.
  2. Show shortcut text in menu items with `Button::shortcut_text`.
  3. **Keyboard Shortcuts window:** a 2-column grid generated from the `SHORTCUTS` table (**B9**).
  4. Keep a slim toolbar row: project name field, Undo/Redo icons, Play/Pause, Step, Reset, Quality, CPU/GPU.
- **Done when:** every action in the current top bar can be reached from a menu, and F1 opens the shortcut list.

### L2. Top bar telemetry and tooltips (S)
- **Where:** app.rs L560-675.
- **Steps:**
  - Shorten the right-side telemetry to `GPU · 0.98× · 3.1 ms`. Keep the full text in the existing tooltip.
  - Show `—` instead of the fake "99.9×" when `last_step_ms < 0.05` (L636-640; also inspector L409).
  - Tooltips:
    - **Step:** "Advance one 16.7 ms frame".
    - **Reset:** "Restore the initial (flat/posed) state; keeps the design".
    - **Quality:** "Substeps × solver iterations per frame. Higher = stiffer & more accurate, slower".
    - **GPU/CPU:** add "Switching restarts the simulation".
  - Put the quality numbers in the tooltip, not the item label.
- **Done when:** the top bar fits on a single row at the minimum window width of 960 px.

### L3. Workspace layouts (M)
- **Problem:** the panels are 455 + 285 + 310 px (app.rs L713, 745, 784), leaving about 390 px for 3D on a 1440 px window.
- **Steps:**
  1. Add `enum Workspace { Pattern, Simulate, Split }`, selected with a segmented control at the left of the toolbar or from View ▸ Workspace.
     - **Pattern:** the 2D editor fills the left and centre and the pattern inspector sits on the right. The 3D view either becomes a small preview (resizable `Panel::bottom` or right) or is hidden.
     - **Simulate:** 3D in the centre and the sim panel on the right. The 2D panels are hidden, with a compact piece list available in the sim panel.
     - **Split:** today's layout, but with the pattern inspector stacked **under** the 2D canvas (`Panel::bottom` inside the left panel) instead of in a second left column.
  2. Shortcuts: Ctrl+1/2/3.
  3. Use different panel ids per workspace so egui remembers each workspace's sizes separately.
- **Open decision:** whether the 3D preview should exist in Pattern mode (§12).
- **Done when:** on a 1366×768 screen, the Simulate workspace gives the 3D view ≥ 1000 px of width.

### L4. Remember settings between sessions (M)
- **Steps:**
  1. Enable the eframe feature `persistence` in Cargo.toml.
  2. Add `#[derive(Serialize, Deserialize)] struct UiPrefs { workspace, show_*, sim_quality, color_mode, show_wireframe, show_seams, theme_dark, colormap, recent_files: Vec<PathBuf> (max 10), editor_snap_to_center, show_stitch_links }`.
  3. Load it in `InflataCadApp::new` from `cc.storage`, and save it in `App::save`.
  4. Add the File ▸ Open Recent submenu and drop entries whose files no longer exist.
  5. **Don't persist the project itself**; the user saves that explicitly. Optionally add autosave-to-temp later (§13).
- **Done when:** after a restart, the layout, toggles and recent files come back.

### L5. Sim panel: collapsible sections and a pinned status strip (M)
- **Where:** inspector.rs `render_sim_inspector_panel` L113-196 and `render_simulate_tab` L257+. The headings are at L272, 516, 786, 848, 1063 and 1228.
- **Steps:**
  1. Above the `ScrollArea` (L175), add a **pinned status strip** in a 2×2 grid: Safety factor (with a level icon), Pmax, Bend angle and RTF. Show a full-width red banner when `will_break` (L274).
  2. Turn each `ui.heading` into `egui::CollapsingHeader::new(..).id_salt(..).default_open(..)`. egui remembers the open state.
  3. New order:
     1. Status & Telemetry
     2. Chambers & Valves
     3. Loads (weights, gravity, floor, press plate)
     4. Material
     5. Mesh & Solver
     6. Visibility
  4. Show a one-line summary in each collapsed header, e.g. "Material — Denim 12 oz (modified)".
- **Done when:** with every section collapsed, the panel fits without scrolling, and the status strip stays visible while scrolling.

### L6. Remove duplicate controls and move misplaced ones (S–M)
- **Steps:**
  1. Delete the color mode, wireframe, seams and X-ray controls from inspector.rs L786-798. The viewport toolbar is the only place for them. Keep chamber/piece visibility (L799-844) under "Visibility".
  2. Move **Strain Scale Max** (inspector L983) into the viewport legend. Clicking the legend's max label opens a DragValue popup. This is part of **V4**; until then, place it directly under the color-mode controls.
  3. Move **3D Starting Placement** (`render_piece_3d_pose_section`, inspector L3151-3645) out of the pattern panel into the sim panel. Show it as a section "Piece Pose" that is visible when Pose 3D mode is on or a piece is selected. The doc comment at L73 promises this panel has no 3D content.
- **Done when:** each control exists in exactly one place.

### L7. Pattern inspector structure (M)
- **Where:** inspector.rs `render_pattern_tab` L1404+. Seams heading at L2940, Selected Piece L1460-2935, export L1897-1926, global allowance L1762.
- **Steps:**
  1. Use three `CollapsingHeader` peers in this order:
     - **Pieces** (list, visibility, add)
     - **Selected Piece** (split internally into sub-sections: Geometry, Chambers, Cutouts, Symmetry, Seam Allowance, Internal Lines)
     - **Seams**
  2. Seams header badge: `Seams (12 · ⚠ 2 mismatched)`. "Mismatched" means `|Δ| > 0.5 cm`, using the same logic as L3005.
  3. **Remove the export buttons** from both the inspector (L1897-1926) and the 2D toolbar (editor2d L874-909). They belong in the File menu only.
  4. Move the **global** default seam allowance into a small "Project" section at the top of the pattern inspector, together with grid size and global seam-length lock.
- **Done when:** the Seams section is reachable without scrolling past the piece details, and there are no export buttons outside the File menu.

### L8. Labels, units and jargon (S–M, mostly mechanical)
- **Steps:** a checklist pass across inspector.rs.
  - Remove the spec codes "(K4)" L1100, "(P3)" L1629 and "(P6)" L2038.
  - Expand or explain these labels:
    - "Regul." (L626) → "Regulated"
    - "(3-w)" (L2983) → "3-way"
    - "Δ1.2" (L3007) → "Δ 1.2 cm"
    - "Off:/Ctr:/R:" (L3416, 3563, 3576) → "Offset / Center / Radius"
    - "PV=nRT" (L572): keep it in the tooltip only
    - "True-Time Dynamics (30× Mass, 2× Substeps)" (L1175): short label plus a tooltip
  - **SF tooltip** (L285): "Safety factor = break strength ÷ peak tension. Below 1.0 means failure is predicted."
  - Add tooltips to Warp Stiffness, Cloth Break, Seam Break (L934-966) and Bending Factor (L1028). Give the grain slider (L1969) a label.
  - Mesh presets (L1075-1081): use `selectable_label(current == v, "1.0 cm")`, with a triangle-count estimate in the tooltip.
  - Suffix spacing: everything uses `" cm"` (L3302, 3410, 3548, 3560).
  - Use a 2-column `Grid` for any form row that currently mixes left labels with `.text()` right labels (L555, 729, 890, 1066, 1216).
  - Overlap %: compute it against the smaller chamber's volume, not `volumes[1]` (L323-327), and say which in the tooltip.
  - Chamber volume list (L312-320): replace the ragged wrapped text with a `Grid` table of ● | Name | V (L) | P (kPa) | Sealed.
- **Done when:** grep finds no `(K4)|(P3)|(P6)`, and every DragValue or Slider has a unit or a label.

### L9. Warnings for invalid states (M)
- **Steps:** add `fn validate_project(&InflatableProject) -> Vec<Issue { severity, msg, target: IssueTarget }>` in `model/` as pure, testable code. It should detect:
  - a piece whose inner chamber equals its outer chamber (inspector L1533-1541)
  - a chamber with no pieces
  - a weight on a missing piece (L1336 "Unknown")
  - a seam member referencing a missing piece (L3039 "?")
  - a seam length mismatch > 0.5 cm
  - a seam with fewer than 2 members.

  Show the result in a "⚠ N issues" button in the status bar. It opens a list, and clicking an issue selects the piece or seam. Also show inline ⚠ icons next to the affected rows. Add `on_disabled_hover_text` to every disabled button, starting with "+ Mount" (L1232).
- **Test:** unit tests for `validate_project` using crafted projects.
- **Done when:** each listed condition produces an issue, and clicking it navigates to the problem.

### L10. Destructive actions (S)
- **Steps:**
  - **Delete Piece** (inspector L2896-2928, app.rs L289-325): one shared function. Its status message lists everything removed: "Deleted 'Upper Tube' (2 seams, 1 weight removed) — Ctrl+Z to undo".
  - **× buttons:** give each one a tooltip, add `ui.add_space(8.0)` between × and neighbouring controls (chamber × next to Vent L613-617, seam × next to Lock L3016-3019, member × L3063), and color it with `palette.err` on hover.
  - **Material preset** (L858): show "(modified)" next to the combo when values differ from the preset. If modified, ask before replacing (small modal) or rely on undo plus the status message.
- **Done when:** no destructive action happens without either confirmation or an undo-hint message.

---

## Phase 3: 2D pattern editor

> [!TIP]
> Do **E0** first. Every other E-task edits the giant function, and splitting it first avoids merge conflicts and the copy-paste drift that caused B2.

### E0. Split `render_pattern_editor_2d` (L)
- **Where:** editor2d.rs L684-3336.
- **Steps:**
  1. Convert the file into a module folder:
     ```
     src/ui/editor2d/
       mod.rs        // PatternEditorState, render_pattern_editor_2d (orchestrator, < 150 lines)
       toolbar.rs    // tool strip + settings row
       canvas.rs     // transforms (world<->screen), grid, zoom/pan
       paint.rs      // pieces, seams, labels, pills, guides
       hit_test.rs   // vertex/edge/handle/weight picking (one pass per frame, cached)
       snap.rs       // apply_snap (from F4)
       actions.rs    // finish_internal_line, commit_pending_seam, delete_vertex, ...
       tools/{select.rs, split.rs, curve.rs, line.rs, sew.rs, weight.rs}
     ```
  2. Introduce `struct CanvasCtx { rect, pan, zoom, painter, palette }` and pass it around.
  3. Pure moves only, with no behavior changes. Keep each commit compiling.
- **Done when:**
  - no function in the folder exceeds about 300 lines
  - behavior matches the baseline screenshots from **F0**
  - tests pass.

### E1. Tool strip redesign (M)
- **Where:** toolbar rows at editor2d L700-910.
- **Steps:**
  1. **Row 1, tool strip:** large toggle buttons showing a key badge and an icon, with the full name in the tooltip:
     - "① ⬚ Select"
     - "② ✂ Split"
     - "③ ∿ Curve"
     - "④ ╱ Sew Line" (renamed from "Int. Line")
     - "⑤ 🧵 Sew"
     - "⑥ ⚖ Weight"

     Use only glyphs the default font supports, or ship a small icon font (§12).
  2. **Row 2, insert:** an "+ Add ▾" menu with Rectangle, Circle, Lens, Half-disc and Polygon.
  3. **Row 3, settings:** grouped toggles:
     - Snap: Grid ▾ (size) · Centre lines · Vertices
     - View: Seam links · Cut allowance
     - Fit (Home)

     Rename "Mid" to "Centre snap" and "Links" to "Seam links".
  4. Move per-piece allowance controls (L814) into the inspector, since they belong to a piece.
  5. **Fixed-height contextual hint bar** (shared with **B4**). It shows one line per tool: what to do next, plus key hints such as "Enter = finish · F = flip · Esc = cancel".
- **Done when:** at the minimum panel width of 280 px the tool strip doesn't wrap, or wraps cleanly into icon-only buttons.

### E2. Cursors, hover highlight and direct vertex drag (M)
- **Where:** editor2d.rs L1810-1813 (cursor), L2260-2378 (select logic), L1795 (corner handles).
- **Steps:**
  - Cursor per tool and hover target:
    - Crosshair for Split, Curve, Sew Line and Weight
    - `Move` over a piece body
    - `Grab` over a vertex, `Grabbing` while dragging
    - `ResizeNwSe` / `ResizeNeSw` on corner handles
    - `PointingHand` over a sewable edge in Sew mode
  - Hover highlight on **any** piece (lighter stroke) and on the hovered edge or vertex.
  - Allow dragging a vertex of an unselected piece: the press selects the piece and starts a `MoveVertex` drag in the same gesture.
- **Done when:** every tool has a distinct cursor, and dragging a vertex of an unselected piece moves the vertex, not the piece.

### E3. Context menu instead of overloaded right-click (M)
- **Where:** right-click handling at editor2d L2229-2231 and L3158-3330.
- **Steps:**
  1. Keep **right-drag = pan**, using egui's drag threshold to tell a drag from a click.
  2. A right-**click** opens `response.context_menu`. Its items depend on what was hit:
     - **Vertex:** Delete vertex · Convert to curve/corner
     - **Edge:** Split at midpoint · Split here · Toggle seam allowance (disabled with a reason if allowance is hidden; see **B5**) · Start seam from this edge
     - **Piece:** Duplicate · Mirror copy · Delete piece · Fit to piece
     - **Line tool, drawing:** Finish line · Cancel
     - **Sew tool, edges queued:** Create seam · Flip last · Clear queue
  3. Keep Shift+right-click split as an accelerator and document it in the menu label.
- **Done when:** nothing destructive happens on right-click without a visible menu item being chosen.

### E4. Snapping overhaul (M–L)
- **Where:** snap code (F4 `apply_snap`), grid draw L1141-1149, aspect resize L2708-2720, Alt at L2715.
- **Steps:**
  1. **Snap in world coordinates:** `world = piece.offset + local` → snap `world` → `local = world - offset`. Then snapped points land on the visible grid even for off-grid pieces.
  2. **Show the snap step.**
     - When snap is on, draw dots at snap points if they are at least 8 px apart; otherwise draw nothing extra.
     - Label the active step in the hint bar: "Snap 1 cm".
  3. **New snap targets**, applied in priority order:
     1. vertices or endpoints of **all** pieces
     2. edge midpoints
     3. centre lines (existing)
     4. grid

     Use a 10 px screen-space radius and show the tag in the live readout ("VERTEX", "MID", "GRID").
  4. **Locked-aspect resize** (L2708-2720): snap the *dominant* dimension, then derive the other from the aspect ratio. Don't average two separately snapped factors.
  5. **Modifier remap:**
     - **Ctrl** = free aspect while resizing (was Alt, which Linux window managers take)
     - **Shift** = bypass snap (unchanged)

     Update the README controls table and the `SHORTCUTS` table.
- **Test:** unit tests for `apply_snap`: world-grid snap with an off-grid offset, vertex priority over grid, and the bypass flag.
- **Done when:** the unit tests pass and Alt is no longer used anywhere.

### E5. Multi-select and box select (L)
- **Problem:** selection is a single `Option<String>` (`selected_piece_id`), threaded through app.rs, the inspector and the viewport.
- **Steps:**
  1. Introduce `struct Selection { pieces: IndexSet<String>, primary: Option<String> }`. Use `Vec` if you'd rather not add a dependency.
  2. Keep `primary` for inspector compatibility. A helper `selection.primary()` replaces `selected_piece_id` reads.
  3. **Input:**
     - Shift-click toggles a piece in the selection.
     - Shift+left-drag on empty canvas draws a selection box.
     - Plain left-drag on empty canvas keeps panning, unless the product owner prefers box-select there (§12).
  4. Multi-selection actions: move all (one undo entry), delete all, align (left/centre/right/top/bottom), distribute.
  5. Allow selecting weights (needed by **E9**).
- **Done when:** you can box-select 3 pieces and move them together, and one Ctrl+Z restores all three.

### E6. Keyboard behavior (S)
- **Steps:**
  - **Esc, two stages** (editor2d L146-151, `cancel_active_operations`):
    - If there is a pending sew queue, a half-drawn line or an active drag, cancel it and stay in the tool.
    - Otherwise switch to Select.
    - Split the function into `cancel_pending()` and `reset_tool()`.
  - **Fit:** Home (and Ctrl+0). F stays as flip in Sew mode only.
  - **Delete/Backspace:** if a vertex is hovered or selected, delete the vertex. Otherwise delete the selected piece(s) (via the shared **L10** function).
  - **Switching tools with pending work:** auto-cancel it with an info status ("Sew queue cleared"), or keep it and show a "pending" badge on the tool button. Recommended: cancel.
- **Done when:** each of these behaviors is covered by the manual QA list (§11).

### E7. Smart placement of new shapes (S)
- **Where:** editor2d L721-757 (fixed (20,20), (30,30)).
- **Steps:** place the new piece's centre at the canvas's visible centre (world coordinates). If it overlaps an existing piece's bounding box, step right by its width plus 2 cm until it doesn't. Select the new piece. If it falls outside the view, pan to it.
- **Done when:** adding 5 rectangles in a row produces 5 non-overlapping, visible, selected-in-turn pieces.

### E8. On-canvas readability (M)
- **Steps:**
  - **Units:** side lengths (L1437-1439) get `" cm"` like internal lines (L1506). The live drag readout adds Δx, Δy and, for edges, the angle.
  - **Level of detail:** hide piece names and subtitles (L1655-1672) when the piece's on-screen bounding box is under about 60 px. Abbreviate them under about 120 px.
  - **Pills:** measure text with `painter.layout_no_wrap`, size the pill to fit plus padding, and clamp it inside the canvas. Replace the fixed widths 170/124/172/240/186/138 (L2049, 2067, 2151, 2168, 2193, 2211). Stack the bottom pills vertically when they would overlap.
  - **Grid** (L1141-1149):
    - Add 50 and 100 cm steps.
    - Draw a major line every 5 or 10 minor lines, using `palette.grid_major`.
    - Raise minor-line contrast to about 1.6:1 against the background.
    - Draw the world origin axes.
  - **Zoom:** use the same limits (0.3–40 px/cm) for both scroll and fit (L181 vs L1134). Support `zoom_delta()` pinch and horizontal-scroll pan (`smooth_scroll_delta.x`).
- **Done when:** labels never overflow their pills, and the grid reads clearly from zoom 0.3 to 40.

### E9. Weight tool preview and hit priority (S)
- **Where:** editor2d L1951-1984 (line preview to copy from), L2244-2259 (weight hit-testing first).
- **Steps:**
  - Draw a ghost weight marker plus snap guides under the cursor before the click.
  - Hit-test priority in Select mode: **vertex handles → resize handles → weights → edges → piece body**.
- **Done when:** a weight placed on a vertex no longer blocks dragging that vertex.

---

## Phase 4: 3D viewport

### V1. Camera: zoom to cursor, pinch, focus (M)
- **Where:** viewport3d.rs L1918-1923 (zoom), L1892-1899 (clicks).
- **Steps:**
  1. **Zoom to cursor.** Raycast from the cursor (reuse the picking ray code near L1627). Let `hit` be the ray's hit point, or else the point at `distance` along the ray. Then:
     ```rust
     let new_d = (d * factor).clamp(min_d, max_d);
     let k = 1.0 - new_d / d;
     camera.target += (hit - camera.target) * k;
     camera.distance = new_d;
     ```
  2. **Limits:** set `min_d = 0.1 × mesh_radius` (floor 0.01 m) and `max_d = 20 × mesh_radius`. Compute `mesh_radius` at fit or rebuild and keep it in the camera.
  3. **Pinch:** multiply by `ui.input(|i| i.zoom_delta())`.
  4. **Focus:**
     - Double-click on the mesh sets `camera.target` to the hit point, animated.
     - **F** (when the 3D view is hovered) frames the selected piece, or everything if nothing is selected.
- **Done when:** you can zoom from the whole robot to a 1 cm seam detail with the point under the cursor staying put.

### V2. Orthographic mode, more views, animation, clickable triad (M)
- **Where:** `OrbitCamera` L47-145, presets L40-85 and L2161-2172, triad L2324-2357.
- **Steps:**
  1. Add `projection: Projection { Perspective, Orthographic }` to `OrbitCamera`. In `view_proj`, for ortho use `half_h = distance * tan(FOV_Y/2)`, `half_w = half_h*aspect`, and `Mat4::orthographic_rh(-half_w, half_w, -half_h, half_h, near, far)` with the same wgpu 0–1 depth convention. Toggle with a toolbar button **"Persp/Ortho"** and numpad **5**.
  2. **Presets:** add Back, Left and Bottom.
     - Numpad keys: 1 Front, 3 Right, 7 Top, Ctrl+key for the opposite view, 0 or Home for Iso.
     - Use tooltips with the key names.
     - Top uses pitch π/2 (needs the **B1** basis fix).
  3. **Animation:** `camera_anim: Option<(from, to, t0)>` with a 150 ms ease-out on yaw (shortest path), pitch, distance and target. Request a repaint while it runs.
  4. **Clickable triad:** hit-test the axis-end labels. A click snaps to that view; clicking the same axis again flips to the opposite view.
- **Done when:** Front/Top/Right in ortho show true elevations, and view changes animate.

### V3. Better Fit (S)
- **Where:** L129-144 (`fit_mesh`), L2173-2181 (toolbar Fit uses a synchronous `readback_positions()`).
- **Steps:**
  - Fit to visible pieces only, using `hidden_piece_ids` and `hidden_chamber_ids`.
  - Compute distance from FOV and aspect: `d = r / sin(min(fov_y, fov_x)/2) * 1.1`.
  - For the GPU path, use a cached AABB. Option: let the solver keep a bounding box updated in its existing async readback, or reuse the last telemetry.
- **Done when:** Fit in a narrow viewport doesn't clip the model, and it doesn't hitch on GPU.

### V4. Legend (M)
- **Where:** L2222-2321 (legend), L1247 (divider orange), L1258/1328 (hidden factors), L1330-1342 (seam coloring).
- **Steps:**
  1. Ticks at 0, 25, 50, 75 and 100 % of max, **all with units**.
  2. A ▲ over-range cap at the top when the live max exceeds the scale.
  3. A marker at the live peak value, from telemetry.
  4. Click the max label to edit **Strain Scale Max** (moved here from **L6**), plus an "Auto" toggle.
  5. **Chamber mode legend:** a swatch list of chamber colors and names plus "Divider wall".
  6. **Seams in Strain mode:** a second thin bar titled "Seams: % of break (12 N/cm)". In Tension mode, show the 0.65×/0.8× factors in the tooltip, or remove them.
  7. When the viewport is ≤ 260 px wide, collapse the legend into a compact horizontal bar instead of hiding it.
- **Done when:** every color mode has a legend that fully explains its colors, with units.

### V5. Gizmo usability (M–L)
- **Where:** L1506 (axis param returns None), L1524-1531 and L2081 (disabled rings), L1747 and L1777-1781 (press position), L1826-1863 (drag), L2035-2039 (draw position), L2075 (center dot), L2113-2146 (pill and cursor).
- **Steps:**
  - **Cursor:** `Grab` on hover, `Grabbing` while dragging, `Move` while panning.
  - **Draw at the live position:** use `pivot + axis*delta` for moves and the current angle for rotates.
  - **Hit-test from the press origin:** use `i.pointer.press_origin()`.
  - **Ctrl snapping:** 0.5 cm for moves, 15° for rotates. Show the snapped value in the pill.
  - **Cancel:** Esc or right-click during a drag restores `pre_drag_snapshot` and ends the drag without a history entry.
  - **Numeric entry:** clicking the pill opens a small `Area` with X/Y/Z DragValues (and angle). Commit on Enter.
  - **Degenerate axes:** fade handles whose axis is within about 10° of the view direction and skip them in hit-testing.
  - **Disabled rotate rings:** draw them grey, with the hover text "Cylinder pieces rotate about Y only".
  - **Centre dot (L2075):** dragging it moves freely in the plane facing the camera.
- **Done when:** every listed behavior works, with exactly one undo entry per drag and none for a cancelled drag.

### V6. Selection feedback (M)
- **Where:** L1627-1641 (picking uses `init_positions`), L1892-1899.
- **Steps:**
  - **Outline the selected piece.** Draw its boundary edges as a 2–3 px highlighted line. Use expanded quads, or an extra LineList with a depth bias, drawn after the mesh.
  - **Hover pre-highlight:** a fainter outline on the piece under the cursor, raycast at most once per frame.
  - **Click empty space to deselect.** Clicking a piece in normal (non-pose) mode selects it, keeping the 2D view and inspector in sync.
  - **Pick against current positions:** the GPU path needs the last readback; reuse the async telemetry readback if available.
- **Done when:** the selection is visible without Pose mode, and selecting in 3D also selects in 2D.

### V7. Pose-drag performance and reset warning (M)
- **Where:** L1834 and L1865 (`rebuild_mesh = true` on every move), app.rs L891-901, toolbar L2197-2204.
- **Steps:**
  - During a pose drag, apply a **render-only transform** to the selected piece's vertices: a model matrix per piece, or CPU-transformed preview vertices. Set `rebuild_mesh` **only on release**.
  - Tooltip on the "Pose 3D" toggle: "Edit starting positions. Entering this mode resets the simulation."
  - Optionally show a one-time info toast.
- **Done when:** dragging the gizmo stays at ≥ 50 fps on the Knee preset.

### V8. Scene, overlays and visual quality (M–L)
- **Where:** grid L1132-1138, lights L210-212, background L1927, wire color L203, X-ray depth L493, plate pill L2361-2364, weight badges L2005-2011.
- **Steps:**
  1. **Adaptive floor grid:**
     - Spacing of 1, 5, 10 or 50 cm based on camera distance, with major/minor lines.
     - Red X and blue Z lines through the origin, fading with distance.
     - A "Grid 1 cm" label next to the triad.
  2. **Lighting:**
     - Add a key light that follows the camera, and keep the world-space fill lights.
     - Add a subtle vertical background gradient: a full-screen triangle in the existing pass, or `painter.rect` with a mesh gradient behind the callback.
  3. **Contact cue:** a soft blob shadow on the floor plane under the mesh's bounding box (an alpha-textured quad). Make the floor-on and floor-off states clearly different.
  4. **X-ray:** use a lighter wire color with alpha around 0.35 (`palette`). Sort triangles back-to-front each frame for the CPU path, or use a two-pass approach (back faces, then front faces) or weighted-blended OIT on GPU. A two-pass approach is likely enough.
  5. **Overlay collisions:** using the rects stored in **B3**, place the plate-height pill under the legend in the bottom-left stack. Keep weight badges out of the toolbar, legend and triad rects. Badge text should be at least 11 px.
- **Done when:** there are no overlapping overlays at a viewport width of 600 px, and X-ray mode shows no obvious ordering artifacts on the Knee preset.

---

## Phase 5: Visual system and accessibility

### A1. Move all colors to the theme and add a light theme (M–L, needs F2)
- **Steps:**
  1. Replace every `Color32::from_rgb` in `src/ui/` with palette fields, file by file, one PR per file.
     - The 2D editor fakes transparency by reusing the background color (editor2d L1065, 1266, 1318). Replace that with real alpha (`Color32::from_rgba_unmultiplied`).
  2. **Fix the yellow overload.** Today yellow means six things (editor2d L1390, 1392, 1539, 2028, 1701). Use:
     - **pending sew:** dashed amber with an animated dash offset
     - **highlighted seam:** solid cyan with a glow (wider translucent underlay)
     - **curve vertex:** violet diamond
     - **weight:** orange
     - **selected notch:** white
  3. View ▸ Theme ▸ Dark/Light, persisted via **L4**. Also review the 3D clear color and grid per theme.
- **Done when:** `grep -c "from_rgb" src/ui/*.rs` returns 0 outside `theme.rs`, and the light theme is usable (text contrast ≥ 4.5:1).

### A2. Don't rely on color alone (S)
- **Steps:** for safety factor, overlap, intersections, RTF and lift (inspector L274-418, L1368), add an icon and a word next to the color:
  - "✔ OK" for SF ≥ 2
  - "⚠ Low" for 1 ≤ SF < 2
  - "✖ Fail" for SF < 1

  `will_break` becomes the pinned red banner (**L5**).
- **Done when:** a grayscale screenshot still communicates every status.

### A3. Colormaps (S–M)
- **Where:** colormap.rs L28-36.
- **Steps:**
  - Add **viridis**, **cividis** and **turbo** as 256-entry lookup tables, or polynomial approximations.
  - Add a "Colormap" dropdown to the legend, persisted via **L4**.
  - Default: **turbo** for strain/tension (familiar to engineers), with viridis/cividis offered for color-blind users. Final choice in §12.
  - Make the GPU shader read the same table: a uniform array or a 256×1 texture. Check where `color_mode` is consumed in the WGSL in viewport3d.rs and gpu_solver.rs.
  - `parse_hex_rgb` (L14) should return an `Option`. Callers fall back visibly (e.g. magenta) and log a warning.
- **Done when:** the CPU and GPU paths render identical colors for the same value.

### A4. Text sizes and sparklines (S–M)
- **Steps:**
  - In `theme::apply`, set `TextStyle::Small` to at least 11 px. Replace hard-coded painter font sizes (8.5, 9.5 and 10 px in editor2d, viewport3d and inspector L500, L507) with `theme::font_small()` (≥ 11 px), which scales with `pixels_per_point`.
  - **Sparklines** (inspector L451-509):
    - Height about 60 px.
    - Label "Pmax (kPa)" and "Bend (°)", and print each trace's min and max at the axis ends.
    - Bottom label "last 4 s", derived from the actual dt rather than "240 steps".
    - Fix the comment.
    - Consider `egui_plot` if a dependency is acceptable (§12).
- **Done when:** no text in the UI renders below 11 px at a scale factor of 1.0.

### A5. Keyboard valve control, click targets, editable-field affordance (S)
- **Steps:**
  - **Valves:** while the 3D view or sim panel is hovered, holding **Q** inflates and **A** vents the selected chamber. The chamber picker cycles with Tab or [ ].
    - The Inflate/Vent buttons get a filled "active" style while the valve is open (inspector L690-711).
  - **Bigger targets:** replace `small_button("×")` with buttons at least 18×18 px. The anchor toggles ■/● (L2344) become labelled checkboxes or icon buttons with tooltips.
  - **Name fields:** frameless TextEdits (L604-608, L1289) show a frame on hover and a ✎ hint.
- **Done when:** a chamber can be inflated and vented using only the keyboard.

---

## Phase 6: Performance and code-structure cleanup

### C1. Lazy undo snapshot (M)
- **Where:** app.rs L699 (`pre_edit_snapshot = self.project.clone()` on every frame).
- **Steps:** each panel already knows when it's about to mutate. Change panels to capture `snapshot = project.clone()` **only on the first mutation in a frame**, using a helper `fn begin_edit(&mut self, project: &InflatableProject)` on a shared `EditCtx`. They return it in `UiOutcome.history_snapshot`. Delete the per-frame clone.
- **Done when:** profiling a still frame shows no `InflatableProject::clone`, and undo granularity is unchanged.

### C2. Cache derived geometry by project revision (M)
- **Steps:**
  1. Add `revision: u64` to the app and increment it whenever `project_changed`.
  2. Cache per revision:
     - the piece and seam lookup HashMaps (editor2d L1177-1209)
     - `compute_piece_cut_outline` for each piece (L1243)
     - `get_boundary_sides` per member (L1825)
  3. Hit-test edges once per frame (currently twice, L1214 and L2902).
  4. Avoid `state.drag.clone()` on every frame (L2389): borrow, or use `Option::take` and put it back.
  5. Drag paths (L2475-2736) that call `propagate_*` on a full project clone every frame should mutate in place, or throttle to every N ms while dragging and run fully on release.
- **Done when:** on a 30-piece pattern, a still frame and a drag frame stay under 4 ms of UI CPU time, measured with the `puffin` feature or `Instant` logs.

### C3. CPU viewport caching (S–M)
- **Where:** viewport3d.rs L1932, L1947, L1971.
- **Steps:** cache `build_cpu_geometry` output, grid lines and the sorted visibility set, keyed by `(mesh_gen, step_count, color_mode, visibility hash)`. Re-upload only when the key changes.
- **Done when:** a paused CPU sim shows no per-frame geometry rebuild.

---

## 10. Dependencies and suggested order

```mermaid
flowchart TD
    F0["F0 Baseline"] --> F1["F1 UiOutcome"]
    F0 --> F2["F2 theme.rs"]
    F0 --> F3["F3 StatusMsg"]
    F0 --> F4["F4 Editor helpers"]
    F4 --> B2["B2 Symmetry fix"]
    F0 --> B1["B1 Pan fix"]
    F0 --> B3["B3 HUD rect"]
    F0 --> B4["B4 Canvas jump"]
    F0 --> B6["B6 Slider ranges"]
    F0 --> B7["B7 Setpoints"]
    F3 --> B8["B8 File workflow"]
    F0 --> B9["B9 Shortcut scope"]
    B8 --> L1["L1 Menus + Help"]
    B9 --> L1
    L1 --> L3["L3 Workspaces"]
    L3 --> L4["L4 Persistence"]
    F1 --> L5["L5 Sim panel sections"]
    L5 --> L6["L6 De-duplicate"]
    L1 --> L7["L7 Pattern inspector"]
    F3 --> L9["L9 Validation"]
    F4 --> E0["E0 Split editor2d"]
    E0 --> E1["E1 Tool strip"]
    E0 --> E2["E2 Cursors/hover"]
    E0 --> E3["E3 Context menu"]
    E0 --> E4["E4 Snapping"]
    E0 --> E5["E5 Multi-select"]
    B1 --> V2["V2 Ortho/presets"]
    B3 --> V8["V8 Scene/overlays"]
    L6 --> V4["V4 Legend"]
    V1["V1 Zoom/focus"] --> V2
    F2 --> A1["A1 Theme migration"]
    A1 --> A3["A3 Colormaps"]
    F1 --> C1["C1 Lazy snapshot"]
    E0 --> C2["C2 Geometry cache"]
```

**Suggested sprints** (one developer):

| Sprint | Tasks | Outcome |
|---|---|---|
| 1 | F0–F4, B1–B10 | Correctness, safe file handling, foundations |
| 2 | L1, L2, L5, L6, L8, L10, A2 | Clean menus and panels; status readable at a glance |
| 3 | E0, E1, E2, E3, E6, E7 | Discoverable 2D editing |
| 4 | E4, E8, E9, V1, V2, V3 | Precise snapping and a proper 3D camera |
| 5 | V4, V5, V6, V7, L7, L9 | Legend, gizmo, selection, validation |
| 6 | F2→A1, A3, A4, A5, L3, L4, V8, C1–C3 | Visual polish, light theme, layouts, performance |
| later | E5 (multi-select) | Large change across modules; schedule separately |

---

## 11. Manual QA checklist (run at the end of each sprint)

- [ ] Load each preset and each `samples/*.json`. Nothing panics, and the 2D and 3D views fit.
- [ ] **2D:**
  - [ ] Each tool (1–6) shows the right cursor and hint.
  - [ ] Switching tools doesn't move the canvas.
  - [ ] Esc behaves in two stages.
  - [ ] Right-click opens a context menu.
  - [ ] Snapping lands on visible grid lines and vertices.
- [ ] **Symmetric pair:** edit one piece (vertex drag, internal line via button, Enter and right-click). The mirror follows each time.
- [ ] **Undo/redo:**
  - [ ] Every drag is one step.
  - [ ] Valve hold doesn't change the setpoint.
  - [ ] Vent All can be undone.
- [ ] **File workflow:**
  - [ ] Save, then Save again, writes silently.
  - [ ] Edit, then load a preset, prompts.
  - [ ] Edit, then close the window, prompts.
  - [ ] The title shows `*`.
- [ ] **3D:**
  - [ ] Pan keeps the model under the cursor in Iso, Front and Top.
  - [ ] Zoom-to-cursor reaches seam-level detail.
  - [ ] Ortho Front/Top are correct.
  - [ ] The triad is clickable.
  - [ ] The legend has units and ticks in every mode.
- [ ] **Gizmo:**
  - [ ] It follows the piece.
  - [ ] Ctrl snaps.
  - [ ] Esc cancels with no undo entry.
  - [ ] The frame rate stays smooth.
- [ ] **Narrow window** (960×600): nothing overlaps, and the toolbars wrap or shrink cleanly.
- [ ] **Light theme** (after A1): all text readable, and a grayscale screenshot still conveys every status.
- [ ] `cargo clippy --all-targets` shows no new warnings, and `cargo test --release -- --test-threads=1` passes.

---

## 12. Open decisions (need product-owner input)

| # | Question | Default if no answer |
|---|---|---|
| D1 | Slider ranges for reservoir, chamber pressure and weight (B6) | 0–1000 kPa (log), 0–250 kPa, 0–200 kg (log) |
| D2 | Workspace layouts: is a 3D preview needed in "Pattern" mode? (L3) | Yes, as a collapsible bottom panel |
| D3 | Plain left-drag on empty 2D canvas: pan or box-select? (E5) | Keep pan; Shift+drag box-selects |
| D4 | Free-aspect resize modifier: Ctrl instead of Alt (E4) | Ctrl |
| D5 | Default colormap (A3) | Turbo, with viridis/cividis selectable |
| D6 | Confirm dialogs vs undo-only for destructive actions (L10) | Undo plus a descriptive status message; confirm only for unsaved-changes and material overwrite |
| D7 | New dependencies allowed? (`egui_plot`, an icon font, `indexmap`) | Allowed if small and compatible with egui 0.37 |
| D8 | Should `Chamber.pressure_kpa` semantics change trigger a project `version` bump? (B7) | No; the meaning (setpoint) stays the same, only the runtime write-back is removed |

---

## 13. Out of scope / future

- Asynchronous file dialogs (rfd `AsyncFileDialog`), so the sim doesn't freeze during dialogs.
- Autosave and crash recovery.
- Localization.
- Automated UI testing with `egui_kittest` snapshot tests. This is worth considering after A1 stabilizes colors.
- Touch and tablet input.

---

## 14. Handoff notes

- The original review, with rationale for each item, is in [ui_review.md](UI_REVIEW.md).
- Requirements context is in `.agents/Inflatable Pattern Simulator — Requirements.md`. Requirement IDs (P1–P6, W1–W5, C1–C4, K1–K5, R1–R3, S1) must keep working. **B7, B8 and L9 directly affect C3/C4 (pressures) and S1 (saving).**
- The highest-risk tasks are **B7** (sealed-pressure semantics touch the solver), **E0** (a large refactor) and **E5** (selection model across modules). Give each its own PR and run the full test suite.
