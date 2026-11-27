# InflataCAD UI Review and Proposed Improvements

**Scope:** I read all of `src/ui/` from the source: [app.rs](../src/ui/app.rs), [editor2d.rs](../src/ui/editor2d.rs), [inspector.rs](../src/ui/inspector.rs), [viewport3d.rs](../src/ui/viewport3d.rs) and [colormap.rs](../src/ui/colormap.rs).

> [!NOTE]
> This is a static review of the code. I didn't run the app or take screenshots: the session is on Wayland and no screenshot tool is available. I checked the most important findings (P0) against the code by hand.

## Overall impression

The tool is capable and has good basics:
- Undo takes one snapshot per drag.
- Live parameter updates are kept separate from mesh rebuilds.
- Tooltips are good, and empty states show hints.
- Sew-direction arrows, dashed cut lines and notches are drawn.
- 4× MSAA rendering is used.

The main problems fall into four groups:
1. **Too much in too little space.** Three side panels add up to about 1050 px, so the 3D view is squeezed on laptop screens.
2. **Inconsistent interactions.** The code is copied in several places, so the same action behaves differently depending on how you trigger it.
3. **Weak feedback.** All messages go to one gray status line, and some states are shown by color only.
4. **No visual system.** About 200 colors are hard-coded, much of the text is small, and only a dark theme exists.

---

## P0: Bugs and inconsistencies (fix first)

| # | Issue | Where | Fix |
|---|---|---|---|
| 1 | **3D pan is broken when the camera is tilted.** `right` uses yaw only and `up` is always the world Y axis. In Top view, a vertical drag moves along the view direction, so the view barely moves. | [viewport3d.rs:1908-1917](../src/ui/viewport3d.rs#L1908-L1917) | Use the camera's right/up vectors, scaled by `2·d·tan(fov/2)/rect.height()` per pixel so the model stays under the cursor. |
| 2 | **Finishing an internal line skips symmetry with Enter or right-click.** The button calls `propagate_symmetry`; Enter and right-click don't. | [editor2d.rs:1087-1097](../src/ui/editor2d.rs#L1087-L1097) vs [1010-1020](../src/ui/editor2d.rs#L1010-L1020) | Use one `finish_internal_line()` helper. Do the same for seam creation, which is copied 3 times (E:963, 1100, 3179). |
| 3 | **The 3D toolbar's click-blocking area is a fixed 740×32 px rectangle.** Clicks on the empty strip beside a short toolbar are swallowed, so you can't pick pieces or grab the gizmo there. When the toolbar wraps, its second row isn't blocked at all. | [viewport3d.rs:1724-1728](../src/ui/viewport3d.rs#L1724-L1728) | Save the toolbar's real rectangle from the previous frame (`Frame::show().response.rect`) and block clicks there instead. |
| 4 | **The 2D canvas jumps when you switch tools.** The Sew/Int. Line hint row appears or disappears, which changes `available_rect_before_wrap()`. Pan is measured from the top of the canvas, so the drawing shifts. | [editor2d.rs:1056](../src/ui/editor2d.rs#L1056), [913-1054](../src/ui/editor2d.rs#L913-L1054) | Give the hint row a fixed height, or draw the hints over the canvas. |
| 5 | **Right-clicking an edge toggles its seam allowance even while allowance display is off**, so the change is invisible. | [editor2d.rs:3276-3302](../src/ui/editor2d.rs#L3276-L3302) | Only allow it when allowance display is on, or show a status hint. |
| 6 | **Slider ranges don't match the input limits.** Reservoir: slider 20–500, limit 1000. Chamber pressure: 0–80 vs 250. Weight: 0–25 vs 200. A typed value above the slider maximum leaves the handle stuck at the end. | [inspector.rs:557-564](../src/ui/inspector.rs#L557-L564), [666-672](../src/ui/inspector.rs#L666-L672), [1317-1325](../src/ui/inspector.rs#L1317-L1325) | Use one range per value, or `DragValue::range()`. |
| 7 | **Pressure setpoints are lost with no undo.** "Vent All" and "0" wipe them. Holding Inflate/Vent overwrites the setpoint and switches the chamber to Sealed. | [inspector.rs:537-548, 617, 692-711](../src/ui/inspector.rs#L537-L548) | Store the live pressure separately from the user's setpoint, or make these actions undoable. |
| 8 | **The "Save" button always opens the Save As dialog.** The app never remembers the current file path. There's no Ctrl+S or Ctrl+O, and no warning about unsaved changes when loading a preset or file, or closing the window. | [app.rs:528-541](../src/ui/app.rs#L528-L541), [430-458](../src/ui/app.rs#L430-L458) | Add `current_path: Option<PathBuf>`, Ctrl+S / Ctrl+Shift+S / Ctrl+O, a "Discard unsaved changes?" dialog, and close handling via `ViewportCommand::CancelClose`. |
| 9 | **Keys 1–6 switch 2D tools even when the 2D panel is hidden or the mouse is over the 3D view.** Space toggles Play/Pause, and it can also press whichever button has keyboard focus. | [app.rs:346-362](../src/ui/app.rs#L346-L362) | Only handle tool keys when the 2D panel is visible (ideally only when hovered). Use `consume_key` for Space. |

---

## P1: Layout and information architecture

### App shell ([app.rs](../src/ui/app.rs))
- **Panel budget.** The panels are 455 + 285 + 310 px, which leaves about 390 px for the 3D view on a 1440 px window.
  - Option A: merge the 2D editor and the pattern inspector into one left area, with the inspector stacked under the canvas or as a tab.
  - Option B: add workspace presets in the top bar, such as **Pattern** (2D big, 3D small), **Simulate** (3D big) and **Split**.
- **Remember settings between sessions.** Turn on eframe's `persistence` feature to keep panel sizes, toggles, sim quality, last file and a recent-files list.
- **Menus.**
  - Move "New Blank Project" from *Presets* to *File*.
  - Label the second menu "File" (it's currently "File ▾") to match "Presets".
  - Put Undo/Redo in an *Edit* menu and the panel toggles in a *View* menu.
  - Leave the toolbar for Play/Step/Reset and quality.
- **Show the file in the window title.** Use `ViewportCommand::Title`, e.g. `knee_v2.json* — InflataCAD`.
- **Explain the toolbar.**
  - The quality labels "18×2"… are jargon. Use "Fast (18 substeps × 2 iterations)" in a tooltip.
  - Give Step and Reset tooltips.
  - The GPU/CPU toggle quietly rebuilds the solver and throws away the sim state. Say so in its tooltip.
- **Status bar.**
  - Errors currently look exactly like successes.
  - Add a severity level (Info/Warn/Error), colored text, and an auto-fading toast for errors.
  - Keep a small message log, opened from the status bar.
- **Wrapping top bar.** The long telemetry string is right-aligned inside `horizontal_wrapped`, so it collides with the controls on narrow windows. Shorten it to `GPU · 0.98× RT · 3.1 ms`, put the details in the tooltip, or move it to the status bar.

### Sim inspector (right panel)
- **Sections don't fold.** The 6 sections are plain headings ([inspector.rs:272, 516, 786, 848, 1063, 1228](../src/ui/inspector.rs#L272)).
  - Make them `CollapsingHeader`s that remember their open state.
  - Pin a short status strip (safety factor, Pmax, bend angle, RTF) above the scroll area.
  - Suggested order: Chambers/Valves → Loads → Material → Mesh/Solver.
- **Duplicated controls.** "3D Visualization" ([inspector.rs:786-798](../src/ui/inspector.rs#L786-L798)) repeats the viewport toolbar ([viewport3d.rs:2183-2189](../src/ui/viewport3d.rs#L2183-L2189)), with different labels ("Strain %"/"Strain", "Wireframe"/"Wire"). Keep these in the viewport only.
- **Things in the wrong panel:**
  - "Strain Scale Max" only controls the legend, so it belongs next to the legend or color mode, not in the Material grid.
  - "3D Starting Placement" ([inspector.rs:3151+](../src/ui/inspector.rs#L3151)) is in the 2D panel. Move it next to the "Pose 3D" mode.

### Pattern inspector (left panel)
- **Seams are hard to find.** They come after the very long "Selected Piece" section ([inspector.rs:2940](../src/ui/inspector.rs#L2940)). Make **Pieces / Selected Piece / Seams** three foldable sections at the same level, and add a header badge such as "Seams (12 · 2 mismatched)".
- **Export is duplicated** in the 2D toolbar ([editor2d.rs:874-909](../src/ui/editor2d.rs#L874-L909)) and in the per-piece inspector ([inspector.rs:1897-1926](../src/ui/inspector.rs#L1897-L1926)), but it exports the whole project. Keep it in the File menu only. The global seam allowance should likewise sit at project level, not inside the per-piece UI.
- **Labels are placed inconsistently**: some on the left, some on the right via `.text()`. Use 2-column `Grid`s everywhere, like the material grid.

---

## P1: 2D pattern editor

**Toolbar**
- Rows 1–2 mix tools, shape creation, snap/view toggles, allowance settings and export, all as wrapped text.
- Proposal: an **icon + label tool strip with visible key numbers** ("① Select ② Split …"), with a separate row for snap/grid/view settings.
- Rename the cryptic labels "Int. Line", "Mid" and "Links".

**Feedback**
- Set cursors by tool: crosshair for Split/Curve/Line/Weight, Move over pieces, and diagonal-resize on corner handles ([editor2d.rs:1810-1813](../src/ui/editor2d.rs#L1810-L1813)).
- Highlight unselected pieces on hover, and let a vertex be dragged directly instead of needing a click to select first.
- Show a preview and snap guides for the Weight tool before clicking.
- Unfinished sew queues and half-drawn lines survive tool switches. Clear them on tool change or show a "pending" badge.

**Right-click**
- Right-click currently does six different things (pan, delete vertex, toggle allowance, split, finish line, create seam), and none of them are visible in advance.
- Replace this with `response.context_menu(...)` listing explicit items. Keep right-drag for pan.

**Snapping**
- Snapping rounds local coordinates, so pieces with an off-grid offset snap off the visible grid. Snap in world coordinates instead, and draw snap dots when snap is on.
- Add snapping to vertices and edge endpoints across pieces; "Mid" only snaps to centre lines.
- The snap step and the visible grid step are different. Show the active snap step.
- **Alt** for free resize clashes with Linux window managers that use Alt+drag to move windows. Use Ctrl instead.

**Selection**
- Only one piece can be selected. Add Shift-click and box-select (e.g. Shift+drag on empty canvas), and allow weights to be selected.

**Keys**
- Esc currently cancels *and* switches to Select. Make the first Esc cancel and the second return to Select.
- Fit has no key, because F flips the sew direction. Add Home or Ctrl+0.
- Delete should remove the hovered vertex if there is one. When it deletes a piece, report "deleted N seams, M weights — Ctrl+Z to undo".

**Shape placement**
- "+ Add" places shapes at fixed coordinates such as (20,20), which may overlap existing pieces or land off-screen. Place them at the view centre or the next free spot.

**Labels on the canvas**
- Side lengths have no unit; give them "cm".
- Hide piece names below a minimum on-screen size.
- Size info pills with `layout_no_wrap` and keep them inside the canvas. Their widths are fixed today (170–240 px), so text overflows.

---

## P1: 3D viewport

**Camera**
- Zoom toward the point under the cursor.
- The minimum zoom distance of 0.15 m stops close inspection of pieces around 10 cm. Set it relative to mesh size.
- Support trackpad pinch (`zoom_delta`).
- Press F or double-click to move the orbit pivot to the selection or the point under the cursor.
- Add an **Orthographic** toggle; Front/Side/Top views are much less useful without it.
- Add Back/Left/Bottom views, animate view changes, and make the axis triad clickable like a ViewCube.
- Fit should skip hidden pieces and account for aspect ratio.

**Legend**
- Add mid ticks with units, a marker for values over the range, and a tick at the live peak value.
- Chamber mode needs a legend with chamber colors and the orange "Divider" color.
- Strain mode colors seams by % of break strength, so give seams their own label.
- The legend disappears when the viewport is narrower than 260 px ([viewport3d.rs:2222-2321](../src/ui/viewport3d.rs#L2222-L2321)).

**Gizmo**
- Show the Grab cursor on hover and Grabbing only while dragging. It currently shows Grabbing on hover.
- Draw the gizmo where the piece is during a drag; it currently stays at the start position.
- Hold Ctrl to snap to 0.5 cm / 15°.
- Let Esc or right-click cancel a drag.
- Click the pill to type exact values.
- Fade out axes that point at the camera, because they can't be dragged anyway.

**Selection**
- Outline or tint the selected and hovered piece.
- Deselect on a click on empty space.
- Pick against current positions, not initial ones.

**Performance**
- Pose drags rebuild the solver on every mouse move ([viewport3d.rs:1834, 1865](../src/ui/viewport3d.rs#L1834)). Preview with a transform and rebuild on release.
- Enabling Pose 3D resets the sim without warning. Mention it in the tooltip.

**Scene**
- The grid is fixed (1.6 m with 10 cm lines). Make the spacing adapt to zoom, add X/Z axis lines, and add a "Grid: 1 cm" label.
- Lighting:
  - Add a key light that follows the camera.
  - Add a subtle background gradient.
  - Add a blob shadow so floor contact is easier to judge.
- In X-Ray mode the wireframe is nearly invisible, so make it lighter.
- The "Plate height" pill overlaps the toolbar on viewports narrower than about 925 px.

---

## P2: Visual system and accessibility

- **Create `src/ui/theme.rs`.** About 200 `Color32::from_rgb` calls repeat about 7 Tailwind-style tones.
  - Replace them with named colors (`OK`, `WARN`, `ERR`, `MUTED`, `ACCENT`, `SEAM_PENDING`, `SEAM_HIGHLIGHT`…) taken from `ui.visuals()`.
  - The 2D editor reuses the background color to fake transparency ([editor2d.rs:1065, 1266, 1318](../src/ui/editor2d.rs#L1065)), which breaks if the theme changes.
  - With a theme module, a light theme is easy to add.
- **Yellow means six different things** in the 2D editor: highlighted seam, pending sew, curve vertex, preview, weight label and notch. Tell them apart by dash pattern or glow as well as color.
- **Don't rely on color alone.** Safety factor, overlap, intersection and RTF are shown by color only. Add a text or icon level ("⚠ Low", "✖ Fail"), and show `will_break` as a filled red banner.
- **Colormap.** The custom 5-stop blue→green→red map isn't perceptually uniform or safe for color-blind users. Offer viridis/cividis, or turbo as the default.
- **Small text.**
  - There are about 60 `.small()` labels, and some on-screen text is 8.5–10 px.
  - Set a minimum small text style of about 11 px and make on-canvas text scale with `pixels_per_point`.
  - The sparklines need axis maxima, a "Pmax" label and more height (about 60 px).
- **Grid contrast** in 2D is about 1.1:1 (34,38,48 on 24,27,34), so it's nearly invisible. Use darker major lines every 5 or 10 steps.
- **Jargon.**
  - Remove internal spec codes from labels: "(K4)", "(P3)", "(P6)".
  - Rename the vent button "0" and expand "Regul.", "(3-w)", "Off:", "Ctr:" and "R:".
  - Add a tooltip for **SF**: safety factor = break strength ÷ peak tension, and below 1 means predicted failure.
- **Keyboard and click targets.**
  - Hold-to-Inflate/Vent works with the mouse only. Add keyboard holds, e.g. Q/A per selected chamber.
  - Enlarge the `small_button("×")` targets and move them away from neighbouring controls.

---

## P3: Code structure (makes UX consistency easier)

- `render_pattern_editor_2d` is a single ~2650-line function, with the snapping block pasted 7 times. This is the root cause of P0 #2. Split it into `toolbar()`, `paint()`, `hit_test()` and one handler per tool.
- **Per-frame clones.**
  - [app.rs:699](../src/ui/app.rs#L699) clones the whole project every frame for undo.
  - Drags clone it again through `propagate_symmetry` and `propagate_seam_lengths`.
  - Fix: snapshot lazily on the first change (each panel can return its "before" state), and cache derived geometry (cut outlines, boundary sides, hash maps) by a project revision counter.
- **Panel outputs.** Replace the parallel `res.project_changed / commit_history / rebuild_mesh …` blocks in app.rs with one `UiOutcome` struct and a `merge()` method.

---

## Suggested roadmap

```mermaid
flowchart LR
    A["Sprint 1<br/>P0 bug fixes<br/>Save/Open/dirty prompts"] --> B["Sprint 2<br/>theme.rs + status severity<br/>collapsible sections<br/>remove duplicate controls"]
    B --> C["Sprint 3<br/>2D tool strip + context menu<br/>cursors, snapping fixes"]
    C --> D["Sprint 4<br/>3D camera: ortho, zoom-to-cursor<br/>legend, gizmo snapping"]
    D --> E["Sprint 5<br/>Refactor editor2d<br/>workspace layouts + persistence"]
```
