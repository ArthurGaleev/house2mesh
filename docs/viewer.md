# Mesh viewer

Run `./viewer --ensure` and open [localhost:50777](http://127.0.0.1:50777/).
The viewer reads saved meshes under `output/` and runs on loopback.
It downloads and verifies Three.js assets on first use. Use `./viewer --prepare-assets`
to cache them in advance.

| Control | Action |
| --- | --- |
| Experiment / component | Choose a saved mesh. Refresh to discover new results. |
| Drag / Shift-drag / scroll | Orbit, pan or zoom. Double-click a surface to set the pivot. |
| F / Shift+F | Fit the mesh or toggle fullscreen. |
| First person | Look with the mouse. Move with WASD or arrows, change height with Q/E, hold Shift to speed up. Escape returns to orbit. |
| Set upright / Reset axes | Change or restore the display orientation. The GLB stays unchanged. |
| Save PNG / Download GLB | Save a view in the run’s `previews/` folder or download the selected component. |

Stars mark preferred views, diamonds mark comparisons and triangles mark diagnostics.
To label a result, add a `viewer-mark.json` beside its `run.json`, for example
`{"kind":"comparison","title":"Direct VidMap cameras"}`.

Use `./viewer` for a foreground server or `--port` to select a different port.
The default background log is `.work/viewer-50777.log`.
