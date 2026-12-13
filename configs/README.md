# Experiment settings

`./h2m list` shows pipelines for fresh photos. Add `--all` to include methods
that reuse saved cameras or matches. Supply each listed input with `--input NAME=PATH`.

```sh
./h2m run --pipeline vidmap --show-config
./h2m run --config configs/vidmap.json --photos photos --device cuda --out output/base
./h2m run --config output/base/config.json --photos photos --device cuda --out output/w7 --depth-window 7
```

Flags override the JSON file. Unspecified settings use pipeline defaults.
Use `./h2m run --help` for all options. The [example](vidmap.json) uses the
same VidMap camera settings as the default pipeline.
Combined pipelines export checked cameras from VidMap and build only the final
mesh. Use `--pipeline vidmap` to generate VidMap’s own mesh.

| Method | Parameters to vary |
| --- | --- |
| VidMap | `--matcher`, `--calibration`, `--depth-window` (odd number of views), `--temporal-smoothing` |
| Keystone | `--keystone-matcher`, `--refinement-rounds`, `--refinement-coordinates` |
| RoMa-Ω depth | `--neighbours`, `--depth-max-side` |
| GLUEMAP | `--model` selects `vggt_omega`, `pi3x` or `pi3`. Install the same model with `./h2m setup --gluemap vggt_omega`. |
| DA3 Streaming | `--chunk-size`, `--overlap` |

RoMa-Ω depth runs up to four CPU views in parallel. Use `--depth-workers 1`
for serial execution or to limit memory on large depth grids.

`--voxel` controls final fusion in arbitrary export units. Start at `0.04` and
adjust for your capture’s scale. Smaller voxels can increase memory use sharply.
Use `gluemap-reference` with `--input reference=PATH` for a shared export scale.

By default runs go to `output/<pipeline>/`. The portable `config.json` stores
method settings. `workflow.json` records paths, commands, dependency pins,
artifacts and elapsed seconds for each stage and the run. Timings accumulate
across resumes and exclude pauses between invocations. Follow a run in another
terminal with `python3 -m house2mesh.progress output/base`.

For a breakdown, see `stage_seconds` in each stage’s `run.json`. In
`mesh/matching.json`, inference and storage overlap. Use `mean_new_pair_seconds`
for wall time per new pair.

Keep the same checkout, inputs, options and output path for `--resume`.
The CPU-only classical pipeline requires a fresh output for each run.

For existing weights, set `HOUSE2MESH_MODELS_DIR` and run `./h2m setup --preloaded`.
Solv3R needs `sh scripts/setup_solv3r.sh`. LoMa-R needs its
[additional checkpoint](../scripts/download_keystone_loma_r.py) in the Keystone environment.
