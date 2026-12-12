# Reconstruction recipes

Use `./h2m list` for the recommended recipes and `./h2m list --all` for the
[full set](experiments/). Pass a name or JSON file with `--config`.

| Recipe | Camera refinement | Depth |
| --- | --- | --- |
| [preferred-house](preferred-house.json) (default) | VidMap → conditioned Keystone with LoMa-B | Fixed-camera RoMa-Ω |
| [vidmap-omega-dense](vidmap-omega-dense.json) | VidMap | Fixed-camera RoMa-Ω |
| [vidmap-omega-w5-pr70](vidmap-omega-w5-pr70.json) | VidMap with the PR70 correction | Native VidMap |

```sh
./h2m run --config vidmap-omega-dense --photos photos --out output/direct --device cuda --dry-run
```

Remove `--dry-run` to execute. Give each run its own output directory.
The workflow saves `workflow.json`, `logs/live.log` and a directory per stage.
For recipes with named inputs, supply each one as `--input NAME=PATH`.
For example, `--input seed=output/house/vidmap` selects an existing VidMap stage.

The [default setup](../README.md#quick-start) covers all three recipes above.
Other methods may need `./h2m setup --gluemap pi3x` (also `pi3` or `vggt_omega`),
`sh scripts/setup_solv3r.sh` or the [LoMa-R checkpoint](../scripts/download_keystone_loma_r.py).
The classical baseline uses `--device cpu` and `sh scripts/bootstrap.sh`.

To tune a recipe, copy its JSON and change the stage arguments. All three use
five-view VidMap priors with temporal smoothing off. Voxel sizes are in the
reconstruction’s own units and may need adjustment for a different capture.
[Comparison results](../docs/results.md)
