# Results and limitations

We compared reconstructions of one 926-photo walkthrough. We chose
[`preferred-house`](../configs/preferred-house.json) for its overall room layout
and exterior coverage. The same photos were used for reconstruction and visual
review. Accuracy on another capture is unknown.

| Recipe | What changed | What we saw |
| --- | --- | --- |
| `preferred-house` | Five rounds of Keystone refinement with LoMa-B before dense reconstruction | The most useful overall view, with gaps and a misplaced wall near an entrance. |
| [`vidmap-omega-dense`](../configs/vidmap-omega-dense.json) | Used VidMap cameras directly | Some upper windows were fuller. The overall layout was similar. |
| [`vidmap-omega-w5-pr70`](../configs/vidmap-omega-w5-pr70.json) | Used native VidMap depth with the [scale correction](https://github.com/cvg/vidmap/pull/70) | Some surfaces looked cleaner. Room placement changed little. |

**More registered cameras did not resolve the layout.** Replacing LoMa-B with
sparse RoMa-Ω increased the largest camera group from 908 to 926. Only 895 views
contributed to the main mesh, up from 888. The wall remained misplaced and
one room became harder to see.

[GLUEMAP](https://github.com/colmap/gluemap) with VGGT-Ω recovered useful rooms
as separate components. Further refinement joined some across floors incorrectly.
Treat disconnected meshes as independently placed and all distances as relative.
Inspect openings, missing surfaces and room connections before using a result.
