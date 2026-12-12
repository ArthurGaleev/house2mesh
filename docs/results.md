# Results and limitations

We visually compared reconstructions of one 926-photo walkthrough. The same
photos were used for reconstruction and review. Accuracy on other captures
is unknown.

| Pipeline | What we observed |
| --- | --- |
| `vidmap-keystone-omega` | Our preferred overall view. Five conditioned Keystone rounds with LoMa-B preserved useful exterior and room coverage. A wall near the entrance was misplaced. |
| `vidmap-omega` | Using the VidMap cameras directly gave fuller upper windows in some views. The layout was similar. |
| `vidmap` | Native depth gave cleaner surfaces in places. A separate depth-filtering comparison had little effect on room placement. |

All three used five-view VidMap priors with temporal smoothing off. The
reviewed meshes used voxel sizes chosen to compare resolution across camera
scales. New runs start at `0.04` in their own export units.
[Adjust the settings](../configs/) for the scale of your capture.

**More registered cameras did not resolve the layout.** Replacing LoMa-B with
sparse RoMa-Ω increased the largest camera group from 908 to 926. The number
of views contributing to the main mesh rose from 888 to 895. The misplaced
wall remained and one room became harder to see.

[GLUEMAP](https://github.com/colmap/gluemap) with VGGT-Ω recovered useful rooms
as separate components. Further refinement joined some across floors incorrectly.
Treat disconnected meshes as independently placed and all distances as relative.
