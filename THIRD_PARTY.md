# Third-party software

Original House2Mesh source uses the [MIT license](LICENSE). The default setup
downloads weights with separate terms, including research and noncommercial
restrictions. See [runtime](runtime/) for pinned sources and checkpoint hashes.
The classical baseline uses the dependencies in [pixi.lock](pixi.lock).

| Dependency | Use | Upstream terms |
| --- | --- | --- |
| COLMAP / PyCOLMAP 4.2.1 | Cameras, matching, triangulation and undistortion | [BSD-3-Clause](https://github.com/colmap/colmap/blob/main/COPYING.txt); locked builds also include dependencies with their own terms. |
| OpenMVS 2.4.0 | Separate dense-stereo and meshing executables | [AGPL-3.0](https://github.com/cdcseacave/openMVS/blob/v2.4.0/LICENSE). Preserve notices and applicable source/redistribution obligations when distributing builds. |
| OpenCV | Feature retrieval and synthetic verification | [Apache-2.0](https://github.com/opencv/opencv/blob/4.x/LICENSE) |
| NumPy / SciPy | Numerical routines | BSD-3-Clause |
| Pillow | Image input and resizing | HPND |
| trimesh | Mesh import/export | MIT |
| Pixi | Pinned environment management | [BSD-3-Clause](https://github.com/prefix-dev/pixi/blob/main/LICENSE) |
| Three.js r180 | Local mesh viewer, GLTFLoader and OrbitControls | [MIT](https://github.com/mrdoob/three.js/blob/r180/LICENSE); exact assets and SHA-256 hashes in house2mesh/web/three-sources.json. The downloaded cache includes LICENSE. |

The MIT license for this repository does not relicense bundled dependencies.
Do not describe a packaged binary distribution as license-cleared solely because
the wrapper is MIT. Review the exact locked packages for the intended distribution.

## Depth Anything 3

Exact pins are in runtime/da3/sources.json and runtime/da3/uv.lock. This experimental
route is separate from the classical control; its weights restrict reuse.

| Component | Code | Weights |
| --- | --- | --- |
| Depth Anything 3 / streaming | Apache-2.0 | DA3NESTED-GIANT-LARGE-1.1: CC-BY-NC-4.0 |
| SALAD loop retrieval | GPL-3.0 | Upstream release; no separate weight license declared |
| DINOv2 architecture | Apache-2.0 | Loaded from the SALAD checkpoint, no separate DINO weights |
| PyTorch / torchvision | BSD-style | None |
| Open3D TSDF fusion | MIT | None |

Upstream license files remain in the ignored vendor checkouts. The small platform
patches preserve the upstream algorithms and notices. Do not treat this research
configuration as an unrestricted commercial release or relicense its dependencies.

## VidMap

Source pins are in runtime/vidmap/sources.json and runtime/vidmap/uv.lock;
download_vidmap.py verifies checkpoint hashes. COLMAP's native dependencies are
locked by pixi.lock and its pinned source's checked downloads.

The bundled [PR70 patch](runtime/vidmap/patches/pr70.patch) contains VidMap
source and tests under the [Apache License 2.0](runtime/vidmap/LICENSE).
It reproduces [Miguel-OYeah's change to cvg/vidmap](https://github.com/cvg/vidmap/pull/70)
against the [pinned base and head revisions](runtime/vidmap/pr70.json).
Applying it changes bundle-adjustment depth masks, residual scaling and
retriangulation and adds regression tests. House2Mesh applies this optional
change in a separate copy. The default pipeline uses the pinned base version.

| Component | Code | Weights |
| --- | --- | --- |
| VidMap | Apache-2.0 | Uses the components below |
| COLMAP / PyCOLMAP, PyCeres, PoseLib | BSD-style upstream licenses | None |
| FlexGlue | MIT | Matcher/heads MIT; included DINOv3 backbone has the separate restricted DINOv3 license |
| RoMa v2 | MIT except DINOv3 | Refinement weights MIT; the full `romav2` option also instantiates the DINOv3 descriptor under its separate restricted license. FlexGlue uses only RoMa's refinement layers. |
| GeoCalib | Apache-2.0 | CC-BY-4.0 |
| LightGlue / ALIKED | Apache-2.0 wrapper; detector retains its upstream terms | ALIKED release checkpoint; preserve detector-specific terms |
| MegaLoc | MIT | Public pinned model release; separate weight terms not verified |
| DA3 Nested | Apache-2.0 | CC-BY-NC-4.0, as above |

The wrapper does not relicense model weights. In particular, DA3 and the DINOv3
backbone prevent describing this configuration as an unrestricted MIT pipeline.
References: [FlexGlue licensing](https://github.com/cvg/FlexGlue#license),
[GeoCalib licensing](https://github.com/cvg/GeoCalib#license),
[RoMa v2 licensing](https://github.com/Parskatt/RoMaV2#license).

## RoMa-Ω

Source and weight identities are pinned in `runtime/vidmap/omega.json`.
RoMa-Ω's README declares its code MIT; no root LICENSE file was present at the
pinned revision. Its separately released matcher/refiner checkpoint has no
separate weight licence verified here. The VGGT-Ω source submodule and backbone
weights retain the **FAIR Noncommercial Research License**. The public MLX
conversion and the suggested PyTorch mirror retain that same backbone licence;
format conversion or a different download location does not change it.
Torchvision's VGG19-BN initialization retains its upstream model terms.
The repository distributes no weights or private images. The optional
[sparse matching tools](scripts/omega/) preserve each checkpoint's provenance
and terms when preparing a local bundle.

The fixed-camera ImLoc-style route reuses this exact full RoMa-Ω dependency and
weight chain. Its triangulation is local MIT-licensed code implementing the
published procedure in [ImLoc §3.3](https://arxiv.org/html/2601.04185v1#S3.SS3),
not copied from an authors' released dense mapper. The paper's original RoMa
checkpoint is not used by the selected Ω experiment. Open3D remains a separate
MIT-licensed meshing dependency; model weight terms above remain unchanged.

## Keystone refinement

Exact source commits, dependency lock and downloaded checkpoint SHA-256 identities
are in `runtime/keystone/`. Keystone code is MIT. LoMa code is MIT, with inherited
matcher/source notices including Apache-2.0; its public LoMa-B, LoMa-R and DaD checkpoint
releases have no separate weight licence verified here. DINOv2 source retains
Apache-2.0; its separately downloaded public pretrained checkpoint is recorded
explicitly. MegaLoc retains the code/weight distinction above. The dense stage
still uses DA3's CC-BY-NC-4.0 weights. Public availability and checksum verification
do not establish unrestricted redistribution rights. Original notices remain in
the pinned vendor checkouts; no model weights are committed.

## Solv3R initialization

`runtime/solv3r/sources.json` pins the source revision and public checkpoint revision/
SHA-256. Solv3R code is Apache-2.0; the DVLT-derived weights use the NVIDIA
non-commercial research/evaluation licence retained in upstream `LICENSES/`.
The inference path uses the locked Keystone dependencies; optional demo, sky
segmentation and benchmark packages are not installed. No hosted inference is used.

## GLUEMAP

`runtime/gluemap/` pins sources, dependency locks and checkpoint SHA-256 identities.
GLUEMAP itself is new BSD; COLMAP/PyCeres/Ceres retain their separate BSD-style
terms. Boost.Preprocessor is under the Boost Software License. SALAD is GPL-3.0,
and its DINOv2 backbone is Apache-2.0. LightGlue/ALIKED retain their detector terms
listed above. Local source modifications are recorded in `scripts/patch_gluemap.py`.

The pinned Pi3 repository distinguishes BSD-3-Clause code from CC-BY-NC-4.0 weights.
Its older Hugging Face card still advertises BSD-2-Clause; preserve that discrepancy
and the repository's explicit noncommercial weight restriction rather than
describing the weights as unrestricted. See the pinned
[Pi3 license section](https://github.com/yyfz/Pi3/blob/b412c3bd236dfd7686f1e4b48004d5087f2fa093/README.md#-license).
Doppelgangers++/its adapted MASt3R code retain CC-BY-NC-SA-4.0; no separate broader
checkpoint grant was verified. VGGSfM code and tracker weights retain
[CC-BY-NC-4.0](https://github.com/facebookresearch/vggsfm/blob/main/LICENSE.txt),
also declared on the [weight card](https://huggingface.co/facebook/VGGSfM).
The separately pinned [Pi3X weight card](https://huggingface.co/yyfz233/Pi3X/tree/bb1deea4d7423de5b30691739cb451a3f57dc1d5)
also declares CC-BY-NC-4.0. The Ω mesh stage retains its separate dependency/weight terms above. No weights
or private house data are committed or sent to hosted inference.
