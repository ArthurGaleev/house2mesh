# House2Mesh

Reconstruct a coloured 3D mesh from an ordered walkthrough of RGB photos.
Try different camera, matching and depth methods on the same capture, then
switch between the meshes in the [local viewer](docs/viewer.md).

**Best result so far · `vidmap-keystone-omega`**

On one 926-photo walkthrough, this default pipeline gave us the most useful
overall view of the house. [VidMap](https://github.com/cvg/vidmap) estimates
cameras using five-view depth priors. [Keystone](https://github.com/sithu31296/keystone)
refines them for five rounds with LoMa-B. [RoMa-Ω](https://github.com/davnords/RoMa-Omega)
matches provide depth for mesh fusion. Some walls and rooms were still misplaced.
[Results and limitations](docs/results.md)

## Quick start

Use Linux x86-64 (glibc 2.31+, a CUDA-compatible NVIDIA driver) or Apple Silicon.
Install Python 3.9+, [uv](https://docs.astral.sh/uv/), Git, curl and a C/C++ toolchain.
Setup builds the pinned runtimes and downloads about 24 GB of [weights](THIRD_PARTY.md).

```sh
git clone https://github.com/ArthurGaleev/house2mesh.git
cd house2mesh
./h2m setup
./h2m run --photos photos --device cuda --out output/house
```

Put overlapping photos with a common aspect ratio in `photos/`, named in capture
order (`0001.jpg`, `0002.jpg`, …), or pass another directory. Originals stay unchanged.
Use `--device mps` on Apple Silicon. The default pipeline has completed the
same 926-photo walkthrough on Linux with CUDA and on Apple Silicon with MPS.
Both runs used the CPU for geometry and mesh fusion.

Open **`output/house/mesh/primary.glb`** or run `./viewer --ensure` and visit
[localhost:50777](http://127.0.0.1:50777/).

## Try another pipeline

```sh
./h2m list
./h2m run --photos photos --device cuda --pipeline vidmap --depth-window 7
```

Use `--dry-run` to preview commands. The terminal shows the current stage and
elapsed time. Each run saves a timing summary in `logs/live.log` and a reusable
`config.json`. Use `--out` for a new comparison or `--resume` to continue the same run.
[Pipeline options](configs/) · [MIT license](LICENSE) · [Model terms](THIRD_PARTY.md)
