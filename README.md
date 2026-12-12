# House2Mesh

Turn a walkthrough of overlapping RGB photos into a coloured 3D mesh.
[VidMap](https://github.com/cvg/vidmap) estimates camera poses,
[Keystone](https://github.com/sithu31296/keystone) refines them with LoMa-B,
and [RoMa-Ω](https://github.com/davnords/RoMa-Omega) matches provide depth for mesh fusion.

## Quick start

Use Linux x86-64 (glibc 2.31+, a CUDA-compatible NVIDIA driver) or Apple Silicon.
Install Python 3.9+, [uv](https://docs.astral.sh/uv/), Git, curl and a C/C++ toolchain.
Setup builds the pinned runtimes and downloads about 24 GB of [model weights](THIRD_PARTY.md).

```sh
git clone https://github.com/ArthurGaleev/house2mesh.git
cd house2mesh
./h2m setup
./h2m run --photos /path/to/photos --out output/house --device cuda
```

Use `--device mps` on Apple Silicon. Supply photos with a common aspect ratio
and filenames in capture order (`0001.jpg`, `0002.jpg`, …). Originals stay unchanged.

Open **`output/house/mesh/primary.glb`** in a 3D viewer or run `./viewer --ensure`
and visit [localhost:50777](http://127.0.0.1:50777/). [Viewer controls](docs/viewer.md)

## Other runs

- `./h2m list` shows the three recommended [recipes](configs/). The default is `preferred-house`.
- Append `--dry-run` to preview the stages or `--resume` to continue an interrupted run with the same inputs and code.
- For existing weights, set `HOUSE2MESH_MODELS_DIR` and use `./h2m setup --preloaded`.

**Status** · Full reconstructions have run on Apple Silicon with MPS and CPU.
CUDA has been tested for sparse matching. End-to-end CUDA validation is pending.
Scale is arbitrary and rooms can be missing or misplaced. [Results and limitations](docs/results.md)

[MIT license](LICENSE) · [Third-party code and model terms](THIRD_PARTY.md)
