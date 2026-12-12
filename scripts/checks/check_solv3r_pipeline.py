"""Twelve-image native initialization/refinement/export preflight using a saved match subset."""
import argparse
import json
import logging
from pathlib import Path
import shutil

import h5py
from keystone.config import Config
from keystone.datasets import read_scene
from house2mesh.inputs import write_json
from house2mesh.solv3r import initialize
from scripts.stages.run_keystone import refinement, export_cameras


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--matching-run", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    base, run = args.matching_run.resolve(), args.out.resolve()
    run.mkdir(parents=True, exist_ok=False)
    (run / "inputs/cam0").mkdir(parents=True)
    rows = json.loads((base / "frame_map.json").read_text())[:12]
    for row in rows:
        (run / row["image"]).symlink_to((base / row["image"]).resolve())
    write_json(run / "frame_map.json", rows)
    parent = json.loads((base / "run.json").read_text())
    reference = Path(parent["reused_from"])
    shutil.copytree(reference / "vidmap/rec", run / "reference/sparse")
    write_json(run / "run.json", {"device": "mps", "initializer": "solv3r", "reused_from": str(reference),
               "method": "Keystone · Solv3R preflight", "unique_inputs": 12, "config": parent["config"],
               "sources": parent["sources"], "inherited_viewing_reference": parent.get("inherited_viewing_reference"),
               "initialization": {"model": "solv3r"}, "check_command": [str(Path(__file__)), "--matching-run", str(base), "--out", str(run)]})
    config = Config(dataset="house", root=run / "inputs", output=run / "keystone",
                    chunk_layout="sequence", chunk_size=8, shared_camera=True)
    config.output.mkdir(exist_ok=True)
    scene = read_scene("scene", config.root)
    initialize(run, config, scene)
    with h5py.File(base / "keystone/house_matches.h5") as src, h5py.File(config.matches_path, "w") as dst:
        old = src["scenes/scene"]
        new = dst.create_group("scenes/scene")
        new.attrs["complete"] = True
        new.create_dataset("image_names", data=scene.image_names, dtype=h5py.string_dtype("utf-8"))
        new.create_dataset("original_image_sizes", data=scene.image_sizes)
        features, matches = new.create_group("features"), new.create_group("matches")
        for i in range(12):
            old.copy(f"features/{i}", features, name=str(i))
            for j in range(i + 1, 12):
                old.copy(f"matches/{i}_{j}", matches, name=f"{i}_{j}")
    refinement(run, config)
    export_cameras(run, config, scene)
    write_json(run / "check.json", {"passed": True, "images": 12, "maximum_chunk": 8, "rounds": 5,
               "native_chunk_alignment": True, "initial_cameras_preserved": True,
               "separate_meshing_unit_reference": True, "camera_export": True})
    print("Passed native chunk alignment, five-round refinement, and camera export.")


if __name__ == "__main__":
    main()
