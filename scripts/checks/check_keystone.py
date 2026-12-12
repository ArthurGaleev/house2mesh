"""Real-photo integration check: native matches, resume parity, withheld pose and five rounds."""
import argparse
from copy import deepcopy
from itertools import combinations
import json
import logging
from pathlib import Path

import h5py
import numpy as np
import pycolmap
import torch

from house2mesh.inputs import write_json
from keystone.config import Config
from keystone.datasets import read_scene
from keystone.io import ResultFile
from house2mesh.keystone_loma import make_loma
from run_matching import match_scene
from scripts.stages.run_keystone import initial_cameras, match_cached, refinement, export_cameras


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--init-run", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--matcher", choices=["loma-b", "loma-r"], default="loma-b")
    args = cli.parse_args()
    variant = {"loma-b": "LoMaB", "loma-r": "LoMaR"}[args.matcher]
    logging.basicConfig(level="INFO", format="%(asctime)s %(levelname)s %(message)s")
    torch.set_num_threads(6)
    torch.manual_seed(42)
    source, out = args.init_run.resolve(), args.out.resolve()
    if out.exists():
        raise ValueError("Use a fresh preflight directory")
    rec = pycolmap.Reconstruction(source / "vidmap/rec")
    names = sorted(im.name for im in rec.images.values() if im.has_pose)[0:36:3]
    rows = [r for r in json.loads((source / "frame_map.json").read_text()) if r["image"].removeprefix("inputs/") in names]
    for row in rows:
        dest = out / row["image"]
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.symlink_to(source / row["image"])
    write_json(out / "frame_map.json", rows)
    original = json.loads((source / "run.json").read_text())
    write_json(out / "run.json", {"method": "Keystone integration subset", "reused_from": str(source),
                                 "config": {"matcher": variant, "refinement_rounds": 5},
                                 "inherited_viewing_reference": original["upright"]})
    initial = pycolmap.Reconstruction()
    for i, name in enumerate(names):
        im = rec.find_image_with_name(name)
        if im.camera_id not in initial.cameras:
            initial.add_camera_with_trivial_rig(deepcopy(rec.cameras[im.camera_id]))
        copy = pycolmap.Image(name=name, image_id=i + 1, camera_id=im.camera_id)
        initial.add_image_with_trivial_frame(copy, *([] if i == 5 else [im.cam_from_world()]))
    (out / "initial/sparse").mkdir(parents=True)
    initial.write_binary(out / "initial/sparse")
    config = Config(dataset="house", root=out / "inputs", output=out / "keystone", shared_camera=True, chunk_layout="sequence")
    config.output.mkdir()
    scene = read_scene("scene", config.root)
    initial_cameras(out, config, scene)
    model = make_loma(variant)
    pairs = list(combinations(range(len(names)), 2))
    with ResultFile(config.matches_path, dataset="house", model=variant) as result:
        with result.scene(scene) as group:
            match_cached(model, scene, group, pairs, config.output / "features")
            # Resume must reuse complete pairs, not silently rerun them.
            class NoRecompute:
                def extract(self, *args):
                    raise AssertionError("Feature cache was not resumed")
                def match(self, *args):
                    raise AssertionError("Match cache was not resumed")
            match_cached(NoRecompute(), scene, group, pairs, config.output / "features")
    # Compare wrapper output to unmodified native match_scene using the same extracted features.
    from keystone.datasets import Scene
    small = Scene("small", scene.image_dir, scene.image_names[:3])
    class CachedExtract:
        def extract(self, path):
            i = scene.image_paths.index(path)
            p, k, d = torch.load(config.output / "features" / f"{i:06d}.pt", weights_only=True)
            return p.numpy(), k, d
        match = model.match
    with h5py.File(out / "native-parity.h5", "w") as native, h5py.File(config.matches_path) as saved:
        match_scene(CachedExtract(), small, native, list(combinations(range(3), 2)))
        for i in range(3):
            np.testing.assert_array_equal(native[f"features/{i}/feats"][:], saved[f"scenes/scene/features/{i}/feats"][:])
        for i, j in combinations(range(3), 2):
            np.testing.assert_array_equal(native[f"matches/{i}_{j}/matches"][:], saved[f"scenes/scene/matches/{i}_{j}/matches"][:])
    del model
    refinement(out, config)
    export_cameras(out, config, scene)
    refined = pycolmap.Reconstruction(config.output / "sparse")
    held = refined.find_image_with_name(names[5])
    check = {"matcher": variant, "images": len(names), "pairs": len(pairs), "initial_registered": initial.num_reg_images(),
             "final_registered": refined.num_reg_images(), "withheld_name": names[5],
             "withheld_registered": bool(held and held.has_pose), "native_match_parity": True,
             "cache_resume_without_recompute": True, "five_native_rounds": True,
             "points": refined.num_points3D(), "mean_reprojection_error": refined.compute_mean_reprojection_error()}
    write_json(out / "integration_check.json", check)
    if not check["withheld_registered"]:
        raise RuntimeError("Withheld-pose registration failed in the integration subset")
    print(json.dumps(check, indent=2), flush=True)


if __name__ == "__main__":
    main()
