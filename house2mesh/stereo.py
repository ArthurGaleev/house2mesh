"""Classical CPU dense stereo and meshing of one independent camera component."""
from pathlib import Path
import json
import subprocess

import pycolmap as pc

def execute(work, command):
    command = [str(value) for value in command]
    with (work / "commands.jsonl").open("a") as log:
        log.write(json.dumps(command) + "\n")
    print("Running", Path(command[0]).name, flush=True)
    log_path = work / (Path(command[0]).name + ".log")
    with log_path.open("a") as log:
        subprocess.run(command, cwd=work, check=True, stdout=log, stderr=subprocess.STDOUT)


def reconstruct_component(stage, model, work, resolution=1280, depth_size=640, threads=6):
    work.mkdir(parents=True, exist_ok=False)
    rectified = work / "rectified"
    options = pc.UndistortCameraOptions(max_image_size=resolution)
    pc.undistort_images(rectified, model, stage / "images",
                       undistort_options=options, num_threads=threads)
    execute(work, ["InterfaceCOLMAP", "-i", rectified,
                   "--image-folder", rectified / "images", "-o", "scene.mvs",
                   "--max-threads", threads])
    execute(work, ["DensifyPointCloud", "-i", "scene.mvs", "-o", "dense.mvs",
                   "--gpu-device", "-2", "--max-threads", threads,
                   "--number-views", "5", "--resolution-level", "0",
                   "--max-resolution", depth_size, "--min-resolution", "160",
                   "--number-views-fuse", "3", "--geometric-iters", "2", "--crop-to-roi", "0"])
    if not (work / "dense.ply").is_file():
        raise RuntimeError("OpenMVS produced no dense point cloud.")
    execute(work, ["ReconstructMesh", "-i", "dense.mvs", "-p", "dense.ply",
                   "-o", "surface.ply", "--max-threads", threads,
                   "--free-space-support", "1", "--close-holes", "0",
                   "--smooth", "0", "--remove-spurious", "20", "--decimate", "0.5"])
    if not (work / "surface.ply").is_file():
        raise RuntimeError("OpenMVS produced no triangle mesh.")
    return work / "surface.ply"
