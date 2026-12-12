"""Run the native frontend, retaining its already-computed bootstrap verticals."""
import os
from pathlib import Path

from house2mesh.inputs import write_json
import vidmap.frontend.geocalib as calibration


def main():
    original_result = calibration._calibration_result
    original_shared = calibration.calibrate_shared_intrinsics

    def retain(result, *args, **kwargs):
        value = original_result(result, *args, **kwargs)
        value["house2mesh_up_camera"] = result["gravity"].vec3d.detach().cpu().numpy()
        return value

    def record(model, image_paths, **kwargs):
        result = original_shared(model, image_paths, **kwargs)
        target = os.environ.get("HOUSE2MESH_GRAVITY_PATH")
        if target:
            write_json(Path(target), {
                "source": "VidMap native GeoCalib keyframe bootstrap; export/viewing only",
                "convention": "GeoCalib vertical: upright OpenCV camera is [0,-1,0]",
                "images": [Path(p).parent.name + "/" + Path(p).name for p in image_paths],
                "up_camera": result["house2mesh_up_camera"].tolist(),
            })
        return result

    calibration._calibration_result = retain
    calibration.calibrate_shared_intrinsics = record
    from vidmap.frontend.cli import main as frontend
    raise SystemExit(frontend())


if __name__ == "__main__":
    main()
