from contextlib import contextmanager
import errno
import json
from pathlib import Path
import struct
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import trimesh

from house2mesh.imloc import prepare
from house2mesh.inputs import inventory, write_json
from scripts.checks.check_keystone_mesh import check
from scripts.stages.fuse_vidmap import check_glb_capacity, export_glb_atomic, fuse


class MeshExportTests(unittest.TestCase):
    def test_native_vidmap_fusion_hands_checked_cameras_to_imloc(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            run = root / "vidmap"
            photos = run / "inputs"
            photos.mkdir(parents=True)
            (run / "depth").mkdir()
            names = [f"{i}.png" for i in range(5)]
            rows = []
            k = np.array([[30., 0, 14], [0, 30., 14], [0, 0, 1.]])
            for i, name in enumerate(names):
                pose = np.eye(4)
                pose[0, 3] = .02 * i
                row = {"name": name, "original": name, "image": "inputs/" + name,
                       "width": 28, "height": 28, "neighbours": [n for n in names if n != name],
                       "world_to_camera": pose.tolist(), "intrinsics_colmap": k.tolist()}
                rows.append(row)
                image = Image.new("RGB", (28, 28), (100 + i, 180, 220))
                image.save(photos / name)
                np.savez(run / "depth" / f"{i:06d}.npz", depth=np.full((28, 28), 2.),
                         confidence=np.ones((28, 28)), image=np.asarray(image),
                         intrinsics=k, world_to_camera=pose)
            data = inventory(photos)
            write_json(run / "photo_inventory.json", data)
            write_json(run / "frame_map.json", rows)
            write_json(run / "optimized_cameras.json", {"cameras": rows})
            write_json(run / "sparse_depth_samples.json", {name: [[14., 14., 2.]] for name in names})
            scales = [{"name": n, "scale": 1.} for n in names]
            write_json(run / "native_depth_scales.json", scales)
            probes = [{"name": n, "points": 5, "recovered_prior_p99_relative_error": 0.,
                       "maximum_position_error": 0.} for n in names[::2]]
            write_json(run / "run.json", {"method": "VidMap + native depth", "status": "running",
                       "config": {"depth_source": "native"}, "dense_depth": {"native_lift_checks": probes},
                       "input_sequence_sha256": data["sequence_sha256"], "input_content_sha256": data["content_sha256"],
                       "unique_inputs": 5, "readable_photos": 5})
            fuse(run, .05)
            scales[1]["scale"] = 0.
            write_json(run / "native_depth_scales.json", scales)
            with self.assertRaisesRegex(ValueError, "depth scales"):
                check(run)
            scales[1]["scale"] = 1.
            write_json(run / "native_depth_scales.json", scales)
            check(run)
            report = json.loads((run / "run.json").read_text())
            write_json(run / "run.json", {**report, "status": "completed"})
            args = SimpleNamespace(camera_run=run, out=root/"mesh", photos=photos, device="cpu",
                                   neighbours=12, depth_max_side=28, voxel=.04, reuse_matches_from=None)
            with patch("house2mesh.imloc.vendor_identity", return_value={}):
                prepare(args)
            graph = json.loads((args.out / "dense_graph.json").read_text())
            self.assertEqual(graph["raster_views_checked"], 5)
            self.assertTrue(graph["depth_grid_shapes_match_control"])
            self.assertFalse(graph["depth_grids_match_control"])

    def test_actual_failed_counts_are_rejected_without_allocating_geometry(self):
        with self.assertRaisesRegex(ValueError, 'exceeds the GLB length field'):
            check_glb_capacity(223679342, 403402287)
        check_glb_capacity(2403688, 4091604)

    def test_atomic_export_preserves_existing_serialized_geometry(self):
        mesh = trimesh.creation.box()
        mesh.visual.vertex_colors = [120, 80, 20, 255]
        expected = mesh.export(file_type='glb')
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'primary.glb'
            export_glb_atomic(mesh, path)
            self.assertEqual(path.read_bytes(), expected)
            self.assertEqual(list(Path(folder).iterdir()), [path])

    def test_disk_full_removes_partial_file_and_preserves_previous_mesh(self):
        real_temporary = tempfile.NamedTemporaryFile

        @contextmanager
        def broken_writer(*args, **kwargs):
            with real_temporary(*args, **kwargs) as stream:
                def write(payload):
                    stream.write(payload[:8])
                    raise OSError(errno.ENOSPC, 'No space left on device')
                yield SimpleNamespace(name=stream.name, write=write)

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'primary.glb'
            path.write_bytes(b'previous completed mesh')
            with patch('scripts.stages.fuse_vidmap.tempfile.NamedTemporaryFile', broken_writer):
                with self.assertRaises(OSError) as error:
                    export_glb_atomic(trimesh.creation.box(), path)
            self.assertEqual(error.exception.errno, errno.ENOSPC)
            self.assertEqual(path.read_bytes(), b'previous completed mesh')
            self.assertEqual(list(Path(folder).iterdir()), [path])

    def test_wrapped_or_truncated_length_is_never_published(self):
        mesh = SimpleNamespace(vertices=[1], faces=[1],
                               export=lambda **kwargs: struct.pack('<4sII', b'glTF', 2, 5))
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(ValueError, 'Invalid GLB header/length'):
                export_glb_atomic(mesh, Path(folder) / 'primary.glb')
            self.assertEqual(list(Path(folder).iterdir()), [])


if __name__ == '__main__':
    unittest.main()
