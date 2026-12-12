import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import pycolmap as pc
import trimesh

from house2mesh.inputs import inventory, sha256, unique_rows, write_json
from house2mesh import pipeline
from house2mesh.placement import candidate_pairs
from house2mesh.prepare import prepare
from house2mesh.mesh import export_component


class BaselineTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.photos = self.root / "photos with spaces"
        self.photos.mkdir()
        for i in range(40):
            Image.new("RGB", (32, 24), (i * 5, 90, 140)).save(self.photos / f"frame-{i * 3:04d}.png")

    def args(self, *extra):
        return pipeline.parser().parse_args(["--photos", str(self.photos), "--out", str(self.root / "result"), *extra])

    def test_every_photo_is_eligible_beyond_old_partition_threshold(self):
        data = inventory(self.photos)
        self.assertEqual(len(unique_rows(data)), 40)
        self.assertEqual(data["unique"], 40)
        self.assertTrue(all("role" not in row for row in data["photos"]))

    def test_exact_duplicates_are_accounted_for_and_only_processed_once(self):
        shutil.copyfile(self.photos / "frame-0000.png", self.photos / "zz-duplicate.png")
        data = inventory(self.photos)
        self.assertEqual(len(data["photos"]), 41)
        self.assertEqual(len(unique_rows(data)), 40)
        self.assertEqual(unique_rows(data)[0]["name"], "frame-0000.png")

    def test_manifest_changes_order_identity_not_content_identity(self):
        first = inventory(self.photos)
        order = self.root / "order.txt"
        names = [row["name"] for row in first["photos"]][::-1]
        order.write_text("\n".join(names) + "\n")
        second = inventory(self.photos, order)
        self.assertEqual([row["name"] for row in unique_rows(second)], names)
        self.assertEqual(first["content_sha256"], second["content_sha256"])
        self.assertNotEqual(first["sequence_sha256"], second["sequence_sha256"])
        order.write_text("\n".join(names[:-1]))
        with self.assertRaisesRegex(ValueError, "exactly once"):
            inventory(self.photos, order)

    def test_unreadable_and_external_links_are_reported(self):
        (self.photos / "broken.jpg").write_text("broken")
        outside = self.root / "outside.png"
        Image.new("RGB", (32, 24)).save(outside)
        (self.photos / "external.png").symlink_to(outside)
        data = inventory(self.photos)
        self.assertEqual(len(unique_rows(data)), 40)
        self.assertEqual({row["name"] for row in data["skipped"]}, {"broken.jpg", "external.png"})

    def test_prepare_uses_all_photos_without_modifying_originals(self):
        data = inventory(self.photos)
        before = {row["name"]: row["sha256"] for row in data["photos"]}
        stage = prepare(self.photos, self.root / "prepared", data)
        receipts = json.loads((stage / "index.json").read_text())["receipts"]
        self.assertEqual(len(receipts), 40)
        self.assertEqual(before, {path.name: sha256(path) for path in self.photos.iterdir()})
        self.assertFalse((stage / "labels").exists())

    def test_preparation_rejects_output_symlinks_and_changed_inputs(self):
        data = inventory(self.photos)
        work = self.root / "work"
        work.mkdir()
        (work / "images").symlink_to(self.photos)
        with self.assertRaisesRegex(ValueError, "Symlink"):
            prepare(self.photos, work, data)
        Image.new("RGB", (32, 24), "red").save(self.photos / "frame-0000.png")
        with self.assertRaisesRegex(ValueError, "changed"):
            prepare(self.photos, self.root / "another-work", data)

    def test_generated_paths_never_overlap_inputs_or_overwrite_results(self):
        for out in (self.photos, self.photos / "generated", self.root):
            args = self.args(); args.out = out
            with self.assertRaisesRegex(ValueError, "outside the input tree"):
                pipeline.run(args)
        args = self.args(); args.out.mkdir()
        (args.out / "important.txt").write_text("keep")
        with self.assertRaisesRegex(ValueError, "new output"):
            pipeline.run(args)
        self.assertEqual((args.out / "important.txt").read_text(), "keep")

    def test_backend_requests_never_silently_fall_back(self):
        for device in ("mps", "cuda"):
            with self.assertRaisesRegex(ValueError, "CPU-only"):
                pipeline.run(self.args("--device", device))
        self.assertFalse((self.root / "result").exists())

    def test_inventory_only_does_not_reconstruct_and_counts_every_input(self):
        with patch("house2mesh.pipeline.prepare") as prepare_mock:
            report = pipeline.run(self.args("--inventory-only"))
        prepare_mock.assert_not_called()
        self.assertEqual(report["unique_inputs"], 40)
        self.assertEqual(report["status"], "inventory_complete")
        self.assertFalse((self.root / "result/primary.glb").exists())
        self.assertTrue(report["inventory_only"])
        self.assertEqual(report["components"], [])

    def test_failed_camera_stage_leaves_an_honest_report(self):
        with patch("house2mesh.placement.solve", side_effect=RuntimeError("fixture failure")), \
             patch("house2mesh.pipeline.shutil.which", return_value="/fixture/tool"):
            with self.assertRaisesRegex(RuntimeError, "fixture failure"):
                pipeline.run(self.args())
        report = json.loads((self.root / "result/run.json").read_text())
        self.assertEqual(report["status"], "failed")
        self.assertEqual(report["unique_inputs"], 40)
        self.assertTrue(report["work_retained"])
        self.assertFalse((self.root / "result/primary.glb").exists())

    def test_sequence_proposals_allow_filename_gaps(self):
        names = ["001.jpg", "008.jpg", "042.jpg", "099.jpg"]
        self.assertEqual(candidate_pairs(None, None, names, neighbors=1),
                         [("001.jpg", "008.jpg"), ("008.jpg", "042.jpg"), ("042.jpg", "099.jpg")])

    def test_atomic_json_preserves_previous_value_on_failure(self):
        target = self.root / "data.json"
        write_json(target, {"before": True})
        with patch("house2mesh.inputs.os.replace", side_effect=OSError("failed replace")):
            with self.assertRaises(OSError):
                write_json(target, {"after": True})
        self.assertEqual(json.loads(target.read_text()), {"before": True})

    def test_mesh_and_camera_export_use_the_same_coordinate_system(self):
        options = pc.SyntheticDatasetOptions(num_rigs=1, num_frames_per_rig=3, num_points3D=30)
        model = pc.synthesize_dataset(options)
        model_path = self.root / "model"; model_path.mkdir(); model.write(model_path)
        surface = self.root / "surface.ply"
        original = trimesh.creation.box()
        original.export(surface)
        rows = [{"image": image.name, "name": "original-" + image.name}
                for image in sorted(model.images.values(), key=lambda item: item.image_id)]
        target = self.root / "mesh.glb"
        info = export_component(model_path, surface, target, rows)
        cameras = json.loads(target.with_suffix(".cameras.json").read_text())
        self.assertEqual(info["triangles"], 12)
        self.assertEqual(info["camera_count"], 3)
        self.assertTrue(np.allclose(np.array(cameras["cameras"][0]["world_from_camera"])[:3, 3], 0, atol=1e-10))
        transform = np.asarray(cameras["glb_from_sfm"])
        expected = trimesh.transform_points(original.vertices, transform)
        exported = trimesh.load(target, force="mesh", process=False)
        self.assertTrue(np.allclose(exported.bounds, [expected.min(axis=0), expected.max(axis=0)], atol=1e-5))


if __name__ == "__main__":
    unittest.main()
