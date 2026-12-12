"""Attached checkpoints must be complete, pinned and usable without download fallback."""
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


spec = importlib.util.spec_from_file_location("setup_omega", Path(__file__).resolve().parents[1] / "scripts/setup_vidmap_omega.py")
setup = importlib.util.module_from_spec(spec)
spec.loader.exec_module(setup)


class OmegaWeightsTests(unittest.TestCase):
    def setUp(self):
        environment = patch.dict(os.environ, {'HOUSE2MESH_MODELS_DIR': ''})
        environment.start()
        self.addCleanup(environment.stop)

    def bundle(self, directory):
        directory.mkdir()
        names = {"matcher": "romaomega.pth", "backbone": "vggt_omega_1b_512.pt",
                 "vgg19bn_initialization": "vgg19_bn-c79401a0.pth"}
        pins, files = {}, {}
        for key, name in names.items():
            path = directory / name
            path.write_bytes((key + "-checkpoint").encode())
            checksum = setup.digest(path)
            pins[key] = {"sha256": checksum}
            files[key] = {"filename": name, "sha256": checksum, "bytes": path.stat().st_size}
        pins["backbone"]["filename"] = names["backbone"]
        manifest = {"schema": setup.WEIGHTS_SCHEMA, "pins_sha256": setup.pins_digest(pins), "files": files}
        (directory / setup.WEIGHTS_MANIFEST).write_text(json.dumps(manifest))
        return pins, manifest

    def test_valid_bundle_links_exact_bytes_without_downloading(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            pins, manifest = self.bundle(root / "input")
            with patch.object(setup.urllib.request, "urlretrieve", side_effect=AssertionError("Network forbidden")):
                report = setup.use_local_weights(root / "input", root / "project", pins)
            self.assertFalse(report["external_weight_downloads"])
            for key, path in setup.weight_paths(root / "project", pins).items():
                self.assertTrue(path.is_symlink())
                self.assertEqual(setup.digest(path), manifest["files"][key]["sha256"])

    def test_corruption_or_missing_weight_creates_no_partial_install(self):
        for missing in (False, True):
            with self.subTest(missing=missing), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                pins, _ = self.bundle(root / "input")
                path = root / "input" / pins["backbone"]["filename"]
                if missing:
                    path.unlink()
                else:
                    path.write_bytes(b"x" * path.stat().st_size)
                with self.assertRaises(ValueError):
                    setup.use_local_weights(root / "input", root / "project", pins)
                self.assertFalse((root / "project").exists())

    def test_changed_pins_and_filename_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            pins, manifest = self.bundle(root / "input")
            with self.assertRaisesRegex(ValueError, "pins"):
                setup.verify_weights_bundle(root / "input", {**pins, "new_revision": "changed"})
            manifest["files"]["matcher"]["filename"] = "../romaomega.pth"
            (root / "input" / setup.WEIGHTS_MANIFEST).write_text(json.dumps(manifest))
            with self.assertRaisesRegex(ValueError, "filename"):
                setup.verify_weights_bundle(root / "input", pins)

    def test_attached_mode_never_enters_public_download_branch(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            license_path = root / "source/third_party/vggtomega/LICENSE"
            license_path.parent.mkdir(parents=True)
            license_path.write_text("upstream terms")
            report = {"external_weight_downloads": False}
            with patch.object(setup, "SOURCE", root / "source"), patch.object(setup, "ASSETS", root / "assets"), \
                 patch.object(setup, "prepare_source") as prepare, \
                 patch.object(setup, "use_local_weights", return_value=report) as local, \
                 patch.object(setup, "download", side_effect=AssertionError("Network forbidden")) as download, \
                 patch("sys.argv", ["setup", "--weights-dir", str(root / "input"), "--weights-report", str(root / "report.json")]):
                setup.main()
            local.assert_called_once_with(root / "input")
            prepare.assert_called_once()
            download.assert_not_called()
            self.assertEqual(json.loads((root / "report.json").read_text()), report)


if __name__ == "__main__":
    unittest.main()
