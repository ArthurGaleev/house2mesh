"""Saved-result discovery and file boundaries, without model dependencies."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location("serve_viewer", Path(__file__).resolve().parents[1] / "scripts/serve_viewer.py")
viewer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(viewer)


class ViewerCatalogTests(unittest.TestCase):
    def test_prepare_assets_mode_never_contacts_or_starts_a_server(self):
        with patch("sys.argv", ["viewer", "--prepare-assets"]), \
             patch.object(viewer, "check_existing") as probe, \
             patch.object(viewer, "prepare_assets") as prepare, \
             patch.object(viewer, "ThreadingHTTPServer") as server:
            viewer.main()
        prepare.assert_called_once_with()
        probe.assert_not_called()
        server.assert_not_called()

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def make_run(self, name, record, files):
        folder = self.root / "output" / name
        folder.mkdir(parents=True)
        (folder / "run.json").write_text(json.dumps(record))
        for filename in files:
            path = folder / filename
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"fixture")
        return folder

    def test_two_schemas_keep_coordinates_and_camera_counts_distinct(self):
        baseline = self.make_run("baseline", {"method":"colmap-openmvs", "status":"partial", "registered_inputs":3,
            "components":[{"id":0,"asset":"components/a.glb","cameras":"components/a.json","registered":["a","b"],"triangles":10},
                          {"id":1,"registered":["c"]}]}, ["components/a.glb","components/a.json","colour/a.glb"])
        (baseline / "display-colours.json").write_text(json.dumps({"components":{"0":{"asset":"colour/a.glb"}}}))
        self.make_run("learned", {"method":"DA3-Streaming", "status":"completed", "mesh":"primary.glb", "cameras":"cameras.json",
            "predicted_cameras":5,"fusion":{"triangles":20},"quality":"globally_distorted"}, ["primary.glb","cameras.json"])
        entries, paths = viewer.discover(self.root)
        entries = {e["id"]:e for e in entries}
        self.assertEqual(entries["baseline"]["camera_kind"], "registered")
        self.assertEqual(entries["baseline"]["camera_count"], 3)
        self.assertEqual(len(entries["baseline"]["items"]), 1)
        self.assertEqual(entries["baseline"]["items"][0]["camera_count"], 2)
        self.assertIn("2 independent", entries["baseline"]["note"])
        self.assertEqual(entries["learned"]["camera_kind"], "predicted")
        self.assertIn("distorted", entries["learned"]["note"])
        self.assertIn("/runs/baseline/colour/a.glb", paths)
        self.assertNotIn("/runs/baseline/run.json", paths)

    def test_bad_and_incomplete_run_does_not_hide_other_meshes(self):
        self.make_run("good", {"method":"future","mesh":"primary.glb"}, ["primary.glb"])
        pending = self.make_run("pending", {"method":"future","status":"running"}, [])
        broken = self.root / "output" / "broken"
        broken.mkdir(); (broken / "run.json").write_text("{")
        entries, _ = viewer.discover(self.root)
        self.assertEqual({e["id"] for e in entries}, {"good", "pending"})
        self.assertEqual(next(e for e in entries if e["id"]==pending.name)["items"], [])

    def test_traversal_and_external_symlinks_are_not_served(self):
        outside = self.root / "private.txt"; outside.write_text("private")
        run = self.make_run("escape", {"mesh":"../../private.txt"}, [])
        (run / "linked.glb").symlink_to(outside)
        for value in ["../../private.txt", str(outside), "linked.glb", "..\\private.txt"]:
            self.assertIsNone(viewer.asset_path(run, value))
        entries, paths = viewer.discover(self.root)
        self.assertEqual(entries[0]["items"], [])
        self.assertEqual(paths, {})

    def test_catalog_discovers_new_runs_without_a_manual_index(self):
        self.assertEqual(viewer.discover(self.root)[0], [])
        self.make_run("new experiment", {"mesh":"primary.glb"}, ["primary.glb"])
        entries, paths = viewer.discover(self.root)
        self.assertEqual(entries[0]["id"], "new experiment")
        self.assertEqual(entries[0]["items"][0]["asset"], "/runs/new%20experiment/primary.glb")
        self.assertIn("/runs/new experiment/primary.glb", paths)

    def test_sparse_omega_is_named_separately_from_dense_omega(self):
        self.make_run('omega', {'method': 'ImLoc-style · RoMa-Ω · Fixed Keystone cameras', 'mesh': 'primary.glb',
            'camera_control': {'config': {'matcher': 'RoMa-Omega', 'refinement_rounds': 5, 'refinement_coordinates': 'conditioned'},
                               'initialization': {'config': {'native_depth_window': 5, 'temporal_smoothing': 'off'}}}}, ['primary.glb'])
        entry = viewer.discover(self.root)[0][0]
        self.assertEqual(entry['title'], 'VidMap 5-view · No temporal smoothing → Keystone RoMa-Ω · 5 rounds → Ω · Conditioned cameras')

    def test_workflow_meshes_have_stable_nested_ids_without_intermediate_entries(self):
        self.make_run("workflow/mesh", {"mesh": "primary.glb", "started_utc": "2026-12-12"}, ["primary.glb"])
        self.make_run("workflow/cameras", {"status": "completed"}, [])
        (self.root / "output/workflow/workflow.json").write_text(json.dumps({"schema_version": 1,
            "steps": [{"output": "cameras"}, {"output": "mesh"}]}))
        entries, paths = viewer.discover(self.root)
        self.assertEqual([entry["id"] for entry in entries], ["workflow/mesh"])
        self.assertEqual(entries[0]["items"][0]["asset"], "/runs/workflow%2Fmesh/primary.glb")
        self.assertIn("/runs/workflow/mesh/primary.glb", paths)

    def test_workflow_cannot_expose_undeclared_or_external_runs(self):
        self.make_run("workflow/private", {"mesh": "primary.glb"}, ["primary.glb"])
        outside = self.root / "external"
        outside.mkdir()
        (outside / "run.json").write_text(json.dumps({"mesh": "secret.glb"}))
        (outside / "secret.glb").write_bytes(b"secret")
        (self.root / "output/workflow/link").symlink_to(outside, target_is_directory=True)
        (self.root / "output/workflow/workflow.json").write_text(json.dumps({"schema_version": 1,
            "steps": [{"output": "../../external"}, {"output": str(outside)}, {"output": "link"}]}))
        self.assertEqual(viewer.discover(self.root), ([], {}))

    def test_optimized_keyframes_and_exported_upright_are_not_predicted_coverage(self):
        self.make_run("vidmap", {"method":"VidMap", "mesh":"primary.glb", "unique_inputs":926,
            "registered_inputs":300, "automatic_keyframes":350,
            "upright":{"up":[0,1,0], "source":"native bootstrap"}}, ["primary.glb"])
        entry = viewer.discover(self.root)[0][0]
        self.assertEqual(entry["camera_count"], 300)
        self.assertEqual(entry["camera_kind"], "optimized")
        self.assertIn("350 automatic", entry["note"])
        self.assertEqual(entry["items"][0]["upright"]["up"], [0,1,0])

    def test_native_prior_windows_have_distinct_experiment_labels(self):
        self.make_run("omega-w5", {"method":"VidMap + native depth priors + consistent TSDF",
            "config":{"matcher":"romaomega", "depth_source":"native", "native_depth_window":5}}, [])
        entry = viewer.discover(self.root)[0][0]
        self.assertEqual(entry["title"], "VidMap · RoMa-Ω · Native depth · 5-view priors")

    def test_geocalib_has_a_distinct_experiment_label(self):
        self.make_run("omega-geocalib", {"method":"VidMap + native depth priors + consistent TSDF",
            "config":{"matcher":"romaomega", "depth_source":"native", "native_depth_window":5,
                      "calibration":"geocalib"}}, [])
        entry = viewer.discover(self.root)[0][0]
        self.assertEqual(entry["title"], "VidMap · RoMa-Ω · Native depth · 5-view priors · GeoCalib")

    def test_smoothing_off_has_a_distinct_experiment_label(self):
        self.make_run("omega-no-smoothing", {"method":"VidMap + native depth priors + consistent TSDF",
            "device":"mps", "reuse_frontend":True, "reuse_depth":True,
            "config":{"matcher":"romaomega", "depth_source":"native", "native_depth_window":5,
                      "temporal_smoothing":"off"}}, [])
        entry = viewer.discover(self.root)[0][0]
        self.assertEqual(entry["title"], "VidMap · RoMa-Ω · Native depth · 5-view priors · No temporal smoothing")
        self.assertEqual(entry["device"], "CPU (frontend reused)")

    def test_ba_only_smoothing_has_a_distinct_experiment_label(self):
        self.make_run("omega-ba-only", {"method":"VidMap + native depth priors + consistent TSDF",
            "config":{"matcher":"romaomega", "depth_source":"native", "native_depth_window":5,
                      "temporal_smoothing":"ba-only"}}, [])
        entry = viewer.discover(self.root)[0][0]
        self.assertEqual(entry["title"], "VidMap · RoMa-Ω · Native depth · 5-view priors · BA-only smoothing")

    def test_solv3r_is_not_mislabeled_as_a_vidmap_initializer(self):
        self.make_run("solv3r", {"method": "Keystone · Solv3R initialization · Conditioned DA3",
            "initializer": "solv3r", "initialization": {"model": "solv3r"},
            "config": {"refinement_rounds": 5}, "status": "running"}, [])
        entry = viewer.discover(self.root)[0][0]
        self.assertEqual(entry["title"], "Keystone · Solv3R init · LoMa-B · 5 rounds")
        self.assertEqual(entry["items"], [])

    def test_loma_r_has_a_distinct_matcher_label(self):
        self.make_run("loma-r", {"method": "Keystone · VidMap initialization · Conditioned DA3",
            "initialization": {"config": {"matcher": "romaomega", "native_depth_window": 5,
                                          "temporal_smoothing": "off"}},
            "config": {"matcher": "LoMaR", "refinement_rounds": 5}, "status": "running"}, [])
        entry = viewer.discover(self.root)[0][0]
        self.assertEqual(entry["title"], "Keystone · RoMa-Ω 5-view init · LoMa-R · No smoothing · 5 rounds")


if __name__ == "__main__":
    unittest.main()
