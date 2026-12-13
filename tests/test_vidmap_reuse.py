"""Prevent stale geometry or changed observations from masquerading as match reuse."""
import copy
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

from house2mesh.vidmap_reuse import (OBSERVATION_TABLES, observation_hashes,
                                    require_prior_only_change, require_calibration_only_mapping_change,
                                    require_mapping_reuse_change, reuse_depth, validate_match_provenance)


class MatchReuseTests(unittest.TestCase):
    def test_camera_only_keeps_priors_skips_meshing_and_verifies_the_seed_on_resume(self):
        from house2mesh import vidmap
        from house2mesh.inputs import write_json
        from scripts.stages.export_vidmap_cameras import seal_vidmap_cameras

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            photos, out = root / "photos", root / "seed"
            photos.mkdir()
            for i in range(3):
                Image.new("RGB", (28, 28), (i, 1, 0)).save(photos / f"{i}.png")
            pins = json.loads((vidmap.ROOT / "runtime/vidmap/sources.json").read_text())
            command = ["vidmap", "--photos", str(photos), "--out", str(out), "--device", "cpu",
                       "--native-depth-window", "5", "--camera-only"]

            def revision(cmd, **kwargs):
                return pins[Path(cmd[2]).name]["revision"] if cmd[1] == "-C" else "test"

            def stage(cmd, **kwargs):
                if "--camera-only" not in cmd:
                    return
                rows = json.loads((out / "frame_map.json").read_text())
                for row in rows:
                    row.update(name=row["image"].removeprefix("inputs/"), width=28, height=28,
                               intrinsics_colmap=[[30, 0, 14], [0, 30, 14], [0, 0, 1]], neighbours=[],
                               world_to_camera=[[1, 0, 0, row["index"]], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
                write_json(out / "optimized_cameras.json", {"cameras": rows})
                write_json(out / "sparse_depth_samples.json", {r["name"]: [[1, 2, 3]] for r in rows})
                write_json(out / "coverage.json", {"optimized_cameras": len(rows)})
                (out / "vidmap/rec").mkdir(parents=True)
                for name in ("cameras", "images", "points3D"):
                    (out / f"vidmap/rec/{name}.bin").write_bytes(b"native model")
                seal_vidmap_cameras(out)

            with patch("house2mesh.vidmap_patch.activate", return_value={}), patch("sys.argv", command), \
                    patch.object(vidmap, "subprocess") as process:
                process.check_output.side_effect = revision
                process.run.side_effect = stage
                vidmap.main()
                saved = json.loads((out / "run.json").read_text())
                self.assertEqual(saved["status"], "cameras_exported")
                self.assertEqual(saved["completed_stages"], ["frontend", "mapping", "cameras"])
                self.assertEqual(set(saved["stage_seconds"]), {"prepare", "frontend", "mapping", "cameras"})
                frontend = saved["stage_commands"]["frontend"]
                self.assertIn("depth.backend.window_size=5", frontend)
                self.assertNotIn("--cache-depth-maps", frontend)
                self.assertFalse((out / "primary.glb").exists())
                self.assertFalse((out / "depth").exists())
                command.append("--resume")
                vidmap.main()
                (out / "vidmap/rec/images.bin").write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "Camera-only export changed"):
                    vidmap.main()
                self.assertEqual(process.run.call_count, 3)

    def test_preparation_failure_is_retryable_before_first_checkpoint(self):
        from house2mesh import vidmap
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            photos, out = root / "photos", root / "workflow/vidmap"
            photos.mkdir()
            for i in range(5):
                Image.new("RGB", (28, 28), (i, 0, 0)).save(photos / f"{i}.png")
            command = ["vidmap", "--photos", str(photos), "--out", str(out), "--prepare-only"]
            pins = json.loads((vidmap.ROOT / "runtime/vidmap/sources.json").read_text())
            def revision(cmd, **kwargs):
                return pins[Path(cmd[2]).name]["revision"] if cmd[1] == "-C" else "test"
            with patch("house2mesh.vidmap_patch.activate", return_value={}), \
                    patch("sys.argv", command), patch("subprocess.check_output", side_effect=revision):
                with patch.object(vidmap, "atomic_image", side_effect=OSError("interrupted")):
                    with self.assertRaisesRegex(OSError, "interrupted"):
                        vidmap.main()
                self.assertFalse(out.exists())
                vidmap.main()
                self.assertTrue(json.loads((out / "run.json").read_text())["source_sha256"])
                with self.assertRaisesRegex(ValueError, "new output"):
                    vidmap.main()
                command.append("--resume")
                vidmap.main()
            self.assertEqual(len(list((out / "inputs/cam0").glob("*.png"))), 5)

    def test_cleared_pairs_are_reusable_only_below_the_same_verification_minimum(self):
        mask = {"matchCount": 14, "loopClosureMatchIndices": [0, 13]}
        self.assertTrue(validate_match_provenance(mask, 0, 15))
        with self.assertRaises(ValueError):
            validate_match_provenance(mask, 0, 10)
        with self.assertRaises(ValueError):
            validate_match_provenance({**mask, "matchCount": 15}, 0, 15)
        with self.assertRaises(ValueError):
            validate_match_provenance({**mask, "loopClosureMatchIndices": [14]}, 14, 15)

    def test_window_change_does_not_authorize_changed_matching_or_depth_resolution(self):
        old = {"matcher": {"name": "romaomega"}, "depth": {"backend": {"window_size": 1, "process_res": 504}}}
        new = copy.deepcopy(old)
        new["depth"]["backend"]["window_size"] = 5
        require_prior_only_change(old, new)
        new["depth"]["backend"]["process_res"] = 756
        with self.assertRaises(ValueError):
            require_prior_only_change(old, new)
        new = copy.deepcopy(old)
        new["matcher"]["name"] = "romav2"
        with self.assertRaises(ValueError):
            require_prior_only_change(old, new)

    def test_native_calibration_presets_preserve_matching_and_other_mapping_settings(self):
        from argparse import Namespace
        from vidmap.configuration.build import build_frontend_config_from_args, build_mapping_config_from_args
        from vidmap.configuration.dump import config_to_dict
        frontend = [config_to_dict(build_frontend_config_from_args(Namespace(frontend_conf=name),
            ('matcher.name=romaomega', 'depth.backend.window_size=5', 'matcher.compile=false',
             'depth.backend.compile=false'))) for name in ('uncalib/base', 'uncalib/geocalib')]
        require_prior_only_change(*frontend)
        self.assertEqual(frontend[0]['depth'], frontend[1]['depth'])
        changed = copy.deepcopy(frontend[1])
        changed['keyframes']['selection']['lookahead_pruning'] = False
        with self.assertRaises(ValueError):
            require_prior_only_change(frontend[0], changed)
        mapping = [config_to_dict(build_mapping_config_from_args(Namespace(mapping_conf=name)))
                   for name in ('uncalib/base', 'uncalib/geocalib')]
        require_calibration_only_mapping_change(*mapping)
        changed = copy.deepcopy(mapping[1])
        changed['mapper']['gp']['temporal']['enabled'] = False
        with self.assertRaises(ValueError):
            require_calibration_only_mapping_change(mapping[0], changed)

    def test_depth_reuse_rejects_wrong_images_and_changed_payloads(self):
        from types import SimpleNamespace
        import h5py
        import numpy as np
        from vidmap.frontend.cache import (CacheMetadataMismatch, cache_metadata,
            mark_incremental_cache_complete, prepare_incremental_cache)
        from vidmap.frontend.depth import _depth_options_cache_config, _depth_ordered_inputs, da3_cache_identity
        from vidmap.frontend.options.depth import DepthEstimationOptions
        options = DepthEstimationOptions()
        names = ('cam0/test.png',)
        plan = SimpleNamespace(names=names, streams=(names,))
        snapshot = SimpleNamespace(image_content_fingerprint=lambda _: 'original-images')
        config = {'options': _depth_options_cache_config(options), 'backend': da3_cache_identity(options.backend)}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, run, verified = root/'source', root/'new', root/'verified'
            (source/'vidmap').mkdir(parents=True)
            run.mkdir(); verified.mkdir()
            (run/'run.json').write_text(json.dumps({'reused_from':str(source)}))
            paths = SimpleNamespace(depth_maps_path=run/'sampled.h5', full_depth_maps_path=run/'full.h5')
            for full, origin in ((False, verified/'depth_maps.h5'), (True, source/'vidmap/full_depth_maps.h5')):
                metadata = cache_metadata(stage='full_depth' if full else 'depth',
                    config={**config, 'native_resolution':True} if full else config,
                    ordered_inputs=_depth_ordered_inputs(names, 'original-images', (names,)),
                    upstream={} if full else {'sparse_features':'source-features'},
                    payload_format='per-image-full-depth-v2' if full else 'per-image-keypoint-depth')
                prepare_incremental_cache(origin, metadata)
                with h5py.File(origin, 'a') as file:
                    g=file.create_group(names[0])
                    shape=(2,2) if full else (2,)
                    g.create_dataset('depth', data=np.ones(shape, np.float32))
                    g.create_dataset('conf', data=np.ones(shape, np.float32))
                    g.create_dataset('valid', data=np.ones(shape, bool))
                    if full:
                        g.attrs['original_width']=2; g.attrs['original_height']=2
                mark_incremental_cache_complete(origin, metadata, names)
            reuse_depth(run, verified, paths, plan, options, snapshot)
            wrong = SimpleNamespace(image_content_fingerprint=lambda _: 'different-images')
            with self.assertRaises(CacheMetadataMismatch):
                reuse_depth(run, verified, paths, plan, options, wrong)
            with h5py.File(source/'vidmap/full_depth_maps.h5', 'a') as file:
                file[names[0]]['depth'][0,0]=2
            with self.assertRaises(CacheMetadataMismatch):
                reuse_depth(run, verified, paths, plan, options, snapshot)

    def test_smoothing_reuse_changes_both_native_stages_and_rejects_other_solver_changes(self):
        from argparse import Namespace
        from house2mesh.vidmap import mapping_overrides
        from vidmap.configuration.build import build_mapping_config_from_args
        from vidmap.configuration.dump import config_to_dict
        original = config_to_dict(build_mapping_config_from_args(Namespace(mapping_conf='uncalib/base')))
        disabled = config_to_dict(build_mapping_config_from_args(Namespace(mapping_conf='uncalib/base'),
                                  mapping_overrides('off')))
        for stage in ('gp', 'ba'):
            self.assertTrue(original['mapper'][stage]['temporal']['enabled'])
            self.assertFalse(disabled['mapper'][stage]['temporal']['enabled'])
        require_mapping_reuse_change(original, disabled)
        ba_only = config_to_dict(build_mapping_config_from_args(Namespace(mapping_conf='uncalib/base'),
                                 mapping_overrides('ba-only')))
        self.assertFalse(ba_only['mapper']['gp']['temporal']['enabled'])
        self.assertTrue(ba_only['mapper']['ba']['temporal']['enabled'])
        expected = copy.deepcopy(disabled)
        expected['mapper']['ba']['temporal']['enabled'] = True
        self.assertEqual(ba_only, expected)
        require_mapping_reuse_change(disabled, ba_only)
        self.assertEqual(ba_only['mapper']['ba']['temporal'], original['mapper']['ba']['temporal'])
        gp_only = config_to_dict(build_mapping_config_from_args(Namespace(mapping_conf='uncalib/base'),
                                 mapping_overrides('gp-only')))
        expected = copy.deepcopy(disabled)
        expected['mapper']['gp']['temporal']['enabled'] = True
        self.assertEqual(gp_only, expected)
        require_mapping_reuse_change(disabled, gp_only)
        self.assertEqual(gp_only['mapper']['gp']['temporal'], original['mapper']['gp']['temporal'])
        for stage, key, value in (('gp', 'second_pass_weight', 0), ('ba', 'weight', 0)):
            changed = copy.deepcopy(disabled)
            changed['mapper'][stage]['temporal'][key] = value
            with self.assertRaises(ValueError):
                require_mapping_reuse_change(original, changed)
        changed = copy.deepcopy(disabled)
        changed['mapper']['calibration']['vgc_focal_prior'] = False
        with self.assertRaises(ValueError):
            require_mapping_reuse_change(original, changed)

    def test_raw_matches_are_separate_from_inliers_and_camera_estimates(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "database.db"
            with sqlite3.connect(path) as db:
                for table in (*OBSERVATION_TABLES, "cameras", "two_view_geometries"):
                    db.execute(f"CREATE TABLE {table} (id INTEGER PRIMARY KEY, data BLOB)")
                    db.execute(f"INSERT INTO {table} VALUES (1, ?)", (b"original",))
            original = observation_hashes(path)
            with sqlite3.connect(path) as db:
                db.execute("DELETE FROM two_view_geometries")
                db.execute("UPDATE cameras SET data=?", (b"new calibration",))
            self.assertEqual(original, observation_hashes(path))
            with sqlite3.connect(path) as db:
                db.execute("UPDATE matches SET data=?", (b"changed matches",))
            self.assertNotEqual(original, observation_hashes(path))

    def test_depth_scale_fix_reuse_allows_only_the_added_native_default(self):
        from argparse import Namespace
        from vidmap.configuration.build import build_mapping_config_from_args
        from vidmap.configuration.dump import config_to_dict
        from house2mesh.vidmap import mapping_overrides
        old = config_to_dict(build_mapping_config_from_args(Namespace(mapping_conf='uncalib/base'),
                             mapping_overrides('off')))
        old['mapper']['ba']['depth'].pop('gross_outlier_threshold', None)
        new = copy.deepcopy(old)
        new['mapper']['ba']['depth']['gross_outlier_threshold'] = 2.0
        require_mapping_reuse_change(old, new, depth_scale_filtering='pr70')
        with self.assertRaises(ValueError):
            require_mapping_reuse_change(old, new)
        changed = copy.deepcopy(new)
        changed['mapper']['ba']['depth']['gross_outlier_threshold'] = 3.0
        with self.assertRaises(ValueError):
            require_mapping_reuse_change(old, changed, depth_scale_filtering='pr70')
        changed = copy.deepcopy(new)
        changed['mapper']['gp']['temporal']['second_pass_weight'] = 0
        with self.assertRaises(ValueError):
            require_mapping_reuse_change(old, changed, depth_scale_filtering='pr70')


if __name__ == "__main__":
    unittest.main()
