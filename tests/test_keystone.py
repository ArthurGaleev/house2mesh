"""Unconstrained native poses must not be mistaken for refined dense cameras."""
from pathlib import Path
from copy import deepcopy
import json
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pycolmap
import h5py

from scripts.stages.run_keystone import component_copy, supported_model, refine_with_rounds, dense_unit_similarity
from house2mesh.keystone_cache import check_match_file, check_reuse_identity, check_reused_files, reuse_matching


def reconstruction():
    rec = pycolmap.Reconstruction()
    rec.add_camera_with_trivial_rig(pycolmap.Camera(camera_id=1, model="PINHOLE", width=100, height=80,
                                                    params=[90, 90, 50, 40]))
    for i in range(1, 6):
        image = pycolmap.Image(name=f"{i}.png", image_id=i, camera_id=1,
                               keypoints=np.array([[50., 40.]]))
        rec.add_image_with_trivial_frame(image, pycolmap.Rigid3d(pycolmap.Rotation3d(), [i * .1, 0, 0]))
    rec.add_point3D(np.array([0., 0., 3.]), pycolmap.Track([pycolmap.TrackElement(i, 0) for i in (1, 2, 3)]))
    return rec


class SupportedPoseTests(unittest.TestCase):
    def test_excludes_isolated_and_connected_zero_observation_poses(self):
        native = reconstruction()
        model, audit = supported_model(native, {"refined": True, "component_image_ids": [[1, 2, 3, 4]]})
        self.assertEqual(set(model.reg_image_ids()), {1, 2, 3})
        self.assertEqual(set(native.reg_image_ids()), {1, 2, 3, 4, 5})
        self.assertEqual(model.num_points3D(), native.num_points3D())
        self.assertEqual(audit["native_registered_cameras"], 5)
        self.assertEqual(audit["supported_cameras"], 3)
        self.assertEqual([r["verified_graph_connected"] for r in audit["excluded_cameras"]], [True, False])
        for i in (1, 2, 3):
            np.testing.assert_array_equal(model.images[i].cam_from_world().matrix(), native.images[i].cam_from_world().matrix())

    def test_verified_edges_without_retained_tracks_do_not_join_gauges(self):
        native = reconstruction()
        native.add_point3D(np.array([3., 0., 4.]), pycolmap.Track([pycolmap.TrackElement(i, 0) for i in (4, 5)]))
        supported, audit = supported_model(native, {"refined": True, "component_image_ids": [[1, 2, 3, 4, 5]]})
        self.assertEqual(audit["retained_track_components"], [[1, 2, 3], [4, 5]])
        pieces = [component_copy(supported, ids) for ids in audit["retained_track_components"]]
        self.assertEqual([set(m.reg_image_ids()) for m in pieces], [{1, 2, 3}, {4, 5}])
        self.assertEqual(sum(m.num_points3D() for m in pieces), native.num_points3D())
        self.assertEqual(native.num_reg_images(), 5)
        with self.assertRaisesRegex(RuntimeError, "cut a retained 3D track"):
            component_copy(supported, [1, 2])

    def test_contradictory_point_support_is_not_silently_dropped(self):
        with self.assertRaisesRegex(RuntimeError, "outside the verified component"):
            supported_model(reconstruction(), {"refined": True, "component_image_ids": [[1, 2, 4, 5]]})

    def test_failed_refinement_is_not_exported(self):
        with self.assertRaisesRegex(RuntimeError, "only the initialization"):
            supported_model(reconstruction(), {"refined": False, "component_image_ids": [[1, 2, 3, 4, 5]]})


class DenseUnitTests(unittest.TestCase):
    def test_single_exploded_camera_cannot_collapse_meshing_units(self):
        target = np.random.default_rng(42).normal(size=(100, 3))
        rotation = pycolmap.Rotation3d([.1, -.2, .3]).matrix()
        scale, translation = 2.3, np.array([4., -3., 2.])
        source = (target - translation) @ rotation / scale
        source[17] = [1e7, -2e7, 3e7]
        before = source.copy()
        fitted, r, t, keep = dense_unit_similarity(source, target)
        self.assertEqual(np.flatnonzero(~keep).tolist(), [17])
        np.testing.assert_allclose(fitted, scale)
        np.testing.assert_allclose(r, rotation, atol=1e-12)
        np.testing.assert_allclose(t, translation, atol=1e-12)
        np.testing.assert_array_equal(source, before)
        # Excluding a centre from the unit fit must not move it back into the house.
        self.assertGreater(np.linalg.norm(fitted * (r @ source[17]) + t), 1e7)

    def test_scale_and_frame_changes_preserve_ordinary_layout_defects(self):
        target = np.random.default_rng(4).normal(size=(100, 3))
        source = target.copy()
        source[:20] += [3., 1., 0.]  # A displaced room is not a fit outlier.
        a, r, t, keep = dense_unit_similarity(source, target)
        self.assertTrue(keep.all())
        b, rb, tb, keepb = dense_unit_similarity(source * 1e-7 + [4., 3., 2.], target)
        np.testing.assert_array_equal(keepb, keep)
        np.testing.assert_allclose(b * 1e-7, a, rtol=1e-8)
        np.testing.assert_allclose(b * ((source * 1e-7 + [4., 3., 2.]) @ rb.T) + tb,
                                   a * (source @ r.T) + t, atol=2e-8)
        with self.assertRaisesRegex(ValueError, "Degenerate"):
            dense_unit_similarity(np.zeros((5, 3)), target[:5])


class RefinementRoundTests(unittest.TestCase):
    def test_only_native_outer_limit_changes_and_is_restored(self):
        from keystone import refinement as native
        from keystone.config import Config
        original = {k: v for k, v in vars(native).items() if k.isupper() and isinstance(v, (int, float, str, bool))}

        def solver(*args):
            active = {k: v for k, v in vars(native).items() if k in original}
            self.assertEqual(active, {**original, "NUM_ROUNDS": 20})
            return "model", {}

        config = Config(dataset="house", root=Path("."), output=Path("."), shared_camera=True)
        with patch("scripts.stages.run_keystone.refine_scene", side_effect=solver):
            _, report = refine_with_rounds(None, None, config, 20)
        self.assertEqual(report["outer_rounds"], 20)
        self.assertEqual(native.NUM_ROUNDS, original["NUM_ROUNDS"])
        with patch("scripts.stages.run_keystone.refine_scene", side_effect=RuntimeError("solver failed")):
            with self.assertRaisesRegex(RuntimeError, "solver failed"):
                refine_with_rounds(None, None, config, 20)
        self.assertEqual(native.NUM_ROUNDS, original["NUM_ROUNDS"])


class BaselineUnitTests(unittest.TestCase):
    def test_one_scale_preserves_displaced_rooms_and_handles_an_extreme_camera(self):
        from house2mesh.keystone_units import step_scale
        target = np.random.default_rng(8).normal(size=(80, 3))
        names = [str(i) for i in range(len(target))]
        reference = {"order": names, "centres": dict(zip(names, target)), "rule": "test", "source_run": "control"}
        source = target / 2.5
        source[20:40] += [3., 4., 1.]  # Room placement remains wrong after unit correction.
        source[61] = [1e7, 3e7, 1e7]
        before = source.copy()
        scale, audit = step_scale(dict(zip(names, source)), reference)
        self.assertAlmostEqual(scale, 2.5)
        self.assertEqual(audit["shared_steps"], 79)
        rotation = pycolmap.Rotation3d([.1, -.2, .3]).matrix()
        altered = 1e-5 * (source @ rotation.T) + [3., 2., 1.]
        other, _ = step_scale(dict(zip(names, altered)), reference)
        self.assertAlmostEqual(other * 1e-5, scale, places=8)
        np.testing.assert_array_equal(source, before)
        self.assertGreater(np.linalg.norm(scale * source[61]), 1e7)
        np.testing.assert_allclose(scale * source[20:40] - target[20:40], np.tile([7.5, 10., 2.5], (20, 1)))

    def test_missing_frames_are_not_bridged_and_self_reference_is_identity(self):
        from house2mesh.keystone_units import step_scale
        centres = {str(i): [float(i), 0., 0.] for i in range(8)}
        ref = {"order": list(centres), "centres": centres, "rule": "test", "source_run": "control"}
        scale, _ = step_scale(centres, ref)
        self.assertEqual(scale, 1.)
        sparse = {k: v for k, v in centres.items() if k in ("0", "2", "4", "6", "7")}
        with self.assertRaisesRegex(ValueError, "Fewer than three"):
            step_scale(sparse, ref)


class MatchingReuseTests(unittest.TestCase):
    def report(self):
        from house2mesh.keystone import code_identity
        return {"device": "mps", "input_sequence_sha256": "order", "input_content_sha256": "photos",
                "input_artifacts_sha256": {"inputs/0.png": "pixels"}, "vendor_identity": {"keystone": "pin"},
                "sources": {}, "initialization": {"run": "same-init"}, "source_commit": "test",
                "source_sha256": code_identity(), "matching_signature": "same-matching",
                "completed_stages": ["retrieval", "matching"], "stage_seconds": {},
                "config": {"refinement_rounds": 5, "depth_window": 12, "num_keypoints": 4}}

    def fixture(self, path):
        path.parent.mkdir(parents=True)
        with h5py.File(path, "w") as file:
            group = file.create_group("scenes/scene")
            group.attrs["complete"] = True
            group.create_dataset("image_names", data=["0.png", "1.png"], dtype=h5py.string_dtype())
            for i in range(2):
                group.create_dataset(f"features/{i}/feats", data=np.zeros((4, 2)))
            pair = group.create_group("matches/0_1")
            pair.attrs["complete"] = True
            pair.attrs["image_indices"] = (0, 1)
            pair.create_dataset("matches", data=np.array([[0, 1], [2, 3]]))

    def test_reuse_rejects_other_setting_or_source_changes(self):
        old = self.report()
        new = deepcopy(old)
        new["config"]["refinement_rounds"] = 20
        new["config"]["refinement_coordinates"] = "conditioned"
        new["config"]["depth_source"] = "camera_only"
        new["config"]["gluemap_join_filter"] = "dg"
        check_reuse_identity(old, new)
        for change in (lambda r: r["config"].update(depth_window=13),
                       lambda r: r.update(matching_signature="different"),
                       lambda r: r["input_artifacts_sha256"].update({"inputs/0.png": "changed"}),
                       lambda r: r["vendor_identity"].update(keystone="other")):
            invalid = deepcopy(new)
            change(invalid)
            with self.assertRaises(ValueError):
                check_reuse_identity(old, invalid)
        old["completed_stages"] = []
        with self.assertRaisesRegex(ValueError, "did not finish"):
            check_reuse_identity(old, new)

    def test_complete_cache_copied_independently_and_bound_to_resume(self):
        with tempfile.TemporaryDirectory() as temporary:
            source, out = Path(temporary) / "source", Path(temporary) / "new"
            matches = "keystone/house_matches.h5"
            self.fixture(source / matches)
            (source / "keystone/pairs.json").write_text("[[0, 1]]")
            (source / "keystone/house_retrieval.h5").write_bytes(b"descriptor-cache")
            (source / "run.json").write_text(json.dumps(self.report()))
            out.mkdir()
            (out / "frame_map.json").write_text(json.dumps([{"image": f"inputs/{i}.png"} for i in range(2)]))
            report = self.report()
            report["config"]["refinement_rounds"] = 20
            reuse_matching(source, out, report)
            self.assertNotEqual((source / matches).stat().st_ino, (out / matches).stat().st_ino)
            self.assertNotIn("refinement", report["completed_stages"])
            check_reused_files(out, report)
            with (out / matches).open("ab") as file:
                file.write(b"changed")
            with self.assertRaisesRegex(ValueError, "artifact changed"):
                check_reused_files(out, report)
            check_match_file(source / matches, ["0.png", "1.png"], [[0, 1]], 4)

    def test_independent_initializer_reuses_only_identical_uncalibrated_matching(self):
        old = self.report()
        new = deepcopy(old)
        new["matching_reuse_scope"] = "independent_initializer"
        new["initialization"] = {"model": "solv3r"}
        new["input_artifacts_sha256"]["reference/sparse/images.bin"] = "new-unit-reference"
        check_reuse_identity(old, new)
        for change in (lambda r: r["config"].update(matcher="LoMaR"),
                       lambda r: r["config"].update(calibrated=True),
                       lambda r: r["config"].update(chunk_size=30),
                       lambda r: r["input_artifacts_sha256"].update({"inputs/0.png": "different"})):
            invalid = deepcopy(new)
            change(invalid)
            with self.assertRaises(ValueError):
                check_reuse_identity(old, invalid)
        new.pop("matching_reuse_scope")
        with self.assertRaises(ValueError):
            check_reuse_identity(old, new)

    def test_incomplete_out_of_bounds_and_reordered_matches_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "data/matches.h5"
            self.fixture(path)
            with self.assertRaisesRegex(ValueError, "image order"):
                check_match_file(path, ["1.png", "0.png"], [[0, 1]], 4)
            with self.assertRaisesRegex(ValueError, "exactly the saved pairs"):
                check_match_file(path, ["0.png", "1.png"], [], 4)
            with h5py.File(path, "a") as file:
                file["scenes/scene/matches/0_1"].attrs["complete"] = False
            with self.assertRaisesRegex(ValueError, "incomplete cached pair"):
                check_match_file(path, ["0.png", "1.png"], [[0, 1]], 4)
            with h5py.File(path, "a") as file:
                file["scenes/scene/matches/0_1"].attrs["complete"] = True
                file["scenes/scene/matches/0_1/matches"][0, 0] = 4
            with self.assertRaisesRegex(ValueError, "Invalid or incomplete cached pair"):
                check_match_file(path, ["0.png", "1.png"], [[0, 1]], 4)


class RetrievalReuseTests(unittest.TestCase):
    def test_reuses_pairs_but_never_b_features_and_rejects_changed_inputs(self):
        from house2mesh.keystone_retrieval import reuse_retrieval, check_retrieval_identity, check_retrieval_file
        report = MatchingReuseTests().report()
        report["config"].update(matcher="LoMaB", layout="sequence", chunk_size=60, retrieval_neighbors=20)
        new = deepcopy(report)
        new["config"]["matcher"] = "LoMaR"
        new["completed_stages"] = []
        new["input_artifacts_sha256"]["meshing_reference.json"] = "units-only"
        check_retrieval_identity(report, new)
        with self.assertRaises(ValueError):
            check_reuse_identity(report, new)
        for change in (lambda r: r["config"].update(chunk_size=30),
                       lambda r: r["input_artifacts_sha256"].update({"inputs/0.png": "changed"}),
                       lambda r: r.update(matching_signature="changed-pair-code")):
            invalid = deepcopy(new)
            change(invalid)
            with self.assertRaises(ValueError):
                check_retrieval_identity(report, invalid)
        with tempfile.TemporaryDirectory() as folder:
            source, out = Path(folder) / "source", Path(folder) / "out"
            (source / "keystone/features").mkdir(parents=True)
            (source / "keystone/features/0.pt").write_bytes(b"must not copy")
            (source / "keystone/house_matches.h5").write_bytes(b"must not copy")
            (source / "keystone/pairs.json").write_text("[[0, 1]]")
            (source / "run.json").write_text(json.dumps(report))
            cache = source / "keystone/house_retrieval.h5"
            with h5py.File(cache, "w") as file:
                group = file.create_group("scenes/scene")
                group.attrs["complete"] = True
                group.create_dataset("image_names", data=["0.png", "1.png"], dtype=h5py.string_dtype())
                d = np.zeros((2, 8448), dtype=np.float16)
                d[:, 0] = 1.
                group.create_dataset("descriptors", data=d)
            out.mkdir()
            (out / "frame_map.json").write_text(json.dumps([{"image": f"inputs/{i}.png"} for i in range(2)]))
            reuse_retrieval(source, out, new)
            self.assertEqual(new["completed_stages"], ["retrieval"])
            self.assertFalse((out / "keystone/house_matches.h5").exists())
            self.assertFalse((out / "keystone/features").exists())
            self.assertNotEqual(cache.stat().st_ino, (out / "keystone/house_retrieval.h5").stat().st_ino)
            check_reused_files(out, new)
            with self.assertRaisesRegex(ValueError, "different image order"):
                check_retrieval_file(cache, ["1.png", "0.png"], [[0, 1]], report["config"])
            with self.assertRaisesRegex(ValueError, "Saved pairs differ"):
                check_retrieval_file(cache, ["0.png", "1.png"], [], report["config"])
            with (out / "keystone/pairs.json").open("a") as file:
                file.write(" ")
            with self.assertRaisesRegex(ValueError, "artifact changed"):
                check_reused_files(out, new)


if __name__ == "__main__":
    unittest.main()
