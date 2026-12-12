"""Real native registration must never seed unrelated initializer gauges together."""
import json
from pathlib import Path
import tempfile
import unittest

import h5py
import numpy as np
import pycolmap

from house2mesh.inputs import sha256, write_json
from house2mesh.keystone_components import POLICY, append_independent_model, refine_components, write_branch_inputs
from keystone.config import Config
from keystone.io import write_cameras
from tests.test_keystone import reconstruction, refine_with_rounds, supported_model


def fixture(root, connected):
    n = 12
    names = [f'{i:03d}.png' for i in range(n)]
    rng = np.random.default_rng(47)
    points = rng.uniform([-1., -.8, 4.], [1., .8, 7.], (150, 3))
    poses = np.repeat(np.eye(4)[None], n, axis=0)
    poses[:, 0, 3] = np.linspace(-1., 1., n)
    poses[:, 1, 3] = .15 * np.sin(np.arange(n))
    k = np.array([[450., 0, 320], [0, 450., 240], [0, 0, 1.]])
    pixel = []
    for pose in poses:
        q = (points - pose[:3, 3]) @ k.T
        pixel.append(q[:, :2] / q[:, 2:])
    # The second native group has a different gauge; its exact pixels do not.
    initial = poses.copy()
    initial[6:11, :3, 3] = initial[6:11, :3, 3] * 1000 + [100., -200., 300.]
    initial[11] = np.nan
    path = root / 'source.h5'
    with h5py.File(path, 'w') as f:
        pred, match = f.create_group('cameras'), f.create_group('matches')
        for g in (pred, match):
            g.create_dataset('image_names', data=names, dtype=h5py.string_dtype())
        sizes = np.tile([480, 640], (n, 1))
        write_cameras(pred, initial, np.repeat(k[None], n, axis=0), sizes, source='colmap')
        match.create_dataset('original_image_sizes', data=sizes)
        features, pairs = match.create_group('features'), match.create_group('matches')
        for i in range(n):
            features.create_group(str(i)).create_dataset('feats', data=pixel[i])
        for i in range(n):
            for j in range(i+1, n):
                if not connected and ((i < 6) != (j < 6) or j == 11):
                    continue
                p = pairs.create_group(f'{i}_{j}')
                p.attrs.update(image_indices=[i,j], complete=True)
                p.create_dataset('matches', data=np.column_stack([np.arange(len(points))]*2).astype(np.uint32))
        match.attrs['complete'] = True
    (root / 'initial').mkdir()
    write_json(root / 'initial/gluemap-import.json', {'component_policy': POLICY, 'source_components': [
        {'source_group': 0, 'camera_count': 6, 'names': names[:6]},
        {'source_group': 1, 'camera_count': 5, 'names': names[6:11]}]})
    return path, names, poses


class ComponentRegistrationTests(unittest.TestCase):
    def run_case(self, root, path):
        config = Config(dataset='test', root=root/'inputs', output=root/'keystone',
                        shared_camera=True, camera_model='PINHOLE')
        with h5py.File(path) as f:
            return refine_components(root, f['cameras'], f['matches'], config, 5, 'conditioned',
                                     refine_with_rounds, supported_model)

    def test_native_pnp_places_other_gauge_from_matches_and_preserves_cache(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder);path,names,expected = fixture(root, True)
            digest = sha256(path)
            model, report = self.run_case(root, path)
            self.assertEqual(model.num_reg_images(), 12)
            self.assertEqual(report['branches'][0]['registered'], 6)
            self.assertEqual(report['branches'][1]['status'], 'already_registered')
            centres = np.array([model.find_image_with_name(n).projection_center() for n in names])
            # The second group's factor-1000 coordinates never enter this solve.
            self.assertLess(np.max(np.linalg.norm(centres - expected[:,:3,3], axis=1)), .01)
            self.assertEqual(sha256(path), digest)
            before = model.compute_num_observations()
            replay, _ = self.run_case(root, path)
            self.assertEqual(replay.compute_num_observations(), before)

    def test_unlinked_gauges_stay_disjoint_with_independent_intrinsics(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder);path,names,_ = fixture(root, False)
            model, report = self.run_case(root, path)
            self.assertEqual(model.num_reg_images(), 11)
            self.assertEqual(report['unregistered_names'], [names[11]])
            self.assertEqual([b['supported'] for b in report['branches']], [6,5])
            self.assertEqual(model.num_cameras(), 2)
            for point in model.points3D.values():
                groups = {e.image_id <= 6 for e in point.track.elements}
                self.assertEqual(len(groups), 1)

    def test_subset_keeps_exact_pairs_and_masks_every_nonseed_pose(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder);path,names,_ = fixture(root, True)
            with h5py.File(path) as f:
                write_branch_inputs(root/'subset.h5', f['cameras'], f['matches'], [1,6,8,11], {names[6], names[8]})
                with h5py.File(root/'subset.h5') as sub:
                    self.assertEqual(sub['matches/image_names'].asstr()[:].tolist(), [names[i] for i in [1,6,8,11]])
                    self.assertEqual(np.isfinite(sub['cameras/cam_poses'][:]).all(axis=(1,2)).tolist(), [False,True,True,False])
                    np.testing.assert_array_equal(sub['matches/features/1/feats'][:], f['matches/features/6/feats'][:])
                    np.testing.assert_array_equal(sub['matches/matches/0_2/matches'][:], f['matches/matches/1_8/matches'][:])
                    self.assertEqual(list(sub['matches/matches/0_2'].attrs['image_indices']), [0,2])

    def test_aggregation_preserves_each_camera_and_rejects_duplicate_image(self):
        a = reconstruction()
        a.deregister_frame(a.images[4].frame_id);a.deregister_frame(a.images[5].frame_id)
        result = pycolmap.Reconstruction()
        ids = {f'{i}.png': i+10 for i in range(1,6)}
        append_independent_model(result, a, ids)
        for i in a.reg_image_ids():
            np.testing.assert_array_equal(result.images[ids[a.images[i].name]].cam_from_world().matrix(), a.images[i].cam_from_world().matrix())
        with self.assertRaisesRegex(ValueError, 'duplicate an image'):
            append_independent_model(result, a, ids)


if __name__ == '__main__':
    unittest.main()
