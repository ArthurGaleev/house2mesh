import unittest
import json
from pathlib import Path
import tempfile
import numpy as np
from house2mesh.dense_geometry import consistent_pixels, upright_transform, camera_view_export


class DenseGeometryTests(unittest.TestCase):
    def test_camera_view_can_transfer_an_independent_group_without_a_mesh(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, run = root/'source', root/'camera-only'
            source.mkdir(); run.mkdir()
            (source/'cameras.json').write_text(json.dumps({'cameras':[{'name':'shared', 'world_from_camera':np.eye(4).tolist()}]}))
            poses = [np.eye(4), np.eye(4)]
            poses[0][:3,3] = [5,2,1]
            poses[1][:3,3] = [6,3,2]
            rows = [{'name':str(i), 'original':'shared' if i == 0 else 'other',
                     'world_to_camera':np.linalg.inv(p).tolist()} for i,p in enumerate(poses)]
            reference = {'reference_image':'absent-from-this-group', 'up':[0,1,0], 'front':[0,0,1]}
            view = camera_view_export(run, rows, {'inherited_viewing_reference':reference, 'reused_from':str(source)})
            self.assertEqual(view['upright']['transfer_image'], 'shared')
            np.testing.assert_allclose(view['upright']['up'], [0,-1,0], atol=1e-12)
            a,b = [np.array(c['world_from_camera']) for c in view['cameras']]
            np.testing.assert_allclose(np.linalg.inv(a)@b, np.linalg.inv(poses[0])@poses[1], atol=1e-12)
            self.assertFalse((source/'primary.glb').exists())
            for row in rows:
                row['original'] = 'unrelated-' + row['original']
            separate = camera_view_export(run, rows, {'inherited_viewing_reference':reference, 'reused_from':str(source)})
            self.assertIn('No shared source camera', separate['upright']['reference_transfer'])
            self.assertNotIn('transfer_image', separate['upright'])

    def test_translated_camera_plane_agrees_and_free_space_disagrees(self):
        depth = np.full((7, 9), 2., np.float32)
        k = np.array([[10., 0, 4], [0, 10, 3], [0, 0, 1]])
        first = np.eye(4)
        second = np.eye(4)
        second[0, 3] = -.2
        good, conflicts = consistent_pixels(depth, k, first, depth, k, second, .01)
        self.assertTrue(good[:, 1:].all())
        self.assertFalse(good[:, 0].any())
        self.assertFalse(conflicts.any())
        good, conflicts = consistent_pixels(depth, k, first, depth * 2, k, second, .01)
        self.assertFalse(good.any())
        self.assertTrue(conflicts[:, 1:].all())

    def test_rotated_camera_uses_axial_depth_in_one_world_frame(self):
        k = np.array([[60., 0, 31], [0, 60., 23], [0, 0, 1]])
        yy, xx = np.mgrid[:48, :64]
        rays = np.stack([xx, yy, np.ones_like(xx)], axis=-1) @ np.linalg.inv(k).T
        angle = np.radians(12.)
        c, s = np.cos(angle), np.sin(angle)
        pose = np.eye(4)
        pose[:3, :3] = [[c, 0, s], [0, 1, 0], [-s, 0, c]]
        pose[:3, 3] = [.2, .1, .15]
        world_rays = rays @ pose[:3, :3].T
        source = ((3. - pose[2, 3]) / world_rays[..., 2]).astype(np.float32)
        target = np.full((48, 64), 3., np.float32)
        good, conflicts = consistent_pixels(target, k, np.eye(4), source, k, np.linalg.inv(pose), .01)
        self.assertGreater(good.sum(), .6 * target.size)
        self.assertFalse(conflicts.any())

    def test_upright_rotation_preserves_relative_camera_geometry(self):
        up = np.array([1., 0, 0])
        poses, verticals = {}, {}
        for i, angle in enumerate([0., .3, .7, 1.]):
            c, s = np.cos(angle), np.sin(angle)
            pose = np.eye(4)
            pose[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
            pose[:3, 3] = [i, i * .2, i * .3]
            poses[str(i)] = pose
            verticals[str(i)] = pose[:3, :3].T @ up
        transform, info = upright_transform(poses, verticals)
        np.testing.assert_allclose(transform[:3, :3] @ up, [0, 1, 0], atol=1e-12)
        self.assertAlmostEqual(np.linalg.det(transform[:3, :3]), 1)
        np.testing.assert_allclose(np.linalg.inv(transform @ poses['1']) @ (transform @ poses['3']),
                                   np.linalg.inv(poses['1']) @ poses['3'], atol=1e-12)
        self.assertEqual(info['inliers'], 4)


if __name__ == '__main__':
    unittest.main()
