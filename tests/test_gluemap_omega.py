"""Coordinate/reuse checks for the GLUEMAP Omega handoff."""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch

from house2mesh.gluemap_omega import image_changes, import_omega, load_star_images, OmegaLocalInference
from house2mesh.gluemap_reuse import check_prefix_identity, prefix_identity, ROOT


class OmegaCoordinates(unittest.TestCase):
    def test_pixels_match_official_loader_including_portrait_crop_and_padding(self):
        import_omega()
        from vggt_omega.utils.load_fn import load_and_preprocess_images
        shapes = [(144,192), (192,144), (45,211), (213,43)]
        with tempfile.TemporaryDirectory() as tmp:
            paths = []
            for i, (h,w) in enumerate(shapes):
                yy, xx = np.mgrid[:h,:w]
                pixels = np.stack((xx % 256, yy % 256, (xx+yy) % 256), axis=-1).astype('uint8')
                path = Path(tmp) / f'{i}.png'
                Image.fromarray(pixels).save(path)
                paths.append(path)
            canvas, changes = image_changes(shapes)
            dataset = SimpleNamespace(images_path=[tmp]*4, images_list=[p.name for p in paths],
                images_shape_ori=shapes, omega_canvas=canvas, images_change=changes,
                images_ori=['not a usable prefix preloading cache']*4)
            actual, _, _, _ = load_star_images(dataset, [0,1,2,3])
            expected = load_and_preprocess_images(paths)
            self.assertTrue(torch.equal(actual, expected))
            # A different star membership must preserve each image's coordinate frame.
            subset, _, subset_changes, _ = load_star_images(dataset, [3,0])
            self.assertTrue(torch.equal(subset, actual[[3,0]]))
            self.assertEqual(subset_changes, [changes[3], changes[0]])

    def test_real_input_grid_and_camera_track_restoration(self):
        from gluemap.math.scaling import rescale_intrinsics, rescale_tracks_single
        canvas, changes = image_changes([(1440,1920)])
        self.assertEqual(canvas, (448,592))
        np.testing.assert_allclose(changes[0], [592/1920,448/1440,0,0])
        # Known pixel affine maps cover both extreme-aspect crop and mixed padding.
        _, changes = image_changes([(40,200),(200,40),(120,160)])
        source_k = torch.tensor([[120.,0.,80.],[0.,125.,60.],[0.,0.,1.]], dtype=torch.float64)
        point = torch.tensor([.3,-.2,2.], dtype=torch.float64)
        uv = (source_k @ point)[:2] / point[2]
        for change in changes:
            sx,sy,tx,ty = change
            affine = torch.tensor([[sx,0,tx],[0,sy,ty],[0,0,1]],dtype=torch.float64)
            grid_k = affine @ source_k
            grid_uv = (grid_k @ point)[:2] / point[2]
            restored = rescale_intrinsics([grid_k[None].clone()],[change])[0][0]
            torch.testing.assert_close(restored,source_k)
            torch.testing.assert_close(rescale_tracks_single(grid_uv[None],change)[0],uv)

    def test_camera_from_world_pose_and_z_depth_contract(self):
        import_omega()
        from vggt_omega.utils.pose_enc import extri_intri_to_pose_encoding
        h,w = 32,48
        poses = torch.eye(4).repeat(1,2,1,1)
        poses[0,1,:3,:3] = torch.tensor([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
        poses[0,1,:3,3] = torch.tensor([1.,2.,3.])
        k = torch.tensor([[60.,0.,w/2],[0.,70.,h/2],[0.,0.,1.]]).repeat(1,2,1,1)
        encoded = extri_intri_to_pose_encoding(poses,k,(h,w))
        class Model:
            def __call__(self, images):
                return {'pose_enc':encoded, 'depth':torch.ones(1,2,h,w,1)*2,
                        'depth_conf':torch.ones(1,2,h,w)}
        output = OmegaLocalInference(Model(),'cpu').predict({'images':torch.zeros(1,2,3,h,w)})
        torch.testing.assert_close(output['extrinsics'],poses)
        torch.testing.assert_close(output['intrinsics'],k)
        self.assertTrue((output['depth']==2).all())


class PrefixTransition(unittest.TestCase):
    def test_only_exact_reviewed_non_prefix_change_is_allowed(self):
        current = prefix_identity()
        previous = deepcopy(current)
        transition = json.loads((ROOT/'runtime/gluemap/prefix_compatibility.json').read_text())[0]
        for name, hashes in transition['files'].items():
            self.assertEqual(current['files'][name], hashes['after'])
            previous['files'][name] = hashes['before']
        self.assertEqual(check_prefix_identity(previous,current),transition['id'])
        self.assertIsNone(check_prefix_identity(current,current))
        for key in ('files','packages','weights','repositories'):
            changed = deepcopy(current)
            changed[key][next(iter(changed[key]))] = 'unreviewed edit'
            with self.assertRaisesRegex(ValueError,'identity differs'):
                check_prefix_identity(previous,changed)
        changed = deepcopy(previous)
        changed['files'][next(iter(transition['files']))] = 'unrecognized old source'
        with self.assertRaisesRegex(ValueError,'identity differs'):
            check_prefix_identity(changed,current)


if __name__ == '__main__':
    unittest.main()
