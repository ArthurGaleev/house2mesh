"""Camera import must preserve separate estimates and reject false cache equivalence."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image, PngImagePlugin
import pycolmap

from house2mesh.inputs import sha256, write_json
from house2mesh.keystone_import import camera_snapshot, prepare_images
from tests.test_keystone import reconstruction
from scripts.stages.run_keystone import component_copy, export_component
from keystone.config import Config
from keystone.datasets import Scene


class CameraImportTests(unittest.TestCase):
    def fixture(self):
        native = reconstruction()
        native.add_point3D(np.array([3., 0., 4.]), pycolmap.Track([pycolmap.TrackElement(i, 0) for i in (4, 5)]))
        models = [component_copy(native, [1, 2, 3]), component_copy(native, [4, 5])]
        models[1].transform(pycolmap.Sim3d(7., pycolmap.Rotation3d([.1, .2, .3]), [20., -7., 5.]))
        mapping = [{'image': f'inputs/{i}.png', 'working_size': [100, 80], 'original': f'{i}.jpg'} for i in range(1, 7)]
        return models, mapping

    def test_separate_gauges_exact_poses_and_missing_initialization_are_preserved(self):
        models, mapping = self.fixture()
        result, audit = camera_snapshot(list(enumerate(models)), mapping)
        self.assertEqual(result.num_reg_images(), 5)
        self.assertEqual(result.num_points3D(), 0)
        self.assertEqual(audit['missing_initial_names'], ['6.png'])
        self.assertEqual([g['camera_count'] for g in audit['source_components']], [3, 2])
        for model in models:
            for i in model.reg_image_ids():
                imported = result.find_image_with_name(model.images[i].name)
                np.testing.assert_array_equal(imported.cam_from_world().matrix(), model.images[i].cam_from_world().matrix())
                np.testing.assert_array_equal(result.cameras[imported.camera_id].params, model.cameras[model.images[i].camera_id].params)

    def test_reject_duplicate_component_and_wrong_raster(self):
        models, mapping = self.fixture()
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            camera_snapshot([(0, models[0]), (1, models[0])], mapping)
        mapping[0]['working_size'] = [80, 100]
        with self.assertRaisesRegex(ValueError, 'raster'):
            camera_snapshot(list(enumerate(models)), mapping)

    def test_two_view_camera_export_keeps_native_units_and_geometry(self):
        models, mapping = self.fixture()
        model = models[1]
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            write_json(root/'run.json', {'camera_export_only': True})
            rows = [r for r in mapping if r['image'] in ('inputs/4.png', 'inputs/5.png')]
            write_json(root/'frame_map.json', rows)
            write_json(root/'initialization_check.json', {'initial_registered': 2, 'missing_initial_names': []})
            config = Config(dataset='house', root=root/'inputs', output=root/'keystone')
            config.output.mkdir()
            support = {'native_registered_cameras': 2, 'excluded_cameras': [], 'supported_cameras': 2,
                       'export_rule': 'independent component'}
            before = {i: model.images[i].cam_from_world().matrix().copy() for i in model.reg_image_ids()}
            export_component(root, config, Scene('scene', root/'inputs', ('4.png', '5.png')), model, model, support)
            aligned = pycolmap.Reconstruction(config.output/'dense-sparse')
            self.assertEqual(aligned.num_reg_images(), 2)
            self.assertEqual(aligned.num_points3D(), model.num_points3D())
            self.assertEqual(json.loads((root/'dense_alignment.json').read_text())['scale'], 1.)
            for i, pose in before.items():
                np.testing.assert_allclose(aligned.images[i].cam_from_world().matrix(), pose, atol=1e-12)
            self.assertFalse((root/'primary.glb').exists())


class EncodedImageReuseTests(unittest.TestCase):
    def test_equal_pixels_allow_encoding_change_but_changed_pixels_are_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            source, cache = Path(folder)/'source', Path(folder)/'cache'
            mapping = [{'image': 'inputs/0.png', 'working_size': [32, 24], 'original': '0.jpg'}]
            image = Image.fromarray(np.arange(32*24*3, dtype=np.uint8).reshape(24, 32, 3))
            for root in (source, cache):
                (root/'inputs').mkdir(parents=True)
                write_json(root/'frame_map.json', mapping)
            image.save(source/'inputs/0.png')
            metadata = PngImagePlugin.PngInfo(); metadata.add_text('encoding', 'different')
            image.save(cache/'inputs/0.png', pnginfo=metadata)

            def record(root):
                write_json(root/'run.json', {'input_sequence_sha256': 'order', 'input_content_sha256': 'originals',
                    'input_artifacts_sha256': {'inputs/0.png': sha256(root/'inputs/0.png')}})

            for root in (source, cache): record(root)
            out = Path(folder)/'accepted'; out.mkdir(); write_json(out/'frame_map.json', mapping)
            audit = prepare_images(source, out, cache)
            self.assertEqual(audit['different_encoding_same_pixels'], ['inputs/0.png'])
            self.assertEqual(sha256(out/'inputs/0.png'), sha256(cache/'inputs/0.png'))
            changed = np.asarray(image).copy(); changed[0, 0, 0] ^= 1
            Image.fromarray(changed).save(cache/'inputs/0.png'); record(cache)
            out = Path(folder)/'rejected'; out.mkdir(); write_json(out/'frame_map.json', mapping)
            with self.assertRaisesRegex(ValueError, 'pixels differ'):
                prepare_images(source, out, cache)


if __name__ == '__main__':
    unittest.main()
