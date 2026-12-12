"""Regression for virtual-track coordinates through the native GLUEMAP handoff."""
import unittest
from copy import deepcopy
from pathlib import Path
import random
import tempfile
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image, PngImagePlugin
import torch

from house2mesh.gluemap_reuse import begin_star_stage, record_legacy_prefix, validate_arrays
from house2mesh.gluemap_weights import validate_pi3x_keys
from house2mesh.inputs import inventory, unique_rows, sha256, write_json


class VirtualTrackCoordinates(unittest.TestCase):
    def test_virtual_grid_is_restored_exactly_once(self):
        from gluemap.estimators.covisibility_extraction import CovisibilityExtraction
        from gluemap.math.scaling import rescale_tracks
        torch.manual_seed(0)
        poses = torch.eye(4).repeat(1, 2, 1, 1)
        poses[0, 1, 0, 3] = .1
        k = torch.tensor([[28., 0., 14.], [0., 28., 14.], [0., 0., 1.]]).repeat(1,2,1,1)
        depth = torch.linspace(2.,4.,28*28).reshape(1,1,28,28,1).repeat(1,2,1,1,1)
        resize = torch.tensor([[[.5,.25,4.,6.],[.5,.25,4.,6.]]])
        predictions = {'extrinsics': poses, 'intrinsics': k, 'depth': depth,
                       'depth_conf': torch.ones_like(depth), 'track': torch.zeros(1,2,4,2)}
        _, _, _, virtual, _, valid = CovisibilityExtraction().main(predictions, torch.tensor([[0,1]]), resize)
        # The first camera projects the sampled grid back to its own model canvas.
        grid = torch.tensor([[7.,7.],[21.,7.],[7.,21.],[21.,21.]], dtype=virtual.dtype)
        torch.testing.assert_close(virtual[0,0], grid, rtol=1e-6, atol=1e-6)
        data = {'indexes': [torch.tensor([0,1])], 'tracks': [virtual.clone()], 'tracks_virtual': [virtual.clone()]}
        rescale_tracks(data, resize[0], [0])
        expected = (grid - torch.tensor([4.,6.])) / torch.tensor([.5,.25])
        torch.testing.assert_close(data['tracks_virtual'][0][0,0], expected, rtol=1e-6, atol=1e-6)
        self.assertTrue(torch.isfinite(virtual).all())


class PrefixReuse(unittest.TestCase):
    def setUp(self):
        self.images = ['a.png', 'b.png', 'c.png']
        self.pairs = [[0, 1], [0, 2], [1, 2]]
        self.descriptors = torch.ones(3, 8448)
        self.outputs = {'scores': torch.tensor([.9, .5, .8]), 'pairs': np.array(self.pairs)}

    def test_moved_runner_requires_the_original_digest_for_legacy_prefixes(self):
        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder)
            saved = {'scripts/run_gluemap.py': 'old', 'scripts/patch_gluemap.py': 'patch',
                     'scripts/env_gluemap.sh': 'env', 'house2mesh/gluemap_runtime.py': 'runtime'}
            current = dict(saved)
            current['scripts/stages/run_gluemap.py'] = current.pop('scripts/run_gluemap.py')
            inputs = {}
            for name in ('frame_map.json', 'native_config.json'):
                write_json(run / name, {})
                inputs[name] = sha256(run / name)
            write_json(run / 'run.json', {'execution_identity': saved, 'completed_stages': ['native'],
                                          'input_artifacts_sha256': inputs})
            with patch('house2mesh.gluemap.identity', return_value=current), \
                    patch('house2mesh.gluemap_reuse.record_prefix', return_value={}):
                self.assertEqual(record_legacy_prefix(run)['legacy_attestation'], current)
                current['scripts/stages/run_gluemap.py'] = 'changed'
                with self.assertRaisesRegex(ValueError, 'source changes'):
                    record_legacy_prefix(run)

    def test_reject_reordered_pairs_despite_same_pair_set(self):
        validate_arrays(self.descriptors, self.outputs, self.images, self.pairs)
        self.outputs['pairs'] = self.outputs['pairs'][::-1].copy()
        with self.assertRaisesRegex(ValueError, 'ordered pairs'):
            validate_arrays(self.descriptors, self.outputs, self.images, self.pairs)

    def test_reject_invalid_cache_arrays(self):
        for bad in (float('nan'), float('inf'), -.1, 1.1):
            outputs = deepcopy(self.outputs)
            outputs['scores'][0] = bad
            with self.assertRaisesRegex(ValueError, 'DG'):
                validate_arrays(self.descriptors, outputs, self.images, self.pairs)
        self.descriptors[0, 0] = float('nan')
        with self.assertRaisesRegex(ValueError, 'SALAD'):
            validate_arrays(self.descriptors, self.outputs, self.images, self.pairs)

    def test_star_seed_independent_of_skipped_prefix_rng(self):
        args = SimpleNamespace(h2m_stage_seed=True, seed=0, write_path='/unused/native')
        results = []
        with patch('house2mesh.gluemap_reuse.record_prefix'):
            for consumed in (1, 1000):
                torch.rand(consumed)
                np.random.random(consumed)
                for _ in range(consumed):
                    random.random()
                begin_star_stage(args)
                results.append((torch.rand(16), np.random.random(16), random.random()))
        self.assertTrue(torch.equal(results[0][0], results[1][0]))
        np.testing.assert_array_equal(results[0][1], results[1][1])
        self.assertEqual(results[0][2], results[1][2])


class Pi3XWeights(unittest.TestCase):
    def test_only_unused_conditioning_weights_may_be_extra(self):
        expected = {'encoder.weight', 'point_head.weight'}
        optional = {'depth_emb', 'depth_encoder.weight', 'ray_embed.proj.bias', 'pose_inject_blk.0.weight'}
        self.assertEqual(set(validate_pi3x_keys(expected, expected | optional)), optional)
        with self.assertRaisesRegex(ValueError, 'missing'):
            validate_pi3x_keys(expected, {'encoder.weight'} | optional)
        with self.assertRaisesRegex(ValueError, 'unexpected'):
            validate_pi3x_keys(expected, expected | {'misspelled_head.weight'})


class PreparedPrefixImages(unittest.TestCase):
    def test_native_images_fill_dense_subset_without_reencoding_or_pixel_changes(self):
        from house2mesh.gluemap import prepare
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            photos, prefix, dense, out = (base / n for n in ('photos', 'prefix', 'dense', 'out'))
            photos.mkdir()
            for i in range(5):
                Image.new('RGB', (32, 24), (30*i, 20, 80)).save(photos / f'{i:03}.png')
            data = inventory(photos)
            mapping = []
            hashes = {}
            for row in unique_rows(data):
                name = f"inputs/cam0/{row['order']:06d}.png"
                path = prefix / name
                path.parent.mkdir(parents=True, exist_ok=True)
                info = PngImagePlugin.PngInfo()
                info.add_text('encoding', 'preserve these verified PNG bytes')
                with Image.open(photos / row['name']) as image:
                    image.save(path, pnginfo=info)
                mapping.append({'original': row['name'], 'image': name})
                hashes[name] = sha256(path)
            report = {'input_sequence_sha256': data['sequence_sha256'],
                      'input_content_sha256': data['content_sha256'], 'input_artifacts_sha256': hashes}
            write_json(prefix / 'run.json', report)
            write_json(prefix / 'frame_map.json', mapping)
            dense.mkdir()
            (dense / 'inputs').symlink_to(prefix / 'inputs', target_is_directory=True)
            write_json(dense / 'run.json', {**report, 'input_artifacts_sha256': {mapping[0]['image']: hashes[mapping[0]['image']]}})
            write_json(dense / 'frame_map.json', mapping[:1])
            args = SimpleNamespace(photos=photos, out=out, start_image=0, image_stride=1,
                limit_images=None, working_max_side=None, reuse_prefix_from=prefix,
                reuse_matches_from=dense, device='cpu', model='pi3x', mesh_out=None,
                voxel=.04, meshing_reference=None)
            def handoff(source, target):
                for name, digest in hashes.items():
                    self.assertEqual(sha256(target / name), digest)
                for name in ('native/salad_descriptors.pt', 'native/twoview_result.pth'):
                    (target / name).write_bytes(b'fixture')
                write_json(target / 'prefix_reuse.json', {})
                return {'manifest': {}, 'geometry_reused': False}
            with patch('house2mesh.gluemap.identity', return_value={}), patch('house2mesh.gluemap_reuse.import_prefix', side_effect=handoff):
                prepared = prepare(args)
                self.assertEqual(prepared['config']['images_path'], str(out.resolve()/'inputs'))
                self.assertEqual(prepared['config']['write_path'], str(out.resolve()/'native'))
                self.assertEqual(prepared['dense_out'], str(out.resolve().with_name('out-omega')))
                # A self-consistent cache hash still must not permit changed pixels.
                name = mapping[-1]['image']
                Image.new('RGB', (32, 24), (255, 255, 255)).save(prefix / name)
                report['input_artifacts_sha256'][name] = sha256(prefix / name)
                write_json(prefix / 'run.json', report)
                args.out = base / 'rejected'
                with self.assertRaisesRegex(ValueError, 'pixels differ'):
                    prepare(args)
                self.assertFalse(args.out.exists())


if __name__ == '__main__':
    unittest.main()
