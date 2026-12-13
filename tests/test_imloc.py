import unittest
import json
from pathlib import Path
import tempfile
from unittest.mock import patch
from types import SimpleNamespace
from PIL import Image

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.spatial.transform import Rotation

from house2mesh.imloc_geometry import normalized_to_pixels, resized_intrinsics, triangulate_pixels
from house2mesh.imloc import (ROOT, check_frozen, check_control_raster, checked_camera_control, graph,
                             import_matches, import_component_matches, pair_identity, validate_pair_cache)
from house2mesh.inputs import sha256, write_json
from house2mesh.camera_export import seal_camera_export
from house2mesh.mesh_check import CAMERA_FILES


class DenseSamplerReferenceTests(unittest.TestCase):
    def test_noninteger_resize_preserves_float32_coordinate_precision(self):
        import torch
        from scipy.ndimage import map_coordinates
        from house2mesh.imloc_matcher import sample_prediction
        from scripts.checks.check_imloc import sampler_reference
        # Alternating warp values expose coordinate rounding that smooth ramps
        # conceal. Use the actual full-Omega and depth grid sizes from the failure.
        yy, xx = np.indices((1280, 1280))
        native = np.stack([2*(xx % 2)-1, 2*(yy % 2)-1], axis=-1).astype(np.float32)
        prediction = {'warp_AB': torch.from_numpy(native)[None],
                      'overlap_AB': torch.ones((1, 1280, 1280, 1))}
        h, w = 378, 504
        y, x = np.array([0, h//3, h//2, h-1]), np.array([0, w//3, w//2, w-1])
        actual = sample_prediction(prediction, (h,w), 'AB')[y,x,:2]
        expected = sampler_reference(native, (h,w), y, x)
        np.testing.assert_allclose(actual, expected, atol=3e-6, rtol=0)
        ideal_coords = [(y+.5)*1280/h-.5, (x+.5)*1280/w-.5]
        ideal = np.stack([map_coordinates(native[...,d], ideal_coords, order=1, mode='nearest')
                          for d in range(2)], axis=-1)
        self.assertGreater(np.max(np.abs(actual-ideal)), 3e-6)

    def test_reference_uses_half_pixel_centres_and_clamped_boundaries(self):
        from scripts.checks.check_imloc import sampler_reference
        native = np.array([[[0.], [1.]], [[2.], [3.]]], dtype=np.float32)
        y = np.array([0, 1, 2, 3])
        np.testing.assert_allclose(sampler_reference(native, (4,4), y, y)[:,0],
                                   [0., .75, 2.25, 3.], atol=1e-7, rtol=0)


class DensePreflightSelection(unittest.TestCase):
    def test_weak_first_bridge_does_not_define_the_fusion_case(self):
        from scripts.checks.check_imloc import preflight_views
        neighbours = [[1, 2, 3, 4], [0, 2], [0, 1], [0, 4, 5, 6, 7],
                      [3, 5, 6, 7], [3, 4, 6, 7], [3, 4, 5, 7], [3, 4, 5, 6]]
        first, triplet, selected = preflight_views(neighbours)
        self.assertEqual(first, 3)
        self.assertEqual(triplet, [3, 0, 4])
        self.assertIn(7, selected)
        self.assertEqual(neighbours[0], [1, 2, 3, 4])
        with self.assertRaisesRegex(RuntimeError, 'four neighbours'):
            preflight_views([[1], [0]])


def scene(n=40, views=8):
    rng = np.random.default_rng(431)
    k = np.array([[470., 0, 279.1], [0, 450., 280.3], [0, 0, 1.]])
    pixels = rng.uniform(160, 400, (n, 2))
    depth = rng.uniform(2, 5, n)
    ref = np.eye(4)
    ref[:3, :3] = Rotation.from_euler('xyz', [11, -8, 4], degrees=True).as_matrix()
    ref[:3, 3] = [1.7, -.6, 4.2]
    local = np.column_stack([pixels, np.ones(n)]) @ np.linalg.inv(k).T * depth[:, None]
    world = (np.column_stack([local, np.ones(n)]) @ np.linalg.inv(ref).T)[:, :3]
    exts, ks, matches = [], [], []
    for j in range(views):
        rel = np.eye(4)
        rel[:3, :3] = Rotation.from_euler('y', (j - 3) * 2, degrees=True).as_matrix()
        rel[:3, 3] = [.12 * (j - 3.5), .08 * (-1)**j, .02 * j]
        ext = rel @ ref
        kj = k.copy()
        kj[0, 0] += 7 * j
        kj[1, 1] -= 3 * j
        projected = (world @ ext[:3, :3].T + ext[:3, 3]) @ kj.T
        matches.append(projected[:, :2] / projected[:, 2:])
        exts.append(ext)
        ks.append(kj)
    return pixels, k, ref, np.array(ks), np.array(exts), np.stack(matches, axis=1), np.full((n, views), .8), depth


class ImLocGeometryTests(unittest.TestCase):
    def test_noisy_and_converged_pixels_are_independent(self):
        *args, _ = scene(n=39, views=12)
        rng = np.random.default_rng(92)
        args[5][::2] += rng.normal(0, 2., args[5][::2].shape)
        args[5][::3, :4] += 90.
        args[6][::5, 3:] = 0.
        together = triangulate_pixels(*args)
        separate = triangulate_pixels(*args, tile_size=1)
        np.testing.assert_array_equal(together[1], separate[1])
        np.testing.assert_allclose(together[0], separate[0], rtol=1e-10)
        np.testing.assert_allclose(together[2], separate[2], atol=1e-9)

    def test_exact_depth_rotations_intrinsics_and_axial_convention(self):
        *args, expected = scene()
        depth, count, rms = triangulate_pixels(*args, tile_size=11)
        np.testing.assert_allclose(depth, expected, rtol=1e-10)
        self.assertTrue((count == 8).all())
        self.assertLess(rms.max(), 1e-8)

    def test_outliers_missing_support_and_scale_equivariance(self):
        *args, expected = scene()
        args[5][:, :2] += [180., -150.]
        depth, count, _ = triangulate_pixels(*args)
        np.testing.assert_allclose(depth, expected, rtol=1e-10)
        self.assertTrue((count == 6).all())
        args[2][:3, 3] *= 2
        args[4][:, :3, 3] *= 2
        twice, twice_count, _ = triangulate_pixels(*args)
        np.testing.assert_allclose(twice, depth * 2, rtol=1e-10)
        np.testing.assert_array_equal(count, twice_count)
        args[6][:, 5:] = .049
        absent, _, _ = triangulate_pixels(*args)
        self.assertFalse(absent.any())

    def test_angular_refinement_against_independent_scalar_optimizer(self):
        *args, _ = scene(n=9)
        rng = np.random.default_rng(92)
        args[5] += rng.normal(0, .7, args[5].shape)
        args[6][:] = rng.uniform(.06, .99, args[6].shape)
        depth, count, _ = triangulate_pixels(*args)
        self.assertTrue((count == 8).all())
        pixels, k, ref, ks, exts, matches, confidence = args
        for i in range(len(depth)):
            ray = np.linalg.solve(k, [*pixels[i], 1.])
            bearings = np.array([np.linalg.solve(kj, [*uv, 1.]) for kj, uv in zip(ks, matches[i])])
            bearings /= np.linalg.norm(bearings, axis=1, keepdims=True)
            def objective(log_depth):
                point = np.linalg.solve(ref, [*(ray * np.exp(log_depth)), 1.])
                q = np.einsum('sij,j->si', exts, point)[:, :3]
                angle = np.arctan2(np.linalg.norm(np.cross(q, bearings), axis=1), (q * bearings).sum(axis=1))
                return np.sum(confidence[i] * angle**2)
            solution = minimize_scalar(objective, bounds=(np.log(1.), np.log(8.)), method='bounded', options={'xatol': 1e-12})
            self.assertAlmostEqual(depth[i] / np.exp(solution.x), 1., places=6)

    def test_pure_rotation_and_invalid_correspondences_produce_no_depth(self):
        *args, _ = scene()
        args[4] = np.repeat(args[2][None], 8, axis=0)
        args[5] = np.repeat(args[0][:, None], 8, axis=1)
        args[5][0] = np.nan
        depth, count, _ = triangulate_pixels(*args)
        self.assertFalse(depth.any())
        self.assertFalse(count.any())

    def test_pixel_centres_after_anisotropic_resize(self):
        k = np.array([[1300., 0, 960.], [0, 1250., 720.], [0, 0, 1.]])
        resized = resized_intrinsics({'width': 1920, 'height': 1440, 'intrinsics_colmap': k}, 560, 560)
        p = np.array([.2, -.3, 1.])
        original_pixel = k @ p
        expected = original_pixel[:2] * [560 / 1920, 560 / 1440] - .5
        np.testing.assert_allclose((resized @ p)[:2], expected)
        np.testing.assert_allclose(normalized_to_pixels(np.array([[0., 0.], [-1., -1.]]), 560, 560),
                                   [[279.5, 279.5], [-.5, -.5]])

    def test_covisibility_never_crosses_components_or_duplicates_pairs(self):
        rows = [{'name':'a', 'neighbours':['b','outside','a','b']},
                {'name':'b', 'neighbours':['a']}, {'name':'c', 'neighbours':[]}]
        neighbours, pairs = graph(rows, 12)
        self.assertEqual(neighbours, [[1],[0],[]])
        self.assertEqual(pairs, [(0,1)])

    def test_resume_rejects_changed_camera_control(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, run = root/'control', root/'run'
            source.mkdir(); run.mkdir()
            for p in (source, run):
                (p/'optimized_cameras.json').write_text('original cameras')
            report = {'reused_from':str(source), 'frozen_files_sha256':{
                'optimized_cameras.json':sha256(source/'optimized_cameras.json')},
                'input_artifacts_sha256':{}, 'vendor_identity':{}}
            with patch('house2mesh.imloc.vendor_identity', return_value={}):
                check_frozen(run, report)
                (source/'optimized_cameras.json').write_text('modified cameras')
                with self.assertRaisesRegex(ValueError, 'Camera control changed'):
                    check_frozen(run, report)


class DepthWorkerTests(unittest.TestCase):
    def test_preflight_time_is_retained_on_resume(self):
        from house2mesh.imloc import configuration, read, run
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = SimpleNamespace(out=root, resume=False, camera_run=root/'source', device='cpu',
                                   neighbours=4, depth_max_side=28, depth_workers=2, voxel=.04,
                                   reuse_matches_from=None, preflight_only=True, prepare_only=False)
            report = {'stage_seconds': {}, 'config': configuration(args), 'device': args.device,
                      'reused_from': str(args.camera_run.resolve())}

            def preflight(cmd, log):
                self.assertEqual(cmd[cmd.index('--depth-workers') + 1], '2')
                write_json(root/'preflight.json', {'passed': True, 'source_sha256': {}})

            with patch('house2mesh.imloc.prepare', return_value=report), patch('house2mesh.imloc.check_frozen'), \
                    patch('house2mesh.imloc.code_identity', return_value={}), \
                    patch('house2mesh.imloc.run_command', side_effect=preflight) as launch, \
                    patch('house2mesh.imloc.time.monotonic', side_effect=[0, 3, 4, 11, 12]):
                run(args)
                args.resume = True
                run(args)
            self.assertEqual(launch.call_count, 1)
            self.assertEqual(read(root/'run.json')['stage_seconds'], {'prepare': 3, 'preflight': 7})

    def test_cpu_limits(self):
        import os
        from house2mesh.imloc import depth_worker_count
        with patch.object(os, 'sched_getaffinity', return_value={1, 7, 9}, create=True), \
                patch.dict(os.environ, {'HOUSE2MESH_THREADS': '6', 'SLURM_CPUS_PER_TASK': '4'}):
            self.assertEqual(depth_worker_count(4, 9), 3)
            self.assertEqual(depth_worker_count(2, 9), 2)
            self.assertEqual(depth_worker_count(4, 1), 1)
            os.environ['SLURM_CPUS_PER_TASK'] = '1'
            self.assertEqual(depth_worker_count(4, 9), 1)
            with self.assertRaises(ValueError):
                depth_worker_count(0, 9)

    def test_parallel_resume_orders_views_and_retries_partial_files(self):
        from threading import Barrier
        from house2mesh.imloc import depth_views
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            write_json(run / 'depth/000001.json', {'index': 1})
            (run / 'depth/000001.npz').touch()
            (run / 'depth/000000.npz').touch()
            write_json(run / 'depth/000002.json', {'index': -1})
            barrier = Barrier(2, timeout=5)

            def compute(root, index, *, inputs):
                self.assertIn(index, (0, 2))
                barrier.wait()
                return {'index': index}

            with patch('house2mesh.imloc.estimate_depth', side_effect=compute):
                result = list(depth_views(run, [2, 1, 0], 2, inputs=('shared',), resume=True))
            self.assertEqual([r['index'] for r in result], [2, 1, 0])
            for workers in (1, 2):
                with patch('house2mesh.imloc.estimate_depth', side_effect=OSError('read failure')):
                    with self.assertRaisesRegex(OSError, 'read failure'):
                        list(depth_views(run, [1], workers, inputs=('shared',)))


class ImLocEmptyComponentTests(unittest.TestCase):
    def empty_component(self, run):
        from house2mesh.imloc import save_npz
        (run / 'depth').mkdir(parents=True)
        row = {'width': 28, 'height': 28, 'world_to_camera': np.eye(4).tolist(),
               'intrinsics_colmap': [[30., 0, 14], [0, 30., 14], [0, 0, 1.]]}
        write_json(run/'optimized_cameras.json', {'cameras': [row] * 5})
        write_json(run/'run.json', {'config': {'depth_max_side': 28},
                                  'completed_stages': ['matching', 'depth'], 'stage_seconds': {}, 'status': 'running'})
        write_json(run/'dense_graph.json', {'pairs': []})
        for i in range(5):
            save_npz(run/'depth'/f'{i:06d}.npz', depth=np.zeros((28,28)), confidence=np.zeros((28,28)),
                     intrinsics=resized_intrinsics(row, 28, 28), world_to_camera=np.eye(4))
            write_json(run/'depth'/f'{i:06d}.json', {'index': i, 'valid_pixels': 0, 'total_pixels': 784, 'seconds': 0})
        return run

    def test_empty_depth_is_explicit_without_claiming_a_scale_check_pass(self):
        from house2mesh.imloc import depth_stage, read
        with tempfile.TemporaryDirectory() as directory:
            run = self.empty_component(Path(directory))
            with patch('house2mesh.imloc.scale_check', side_effect=AssertionError('empty scale check')):
                depth_stage(run)
            self.assertEqual(read(run/'triangulation.json')['valid_pixels'], 0)
            check = read(run/'triangulation_check.json')
            self.assertIsNone(check['passed'])
            self.assertEqual(check['status'], 'not_applicable')

    def test_zero_counters_do_not_hide_invalid_or_nonempty_arrays(self):
        from house2mesh.imloc import depth_stage, save_npz
        with tempfile.TemporaryDirectory() as directory:
            run = self.empty_component(Path(directory))
            path = run/'depth/000000.npz'
            with np.load(path) as data:
                original = dict(data)
            for value in (float('nan'), -1., 2.):
                arrays = {k: v.copy() for k,v in original.items()}
                arrays['depth'][0,0] = value
                save_npz(path, **arrays)
                with self.assertRaisesRegex(ValueError, 'Empty depth arrays'):
                    depth_stage(run)

    def test_resume_completes_other_components_without_meshing_empty_group(self):
        from house2mesh.imloc import configuration, depth_stage, read, run
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            main = self.empty_component(root/'dense')
            empty = self.empty_component(main/'components/1')
            small = self.empty_component(main/'components/2')
            depth_stage(empty)
            args = SimpleNamespace(out=main, resume=True, camera_run=root/'source', photos=root/'photos',
                reuse_matches_from=None, device='cpu', neighbours=12, depth_max_side=28,
                voxel=.04, prepare_only=False, preflight_only=False)
            write_json(main/'preflight.json', {'passed': True, 'source_sha256': {}})
            mesh = main/'primary.glb'
            mesh.write_bytes(b'original mesh')
            digest = sha256(mesh)
            write_json(main/'cameras.json', {})
            write_json(main/'sparse_depth_samples.json', {})
            receipt = main/'completion_check.json'
            check = {'passed': True, 'mesh_sha256': digest, 'triangles': 1,
                     'files_sha256': {name: sha256(main/name) for name in CAMERA_FILES}}
            write_json(receipt, check)
            write_json(main/'run.json', {'config': configuration(args), 'device': 'cpu',
                'reused_from': str(args.camera_run), 'status': 'failed', 'error': 'previous empty group failure',
                'components': [{'id': 0, 'run': '.', 'camera_count': 5},
                               {'id': 1, 'run': 'components/1', 'camera_count': 5},
                               {'id': 2, 'run': 'components/2', 'camera_count': 2}],
                'completed_stages': ['matching', 'depth', 'fusion', 'checks'],
                'fusion': {'triangles': 1, 'mesh_sha256': digest, 'frames_with_depth': 5}, 'upright': {}})
            with patch('house2mesh.imloc.check_frozen'), patch('house2mesh.imloc.code_identity', return_value={}), \
                 patch('house2mesh.imloc.run_command', side_effect=AssertionError('completed work must not rerun')):
                run(args)
                # A completed stage must verify its original evidence on every resume.
                for path, replacement in [(mesh, None), (mesh, b'changed'), (receipt, None),
                                          (receipt, b'{"passed":false}'), (main/'cameras.json', b'{}')]:
                    with self.subTest(path=path, replacement=replacement):
                        saved = path.read_bytes()
                        if replacement is None:
                            path.unlink()
                        else:
                            path.write_bytes(replacement)
                        with self.assertRaises((FileNotFoundError, ValueError)):
                            run(args)
                        self.assertEqual(read(main/'run.json')['status'], 'failed')
                        path.write_bytes(saved)
                run(args)
            final = read(main/'run.json')
            self.assertEqual(final['status'], 'completed')
            self.assertNotIn('error', final)
            self.assertEqual(final['components'][0]['sha256'], digest)
            self.assertEqual(final['components'][1]['status'], 'sparse_only_no_valid_depth')
            self.assertNotIn('asset', final['components'][1])
            self.assertEqual(read(empty/'run.json')['status'], 'sparse_only_no_valid_depth')
            self.assertEqual(read(small/'run.json')['status'], 'sparse_only_insufficient_views')


class ImLocReuseTests(unittest.TestCase):
    def test_matching_overlaps_one_write_and_waits_before_reporting_success(self):
        from threading import Event
        from house2mesh.imloc import match_pairs, save_npz
        with tempfile.TemporaryDirectory() as directory:
            _, run, rows = self.cache_fixture(Path(directory))
            write_json(run / 'dense_graph.json', {'pairs': [[0, 1], [0, 2]]})
            writing, inferring = Event(), Event()

            def infer(model, first, second, *shapes):
                if second.name == 'c':
                    inferring.set()
                    self.assertTrue(writing.wait(5))
                return {'forward': np.full((*shapes[0], 3), 1 if second.name == 'a' else 2, np.float32)}

            def store(path, **values):
                if path.name == '000000-000001.npz':
                    writing.set()
                    self.assertTrue(inferring.wait(5))
                save_npz(path, **values)

            with patch('house2mesh.imloc_matcher.match_pair', side_effect=infer), \
                    patch('house2mesh.imloc.save_npz', side_effect=store):
                _, result = match_pairs(run, 'cpu', model=object())
            self.assertEqual(result['new_pairs'], 2)
            self.assertGreater(result['mean_storage_seconds'], 0)
            for j in (1, 2):
                path = run / f'matches/000000-{j:06d}.npz'
                validate_pair_cache(path, pair_identity(run, rows, (0, j)))
                with np.load(path) as pair:
                    np.testing.assert_array_equal(pair['forward'], j)
            with patch('house2mesh.imloc_matcher.load_matcher', side_effect=AssertionError('cached')):
                _, cached = match_pairs(run, 'cpu')
            self.assertEqual(cached['cached'], 2)
            self.assertIsNone(cached['mean_new_pair_seconds'])

    def test_last_write_failure_does_not_publish_matching_summary(self):
        from house2mesh.imloc import match_pairs
        with tempfile.TemporaryDirectory() as directory:
            _, run, _ = self.cache_fixture(Path(directory))
            with patch('house2mesh.imloc_matcher.match_pair', return_value={}), \
                    patch('house2mesh.imloc.save_npz', side_effect=OSError('disk full')):
                with self.assertRaisesRegex(OSError, 'disk full'):
                    match_pairs(run, 'cpu', model=object())
            self.assertFalse((run / 'matching.json').exists())

    def camera_only_fixture(self, root):
        source = root / 'source'
        (source / 'inputs').mkdir(parents=True)
        rows = []
        for i in range(3):
            name = f'{i}.png'
            Image.new('RGB', (28, 28)).save(source / 'inputs' / name)
            rows.append({'name': name, 'image': 'inputs/' + name, 'width': 28, 'height': 28,
                         'intrinsics_colmap': [[30., 0, 14], [0, 30., 14], [0, 0, 1]],
                         'world_to_camera': np.eye(4).tolist(), 'neighbours': [f'{j}.png' for j in range(3) if j != i]})
        write_json(source/'optimized_cameras.json', {'cameras': rows})
        write_json(source/'sparse_depth_samples.json', {r['name']: [[10., 12., 3.]] for r in rows})
        write_json(source/'dense_alignment.json', {})
        write_json(source/'cameras.json', {})
        write_json(source/'upright.json', {})
        write_json(source/'component_plan.json', [{'id': 0, 'run': '.', 'camera_count': 3}])
        for name in ('frame_map.json', 'photo_inventory.json', 'pose_support.json', 'refinement.json'):
            write_json(source/name, {})
        write_json(source/'run.json', {'method': 'Keystone', 'status': 'prepared', 'config': {},
            'input_sequence_sha256': 'sequence', 'input_content_sha256': 'content',
            'unique_inputs': 3, 'readable_photos': 3,
            'inherited_viewing_reference': {'source': 'test frame'}})
        seal_camera_export(source)
        return source

    def test_camera_only_preparation_needs_no_mesh_or_depth_and_preserves_viewing_frame(self):
        from house2mesh.imloc import prepare
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = self.camera_only_fixture(root)
            args = SimpleNamespace(camera_run=source, out=root/'dense', photos=root/'photos',
                device='cpu', neighbours=12, depth_max_side=504, voxel=.04, reuse_matches_from=None)
            with patch('house2mesh.imloc.inventory', return_value={'sequence_sha256':'sequence','content_sha256':'content'}), \
                 patch('house2mesh.imloc.vendor_identity', return_value={}), \
                 patch('house2mesh.imloc.np.load', side_effect=AssertionError('must not read depth files')):
                with patch('house2mesh.imloc.graph', side_effect=KeyboardInterrupt):
                    with self.assertRaises(KeyboardInterrupt):
                        prepare(args)
                self.assertFalse(args.out.exists())
                report = prepare(args)
            self.assertEqual((args.out/'inputs').resolve(), (source/'inputs').resolve())
            self.assertEqual(report['inherited_viewing_reference'], {'source': 'test frame'})
            self.assertFalse((source/'primary.glb').exists())
            self.assertFalse((source/'depth').exists())
            graph = json.loads((args.out/'dense_graph.json').read_text())
            self.assertTrue(graph['depth_grids_match_control'])
            self.assertEqual(graph['raster_views_checked'], 3)

    def test_camera_only_contract_rejects_changed_exports_and_invalid_geometry(self):
        with tempfile.TemporaryDirectory() as directory:
            source = self.camera_only_fixture(Path(directory))
            self.assertEqual(checked_camera_control(source)['status'], 'cameras_exported')
            data = json.loads((source/'optimized_cameras.json').read_text())
            data['cameras'][0]['intrinsics_colmap'][0][0] = -1
            write_json(source/'optimized_cameras.json', data)
            with self.assertRaisesRegex(ValueError, 'Camera-only export changed'):
                checked_camera_control(source)
            with self.assertRaisesRegex(ValueError, 'Invalid focal length'):
                seal_camera_export(source)

    def test_native_lift_raster_is_validated_without_changing_new_pixel_convention(self):
        row = {'width':1920, 'height':1440, 'world_to_camera':np.eye(4),
               'intrinsics_colmap':[[1300.,0,960.],[0,1250.,720.],[0,0,1.]]}
        native = np.diag([504/1920,378/1440,1.]) @ row['intrinsics_colmap']
        data = {'depth':np.zeros((378,504)), 'world_to_camera':np.eye(4), 'intrinsics':native}
        self.assertTrue(check_control_raster(data, row, (378,504), native_lift=True))
        with self.assertRaises(AssertionError):
            check_control_raster(data, row, (378,504), native_lift=False)
        expected = native.copy()
        expected[:2,2] -= .5
        np.testing.assert_array_equal(resized_intrinsics(row,378,504), expected)

    def test_native_control_requires_all_checks_and_unchanged_mesh(self):
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory)
            (p/'primary.glb').write_bytes(b'checked mesh')
            write_json(p/'run.json', {'method':'VidMap', 'status':'completed'})
            checks = {key: True for key in ('original_inputs_unchanged',
                'finite_mesh_and_proper_camera_rotations', 'mesh_camera_shared_transform_verified',
                'all_final_depth_scales_positive')}
            checks['mesh_sha256'] = sha256(p/'primary.glb')
            write_json(p/'completion_check.json', checks)
            self.assertEqual(checked_camera_control(p)['method'], 'VidMap')
            checks['passed'] = False
            write_json(p/'completion_check.json', checks)
            with self.assertRaisesRegex(ValueError, 'completed, checked'):
                checked_camera_control(p)
            del checks['passed']
            write_json(p/'completion_check.json', checks)
            (p/'primary.glb').write_bytes(b'changed mesh')
            with self.assertRaisesRegex(ValueError, 'mesh differs'):
                checked_camera_control(p)

    def cache_fixture(self, root, reverse=False, changed_image=False):
        source, target = root/'source', root/'target'
        config = {'matcher':'RoMa-Omega', 'setting':'precise', 'matcher_resolutions':[800,1280],
                  'bidirectional':True, 'pair_microbatch':1, 'depth_max_side':14, 'cache_dtype':'float32', 'voxel':.04}
        rows = lambda names: [{'name':n, 'image':'inputs/'+n, 'width':14, 'height':14} for n in names]
        old_rows = rows(['a', 'b', 'c'])
        new_rows = rows(['unused', 'c', 'a'] if reverse else ['unused', 'a', 'c'])
        for p, cameras, pair in ((source,old_rows,[0,2]), (target,new_rows,[1,2])):
            (p/'inputs').mkdir(parents=True)
            (p/'matches').mkdir()
            hashes = {}
            for row in cameras:
                image = p/row['image']
                image.write_text(row['name'])
                hashes[row['image']] = sha256(image)
            if p == target and changed_image:
                hashes['inputs/a'] = 'different-image'
            write_json(p/'optimized_cameras.json', {'cameras':cameras})
            write_json(p/'dense_graph.json', {'pairs':[pair]})
            write_json(p/'run.json', {'status':'completed' if p==source else 'prepared',
                'completed_stages':['matching'], 'source_commit':'test', 'device':'mps',
                'config':{**config, 'voxel':.04 if p==source else .0389},
                'input_artifacts_sha256':hashes, 'source_sha256':{file:sha256(ROOT/file) for file in (
                    'house2mesh/imloc_matcher.py','house2mesh/vidmap_omega.py',
                    'runtime/vidmap/omega.json','runtime/vidmap/uv.lock')}})
        np.savez(source/'matches/000000-000002.npz', forward=np.ones((14,14,3),np.float32),
                 backward=np.full((14,14,3),2,np.float32), identity=pair_identity(source,old_rows,(0,2)))
        return source, target, new_rows

    def test_cache_remaps_indices_preserves_directions_and_rejects_tampering(self):
        with tempfile.TemporaryDirectory() as directory, patch('house2mesh.imloc.check_frozen'):
            source, target, rows = self.cache_fixture(Path(directory))
            report = import_matches(source, target)
            self.assertEqual(report['match_cache_reuse']['imported_pairs'], 1)
            entry = json.loads((target/'cache_reuse.json').read_text())['pairs']['000001-000002.npz']
            path = target/'matches/000001-000002.npz'
            expected = pair_identity(target, rows, (1,2))
            validate_pair_cache(path, expected, entry)
            with np.load(path) as data:
                np.testing.assert_array_equal(data['forward'], np.ones((14,14,3),np.float32))
                np.testing.assert_array_equal(data['backward'], np.full((14,14,3),2,np.float32))
            self.assertEqual(path.stat().st_ino, (source/'matches/000000-000002.npz').stat().st_ino)
            with self.assertRaisesRegex(ValueError, 'cache changed'):
                validate_pair_cache(path, 'changed-target-settings', entry)
            with path.open('ab') as stream:
                stream.write(b'changed-cache-content')
            with self.assertRaisesRegex(ValueError, 'cache changed'):
                validate_pair_cache(path, expected, entry)

    def test_finished_matches_survive_a_later_failure_but_unfinished_matches_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory, patch('house2mesh.imloc.check_frozen'):
            source, target, _ = self.cache_fixture(Path(directory))
            record = json.loads((source/'run.json').read_text())
            record.update(status='failed', stage='fusion', error='disk full during mesh export')
            write_json(source/'run.json', record)
            report = import_matches(source, target)
            self.assertEqual(report['match_cache_reuse']['imported_pairs'], 1)
            record.update(stage='matching', completed_stages=[])
            write_json(source/'run.json', record)
            with self.assertRaisesRegex(ValueError, 'completed matching'):
                import_matches(source, target)
            record.update(status='running', stage='fusion', completed_stages=['matching'])
            write_json(source/'run.json', record)
            with self.assertRaisesRegex(ValueError, 'stopped or completed'):
                import_matches(source, target)

    def test_all_target_components_reuse_and_bind_their_cache_manifests(self):
        import shutil
        with tempfile.TemporaryDirectory() as directory, patch('house2mesh.imloc.check_frozen'):
            source, target, _ = self.cache_fixture(Path(directory))
            child = target / 'components/1'
            child.mkdir(parents=True)
            for name in ('inputs', 'matches'):
                shutil.copytree(target / name, child / name)
            for name in ('run.json', 'optimized_cameras.json', 'dense_graph.json'):
                shutil.copyfile(target / name, child / name)
            parent = json.loads((target / 'run.json').read_text())
            parent['components'] = [{'run': '.', 'camera_count': 5},
                                    {'run': 'components/1', 'camera_count': 5},
                                    {'run': 'components/2', 'camera_count': 2}]
            write_json(target / 'run.json', parent)
            report = import_component_matches(source, target)
            for relative in (Path('.'), Path('components/1')):
                path = target / relative / 'matches/000001-000002.npz'
                self.assertEqual(sha256(path), sha256(source / 'matches/000000-000002.npz'))
                name = str(relative / 'cache_reuse.json')
                self.assertEqual(report['input_artifacts_sha256'][name], sha256(target / name))
            self.assertEqual(import_component_matches(source, target), report)
            with (child / 'cache_reuse.json').open('a') as stream:
                stream.write(' ')
            with self.assertRaisesRegex(ValueError, 'manifest changed'):
                import_component_matches(source, target)

    def test_cache_rejects_changed_image_and_does_not_swap_directions(self):
        with tempfile.TemporaryDirectory() as directory, patch('house2mesh.imloc.check_frozen'):
            root = Path(directory)
            source, target, _ = self.cache_fixture(root/'different', changed_image=True)
            with self.assertRaisesRegex(ValueError, 'image identity/grid differs'):
                import_matches(source, target)
            source, target, _ = self.cache_fixture(root/'reverse', reverse=True)
            report = import_matches(source, target)
            self.assertEqual(report['match_cache_reuse']['imported_pairs'], 0)
            self.assertFalse(list((target/'matches').glob('*.npz')))

    def test_reusing_an_imported_cache_preserves_original_fields(self):
        with tempfile.TemporaryDirectory() as directory, patch('house2mesh.imloc.check_frozen'):
            root = Path(directory)
            source, middle, _ = self.cache_fixture(root/'first')
            report = import_matches(source, middle)
            report['status'] = 'completed'
            write_json(middle/'run.json', report)
            _, target, rows = self.cache_fixture(root/'next')
            report = import_matches(middle, target)
            self.assertEqual(report['match_cache_reuse']['imported_pairs'], 1)
            path = target/'matches/000001-000002.npz'
            entry = json.loads((target/'cache_reuse.json').read_text())['pairs'][path.name]
            validate_pair_cache(path, pair_identity(target, rows, (1,2)), entry)
            self.assertEqual(sha256(path), sha256(source/'matches/000000-000002.npz'))


if __name__ == '__main__':
    unittest.main()
