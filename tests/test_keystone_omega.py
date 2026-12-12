"""Complete Ω import must preserve data identity and fail closed on resume."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import h5py
import numpy as np

from house2mesh.inputs import json_digest, sha256, write_json
from house2mesh.keystone_omega import import_matching, check_import
from house2mesh.omega_sparse import save_pair


class ImportTests(unittest.TestCase):
    def fixture(self, root):
        job_root, out, results = root / 'job', root / 'refinement', root / 'results'
        job_root.mkdir(); (out / 'inputs').mkdir(parents=True); results.mkdir()
        images = []
        for i in range(2):
            path = out / 'inputs' / f'{i}.png'
            path.write_bytes(f'image {i}'.encode())
            images.append({'name': path.name, 'sha256': sha256(path), 'size_hw': [10, 10]})
        write_json(out / 'frame_map.json', [{'image': 'inputs/' + row['name']} for row in images])
        points = np.array([[.5, .5], [4.5, 3.5]], dtype=np.float32)
        np.savez(job_root / 'observations.npz', **{'0': points, '1': points})
        job = {'schema': 'omega-fixed-observations-v1', 'images': images, 'pairs': [[0, 1]],
               'input_sequence_sha256': 'sequence', 'input_content_sha256': 'photos',
               'observations_sha256': sha256(job_root / 'observations.npz'),
               'detector': {'name': 'DaD', 'count': 2}, 'matching': {'setting': 'precise'}}
        write_json(job_root / 'job.json', job)
        write_json(job_root / 'identity.json', {'job_sha256': json_digest(job)})
        model = {'precision': 'fp32'}
        values = {'warp_ab': points, 'warp_ba': points,
                  'overlap_ab': np.ones((2, 1), np.float32), 'overlap_ba': np.ones((2, 1), np.float32),
                  'matches': np.array([[0, 1]], np.uint32)}
        path = results / 'pair.npz'
        save_pair(path, values, {'job_sha256': json_digest(job), 'model': model, 'pair': [0, 1]})
        write_json(results / 'worker-0.json', {'job_sha256': json_digest(job), 'model_identity': model,
                                             'pairs': {'0': {'path': path.name, 'sha256': sha256(path)}}})
        request = root / 'import.json'
        write_json(request, {'schema': 'keystone-omega-import-v1', 'job': 'job', 'results': ['results'], 'backend_audit': None})
        report = {'input_sequence_sha256': 'sequence', 'input_content_sha256': 'photos',
                  'input_artifacts_sha256': {'inputs/' + row['name']: row['sha256'] for row in images},
                  'config': {'num_keypoints': 2, 'matcher': 'RoMa-Omega'}}
        return request, out, results, report, points

    def test_complete_import_preserves_observations_pairs_and_provenance(self):
        with tempfile.TemporaryDirectory() as folder:
            request, out, results, report, points = self.fixture(Path(folder))
            before = sha256(results / 'pair.npz')
            import_matching(request, out, report)
            check_import(request, out, report)
            self.assertEqual(report['completed_stages'], ['retrieval', 'matching'])
            self.assertEqual(report['matching_import']['pairs'], 1)
            self.assertEqual(json.loads((out / 'keystone/pairs.json').read_text()), [[0, 1]])
            with h5py.File(out / 'keystone/house_matches.h5') as file:
                np.testing.assert_array_equal(file['scenes/scene/features/1/feats'][:], points)
                np.testing.assert_array_equal(file['scenes/scene/matches/0_1/matches'][:], [[0, 1]])
            self.assertEqual(sha256(results / 'pair.npz'), before)
            with (out / 'keystone/pairs.json').open('a') as file:
                file.write(' ')
            with self.assertRaisesRegex(ValueError, 'artifact changed'):
                check_import(request, out, report)

    def test_rejects_missing_pairs_and_changed_pixels(self):
        for failure in ('missing', 'pixels', 'photos', 'order'):
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as folder:
                request, out, results, report, _ = self.fixture(Path(folder))
                if failure == 'missing':
                    path = results / 'worker-0.json'
                    d = json.loads(path.read_text()); d['pairs'] = {}; write_json(path, d)
                elif failure == 'pixels':
                    (out / 'inputs/0.png').write_bytes(b'changed')
                elif failure == 'photos':
                    report['input_content_sha256'] = 'different'
                else:
                    write_json(out / 'frame_map.json', [{'image': 'inputs/0.png'}])
                with self.assertRaises(ValueError):
                    import_matching(request, out, report)
                self.assertFalse((out / 'keystone/house_matches.h5').exists())

    def test_resume_rejects_changed_source_manifest_and_request(self):
        for name in ('worker', 'request'):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as folder:
                request, out, results, report, _ = self.fixture(Path(folder))
                import_matching(request, out, report)
                path = request if name == 'request' else results / 'worker-0.json'
                path.write_text(path.read_text() + ' ')
                with self.assertRaises(ValueError):
                    check_import(request, out, report)


class ContinuationTests(unittest.TestCase):
    def fixture(self, root):
        source = root / 'saved'
        (source / 'results').mkdir(parents=True)
        write_json(source / 'run.json', {'backend': 'mps', 'command': ['saved-worker'],
                    'job_sha256': 'job', 'remaining_indices_sha256': 'selection'})
        return SimpleNamespace(run=source, out=root / 'matching', device='mps', resume=False)

    def test_partial_normal_exit_never_creates_import_or_retries(self):
        from house2mesh.omega_continue import run
        with tempfile.TemporaryDirectory() as folder:
            args = self.fixture(Path(folder))
            with patch('house2mesh.omega_continue.check', return_value={'remaining_pairs': 1, 'validated_pairs': 4}), \
                 patch('house2mesh.omega_continue.stream_command', return_value=0) as worker:
                with self.assertRaisesRegex(RuntimeError, 'stopped before completion'):
                    run(args)
            self.assertEqual(worker.call_count, 1)
            self.assertFalse((args.out / 'import.json').exists())

    def test_completed_continuation_is_checked_without_recomputing(self):
        from house2mesh.omega_continue import run
        with tempfile.TemporaryDirectory() as folder:
            args = self.fixture(Path(folder))
            with patch('house2mesh.omega_continue.check', return_value={'remaining_pairs': 0, 'validated_pairs': 5}), \
                 patch('house2mesh.omega_continue.result_directories', return_value=[args.run / 'results']), \
                 patch('house2mesh.omega_continue.stream_command') as worker:
                run(args)
                digest = sha256(args.out / 'import.json')
                args.resume = True
                run(args)
                self.assertEqual(sha256(args.out / 'import.json'), digest)
                worker.assert_not_called()


class CameraOnlyUnitReferenceTests(unittest.TestCase):
    def test_sealed_legacy_export_checks_linked_pixels(self):
        from house2mesh.keystone_units import freeze_reference
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source, out = root / 'cameras', root / 'new'
            (source / 'inputs').mkdir(parents=True); out.mkdir()
            frames = [{'image': f'inputs/{i}.png'} for i in range(4)]
            hashes = {}
            for row in frames:
                path = source / row['image']; path.write_bytes(row['image'].encode())
                hashes[row['image']] = sha256(path)
            for p in (source, out):
                write_json(p / 'frame_map.json', frames)
            old = {'status': 'cameras_exported', 'method': 'Keystone', 'input_sequence_sha256': 's',
                   'input_content_sha256': 'c', 'source_commit': 'source', 'config': {'voxel': .04}}
            write_json(source / 'run.json', old)
            write_json(source / 'optimized_cameras.json', {'cameras': [
                {'name': f'{i}.png', 'world_to_camera': [[1, 0, 0, i], [0, 1, 0, 0], [0, 0, 1, 0]]}
                for i in range(4)]})
            report = {'input_sequence_sha256': 's', 'input_content_sha256': 'c', 'input_artifacts_sha256': hashes}
            with patch('house2mesh.camera_export.check_camera_export') as seal:
                freeze_reference(source, out, report)
                seal.assert_called_once_with(source.resolve(), old)
                (source / 'inputs/0.png').write_bytes(b'changed')
                with self.assertRaisesRegex(ValueError, 'different prepared images'):
                    freeze_reference(source, out, report)


if __name__ == '__main__':
    unittest.main()
