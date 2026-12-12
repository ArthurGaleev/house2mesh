"""Reject false room links without rewriting matches or prohibiting supported joins."""
import json
from pathlib import Path
import tempfile
import unittest

import h5py
import numpy as np
import torch

from house2mesh.inputs import json_digest, sha256, write_json
from house2mesh.keystone_join_filter import freeze_join_filter, load_join_filter, RELATIVE_PATH
from tests import test_keystone_components as components


def save_filter(root, names, positive):
    audit = json.loads((root/'initial/gluemap-import.json').read_text())
    record = {'schema': 1, 'policy': 'dg_positive_cross_component_pairs', 'threshold': .8,
              'image_names': names, 'source_components_sha256': json_digest(audit['source_components']),
              'positive_pairs': positive}
    write_json(root/RELATIVE_PATH, record)
    write_json(root/'run.json', {'config': {'gluemap_join_filter': 'dg'}})
    return audit


class JoinFilterTests(unittest.TestCase):
    def test_native_registration_cannot_join_without_positive_cross_component_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); path, names, _ = components.fixture(root, True)
            digest = sha256(path)
            save_filter(root, names, [])
            case = components.ComponentRegistrationTests()
            model, report = case.run_case(root, path)
            self.assertEqual(model.num_reg_images(), 11)
            self.assertEqual(sorted(map(len, report['component_image_ids'])), [5, 6])
            self.assertEqual(report['unregistered_names'], [names[11]])
            self.assertGreater(np.linalg.norm(model.find_image_with_name(names[6]).projection_center()), 100)
            self.assertEqual(sha256(path), digest)
            with h5py.File(root/'keystone/branches/0/inputs.h5') as subset, h5py.File(path) as source:
                self.assertNotIn('0_6', subset['matches/matches'])
                np.testing.assert_array_equal(subset['matches/matches/0_1/matches'][:],
                                              source['matches/matches/0_1/matches'][:])
            save_filter(root, names, [[names[0], names[6]]])
            with self.assertRaisesRegex(ValueError, 'recipe changed'):
                case.run_case(root, path)

    def test_positive_cross_links_still_recover_misgauged_and_unplaced_cameras(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); path, names, expected = components.fixture(root, True)
            save_filter(root, names, [[names[0], names[6]], [names[0], names[11]]])
            model, _ = components.ComponentRegistrationTests().run_case(root, path)
            self.assertEqual(model.num_reg_images(), 12)
            centers = np.array([model.find_image_with_name(n).projection_center() for n in names])
            np.testing.assert_allclose(centers, expected[:, :3, 3], atol=.01)

    def test_missing_filter_and_changed_component_identity_fail_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); _, names, _ = components.fixture(root, True)
            audit = save_filter(root, names, [])
            audit['source_components'][0]['names'].pop()
            with self.assertRaisesRegex(ValueError, 'identity'):
                load_join_filter(root, audit, names)
            (root/RELATIVE_PATH).unlink()
            with self.assertRaisesRegex(ValueError, 'missing'):
                load_join_filter(root, audit, names)

    def test_freeze_checks_cache_hash_order_and_score_values(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory); source = root/'source'; out = root/'out'
            (source/'native').mkdir(parents=True); out.mkdir()
            mapping = [{'image':f'inputs/{i}.png','original':f'{i}.jpg'} for i in range(3)]
            write_json(source/'frame_map.json', mapping)
            write_json(source/'run.json', {'input_artifacts_sha256':{r['image']:'test-image-hash' for r in mapping}})
            images = [{'image':f'{i}.png','original':f'{i}.jpg','sha256':'test-image-hash'} for i in range(3)]
            pairs = np.array([[0,1],[0,2],[1,2]])
            data = {'pairs':pairs,'scores':torch.tensor([.81,.8,.1])}
            cache = source/'native/twoview_result.pth'; torch.save(data,cache)
            prefix = {'images':images,'config':{'skip_doppelgangers':False},'pair_count':3,
                      'pairs_sha256':json_digest(pairs.tolist()),'cache_sha256':{'twoview_result.pth':sha256(cache)}}
            write_json(source/'native/prefix_manifest.json',prefix)
            audit = {'source_components':[{'source_group':0,'names':['0.png','1.png']}]}
            write_json(out/'initial/gluemap-import.json',audit)
            freeze_join_filter(source,out)
            record = json.loads((out/RELATIVE_PATH).read_text())
            self.assertEqual(record['positive_pairs'],[['0.png','1.png']])
            data['scores'][0] = float('nan'); torch.save(data,cache)
            with self.assertRaisesRegex(ValueError,'cache changed'):
                freeze_join_filter(source,out)
            prefix['cache_sha256']['twoview_result.pth']=sha256(cache)
            write_json(source/'native/prefix_manifest.json',prefix)
            with self.assertRaisesRegex(ValueError,'Invalid'):
                freeze_join_filter(source,out)


if __name__ == '__main__':
    unittest.main()
