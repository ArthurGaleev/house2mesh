"""External model roots, offline diagnostics and inspectable rsync allowlists."""
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from house2mesh.assets import ROOT, asset_path, model_path, models_root
from house2mesh.workflow import file_hash
from house2mesh.weights import asset_specs, check_assets


class AssetTests(unittest.TestCase):
    def test_unset_or_empty_root_keeps_existing_layout(self):
        with patch.dict(os.environ, {'HOUSE2MESH_MODELS_DIR': ''}):
            self.assertEqual(models_root(), ROOT / 'models')
            self.assertEqual(asset_path('.cache/torch/hub/a.pt'), ROOT / '.cache/torch/hub/a.pt')

    def test_external_root_maps_models_and_both_public_caches(self):
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, {'HOUSE2MESH_MODELS_DIR': folder}):
            base=Path(folder).resolve()
            self.assertEqual(model_path('example/model.pt'), base / 'example/model.pt')
            self.assertEqual(asset_path('models/example/model.pt'), base / 'example/model.pt')
            self.assertEqual(asset_path('.cache/torch/hub/a.pt'), base / 'torch/hub/a.pt')
            self.assertEqual(asset_path('.cache/huggingface/hub/a'), base / 'huggingface/hub/a')
            with self.assertRaisesRegex(ValueError, 'Unsafe'):
                asset_path('../escape')

    def test_missing_model_reports_name_url_path_and_hash_without_modifying_files(self):
        with tempfile.TemporaryDirectory() as folder, patch.dict(os.environ, {'HOUSE2MESH_MODELS_DIR': folder}):
            root=Path(folder); fixture=root/'fixture'; fixture.write_bytes(b'checkpoint')
            row={'models/example/model.pt':{'sha256':[file_hash(fixture)],
                'url':'https://huggingface.co/example/model/resolve/pinned/model.pt','model':'Example model'}}
            with patch('house2mesh.weights.asset_catalog', return_value=row):
                with self.assertRaisesRegex(ValueError,'Missing Example model') as error:
                    check_assets()
                self.assertIn(row['models/example/model.pt']['url'], str(error.exception))
                self.assertIn(str(root/'example/model.pt'), str(error.exception))
                self.assertIn(file_hash(fixture), str(error.exception))
                target=root/'example/model.pt'; target.parent.mkdir(); target.write_bytes(fixture.read_bytes())
                self.assertTrue(check_assets()['passed'])
                target.write_bytes(b'wrong')
                with self.assertRaisesRegex(ValueError,'Wrong SHA-256'):
                    check_assets()
                self.assertEqual(target.read_bytes(),b'wrong')

    def test_rsync_lists_match_catalog_and_never_include_output_or_credentials(self):
        for profile in ['none','vggt_omega']:
            specs=asset_specs(model=profile)
            combined=[]
            for group,prefix in [('models','models/'),('cache','.cache/')]:
                rows=(ROOT/'runtime/server'/f'{profile}.{group}.files').read_text().splitlines()
                self.assertEqual(rows,sorted(set(rows)))
                self.assertTrue(all(not Path(row).is_absolute() and '..' not in Path(row).parts for row in rows))
                combined += [prefix+row for row in rows]
            self.assertEqual(set(combined),set(specs))


if __name__ == '__main__':
    unittest.main()
