"""Auditable backend changes and the isolated upstream virtual-track resize fix."""
from pathlib import Path
import hashlib
import json
import subprocess

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT / 'vendor/gluemap'
report = {}


def patch(path, replacements, repo=REPO):
    target = repo / path
    original = subprocess.check_output(['git', '-C', str(repo), 'show', 'HEAD:' + path], text=True)
    updated = original
    versions = [original]
    for old, new in replacements:
        if old not in updated:
            raise RuntimeError('Missing pinned patch context in ' + str(target))
        updated = updated.replace(old, new)
        versions.append(updated)
    if target.read_text() not in versions:
        raise RuntimeError('Unrecognized local source changes in ' + str(target))
    target.write_text(updated)
    report[str(target.relative_to(ROOT))] = {
        'original_sha256': hashlib.sha256(original.encode()).hexdigest(),
        'patched_sha256': hashlib.sha256(updated.encode()).hexdigest(),
    }


patch('gluemap/pybind/CMakeLists.txt', [
    ('find_package(Boost REQUIRED)',
     'find_path(BOOST_PREPROCESSOR_INCLUDE_DIR boost/preprocessor.hpp\n'
     '    HINTS ${CMAKE_CURRENT_SOURCE_DIR}/../../../boost-preprocessor/include REQUIRED)'),
    ('    ${CMAKE_CURRENT_SOURCE_DIR}/vendor\n',
     '    ${CMAKE_CURRENT_SOURCE_DIR}/vendor\n    ${BOOST_PREPROCESSOR_INCLUDE_DIR}\n'),
    (' ${CERES_LIBRARIES} Boost::headers)', ' ${CERES_LIBRARIES})'),
])
patch('gluemap/utils/model_loader.py', [
    ('import torch\n', 'import torch\nfrom house2mesh.gluemap_runtime import select_device\n'),
    ('    if keys is None:\n        keys = set()\n    chosen_model = getattr(args, "chosen_model", "pi3")\n    keys.add(chosen_model)',
     '    chosen_model = getattr(args, "chosen_model", "pi3")\n    keys = {chosen_model} if keys is None else set(keys)'),
    ('    if getattr(args, "cpu", False):\n        device = torch.device("cpu")\n    else:\n        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")',
     '    device = select_device(args)'),
    ('                args.path_retrieval, map_location="cpu", weights_only=False\n            ),\n            strict=False,',
     '                args.path_retrieval, map_location="cpu", weights_only=False\n            ),\n            strict=True,'),
    ('    elif chosen_model == "vggt" and chosen_model in keys:',
     '    elif chosen_model == "vggt_omega" and chosen_model in keys:\n'
     '        from house2mesh.gluemap_omega import load_omega\n'
     '        models["vggt_omega"] = load_omega(args.path_feedforward)\n'
     '    elif chosen_model == "vggt" and chosen_model in keys:'),
])
patch('gluemap/ff_inference/local_inference.py', [
    ('    elif model_type == "vggt":',
     '    elif model_type == "vggt_omega":\n'
     '        from house2mesh.gluemap_omega import OmegaLocalInference\n'
     '        return OmegaLocalInference(model, device, dtype)\n'
     '    elif model_type == "vggt":'),
])
patch('gluemap/datasets/star.py', [
    ('        self.image_size = 518\n        self.patch_size = 14',
     '        self.is_omega = getattr(args, "chosen_model", "pi3") == "vggt_omega"\n'
     '        self.image_size = 512 if self.is_omega else 518\n'
     '        self.patch_size = 16 if self.is_omega else 14'),
    ('        valid_edges = valid_edges[\n            valid_edges[:, 0] < valid_edges[:, 1]',
     '        if self.is_omega:\n'
     '            from house2mesh.gluemap_omega import image_changes\n'
     '            self.omega_canvas, self.images_change = image_changes(self.images_shape_ori)\n\n'
     '        valid_edges = valid_edges[\n            valid_edges[:, 0] < valid_edges[:, 1]'),
    ('    def __len__(self) -> int:',
     '    def load_images(self, indexes, load_1024=False):\n'
     '        if self.is_omega:\n'
     '            from house2mesh.gluemap_omega import load_star_images\n'
     '            return load_star_images(self, indexes, load_1024)\n'
     '        return super().load_images(indexes, load_1024)\n\n'
     '    def __len__(self) -> int:'),
])
patch('vggt_omega/models/vggt_omega.py', [
    ('with torch.autocast(device_type="cuda", dtype=amp_dtype):',
     'with torch.autocast(device_type=images.device.type, dtype=amp_dtype, enabled=images.device.type == "cuda"):'),
], repo=ROOT / 'vendor/vggt-omega')
patch('gluemap/utils/gpu.py', [
    ('from gluemap.utils.model_loader import load_models', 'from house2mesh.gluemap_runtime import select_device'),
    ('    # Dummy load models to get device\n    _, device = load_models(args, keys=set())\n    dtype = torch.float32 if device.type == "cpu" else torch.bfloat16',
     '    device = select_device(args)\n    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32'),
])
for name in ('controllers/base_inference.py', 'controllers/star_inference.py'):
    patch('gluemap/' + name, [
        ('import torch\n', 'import torch\nfrom house2mesh.gluemap_runtime import synchronize_device, empty_device_cache\n'),
        ('torch.cuda.synchronize()', 'synchronize_device(self.device)'),
    ] + ([('torch.cuda.empty_cache()', 'empty_device_cache()'),
          ('        if torch.cuda.is_available():\n            empty_device_cache()', '        empty_device_cache()')]
         if name.endswith('base_inference.py') else [
             ('        return BatchInferenceStar(\n',
              '        if chosen_model == "pi3x":\n'
              '            from house2mesh.gluemap_weights import check_pi3x_rgb_keys\n'
              '            check_pi3x_rgb_keys(models[chosen_model], self.args.path_feedforward)\n'
              '        return BatchInferenceStar(\n')]))
patch('gluemap/controllers/image_retrieval.py', [
    ('import torch\n', 'import torch\nfrom house2mesh.gluemap_runtime import empty_device_cache\n'),
    ('        if torch.cuda.is_available():\n            torch.cuda.empty_cache()', '        empty_device_cache()'),
])
for name in ('pi3', 'vggt'):
    patch('gluemap/ff_inference/' + name + '_inference.py', [
        ('import torch\n', 'import torch\nfrom house2mesh.gluemap_runtime import inference_autocast\n'),
        ('with torch.cuda.amp.autocast(dtype=self.dtype):', 'with inference_autocast(self.device, self.dtype):'),
    ])
# MPS cannot represent float64: keep native geometry precision on CPU instead.
patch('gluemap/estimators/covisibility_extraction.py', [
    ('        extrinsics = predictions["extrinsics"]',
     '        if predictions["extrinsics"].device.type == "mps":\n            predictions = {k: v.cpu() if isinstance(v, torch.Tensor) else v for k, v in predictions.items()}\n        extrinsics = predictions["extrinsics"]'),
    # This exact early inverse resize is also removed by upstream PR22.
    # The controller already restores both real and virtual tracks once.
    ('        if "track" in predictions and self.include_track:\n            for i in range(indexes.shape[0]):\n                for j, _idx_inner in enumerate(indexes[i].tolist()):\n                    tracks_virtual[i, j] = rescale_tracks_single(\n                        tracks_virtual[i, j], images_change[i][j]\n                    )\n',
     '        # Leave virtual tracks in the model canvas; restore_image_shape rescales once.\n'),
])
patch('gluemap/controllers/gluemap_impl.py', [
    ('import torch\n', 'import torch\nfrom house2mesh.gluemap_runtime import empty_device_cache\n'),
    ('torch.cuda.empty_cache()', 'empty_device_cache()'),
    ('                matching_pairs,\n                camera_model=',
     '                matching_pairs,\n                device="cuda" if str(getattr(args, "device", "cuda")).startswith("cuda") else "cpu",\n                camera_model='),
    ('        # Step 2: Generate dataset from outputs',
     '        from house2mesh.gluemap_reuse import begin_star_stage\n'
     '        begin_star_stage(args)\n\n'
     '        # Step 2: Generate dataset from outputs'),
])
patch('gluemap/controllers/global_refinement.py', [
    ('import torch\n', 'import torch\nfrom house2mesh.gluemap_runtime import empty_device_cache\n'),
    ('        device="cuda",', '        device="cuda" if str(getattr(args, "device", "cuda")).startswith("cuda") else "cpu",'),
    ('torch.cuda.empty_cache()', 'empty_device_cache()'),
])
patch('thirdparty/vggsfm/vggsfm_tracker.py', [
    ('import torch\n', 'import torch\nfrom house2mesh.gluemap_runtime import empty_device_cache\n'),
    ('torch.cuda.empty_cache()', 'empty_device_cache()'),
])
# The complete SALAD checkpoint supplies DINOv2 weights; avoid a floating hub source
# and an unnecessary second pretrained-weight download.
patch('models/backbones/dinov2.py', [
    ('import torch\n', 'import torch\nfrom pathlib import Path\n'),
    ("torch.hub.load('facebookresearch/dinov2', model_name)",
     "torch.hub.load(str(Path(__file__).resolve().parents[5] / 'dinov2'), model_name, source='local', pretrained=False)"),
], repo=REPO / 'thirdparty/salad')
patch('mast3r/model.py', [
    ("torch.load(model_path, map_location='cpu')",
     "torch.load(model_path, map_location='cpu', weights_only=False)"),
], repo=REPO / 'thirdparty/doppelgangers-plusplus')
(ROOT / '.work').mkdir(exist_ok=True)
(ROOT / '.work/gluemap-patches.json').write_text(json.dumps(report, indent=2) + '\n')
print('Applied', len(report), 'pinned source patches')
