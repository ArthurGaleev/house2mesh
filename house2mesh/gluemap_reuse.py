"""Checked reuse of image-only SALAD/DG++ work, never geometry predictions."""
import importlib.metadata
import json
import logging
from pathlib import Path
import random
import shutil
import subprocess

import numpy as np
import torch

from .inputs import json_digest, sha256, write_json

ROOT = Path(__file__).resolve().parents[1]
CACHES = ('salad_descriptors.pt', 'twoview_result.pth')
PREFIX_CONFIG = ('device', 'seed', 'is_sequential', 'sample_frequency', 'camera_model',
                 'intrinsics_mode', 'num_neighbors', 'num_neighbors_sequential',
                 'batch_size', 'retrieval_batch_size', 'num_workers', 'skip_doppelgangers')


def read(path):
    return json.loads(path.read_text())


def check_prefix_identity(previous, current):
    """Allow only reviewed exact-file transitions outside SALAD/DG execution.

    Older manifests stay immutable. The allowlist cannot excuse changed packages,
    weights, other source files, or an unreviewed edit to either approved file.
    """
    if previous == current:
        return None
    transitions = read(ROOT / 'runtime/gluemap/prefix_compatibility.json')
    for transition in transitions:
        expected = {**previous, 'files': dict(previous['files'])}
        for name, pair in transition['files'].items():
            if expected['files'].get(name) != pair['before']:
                break
            expected['files'][name] = pair['after']
        else:
            if expected == current:
                return transition['id']
    raise ValueError('Prefix source/runtime/weight identity differs')


def prefix_identity():
    """Only dependencies of retrieval, pair selection and DG++ (not Pi3/Pi3X)."""
    files = [ROOT / name for name in (
        'runtime/gluemap/pyproject.toml', 'runtime/gluemap/uv.lock',
        'scripts/env_gluemap.sh', 'house2mesh/gluemap_runtime.py')]
    vendor = ROOT / 'vendor/gluemap'
    files += list((vendor / 'gluemap/datasets').glob('*.py'))
    files += [vendor / ('gluemap/' + name) for name in (
        'controllers/image_retrieval.py', 'controllers/twoview_inference.py',
        'controllers/base_inference.py', 'utils/cli.py', 'utils/gpu.py',
        'utils/load_fn.py', 'utils/model_loader.py')]
    repos = {}
    for name in ('dinov2', 'gluemap/thirdparty/salad',
                 'gluemap/thirdparty/doppelgangers-plusplus',
                 'gluemap/thirdparty/doppelgangers-plusplus/dust3r',
                 'gluemap/thirdparty/doppelgangers-plusplus/dust3r/croco'):
        path = ROOT / 'vendor' / name
        repos[name] = {
            'revision': subprocess.check_output(['git', '-C', str(path), 'rev-parse', 'HEAD'], text=True).strip(),
            'diff_sha256': __import__('hashlib').sha256(subprocess.check_output(
                ['git', '-C', str(path), 'diff', '--binary'])).hexdigest()}
    weights = read(ROOT / 'runtime/gluemap/weights.json')
    return {'schema': 1, 'files': {str(p.relative_to(ROOT)): sha256(p) for p in files},
            'repositories': repos, 'weights': {k: weights[k] for k in ('salad', 'dg')},
            'packages': {k: importlib.metadata.version(k) for k in
                         ('torch', 'torchvision', 'numpy', 'Pillow', 'faiss-cpu')},
            'neural_policy': 'FP32 MPS/CPU; native BF16 CUDA; no implicit MPS fallback'}


def input_rows(run):
    report = read(run / 'run.json')
    result = []
    for row in read(run / 'frame_map.json'):
        digest = report['input_artifacts_sha256'][row['image']]
        if sha256(run / row['image']) != digest:
            raise ValueError('Prefix image changed: ' + row['image'])
        result.append({'image': row['image'].removeprefix('inputs/'),
                       'original': row['original'], 'sha256': digest})
    return result


def validate_arrays(descriptors, outputs, images, pairs):
    if (not isinstance(descriptors, torch.Tensor) or descriptors.ndim != 2 or
            descriptors.shape != (len(images), 8448) or descriptors.dtype != torch.float32 or
            not torch.isfinite(descriptors).all()):
        raise ValueError('Invalid SALAD descriptors')
    scores = outputs.get('scores')
    actual = np.asarray(outputs.get('pairs'))
    if (not isinstance(scores, torch.Tensor) or scores.shape != (len(pairs),) or
            not scores.is_floating_point() or not torch.isfinite(scores).all() or
            not ((scores >= 0) & (scores <= 1)).all()):
        raise ValueError('Invalid DG++ scores')
    if (actual.dtype.kind not in 'iu' or actual.shape != (len(pairs), 2) or
            not np.array_equal(actual, pairs) or actual.min() < 0 or
            actual.max() >= len(images) or not (actual[:, 0] < actual[:, 1]).all()):
        raise ValueError('DG++ ordered pairs differ or are invalid')


def record_prefix(run):
    native = run / 'native'
    config = read(run / 'native_config.json')
    plan = read(native / 'pair_plan.json')
    rows = input_rows(run)
    if [r['image'] for r in rows] != plan['images']:
        raise ValueError('Prefix image ordering differs')
    descriptors = torch.load(native / CACHES[0], map_location='cpu', weights_only=False)
    outputs = torch.load(native / CACHES[1], map_location='cpu', weights_only=False)
    validate_arrays(descriptors, outputs, plan['images'], plan['pairs'])
    manifest = {'identity': prefix_identity(), 'config': {k: config[k] for k in PREFIX_CONFIG},
                'images': rows, 'pairs_sha256': json_digest(plan['pairs']),
                'pair_count': len(plan['pairs']),
                'cache_sha256': {name: sha256(native / name) for name in CACHES}}
    write_json(native / 'prefix_manifest.json', manifest)
    return manifest


def record_legacy_prefix(run):
    """Backfill only while the recorded legacy execution dependencies still match."""
    from .gluemap import identity
    old = read(run / 'run.json')
    current = identity()
    saved = old['execution_identity']
    required = [k for k in saved if k.startswith(('runtime/gluemap/', 'vendor/'))]
    required += ['scripts/stages/run_gluemap.py', 'scripts/patch_gluemap.py',
                 'scripts/env_gluemap.sh', 'house2mesh/gluemap_runtime.py']
    if 'native' not in old['completed_stages']:
        raise ValueError('Legacy native stage has not completed')
    for name in required:
        # Older runs recorded the same driver before it moved into stages/.
        key = name if name in saved else name.replace('scripts/stages/', 'scripts/')
        if key not in saved or name not in current or saved[key] != current[name]:
            raise ValueError('Cannot attest legacy prefix after source changes: ' + name)
    for name in ('frame_map.json', 'native_config.json'):
        if sha256(run / name) != old['input_artifacts_sha256'][name]:
            raise ValueError('Legacy input metadata changed: ' + name)
    manifest = record_prefix(run)
    manifest['legacy_attestation'] = {k: current[k] for k in required}
    write_json(run / 'native/prefix_manifest.json', manifest)
    return manifest


def import_prefix(source, run):
    """Import into a new native directory; rebuild and verify the actual pair plan."""
    source, run = source.resolve(), run.resolve()
    old = read(source / 'run.json')
    new = read(run / 'run.json')
    manifest = read(source / 'native/prefix_manifest.json')
    if 'native' not in old['completed_stages']:
        raise ValueError('Prefix source native stage has not completed')
    transition = check_prefix_identity(manifest['identity'], prefix_identity())
    for key in ('input_sequence_sha256', 'input_content_sha256'):
        if old[key] != new[key]:
            raise ValueError('Prefix original inputs differ')
    if manifest['images'] != input_rows(source) or manifest['images'] != input_rows(run):
        raise ValueError('Prefix ordered working images differ')
    config = read(run / 'native_config.json')
    if manifest['config'] != {k: config[k] for k in PREFIX_CONFIG}:
        raise ValueError('Prefix inference or pairing configuration differs')
    native = run / 'native'
    if any(native.iterdir()):
        raise ValueError('Import prefix only into an empty native directory')
    # These caches are small. Independent copies keep source results immutable.
    for name in CACHES:
        src = source / 'native' / name
        if sha256(src) != manifest['cache_sha256'][name]:
            raise ValueError('Prefix cache changed: ' + name)
        shutil.copyfile(src, native / name)
    from gluemap.utils.cli import get_args_parser
    from gluemap.datasets.sequential_twoview import SequentialTwoViewDataset
    args = get_args_parser().parse_args([])
    vars(args).update(config)
    # The recorded paths name the final run. Validate against its pending sibling.
    args.images_path, args.write_path = str(run / 'inputs'), str(native)
    args.curr_path = args.curr_processed = args.write_path
    dataset = SequentialTwoViewDataset(args)
    pairs = np.asarray(dataset.pairs).tolist()
    if ([r['image'] for r in manifest['images']] != dataset.images_list or
            manifest['pairs_sha256'] != json_digest(pairs)):
        raise ValueError('Rebuilt prefix image order or ordered candidate pairs differ')
    descriptors = torch.load(native / CACHES[0], map_location='cpu', weights_only=False)
    outputs = torch.load(native / CACHES[1], map_location='cpu', weights_only=False)
    validate_arrays(descriptors, outputs, dataset.images_list, pairs)
    imported = {'source': str(source), 'source_manifest_sha256': sha256(source / 'native/prefix_manifest.json'),
                'manifest': manifest, 'rebuilt_pairs_exact': True, 'geometry_reused': False,
                'identity_transition': transition}
    write_json(run / 'prefix_reuse.json', imported)
    logging.info('Imported SALAD and DG++: %d images, %d verified ordered pairs; no geometry',
                 len(dataset.images_list), len(pairs))
    return imported


def begin_star_stage(args):
    """Same RNG boundary in fresh/cached paths, after all image-only prefix work."""
    if not getattr(args, 'h2m_stage_seed', False):
        return
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    record_prefix(Path(args.write_path).parent)
    logging.info('Star-stage RNG reset to %d for both fresh and reused prefix paths', args.seed)
