"""Optional DG++ evidence for joining independent GLUEMAP seed components.

Keep raw matching immutable. Inside an existing component, Keystone sees its
ordinary pairs. Across components (or for initially unsupported images), require
a cached DG++ score above the published 0.8 threshold. Unknown pairs do not prove
overlap. This is an explicit experiment variant, not native Keystone's default.
"""
import json
from pathlib import Path

import numpy as np
import torch

from .inputs import json_digest, sha256, write_json

THRESHOLD = 0.8
RELATIVE_PATH = 'initial/gluemap-join-filter.json'


def freeze_join_filter(source, out):
    source, out = Path(source), Path(out)
    read = lambda p: json.loads(p.read_text())
    # The importer's return value is only a summary; the sealed file has membership.
    import_audit = read(out / 'initial/gluemap-import.json')
    prefix_path = source / 'native/prefix_manifest.json'
    prefix = read(prefix_path)
    report = read(source / 'run.json')
    mapping = read(source / 'frame_map.json')
    images = [{'image': r['image'].removeprefix('inputs/'), 'original': r['original'],
               'sha256': report['input_artifacts_sha256'][r['image']]} for r in mapping]
    if prefix['images'] != images or prefix['config']['skip_doppelgangers']:
        raise ValueError('DG++ prefix image identity or inference differs')
    path = source / 'native/twoview_result.pth'
    if sha256(path) != prefix['cache_sha256']['twoview_result.pth']:
        raise ValueError('DG++ score cache changed')
    data = torch.load(path, map_location='cpu', weights_only=False)
    pairs, scores = np.asarray(data['pairs']), np.asarray(data['scores'])
    if (pairs.shape != (prefix['pair_count'], 2) or pairs.dtype.kind not in 'iu'
            or scores.shape != (len(pairs),) or not np.isfinite(scores).all()
            or not ((scores >= 0) & (scores <= 1)).all()
            or pairs.min() < 0 or pairs.max() >= len(images)
            or not (pairs[:, 0] < pairs[:, 1]).all()
            or len(np.unique(pairs, axis=0)) != len(pairs)
            or json_digest(pairs.tolist()) != prefix['pairs_sha256']):
        raise ValueError('Invalid or reordered DG++ scores/pairs')
    names = [r['image'] for r in images]
    record = {
        'schema': 1, 'policy': 'dg_positive_cross_component_pairs', 'threshold': THRESHOLD,
        'same_seed_component_pairs': 'unchanged', 'unscored_cross_component_pairs': 'excluded',
        'raw_matches_changed': False, 'source_run': str(source.resolve()),
        'source_prefix_sha256': sha256(prefix_path), 'source_scores_sha256': sha256(path),
        'source_components_sha256': json_digest(import_audit['source_components']),
        'image_names': names, 'source_pairs': len(pairs),
        'positive_pairs': [[names[i], names[j]] for (i, j), s in zip(pairs, scores) if s > THRESHOLD],
    }
    write_json(out / RELATIVE_PATH, record)
    return {k: v for k, v in record.items() if k not in ('positive_pairs', 'image_names')}


def load_join_filter(run, audit, names):
    path = Path(run) / RELATIVE_PATH
    metadata = Path(run) / 'run.json'
    if metadata.is_file():
        selected = json.loads(metadata.read_text())['config'].get('gluemap_join_filter', 'none')
        if (selected == 'dg') != path.is_file():
            raise ValueError('Selected DG++ join-filter artifact is missing or unexpected')
    if not path.exists():
        return None, None
    record = json.loads(path.read_text())
    if (record.get('schema') != 1 or record.get('policy') != 'dg_positive_cross_component_pairs'
            or record.get('threshold') != THRESHOLD or record['image_names'] != names
            or record['source_components_sha256'] != json_digest(audit['source_components'])):
        raise ValueError('Join-filter identity or component mapping changed')
    groups = {}
    for group in audit['source_components']:
        for name in group['names']:
            if name in groups or name not in names:
                raise ValueError('Duplicate or unknown initializer component image')
            groups[name] = group['source_group']
    positive = set()
    known = set(names)
    for pair in record['positive_pairs']:
        if len(pair) != 2 or pair[0] == pair[1] or not set(pair) <= known:
            raise ValueError('Invalid DG++ positive pair')
        positive.add(tuple(sorted(pair)))

    def allowed(a, b):
        return ((a in groups and b in groups and groups[a] == groups[b])
                or tuple(sorted((a, b))) in positive)

    return allowed, sha256(path)
