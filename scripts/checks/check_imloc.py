"""Real full-Omega, coordinate, triangulation and mesh preflight; no quality score."""
import argparse
from collections import Counter
import json
from pathlib import Path
import shutil
import sys
import time
import unittest

import numpy as np
from scipy.ndimage import map_coordinates
import torch

from house2mesh.imloc import (ROOT, code_identity, depth_views, depth_worker_count, grid_shape,
                             match_pairs, read, run_command, scale_check)
from house2mesh.imloc_matcher import load_matcher, sample_prediction
from house2mesh.inputs import sha256, write_json
from house2mesh.vidmap_omega import verified_assets


def sampler_reference(native, shape, y, x):
    """Independent SciPy interpolation with the sampler's float32 pixel centres.

    PyTorch's float32 bilinear path rounds the scale and source coordinates to
    float32. Ideal float64 coordinates can disagree beyond the numerical check's
    tolerance on steep warp gradients, even when CPU and MPS agree exactly.
    Keep the half-pixel convention and tolerance; only match coordinate precision.
    """
    nh, nw = native.shape[:2]
    h, w = shape
    half = np.float32(.5)
    coords = [(np.asarray(y, dtype=np.float32) + half) * np.float32(nh/h) - half,
              (np.asarray(x, dtype=np.float32) + half) * np.float32(nw/w) - half]
    return np.stack([map_coordinates(native[..., d], coords, order=1, mode='nearest')
                     for d in range(native.shape[-1])], axis=-1)


def preflight_views(neighbours):
    """Choose a supported local fusion case, plus sequence-spaced probes."""
    eligible = [i for i, js in enumerate(neighbours) if len(js) >= 4]
    if not eligible:
        raise RuntimeError('No reference has four neighbours for the dense preflight')
    # The first eligible view can be a weak bridge into an otherwise supported
    # component. Use graph support only, never change cameras/depth thresholds or
    # choose using a rendered result. All three depths must still be nonempty.
    first = max(eligible, key=lambda i: len(neighbours[i]))
    triplet = [first, *neighbours[first][:2]]
    selected = list(dict.fromkeys([*triplet, eligible[len(eligible)//2], eligible[-1]]))
    return first, triplet, selected


def check(run, device, depth_workers=4):
    suite = unittest.defaultTestLoader.discover(str(ROOT / 'tests'), pattern='test_imloc.py')
    if not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful():
        raise RuntimeError('Independent geometry tests failed')
    report = read(run / 'run.json')
    rows = read(run / 'optimized_cameras.json')['cameras']
    neighbours = read(run / 'dense_graph.json')['neighbours']
    # A local triplet exercises fusion; two sequence-spaced references exercise
    # different data. These are in-sample implementation checks, not holdouts.
    first, triplet, selected = preflight_views(neighbours)
    model = load_matcher(device)
    assert {p.device.type for p in model.parameters()} == {device}
    assert model.net.bidirectional and (model.net.H_lr, model.net.H_hr) == (800, 1280)
    counts, shapes = Counter(), []
    handles = [model.net.matcher.register_forward_hook(lambda *args: counts.update(['matcher']))]
    handles.append(model.backbone.aggregator.register_forward_pre_hook(
        lambda module, args: shapes.append(list(args[0].shape))))
    for name, layer in model.net.refiners.items():
        handles.append(layer.register_forward_hook(lambda *args, name=name: counts.update(['refiner_' + name])))
    # Validate both directions against an independent CPU image sampler. This
    # is a coordinate/export check; full model CPU/MPS parity was not measured here.
    upstream = model.net.match
    sampled = {}
    index_by_path = {str(run / row['image']): i for i, row in enumerate(rows)}
    @torch.inference_mode()
    def checked_match(*args, **kwargs):
        raw = upstream(*args, **kwargs)
        if not sampled:
            for direction, index in [('AB', index_by_path[str(args[0])]), ('BA', index_by_path[str(args[1])])]:
                h, w = grid_shape(rows[index], report['config']['depth_max_side'])
                actual = sample_prediction(raw, (h,w), direction)
                y = np.array([0, h//3, h//2, h-1])
                x = np.array([0, w//3, w//2, w-1])
                native = raw['warp_' + direction][0].float().cpu().numpy()
                expected = sampler_reference(native, (h,w), y, x)
                error = np.max(np.abs(actual[y,x,:2]-expected))
                np.testing.assert_allclose(actual[y,x,:2], expected, atol=3e-6, rtol=0)
                sampled[direction] = {'max_normalized_error': float(error), 'native_shape': list(native.shape),
                                      'depth_shape':[h,w], 'reference_coordinate_dtype':'float32'}
        return raw
    model.net.match = checked_match
    started = time.monotonic()
    model, matching = match_pairs(run, device, selected=selected, model=model)
    # A resumed preflight may find every pair cached; explicitly check one forward
    # path so the actual backend/stage assertions still mean something.
    if not sampled:
        checked_match(str(run / rows[first]['image']), str(run / rows[neighbours[first][0]]['image']))
    for handle in handles:
        handle.remove()
    assert counts['matcher'] > 0 and shapes and all(s[1:3] == [2,3] for s in shapes)
    assert all(counts['refiner_' + name] == 4 * counts['matcher'] for name in model.net.refiners)
    assets = verified_assets()
    del model
    if device == 'mps':
        torch.mps.empty_cache()
    workers = depth_worker_count(depth_workers, len(selected))
    depths = list(depth_views(run, selected, workers))
    for value in depths:
        print('Preflight depth:', value, flush=True)
    if not all(x['valid_pixels'] > 0 for x in depths[:3]):
        raise RuntimeError('No valid depth for the local fusion triplet')
    scale = scale_check(run, first)
    # Use the actual reusable fusion code on three real depths in a disposable
    # subdirectory. Its output is an integration check, never the delivered mesh.
    smoke = run / 'preflight-mesh'
    smoke.mkdir(exist_ok=True)
    write_json(smoke / 'run.json', {k:v for k,v in report.items() if k != 'components'})
    write_json(smoke / 'optimized_cameras.json', {'cameras':[rows[i] for i in triplet]})
    sparse = read(run / 'sparse_depth_samples.json')
    write_json(smoke / 'sparse_depth_samples.json', {rows[i]['name']:sparse[rows[i]['name']] for i in triplet})
    (smoke / 'depth').mkdir(exist_ok=True)
    for j,i in enumerate(triplet):
        shutil.copyfile(run / 'depth' / f'{i:06d}.npz', smoke / 'depth' / f'{j:06d}.npz')
    shutil.copyfile(run / 'triangulation_check.json', smoke / 'triangulation_check.json')
    run_command(['sh','scripts/stages/fuse_vidmap.sh','--run',str(smoke),'--voxel',str(report['config']['voxel'])], run/'preflight-fusion.log')
    run_command(['sh','scripts/checks/check_keystone_mesh.sh','--run',str(smoke)], run/'preflight-fusion.log')
    result = {'passed': True, 'seconds': time.monotonic()-started, 'device':device, 'torch':torch.__version__,
              'full_model_cpu_parity': 'not remeasured; reused previously exercised full-Omega backend',
              'coordinate_checks': sampled, 'full_model_stage_counts':dict(counts), 'backbone_input_shapes': sorted({tuple(s) for s in shapes}),
              'matching':matching,'depth':depths,'depth_workers':workers,'scale':scale,'mesh':read(smoke/'completion_check.json'),
              'fusion_triplet':triplet, 'selection_policy':'Most connected eligible reference and its first two saved neighbours; spaced probes retained',
              'control_grids':read(run/'dense_graph.json')['depth_grids_match_control'],
              'source_sha256':code_identity(),'assets':assets,'independent_geometry_tests':True,
              'scope':'In-sample implementation/units/backend checks; no independent reconstruction accuracy claim'}
    write_json(run/'preflight.json',result)
    print('Preflight passed:',run/'preflight.json',flush=True)


if __name__ == '__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--run',required=True,type=Path)
    cli.add_argument('--device',choices=('mps','cuda','cpu'),default='mps')
    cli.add_argument('--depth-workers', type=int, default=4)
    args=cli.parse_args()
    check(args.run.resolve(),args.device,args.depth_workers)
