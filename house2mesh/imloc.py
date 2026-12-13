"""Full RoMa-Omega + ImLoc-style depth with immutable existing cameras."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

import cv2
import numpy as np
from PIL import Image

from .imloc_geometry import normalized_to_pixels, resized_intrinsics, triangulate_pixels
from .camera_export import check_camera_export
from .inputs import inventory, json_digest, sha256, write_json
from .mesh_check import verify_mesh
from .prepare import preparing_run

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_text())


def grid_shape(row, max_side=504):
    scale = max_side / max(row['width'], row['height'])
    return tuple(max(14, round(v * scale / 14) * 14) for v in (row['height'], row['width']))


def graph(rows, count):
    names = {r['name']: i for i, r in enumerate(rows)}
    neighbours = [list(dict.fromkeys(names[n] for n in r['neighbours']
                                     if n in names and names[n] != i))[:count]
                  for i, r in enumerate(rows)]
    pairs = sorted({tuple(sorted((i, j))) for i, js in enumerate(neighbours) for j in js})
    return neighbours, pairs


def save_npz(path, **values):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix='.' + path.name, delete=False) as f:
        temporary = Path(f.name)
        try:
            np.savez_compressed(f, **values)
            f.flush()
            os.fsync(f.fileno())
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def code_identity():
    files = [ROOT / 'house2mesh/assets.py', ROOT / 'scripts/env_models.sh',
             ROOT / 'scripts/stage.sh', ROOT / 'scripts/env_imloc.sh', ROOT / 'scripts/env_vidmap.sh',
             ROOT / 'house2mesh/camera_export.py', ROOT / 'scripts/stages/export_keystone_camera_only.py',
             ROOT / 'house2mesh/inputs.py', ROOT / 'house2mesh/prepare.py',
             ROOT / 'house2mesh/vidmap_omega.py', ROOT / 'house2mesh/dense_geometry.py',
             ROOT / 'scripts/stages/fuse_vidmap.py', ROOT / 'scripts/stages/fuse_vidmap.sh', ROOT / 'scripts/env_da3.sh',
             ROOT / 'house2mesh/mesh_check.py', ROOT / 'scripts/checks/check_keystone_mesh.py', ROOT / 'scripts/checks/check_keystone_mesh.sh',
             ROOT / 'runtime/vidmap/uv.lock', ROOT / 'runtime/vidmap/sources.json', ROOT / 'runtime/vidmap/omega.json',
             ROOT / 'runtime/da3/uv.lock', *sorted((ROOT / 'house2mesh').glob('imloc*.py')),
             *sorted((ROOT / 'scripts').rglob('*imloc*.py')), ROOT / 'tests/test_imloc.py']
    return {str(p.relative_to(ROOT)): sha256(p) for p in files}


def vendor_identity():
    paths = ['vendor/vidmap', 'vendor/romaomega', 'vendor/romaomega/third_party/vggtomega']
    result = {}
    for name in paths:
        revision = subprocess.check_output(['git', '-C', str(ROOT / name), 'rev-parse', 'HEAD'], text=True).strip()
        diff = subprocess.check_output(['git', '-C', str(ROOT / name), 'diff', '--binary'])
        result[name] = {'revision': revision, 'patch_sha256': hashlib.sha256(diff).hexdigest()}
    return result


def configuration(args):
    return {'matcher': 'RoMa-Omega', 'setting': 'precise', 'matcher_resolutions': [800, 1280],
            'bidirectional': True, 'pair_microbatch': 1, 'depth_max_side': args.depth_max_side,
            'neighbours': args.neighbours, 'confidence_threshold': .05, 'angular_threshold_degrees': 2.,
            'minimum_inliers': 4, 'voxel': args.voxel, 'triangulation_device': 'cpu',
            'triangulation_dtype': 'float64', 'cache_dtype': 'float32', 'depth_confidence': 'binary_valid',
            'depth_source': 'imloc_style_triangulation'}


def checked_camera_control(source):
    """Accept checked camera-only exports or the legacy completed-mesh contract."""
    report = read(source / 'run.json')
    if 'camera_export' in report:
        if report['status'] not in ('cameras_exported', 'completed'):
            raise ValueError('A completed, checked camera export is required')
        check_camera_export(source, report)
        return report
    checks = read(source / 'completion_check.json')
    native_flags = ('original_inputs_unchanged', 'finite_mesh_and_proper_camera_rotations',
                    'mesh_camera_shared_transform_verified', 'all_final_depth_scales_positive')
    passed = checks.get('passed') is True or ('passed' not in checks and
              report['method'].startswith('VidMap') and all(checks.get(k) is True for k in native_flags))
    if report['status'] != 'completed' or not passed:
        raise ValueError('A completed, checked camera reconstruction is required')
    if 'files_sha256' in checks:
        verify_mesh(source, report)
    elif sha256(source / 'primary.glb') != checks.get('mesh_sha256'):
        raise ValueError('Camera control mesh differs from its completion check')
    return report


def check_control_raster(data, row, target_shape, native_lift=False):
    """Validate the source's declared convention; new depths always use integer centres."""
    shape = tuple(data['depth_shape']) if 'depth_shape' in data else data['depth'].shape
    expected = resized_intrinsics(row, *shape)
    if native_lift:
        # Exact native DepthLiftReader samples x*original_width/width. Its saved
        # lift deliberately omits the half-pixel recentering used by our matcher.
        expected[:2, 2] += .5
    np.testing.assert_allclose(data['intrinsics'], expected, atol=1e-4)
    np.testing.assert_allclose(data['world_to_camera'], row['world_to_camera'], atol=1e-5)
    return tuple(shape) == tuple(target_shape)


def prepare(args):
    if args.out.resolve().is_relative_to(args.camera_run.resolve()):
        raise ValueError('Choose a new output outside the camera control')
    with preparing_run(args.out, args.photos) as pending:
        return _prepare(args, pending)


def _prepare(args, out):
    source, photos = args.camera_run.resolve(), args.photos.resolve()
    old = checked_camera_control(source)
    camera_only = 'camera_export' in old
    current = inventory(photos)
    for key in ('sequence_sha256', 'content_sha256'):
        if current[key] != old['input_' + key]:
            raise ValueError('Original input identity differs from the camera control')
    config = configuration(args)
    provider = old['method'].split(' ·', 1)[0].split(' +', 1)[0]
    native_lift = provider == 'VidMap' and old['config'].get('depth_source') == 'native'
    report = {'method': f'ImLoc-style · RoMa-Ω · Fixed {provider} cameras' + (' · Camera-only export' if camera_only else ''),
              'status': 'prepared', 'quality': 'unreviewed', 'stage': 'prepared',
              'started_utc': datetime.now(timezone.utc).isoformat(), 'config': config,
              'device': args.device, 'implicit_mps_fallback': False,
              'cpu_stages': ['float64 robust one-DOF triangulation', 'cross-view filtering and TSDF'],
              'dense_confidence_policy': 'triangulation_valid', 'reused_from': str(source),
              'photos': str(photos), 'inherited_viewing_reference': old.get('upright', old.get('inherited_viewing_reference')),
              'unique_inputs': old['unique_inputs'], 'readable_photos': old['readable_photos'],
              'registered_inputs': old.get('registered_inputs'), 'coverage': old.get('coverage'),
              'input_sequence_sha256': current['sequence_sha256'], 'input_content_sha256': current['content_sha256'],
              'camera_control': {'run': str(source), 'config': old['config'], 'source_commit': old.get('source_commit'),
                                 'initialization': old.get('initialization')},
              'command': ['./scripts/stage.sh', 'imloc', *sys.argv[1:]], 'components': [],
              'match_cache_source': str(args.reuse_matches_from.resolve()) if args.reuse_matches_from else None,
              'result_note': 'Preparing fixed-camera dense comparison; no quality result yet.'}
    frozen = {}
    for name in ('photo_inventory.json', 'frame_map.json', 'pose_support.json', 'camera_export_check.json'):
        if (source / name).is_file():
            shutil.copyfile(source / name, out / name)
            frozen[name] = sha256(out / name)
    write_json(out / 'control_run.json', old)
    plans = read(source / 'component_plan.json') if (source / 'component_plan.json').is_file() else [
        {'id': 0, 'run': '.', 'name': 'Main reconstruction', 'placement': 'native camera frame'}]
    image_hashes = {}
    for plan in plans:
        relative = Path(plan['run'])
        if relative.is_absolute() or '..' in relative.parts:
            raise ValueError('Unsafe component path')
        src, dst = source / relative, out / relative
        dst.mkdir(parents=True, exist_ok=True)
        for name in ('optimized_cameras.json', 'sparse_depth_samples.json', *(['camera_rasters.json'] if camera_only else [])):
            shutil.copyfile(src / name, dst / name)
            frozen[str(relative / name)] = sha256(dst / name)
        (dst / 'inputs').symlink_to(os.path.relpath((src / 'inputs').resolve(), dst), target_is_directory=True)
        rows = read(dst / 'optimized_cameras.json')['cameras']
        neighbours, pairs = graph(rows, args.neighbours)
        declared = read(src / 'camera_rasters.json')['views'] if camera_only else None
        if declared is not None and len(declared) != len(rows):
            raise ValueError('Camera-only raster membership differs')
        raster_checks = []
        for i, row in enumerate(rows):
            image_path = src / row['image']
            image_hashes[str(relative / row['image'])] = sha256(image_path)
            with Image.open(image_path) as im:
                if im.size != (row['width'], row['height']):
                    raise ValueError('Working image/camera dimensions differ')
            shape = grid_shape(row, args.depth_max_side)
            if camera_only:
                if declared[i]['name'] != row['name']:
                    raise ValueError('Camera-only raster ordering differs')
                same = check_control_raster(declared[i], row, shape)
            else:
                with np.load(src / 'depth' / f'{i:06d}.npz') as data:
                    same = check_control_raster(data, row, shape, native_lift)
            raster_checks.append(same)
        component = {k: v for k, v in plan.items() if k in ('id', 'run', 'name', 'placement', 'sparse_points')}
        component.update(camera_count=len(rows), status='prepared' if len(rows) >= 5 else 'sparse_only_insufficient_views')
        report['components'].append(component)
        local = {**report, 'components': None, 'completed_stages': [], 'stage_seconds': {},
                 'registered_inputs': len(rows), 'reused_from': str(src),
                 'config': config, 'component_id': plan['id']}
        local.pop('components')
        if relative != Path('.'):
            write_json(dst / 'run.json', local)
        write_json(dst / 'dense_graph.json', {'neighbours': neighbours, 'pairs': pairs,
                   'selection': 'up to 12 saved sparse-covisibility neighbours per reference; within component only',
                   'depth_grids_match_control': all(raster_checks) and not native_lift,
                   'depth_grid_shapes_match_control': all(raster_checks),
                   'control_pixel_convention': 'native VidMap lift; new depth uses integer-centred Omega sampling' if native_lift else 'same integer-centred sampling',
                   'raster_views_checked': len(rows)})
        frozen[str(relative / 'dense_graph.json')] = sha256(dst / 'dense_graph.json')
        print(f"Prepared group {plan['id']}: {len(rows)} cameras, {len(pairs)} unique pairs; raster sizes match control={all(raster_checks)}, native-lift convention={native_lift}", flush=True)
    report.update(frozen_files_sha256=frozen, input_artifacts_sha256=image_hashes,
                  completed_stages=[], stage_seconds={}, vendor_identity=vendor_identity())
    # Each separate mesh needs the same immutable-input contract for match reuse.
    for component in report['components']:
        relative = Path(component['run'])
        if relative == Path('.'):
            continue
        child = read(out / relative / 'run.json')
        prefix = str(relative) + '/'
        child.update(frozen_files_sha256={k[len(prefix):]: v for k, v in frozen.items() if k.startswith(prefix)},
                     input_artifacts_sha256={k[len(prefix):]: v for k, v in image_hashes.items() if k.startswith(prefix)},
                     vendor_identity=report['vendor_identity'])
        write_json(out / relative / 'run.json', child)
    write_json(out / 'run.json', report)
    return report


def check_frozen(out, report, originals=False):
    source = Path(report['reused_from'])
    if (out / 'camera_export_check.json').is_file():
        check_camera_export(source, read(source / 'run.json'))
    for name, digest in report['frozen_files_sha256'].items():
        if sha256(out / name) != digest:
            raise ValueError('Frozen export changed: ' + name)
        if not name.endswith('dense_graph.json') and sha256(source / name) != digest:
            raise ValueError('Camera control changed: ' + name)
    for name, digest in report['input_artifacts_sha256'].items():
        if sha256(out / name) != digest:
            raise ValueError('Working input changed: ' + name)
    if originals:
        current = inventory(Path(report['photos']))
        for key in ('sequence_sha256', 'content_sha256'):
            if current[key] != report['input_' + key]:
                raise ValueError('Original photos changed')
    if vendor_identity() != report['vendor_identity']:
        raise ValueError('Inference source checkout changed')


def pair_context(config):
    """Snapshot the shared part of the cache identity once per matching pass."""
    return {'config': config, 'matcher_adapter': sha256(ROOT / 'house2mesh/imloc_matcher.py'),
            'omega_adapter': sha256(ROOT / 'house2mesh/vidmap_omega.py'),
            'pins': read(ROOT / 'runtime/vidmap/omega.json')}


def pair_identity(run, rows, pair, *, context=None):
    if context is None:
        context = pair_context(read(run / 'run.json')['config'])
    return json_digest({'names': [rows[i]['name'] for i in pair], **context})


def pair_path(run, i, j):
    return run / 'matches' / f'{min(i,j):06d}-{max(i,j):06d}.npz'


def import_matches(source, run):
    """Reuse exact image-pair fields, remapping indices without changing camera/depth outputs."""
    source, run = source.resolve(), run.resolve()
    old, report = read(source / 'run.json'), read(run / 'run.json')
    if (old['status'] not in ('completed', 'failed') or 'matching' not in old['completed_stages']
            or (old['status'] == 'failed' and old.get('stage') not in ('depth', 'fusion', 'checks'))):
        raise ValueError('Dense match source must have completed matching and be stopped or completed')
    check_frozen(source, old)
    matcher_fields = ('matcher', 'setting', 'matcher_resolutions', 'bidirectional',
                      'pair_microbatch', 'depth_max_side', 'cache_dtype')
    if old['device'] != report['device'] or any(old['config'][k] != report['config'][k] for k in matcher_fields):
        raise ValueError('Dense match source has different matcher settings or backend')
    for file in ('house2mesh/imloc_matcher.py', 'house2mesh/vidmap_omega.py',
                 'runtime/vidmap/omega.json', 'runtime/vidmap/uv.lock'):
        if old['source_sha256'][file] != sha256(ROOT / file):
            raise ValueError('Dense matcher source/runtime changed: ' + file)
    rows, previous = read(run / 'optimized_cameras.json')['cameras'], read(source / 'optimized_cameras.json')['cameras']
    available = {(previous[i]['name'], previous[j]['name']): (i, j)
                 for i, j in read(source / 'dense_graph.json')['pairs']}
    upstream_imports = read(source / 'cache_reuse.json')['pairs'] if (source / 'cache_reuse.json').exists() else {}
    original, target_context = pair_context(old['config']), pair_context(report['config'])
    imports = {}
    for i, j in read(run / 'dense_graph.json')['pairs']:
        pair = available.get((rows[i]['name'], rows[j]['name']))
        # Opposite row order is intentionally not reused: AB and BA are distinct.
        if pair is None:
            continue
        for target, prior in zip((i, j), pair):
            a, b = rows[target], previous[prior]
            if ((a['width'], a['height']) != (b['width'], b['height']) or
                report['input_artifacts_sha256'][a['image']] != old['input_artifacts_sha256'][b['image']]):
                raise ValueError('Dense cache image identity/grid differs: ' + a['name'])
        src, dst = pair_path(source, *pair), pair_path(run, i, j)
        identity = pair_identity(source, previous, pair, context=original)
        validate_pair_cache(src, identity, upstream_imports.get(src.name))
        with np.load(src) as data:
            identity = str(data['identity'])
            for key, index in (('forward', i), ('backward', j)):
                field = data[key]
                if field.dtype != np.float32 or field.shape != (*grid_shape(rows[index], report['config']['depth_max_side']), 3) or not np.isfinite(field).all():
                    raise ValueError('Invalid dense source field: ' + str(src))
        digest = sha256(src)
        if dst.exists():
            if sha256(dst) != digest:
                raise ValueError('Existing target cache differs: ' + str(dst))
        else:
            dst.parent.mkdir(exist_ok=True)
            # Same-volume hardlinks avoid duplicating the large immutable cache.
            # Neither inference nor triangulation writes an existing match file.
            os.link(src, dst)
        imports[dst.name] = {'source_pair': list(pair), 'source_identity': identity,
                             'target_identity': pair_identity(run, rows, (i, j), context=target_context), 'sha256': digest}
        if len(imports) % 500 == 0:
            print(f'Imported and validated {len(imports)} dense pairs', flush=True)
    manifest = {'source_run': str(source), 'source_commit': old['source_commit'],
                'source_run_sha256': sha256(source / 'run.json'), 'pairs': imports,
                'imported_pairs': len(imports), 'depths_reused': 0,
                'policy': 'Exact ordered image pairs, image hashes, grids, matcher/runtime/backend; immutable hardlinks. Fresh depths for new cameras.'}
    write_json(run / 'cache_reuse.json', manifest)
    report['input_artifacts_sha256']['cache_reuse.json'] = sha256(run / 'cache_reuse.json')
    report['match_cache_reuse'] = {k: v for k, v in manifest.items() if k != 'pairs'}
    write_json(run / 'run.json', report)
    print(f'Imported {len(imports)} validated pairs; no source depth reused', flush=True)
    return report


def validate_pair_cache(path, identity, imported=None):
    with np.load(path) as data:
        saved = str(data['identity'])
    if imported:
        if (imported['target_identity'] != identity or saved != imported['source_identity'] or
                sha256(path) != imported['sha256']):
            raise ValueError('Imported dense pair cache changed: ' + str(path))
    elif saved != identity:
        raise ValueError('Incompatible dense pair cache: ' + str(path))


def import_component_matches(source, out):
    """Reuse a completed source cache in every eligible independent target mesh."""
    report = read(out / 'run.json')
    for component in report['components']:
        if component['camera_count'] < 5:
            continue
        crun = out / component['run']
        if not (crun / 'cache_reuse.json').exists():
            import_matches(source, crun)
        # Bind satellite manifests to the parent resume check, just like its own.
        report = read(out / 'run.json')
        name = str((crun / 'cache_reuse.json').relative_to(out))
        digest = sha256(crun / 'cache_reuse.json')
        previous = report['input_artifacts_sha256'].get(name)
        if previous is not None and previous != digest:
            raise ValueError('Component cache manifest changed: ' + name)
        report['input_artifacts_sha256'][name] = digest
        write_json(out / 'run.json', report)
    return report


def match_pairs(run, device, selected=None, model=None):
    from .imloc_matcher import load_matcher, match_pair
    rows, report = read(run / 'optimized_cameras.json')['cameras'], read(run / 'run.json')
    graph_data = read(run / 'dense_graph.json')
    pairs = graph_data['pairs']
    if selected is not None:
        neighbours = graph_data['neighbours']
        pairs = sorted({tuple(sorted((i,j))) for i in selected for j in neighbours[i]})
    started = time.monotonic()
    context = pair_context(report['config'])
    imported = read(run / 'cache_reuse.json')['pairs'] if (run / 'cache_reuse.json').exists() else {}
    todo = []
    for pair in pairs:
        path = pair_path(run, *pair)
        identity = pair_identity(run, rows, pair, context=context)
        if path.exists():
            validate_pair_cache(path, identity, imported.get(path.name))
        elif path.name in imported:
            raise ValueError('Imported dense pair cache is missing: ' + str(path))
        else:
            todo.append((pair, path, identity))
    cached = len(pairs) - len(todo)
    print(f'Matching {len(pairs)} pairs: {len(todo)} new, {cached} validated', flush=True)
    validated = time.monotonic()
    if todo and model is None:
        model = load_matcher(device)
    matching_started = time.monotonic()

    def store(number, path, identity, arrays, inference):
        before = time.monotonic()
        save_npz(path, **arrays, identity=identity, inference_seconds=inference)
        saved = time.monotonic()
        if number <= 3 or number % 10 == 0 or number == len(todo):
            mean = (saved - matching_started) / number
            print(f'Matched {cached+number}/{len(pairs)} pairs ({cached} cached); last inference {inference:.2f}s; '
                  f'mean with storage {mean:.2f}s; new matching ETA {(len(todo)-number)*mean/3600:.2f}h', flush=True)
        return saved - before

    # Only CPU arrays cross the thread boundary. Overlap one lossless write
    # with the next inference, then wait before handing off another pair.
    pending = None
    inference_seconds = storage_seconds = 0.
    side = report['config']['depth_max_side']
    with ThreadPoolExecutor(max_workers=1) as writer:
        for number, ((i, j), path, identity) in enumerate(todo, 1):
            before = time.monotonic()
            arrays = match_pair(model, run / rows[i]['image'], run / rows[j]['image'],
                                grid_shape(rows[i], side), grid_shape(rows[j], side))
            inference = time.monotonic() - before
            inference_seconds += inference
            if pending is not None:
                storage_seconds += pending.result()
            pending = writer.submit(store, number, path, identity, arrays, inference)
        if pending is not None:
            storage_seconds += pending.result()
    finished = time.monotonic()
    result = {'pairs': len(pairs), 'cached': cached, 'new_pairs': len(todo),
              'seconds': finished - started, 'device': device,
              'cache_validation_seconds': validated - started, 'model_load_seconds': matching_started - validated,
              'mean_new_pair_seconds': (finished - matching_started) / len(todo) if todo else None,
              'mean_inference_seconds': inference_seconds / len(todo) if todo else None,
              'mean_storage_seconds': storage_seconds / len(todo) if todo else None}
    if selected is None:
        write_json(run / 'matching.json', result)
    return model, result


def depth_inputs(run):
    return (read(run / 'optimized_cameras.json')['cameras'],
            read(run / 'dense_graph.json').get('neighbours'),
            read(run / 'run.json')['config']['depth_max_side'])


def depth_arguments(run, index, stride=1, *, inputs=None):
    rows, graph_neighbours, max_side = inputs or depth_inputs(run)
    row = rows[index]
    height, width = grid_shape(row, max_side)
    ys, xs = np.mgrid[:height:stride, :width:stride]
    pixels = np.column_stack([xs.ravel(), ys.ravel()])
    neighbours = graph_neighbours[index]
    matches, confidence, ks, exts = [], [], [], []
    for j in neighbours:
        with np.load(pair_path(run, index, j)) as data:
            field = data['forward' if index < j else 'backward'][::stride, ::stride]
        target_shape = grid_shape(rows[j], max_side)
        matches.append(normalized_to_pixels(field[..., :2], *target_shape).reshape(-1, 2))
        confidence.append(field[..., 2].reshape(-1))
        ks.append(resized_intrinsics(rows[j], *target_shape))
        exts.append(rows[j]['world_to_camera'])
    if not neighbours:
        return pixels, resized_intrinsics(row, height, width), np.asarray(row['world_to_camera']), np.empty((0,3,3)), np.empty((0,4,4)), np.empty((len(pixels),0,2)), np.empty((len(pixels),0))
    return pixels, resized_intrinsics(row, height, width), np.asarray(row['world_to_camera']), np.asarray(ks), np.asarray(exts), np.stack(matches, axis=1), np.stack(confidence, axis=1)


def estimate_depth(run, index, *, inputs=None):
    inputs = inputs or depth_inputs(run)
    rows, _, max_side = inputs
    row = rows[index]
    shape = grid_shape(row, max_side)
    started = time.monotonic()
    args = depth_arguments(run, index, inputs=inputs)
    depth, count, rms = triangulate_pixels(*args)
    with Image.open(run / row['image']) as source:
        image = cv2.resize(np.asarray(source.convert('RGB')), (shape[1], shape[0]), interpolation=cv2.INTER_AREA)
    save_npz(run / 'depth' / f'{index:06d}.npz', depth=depth.reshape(shape).astype(np.float32),
             confidence=(depth > 0).reshape(shape).astype(np.float32), inlier_count=count.reshape(shape),
             angular_rms_degrees=rms.reshape(shape), image=image, intrinsics=args[1],
             world_to_camera=args[2], native_index=row['index'])
    result = {'index': index, 'original': row['original'], 'valid_pixels': int((depth > 0).sum()),
              'total_pixels': len(depth), 'seconds': time.monotonic() - started,
              'median_inliers': float(np.median(count[depth > 0])) if (depth > 0).any() else None}
    write_json(run / 'depth' / f'{index:06d}.json', result)
    return result


def scale_check(run, index):
    args = list(depth_arguments(run, index, stride=8))
    first, support, _ = triangulate_pixels(*args)
    args[2] = args[2].copy()
    args[4] = args[4].copy()
    args[2][:3, 3] *= 2
    args[4][:, :3, 3] *= 2
    second, second_support, _ = triangulate_pixels(*args)
    np.testing.assert_array_equal(support, second_support)
    valid = first > 0
    if not valid.any():
        raise ValueError('No triangulated pixels available for the scale check')
    error = np.abs(second[valid] / (first[valid] * 2) - 1)
    result = {'passed': bool(error.max() < 1e-6), 'checked_pixels': int(valid.sum()), 'reference_index': index,
              'p99_relative_error': float(np.percentile(error, 99)), 'max_relative_error': float(error.max()),
              'check': '2x all camera translations -> 2x axial depth, identical source matches and support; no model conditioning'}
    if not result['passed']:
        raise ValueError('Triangulation scale equivariance failed')
    write_json(run / 'triangulation_check.json', result)
    return result


def depth_worker_count(requested, views):
    """Respect the job's CPU allocation even on a large shared host."""
    available = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else os.cpu_count() or 1
    for name in ('HOUSE2MESH_THREADS', 'SLURM_CPUS_PER_TASK'):
        if os.environ.get(name):
            available = min(available, int(os.environ[name]))
    if min(requested, available) < 1:
        raise ValueError('Depth worker and CPU counts must be positive')
    return min(requested, available, max(1, views))


def depth_views(run, indices, workers, *, inputs=None, resume=False):
    """Share immutable camera metadata. Each task owns just one depth checkpoint."""
    inputs = inputs or depth_inputs(run)

    def compute(i):
        saved = run / 'depth' / f'{i:06d}.json'
        if resume and saved.is_file() and saved.with_suffix('.npz').is_file():
            return read(saved)
        return estimate_depth(run, i, inputs=inputs)

    if workers == 1:
        yield from map(compute, indices)
        return
    # NumPy releases the GIL during the expensive geometry. Preserve camera
    # order for the summary, scale-check tie breaks, and fusion.
    pool = ThreadPoolExecutor(max_workers=workers)
    try:
        yield from pool.map(compute, indices)
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


def depth_stage(run, workers=4):
    inputs = depth_inputs(run)
    rows = inputs[0]
    workers = depth_worker_count(workers, len(rows))
    print(f'Triangulating {len(rows)} views with {workers} CPU worker(s)', flush=True)
    counts = []
    results = depth_views(run, range(len(rows)), workers, inputs=inputs, resume=True)
    for i, result in enumerate(results):
        counts.append(result)
        if i < 3 or i % 10 == 0 or i == len(rows) - 1:
            print(f"Depth {i+1}/{len(rows)}: {result['valid_pixels']}/{result['total_pixels']} valid pixels; {result['seconds']:.2f}s", flush=True)
    summary = {'views': counts, 'workers': workers, 'valid_pixels': sum(x['valid_pixels'] for x in counts),
               'views_with_depth': sum(x['valid_pixels'] > 0 for x in counts), 'device': 'cpu', 'dtype': 'float64'}
    if summary['valid_pixels']:
        reference = max(counts, key=lambda x: x['valid_pixels'])['index']
        scale_check(run, reference)
    else:
        check_empty_depth(run, summary)
        write_json(run / 'triangulation_check.json', {
            'passed': None, 'status': 'not_applicable', 'checked_pixels': 0,
            'reason': 'No valid triangulated depth; retained cameras remain sparse-only.'})
    write_json(run / 'triangulation.json', summary)


def check_empty_depth(run, summary):
    """Verify empty arrays, not just counters, before omitting a component mesh."""
    rows = read(run / 'optimized_cameras.json')['cameras']
    config = read(run / 'run.json')['config']
    if summary['valid_pixels'] != 0 or len(summary['views']) != len(rows):
        raise ValueError('Incomplete or nonempty depth cannot be treated as sparse-only')
    for i, (row, count) in enumerate(zip(rows, summary['views'])):
        if count['index'] != i or count['valid_pixels'] != 0:
            raise ValueError('Empty depth counters disagree')
        shape = grid_shape(row, config['depth_max_side'])
        with np.load(run / 'depth' / f'{i:06d}.npz') as data:
            if (data['depth'].shape != shape or data['confidence'].shape != shape or
                    not np.isfinite(data['depth']).all() or not np.isfinite(data['confidence']).all() or
                    np.any(data['depth'] != 0) or np.any(data['confidence'] != 0)):
                raise ValueError('Empty depth arrays disagree or contain invalid values')
            if not check_control_raster(data, row, shape):
                raise ValueError('Empty depth raster differs from its camera')


def run_command(command, log):
    with log.open('a') as output:
        with subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1) as process:
            for line in process.stdout:
                output.write(line)
                output.flush()
                print(line, end='', flush=True)
            if process.wait():
                raise RuntimeError(f'Stage failed ({process.returncode}): {command}')


def run(args):
    preparing = time.monotonic()
    out = args.out.resolve()
    prepared = None if args.resume else prepare(args)
    with (out / '.run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        report = read(out / 'run.json') if args.resume else prepared
        run_locked(args, out, report, preparing)


def run_locked(args, out, report, preparing):
    cache_source = str(args.reuse_matches_from.resolve()) if args.reuse_matches_from else None
    if (configuration(args) != report['config'] or str(args.camera_run.resolve()) != report['reused_from'] or
            args.device != report['device'] or cache_source != report.get('match_cache_source')):
        raise ValueError('Resume configuration differs')
    check_frozen(out, report, originals=True)
    if cache_source:
        report = import_component_matches(Path(cache_source), out)
    if not args.resume:
        report['stage_seconds']['prepare'] = round(time.monotonic() - preparing, 3)
        write_json(out / 'run.json', report)
    if args.prepare_only:
        return
    if report.get('source_sha256') and report['source_sha256'] != code_identity():
        raise ValueError('Execution source changed after launch')
    if not (out / 'preflight.json').exists():
        report.update(status='preflight', stage='preflight')
        write_json(out / 'run.json', report)
        started = time.monotonic()
        try:
            run_command([sys.executable, 'scripts/checks/check_imloc.py', '--run', str(out), '--device', args.device,
                         '--depth-workers', str(args.depth_workers)], out / 'preflight.log')
        except BaseException as exc:
            report.update(status='failed', error=str(exc))
            write_json(out / 'run.json', report)
            raise
        # Include interpreter startup, model loading and checks, even when
        # preflight pairs and depths are reused by the main pass.
        report['stage_seconds']['preflight'] = round(time.monotonic() - started, 3)
        report.update(status='prepared', stage='preflight_passed')
        report.pop('error', None)
        write_json(out / 'run.json', report)
    preflight = read(out / 'preflight.json')
    if not preflight['passed'] or preflight['source_sha256'] != code_identity():
        raise ValueError('A passing preflight of the current execution source is required')
    if args.preflight_only:
        return
    # Budget lossless float32 bidirectional flow caches conservatively before a long run.
    required = 5 * 1024**3
    for component in report['components']:
        crun = out / component['run']
        rows = read(crun / 'optimized_cameras.json')['cameras']
        if len(rows) >= 5:
            for i, j in read(crun / 'dense_graph.json')['pairs']:
                if not pair_path(crun, i, j).exists():
                    required += sum(np.prod(grid_shape(rows[k], args.depth_max_side)) * 3 * 4 for k in (i,j))
    if shutil.disk_usage(out).free < required:
        raise RuntimeError(f'Insufficient space for lossless match caches: need about {required/1024**3:.1f} GiB')
    report.update(source_sha256=code_identity(), source_commit=subprocess.check_output(['git','rev-parse','HEAD'], cwd=ROOT, text=True).strip(),
                  status='running', result_note='Full RoMa-Ω dense matching / fixed-camera triangulation in progress; comparison pending.')
    write_json(out / 'run.json', report)
    try:
        for component in report['components']:
            crun = out / component['run']
            if crun != out:
                local = read(crun / 'run.json')
                local.update(source_sha256=report['source_sha256'], source_commit=report['source_commit'])
                write_json(crun / 'run.json', local)
            if component['camera_count'] < 5:
                local = read(crun / 'run.json')
                local.update(status='sparse_only_insufficient_views', stage='completed',
                             result_note='Fewer than five cameras; retained sparse-only without a dense mesh.')
                write_json(crun / 'run.json', local)
                continue
            for stage in ('matching', 'depth', 'fusion', 'checks'):
                local = read(crun / 'run.json')
                if stage in local['completed_stages']:
                    continue
                if stage == 'fusion':
                    triangulation = read(crun / 'triangulation.json')
                    if triangulation['valid_pixels'] == 0:
                        check_empty_depth(crun, triangulation)
                        if crun == out:
                            raise ValueError('Main component has no triangulated depth; no mesh can be delivered')
                        reason = 'No valid triangulated depth; cameras and sparse geometry retained separately.'
                        local.update(status='sparse_only_no_valid_depth', stage='completed', result_note=reason)
                        local.pop('error', None)
                        write_json(crun / 'run.json', local)
                        component.update(status='sparse_only_no_valid_depth', reason=reason,
                                         contributing_views=0, triangles=0)
                        break
                local.update(status='running', stage=stage)
                write_json(crun / 'run.json', local)
                started = time.monotonic()
                print(datetime.now(timezone.utc).isoformat(), f"Group {component['id']}: starting {stage}", flush=True)
                if stage in ('matching', 'depth'):
                    command = [sys.executable, '-m', 'house2mesh.imloc', '--worker', stage, '--out', str(crun), '--device', args.device]
                    if stage == 'depth':
                        command.extend(['--depth-workers', str(args.depth_workers)])
                else:
                    command = ['sh', 'scripts/stages/fuse_vidmap.sh', '--run', str(crun), '--voxel', str(args.voxel)] if stage == 'fusion' else [
                        'sh', 'scripts/checks/check_keystone_mesh.sh', '--run', str(crun)]
                run_command(command, crun / f'{stage}.log')
                local = read(crun / 'run.json')
                local['completed_stages'].append(stage)
                local['stage_seconds'][stage] = round(time.monotonic() - started, 3)
                local['elapsed_seconds'] = sum(local['stage_seconds'].values())
                write_json(crun / 'run.json', local)
            local = read(crun / 'run.json')
            if local['status'] != 'sparse_only_no_valid_depth':
                verify_mesh(crun, local)
                component.update(status='completed', asset=str(Path(component['run']) / 'primary.glb'),
                                 colour_asset=str(Path(component['run']) / 'primary.glb'), cameras=str(Path(component['run']) / 'cameras.json'),
                                 triangles=local['fusion']['triangles'], sha256=local['fusion']['mesh_sha256'],
                                 contributing_views=local['fusion']['frames_with_depth'], upright=local['upright'])
                if crun != out:
                    local.update(status='completed', stage='completed')
                    write_json(crun / 'run.json', local)
            parent = read(out / 'run.json')
            parent['components'] = report['components']
            write_json(out / 'run.json', parent)
        report = read(out / 'run.json')
        verifying = time.monotonic()
        check_frozen(out, report, originals=True)
        if report['source_sha256'] != code_identity():
            raise ValueError('Execution source changed while the reconstruction was running')
        timings = report.setdefault('stage_seconds', {})
        timings.setdefault('verify_inputs', round(time.monotonic() - verifying, 3))
        report['elapsed_seconds'] = sum(report['stage_seconds'].values())
        report.update(status='completed', stage='completed', finished_utc=datetime.now(timezone.utc).isoformat(),
                      result_note='Full RoMa-Ω / fixed-camera ImLoc-style mesh completed; visual comparison pending. Small unsupported groups remain separate.')
        report.pop('error', None)
        write_json(out / 'run.json', report)
        print('Completed mesh:', out / 'primary.glb', flush=True)
    except BaseException as exc:
        report = read(out / 'run.json')
        report.update(status='failed', error=str(exc))
        write_json(out / 'run.json', report)
        raise


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--photos', type=Path, default=Path('photos'))
    cli.add_argument('--camera-run', type=Path)
    cli.add_argument('--reuse-matches-from', type=Path, help='Completed compatible dense run; import validated pair fields, never depths')
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--device', choices=('mps','cuda','cpu'), default='mps')
    cli.add_argument('--neighbours', type=int, default=12)
    cli.add_argument('--depth-max-side', type=int, default=504)
    cli.add_argument('--depth-workers', type=int, default=4, help='Maximum concurrent CPU depth views')
    cli.add_argument('--voxel', type=float, default=.04)
    cli.add_argument('--prepare-only', action='store_true')
    cli.add_argument('--preflight-only', action='store_true')
    cli.add_argument('--resume', action='store_true')
    cli.add_argument('--worker', choices=('matching','depth'), help=argparse.SUPPRESS)
    args = cli.parse_args()
    if args.depth_workers < 1:
        cli.error('--depth-workers must be positive')
    if args.worker:
        if args.worker == 'matching':
            match_pairs(args.out.resolve(), args.device)
        else:
            depth_stage(args.out.resolve(), args.depth_workers)
        return
    if not args.camera_run or args.neighbours < 4 or args.neighbours > 12 or args.depth_max_side < 14 or args.voxel <= 0:
        cli.error('Require --camera-run, 4–12 neighbours, depth size >=14 and positive voxel')
    run(args)


if __name__ == '__main__':
    main()
