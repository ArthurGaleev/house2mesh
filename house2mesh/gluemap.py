"""Native GLUEMAP reconstruction, followed by a checked camera-only Ω handoff."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

from .inputs import inventory, open_photo, sha256, unique_rows, write_json
from .prepare import preparing_run

from .assets import model_path

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_text())


def identity():
    files = [ROOT / 'house2mesh/assets.py', ROOT / 'house2mesh/prepare.py', ROOT / 'scripts/env_models.sh',
             *sorted((ROOT / 'runtime/gluemap').glob('*')),
             *sorted((ROOT / 'house2mesh').glob('gluemap*.py')),
             *(p for p in (ROOT / "scripts").rglob("*gluemap*") if p.suffix in (".py", ".sh")),
             ROOT / 'house2mesh/camera_export.py', ROOT / 'scripts/stages/export_vidmap_cameras.py',
             ROOT / 'house2mesh/keystone_units.py', ROOT / 'house2mesh/dense_geometry.py',
             ROOT / 'scripts/stage.sh', ROOT / 'pixi.lock']
    result = {str(p.relative_to(ROOT)): sha256(p) for p in files if p.is_file()}
    sources = read(ROOT / 'runtime/gluemap/sources.json')
    for name, row in sources.items():
        if not isinstance(row, dict) or 'revision' not in row:
            continue
        path = ROOT / 'vendor' / name
        revision = subprocess.check_output(['git', '-C', str(path), 'rev-parse', 'HEAD'], text=True).strip()
        if revision != row['revision']:
            raise ValueError('Source revision differs: ' + name)
        result['vendor/' + name] = {'revision': revision, 'diff_sha256': __import__('hashlib').sha256(
            subprocess.check_output(['git', '-C', str(path), 'diff', '--binary'])).hexdigest()}
    # Recursive submodules have their own patches and must be identified too.
    status = subprocess.check_output(['git', '-C', str(ROOT / 'vendor/gluemap'),
                                      'submodule', 'status', '--recursive'], text=True)
    for line in status.splitlines():
        if line[0] != ' ':
            raise ValueError('Unpinned or unavailable GLUEMAP submodule: ' + line)
        revision, name, *_ = line.split()
        result['vendor/gluemap/' + name] = {'revision': revision, 'diff_sha256': __import__('hashlib').sha256(
            subprocess.check_output(['git', '-C', str(ROOT / 'vendor/gluemap' / name), 'diff', '--binary'])).hexdigest()}
    return result


def prepare(args):
    with preparing_run(args.out, args.photos) as pending:
        return _prepare(args, pending)


def _prepare(args, out):
    photos, final = args.photos.resolve(), args.out.resolve()
    data = inventory(photos)
    rows = unique_rows(data)[args.start_image::args.image_stride]
    if args.limit_images:
        rows = rows[:args.limit_images]
    if len(rows) < 5:
        raise ValueError('At least five images are required for the Ω handoff')
    (out / 'inputs/cam0').mkdir(parents=True)
    write_json(out / 'photo_inventory.json', data)
    cached_images = {}
    # A dense result may contain only a subset of the native input cameras. The
    # prefix source supplies the remaining encoded images; independently decoded
    # originals below still have to agree pixel-for-pixel before any byte reuse.
    for cache_source in (args.reuse_matches_from, args.reuse_prefix_from):
        if cache_source is None:
            continue
        source = cache_source.resolve()
        old = read(source / 'run.json')
        for key in ('sequence_sha256', 'content_sha256'):
            if old['input_' + key] != data[key]:
                raise ValueError('Match-cache originals differ')
        cached_images.update({r['original']: (source / r['image'], old['input_artifacts_sha256'][r['image']])
                              for r in read(source / 'frame_map.json') if r['image'] in old['input_artifacts_sha256']})

    def convert(row):
        path = photos / row['name']
        if sha256(path) != row['sha256']:
            raise ValueError('Original changed: ' + row['name'])
        name = f"cam0/{row['order']:06d}.png"
        image = open_photo(path, args.working_max_side or max(row['original_size']))
        cached = cached_images.get(row['name'])
        if cached:
            from PIL import Image
            saved, digest = cached
            if sha256(saved) != digest:
                raise ValueError('Cached prepared image changed: ' + row['name'])
            with Image.open(saved) as prior:
                equal = np.array_equal(np.asarray(prior.convert('RGB')), np.asarray(image))
            if not equal:
                raise ValueError('Prepared image pixels differ; run without match-cache reuse: ' + row['name'])
            os.link(saved, out / 'inputs' / name)
        else:
            image.save(out / 'inputs' / name, format='PNG')
        return {'index': row['order'], 'original': row['name'], 'image': 'inputs/' + name,
                'working_size': list(image.size), 'image_scale': image.width / row['original_size'][0]}

    with ThreadPoolExecutor(max_workers=6) as pool:
        mapping = list(pool.map(convert, rows))
    write_json(out / 'frame_map.json', mapping)
    native = out / 'native'
    native.mkdir()
    config = {'images_path': str(final / 'inputs'), 'write_path': str(final / 'native'),
              'chosen_model': args.model, 'device': args.device, 'nodist': True, 'seed': 0,
              'h2m_stage_seed': True,
              'is_sequential': True, 'sample_frequency': 1, 'intrinsics_mode': 'SHARED',
              'camera_model': 'SIMPLE_PINHOLE', 'num_neighbors': 100, 'num_neighbors_sequential': 30,
              'num_track_per_img': 1024, 'batch_size': 2, 'retrieval_batch_size': 8, 'num_workers': 0,
              'force_load': True, 'coarse_only': False, 'skip_doppelgangers': False, 'use_dummy_tracks': False,
              'num_refinement_iterations': 2, 'track_mode': 'SPV',
              'path_feedforward': str(model_path('gluemap') / read(ROOT / 'runtime/gluemap/weights.json')[args.model]['destination']),
              'path_retrieval': str(model_path('gluemap/dino_salad.ckpt')),
              'path_tracker': str(model_path('gluemap/vggsfm_v2_tracker.pt')),
              'path_dg': str(model_path('gluemap/checkpoint-dg+visym.pth'))}
    write_json(out / 'native_config.json', config)
    report = {'method': f'GLUEMAP · Native {args.model.upper()}/DG++/SPV refinement', 'status': 'prepared', 'quality': 'unreviewed',
              'started_utc': datetime.now(timezone.utc).isoformat(), 'photos': str(photos),
              'input_sequence_sha256': data['sequence_sha256'], 'input_content_sha256': data['content_sha256'],
              'unique_inputs': len(rows), 'readable_photos': len(data['photos']), 'device': args.device,
              'selection': {'start': args.start_image, 'stride': args.image_stride, 'limit': args.limit_images,
                            'working_max_side': args.working_max_side},
              'implicit_mps_fallback': False, 'cpu_stages': ['float64 geometry', 'SIFT', 'Ceres global mapping and full refinement'],
              'config': config, 'completed_stages': [], 'stage_seconds': {},
              'prepared_image_policy': 'Reuse immutable PNG bytes only after original hash and exact decoded RGB equality checks; otherwise encode lossless originals',
              'dense_out': str(args.mesh_out.resolve()) if args.mesh_out else str(final.with_name(final.name + '-omega')),
              'reuse_matches_from': str(args.reuse_matches_from.resolve()) if args.reuse_matches_from else None,
              'reuse_prefix_from': str(args.reuse_prefix_from.resolve()) if args.reuse_prefix_from else None,
              'voxel': args.voxel, 'command': ['./scripts/stage.sh', 'gluemap', *sys.argv[1:]],
              'source_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
              'result_note': 'Native GLUEMAP experiment prepared; no quality result yet.'}
    if args.meshing_reference:
        source = args.meshing_reference.resolve()
        old = read(source / 'run.json')
        for key in ('input_sequence_sha256', 'input_content_sha256'):
            if old[key] != report[key]:
                raise ValueError('Meshing reference uses different originals')
        centres = {}
        source_rows = read(source / 'optimized_cameras.json')['cameras']
        by_original = {r['original']: r for r in mapping}
        for row in source_rows:
            if row['original'] in by_original:
                pose = np.asarray(row['world_to_camera'])
                centres[by_original[row['original']]['image'].removeprefix('inputs/')] = (-pose[:3,:3].T @ pose[:3,3]).tolist()
        write_json(out / 'meshing_reference.json', {'source_run': str(source),
            'source_cameras_sha256': sha256(source / 'optimized_cameras.json'),
            'order': [r['image'].removeprefix('inputs/') for r in mapping], 'centres': centres,
            'rule': 'median reference/native length ratio of shared consecutive manifest steps; one global export scale'})
        report['inherited_viewing_reference'] = old.get('upright', old.get('inherited_viewing_reference'))
        report['viewing_reference_run'] = str(source)
    report['execution_identity'] = identity()
    report['input_artifacts_sha256'] = {str(p.relative_to(out)): sha256(p) for p in
        [out/'photo_inventory.json', out/'frame_map.json', out/'native_config.json',
         *([out/'meshing_reference.json'] if args.meshing_reference else []),
         *(out/r['image'] for r in mapping)]}
    write_json(out / 'run.json', report)
    if args.reuse_prefix_from:
        from .gluemap_reuse import import_prefix
        imported = import_prefix(args.reuse_prefix_from, out)
        report['prefix_cache_reuse'] = {k: v for k, v in imported.items() if k != 'manifest'}
        for name in ('prefix_reuse.json', 'native/salad_descriptors.pt', 'native/twoview_result.pth'):
            report['input_artifacts_sha256'][name] = sha256(out / name)
        write_json(out / 'run.json', report)
    return report


def command(cmd, log):
    with log.open('a') as stream:
        with subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1) as process:
            for line in process.stdout:
                stream.write(line)
                stream.flush()
                print(line, end='', flush=True)
            if process.wait():
                raise RuntimeError(f'Stage failed ({process.returncode}): {cmd}')


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--photos', type=Path, required=True)
    cli.add_argument('--out', type=Path, required=True)
    cli.add_argument('--device', choices=['mps', 'cuda', 'cpu'], required=True)
    cli.add_argument('--model', choices=['pi3', 'pi3x', 'vggt_omega'], default='pi3')
    cli.add_argument('--mesh-out', type=Path)
    cli.add_argument('--meshing-reference', type=Path)
    cli.add_argument('--reuse-matches-from', type=Path)
    cli.add_argument('--reuse-prefix-from', type=Path, help='Checked SALAD/DG++ cache from the same ordered inputs; geometry runs fresh')
    cli.add_argument('--voxel', type=float, default=.04)
    cli.add_argument('--limit-images', type=int)
    cli.add_argument('--start-image', type=int, default=0)
    cli.add_argument('--image-stride', type=int, default=1)
    cli.add_argument('--working-max-side', type=int, help='Optional aspect-preserving working raster cap')
    cli.add_argument('--prepare-only', action='store_true')
    cli.add_argument('--camera-only', action='store_true')
    cli.add_argument('--resume', action='store_true')
    args = cli.parse_args()
    if args.voxel <= 0 or args.start_image < 0 or args.image_stride < 1 or (args.working_max_side is not None and args.working_max_side < 28):
        cli.error('Require positive voxel/stride and nonnegative starting index')
    out = args.out.resolve()
    report = read(out / 'run.json') if args.resume else prepare(args)
    lock = (out / '.run.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if args.device != report['device'] or str(args.photos.resolve()) != report['photos']:
        raise ValueError('Resume backend or original path differs')
    if args.model != report['config']['chosen_model']:
        raise ValueError('Resume model differs; use a new output for a different backbone')
    selection = {'start': args.start_image, 'stride': args.image_stride, 'limit': args.limit_images,
                 'working_max_side': args.working_max_side}
    if selection != report['selection'] or args.voxel != report['voxel']:
        raise ValueError('Resume selection or voxel differs')
    if (str(args.reuse_matches_from.resolve()) if args.reuse_matches_from else None) != report['reuse_matches_from']:
        raise ValueError('Resume match-cache source differs')
    if (str(args.reuse_prefix_from.resolve()) if args.reuse_prefix_from else None) != report.get('reuse_prefix_from'):
        raise ValueError('Resume prefix-cache source differs')
    if report.get('reuse_prefix_from') and 'prefix_reuse.json' not in report['input_artifacts_sha256']:
        raise ValueError('Prefix import did not complete; prepare a new output')
    if identity() != report['execution_identity']:
        raise ValueError('Execution source changed; do not mix native caches across source changes')
    for name, digest in report['input_artifacts_sha256'].items():
        if sha256(out / name) != digest:
            raise ValueError('Prepared input changed: ' + name)
    current = inventory(args.photos)
    if any(current[k] != report['input_' + k] for k in ('sequence_sha256', 'content_sha256')):
        raise ValueError('Original photos changed')
    if args.prepare_only:
        return
    subprocess.run([sys.executable, 'scripts/download_gluemap.py', '--verify-only', '--model', args.model], cwd=ROOT, check=True)
    try:
        for stage, cmd in [('native', [sys.executable, 'scripts/stages/run_gluemap.py', '--config', str(out/'native_config.json')]),
                           ('cameras', [sys.executable, 'scripts/stages/export_gluemap_cameras.py', '--run', str(out)])]:
            if stage in report['completed_stages']:
                continue
            report.update(status='running', stage=stage)
            write_json(out / 'run.json', report)
            started = time.monotonic()
            command(cmd, out / (stage + '.log'))
            report = read(out / 'run.json')
            if identity() != report['execution_identity']:
                raise ValueError('Execution source changed during the native run')
            report['completed_stages'].append(stage)
            report['stage_seconds'][stage] = time.monotonic() - started
            write_json(out / 'run.json', report)
        if not args.camera_only:
            dense = Path(report['dense_out'])
            cmd = ['./scripts/stage.sh', 'imloc', '--photos', report['photos'], '--camera-run', str(out),
                   '--out', str(dense), '--device', report['device'], '--voxel', str(report['voxel'])]
            if report['reuse_matches_from']:
                cmd += ['--reuse-matches-from', report['reuse_matches_from']]
            if (dense / 'run.json').is_file():
                cmd += ['--resume']
            command(cmd, out / 'omega.log')
            report['dense_status'] = read(dense / 'run.json')['status']
            if report['dense_status'] != 'completed':
                raise RuntimeError('Dense reconstruction did not complete')
        report.update(status='cameras_exported' if args.camera_only else 'completed',
                      stage='cameras' if args.camera_only else 'completed',
                      finished_utc=datetime.now(timezone.utc).isoformat())
        report.pop('error', None)
        write_json(out / 'run.json', report)
    except BaseException as exc:
        report.update(status='failed', error=str(exc))
        write_json(out / 'run.json', report)
        raise


if __name__ == '__main__':
    main()
