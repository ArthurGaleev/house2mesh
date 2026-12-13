"""Checked camera/sparse/raster handoff without learned depth or a mesh."""
from pathlib import Path
import json

import numpy as np

from .imloc_geometry import resized_intrinsics
from .inputs import sha256, write_json

SCHEMA = 'house2mesh-camera-export-v1'


def read(path):
    return json.loads(path.read_text())


def component_path(value):
    path = Path(value)
    if path.is_absolute() or '..' in path.parts:
        raise ValueError('Unsafe camera-export component path')
    return path


def seal_camera_export(run, max_side=504, *, evidence=('pose_support.json', 'refinement.json')):
    """Seal the output of native camera export; never opens depth files or meshes."""
    report = read(run / 'run.json')
    plans = read(run / 'component_plan.json')
    files = {}
    count = 0
    for plan in plans:
        relative = component_path(plan['run'])
        root = run / relative
        rows = read(root / 'optimized_cameras.json')['cameras']
        samples = read(root / 'sparse_depth_samples.json')
        names = {row['name'] for row in rows}
        if len(names) != len(rows) or len(rows) != plan['camera_count'] or set(samples) != names:
            raise ValueError('Camera export membership differs')
        rasters = []
        for row in rows:
            image = component_path(row['image'])
            if not (root / image).is_file() or min(row['width'], row['height']) <= 0:
                raise ValueError('Missing camera export image or invalid dimensions')
            k, pose = np.asarray(row['intrinsics_colmap']), np.asarray(row['world_to_camera'])
            if k.shape != (3, 3) or pose.shape != (4, 4) or not np.isfinite(k).all() or not np.isfinite(pose).all():
                raise ValueError('Invalid camera export matrices')
            if min(k[0, 0], k[1, 1]) <= 0 or not set(row['neighbours']) <= names:
                raise ValueError('Invalid focal length or cross-component neighbour')
            np.testing.assert_allclose(pose[3], [0, 0, 0, 1], atol=1e-12)
            np.testing.assert_allclose(pose[:3, :3] @ pose[:3, :3].T, np.eye(3), atol=1e-8)
            np.testing.assert_allclose(np.linalg.det(pose[:3, :3]), 1., atol=1e-8)
            sparse = np.asarray(samples[row['name']], dtype=float).reshape(-1, 3)
            if not np.isfinite(sparse).all() or (sparse[:, 2] <= 0).any():
                raise ValueError('Invalid positive sparse depth samples')
            factor = max_side / max(row['width'], row['height'])
            shape = tuple(max(14, round(v * factor / 14) * 14) for v in (row['height'], row['width']))
            rasters.append({'name': row['name'], 'depth_shape': list(shape),
                            'intrinsics': resized_intrinsics(row, *shape).tolist(),
                            'world_to_camera': row['world_to_camera']})
        write_json(root / 'camera_rasters.json', {'pixel_convention': 'integer-centred Omega sampling',
                   'max_side': max_side, 'views': rasters, 'depth_values_generated': False})
        for name in ('optimized_cameras.json', 'sparse_depth_samples.json', 'camera_rasters.json',
                     'dense_alignment.json', 'cameras.json', 'upright.json'):
            files[str(relative / name)] = sha256(root / name)
        for model in plan.get('model_exports', ['keystone/sparse', 'keystone/dense-sparse']):
            for path in sorted((root / component_path(model)).glob('*.bin')):
                files[str(path.relative_to(run))] = sha256(path)
        count += len(rows)
    for name in ('frame_map.json', 'photo_inventory.json', 'component_plan.json', *evidence):
        files[name] = sha256(run / name)
    contract = {'schema': SCHEMA, 'passed': True, 'camera_count': count,
                'input_sequence_sha256': report['input_sequence_sha256'],
                'input_content_sha256': report['input_content_sha256'],
                'files_sha256': files, 'dense_depth_required': False, 'mesh_required': False}
    write_json(run / 'camera_export_check.json', contract)
    report.update(status='cameras_exported', stage='cameras',
                  camera_export={'schema': SCHEMA, 'sha256': sha256(run / 'camera_export_check.json')},
                  result_note='Checked native cameras, sparse samples and declared rasters; no dense inference or mesh.')
    write_json(run / 'run.json', report)
    return contract


def check_camera_export(run, report):
    path = run / 'camera_export_check.json'
    if report['camera_export'].get('schema') != SCHEMA or sha256(path) != report['camera_export'].get('sha256'):
        raise ValueError('Camera-only export contract changed')
    contract = read(path)
    if contract.get('schema') != SCHEMA or contract.get('passed') is not True:
        raise ValueError('Camera-only export is not checked')
    for key in ('input_sequence_sha256', 'input_content_sha256'):
        if contract[key] != report[key]:
            raise ValueError('Camera-only input identity changed')
    for name, digest in contract['files_sha256'].items():
        path = run / component_path(name)
        if sha256(path) != digest:
            raise ValueError('Camera-only export changed: ' + name)
    return contract
