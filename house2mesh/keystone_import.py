"""Import only attested GLUEMAP cameras; image-only caches remain independent."""
from copy import deepcopy
import json
import os
from pathlib import Path
import shutil

import numpy as np
from PIL import Image
import pycolmap

from .camera_export import check_camera_export, component_path
from .inputs import sha256, write_json


def read(path):
    return json.loads(path.read_text())


def check_gluemap_source(source, report):
    if (report['status'] not in ('completed', 'cameras_exported')
            or not report['method'].startswith('GLUEMAP ·')
            or not report['config'].get('chosen_model') in ('pi3', 'pi3x', 'vggt_omega')):
        raise ValueError('Require a completed native GLUEMAP camera export')
    native = read(source / 'native/native_result.json')
    if native.get('native_refinement') is not True or native.get('model') != 'gluemap_aba':
        raise ValueError('Require full native GLUEMAP refinement')
    return check_camera_export(source, report)


def prepare_images(source, out, cache=None):
    """Reuse encoded bytes only after recorded hashes and exact RGB equality checks."""
    source, out = source.resolve(), out.resolve()
    report = read(source / 'run.json')
    mapping = read(out / 'frame_map.json')
    previous = None
    if cache:
        cache = cache.resolve()
        previous = read(cache / 'run.json')
        for key in ('input_sequence_sha256', 'input_content_sha256'):
            if previous[key] != report[key]:
                raise ValueError('Matching originals differ from GLUEMAP')
        if read(cache / 'frame_map.json') != mapping:
            raise ValueError('Matching image order or raster dimensions differ')
    reencoded = []
    for row in mapping:
        name = row['image']
        src = source / component_path(name)
        if sha256(src) != report['input_artifacts_sha256'][name]:
            raise ValueError('GLUEMAP prepared image changed: ' + name)
        chosen = src
        if previous:
            chosen = cache / name
            if sha256(chosen) != previous['input_artifacts_sha256'][name]:
                raise ValueError('Matching prepared image changed: ' + name)
            if previous['input_artifacts_sha256'][name] != report['input_artifacts_sha256'][name]:
                with Image.open(src) as a, Image.open(chosen) as b:
                    if not np.array_equal(np.asarray(a.convert('RGB')), np.asarray(b.convert('RGB'))):
                        raise ValueError('Matching pixels differ from GLUEMAP: ' + name)
                reencoded.append(name)
        with Image.open(chosen) as image:
            if list(image.size) != row['working_size']:
                raise ValueError('Camera/image dimensions differ: ' + name)
        target = out / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.symlink_to(os.path.relpath(chosen, target.parent))
    return {'images_checked': len(mapping), 'identical_decoded_rgb': True,
            'different_encoding_same_pixels': reencoded,
            'matching_raster_source': str(cache) if cache else None,
            'pose_or_intrinsic_rescaling': False}


def camera_snapshot(components, mapping):
    """Keep each supported pose exactly; no points, tracks or relative alignment imported."""
    rows = {r['image'].removeprefix('inputs/'): r for r in mapping}
    indices = {name: i + 1 for i, name in enumerate(rows)}
    result, groups, seen = pycolmap.Reconstruction(), [], set()
    for group_id, native in components:
        names = []
        for image_id in sorted(native.reg_image_ids()):
            image = native.images[image_id]
            name, camera = image.name, native.cameras[image.camera_id]
            if name not in rows or name in seen or image.num_points3D == 0:
                raise ValueError('Invalid or duplicate supported GLUEMAP camera: ' + name)
            if camera.model_name not in ('SIMPLE_PINHOLE', 'PINHOLE'):
                raise ValueError('Distorted cameras require an explicit import policy')
            if [camera.width, camera.height] != rows[name]['working_size']:
                raise ValueError('GLUEMAP camera raster differs: ' + name)
            k, pose = camera.calibration_matrix(), image.cam_from_world().matrix()
            if not np.isfinite(k).all() or not np.isfinite(pose).all() or min(k[0, 0], k[1, 1]) <= 0:
                raise ValueError('Invalid imported camera')
            np.testing.assert_allclose(pose[:3, :3] @ pose[:3, :3].T, np.eye(3), atol=1e-8)
            np.testing.assert_allclose(np.linalg.det(pose[:3, :3]), 1., atol=1e-8)
            if camera.camera_id not in result.cameras:
                result.add_camera_with_trivial_rig(deepcopy(camera))
            else:
                prior = result.cameras[camera.camera_id]
                if (prior.model_name, prior.width, prior.height) != (camera.model_name, camera.width, camera.height):
                    raise ValueError('Conflicting GLUEMAP camera IDs')
                np.testing.assert_array_equal(prior.params, camera.params)
            copy = pycolmap.Image(name=name, image_id=indices[name], camera_id=camera.camera_id)
            result.add_image_with_trivial_frame(copy, deepcopy(image.cam_from_world()))
            np.testing.assert_array_equal(result.images[indices[name]].cam_from_world().matrix(), pose)
            seen.add(name)
            names.append(name)
        groups.append({'source_group': group_id, 'names': names, 'camera_count': len(names)})
    if len(seen) < 3:
        raise ValueError('Too few supported GLUEMAP cameras')
    return result, {'supported_cameras': len(seen), 'eligible_images': len(mapping),
                    'missing_initial_names': sorted(set(rows) - seen), 'source_components': groups,
                    'poses_and_intrinsics_unchanged': True, 'points_or_tracks_imported': False,
                    'component_alignment_applied': False,
                    'placement': 'Native initial guesses only; final connections require retained Keystone tracks'}


def import_gluemap_cameras(source, out):
    from .keystone_components import POLICY
    report = read(source / 'run.json')
    contract = check_gluemap_source(source, report)
    components = []
    for plan in read(source / 'component_plan.json'):
        relative = component_path(plan['run']) / 'models/native'
        model_files = [p for p in (source / relative).glob('*.bin')]
        if not model_files or any(str(p.relative_to(source)) not in contract['files_sha256'] for p in model_files):
            raise ValueError('Unsealed native component model')
        model = pycolmap.Reconstruction(source / relative)
        if model.num_reg_images() != plan['camera_count']:
            raise ValueError('Native component membership differs')
        components.append((plan['id'], model))
    model, audit = camera_snapshot(components, read(out / 'frame_map.json'))
    if model.num_reg_images() != contract['camera_count']:
        raise ValueError('Camera import lost supported poses')
    dest = out / 'initial/sparse'
    dest.mkdir(parents=True)
    model.write_binary(dest)
    check_camera_export(source, report)
    shutil.copyfile(source / 'camera_export_check.json', out / 'initial/camera_export_check.json')
    audit.update(source_run=str(source), source_commit=report.get('source_commit'),
                 source_camera_contract_sha256=sha256(source / 'camera_export_check.json'),
                 component_policy=POLICY,
                 placement='Independent native guesses; only one gauge seeds each native registration call')
    write_json(out / 'initial/gluemap-import.json', audit)
    return {k: v for k, v in audit.items() if k not in ('source_components', 'missing_initial_names')}
