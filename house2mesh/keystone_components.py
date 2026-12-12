"""Native Keystone registration from one independent initial gauge at a time.

Raw matches are never changed. Start with the largest supported initializer
component; other cameras have no pose until native 2D-3D registration succeeds.
Remaining initializer components seed independent runs over still-unplaced images.
Their results share no cameras/tracks or claimed relative placement.
"""
from copy import deepcopy
import json
import logging
from pathlib import Path

import h5py
import numpy as np
import pycolmap

from keystone.io import write_cameras
from house2mesh.inputs import sha256, write_json

LOG = logging.getLogger(__name__)
POLICY = 'largest_seed_then_native_registration'


def write_branch_inputs(path, predictions, matches, indices, seed_names, pair_filter=None):
    """Keep exact keypoints/pair arrays with remapped indices; seed one gauge only."""
    indices = list(indices)
    if indices != sorted(set(indices)):
        raise ValueError('Branch order must preserve distinct original image indices')
    if 'input_intrinsics' in predictions:
        raise ValueError('This component policy currently requires estimated intrinsics')
    all_names = list(matches['image_names'].asstr()[:])
    names = [all_names[i] for i in indices]
    pred_rows = {n: i for i, n in enumerate(predictions['image_names'].asstr()[:])}
    order = [pred_rows[n] for n in names]
    poses = np.asarray(predictions['cam_poses'])[order].copy()
    intrinsics = np.asarray(predictions['intrinsics'])[order].copy()
    seeded = np.array([n in seed_names for n in names])
    if not seeded.any() or not np.isfinite(poses[seeded]).all():
        raise ValueError('A branch needs finite poses from exactly one seed component')
    poses[~seeded] = np.nan
    intrinsics[~seeded] = np.nan
    sizes = np.asarray(matches['original_image_sizes'])[indices]
    local = {old: new for new, old in enumerate(indices)}
    with h5py.File(path, 'w') as file:
        cameras = file.create_group('cameras')
        cameras.create_dataset('image_names', data=names, dtype=h5py.string_dtype())
        write_cameras(cameras, poses, intrinsics, sizes,
                      transforms=np.asarray(predictions['image_transforms'])[order], source='colmap')
        subset = file.create_group('matches')
        subset.create_dataset('image_names', data=names, dtype=h5py.string_dtype())
        subset.create_dataset('original_image_sizes', data=sizes)
        features = subset.create_group('features')
        pairs = subset.create_group('matches')
        # Read-only external links preserve the exact completed matching arrays.
        source = str(Path(matches.file.filename).resolve())
        for old, new in local.items():
            features[str(new)] = h5py.ExternalLink(source, f'{matches.name}/features/{old}')
        count, excluded = 0, 0
        for pair in matches['matches'].values():
            i, j = map(int, pair.attrs['image_indices'])
            if i not in local or j not in local:
                continue
            if pair_filter is not None and not pair_filter(all_names[i], all_names[j]):
                excluded += 1
                continue
            a, b = local[i], local[j]
            if a >= b:
                raise ValueError('Branch order must preserve the original pair directions')
            group = pairs.create_group(f'{a}_{b}')
            group.attrs['image_indices'] = [a, b]
            group.attrs['complete'] = True
            group['matches'] = h5py.ExternalLink(source, pair.name + '/matches')
            count += 1
        subset.attrs['complete'] = True
    return {'eligible_names': names, 'seed_names': sorted(seed_names),
            'source_image_indices': indices, 'raw_pairs': count,
            'pairs_excluded_by_join_filter': excluded,
            'keypoints_and_pair_arrays': 'unchanged read-only external links',
            'initial_poses_from_other_gauges': 0}


def append_independent_model(result, model, global_ids):
    """Append a disjoint gauge without sharing camera IDs or transforming geometry."""
    registered = sorted(model.reg_image_ids())
    if any(global_ids[model.images[i].name] in result.images for i in registered):
        raise ValueError('Independent branches cannot duplicate an image')
    cameras, image_ids = {}, {}
    next_camera = max(result.cameras, default=0) + 1
    for i in registered:
        original = model.images[i]
        old_camera = original.camera_id
        if old_camera not in cameras:
            camera = deepcopy(model.cameras[old_camera])
            camera.camera_id = next_camera
            result.add_camera_with_trivial_rig(camera)
            cameras[old_camera] = next_camera
            next_camera += 1
        image_id = global_ids[original.name]
        image_ids[i] = image_id
        points = np.asarray([p.xy for p in original.points2D]).reshape(-1, 2)
        image = pycolmap.Image(name=original.name, image_id=image_id,
                              camera_id=cameras[old_camera], keypoints=points)
        result.add_image_with_trivial_frame(image, deepcopy(original.cam_from_world()))
    for point in model.points3D.values():
        if any(e.image_id not in image_ids for e in point.track.elements):
            raise ValueError('Retained point references an unsupported branch image')
        track = pycolmap.Track([pycolmap.TrackElement(image_ids[e.image_id], e.point2D_idx)
                               for e in point.track.elements])
        result.add_point3D(point.xyz.copy(), track, point.color.copy())
    return sorted(image_ids.values())


def refine_components(run, predictions, matches, config, rounds, coordinates, refine, support):
    audit = json.loads((run / 'initial/gluemap-import.json').read_text())
    if audit.get('component_policy') != POLICY:
        raise ValueError('Independent GLUEMAP gauges require explicit native-registration handling')
    names = list(matches['image_names'].asstr()[:])
    from house2mesh.keystone_join_filter import load_join_filter
    pair_filter, filter_hash = load_join_filter(run, audit, names)
    global_ids = {name: i + 1 for i, name in enumerate(names)}
    source_groups = sorted(audit['source_components'], key=lambda g: (-g['camera_count'], g['source_group']))
    consumed, branches, verified_components = set(), [], []
    result = pycolmap.Reconstruction()
    for number, source in enumerate(source_groups):
        seed = set(source['names']) - consumed
        if not seed:
            branches.append({'seed_component': source['source_group'], 'status': 'already_registered'})
            continue
        indices = [i for i, name in enumerate(names) if name not in consumed]
        folder = run / 'keystone/branches' / str(source['source_group'])
        folder.mkdir(parents=True, exist_ok=True)
        recipe = {'policy': POLICY, 'seed_component': source['source_group'],
                  'eligible_names': [names[i] for i in indices], 'seed_names': sorted(seed),
                  'rounds': rounds, 'coordinates': coordinates}
        if filter_hash is not None:
            recipe['join_filter_sha256'] = filter_hash
        saved = folder / 'result.json'
        if saved.exists():
            record = json.loads(saved.read_text())
            if record['recipe'] != recipe:
                raise ValueError('Completed branch recipe changed')
            for name, digest in record.get('model_sha256', {}).items():
                if sha256(folder / 'sparse' / name) != digest:
                    raise ValueError('Completed branch model changed')
            model = pycolmap.Reconstruction(folder / 'sparse') if record['status'] == 'refined' else None
            LOG.info('Reusing completed seed component %d: %s', source['source_group'], record['status'])
        else:
            input_audit = write_branch_inputs(folder / 'inputs.h5', predictions, matches, indices, seed, pair_filter)
            write_json(folder / 'input-audit.json', input_audit)
            LOG.info('Seed component %d: %d initial cameras; %d eligible; %d exact cached pairs',
                     source['source_group'], len(seed), len(indices), input_audit['raw_pairs'])
            if pair_filter is not None:
                LOG.info('DG++ join filter excluded %d cross-component/unsupported-image pairs',
                         input_audit['pairs_excluded_by_join_filter'])
            with h5py.File(folder / 'inputs.h5') as data:
                native, refinement = refine(data['cameras'], data['matches'], config, rounds, coordinates)
            raw = folder / 'raw'
            raw.mkdir(exist_ok=True)
            native.write_binary(raw)
            if refinement['refined'] and native.num_points3D():
                model, supported = support(native, refinement, minimum_cameras=2)
                dest = folder / 'sparse'
                dest.mkdir(exist_ok=True)
                model.write_binary(dest)
                record = {'recipe': recipe, 'status': 'refined', 'refinement': refinement,
                          'support': supported, 'model_sha256': {p.name: sha256(p) for p in dest.glob('*.bin')}}
            else:
                model = None
                record = {'recipe': recipe, 'status': 'no_supported_refinement', 'refinement': refinement}
            write_json(saved, record)
        if model is None:
            if number == 0:
                raise RuntimeError('The main initializer component did not retain a refined model')
            branches.append(record)
            continue
        ids = append_independent_model(result, model, global_ids)
        placed = {model.images[i].name for i in model.reg_image_ids()}
        consumed.update(placed)
        verified_components.append(ids)
        branches.append({**record, 'supported_names': sorted(placed),
                         'registered_without_seed_pose': sorted(placed - seed),
                         'global_image_ids': ids})
        LOG.info('Seed component %d retained %d cameras, %d registered by native PnP; %d still unplaced',
                 source['source_group'], len(placed), len(placed - seed), len(names) - len(consumed))
        write_json(run / 'component_registration.json', {'policy': POLICY, 'branches': branches,
                   'placed': len(consumed), 'unplaced_names': sorted(set(names) - consumed),
                   'relative_branch_alignment': 'unknown; separate outputs', 'complete': False})
    result.update_point_3d_errors()
    successful = [b['refinement'] for b in branches if b.get('status') == 'refined']
    report = {'refined': bool(result.num_points3D()), 'component_image_ids': verified_components,
              'component_policy': POLICY, 'outer_rounds': rounds, 'refinement_coordinates': coordinates,
              'unregistered_names': sorted(set(names) - consumed),
              'native_settings': successful[0]['native_settings'] if successful else {},
              'num_pairs': len(matches['matches']),
              'num_verified_pairs': sum(b['num_verified_pairs'] for b in successful),
              'verified_pair_count_scope': 'Sum across independent branch calls; repeated pairs counted',
              'num_points': result.num_points3D(), 'num_observations': result.compute_num_observations(),
              'mean_reprojection_error': result.compute_mean_reprojection_error(),
              'branches': [{'seed_component': b.get('recipe', {}).get('seed_component', b.get('seed_component')),
                            'status': b['status'], 'supported': len(b.get('supported_names', [])),
                            'registered': len(b.get('registered_without_seed_pose', []))} for b in branches]}
    write_json(run / 'component_registration.json', {'policy': POLICY, 'branches': branches,
               'placed': len(consumed), 'unplaced_names': sorted(set(names) - consumed),
               'relative_branch_alignment': 'unknown; separate outputs', 'complete': True})
    return result, report
