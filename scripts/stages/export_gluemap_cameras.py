"""Export GLUEMAP's own refined cameras without DA3 or local pose edits."""
import argparse
from copy import deepcopy
import json
import os
from pathlib import Path

import numpy as np
import pycolmap

from scripts.stages.export_vidmap_cameras import export
from house2mesh.camera_export import seal_camera_export
from house2mesh.dense_geometry import camera_view_export
from house2mesh.inputs import write_json
from house2mesh.keystone_units import step_scale


def read(path):
    return json.loads(path.read_text())


def supported_components(model):
    supported = {i for i in model.reg_image_ids() if model.images[i].num_points3D > 0}
    parents = {i: i for i in supported}

    def root(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    for point in model.points3D.values():
        if not np.isfinite(point.xyz).all():
            raise ValueError('Nonfinite native sparse geometry')
        ids = [e.image_id for e in point.track.elements]
        for i in ids[1:]:
            parents[root(i)] = root(ids[0])
    groups = {}
    for i in supported:
        groups.setdefault(root(i), []).append(i)
    return sorted((sorted(ids) for ids in groups.values()), key=lambda ids: (-len(ids), ids[0]))


def component_copy(native, ids):
    keep = set(ids)
    model = deepcopy(native)
    for pid, point in list(model.points3D.items()):
        members = {e.image_id for e in point.track.elements}
        if not members <= keep:
            if members & keep:
                raise ValueError('Component separation would cut a native track')
            model.delete_point3D(pid)
    for i in set(model.reg_image_ids()) - keep:
        model.deregister_frame(model.images[i].frame_id)
    for i in keep:
        np.testing.assert_array_equal(model.images[i].cam_from_world().matrix(), native.images[i].cam_from_world().matrix())
    return model


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--run', type=Path, required=True)
    run = cli.parse_args().run.resolve()
    report = read(run / 'run.json')
    native_result = read(run / 'native/native_result.json')
    if not native_result['native_refinement'] or native_result['model'] != 'gluemap_aba':
        raise ValueError('Full native refinement is required')
    native = pycolmap.Reconstruction(run / 'native' / native_result['model'])
    groups = supported_components(native)
    if not groups or len(groups[0]) < 5:
        raise ValueError('No connected group with at least five supported cameras')
    supported = set().union(*map(set, groups))
    excluded = [{'image_id': i, 'name': native.images[i].name, 'reason': 'no surviving triangulated observations'}
                for i in native.reg_image_ids() if i not in supported]
    support = {'native_registered_cameras': native.num_reg_images(), 'supported_cameras': len(supported),
               'retained_track_components': groups, 'excluded_cameras': excluded,
               'supported_poses_unchanged': True, 'native_model_preserved': True,
               'export_rule': 'retained 3D observations; independent track components remain separate'}
    write_json(run / 'pose_support.json', support)
    write_json(run / 'refinement.json', native_result)
    mapping = read(run / 'frame_map.json')
    selected = [r['image'].removeprefix('inputs/') for r in mapping]
    reference = read(run / 'meshing_reference.json') if (run / 'meshing_reference.json').exists() else None
    plan, total_points = [], 0
    for index, ids in enumerate(groups):
        relative = '.' if index == 0 else f'components/{index}'
        root = run / relative
        root.mkdir(parents=True, exist_ok=True)
        model = component_copy(native, ids)
        total_points += model.num_points3D()
        names = {model.images[i].name for i in ids}
        if index:
            (root / 'inputs').symlink_to(os.path.relpath(run / 'inputs', root), target_is_directory=True)
            write_json(root / 'frame_map.json', [r for r in mapping if r['image'].removeprefix('inputs/') in names])
            write_json(root / 'run.json', {**report, 'parent_run': str(run), 'components': None, 'unique_inputs': len(ids)})
        native_dir, dense_dir = root / 'models/native', root / 'models/dense'
        native_dir.mkdir(parents=True, exist_ok=True)
        dense_dir.mkdir(parents=True, exist_ok=True)
        model.write_binary(native_dir)
        scale, audit = 1., {'estimator': 'native arbitrary units', 'density_comparable_to_reference': False}
        if reference:
            try:
                scale, audit = step_scale({model.images[i].name: model.images[i].projection_center() for i in ids}, reference)
            except ValueError:
                if index == 0:
                    raise
                audit['reason'] = 'Too few shared chronological steps in this independent group'
        aligned = deepcopy(model)
        aligned.transform(pycolmap.Sim3d(scale, pycolmap.Rotation3d(np.eye(3)), np.zeros(3)))
        for i in ids:
            image = model.images[i]
            for point in [p for p in image.points2D if p.has_point3D()][:3]:
                before = image.cam_from_world() * model.points3D[point.point3D_id].xyz
                after = aligned.images[i].cam_from_world() * aligned.points3D[point.point3D_id].xyz
                np.testing.assert_allclose(after, before * scale, atol=1e-8, rtol=1e-6)
        aligned.write_binary(dense_dir)
        write_json(root / 'dense_alignment.json', {'type': 'one global positive scale; native model preserved',
            'scale': scale, 'rotation': np.eye(3).tolist(), 'translation': [0.,0.,0.], 'units': audit,
            'camera_space_scaling_checked': True, 'local_pose_or_shape_correction': False})
        export(root, dense_dir, 'GLUEMAP in recorded arbitrary meshing', selected, minimum_cameras=1)
        rows = read(root / 'optimized_cameras.json')['cameras']
        local_report = read(root / 'run.json')
        views = camera_view_export(root, rows, local_report)
        write_json(root / 'cameras.json', views)
        write_json(root / 'upright.json', views['upright'])
        local_report.update(upright=views['upright'], registered_inputs=len(rows))
        write_json(root / 'run.json', local_report)
        plan.append({'id': index, 'run': relative, 'camera_count': len(ids), 'sparse_points': model.num_points3D(),
                     'name': 'Main connected reconstruction' if index == 0 else f'Unplaced group {index}',
                     'placement': 'independent; not joined to other components',
                     'model_exports': ['models/native', 'models/dense']})
    if total_points != native.num_points3D():
        raise ValueError('Camera export lost or duplicated sparse geometry')
    write_json(run / 'component_plan.json', plan)
    check = seal_camera_export(run)
    print(json.dumps({'camera_export_passed': check['passed'], 'groups': [len(g) for g in groups],
                      'unsupported_poses': len(excluded), 'sparse_points': total_points}, indent=2))


if __name__ == '__main__':
    main()
