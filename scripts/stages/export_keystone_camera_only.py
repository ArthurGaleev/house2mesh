"""Export saved native Keystone cameras without rerunning refinement or DA3."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import subprocess
import sys

from house2mesh.camera_export import seal_camera_export
from house2mesh.dense_geometry import camera_view_export
from house2mesh.inputs import sha256, write_json

ROOT = Path(__file__).resolve().parents[2]


def export_viewing_frames(out, source):
    old = json.loads((source / 'run.json').read_text())
    for plan in json.loads((out / 'component_plan.json').read_text()):
        root = out / plan['run']
        report = json.loads((root / 'run.json').read_text())
        rows = json.loads((root / 'optimized_cameras.json').read_text())['cameras']
        names = {row['original'] for row in rows}
        reference, upright = None, None
        candidates = [source / plan['run'], source]
        if old.get('reused_from'):
            candidates.append(Path(old['reused_from']))
        for candidate in candidates:
            if not (candidate / 'cameras.json').exists():
                continue
            previous = json.loads((candidate / 'cameras.json').read_text())
            if names & {row['name'] for row in previous['cameras']}:
                reference, upright = candidate, previous.get('upright')
                break
        report.update(viewing_reference_run=str(reference) if reference else None,
                      inherited_viewing_reference=upright)
        view = camera_view_export(root, rows, report)
        write_json(root / 'cameras.json', view)
        write_json(root / 'upright.json', {**view['upright'], 'glb_from_world': view['glb_from_world']})
        report['upright'] = view['upright']
        write_json(root / 'run.json', report)


def export(source, out):
    source, out = source.resolve(), out.resolve()
    old = json.loads((source / 'run.json').read_text())
    refinement = json.loads((source / 'refinement.json').read_text())
    if old['status'] not in ('completed', 'refinement_completed') or not refinement.get('refined'):
        raise ValueError('Require a completed native sparse refinement')
    if out.exists() or out.is_relative_to(source):
        raise ValueError('Choose a fresh output outside the source run')
    out.mkdir(parents=True)
    copied = {}
    for name in ('photo_inventory.json', 'frame_map.json', 'initialization_check.json', 'refinement.json',
                 'meshing_reference.json', 'component_registration.json'):
        if (source / name).exists():
            shutil.copyfile(source / name, out / name)
            copied[name] = sha256(out / name)
    for name in ('keystone/sparse', 'initial/sparse', 'initial/dense-reference'):
        src = source / name
        if src.exists():
            shutil.copytree(src, out / name)
            for p in (out / name).glob('*.bin'):
                copied[str(p.relative_to(out))] = sha256(p)
    (out / 'inputs').symlink_to((source / 'inputs').resolve(), target_is_directory=True)
    report = {k: old[k] for k in ('method', 'config', 'sources', 'unique_inputs', 'readable_photos',
              'input_sequence_sha256', 'input_content_sha256', 'reused_from', 'device')}
    report.update(status='prepared', stage='cameras', quality='unreviewed',
                  camera_export_only=True,
                  started_utc=datetime.now(timezone.utc).isoformat(),
                  inherited_viewing_reference=old.get('upright', old.get('inherited_viewing_reference')),
                  camera_source={'run': str(source), 'run_sha256': sha256(source / 'run.json'), 'files_sha256': copied},
                  source_commit=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
                  source_sha256={name: sha256(ROOT / name) for name in (
                      'scripts/stages/export_keystone_camera_only.py', 'scripts/stages/run_keystone.py',
                      'scripts/stages/export_vidmap_cameras.py', 'house2mesh/camera_export.py', 'house2mesh/dense_geometry.py')},
                  command=[sys.executable, *sys.argv], completed_stages=[],
                  requested_scope='export saved native cameras only; no refinement or depth inference')
    if old.get('initialization') is not None:
        report['initialization'] = old['initialization']
    write_json(out / 'run.json', report)
    command = [sys.executable, str(ROOT / 'scripts/stages/run_keystone.py'), '--run', str(out), '--stage', 'cameras']
    try:
        with (out / 'camera_export.log').open('w') as log:
            subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, check=True)
        for name, digest in copied.items():
            if sha256(source / name) != digest or sha256(out / name) != digest:
                raise ValueError('Sparse source changed during export: ' + name)
        report = json.loads((out / 'run.json').read_text())
        report.update(completed_stages=['cameras'], finished_utc=datetime.now(timezone.utc).isoformat(),
                      stage_commands={'cameras': command})
        write_json(out / 'run.json', report)
        export_viewing_frames(out, source)
        contract = seal_camera_export(out)
        print(json.dumps({'out': str(out), 'camera_count': contract['camera_count'], 'mesh_required': False}))
    except BaseException as exc:
        report = json.loads((out / 'run.json').read_text())
        report.update(status='failed', error=str(exc))
        write_json(out / 'run.json', report)
        raise


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--source-run', type=Path, required=True)
    cli.add_argument('--out', type=Path, required=True)
    args = cli.parse_args()
    export(args.source_run, args.out)
