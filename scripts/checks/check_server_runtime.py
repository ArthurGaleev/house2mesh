"""Exercise one isolated runtime. This preflight does not replace photo inference."""
import argparse
import importlib
import json
import os
from pathlib import Path
import platform
import shutil
import sys
import tomllib

ROOT = Path(__file__).resolve().parents[2]


def check_cuda(runtime):
    import torch
    selected = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if not selected or ',' in selected or selected == '-1':
        raise ValueError('Select exactly one allocated GPU with CUDA_VISIBLE_DEVICES; its UUID is preferred')
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError('Expected one visible CUDA GPU; CPU fallback is not accepted')
    packages = tomllib.loads((ROOT / 'runtime' / runtime / 'uv.lock').read_text())['package']
    expected = next(p['version'] for p in packages if p['name'] == 'torch')
    if torch.__version__.split('+')[0] != expected:
        raise RuntimeError('Installed Torch differs from the frozen runtime lock')
    # Real kernel execution catches drivers/wheels that import but cannot run.
    torch.backends.cuda.matmul.allow_tf32 = False
    x = torch.arange(4096, dtype=torch.float32, device='cuda').reshape(64, 64) / 4096
    y = (x @ x.T).cpu()
    torch.testing.assert_close(y, x.cpu() @ x.cpu().T, rtol=1e-5, atol=1e-5)
    torch.cuda.synchronize()
    props = torch.cuda.get_device_properties(0)
    free, total = torch.cuda.mem_get_info()
    return {'torch': str(torch.__version__), 'torch_cuda': torch.version.cuda,
            'selected_gpu': selected, 'name': props.name, 'capability': list(torch.cuda.get_device_capability()),
            'free_vram_bytes': free, 'total_vram_bytes': total, 'fp32_kernel_passed': True}


def check_geometry(out):
    import numpy as np
    import pycolmap
    model = pycolmap.Reconstruction()
    model.add_camera_with_trivial_rig(pycolmap.Camera(camera_id=1, model='PINHOLE',
        width=100, height=80, params=[90., 90., 50., 40.]))
    points = np.random.default_rng(7).uniform([-.7, -.5, 3.], [.7, .5, 5.], (30, 3))
    for i in range(1, 4):
        translation = np.array([.15 * i, 0., 0.])
        projected = points + translation
        pixels = projected[:, :2] / projected[:, 2:] * 90 + [50, 40]
        image = pycolmap.Image(name=f'{i}.png', image_id=i, camera_id=1, keypoints=pixels)
        model.add_image_with_trivial_frame(image, pycolmap.Rigid3d(pycolmap.Rotation3d(), translation))
    for j, point in enumerate(points):
        model.add_point3D(point + [.01, -.01, .02],
            pycolmap.Track([pycolmap.TrackElement(i, j) for i in range(1, 4)]))
    options = pycolmap.BundleAdjustmentOptions()
    options.refine_focal_length = False
    options.refine_principal_point = False
    options.refine_extra_params = False
    options.print_summary = False
    options.ceres.use_gpu = False
    pycolmap.bundle_adjustment(model, options)
    # Recompute residuals instead of relying on stale stored point errors.
    errors = []
    for image in model.images.values():
        for obs in image.points2D:
            xyz = model.points3D[obs.point3D_id].xyz
            predicted = model.cameras[image.camera_id].img_from_cam(image.cam_from_world() * xyz)
            errors.append(np.linalg.norm(predicted - obs.xy))
    if not np.isfinite(errors).all() or max(errors) > .01:
        raise RuntimeError('Native CPU bundle adjustment did not converge on the synthetic scene')
    target = out / 'sparse'; target.mkdir()
    model.write_binary(target)
    restored = pycolmap.Reconstruction(target)
    if restored.num_reg_images() != 3 or restored.num_points3D() != 30:
        raise RuntimeError('Native model round trip failed')
    return {'pycolmap': pycolmap.__version__, 'cameras': 3, 'points': 30,
            'max_reprojection_error_px': float(max(errors)), 'cpu_ba_and_export_passed': True}


def check_fusion(out):
    import numpy as np
    import open3d as o3d
    import trimesh
    volume = o3d.pipelines.integration.ScalableTSDFVolume(.05, .15,
        o3d.pipelines.integration.TSDFVolumeColorType.RGB8)
    intrinsic = o3d.camera.PinholeCameraIntrinsic(64, 48, 60, 60, 32, 24)
    rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
        o3d.geometry.Image(np.full((48, 64, 3), [150, 180, 210], dtype=np.uint8)),
        o3d.geometry.Image(np.full((48, 64), 2., dtype=np.float32)),
        depth_scale=1., depth_trunc=4., convert_rgb_to_intensity=False)
    volume.integrate(rgbd, intrinsic, np.eye(4))
    mesh = volume.extract_triangle_mesh()
    vertices, faces = np.asarray(mesh.vertices), np.asarray(mesh.triangles)
    if len(faces) == 0 or not np.isfinite(vertices).all():
        raise RuntimeError('CPU TSDF returned an empty/nonfinite mesh')
    path = out / 'fusion.glb'
    trimesh.Trimesh(vertices=vertices, faces=faces, process=False,
        vertex_colors=(np.asarray(mesh.vertex_colors) * 255).astype(np.uint8)).export(path)
    restored = trimesh.load(path, force='mesh', process=False)
    if len(restored.faces) != len(faces):
        raise RuntimeError('GLB mesh round trip failed')
    return {'open3d': o3d.__version__, 'triangles': len(faces), 'cpu_fusion_and_glb_passed': True}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--runtime', choices=['vidmap', 'keystone', 'gluemap', 'da3'], required=True)
    cli.add_argument('--out', type=Path, required=True)
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    report = {'runtime': args.runtime, 'python': sys.version, 'platform': platform.platform(),
              'free_disk_bytes': shutil.disk_usage(args.out).free, 'passed': False}
    try:
        report['cuda'] = check_cuda(args.runtime)
        modules = {'vidmap': ['pyceres', 'poselib', 'vidmap_native'],
                   'keystone': ['poselib'], 'gluemap': ['pyceres', 'pygluemap'], 'da3': []}[args.runtime]
        for name in modules:
            importlib.import_module(name)
        report['native_imports'] = modules
        if args.runtime != 'da3':
            report['geometry'] = check_geometry(args.out)
        else:
            report['fusion'] = check_fusion(args.out)
        report['passed'] = True
    except BaseException as exc:
        report['error'] = str(exc)
        raise
    finally:
        (args.out / 'check.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
