"""VGGT-Omega camera/depth adapter; native GLUEMAP mapping stays unchanged."""
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import torch
from torchvision.transforms.functional import to_tensor

ROOT = Path(__file__).resolve().parents[1]


def import_omega():
    source = ROOT / 'vendor/vggt-omega'
    if str(source) not in sys.path:
        sys.path.insert(0, str(source))
    import vggt_omega
    if Path(vggt_omega.__file__).resolve().parent != source / 'vggt_omega':
        raise RuntimeError('VGGT-Omega import is shadowed by another installation')


def load_omega(path):
    import_omega()
    from vggt_omega.models.vggt_omega import VGGTOmega
    model = VGGTOmega(enable_camera=True, enable_depth=True, enable_alignment=False)
    state = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    model.load_state_dict(state, strict=True)
    for module in (model.aggregator, model.aggregator.patch_embed):
        if module.rope_embed.normalize_coords != 'max':
            raise ValueError('Omega checkpoint requires max-normalized RoPE')
    return model


def image_geometry(shape):
    """Official balanced-512 crop/grid, with its original-pixel affine map."""
    import_omega()
    from vggt_omega.utils.load_fn import _balanced_target_shape
    h, w = map(int, shape)
    if min(h, w) <= 0:
        raise ValueError('Invalid image dimensions')
    crop_w, crop_h = w, h
    if h / w < .5:
        crop_w = min(w, max(1, round(h / .5)))
    elif h / w > 2:
        crop_h = min(h, max(1, round(w * 2)))
    left, top = (w - crop_w) // 2, (h - crop_h) // 2
    target_h, target_w = _balanced_target_shape(crop_h / crop_w, 512, 16)
    return (left, top, left + crop_w, top + crop_h), (target_h, target_w)


def image_changes(shapes):
    """One fixed canvas across stars, so each image has one restoration map.

    This equals official preprocessing of the complete image set. For this
    capture every image is landscape with the same shape: no padding or crop.
    Mixed-aspect inputs use the official centered white-padding rule globally.
    """
    geometry = [image_geometry(shape) for shape in shapes]
    canvas = tuple(max(item[1][axis] for item in geometry) for axis in (0, 1))
    changes = []
    for (left, top, right, bottom), (h, w) in geometry:
        sx, sy = w / (right - left), h / (bottom - top)
        changes.append([sx, sy, (canvas[1]-w)//2-left*sx, (canvas[0]-h)//2-top*sy])
    return canvas, changes


def load_star_images(dataset, indexes, load_1024=False):
    import_omega()
    from vggt_omega.utils.load_fn import _load_rgb_image
    from gluemap.utils.load_fn import load_and_preprocess_images_1024
    paths = [str(Path(dataset.images_path[i]) / dataset.images_list[i]) for i in indexes]
    images, originals = [], []
    for i, path in zip(indexes, paths):
        original = _load_rgb_image(path)
        if (original.height, original.width) != tuple(dataset.images_shape_ori[i]):
            raise ValueError('Omega image dimensions changed')
        box, (h, w) = image_geometry(dataset.images_shape_ori[i])
        image = to_tensor(original.crop(box).resize((w, h), Image.Resampling.BICUBIC))
        dh, dw = dataset.omega_canvas[0]-h, dataset.omega_canvas[1]-w
        image = torch.nn.functional.pad(image, (dw//2, dw-dw//2, dh//2, dh-dh//2), value=1.)
        images.append(image)
        originals.append(to_tensor(original))
    changes = [dataset.images_change[i] for i in indexes]
    result = torch.stack(images), originals, changes
    if not load_1024:
        return *result, paths
    tracking, tracking_changes = load_and_preprocess_images_1024(originals)
    return *result, tracking, tracking_changes, paths


class OmegaLocalInference:
    def __init__(self, model, device='cuda', dtype=torch.bfloat16):
        self.model, self.device = model, device

    def predict(self, batch):
        import_omega()
        from vggt_omega.utils.pose_enc import encoding_to_camera
        images = batch['images'].to(self.device).contiguous()
        # The pinned model patch enables its native autocast only on CUDA.
        predictions = self.model(images)
        extrinsics, intrinsics = encoding_to_camera(predictions['pose_enc'], images.shape[-2:])
        # Both models use OpenCV camera-from-world poses and camera-z depth.
        poses = torch.eye(4, device=extrinsics.device, dtype=extrinsics.dtype).expand(
            *extrinsics.shape[:-2], 4, 4).clone()
        poses[..., :3, :] = extrinsics
        output = {'extrinsics': poses, 'intrinsics': intrinsics,
                  'depth': predictions['depth'], 'depth_conf': predictions['depth_conf']}
        b, n, _, h, w = images.shape
        expected = {'extrinsics': (b,n,4,4), 'intrinsics': (b,n,3,3),
                    'depth': (b,n,h,w,1), 'depth_conf': (b,n,h,w)}
        for key, value in output.items():
            if tuple(value.shape) != expected[key] or not torch.isfinite(value).all():
                raise ValueError('Invalid Omega prediction: ' + key)
        if not (output['depth'] > 0).all() or not (intrinsics[..., (0,1), (0,1)] > 0).all():
            raise ValueError('Nonpositive Omega depth or focal length')
        return output
