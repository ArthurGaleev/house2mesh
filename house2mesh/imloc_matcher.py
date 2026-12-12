"""Full pinned RoMa-Omega for fixed-camera dense triangulation."""
import numpy as np
import torch

from .vidmap_omega import RoMaOmegaModel, _resize_field


def load_matcher(device):
    from vidmap.frontend.options.matching import RoMaOmegaOptions
    from vidmap.utils.device import resolve_device
    device = resolve_device(device)
    torch.set_num_threads(6)
    torch.manual_seed(0)
    return RoMaOmegaModel(RoMaOmegaOptions(), device)


def sample_prediction(prediction, source_shape, direction):
    """Resample the native full dense field at the exported source pixel centres.

    The target coordinates stay normalized to its full extent. No sparse sampling,
    confidence saturation, precision weighting, or lossy cache quantization.
    """
    warp = _resize_field(prediction['warp_' + direction].float(), source_shape)
    confidence = _resize_field(prediction['overlap_' + direction].float(), source_shape)
    confidence = torch.where((warp.abs() <= 1).all(dim=-1, keepdim=True), confidence, 0.)
    array = torch.cat([warp, confidence], dim=-1)[0].cpu().numpy()
    if not np.isfinite(array).all() or array.shape != (*source_shape, 3):
        raise ValueError('Invalid full-Omega dense output')
    return array


@torch.inference_mode()
def match_pair(model, first, second, first_shape, second_shape):
    if not model.net.bidirectional or (model.net.H_lr, model.net.H_hr) != (800, 1280):
        raise ValueError('The dense experiment requires full precise Omega, both directions')
    # Public upstream path handles RGB normalization and both bicubic resize passes.
    prediction = model.net.match(str(first), str(second))
    return {'forward': sample_prediction(prediction, first_shape, 'AB'),
            'backward': sample_prediction(prediction, second_shape, 'BA')}
