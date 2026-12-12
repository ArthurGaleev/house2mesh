"""Explicit GLUEMAP device operations; never silently fall back from MPS."""
from contextlib import nullcontext
import torch


def select_device(args):
    value = getattr(args, 'device', None)
    if value is None:
        value = 'cpu' if getattr(args, 'cpu', False) else 'cuda'
    device = torch.device(value)
    if device.type == 'mps' and not torch.backends.mps.is_available():
        raise RuntimeError('MPS was requested but is unavailable in this process')
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA was requested but is unavailable in this process')
    if device.type not in ('mps', 'cuda', 'cpu'):
        raise ValueError('Unsupported GLUEMAP device: ' + str(device))
    return device


def synchronize_device(device):
    device = torch.device(device)
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    elif device.type == 'mps':
        torch.mps.synchronize()


def empty_device_cache():
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


def inference_autocast(device, dtype):
    # FP32 MPS is the initial checked Mac execution path. CUDA retains native BF16.
    return torch.autocast('cuda', dtype=dtype) if torch.device(device).type == 'cuda' else nullcontext()
