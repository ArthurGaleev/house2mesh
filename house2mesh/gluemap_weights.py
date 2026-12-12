"""Check the optional-only omissions in upstream's RGB-only Pi3X weight load."""
import logging

from safetensors import safe_open


def validate_pi3x_keys(expected, supplied):
    missing = set(expected) - set(supplied)
    extra = set(supplied) - set(expected)
    invalid = {k for k in extra if not (k == 'depth_emb' or k.startswith(
        ('depth_encoder.', 'ray_embed.', 'pose_inject_blk.')))}
    if missing or invalid:
        raise ValueError(f'Pi3X RGB weight mismatch: missing={sorted(missing)}, unexpected={sorted(invalid)}')
    return sorted(extra)


def check_pi3x_rgb_keys(model, checkpoint):
    with safe_open(checkpoint, framework='pt', device='cpu') as weights:
        ignored = validate_pi3x_keys(model.state_dict(), weights.keys())
    logging.info('Pi3X RGB checkpoint: all model tensors supplied; %d optional conditioning tensors unused', len(ignored))
    return ignored
