"""Model storage paths shared by setup and inference; no downloads or ML imports."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def models_root():
    return Path(os.environ.get('HOUSE2MESH_MODELS_DIR') or ROOT / 'models').expanduser().resolve()


def asset_path(logical, root=ROOT):
    """Map the repository's historical weight layout to an optional external root."""
    path = Path(logical)
    if path.is_absolute() or '..' in path.parts:
        raise ValueError('Unsafe asset path')
    external = os.environ.get('HOUSE2MESH_MODELS_DIR')
    if external:
        base = models_root()
        for prefix, replacement in [('models', ''), ('.cache/torch', 'torch'),
                                    ('.cache/huggingface', 'huggingface')]:
            if path.is_relative_to(prefix):
                return base / replacement / path.relative_to(prefix)
    return Path(root) / path


def model_path(name):
    return models_root() / name
