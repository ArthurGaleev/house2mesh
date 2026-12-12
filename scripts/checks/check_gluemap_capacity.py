"""Exercise one native-size 26-view star; this is a capacity test, not a pose result."""
import argparse
from itertools import combinations
import json
import logging
from pathlib import Path
import resource
import time

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader

from house2mesh.inputs import write_json


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--config', type=Path, required=True)
    cli.add_argument('--images', type=Path, required=True)
    cli.add_argument('--out', type=Path, required=True)
    opts = cli.parse_args()
    logging.basicConfig(level=logging.INFO)
    from gluemap.utils.cli import get_args_parser
    from gluemap.utils.gpu import init_distributed
    from gluemap.utils.model_loader import load_models
    from gluemap.datasets.star import BaseStarDataset
    from gluemap.controllers.star_inference import BatchInferenceStar
    args = get_args_parser().parse_args([])
    vars(args).update(json.loads(opts.config.read_text()))
    _, _, device, dtype = init_distributed(args)
    torch.manual_seed(0)
    torch.set_num_threads(6)
    paths = sorted(opts.images.rglob('*.png'))[100:126]
    if len(paths) != 26:
        raise ValueError('This capacity test requires 26 actual images')
    dataset = BaseStarDataset(args)
    dataset.N = 26
    dataset.images_list = [p.relative_to(opts.images).as_posix() for p in paths]
    dataset.images_path = [str(opts.images)] * 26
    dataset.images_shape_ori = []
    for p in paths:
        with Image.open(p) as im:
            dataset.images_shape_ori.append((im.height, im.width))
    dataset.valid_edges = np.array(list(combinations(range(26), 2)))
    dataset.edge_scores = {tuple(pair): 1. for pair in dataset.valid_edges}
    dataset.sequential_edges = []
    dataset.force_square = True
    dataset.__post_init__()
    models, _ = load_models(args, {args.chosen_model, 'vggsfm'})
    assert all(next(model.parameters()).device.type == args.device for model in models.values())
    # Native batch collation preserves the image/track shapes used in the real run.
    batch = next(iter(DataLoader(dataset, batch_size=1, num_workers=0)))
    if args.chosen_model == 'pi3x':
        from house2mesh.gluemap_weights import check_pi3x_rgb_keys
        check_pi3x_rgb_keys(models['pi3x'], args.path_feedforward)
    runner = BatchInferenceStar(models[args.chosen_model], args.chosen_model, models['vggsfm'], device, dtype)
    started = time.monotonic()
    with torch.no_grad():
        result = runner.main(batch)
    for key, value in result.items():
        if torch.is_tensor(value) and not torch.isfinite(value).all():
            raise ValueError('Nonfinite capacity output: ' + key)
    write_json(opts.out, {'passed': True, 'model': args.chosen_model, 'views': 26, 'device': str(device), 'neural_dtype': str(dtype),
        'wall_seconds': time.monotonic()-started, 'forward_seconds': result['_forward_time'],
        'tracker_seconds': result['_track_time'], 'max_process_rss_bytes': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        'image_tensor_shape': list(batch['images'].shape),
        'images_change': np.asarray(dataset.images_change).tolist(),
        'shapes': {k: list(v.shape) for k,v in result.items() if torch.is_tensor(v)},
        'purpose': 'Native-size capacity test with the selected backbone and tracker; artificial all-pairs graph, not a reconstruction result'})
    print(opts.out.read_text())


if __name__ == '__main__':
    main()
