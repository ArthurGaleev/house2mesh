"""Run the native GLUEMAP stages with an explicit backend and frozen config."""
import argparse
import json
import logging
from pathlib import Path
import random
import time

import numpy as np
import torch

from house2mesh.inputs import write_json


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--config', type=Path, required=True)
    config = json.loads(cli.parse_args().config.read_text())
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(name)s: %(message)s')
    from gluemap.utils.cli import get_args_parser
    from gluemap.utils.gpu import init_distributed
    from gluemap.controllers.image_retrieval import run_preprocessing_pipeline
    from gluemap.controllers.gluemap_impl import run_inference_pipeline
    from gluemap.datasets.sequential_twoview import SequentialTwoViewDataset
    args = get_args_parser().parse_args([])
    vars(args).update(config)
    args.curr_path = args.curr_processed = args.write_path
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(6)
    rank, world_size, device, dtype = init_distributed(args)
    started = time.monotonic()
    (_, _), retrieval = run_preprocessing_pipeline(args, world_size, rank)
    dataset = SequentialTwoViewDataset(args)
    write_json(Path(args.write_path) / 'pair_plan.json', {
        'images': dataset.images_list, 'pairs': np.asarray(dataset.pairs).tolist(),
        'sequential_edges': dataset.sequential_edges,
        'device': str(device), 'neural_dtype': str(dtype), 'native_refinement': True})
    pred_dir, timing = run_inference_pipeline(args, dataset, world_size, rank, device, dtype)
    if pred_dir != 'gluemap_aba':
        raise RuntimeError('Native full refinement did not produce its final model')
    write_json(Path(args.write_path) / 'native_result.json', {
        'model': pred_dir, 'retrieval_seconds': retrieval, 'timing': timing,
        'wall_seconds': time.monotonic() - started, 'device': str(device),
        'implicit_mps_fallback': False, 'native_refinement': True,
        'virtual_track_resize': 'one inverse transform; isolated upstream PR22 correction'})


if __name__ == '__main__':
    main()
