"""Regenerate native priors and verification from certified VidMap matches."""
import argparse
from pathlib import Path

from house2mesh.vidmap_reuse import rebuild
from vidmap.utils.logging import configure_logging


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run", type=Path, required=True)
    cli.add_argument("--device", choices=["mps", "cuda", "cpu"], required=True)
    args = cli.parse_args()
    configure_logging(0)
    rebuild(args.run.resolve(), args.device)
