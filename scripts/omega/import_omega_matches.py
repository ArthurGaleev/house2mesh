"""Validate downloaded shards before native Keystone refinement."""
import argparse
import json
from pathlib import Path
from house2mesh.omega_import import assemble

if __name__ == "__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--job",type=Path,required=True)
    cli.add_argument("--from-results",type=Path,nargs="+",required=True)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--integration-subset",action="store_true")
    cli.add_argument("--backend-audit",type=Path,help="Explicit approved CUDA/MPS overlap report; default remains single-identity")
    args=cli.parse_args()
    images=json.loads((args.job/"job.json").read_text())["integration_images"] if args.integration_subset else None
    report=assemble(args.job,args.from_results,args.out,image_indices=images,backend_audit=args.backend_audit)
    print(json.dumps({k:v for k,v in report.items() if k not in ("model_identity","pair_indices","image_indices","source_manifests")},indent=2))
