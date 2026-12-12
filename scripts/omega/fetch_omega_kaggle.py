"""Download one explicitly requested saved version; never poll or start another job."""
import argparse
import json
from pathlib import Path
import re
import subprocess

from house2mesh.inputs import sha256, write_json
from kaggle_omega import unpack


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--kernel",required=True,help="owner/slug/version (exact saved version)")
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--kaggle",default=str(Path(__file__).resolve().parents[2]/".venv-kaggle/bin/kaggle"))
    args=cli.parse_args()
    if not re.fullmatch(r"[\w-]+/[\w-]+/\d+",args.kernel): cli.error("Specify the exact numbered saved version")
    if args.out.exists(): cli.error("Use a fresh destination for this saved version")
    args.out.mkdir(parents=True)
    subprocess.run([args.kaggle,"kernels","output",args.kernel,"-p",str(args.out)],check=True)
    if not (args.out/"batch.json").is_file(): raise RuntimeError("No saved batch report yet; do not treat this as a completed run")
    report=json.loads((args.out/"batch.json").read_text())
    archive=args.out/"omega-results.tar"
    if not archive.is_file() or sha256(archive)!=report["archive_sha256"]:
        raise ValueError("Downloaded result archive is missing or corrupt")
    unpack(archive,args.out/"results")
    write_json(args.out/"download.json",{"kernel":args.kernel,"archive_sha256":sha256(archive),"batch_status":report["status"],
                                        "automatic_next_batch":False})
    print(json.dumps({k:report.get(k) for k in ("status","worker_exit_codes","completed_pair_evaluations","error","elapsed_seconds")},indent=2))
