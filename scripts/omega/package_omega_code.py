"""Package one reviewed Kaggle batch; this command never uploads or launches it."""
import argparse
import json
from pathlib import Path
import re
import subprocess
import tarfile

from house2mesh.inputs import json_digest, sha256, write_json
from house2mesh.omega_import import collect

ROOT=Path(__file__).resolve().parents[2]
FILES=("house2mesh/__init__.py","house2mesh/inputs.py","house2mesh/omega_sparse.py",
       "house2mesh/omega_checkpoint.py","house2mesh/assets.py",
       "scripts/run_omega_pairs.py","scripts/setup_vidmap_omega.py","runtime/vidmap/omega.json",
       "runtime/omega-kaggle/requirements.in","runtime/omega-kaggle/requirements.txt",
       "runtime/omega-kaggle/bootstrap.json")


def notebook_wrapper(source):
    """Keep executable Python intact while giving Quick Save valid notebook JSON."""
    compile(source,"kaggle_omega.py","exec")
    return {"nbformat":4,"nbformat_minor":5,
            "metadata":{"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"}},
            "cells":[{"cell_type":"code","id":"omega-pilot","metadata":{},
                      "execution_count":None,"outputs":[],"source":source}]}


def package(args):
    if not 0 < args.soft_hours <= 11:
        raise ValueError("Keep at least one hour below Kaggle's 12-hour ceiling")
    for reference in (args.input_dataset, args.code_dataset, args.weights_dataset):
        if not re.fullmatch(r"[\w-]+/[\w-]+/\d+", reference):
            raise ValueError("Pin each dataset as owner/slug/version")
    weights = json.loads(args.weights_manifest.read_text())
    if weights.get("schema") != "house2mesh-omega-weights-v1":
        raise ValueError("Unexpected attached-weight manifest")
    args.out.mkdir(parents=True,exist_ok=True)
    args.launcher.mkdir(parents=True,exist_ok=True)
    source={"commit":subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
            "files_sha256":{name:sha256(ROOT/name) for name in FILES},
            "launcher_sha256":sha256(ROOT/"scripts/omega/kaggle_omega.py")}
    write_json(args.out/"source-manifest.json",source)
    archive=args.out/"omega-code.tar.gz"
    with tarfile.open(archive,"w:gz") as file:
        for name in FILES: file.add(ROOT/name,arcname="project/"+name,recursive=False)
        file.add(args.out/"source-manifest.json",arcname="project/source-manifest.json",recursive=False)
    indices=None
    if args.completed:
        job,_,_,found,_=collect(args.job,args.completed)
        indices=[i for i in range(len(job["pairs"])) if i not in found]
        if args.max_pairs: indices=indices[:args.max_pairs]
        if len(indices)<2: raise ValueError("Fewer than two pairs remain; no two-GPU batch needed")
    with tarfile.open(args.inputs_archive) as file:
        job=json.load(file.extractfile("omega-inputs/job.json"))
        identity=json.load(file.extractfile("omega-inputs/identity.json"))
    if json_digest(job)!=identity["job_sha256"]: raise ValueError("Input archive has inconsistent identity")
    config={"input_archive_sha256":sha256(args.inputs_archive),"input_job_sha256":identity["job_sha256"],
            "code_archive_sha256":sha256(archive),
            "weights_manifest_sha256":sha256(args.weights_manifest),
            "weights_dataset":args.weights_dataset,
            "source":source,"precision":args.precision,"selection":args.selection,"pair_indices":indices,
            "cuda_allocator_config":"backend:native,expandable_segments:True" if args.cuda_allocator=="expandable" else "backend:native",
            "soft_seconds":int(args.soft_hours*3600),"automatic_next_batch":False}
    if args.precision_check:
        if indices is not None: raise ValueError("Precision check does not resume a batch")
        config.update(diagnostic=True,precision_checks=["fp16","fp32"],pair_limit=3,selection="reference")
    if args.allocator_check:
        if indices is not None: raise ValueError("Allocator check does not resume a batch")
        config.update(diagnostic=True,precision_checks=["fp32","fp32"],pair_limit=3,selection="reference",
                      worker_labels=["fp32-default","fp32-expandable"],
                      allocator_checks=["backend:native","backend:native,expandable_segments:True"])
    text=(ROOT/"scripts/omega/kaggle_omega.py").read_text()
    marker="CONFIG = {}  # Filled by package_omega_code.py; no credentials are embedded."
    if text.count(marker)!=1: raise ValueError("Launcher template changed")
    text=text.replace(marker,"CONFIG = "+repr(config))
    compile(text,"kaggle_omega.py","exec")
    (args.launcher/"kaggle_omega.py").write_text(text)
    notebook=args.kernel_type=="notebook"
    if notebook:
        write_json(args.launcher/"kaggle_omega.ipynb",notebook_wrapper(text))
    write_json(args.launcher/"run-config.json",config)
    write_json(args.launcher/"kernel-metadata.json",{
        "id":f"{args.owner}/{args.slug}","title":args.title,"code_file":"kaggle_omega.ipynb" if notebook else "kaggle_omega.py","language":"python",
        "kernel_type":args.kernel_type,"is_private":True,"enable_gpu":True,"enable_internet":True,"machine_shape":"NvidiaTeslaT4",
        "dataset_sources":[args.input_dataset,args.code_dataset,args.weights_dataset],"competition_sources":[],"kernel_sources":[],"model_sources":[]})
    write_json(args.out/"dataset-metadata.json",{
        "id":"/".join(args.code_dataset.split("/")[:2]),"title":args.code_title,"isPrivate":True,"licenses":[{"name":"other"}],
        "description":"Private source snapshot for sparse RoMa-Omega matching. Contains project code and dependency pins. No weights, credentials or photos are included."})
    print(json.dumps({"config":config,"code_bytes":archive.stat().st_size},indent=2))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--launcher",type=Path,required=True)
    cli.add_argument("--inputs-archive",type=Path,required=True)
    cli.add_argument("--owner",required=True)
    cli.add_argument("--slug",required=True)
    cli.add_argument("--title",required=True)
    cli.add_argument("--input-dataset",required=True)
    cli.add_argument("--code-dataset",required=True)
    cli.add_argument("--code-title",required=True)
    cli.add_argument("--weights-dataset",required=True,help="Private checkpoint dataset, pinned as owner/slug/version")
    cli.add_argument("--weights-manifest",type=Path,required=True)
    cli.add_argument("--precision",choices=("fp16","fp32","bf16"),default="fp16")
    cli.add_argument("--kernel-type",choices=("notebook","script"),default="notebook",
                     help="Notebook wrapper supports save-only Quick Save; Python workers remain in the code dataset")
    cli.add_argument("--cuda-allocator",choices=("native","expandable"),default="native",
                     help="Explicit allocator for both workers in an ordinary batch")
    cli.add_argument("--selection",choices=("pilot","reference","all"),default="pilot")
    cli.add_argument("--soft-hours",type=float,default=9)
    diagnostic=cli.add_mutually_exclusive_group()
    diagnostic.add_argument("--precision-check",action="store_true",help="Compare FP16/FP32 on the same three pairs, one GPU each")
    diagnostic.add_argument("--allocator-check",action="store_true",help="Compare default/expandable CUDA allocation at FP32 on the same three pairs")
    cli.add_argument("--job",type=Path)
    cli.add_argument("--completed",type=Path,nargs="+")
    cli.add_argument("--max-pairs",type=int)
    args=cli.parse_args()
    if args.completed and not args.job: cli.error("--completed requires --job")
    package(args)
