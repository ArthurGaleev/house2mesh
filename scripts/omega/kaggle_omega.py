"""Private Kaggle entry point: one bounded batch, two GPU workers, saved outputs.

Check the saved outputs before scheduling another batch.
The generated launcher replaces CONFIG below with a reviewed run configuration.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import time
import traceback

CONFIG = {}  # Filled by package_omega_code.py; no credentials are embedded.


def digest(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file,"sha256").hexdigest()


def unpack(archive, destination):
    destination.mkdir(parents=True,exist_ok=True)
    with tarfile.open(archive) as file:
        for member in file.getmembers():
            name=Path(member.name)
            if name.is_absolute() or ".." in name.parts or not (member.isfile() or member.isdir()):
                raise ValueError("Unsafe archive member")
        file.extractall(destination, filter="data")


def unique(paths,label):
    paths=list(paths)
    if len(paths)!=1:
        raise ValueError(f"Expected one {label}; found {len(paths)}: {paths[:5]}")
    return paths[0]


def prepare_inputs(inputs,scratch,config):
    """Kaggle expands uploaded archives; accept that layout with file-level pins."""
    archives=list(inputs.rglob("omega-inputs.tar"))
    if archives:
        archive=unique(archives,"input archive")
        if digest(archive)!=config["input_archive_sha256"]: raise ValueError("Input archive changed")
        unpack(archive,scratch)
        job=scratch/"omega-inputs"
    else:
        job=unique((p.parent for p in inputs.rglob("job.json")
                    if (p.parent/"observations.npz").is_file()),"expanded input job")
    manifest=json.loads((job/"job.json").read_text())
    job_hash=hashlib.sha256(json.dumps(manifest,sort_keys=True,separators=(",",":")).encode()).hexdigest()
    if job_hash!=config["input_job_sha256"]: raise ValueError("Input job manifest changed")
    if json.loads((job/"identity.json").read_text())["job_sha256"]!=job_hash:
        raise ValueError("Input identity changed")
    if digest(job/"observations.npz")!=manifest["observations_sha256"]:
        raise ValueError("Input observations changed")

    bundles=list(inputs.rglob("omega-code.tar.gz"))
    project=scratch/"project"
    if bundles:
        bundle=unique(bundles,"code archive")
        if digest(bundle)!=config["code_archive_sha256"]: raise ValueError("Code archive changed")
        unpack(bundle,scratch)
        source=project
    else:
        source=unique((p.parent.parent for p in inputs.rglob("run_omega_pairs.py")
                       if p.parent.name=="scripts" and (p.parent.parent/"source-manifest.json").is_file()),
                      "expanded code project")
    if json.loads((source/"source-manifest.json").read_text())!=config["source"]:
        raise ValueError("Code source manifest changed")
    for name,expected in config["source"]["files_sha256"].items():
        path=Path(name)
        if path.is_absolute() or ".." in path.parts: raise ValueError("Unsafe code path")
        if digest(source/path)!=expected: raise ValueError("Code file changed: "+name)
    if source!=project:
        # Copy only verified code; checkpoints and images remain on read-only mounts.
        for name in (*config["source"]["files_sha256"],"source-manifest.json"):
            destination=project/name
            destination.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(source/name,destination)
    weights=unique(inputs.rglob("omega-weights-manifest.json"),"checkpoint manifest")
    if digest(weights)!=config["weights_manifest_sha256"]: raise ValueError("Weight manifest changed")
    return project,job,weights.parent,{"input_layout":"archive" if archives else "expanded",
                                     "code_layout":"archive" if bundles else "expanded",
                                     "job_sha256":job_hash,"verified_code_files":len(config["source"]["files_sha256"])}


def prepare_python(scratch, pins, command):
    """Use a pinned interpreter independently of Kaggle's changing host image."""
    bootstrap=scratch/"bootstrap"
    command([sys.executable,"-m","pip","install","--disable-pip-version-check",
             "--no-cache-dir","--no-deps","--target",bootstrap,f"uv=={pins['uv']}"])
    bootstrap_env={**os.environ,"PYTHONPATH":str(bootstrap),
                   "UV_PYTHON_INSTALL_DIR":str(scratch/"python"),
                   "UV_CACHE_DIR":str(scratch/"uv-cache"),"UV_LINK_MODE":"copy"}
    uv=[sys.executable,"-m","uv","--no-config","--no-progress"]
    environment=scratch/"venv"
    command([*uv,"venv","--python",f"cpython@{pins['python']}","--managed-python",environment],
            env=bootstrap_env)
    python=environment/"bin/python"
    command([python,"-c","import platform; assert platform.python_version() == "+repr(pins["python"])])
    return python,uv,bootstrap_env


def worker_settings(config,worker,results,env):
    diagnostic=config.get("diagnostic",False)
    precision=config["precision_checks"][worker] if diagnostic else config["precision"]
    labels=config.get("worker_labels",config.get("precision_checks",[]))
    if diagnostic and (len(labels)!=2 or len(set(labels))!=2
                       or any(Path(x).name!=x or x in (".","..","") for x in labels)):
        raise ValueError("Diagnostic workers require two distinct safe output labels")
    worker_out=results/labels[worker] if diagnostic else results
    worker_env=env.copy()
    allocator=config.get("cuda_allocator_config")
    if config.get("allocator_checks") is not None:
        allocator=config["allocator_checks"][worker]
    if allocator is not None:
        worker_env["PYTORCH_CUDA_ALLOC_CONF"]=allocator
    return precision,worker_out,worker_env


def main():
    started=time.monotonic()
    output=Path("/kaggle/working")
    scratch=Path("/kaggle/temp/house2mesh-omega")
    results=scratch/"results"
    output.mkdir(parents=True,exist_ok=True)
    results.mkdir(parents=True,exist_ok=True)
    processes=[]
    logs=[]
    worker_outputs=[]
    diagnostic=CONFIG.get("diagnostic",False)
    status={"status":"starting","config":CONFIG,"python":sys.version,"automatic_next_batch":False}
    def phase(name):
        status["phase"]=name
        print("House2Mesh Omega: "+name,flush=True)
        (output/"startup.json").write_text(json.dumps({"phase":name,"python":sys.version,
                                                     "elapsed_seconds":time.monotonic()-started},indent=2)+"\n")
    def command(args,**kwargs):
        remaining=CONFIG["soft_seconds"]-(time.monotonic()-started)-900
        if remaining<=0: raise TimeoutError("Reached setup/worker deadline; reserve time for saving")
        print("Executing:"," ".join(map(str,args)),flush=True)
        subprocess.run(list(map(str,args)),check=True,timeout=remaining,**kwargs)
    try:
        phase("starting")
        if sys.version_info[:2] < (3,12):
            raise RuntimeError("Launcher requires host Python >=3.12 for safe archive extraction")
        inputs=Path("/kaggle/input")
        phase("checking attached inputs")
        project,job,weights_dir,input_report=prepare_inputs(inputs,scratch,CONFIG)
        (output/"inputs.json").write_text(json.dumps(input_report,indent=2)+"\n")
        env={**os.environ,"PYTHONPATH":str(project),"PYTHONUNBUFFERED":"1","PYTHONDONTWRITEBYTECODE":"1",
             "TORCH_HOME":str(project/".cache/torch"),"HF_HOME":str(project/".cache/huggingface"),
             "HF_HUB_DISABLE_IMPLICIT_TOKEN":"1","HF_HUB_DISABLE_TELEMETRY":"1","HF_HUB_DISABLE_XET":"1","HF_HUB_OFFLINE":"1",
             "OMP_NUM_THREADS":"2","OPENBLAS_NUM_THREADS":"2","PIP_DISABLE_PIP_VERSION_CHECK":"1"}
        phase("verifying attached weights and preparing pinned source")
        command([sys.executable,"scripts/setup_vidmap_omega.py","--weights-dir",weights_dir,
                 "--weights-report",output/"weights.json"],cwd=project,env=env)
        pins=json.loads((project/"runtime/omega-kaggle/bootstrap.json").read_text())
        phase("preparing pinned Python interpreter")
        python,uv,bootstrap_env=prepare_python(scratch,pins,command)
        with (output/"interpreter.json").open("w") as file:
            command([python,"-c","import json,platform,sys; print(json.dumps({'python':platform.python_version(),'executable':sys.executable}))"],stdout=file)
        status["bootstrap"]=pins
        phase("installing pinned Python dependencies")
        command([*uv,"pip","sync","--python",python,"--index-strategy","unsafe-best-match",
                 project/"runtime/omega-kaggle/requirements.txt"],env=bootstrap_env)
        with (output/"runtime.txt").open("w") as file:
            command([*uv,"pip","freeze","--python",python],env=bootstrap_env,stdout=file)
        probe='import json,torch; print(json.dumps({"torch":torch.__version__,"cuda":torch.version.cuda,"gpus":[{"name":torch.cuda.get_device_name(i),"capability":torch.cuda.get_device_capability(i),"memory":torch.cuda.get_device_properties(i).total_memory} for i in range(torch.cuda.device_count())]})); assert torch.cuda.device_count()==2; assert all(torch.cuda.get_device_capability(i)==(7,5) for i in range(2))'
        command([python,"-c",probe],env=env,stdout=(output/"environment.json").open("w"))
        phase("starting GPU workers")
        if CONFIG.get("pair_indices") is not None:
            (scratch/"selection.json").write_text(json.dumps(CONFIG["pair_indices"]))
        # Stagger loading so two CPU checkpoint deserializations cannot exhaust host RAM.
        for worker in range(2):
            remaining=CONFIG["soft_seconds"]-(time.monotonic()-started)-900
            if remaining<60: raise TimeoutError("No worker budget remains")
            precision,worker_out,worker_env=worker_settings(CONFIG,worker,results,env)
            worker_outputs.append(worker_out)
            worker_index=0 if diagnostic else worker
            args=[python,"scripts/run_omega_pairs.py","--job",job,"--out",worker_out,"--device",f"cuda:{worker}",
                  "--precision",precision,"--selection",CONFIG["selection"],"--workers","1" if diagnostic else "2",
                  "--worker-index",str(worker_index),"--deadline-seconds",str(remaining)]
            if diagnostic: args.extend(["--limit",str(CONFIG["pair_limit"])])
            if CONFIG.get("pair_indices") is not None: args.extend(["--indices-file",scratch/"selection.json"])
            log=(output/f"worker-{worker}.log").open("w")
            logs.append(log)
            process=subprocess.Popen(list(map(str,args)),cwd=project,env=worker_env,stdout=log,stderr=subprocess.STDOUT)
            processes.append(process)
            while not (worker_out/f"ready-{worker_index}.json").exists():
                if process.poll() is not None:
                    if diagnostic: break
                    raise RuntimeError(f"Worker {worker} failed during loading; see saved log")
                if time.monotonic()-started>CONFIG["soft_seconds"]-900: raise TimeoutError("Model loading exceeded batch budget")
                time.sleep(2)
            print(f"Worker {worker} ({precision}) startup completed; exit={process.poll()}",flush=True)
        while any(p.poll() is None for p in processes):
            for i,p in enumerate(processes):
                if not diagnostic and p.poll() not in (None,0): raise RuntimeError(f"Worker {i} failed; preserving completed pairs and logs")
            for path in sorted(results.rglob("worker-*.json")):
                progress=json.loads(path.read_text())
                print(path.name,{k:progress.get(k) for k in ("computed","reused","requested","elapsed_seconds","pair_seconds_mean")},flush=True)
            if time.monotonic()-started>CONFIG["soft_seconds"]-600:
                raise TimeoutError("Worker exceeded soft deadline; saving completed progress")
            time.sleep(30)
        if not diagnostic and any(p.returncode!=0 for p in processes): raise RuntimeError("Worker failed")
        summaries=[json.loads(p.read_text()) for p in sorted(results.rglob("worker-*.json"))]
        status.update(status="diagnostic_complete" if diagnostic else
                      ("completed" if len(summaries)==2 and all(x["complete"] for x in summaries) else "partial"),
                      worker_exit_codes=[p.returncode for p in processes],
                      completed_pair_evaluations=sum(len(x["pairs"]) for x in summaries))
    except BaseException as exc:
        status.update(status="failed",error=f"{type(exc).__name__}: {exc}")
        traceback.print_exc()
    finally:
        for process in processes:
            if process.poll() is None:
                process.terminate()
        for process in processes:
            try: process.wait(timeout=20)
            except subprocess.TimeoutExpired: process.kill(); process.wait()
        for log in logs: log.close()
        # Keep only portable results in saved output; environments/weights remain scratch.
        archive=output/"omega-results.tar"
        with tarfile.open(archive,"w") as file:
            for path in sorted(results.rglob("*")):
                if path.is_file() and path.suffix!=".partial": file.add(path,arcname=path.relative_to(results),recursive=False)
        status.update(elapsed_seconds=time.monotonic()-started,archive_bytes=archive.stat().st_size,
                      archive_sha256=digest(archive))
        (output/"batch.json").write_text(json.dumps(status,indent=2)+"\n")
        print(json.dumps(status,indent=2),flush=True)
        # Exit normally even on an inference failure, so Kaggle saves the diagnosis.
        # batch.json status, never the platform success badge, determines validity.


if __name__=="__main__": main()
