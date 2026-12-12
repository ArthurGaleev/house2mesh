"""Checks for Kaggle's expanded upload layout and immutable input identity."""
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import tarfile
import tempfile
import unittest


spec=importlib.util.spec_from_file_location("kaggle_omega",Path(__file__).resolve().parents[1]/"scripts/omega/kaggle_omega.py")
launcher=importlib.util.module_from_spec(spec)
spec.loader.exec_module(launcher)


class AttachedInputsTest(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.inputs=self.root/"input"
        self.job=self.inputs/"private-inputs/omega-inputs"
        self.project=self.inputs/"private-code/omega-code/project"
        self.job.mkdir(parents=True)
        (self.project/"scripts").mkdir(parents=True)
        (self.job/"observations.npz").write_bytes(b"frozen observations")
        job={"observations_sha256":launcher.digest(self.job/"observations.npz"),"images":[]}
        self.job_hash=hashlib.sha256(json.dumps(job,sort_keys=True,separators=(",",":")).encode()).hexdigest()
        (self.job/"job.json").write_text(json.dumps(job))
        (self.job/"identity.json").write_text(json.dumps({"job_sha256":self.job_hash}))
        script=self.project/"scripts/run_omega_pairs.py"
        script.write_text("print('verified source')\n")
        source={"commit":"test","files_sha256":{"scripts/run_omega_pairs.py":launcher.digest(script)}}
        (self.project/"source-manifest.json").write_text(json.dumps(source))
        weights=self.inputs/"weights/omega-weights-manifest.json"
        weights.parent.mkdir()
        weights.write_text("{}\n")
        self.config={"input_job_sha256":self.job_hash,"source":source,"weights_manifest_sha256":launcher.digest(weights)}

    def test_expanded_layout_checks_and_copies_only_pinned_code(self):
        (self.project/"unlisted.py").write_text("unlisted")
        project,job,_,report=launcher.prepare_inputs(self.inputs,self.root/"scratch",self.config)
        self.assertEqual(job,self.job)
        self.assertEqual(report["input_layout"],"expanded")
        self.assertEqual(report["code_layout"],"expanded")
        self.assertEqual((project/"scripts/run_omega_pairs.py").read_bytes(),(self.project/"scripts/run_omega_pairs.py").read_bytes())
        self.assertFalse((project/"unlisted.py").exists())

    def test_archive_layout_has_the_same_identity(self):
        for folder,filename,arcname,key in ((self.job,"omega-inputs.tar","omega-inputs","input_archive_sha256"),
                                            (self.project,"omega-code.tar.gz","project","code_archive_sha256")):
            archive=self.inputs/filename
            with tarfile.open(archive,"w:gz" if filename.endswith("gz") else "w") as file:
                file.add(folder,arcname=arcname)
            self.config[key]=launcher.digest(archive)
            shutil.rmtree(folder)
        _,_,_,report=launcher.prepare_inputs(self.inputs,self.root/"scratch",self.config)
        self.assertEqual(report["input_layout"],"archive")
        self.assertEqual(report["code_layout"],"archive")
        self.assertEqual(report["job_sha256"],self.job_hash)

    def test_changed_code_is_rejected_before_copy(self):
        (self.project/"scripts/run_omega_pairs.py").write_text("changed")
        with self.assertRaisesRegex(ValueError,"Code file changed"):
            launcher.prepare_inputs(self.inputs,self.root/"scratch",self.config)
        self.assertFalse((self.root/"scratch/project").exists())

    def test_changed_job_is_rejected_even_with_matching_local_identity(self):
        job={"observations_sha256":launcher.digest(self.job/"observations.npz"),"images":["changed"]}
        digest=hashlib.sha256(json.dumps(job,sort_keys=True,separators=(",",":")).encode()).hexdigest()
        (self.job/"job.json").write_text(json.dumps(job))
        (self.job/"identity.json").write_text(json.dumps({"job_sha256":digest}))
        with self.assertRaisesRegex(ValueError,"Input job manifest changed"):
            launcher.prepare_inputs(self.inputs,self.root/"scratch",self.config)


class DiagnosticWorkersTest(unittest.TestCase):
    def test_regular_workers_use_same_explicit_allocator(self):
        config={"precision":"fp32","cuda_allocator_config":"backend:native,expandable_segments:True"}
        base={"PYTHONPATH":"project","PYTORCH_CUDA_ALLOC_CONF":"backend:native"}
        workers=[launcher.worker_settings(config,i,Path("results"),base) for i in range(2)]
        for precision,path,env in workers:
            self.assertEqual(precision,"fp32")
            self.assertEqual(path,Path("results"))
            self.assertEqual(env["PYTORCH_CUDA_ALLOC_CONF"],config["cuda_allocator_config"])
        self.assertIsNot(workers[0][2],workers[1][2])
        self.assertEqual(base["PYTORCH_CUDA_ALLOC_CONF"],"backend:native")

    def test_allocator_comparison_isolates_outputs_and_process_environments(self):
        config={"diagnostic":True,"precision_checks":["fp32","fp32"],
                "worker_labels":["fp32-default","fp32-expandable"],
                "allocator_checks":["backend:native","backend:native,expandable_segments:True"]}
        base={"PYTHONPATH":"project"}
        a=launcher.worker_settings(config,0,Path("results"),base)
        b=launcher.worker_settings(config,1,Path("results"),base)
        self.assertEqual(a[0],b[0])
        self.assertNotEqual(a[1],b[1])
        self.assertEqual(a[2]["PYTORCH_CUDA_ALLOC_CONF"],"backend:native")
        self.assertEqual(b[2]["PYTORCH_CUDA_ALLOC_CONF"],"backend:native,expandable_segments:True")
        self.assertNotIn("PYTORCH_CUDA_ALLOC_CONF",base)
        config["worker_labels"]=["fp32","fp32"]
        with self.assertRaisesRegex(ValueError,"distinct safe"):
            launcher.worker_settings(config,0,Path("results"),base)


if __name__=="__main__": unittest.main()
