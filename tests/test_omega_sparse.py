"""Coordinate and immutable shard contracts at the Ω / Keystone boundary."""
import tempfile
import json
from pathlib import Path
import unittest

import numpy as np
import torch

from house2mesh.omega_sparse import normalize, sample_points, snap_samples, save_pair, check_pair
from house2mesh.omega_import import assemble, collect
from house2mesh.inputs import write_json, json_digest, sha256


class SparseOmegaTests(unittest.TestCase):
    def test_mixed_backend_import_needs_exact_approved_identities(self):
        import h5py
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            job_root = root / "job"
            job_root.mkdir()
            points = np.ones((2,2),np.float32)
            np.savez(job_root / "observations.npz", **{str(i): points for i in range(3)})
            job = {"schema":"omega-fixed-observations-v1", "images":[{"name":f"{i}.jpg","size_hw":[10,10]} for i in range(3)],
                   "pairs":[[0,1],[0,2]], "observations_sha256":sha256(job_root / "observations.npz")}
            write_json(job_root / "job.json",job)
            common = {"precision":"fp32","weight_dtype":"float32","resolutions":[800,1280],
                      "bidirectional":True,"microbatch":1,"tf32":False,"adapter_sha256":"unchanged"}
            models = [{**common,"device_type":device,"torch":version} for device,version in (("cuda","2.8.0"),("mps","2.15.0"))]
            values = {"warp_ab":np.zeros((2,2),np.float32),"warp_ba":np.zeros((2,2),np.float32),
                      "overlap_ab":np.ones((2,1),np.float32),"overlap_ba":np.ones((2,1),np.float32),
                      "matches":np.array([[0,0]],np.uint32)}
            folders = [root / "cuda",root / "mps"]
            for i,(model,folder) in enumerate(zip(models,folders)):
                path = folder / "pair.npz"
                save_pair(path,values,{"job_sha256":json_digest(job),"model":model,"pair":job["pairs"][i]})
                write_json(folder / "worker-0.json",{"job_sha256":json_digest(job),"model_identity":model,
                           "pairs":{str(i):{"path":path.name,"sha256":sha256(path)}}})
            with self.assertRaisesRegex(ValueError,"Cannot mix"):
                collect(job_root,folders)
            audit = {"schema":"omega-backend-overlap-v1","job_sha256":json_digest(job),"model_identities":models,
                     "accepted":True,"review":"Synthetic approval for importer contract test","pairs":[{"index":0}]}
            audit_path = root / "audit.json"
            write_json(audit_path,audit)
            report = assemble(job_root,folders,root / "mixed.h5",backend_audit=audit_path)
            self.assertEqual(report["model_identity"]["schema"],"omega-audited-runtime-set-v1")
            with h5py.File(root / "mixed.h5") as file:
                for i,model in enumerate(models):
                    self.assertEqual(file[f"scenes/scene/matches/0_{i+1}"].attrs["model_identity_sha256"],json_digest(model))
            audit["model_identities"][1]["torch"] = "another-runtime"
            write_json(audit_path,audit)
            with self.assertRaisesRegex(ValueError,"not included"):
                collect(job_root,folders,backend_audit=audit_path)
            audit["model_identities"][1]["adapter_sha256"] = "changed"
            write_json(audit_path,audit)
            with self.assertRaisesRegex(ValueError,"settings differ"):
                collect(job_root,folders,backend_audit=audit_path)

    def test_colmap_pixel_centres_and_rectangular_resize(self):
        h,w = 12,20
        y,x = torch.meshgrid(torch.arange(h),torch.arange(w),indexing="ij")
        field=torch.stack((2*(x+.5)/w-1,2*(y+.5)/h-1),-1)[None]
        pixels=torch.tensor([[.5,.5],[7.25,5.75],[19.5,11.5]])
        points=normalize(pixels,(h,w))
        torch.testing.assert_close(sample_points(field,points),points,atol=3e-7,rtol=0)
        # Resizing image dimensions and corner coordinates preserves normalized observations.
        torch.testing.assert_close(normalize(pixels*torch.tensor([3.,2.]),(24,60)),points)
        with self.assertRaises(ValueError): normalize([[20.,5.]],(h,w))

    def test_fixed_observation_ids_form_three_view_tracks(self):
        points=torch.tensor([[-.7,-.5],[.1,.2],[.6,.7]])
        permutations=[torch.tensor([0,1,2]),torch.tensor([2,0,1]),torch.tensor([1,2,0])]
        observed=[points[p] for p in permutations]
        for i,j in ((0,1),(1,2),(0,2)):
            matched=snap_samples(observed[i],observed[j],torch.ones(3,1))
            self.assertEqual(len(matched),3)
            torch.testing.assert_close(permutations[i][matched[:,0]],permutations[j][matched[:,1]])

    def test_nearest_neighbour_confidence_distance_and_ties(self):
        source=torch.tensor([[0.,0.],[.001,0.],[.5,.5]])
        target=torch.tensor([[0.,0.],[.5,.5]])
        matches=snap_samples(source,target,torch.tensor([1.,1.,.01]))
        self.assertEqual(matches.tolist(),[[0,0]])
        self.assertEqual(snap_samples(source+.2,target,torch.ones(3)).tolist(),[])

    def test_pair_cache_rejects_identity_change_and_bad_indices(self):
        values={"warp_ab":np.zeros((3,2),np.float32),"warp_ba":np.zeros((4,2),np.float32),
                "overlap_ab":np.ones((3,1),np.float32),"overlap_ba":np.ones((4,1),np.float32),
                "matches":np.array([[0,1],[2,3]],np.uint32)}
        identity={"pair":[2,9],"precision":"fp16"}
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/"pair.npz"
            save_pair(path,values,identity)
            np.testing.assert_array_equal(check_pair(path,identity,3,4)["matches"],values["matches"])
            with self.assertRaisesRegex(ValueError,"identity"):
                check_pair(path,{**identity,"precision":"fp32"},3,4)
            values["matches"][0,0]=3
            save_pair(path,values,identity)
            with self.assertRaisesRegex(ValueError,"out of range"): check_pair(path,identity,3,4)

    def test_import_requires_complete_pairs_and_preserves_observation_ids(self):
        import h5py
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            job_root,remote=root/"job",root/"remote"
            job_root.mkdir(); remote.mkdir()
            points=np.array([[1.5,2.5],[5.5,6.5]],np.float32)
            np.savez(job_root/"observations.npz",**{str(i):points for i in range(3)})
            job={"schema":"omega-fixed-observations-v1","images":[{"name":f"{i}.jpg","size_hw":[10,10]} for i in range(3)],
                 "pairs":[[0,1],[0,2],[1,2]],"observations_sha256":sha256(job_root/"observations.npz")}
            write_json(job_root/"job.json",job)
            model={"precision":"fp16"}
            worker={"job_sha256":json_digest(job),"model_identity":model,"pairs":{}}
            values={"warp_ab":np.zeros((2,2),np.float32),"warp_ba":np.zeros((2,2),np.float32),
                    "overlap_ab":np.ones((2,1),np.float32),"overlap_ba":np.ones((2,1),np.float32),
                    "matches":np.array([[0,0],[1,1]],np.uint32)}
            for index,pair in enumerate(job["pairs"]):
                path=remote/f"{index}.npz"
                save_pair(path,values,{"job_sha256":json_digest(job),"model":model,"pair":pair})
                worker["pairs"][str(index)]={"path":path.name,"sha256":sha256(path)}
            write_json(remote/"worker-0.json",worker)
            report=assemble(job_root,[remote],root/"matches.h5")
            self.assertEqual(report["matches"],6)
            with h5py.File(root/"matches.h5") as file:
                np.testing.assert_array_equal(file["scenes/scene/features/1/feats"][:],points)
                np.testing.assert_array_equal(file["scenes/scene/matches/1_2/matches"][:],values["matches"])
            worker["pairs"].pop("2")
            write_json(remote/"worker-0.json",worker)
            with self.assertRaisesRegex(ValueError,"incomplete"):
                assemble(job_root,[remote],root/"missing.h5")


if __name__ == "__main__": unittest.main()
