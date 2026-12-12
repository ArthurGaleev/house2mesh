"""Trace a saved sparse integration through the unchanged native CPU refiner.

Mapper entry/exit calls are observed without changing optimization options.
An explicit first-camera world-frame option tests coordinate-frame sensitivity.
The input integration and its matches remain read-only.
"""
import argparse
from contextlib import contextmanager
import json
import logging
from pathlib import Path
import platform
import subprocess
import sys
from unittest.mock import patch
from types import SimpleNamespace

import h5py
import numpy as np
import poselib
import pycolmap

from house2mesh.inputs import sha256, write_json
from keystone import refinement as native
from scripts.stages.run_keystone import refine_with_rounds


def quantiles(values):
    values=np.asarray(values,dtype=float)
    finite=values[np.isfinite(values)]
    return np.percentile(finite,[0,50,90,99,100]).tolist() if len(finite) else []


def statistics(model):
    lengths=np.array([p.track.length() for p in model.points3D.values()])
    residuals,depths,centers=[],[],[]
    images=[]
    for image_id in sorted(model.reg_image_ids()):
        image=model.images[image_id]
        pose=image.cam_from_world()
        center=pose.inverse().translation
        centers.append(center)
        observed=[p for p in image.points2D if p.has_point3D()]
        if observed:
            xyz=np.array([model.points3D[p.point3D_id].xyz for p in observed])
            xyz=xyz@pose.rotation.matrix().T+pose.translation
            projected=model.cameras[image.camera_id].img_from_cam(xyz,False)
            residuals.extend(np.linalg.norm(projected-np.array([p.xy for p in observed]),axis=1))
            depths.extend(xyz[:,2])
        images.append({"id":image_id,"name":image.name,"observations":len(observed),
                       "center":center.tolist(),"cam_from_world":pose.matrix().tolist()})
    centers=np.array(centers)
    depths=np.array(depths)
    return {"points":model.num_points3D(),"observations":model.compute_num_observations(),
            "registered":model.num_reg_images(),"three_view_tracks":int((lengths>=3).sum()),
            "track_lengths":quantiles(lengths),"reprojection_px":quantiles(residuals),
            "depth":quantiles(depths),"nonpositive_depth":int((depths<=0).sum()),
            "camera_extent":np.ptp(centers,axis=0).tolist() if len(centers) else [],
            "cameras":{str(i):{"model":c.model_name,"params":c.params.tolist(),
                                  "width":c.width,"height":c.height} for i,c in model.cameras.items()},
            "images":images}


@contextmanager
def trace_mappers(out,records):
    original=pycolmap.IncrementalMapper
    count=0

    class ObservedMapper:
        def __init__(self,cache):
            nonlocal count
            count+=1
            self.index=count
            self.mapper=original(cache)
            self.model=None

        def __getattr__(self,name):
            return getattr(self.mapper,name)

        def capture(self,stage):
            name=f"mapper-{self.index:02d}-{stage}"
            dest=out/name
            dest.mkdir()
            self.model.write_binary(dest)
            row={"mapper_index":self.index,"stage":stage,"snapshot":name,**statistics(self.model)}
            records.append(row)
            write_json(out/"trace.json",records)
            print(name,{k:row[k] for k in ("points","observations","three_view_tracks","reprojection_px","cameras")},flush=True)

        def begin_reconstruction(self,model):
            self.model=model
            return self.mapper.begin_reconstruction(model)

        def iterative_global_refinement(self,*args,**kwargs):
            self.capture("before-global")
            result=self.mapper.iterative_global_refinement(*args,**kwargs)
            self.capture("after-global")
            return result

        def end_reconstruction(self,*args,**kwargs):
            result=self.mapper.end_reconstruction(*args,**kwargs)
            self.capture("end")
            return result

    with patch.object(pycolmap,"IncrementalMapper",ObservedMapper):
        yield


def run(integration,out,world_frame="original",coordinates="native",input_similarity="identity"):
    integration,out=integration.resolve(),out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    paths={"cameras":integration/"keystone/house_colmap.h5",
           "matches":integration/"keystone/house_matches.h5"}
    identity={"command":sys.argv,"input":{k:{"path":str(v),"sha256":sha256(v)} for k,v in paths.items()},
              "source_commit":subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
              "trace_sha256":sha256(Path(__file__)),"native_sha256":sha256(Path(native.__file__)),
              "python":platform.python_version(),"pycolmap":pycolmap.__version__,"poselib":poselib.__version__,
              "backend":"CPU","settings":{k:v for k,v in vars(native).items() if k.isupper() and isinstance(v,(int,float,str,bool))},
              "camera_model":"PINHOLE","shared_camera":True,"refine_principal_point":True,
              "world_frame":world_frame,"refinement_coordinates":coordinates,"input_similarity":input_similarity,
              "wrapper_sha256":sha256(Path(__file__).resolve().parents[1] / "stages/run_keystone.py"),
              "conditioning_sha256":sha256(Path(__file__).resolve().parents[2]/"house2mesh/keystone_conditioning.py")}
    write_json(out/"run.json",identity)
    records=[]
    build=native.build_reconstruction
    def build_in_frame(*args,**kwargs):
        model,graph,report=build(*args,**kwargs)
        if world_frame=="first-camera":
            first=model.images[min(model.reg_image_ids())].cam_from_world()
            transform=pycolmap.Sim3d(1.0,first.rotation,first.translation)
            model.transform(transform)
            write_json(out/"world_from_original.json",{"scale":1.0,"matrix":transform.matrix().tolist()})
        if input_similarity!="identity":
            transform=pycolmap.Sim3d(1e-5 if input_similarity=="tiny" else 1e5,
                                     pycolmap.Rotation3d([.2,-.3,.1]),[200.,-300.,100.])
            model.transform(transform)
            write_json(out/"world_from_original.json",{"scale":float(transform.scale),"matrix":transform.matrix().tolist()})
        return model,graph,report
    with h5py.File(paths["cameras"]) as cameras,h5py.File(paths["matches"]) as matches,trace_mappers(out,records),patch.object(native,"build_reconstruction",build_in_frame):
        config=SimpleNamespace(camera_model="PINHOLE",shared_camera=True,refine_principal_point=True)
        model,report=refine_with_rounds(cameras["scenes/scene"],matches["scenes/scene"],config,5,coordinates)
    final=out/"sparse"
    final.mkdir()
    model.write_binary(final)
    saved=pycolmap.Reconstruction(integration/"keystone/sparse")
    current=statistics(model)
    previous=statistics(saved)
    report.update(final=current,saved_final=previous,
                  same_saved_counts=all(current[k]==previous[k] for k in ("points","observations","three_view_tracks","registered")),
                  max_saved_camera_parameter_difference=max(float(np.max(np.abs(c.params-saved.cameras[i].params))) for i,c in model.cameras.items()))
    transform_file=out/"world_from_original.json"
    if transform_file.exists():
        model.transform(pycolmap.Sim3d(np.array(json.loads(transform_file.read_text())["matrix"])).inverse())
    report["in_original_frame"]=statistics(model)
    write_json(out/"result.json",report)
    print(json.dumps({k:v for k,v in report.items() if k not in ("final","saved_final")},indent=2))


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--integration",type=Path,required=True)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--world-frame",choices=("original","first-camera"),default="original",
                     help="Optional diagnostic rigid change of world frame; native solver settings stay fixed")
    cli.add_argument("--refinement-coordinates",choices=("native","conditioned"),default="native")
    cli.add_argument("--input-similarity",choices=("identity","tiny","large"),default="identity",
                     help="Diagnostic equivalent input coordinates; preserves all relative initial geometry")
    args=cli.parse_args()
    if args.world_frame!="original" and args.input_similarity!="identity":
        cli.error("Choose one input-frame diagnostic at a time")
    logging.basicConfig(level="INFO",format="%(asctime)s %(levelname)s %(message)s")
    run(args.integration,args.out,args.world_frame,args.refinement_coordinates,args.input_similarity)
