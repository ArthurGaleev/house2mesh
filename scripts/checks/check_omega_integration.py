"""Exercise imported Ω tracks through the unchanged five-round CPU refiner."""
import argparse
from copy import deepcopy
import json
import logging
from pathlib import Path

import h5py
import numpy as np
import pycolmap

from keystone.config import Config
from keystone.datasets import read_scene
from house2mesh.inputs import write_json, sha256
from scripts.stages.run_keystone import initial_cameras, refinement


def run(initial_run, out, coordinates="native"):
    initial_run, out = initial_run.resolve(),out.resolve()
    if (out/"run.json").exists():
        raise ValueError("Use an unrun integration directory containing the imported matches")
    with h5py.File(out/"keystone/house_matches.h5") as file:
        names=list(file["scenes/scene/image_names"].asstr()[:])
    source=pycolmap.Reconstruction(initial_run/"vidmap/rec")
    valid=[name for name in names if source.find_image_with_name(name) is not None and source.find_image_with_name(name).has_pose]
    if len(valid)<6: raise ValueError("Not enough initialized cameras for integration test")
    withheld=valid[len(valid)//2]
    model=pycolmap.Reconstruction()
    for index,name in enumerate(names):
        original=source.find_image_with_name(name)
        if original is None: raise ValueError("Missing image record in initializer")
        if original.camera_id not in model.cameras:
            model.add_camera_with_trivial_rig(deepcopy(source.cameras[original.camera_id]))
        image=pycolmap.Image(name=name,image_id=index+1,camera_id=original.camera_id)
        model.add_image_with_trivial_frame(image,*([original.cam_from_world()] if original.has_pose and name!=withheld else []))
        path=out/"inputs"/name
        path.parent.mkdir(parents=True,exist_ok=True)
        path.symlink_to(initial_run/"inputs"/name)
    (out/"initial/sparse").mkdir(parents=True)
    model.write_binary(out/"initial/sparse")
    write_json(out/"run.json",{"method":"RoMa-Omega import integration", "config":{"matcher":"RoMa-Omega","refinement_rounds":5,
                                                               "refinement_coordinates":coordinates}})
    config=Config(dataset="house",root=out/"inputs",output=out/"keystone",shared_camera=True,chunk_layout="sequence")
    scene=read_scene("scene",config.root)
    initial_cameras(out,config,scene)
    refinement(out,config)
    refined=pycolmap.Reconstruction(out/"keystone/sparse")
    lengths=np.array([p.track.length() for p in refined.points3D.values()])
    held=refined.find_image_with_name(withheld)
    result={"images":len(names),"initial_registered":model.num_reg_images(),"final_registered":refined.num_reg_images(),
            "withheld_name":withheld,"withheld_registered":bool(held and held.has_pose),"points":refined.num_points3D(),
            "three_or_more_view_tracks":int((lengths>=3).sum()),"track_length_quantiles":np.percentile(lengths,[0,50,90,100]).tolist() if len(lengths) else [],
            "mean_reprojection_error":refined.compute_mean_reprojection_error(),"matches_sha256":sha256(out/"keystone/house_matches.h5"),
            "five_rounds":json.loads((out/"refinement.json").read_text())["outer_rounds"]==5}
    result["execution_passed"]=result["withheld_registered"] and result["three_or_more_view_tracks"]>0 and result["five_rounds"]
    result["geometry_quality_assessed"]=False
    write_json(out/"integration_check.json",result)
    print(json.dumps(result,indent=2),flush=True)
    if not result["execution_passed"]: raise RuntimeError("Omega import/refinement integration failed")


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--init-run",type=Path,required=True)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--refinement-coordinates",choices=("native","conditioned"),default="native")
    args=cli.parse_args()
    logging.basicConfig(level="INFO",format="%(asctime)s %(levelname)s %(message)s")
    run(args.init_run,args.out,args.refinement_coordinates)
