"""Explicit, matcher-independent coordinates for the pinned native CPU refiner.

Each verified component is expressed at its first registered camera, with median
distance from that camera equal to one. The inverse similarity restores the
original coordinate convention afterward. No observations or solver settings are
changed. Like the native round override, the scoped hook is for one solver call
per process, not concurrent solver calls in threads.
"""
from unittest.mock import patch

import numpy as np
import pycolmap


def component_transform(model, image_ids):
    registered=sorted(set(image_ids)&set(model.reg_image_ids()))
    if len(registered)<2:
        return None,{"status":"insufficient_initial_poses","registered":registered}
    first=model.images[registered[0]].cam_from_world()
    center=first.inverse().translation
    distances=np.array([np.linalg.norm(model.images[i].projection_center()-center) for i in registered[1:]])
    if not np.isfinite(distances).all():
        raise ValueError("Nonfinite camera baseline before refinement")
    positive=distances[distances>0]
    if not len(positive):
        return None,{"status":"zero_initial_baseline","registered":registered}
    baseline=float(np.median(positive))
    transform=pycolmap.Sim3d(1.0/baseline,first.rotation,first.translation/baseline)
    return transform,{"status":"conditioned","anchor_image_id":registered[0],
                      "initial_baseline":baseline,"scale":float(transform.scale),
                      "conditioned_from_input":transform.matrix().tolist(),
                      "input_from_conditioned":transform.inverse().matrix().tolist()}


def transform_component(model,graph,image_ids,transform,native):
    component,_=native.component_model(model,graph,set(image_ids))
    component.transform(transform)
    if component is not model:
        native.copy_component(model,component,set(image_ids))


def refine_scene(predictions,matches,camera_model="PINHOLE",shared_camera=False,refine_principal_point=None):
    from keystone import refinement as native
    original=native.refine
    audit={"mode":"conditioned","rule":"first registered camera; median positive anchor distance = 1",
           "restored_input_coordinates":False,"components":[]}

    def in_coordinates(model,graph,**kwargs):
        transforms=[]
        for image_ids in sorted(native.connected_components(graph),key=lambda ids:min(ids)):
            transform,record=component_transform(model,image_ids)
            record["image_ids"]=sorted(image_ids)
            audit["components"].append(record)
            if transform is not None:
                transform_component(model,graph,image_ids,transform,native)
                transforms.append((image_ids,transform))
        try:
            return original(model,graph,**kwargs)
        finally:
            for image_ids,transform in transforms:
                transform_component(model,graph,image_ids,transform.inverse(),native)
            audit["restored_input_coordinates"]=True

    with patch.object(native,"refine",in_coordinates):
        model,report=native.refine_scene(predictions,matches,camera_model,shared_camera,refine_principal_point)
    report["coordinate_conditioning"]=audit
    return model,report
