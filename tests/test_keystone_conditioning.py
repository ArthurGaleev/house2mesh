"""Coordinate conditioning must preserve geometry, components and failure state."""
from copy import deepcopy
import unittest
from unittest.mock import patch

import numpy as np
import pycolmap

from house2mesh.keystone_conditioning import component_transform, transform_component, refine_scene
from keystone import refinement as native


def fixture():
    model=pycolmap.Reconstruction()
    model.add_camera_with_trivial_rig(pycolmap.Camera(camera_id=1,model="PINHOLE",width=100,height=80,params=[90,90,50,40]))
    centers={1:[5,1,0],2:[6,1,0],3:[7,1,0],4:[100,20,0],5:[101,20,0],7:[2000,0,0]}
    graph=pycolmap.CorrespondenceGraph()
    for i in range(1,8):
        image=pycolmap.Image(name=f"{i}.png",image_id=i,camera_id=1,keypoints=np.array([[50.,40.]]))
        pose=[pycolmap.Rigid3d(pycolmap.Rotation3d(),-np.asarray(centers[i],dtype=float))] if i in centers else []
        model.add_image_with_trivial_frame(image,*pose)
        graph.add_image(i,1)
    for a,b in ((1,2),(2,3),(4,5),(5,6)):
        geometry=pycolmap.TwoViewGeometry()
        geometry.config=pycolmap.TwoViewGeometryConfiguration.UNCALIBRATED
        geometry.inlier_matches=np.array([[0,0]],dtype=np.uint32)
        graph.add_two_view_geometry(a,b,geometry)
    graph.finalize()
    for xyz,ids in (([6,1,4],(1,2,3)),([100.5,20,10],(4,5))):
        model.add_point3D(xyz,pycolmap.Track([pycolmap.TrackElement(i,0) for i in ids]))
    return model,graph


def points(model):
    return {tuple(sorted((e.image_id,e.point2D_idx) for e in p.track.elements)):p.xyz.copy() for p in model.points3D.values()}


class ConditioningTests(unittest.TestCase):
    def test_component_roundtrip_preserves_projections_and_missing_poses(self):
        model,graph=fixture()
        before=deepcopy(model)
        transforms=[]
        for ids in native.connected_components(graph):
            transform,audit=component_transform(model,ids)
            self.assertEqual(audit['status'],'conditioned')
            transforms.append((ids,transform))
            transform_component(model,graph,ids,transform,native)
            np.testing.assert_allclose(model.images[audit['anchor_image_id']].projection_center(),0,atol=1e-12)
            # Every retained point must project to the same pixels in every image.
            for track,xyz in points(model).items():
                old_xyz=points(before)[track]
                for image_id,_ in track:
                    a=model.images[image_id].cam_from_world()*xyz
                    b=before.images[image_id].cam_from_world()*old_xyz
                    np.testing.assert_allclose(model.cameras[1].img_from_cam(a),before.cameras[1].img_from_cam(b),atol=1e-10)
        self.assertFalse(model.images[6].has_pose)
        np.testing.assert_array_equal(model.images[7].cam_from_world().matrix(),before.images[7].cam_from_world().matrix())
        for ids,transform in transforms:
            transform_component(model,graph,ids,transform.inverse(),native)
        for i in before.reg_image_ids():
            np.testing.assert_allclose(model.images[i].cam_from_world().matrix(),before.images[i].cam_from_world().matrix(),atol=1e-12)
        for key,xyz in points(before).items():
            np.testing.assert_allclose(points(model)[key],xyz,atol=1e-12)
        np.testing.assert_array_equal(model.cameras[1].params,before.cameras[1].params)

    def test_canonical_coordinates_ignore_input_similarity(self):
        for scale in (1e-6,1e6):
            reference,graph=fixture()
            altered=deepcopy(reference)
            altered.transform(pycolmap.Sim3d(scale,pycolmap.Rotation3d([.2,-.3,.1]),[31.,-22.,17.]))
            for ids in native.connected_components(graph):
                for model in (reference,altered):
                    transform,_=component_transform(model,ids)
                    transform_component(model,graph,ids,transform,native)
            for i in (1,2,3,4,5):
                np.testing.assert_allclose(altered.images[i].cam_from_world().matrix(),reference.images[i].cam_from_world().matrix(),atol=2e-8)
            for key,xyz in points(reference).items():
                np.testing.assert_allclose(points(altered)[key],xyz,atol=2e-8)

    def test_no_baseline_is_reported_without_inventing_one(self):
        model,_=fixture()
        transform,report=component_transform(model,{1,6})
        self.assertIsNone(transform)
        self.assertEqual(report['status'],'insufficient_initial_poses')
        model.frames[model.images[2].frame_id].set_cam_from_world(1,model.images[1].cam_from_world())
        transform,report=component_transform(model,{1,2})
        self.assertIsNone(transform)
        self.assertEqual(report['status'],'zero_initial_baseline')

    def test_failure_restores_input_coordinates_and_native_hook(self):
        model,graph=fixture()
        before=deepcopy(model)
        original=native.refine
        def fail(*args,**kwargs):
            np.testing.assert_allclose(model.images[1].projection_center(),0,atol=1e-12)
            raise RuntimeError('test solver failure')
        with patch.object(native,'build_reconstruction',return_value=(model,graph,{})),patch.object(native,'refine',fail):
            with self.assertRaisesRegex(RuntimeError,'test solver failure'):
                refine_scene({}, {})
            self.assertIs(native.refine,fail)
        self.assertIs(native.refine,original)
        for i in before.reg_image_ids():
            np.testing.assert_allclose(model.images[i].cam_from_world().matrix(),before.images[i].cam_from_world().matrix(),atol=1e-12)


if __name__=='__main__': unittest.main()
