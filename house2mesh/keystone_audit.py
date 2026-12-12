"""Observe native BA/track-filter transitions without modifying solver decisions."""
from contextlib import contextmanager
import logging
from unittest.mock import patch

import numpy as np
import pycolmap

from .inputs import write_json


@contextmanager
def observe_refinement(path):
    original = pycolmap.IncrementalMapper
    records = []
    count = 0

    class ObservedMapper:
        def __init__(self, cache):
            nonlocal count
            count += 1
            self.index = count
            self.mapper = original(cache)
            self.model = None

        def __getattr__(self, name):
            return getattr(self.mapper, name)

        def capture(self, stage):
            model = self.model
            centers = np.array([model.images[i].projection_center() for i in sorted(model.reg_image_ids())])
            lengths = np.array([point.track.length() for point in model.points3D.values()])
            row = {"mapper": self.index, "stage": stage, "registered": model.num_reg_images(),
                   "points": model.num_points3D(), "observations": model.compute_num_observations(),
                   "three_view_tracks": int((lengths >= 3).sum()),
                   "camera_extent": np.ptp(centers, axis=0).tolist() if len(centers) else [],
                   "finite_camera_centers": bool(np.isfinite(centers).all())}
            records.append(row)
            write_json(path, {"policy": "Read-only observations; no solver option, filtering rule or coordinate change",
                              "transitions": records})
            logging.getLogger(__name__).info("Refinement audit: %s", row)

        def begin_reconstruction(self, model):
            self.model = model
            return self.mapper.begin_reconstruction(model)

        def iterative_global_refinement(self, *args, **kwargs):
            self.capture("before_global_refinement")
            result = self.mapper.iterative_global_refinement(*args, **kwargs)
            self.capture("after_global_refinement")
            return result

        def end_reconstruction(self, *args, **kwargs):
            result = self.mapper.end_reconstruction(*args, **kwargs)
            self.capture("end")
            return result

    with patch.object(pycolmap, "IncrementalMapper", ObservedMapper):
        yield
