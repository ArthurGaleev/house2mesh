"""Coordinate/uncertainty contracts at the Omega / native VidMap boundary."""
import unittest

import numpy as np
import torch

from house2mesh.vidmap_omega import keyframe_prediction, pixel_match
from vidmap.frontend.tracking.kernels import build_tracks_from_matches, select_lc_matches_from_dense


def identity_prediction(height=32, width=32):
    y, x = torch.meshgrid(torch.arange(height), torch.arange(width), indexing="ij")
    grid = torch.stack((2 * (x + .5) / width - 1, 2 * (y + .5) / height - 1), -1)[None]
    covariance = torch.tensor([[4., 1.], [1., 9.]])
    return {"warp_AB": grid, "confidence_AB": torch.ones(1, height, width, 4),
            "overlap_AB": torch.ones(1, height, width, 1),
            "precision_AB": torch.linalg.inv(covariance).expand(1, height, width, 2, 2)}


class OmegaGeometryTests(unittest.TestCase):
    def test_rectangular_tracking_covariance_and_loop_assignment(self):
        output = pixel_match(identity_prediction(), target_size=(24, 16), source_shape=(16, 24), return_covariance=True)
        y, x = torch.meshgrid(torch.arange(16), torch.arange(24), indexing="ij")
        torch.testing.assert_close(output.matches[0], torch.stack((x + .5, y + .5), -1), atol=3e-6, rtol=0)
        # Anisotropic resize: covariance transforms as J C J^T (including xy).
        expected_covariance = torch.tensor([[2.25, .375], [.375, 2.25]])
        torch.testing.assert_close(output.covariance[0, 7, 12], expected_covariance)
        points = np.array([[3., 4.], [13., 9.], [20., 13.]], dtype=np.float32)
        propagated = build_tracks_from_matches(points, np.ones(3), np.zeros((3, 2, 2)),
            output.matches[0], torch.ones(3), np.zeros((3, 2, 2)), bilinear=True)
        np.testing.assert_allclose(propagated[0], points, atol=3e-6)
        loop = select_lc_matches_from_dense(points, points, output.matches[0], output.certainty[0],
            source_size=(24, 16), target_size=(24, 16), lc_match_thresh=.05, max_error=.01)
        np.testing.assert_array_equal(loop["matches0"], np.arange(3))

    def test_keyframe_coordinates_at_original_resolution(self):
        output = pixel_match(identity_prediction(), target_size=(1920, 1440))
        points = torch.tensor([[200., 100.], [800.25, 710.5], [1700., 1200.]])
        moved, scores, visible = keyframe_prediction(points, output.matches[0], output.certainty[0], (1920, 1440), .05)
        torch.testing.assert_close(moved, points, atol=.0002, rtol=0)
        self.assertTrue(visible.all())
        self.assertTrue((scores == 1).all())

    def test_coarse_output_cannot_silently_pass_as_full(self):
        raw = identity_prediction()
        raw["confidence_AB"] = raw["confidence_AB"][..., :1]
        with self.assertRaises(ValueError):
            pixel_match(raw, target_size=(32, 32))


if __name__ == "__main__":
    unittest.main()
