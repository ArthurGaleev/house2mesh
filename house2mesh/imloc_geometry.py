"""Paper-described ImLoc depth estimation with frozen OpenCV cameras.

This is a local implementation, not the authors' unreleased mapping code.
Pixels and K use integer centres; depths are axial Z in the input camera units.
CPU float64 geometry is explicit and independent of the learned matcher device.
"""
import numpy as np


def resized_intrinsics(row, height, width):
    k = np.diag([width / row["width"], height / row["height"], 1.]) @ row["intrinsics_colmap"]
    k[:2, 2] -= .5  # COLMAP half-integer centres -> resized integer centres.
    return k


def normalized_to_pixels(xy, height, width):
    """RoMa grid_sample(align_corners=False) coordinates, including subpixels."""
    return (np.asarray(xy, dtype=np.float64) + 1.) * [width / 2., height / 2.] - .5


def _dot3(a, b):
    """Keep the original three-term reduction order without a 3D temporary."""
    return a[..., 0] * b[..., 0] + a[..., 1] * b[..., 1] + a[..., 2] * b[..., 2]


def _angular(depth, a, t, bearing, derivative=False):
    q = depth[:, None, None] * a + t
    dot = _dot3(q, bearing)
    cross = np.cross(q, bearing)
    sine = np.sqrt(_dot3(cross, cross))
    angle = np.arctan2(sine, dot)
    if not derivative:
        return angle, q[..., 2] > 0
    cross_derivative = np.cross(a, bearing)
    ds = _dot3(cross, cross_derivative) / np.maximum(sine, 1e-30)
    dc = _dot3(a, bearing)
    norm2 = np.maximum(_dot3(q, q), 1e-30)
    jac = (dot * ds - sine * dc) / norm2
    ds2 = (_dot3(cross_derivative, cross_derivative) - ds**2) / np.maximum(sine, 1e-30)
    second = dot * ds2 / norm2 - jac * (2 * _dot3(q, a)) / norm2
    return angle, jac, second


def _refine(depth, a, t, bearing, weights, iterations=20):
    """Positive-depth Newton/Gauss–Newton with backtracking on angular SSE."""
    depth = depth.copy()
    active = np.arange(len(depth))
    for _ in range(iterations):
        current = depth[active]
        angle, jac, second = _angular(current, a, t, bearing, derivative=True)
        cost = np.sum(weights * angle**2, axis=1)
        gauss_newton = np.sum(weights * jac**2, axis=1)
        hessian = np.sum(weights * (jac**2 + angle * second), axis=1)
        hessian = np.where(hessian > .01 * gauss_newton, hessian, gauss_newton)
        gradient = np.sum(weights * angle * jac, axis=1)
        step = -gradient / np.maximum(hessian, 1e-30)
        step = np.clip(step, -.8 * current, 4. * current)
        pending = np.flatnonzero((np.abs(step) > 1e-8 * current) & (hessian > 0))
        accepted = np.zeros(len(active), bool)
        for _ in range(10):
            if not len(pending):
                break
            candidate = current[pending] + step[pending]
            new_angle, positive = _angular(candidate, a[pending], t[pending], bearing[pending])
            w = weights[pending]
            new_cost = np.sum(w * new_angle**2, axis=1)
            good = (new_cost <= cost[pending]) & np.all(positive | (w == 0), axis=1)
            depth[active[pending[good]]] = candidate[good]
            accepted[pending[good]] = True
            pending = pending[~good]
            step[pending] *= .5
        if not accepted.any():
            break
        # Pixels are independent. A converged pixel or a failed line search
        # would repeat exactly the same calculation at its unchanged depth.
        if not accepted.all():
            active, a, t, bearing, weights = (x[accepted] for x in (active, a, t, bearing, weights))
    return depth


def triangulate_pixels(pixels, intrinsics, world_to_camera, source_intrinsics,
                       source_world_to_camera, matches, confidence,
                       confidence_threshold=.05, angular_threshold_degrees=2.,
                       minimum_inliers=4, tile_size=8192):
    """Exhaustive one-match hypotheses, then confidence-weighted angular refinement.

    `matches` is N x S x 2 target pixel coordinates and confidence is N x S.
    Only source views count as inliers. Invalid/missing depth is exactly zero.
    Tie-breaks use the smaller confidence-weighted truncated angular SSE.
    No source depth, monocular prior, metric range or camera adjustment is used.
    """
    pixels = np.asarray(pixels, np.float64)
    matches = np.asarray(matches)
    confidence = np.asarray(confidence)
    n, views = confidence.shape
    if pixels.shape != (n, 2) or matches.shape != (n, views, 2):
        raise ValueError("Inconsistent dense correspondence shapes")
    if minimum_inliers < 2 or tile_size < 1 or angular_threshold_degrees <= 0:
        raise ValueError("Invalid triangulation settings")
    depth = np.zeros(n, np.float64)
    counts = np.zeros(n, np.uint16)
    rms = np.zeros(n, np.float32)
    if views < minimum_inliers:
        return depth, counts, rms
    relative = np.asarray(source_world_to_camera, np.float64) @ np.linalg.inv(world_to_camera)
    # Reject translation indistinguishable from floating-point cancellation.
    # The tolerance scales with the input translations, not metres or scene size.
    tolerance = 64 * np.finfo(np.float64).eps * (
        np.linalg.norm(np.asarray(source_world_to_camera)[:, :3, 3], axis=1)
        + np.linalg.norm(np.asarray(world_to_camera)[:3, 3]))
    observable = np.linalg.norm(relative[:, :3, 3], axis=1) > tolerance
    inverse_k = np.linalg.inv(source_intrinsics)
    ray_k = np.linalg.inv(intrinsics)
    threshold = np.radians(angular_threshold_degrees)
    for start in range(0, n, tile_size):
        stop = min(start + tile_size, n)
        rays = np.column_stack([pixels[start:stop], np.ones(stop - start)]) @ ray_k.T
        # Axial Z parameterization requires the reference ray's third coordinate 1.
        rays /= rays[:, 2:3]
        a = np.einsum("sij,nj->nsi", relative[:, :3, :3], rays)
        t = np.broadcast_to(relative[None, :, :3, 3], a.shape)
        xy = matches[start:stop].astype(np.float64)
        valid = np.isfinite(xy).all(axis=-1) & np.isfinite(confidence[start:stop])
        valid &= confidence[start:stop] >= confidence_threshold
        valid &= observable[None, :]
        xy = np.nan_to_num(xy)
        bearing = np.einsum("sij,nsj->nsi", inverse_k,
                            np.concatenate([xy, np.ones((*xy.shape[:2], 1))], axis=-1))
        bearing /= np.maximum(np.sqrt(_dot3(bearing, bearing)), 1e-30)[..., None]
        weights = np.where(valid, confidence[start:stop], 0.).astype(np.float64)
        aa, at, tt = _dot3(a, a), _dot3(a, t), _dot3(t, t)
        ab, tb = _dot3(a, bearing), _dot3(t, bearing)
        # Stationary point of angle(d*a+t, b), exact for the one-DOF hypothesis.
        denominator = ab * at - tb * aa
        stable = np.abs(denominator) > 1e-10 * np.sqrt(tt * aa**3)
        hypotheses = np.divide(tb * at - ab * tt, denominator,
                               out=np.zeros_like(denominator), where=stable)
        possible = valid & stable & np.isfinite(hypotheses) & (hypotheses > 0)
        best = np.zeros(stop - start)
        best_count = np.zeros(stop - start, np.int16)
        best_cost = np.full(stop - start, np.inf)
        # Cosine determines support; angular SSE only breaks equal-support ties.
        for j in range(views):
            q = hypotheses[:, j, None, None] * a + t
            cosine = _dot3(q, bearing) / np.maximum(np.sqrt(_dot3(q, q)), 1e-30)
            good = valid & (q[..., 2] > 0) & (cosine >= np.cos(threshold))
            count = good.sum(axis=1)
            angle = np.arccos(np.clip(cosine, -1., 1.))
            cost = np.sum(weights * np.minimum(angle, threshold)**2, axis=1)
            improve = possible[:, j] & ((count > best_count) | ((count == best_count) & (cost < best_cost)))
            best[improve], best_count[improve], best_cost[improve] = hypotheses[improve, j], count[improve], cost[improve]
        selected = best_count >= minimum_inliers
        if not selected.any():
            continue
        d, av, tv, bv, wv, vv = (x[selected] for x in (best, a, t, bearing, weights, valid))
        angle, positive = _angular(d, av, tv, bv)
        inliers = vv & positive & (angle <= threshold)
        d = _refine(d, av, tv, bv, wv * inliers)
        angle, positive = _angular(d, av, tv, bv)
        inliers = vv & positive & (angle <= threshold)
        support = inliers.sum(axis=1)
        keep = (support >= minimum_inliers) & np.isfinite(d) & (d > 0)
        ids = np.flatnonzero(selected)[keep] + start
        depth[ids], counts[ids] = d[keep], support[keep]
        weighted = wv[keep] * inliers[keep]
        rms[ids] = np.degrees(np.sqrt(np.sum(weighted * angle[keep]**2, axis=1) / weighted.sum(axis=1)))
    return depth, counts, rms
