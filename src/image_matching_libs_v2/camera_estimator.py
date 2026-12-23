import collections

import cv2
import numpy
from scipy.optimize import least_squares


class CameraEstimator:
    """
    Shared focal length and rotation of every camera, from pairwise homographies.

    For a camera which only rotates, H = K * R * K^-1. The principal point is
    assumed in the image centre, and lens distortion is neglected.

    default_focal : relative to the longer image side. Used when images are rotated
                    too little to measure the focal length (e.g. tripod)
    """

    # smaller spread of camera directions (about 3 degrees) does not define the horizon
    MIN_SPREAD = 0.003

    def __init__(self, max_matches=500, default_focal=1.2):
        self.max_matches   = max_matches
        self.default_focal = default_focal

    def forward(self, images):
        """returns focal length [px], and list of 3x3 rotations, world -> camera"""
        centres = [self._centre(image) for image in images]
        size    = max(max(image["data"].shape[1:]) for image in images)
        pairs   = self._collect_pairs(images)

        focal            = self._initial_focal(pairs, centres, size)
        rotations        = self._initial_rotations(pairs, centres, focal)
        focal, rotations = self._refine(pairs, centres, size, focal, rotations)

        return focal, self._level_horizon(rotations)

    @staticmethod
    def intrinsics(focal, centre):
        return numpy.array([
            [focal, 0.0,   centre[0]],
            [0.0,   focal, centre[1]],
            [0.0,   0.0,   1.0]
        ])

    @staticmethod
    def _centre(image):
        height, width = image["data"].shape[1:]
        return 0.5 * (width - 1), 0.5 * (height - 1)

    def _collect_pairs(self, images):
        """list of (a, b, homography, points_a, points_b)"""
        pairs = []

        for a, image in enumerate(images):
            for b, H in image["homography"].items():
                matches = image["matching_keypoints"][b]

                # evenly chosen subset is enough, and keeps refinement fast
                count    = min(len(matches), self.max_matches)
                selected = numpy.linspace(0, len(matches) - 1, count).astype(int)

                points_a = image["keypoints"]["positions"][[matches[i].queryIdx for i in selected]]
                points_b = images[b]["keypoints"]["positions"][[matches[i].trainIdx for i in selected]]

                pairs.append((a, b, H, points_a.astype(numpy.float64), points_b.astype(numpy.float64)))

        return pairs

    def _relative_rotation(self, H, centre_a, centre_b, focal):
        """K^-1 * H * K, it is an exact rotation only for the correct focal length"""
        R = numpy.linalg.inv(self.intrinsics(focal, centre_b)) @ H @ self.intrinsics(focal, centre_a)
        return R / numpy.cbrt(numpy.linalg.det(R))

    def _initial_focal(self, pairs, centres, size):
        """focal length for which the relative rotations are closest to orthogonal"""
        def cost(focal):
            errors = []
            for a, b, H, _, _ in pairs:
                R = self._relative_rotation(H, centres[a], centres[b], focal)
                errors.append(numpy.linalg.norm(R @ R.T - numpy.eye(3)))

            # without rotation every focal length fits, weak prior decides
            prior = abs(numpy.log(focal / (self.default_focal * size)))
            return numpy.median(errors) + 0.01 * prior

        candidates = size * numpy.geomspace(0.3, 10.0, 400)

        return float(min(candidates, key=cost))

    def _initial_rotations(self, pairs, centres, focal):
        """chain relative rotations through the image graph, starting in image 0"""
        neighbours = collections.defaultdict(list)

        for a, b, H, _, _ in pairs:
            U, _, Vt = numpy.linalg.svd(self._relative_rotation(H, centres[a], centres[b], focal))
            neighbours[a].append((b, U @ Vt))
            neighbours[b].append((a, (U @ Vt).T))

        rotations = {0: numpy.eye(3)}
        queue     = collections.deque([0])

        while queue:
            a = queue.popleft()
            for b, R in neighbours[a]:
                if b not in rotations:
                    rotations[b] = R @ rotations[a]
                    queue.append(b)

        if len(rotations) != len(centres):
            raise ValueError("images are not connected")

        return [rotations[n] for n in range(len(centres))]

    def _refine(self, pairs, centres, size, focal, rotations):
        """bundle adjustment, minimize reprojection error of all pairs together"""

        # parameters : log focal change, and rotation vector for all images except the first
        def unpack(params):
            vectors = params[1:].reshape(-1, 3)
            refined = [cv2.Rodrigues(v.copy())[0] @ R for v, R in zip(vectors, rotations[1:])]
            return focal * numpy.exp(params[0]), [rotations[0]] + refined

        def residuals(params):
            f, Rs  = unpack(params)
            result = []

            for a, b, _, points_a, points_b in pairs:
                H = (self.intrinsics(f, centres[b]) @ Rs[b] @ Rs[a].T
                     @ numpy.linalg.inv(self.intrinsics(f, centres[a])))

                projected = points_a @ H[:, :2].T + H[:, 2]
                result.append(projected[:, :2] / projected[:, 2:] - points_b)

            return numpy.concatenate(result).ravel()

        # one weak equation, important only when the matches do not define focal length
        def residuals_with_prior(params):
            prior = numpy.log(focal / (self.default_focal * size)) + params[0]
            return numpy.append(residuals(params), 0.002 * size * prior)

        solution = least_squares(
            residuals_with_prior,
            numpy.zeros(1 + 3 * (len(rotations) - 1)),
            loss="soft_l1",
            f_scale=0.0005 * size,
            x_scale="jac"
        )

        errors = numpy.linalg.norm(residuals(solution.x).reshape(-1, 2), axis=1)
        focal, rotations = unpack(solution.x)

        print("focal length ", round(focal, 1), "px,  median error ", round(numpy.median(errors), 2), "px")

        return focal, rotations

    def _level_horizon(self, rotations):
        """rotate the world, so that camera x axes lie in the horizontal plane"""
        x_axes, y_axes, z_axes = numpy.stack(rotations, axis=1)

        spread, vectors = numpy.linalg.eigh(x_axes.T @ x_axes / len(x_axes))

        if spread[1] > self.MIN_SPREAD:
            down = vectors[:, 0]
            if numpy.sum(y_axes @ down) < 0:
                down = -down
        else:
            # all x axes are the same (tripod, or one column of images), any direction
            # perpendicular to them would fit, so trust the camera
            right = x_axes.mean(axis=0) / numpy.linalg.norm(x_axes.mean(axis=0))
            down  = y_axes.mean(axis=0)
            down  = down - right * (down @ right)
            down  = down / numpy.linalg.norm(down)

        # centre of the panorama is the average view direction, or image 0 for 360 degrees
        forward = z_axes.mean(axis=0)
        forward = forward - down * (forward @ down)
        if numpy.linalg.norm(forward) < 0.05:
            forward = z_axes[0] - down * (z_axes[0] @ down)
        forward = forward / numpy.linalg.norm(forward)

        world = numpy.stack([numpy.cross(down, forward), down, forward])

        return [R @ world.T for R in rotations]
