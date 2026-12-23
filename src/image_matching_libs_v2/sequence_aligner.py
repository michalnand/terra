import cv2
import numpy

from .camera_estimator   import CameraEstimator
from .connect_images     import ConnectImages
from .keypoints_detector import KeypointsDetectorSift


class SequenceAligner:
    """
    Aligns a sequence of photos of one view, where a large part of the image can move.

    Clouds move together, so in two photos they look the same as camera movement. The
    whole sequence is needed to recognize them : clouds go further and further away,
    but the camera only shakes around one position.

        1, in every photo find groups of keypoints with common movement
        2, follow these groups through the sequence, the one which moves least is static
        3, align photos using only static keypoints

    threshold   : accepted alignment error, relative to the longer image side
    static_area : (x0, y0, x1, y1) in <0, 1>, where to look for static objects, for
                  example (0, 0.5, 1, 1) is the lower half. None : whole image
    """

    MAX_GROUPS = 4

    def __init__(self, threshold=0.001, min_matches=30, static_area=None, default_focal=1.2):
        self.threshold     = threshold
        self.min_matches   = min_matches
        self.static_area   = static_area
        self.default_focal = default_focal
        self.detector      = KeypointsDetectorSift(normalize=True)
        self.matcher       = ConnectImages()

    def forward(self, images, reference):
        """returns list of homographies photo -> reference, None where alignment failed"""
        data        = images[reference]["data"]
        self.shape  = data.shape[1:]
        self.size   = max(self.shape)
        target      = self._detect(data)
        count       = len(target["keypoints"]["positions"])

        # for every photo : indices of reference keypoints, and positions in both photos
        matches = {}
        for n in range(len(images)):
            if n != reference:
                matches[n] = self._match(self._detect(images[n]["data"]), target)
                print("photo ", n, "  matches ", len(matches[n][0]))

        static = self._static_keypoints(matches, count)
        print("static keypoints ", numpy.count_nonzero(static))

        result = [None] * len(images)
        result[reference] = numpy.eye(3)
        for n, (indices, points_a, points_b) in matches.items():
            selected  = static[indices]
            result[n] = self._estimate(points_a[selected], points_b[selected])

        return result

    def _detect(self, data):
        if data.shape[1:] != self.shape:
            raise ValueError("photos have different sizes")

        positions, responses, features = self.detector.detect(data)

        if self.static_area is not None:
            height, width = self.shape
            x0, y0, x1, y1 = self.static_area
            x, y   = positions[:, 0] / width, positions[:, 1] / height
            inside = (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)
            positions, features = positions[inside], features[inside]

        return {"keypoints" : {"positions" : positions, "features" : features}}

    def _match(self, image, target):
        matches  = self.matcher.match_features(image, target)
        points_a = image["keypoints"]["positions"][[m.queryIdx for m in matches]].reshape(-1, 2)
        indices  = numpy.array([m.trainIdx for m in matches], dtype=int)

        return indices, points_a, target["keypoints"]["positions"][indices].reshape(-1, 2)

    # --------------------------------------------------------- static keypoints

    def _static_keypoints(self, matches, count):
        """boolean mask of reference keypoints which belong to static objects"""
        groups = {n : self._find_groups(*item, count) for n, item in matches.items()}

        best_cost, best = None, None

        # every group can be the static one, try to follow it in all photos
        for candidate in [members for found in groups.values() for members, _ in found]:
            followed = self._follow(candidate, groups)

            # lost in some photos : penalized, clouds change their shape
            lost     = 1.0 - len(followed) / len(groups)
            movement = numpy.median([move for _, move in followed]) / self.size
            cost     = movement + 0.1 * lost

            if best_cost is None or cost < best_cost:
                best_cost, best = cost, followed

        if best is None:
            return numpy.ones(count, dtype=bool)

        # keypoint has to move together with the group in most photos where it was found
        found  = numpy.zeros(count)
        agreed = numpy.zeros(count)
        for indices, _, _ in matches.values():
            found[numpy.unique(indices)] += 1
        for members, _ in best:
            agreed += members

        return agreed > 0.5 * found

    def _find_groups(self, indices, points_a, points_b, count):
        """list of (mask of reference keypoints, movement in pixels)"""
        groups    = []
        remaining = numpy.arange(len(indices))

        while len(groups) < self.MAX_GROUPS and len(remaining) >= self.min_matches:
            H, inliers = self._ransac(points_a[remaining], points_b[remaining])
            if H is None:
                break

            chosen  = remaining[inliers]
            members = numpy.zeros(count, dtype=bool)
            members[indices[chosen]] = True

            movement = numpy.linalg.norm(points_a[chosen] - points_b[chosen], axis=1)
            groups.append((members, float(numpy.median(movement))))

            remaining = remaining[~inliers]

        return groups

    def _follow(self, candidate, groups):
        """the most similar group from every photo"""
        followed = []
        for found in groups.values():
            common = [numpy.count_nonzero(members & candidate) for members, _ in found]
            if common and max(common) >= self.min_matches // 3:
                followed.append(found[int(numpy.argmax(common))])
        return followed

    # --------------------------------------------------------------- alignment

    def _ransac(self, points_a, points_b):
        H, mask = cv2.findHomography(
            points_a, points_b, cv2.RANSAC, self.threshold * self.size, maxIters=5000, confidence=0.999
        )
        if H is None:
            return None, None

        inliers = mask.ravel().astype(bool)
        if numpy.count_nonzero(inliers) < self.min_matches:
            return None, None

        return H, inliers

    def _estimate(self, points_a, points_b):
        if len(points_a) < self.min_matches:
            return None

        H, inliers = self._ransac(points_a, points_b)
        if H is None:
            return None

        points_a, points_b = points_a[inliers], points_b[inliers]

        # static objects only in a small part of image (shore) : homography would be
        # wrong far from them, camera rotation has less parameters and is stable
        height, width = self.shape
        if cv2.contourArea(cv2.convexHull(points_b)) < 0.4 * width * height:
            H = self._rotation(points_a, points_b)
        H = H / H[2, 2]

        # tripod : if no movement explains matches equally well, do not move the photo
        projected   = cv2.perspectiveTransform(points_a[:, None, :], H)[:, 0, :]
        error_moved = numpy.median(numpy.linalg.norm(projected - points_b, axis=1))
        error_still = numpy.median(numpy.linalg.norm(points_a  - points_b, axis=1))

        return numpy.eye(3) if error_still <= 1.1 * error_moved else H

    def _rotation(self, points_a, points_b):
        """homography of rotating camera, exact focal length is not important here"""
        height, width = self.shape
        K = CameraEstimator.intrinsics(
            self.default_focal * self.size, (0.5 * (width - 1), 0.5 * (height - 1))
        )

        def rays(points):
            result = numpy.column_stack([points, numpy.ones(len(points))]) @ numpy.linalg.inv(K).T
            return result / numpy.linalg.norm(result, axis=1, keepdims=True)

        U, _, Vt = numpy.linalg.svd(rays(points_b).T @ rays(points_a))
        R = U @ numpy.diag([1.0, 1.0, numpy.linalg.det(U @ Vt)]) @ Vt

        return K @ R @ numpy.linalg.inv(K)
