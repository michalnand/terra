import collections

import cv2
import numpy

from .connect_images       import ConnectImages
from .homography_estimator import HomographyEstimator
from .keypoints_detector   import KeypointsDetectorSift


class StackAligner:
    """
    Aligns photos of the same view (exposure bracketing) to one reference photo.
    Homographies are used directly, focal length and rotations are not needed,
    so it works for both tripod and handheld photos.
    """

    def __init__(self):
        self.detector   = KeypointsDetectorSift(normalize=True)
        self.connector  = ConnectImages()
        self.homography = HomographyEstimator()

    def forward(self, images):
        """returns index of the reference image, and homographies image -> reference"""
        shapes = set(image["data"].shape for image in images)
        if len(shapes) != 1:
            raise ValueError("images in one stack have different sizes " + str(shapes))

        # shallow copies, keypoints are not added into the original images
        images = [dict(image) for image in images]

        # photo with the middle exposure, it is the same one in all stacks of a panorama
        brightness = [image["data"][:, ::4, ::4].mean() for image in images]
        reference  = int(numpy.argsort(brightness)[len(images) // 2])

        if len(images) == 1:
            return reference, [numpy.eye(3)]

        images = self.detector.forward(images)
        images = self.connector.forward(images)
        images = self.homography.forward(images)

        return reference, self._chain(images, reference)

    def _chain(self, images, reference):
        """compose homographies through the image graph"""
        neighbours = collections.defaultdict(list)

        for a, image in enumerate(images):
            for b in image["homography"]:
                H = self._simplify(images, a, b)
                neighbours[b].append((a, H))
                neighbours[a].append((b, numpy.linalg.inv(H)))

        result = {reference: numpy.eye(3)}
        queue  = collections.deque([reference])

        while queue:
            b = queue.popleft()
            for a, H in neighbours[b]:
                if a not in result:
                    result[a] = result[b] @ H
                    queue.append(a)

        return [result[n] / result[n][2, 2] for n in range(len(images))]

    def _simplify(self, images, a, b):
        """tripod : if no movement explains matches equally well, do not move the image"""
        H       = images[a]["homography"][b]
        matches = images[a]["matching_keypoints"][b]

        points_a = images[a]["keypoints"]["positions"][[m.queryIdx for m in matches]]
        points_b = images[b]["keypoints"]["positions"][[m.trainIdx for m in matches]]
        moved    = cv2.perspectiveTransform(points_a[:, None, :], H)[:, 0, :]

        error_still = numpy.median(numpy.linalg.norm(points_a - points_b, axis=1))
        error_moved = numpy.median(numpy.linalg.norm(moved    - points_b, axis=1))

        return numpy.eye(3) if error_still <= 1.1 * error_moved else H
