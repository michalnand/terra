import numpy
import cv2


class HomographyEstimator:
    """
    Homography for every connected pair, images[a]["homography"][b] maps a -> b.
    Outliers are removed from images[a]["matching_keypoints"][b].

    threshold : RANSAC threshold relative to the longer image side, so it works
                the same for any resolution (0.002 is 4 px for 2000 px image)
    """

    def __init__(self, threshold=0.002, max_iters=5000, min_inliers=10, min_inlier_ratio=0.25):
        self.threshold        = threshold
        self.max_iters        = max_iters
        self.min_inliers      = min_inliers
        self.min_inlier_ratio = min_inlier_ratio

    def forward(self, images):
        for a in range(len(images)):
            images[a]["homography"] = {}

            for b, matches in images[a]["matching_keypoints"].items():
                H, inliers = self._estimate(images[a], images[b], matches)

                print("homography [", a, b, "]   inliers ", len(inliers), "/", len(matches))

                images[a]["homography"][b]         = H
                images[a]["matching_keypoints"][b] = inliers

        return images

    def _estimate(self, image_a, image_b, matches):
        points_a = image_a["keypoints"]["positions"][[m.queryIdx for m in matches]]
        points_b = image_b["keypoints"]["positions"][[m.trainIdx for m in matches]]

        H, mask = cv2.findHomography(
            points_a,
            points_b,
            cv2.RANSAC,
            self.threshold * max(image_b["data"].shape[1:]),
            maxIters=self.max_iters,
            confidence=0.999
        )

        if H is None:
            raise ValueError("Homography estimation failed")

        inliers = [m for m, valid in zip(matches, mask.ravel()) if valid]

        if len(inliers) < self.min_inliers:
            raise ValueError("Too few homography inliers")

        if len(inliers) < self.min_inlier_ratio * len(matches):
            raise ValueError("Unreliable homography: too few inliers")

        return H / H[2, 2], inliers
