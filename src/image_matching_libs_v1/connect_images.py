import cv2
import networkx
import numpy


class ConnectImages:
    """
    Matches all image pairs, and keeps the strongest connections (maximum spanning tree).

    Strength is the number of matches which agree with one homography. Images without
    overlap can have many random matches, but these do not agree with each other.
    """

    def __init__(self, ratio=0.75, min_matches=30, threshold=0.002):
        self.ratio       = ratio
        self.min_matches = min_matches
        self.threshold   = threshold    # relative to the longer image side

    def forward(self, images):
        num_images = len(images)

        graph = networkx.Graph()
        graph.add_nodes_from(range(num_images))

        for a in range(num_images):
            for b in range(a + 1, num_images):
                matches = self.match_features(images[a], images[b])
                inliers = self._count_inliers(images[a], images[b], matches)
                print("matching images [", a, b, "]   match count ", len(matches), "  inliers ", inliers)

                if inliers >= self.min_matches:
                    graph.add_edge(a, b, weight=inliers, matches=matches)

        if not networkx.is_connected(graph):
            groups = [sorted(group) for group in networkx.connected_components(graph)]
            raise ValueError("images are not connected, groups : " + str(groups))

        for n in range(num_images):
            images[n]["matching_keypoints"] = {}

        tree = networkx.maximum_spanning_tree(graph, weight="weight")

        # matches were computed from lower to higher index
        for a, b, data in tree.edges(data=True):
            a, b = min(a, b), max(a, b)
            images[a]["matching_keypoints"][b] = data["matches"]

        return images

    def _count_inliers(self, image_a, image_b, matches):
        if len(matches) < self.min_matches:
            return 0

        points_a = image_a["keypoints"]["positions"][[m.queryIdx for m in matches]]
        points_b = image_b["keypoints"]["positions"][[m.trainIdx for m in matches]]

        threshold = self.threshold * max(image_b["data"].shape[1:])
        H, mask   = cv2.findHomography(points_a, points_b, cv2.RANSAC, threshold, maxIters=2000)

        return 0 if H is None else int(numpy.count_nonzero(mask))

    def match_features(self, image_a, image_b):
        matcher = cv2.BFMatcher(cv2.NORM_L2, crossCheck=False)

        pairs = matcher.knnMatch(
            image_a["keypoints"]["features"], image_b["keypoints"]["features"], k=2
        )

        return [
            pair[0] for pair in pairs
            if len(pair) == 2 and pair[0].distance < self.ratio * pair[1].distance
        ]
