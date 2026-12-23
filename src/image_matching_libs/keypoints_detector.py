import cv2
import numpy


class KeypointsDetectorSift:
    """
    SIFT on a shrunk copy of the image, positions are returned in the
    coordinates of the original image.

    max_pixels    : larger images are shrunk to this size for detection
    max_keypoints : upper limit, the strongest ones are kept evenly over the image
    normalize     : equalize brightness and local contrast first, for images with
                    different exposures and for HDR images
    """

    def __init__(self, max_pixels=2700000, max_keypoints=8000, grid_size=8, normalize=False):
        self.sift          = cv2.SIFT_create(nfeatures=0)
        self.max_pixels    = max_pixels
        self.max_keypoints = max_keypoints
        self.grid_size     = grid_size
        self.normalize     = normalize

    def __call__(self, image: numpy.ndarray):
        return self.detect(image)

    def forward(self, images):
        """adds "keypoints" to all images"""
        for n in range(len(images)):
            positions, responses, features = self.detect(images[n]["data"])

            images[n]["keypoints"] = {
                "positions" : positions,
                "responses" : responses,
                "features"  : features
            }

            print("detecting keypoints ", n, " count ", len(positions))

        return images

    def detect(self, image: numpy.ndarray):
        height, width = image.shape[1:]

        gray = self._to_small_gray(image)

        keypoints, descriptors = self.sift.detectAndCompute(gray, None)

        if len(keypoints) == 0:
            raise ValueError("no keypoints found")

        positions = numpy.array([kp.pt for kp in keypoints], dtype=numpy.float32)
        responses = numpy.array([kp.response for kp in keypoints], dtype=numpy.float32)

        selected  = self._select(positions, responses, gray.shape)
        positions = positions[selected]

        # back to original resolution, pixel centres are at integer coordinates
        scale     = numpy.array([width / gray.shape[1], height / gray.shape[0]], dtype=numpy.float32)
        positions = (positions + 0.5) * scale - 0.5

        return positions, responses[selected], descriptors[selected]

    def _to_small_gray(self, image):
        height, width = image.shape[1:]

        # luminance directly from BGR planes
        gray = 0.114 * image[0] + 0.587 * image[1] + 0.299 * image[2]

        scale = numpy.sqrt(self.max_pixels / (width * height))
        if scale < 1.0:
            size = (int(round(width * scale)), int(round(height * scale)))
            gray = cv2.resize(gray, size, interpolation=cv2.INTER_AREA)

        if self.normalize:
            gray = gray / max(float(numpy.percentile(gray, 99.0)), 1e-6)

        # opencv SIFT accepts only 8 bit input
        gray = numpy.clip(gray * 255.0 + 0.5, 0, 255).astype(numpy.uint8)

        if self.normalize:
            gray = cv2.createCLAHE(clipLimit=4.0, tileGridSize=(8, 8)).apply(gray)

        return gray

    def _select(self, positions, responses, shape):
        """strongest keypoint of every grid cell first, then second strongest ..."""
        if len(positions) <= self.max_keypoints:
            return numpy.arange(len(positions))

        size  = numpy.array([shape[1], shape[0]])
        cells = numpy.clip((positions * self.grid_size / size).astype(int), 0, self.grid_size - 1)
        cells = cells[:, 1] * self.grid_size + cells[:, 0]

        # sorted by cell, and by response inside of cell
        order = numpy.lexsort((-responses, cells))
        _, first, counts = numpy.unique(cells[order], return_index=True, return_counts=True)
        rank  = numpy.arange(len(order)) - numpy.repeat(first, counts)

        return order[numpy.argsort(rank, kind="stable")[:self.max_keypoints]]
