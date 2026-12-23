import cv2
import numpy

from .sequence_aligner import SequenceAligner
from .warping          import warp_to_reference


class AverageBlender:
    """
    Aligns and averages many photos of the same view : smooth water and clouds like from
    a long exposure with ND filter. Noise is lower too.

    Photos are processed one by one, so with ImagesLoader(lazy=True) memory does not
    depend on their count.

    align       : False for a perfectly stable tripod, faster
    crop        : cut borders which are not covered by all photos
    static_area : where to look for static objects, see SequenceAligner
    """

    def __init__(self, align=True, crop=True, static_area=None):
        self.aligner = SequenceAligner(static_area=static_area) if align else None
        self.crop    = crop

    def forward(self, images):
        """returns averaged image (H, W, 3) float32, the same encoding as input"""
        count = len(images)
        if count == 0:
            raise ValueError("no images")

        # photo in the middle of the sequence, the camera has moved the least from there
        reference = count // 2

        if self.aligner is None:
            homographies = [numpy.eye(3)] * count
        else:
            homographies = self.aligner.forward(images, reference)

        light = None
        used  = []

        for n, H in enumerate(homographies):
            if H is None:
                print("photo ", n, " skipped, it can not be aligned")
                continue

            data = images[n]["data"]

            if light is None:
                shape   = data.shape
                light   = numpy.zeros(shape, dtype=numpy.float32)
                weights = numpy.zeros(shape[1:], dtype=numpy.float32)

            if data.shape != shape:
                raise ValueError("photo " + str(n) + " has different size " + str(data.shape))

            print("averaging ", n, "  moved by ", round(self._movement(H, shape), 1), "px")

            pixels, inside = warp_to_reference(data, H)

            # light has to be averaged, not encoded pixels, as in a real long exposure
            for channel in range(len(pixels)):
                light[channel] += self._to_linear(pixels[channel]) * inside

            weights += inside
            used.append(H)

        print("averaged ", len(used), "/", count, " photos")

        light /= numpy.maximum(weights, 1e-6)
        result = numpy.stack([self._from_linear(channel) for channel in light], axis=-1)

        if self.crop:
            x0, y0, x1, y1 = self._common_area(used, shape)
            result = numpy.ascontiguousarray(result[y0:y1, x0:x1])

        return result

    @staticmethod
    def _corners(H, shape):
        """top left, top right, bottom right, bottom left"""
        height, width = shape[1:]
        corners = numpy.float64([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]])
        return corners, cv2.perspectiveTransform(corners[:, None, :], H)[:, 0, :]

    def _movement(self, H, shape):
        corners, moved = self._corners(H, shape)
        return float(numpy.linalg.norm(moved - corners, axis=1).max())

    def _common_area(self, homographies, shape):
        """rectangle covered by all photos"""
        height, width = shape[1:]
        moved = numpy.array([self._corners(H, shape)[1] for H in homographies])

        x0 = max(0, int(numpy.ceil(moved[:, [0, 3], 0].max())))
        y0 = max(0, int(numpy.ceil(moved[:, [0, 1], 1].max())))
        x1 = min(width,  int(numpy.floor(moved[:, [1, 2], 0].min())) + 1)
        y1 = min(height, int(numpy.floor(moved[:, [2, 3], 1].min())) + 1)

        if x1 - x0 < width // 2 or y1 - y0 < height // 2:
            print("photos have small common area, borders are not cropped")
            return 0, 0, width, height

        return x0, y0, x1, y1

    @staticmethod
    def _to_linear(z):
        """sRGB curve"""
        return numpy.where(z <= 0.04045, z / 12.92, ((z + 0.055) / 1.055) ** 2.4)

    @staticmethod
    def _from_linear(light):
        return numpy.where(
            light <= 0.0031308, light * 12.92, 1.055 * numpy.maximum(light, 1e-9) ** (1.0 / 2.4) - 0.055
        )
