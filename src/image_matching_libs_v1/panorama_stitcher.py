import cv2
import numpy

from .camera_estimator     import CameraEstimator
from .exposure_compensator import ExposureCompensator
from .multiband_blender    import MultibandBlender
from .projection           import Projection


class PanoramaStitcher:
    """
    Stitches images taken by a camera rotating around (roughly) one point.
    Input is the output of HomographyEstimator.

    projection   : "spherical", "cylindrical" or "planar", see Projection
    blend_levels : more levels - wider blending, None - chosen by resolution
    compensator  : ExposureCompensator, None - default settings
    """

    def __init__(self, projection="spherical", blend_levels=None, compensator=None):
        self.projection       = projection
        self.blend_levels     = blend_levels
        self.camera_estimator = CameraEstimator()
        self.compensator      = compensator or ExposureCompensator()

    def forward(self, images):
        """
        returns panorama (H, W, 3) float32, and boolean mask of valid pixels.
        Values are not clipped, they can be above 1.
        """
        focal, rotations = self.camera_estimator.forward(images)

        shapes     = [image["data"].shape[1:] for image in images]
        projection = Projection(self.projection, shapes, focal, rotations)
        print("canvas ", projection.width, "x", projection.height)

        angles = [self._pitch(R) for R in rotations]
        print("camera pitch [deg] ", numpy.round(angles, 1), "  (negative : looking down)")

        self.compensator.fit(images, projection)

        owner = self._find_seams(projection)

        blender = MultibandBlender(projection.width, projection.height, self.blend_levels)
        for idx, image in enumerate(images):
            self._add_image(blender, projection, owner, idx, image["data"])

        valid    = owner >= 0
        panorama = blender.result()
        numpy.maximum(panorama, 0.0, out=panorama)
        panorama[~valid] = 0.0

        return panorama, valid

    @staticmethod
    def _pitch(R):
        """angle of view direction above the horizon"""
        return -numpy.degrees(numpy.arcsin(numpy.clip(R[2, 1], -1.0, 1.0)))

    def _find_seams(self, projection):
        """every pixel belongs to the image where it is furthest from the border, -1 : no image"""
        owner = numpy.full((projection.height, projection.width), -1, dtype=numpy.int16)
        best  = numpy.full(owner.shape, -1.0, dtype=numpy.float32)

        for idx, roi in enumerate(projection.rois):
            x0, y0, x1, y1 = roi
            x, y, inside   = projection.source_map(idx, roi)
            height, width  = projection.shapes[idx]

            # 0 on the image border, 1 in the centre
            distance = numpy.minimum(
                1.0 - numpy.abs(2.0 * x / (width  - 1) - 1.0),
                1.0 - numpy.abs(2.0 * y / (height - 1) - 1.0)
            )

            better = inside & (distance > best[y0:y1, x0:x1])
            best[y0:y1, x0:x1][better]  = distance[better]
            owner[y0:y1, x0:x1][better] = idx

        return owner

    def _add_image(self, blender, projection, owner, idx, data):
        """warp, compensate and blend only the part where the image is really used"""
        used = owner == idx
        rows = numpy.flatnonzero(used.any(axis=1))
        cols = numpy.flatnonzero(used.any(axis=0))
        if len(rows) == 0:
            return

        roi = blender.padded_roi((cols[0], rows[0], cols[-1] + 1, rows[-1] + 1))
        x0, y0, x1, y1 = roi

        x, y, _ = projection.source_map(idx, roi)

        # content is mirrored behind the image border, black would leak into blending
        height, width = data.shape[1:]
        numpy.clip(x, -width,  2 * width,  out=x)
        numpy.clip(y, -height, 2 * height, out=y)

        warped = numpy.empty(x.shape + (3,), dtype=numpy.float32)
        for channel in range(3):
            warped[..., channel] = cv2.remap(
                data[channel], x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT
            )

        self.compensator.apply(warped, x, y, idx, (height, width))
        del x, y        # large arrays, not needed for blending

        # roi can be slightly larger than canvas
        mask = numpy.zeros(warped.shape[:2], dtype=numpy.float32)
        part = used[y0:y1, x0:x1]
        mask[:part.shape[0], :part.shape[1]] = part

        blender.add(warped, mask, roi)
