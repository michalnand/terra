import numpy

from .camera_estimator import CameraEstimator


class Projection:
    """
    Mapping between the panorama canvas and source images.

    kind : "spherical"   - natural size of foreground, any field of view
           "cylindrical" - vertical lines are not shortened, but everything far above or
                           below the horizon is stretched, only for small vertical view
           "planar"      - straight lines stay straight, only for narrow views

    Canvas point (u, v) belongs to the ray
        (hx(u) * c(v),  s(v),  hz(u) * c(v))
    u depends only on column and v only on row, so no large array of rays is needed.
    """

    KINDS = ("cylindrical", "spherical", "planar")

    MAX_CANVAS_PIXELS = 1000000000

    def __init__(self, kind, shapes, focal, rotations):
        """shapes : list of (height, width) of source images"""
        if kind not in self.KINDS:
            raise ValueError("unknown projection " + str(kind))

        self.kind    = kind
        self.shapes  = shapes
        self.scale   = focal        # keeps original resolution in the image centres

        # ray -> source pixel
        self.matrices = [
            CameraEstimator.intrinsics(focal, (0.5 * (w - 1), 0.5 * (h - 1))) @ R
            for (h, w), R in zip(shapes, rotations)
        ]

        # (u_min, v_min, u_max, v_max) of every image
        bounds = numpy.array([self._image_bounds(n) for n in range(len(shapes))])

        self.origin = bounds[:, :2].min(axis=0)
        extent      = (bounds[:, 2:].max(axis=0) - self.origin) * self.scale
        self.width  = int(numpy.ceil(extent[0])) + 1
        self.height = int(numpy.ceil(extent[1])) + 1

        if self.width * self.height > self.MAX_CANVAS_PIXELS:
            raise ValueError("canvas too large for " + kind + " projection, try spherical")

        # (x0, y0, x1, y1) of every image in canvas pixels
        self.rois = []
        for bound in bounds:
            x0, y0 = numpy.floor((bound[:2] - self.origin) * self.scale).astype(int)
            x1, y1 = numpy.ceil((bound[2:] - self.origin) * self.scale).astype(int) + 1
            self.rois.append((x0, y0, min(x1, self.width), min(y1, self.height)))

    def source_map(self, idx, roi, step=1):
        """
        For canvas pixels in roi returns float32 x, y in image idx, and boolean
        mask of pixels which are inside the image. Only every step-th pixel is used.
        """
        x0, y0, x1, y1 = roi

        hx, hz = self._horizontal(self.origin[0] + numpy.arange(x0, x1, step) / self.scale)
        c, s   = self._vertical(self.origin[1] + numpy.arange(y0, y1, step) / self.scale)

        def project(row):
            columns = (row[0] * hx + row[2] * hz).astype(numpy.float32)
            offsets = (row[1] * s).astype(numpy.float32)
            return columns[None, :] * c.astype(numpy.float32)[:, None] + offsets[:, None]

        x, y, z = [project(row) for row in self.matrices[idx]]

        in_front = z > 1e-6
        z        = numpy.maximum(z, 1e-6)
        x, y     = x / z, y / z

        height, width = self.shapes[idx]
        inside = in_front & (x >= 0) & (x <= width - 1) & (y >= 0) & (y <= height - 1)

        return x, y, inside

    def _horizontal(self, u):
        if self.kind == "planar":
            return u, numpy.ones_like(u)
        return numpy.sin(u), numpy.cos(u)

    def _vertical(self, v):
        if self.kind == "spherical":
            return numpy.cos(v), numpy.sin(v)
        return numpy.ones_like(v), v

    def _rays_to_canvas(self, rays):
        x, y, z = rays.T

        if self.kind == "planar":
            if numpy.any(z < 0.05):
                raise ValueError("field of view too wide for planar projection")
            return x / z, y / z

        radius = numpy.maximum(numpy.hypot(x, z), 1e-9)
        if self.kind == "cylindrical":
            return numpy.arctan2(x, z), y / radius
        return numpy.arctan2(x, z), numpy.arctan2(y, radius)

    def _image_bounds(self, idx, count=200):
        """whole image border has to be projected, straight edges become curves"""
        height, width = self.shapes[idx]

        t = numpy.linspace(0.0, 1.0, count)
        border = numpy.concatenate([
            numpy.stack([t, 0 * t], axis=1), numpy.stack([t, 0 * t + 1], axis=1),
            numpy.stack([0 * t, t], axis=1), numpy.stack([0 * t + 1, t], axis=1)
        ]) * [width - 1, height - 1]

        pixels = numpy.column_stack([border, numpy.ones(len(border))])
        u, v   = self._rays_to_canvas(pixels @ numpy.linalg.inv(self.matrices[idx]).T)

        u_min, v_min, u_max, v_max = u.min(), v.min(), u.max(), v.max()

        # image looking straight up or down covers all directions
        if self.kind == "spherical":
            for sign in (-1.0, 1.0):
                x, y, z = self.matrices[idx][:, 1] * sign
                if z > 0 and 0 <= x / z <= width - 1 and 0 <= y / z <= height - 1:
                    u_min, u_max = -numpy.pi, numpy.pi
                    v_min = min(v_min, sign * numpy.pi / 2)
                    v_max = max(v_max, sign * numpy.pi / 2)

        return u_min, v_min, u_max, v_max
