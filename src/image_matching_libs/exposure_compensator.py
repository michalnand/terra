import cv2
import numpy
from scipy.optimize import lsq_linear


class ExposureCompensator:
    """
    Estimates exposure of every image, and lens vignetting shared by all images.

        log(pixel) = log(scene) + gain[image, channel] - (a*r^2 + b*r^4 + c*r^6)

    r is distance from the image centre, 1 in the corner. In overlapping areas the
    scene is the same, so it cancels out and a linear least squares problem remains.

    Works for gamma encoded and for linear (HDR) data : gamma only multiplies
    the logarithm by a constant.

    dark, saturated : pixels outside of this range are not used for estimation,
                      for HDR images set saturated=numpy.inf
    """

    VIGNETTING_TERMS = 3

    def __init__(self, dark=0.02, saturated=0.97, samples=1000, working_pixels=500000):
        self.dark           = dark
        self.saturated      = saturated
        self.samples        = samples
        self.working_pixels = working_pixels

        self.gains      = None      # log gains (images, channels)
        self.vignetting = None      # a, b, c

    def fit(self, images, projection):
        colors, radii, valid = self._warp_small(images, projection)

        n_images, n_channels = len(images), colors[0].shape[-1]
        n_gains = n_images * n_channels
        rng     = numpy.random.default_rng(0)

        rows, targets = [], []

        for a in range(n_images):
            for b in range(a + 1, n_images):
                overlap = numpy.flatnonzero(valid[a] & valid[b])
                if len(overlap) < 50:
                    continue

                selected = rng.choice(overlap, min(self.samples, len(overlap)), replace=False)

                difference = (numpy.log(colors[a].reshape(-1, n_channels)[selected])
                              - numpy.log(colors[b].reshape(-1, n_channels)[selected]))
                falloff    = self._powers(radii[b].ravel()[selected]) - self._powers(radii[a].ravel()[selected])

                for channel in range(n_channels):
                    block = numpy.zeros((len(selected), n_gains + self.VIGNETTING_TERMS))
                    block[:, a * n_channels + channel] =  1.0
                    block[:, b * n_channels + channel] = -1.0
                    block[:, n_gains:] = falloff
                    rows.append(block)
                    targets.append(difference[:, channel])

        solution = numpy.zeros(n_gains + self.VIGNETTING_TERMS)
        if rows:
            solution = self._solve(numpy.concatenate(rows), numpy.concatenate(targets), n_images, n_channels)

        self.gains      = solution[:n_gains].reshape(n_images, n_channels)
        self.vignetting = solution[n_gains:]

        print("exposure gains   ", numpy.exp(self.gains.mean(axis=1)).round(3))
        print("corner brightness", round(float(numpy.exp(-self.vignetting.sum())), 3))

    def apply(self, warped, x, y, idx, shape):
        """corrects warped in place, float32 (H, W, C), x, y : source position of every pixel"""
        r2 = self._radius(x, y, shape) ** 2
        numpy.minimum(r2, 1.0, out=r2)

        a, b, c    = [float(value) for value in self.vignetting]
        correction = numpy.exp(r2 * (a + r2 * (b + r2 * c)))

        for channel, gain in enumerate(self.gains[idx]):
            warped[..., channel] *= correction * float(numpy.exp(-gain))

    def _solve(self, A, target, n_images, n_channels, iterations=8, outlier=0.05):
        n_gains = n_images * n_channels
        n_rows  = len(A)

        # weak priors : average gain is one, vignetting is small
        priors = numpy.zeros((n_channels + self.VIGNETTING_TERMS, A.shape[1]))
        for channel in range(n_channels):
            priors[channel, channel:n_gains:n_channels] = 1.0
        priors[n_channels:, n_gains:] = 0.01 * numpy.sqrt(n_rows) * numpy.eye(self.VIGNETTING_TERMS)

        A      = numpy.concatenate([A, priors])
        target = numpy.concatenate([target, numpy.zeros(len(priors))])

        # vignetting terms can not be negative, brightness never grows towards corners
        lower = numpy.full(A.shape[1], -numpy.inf)
        lower[n_gains:] = 0.0

        # reweighting suppresses moving objects and parallax (Huber loss)
        weights = numpy.ones(len(A))
        for _ in range(iterations):
            w        = numpy.sqrt(weights)
            solution = lsq_linear(A * w[:, None], target * w, bounds=(lower, numpy.inf)).x
            errors   = numpy.abs(A @ solution - target)
            weights[:n_rows] = outlier / numpy.maximum(errors[:n_rows], outlier)

        return solution

    def _warp_small(self, images, projection):
        """small warped images are enough, exposure and vignetting are smooth"""
        roi  = (0, 0, projection.width, projection.height)
        step = max(1, int(numpy.sqrt(projection.width * projection.height / self.working_pixels)))

        colors, radii, valid = [], [], []

        for idx, image in enumerate(images):
            height, width = image["data"].shape[1:]
            x, y, inside  = projection.source_map(idx, roi, step)

            small = numpy.stack([
                cv2.resize(plane, (max(1, width // step), max(1, height // step)), interpolation=cv2.INTER_AREA)
                for plane in image["data"]
            ], axis=-1)
            small = cv2.GaussianBlur(small, (0, 0), 1.5)

            color = cv2.remap(
                small,
                (x + 0.5) * (small.shape[1] / width)  - 0.5,
                (y + 0.5) * (small.shape[0] / height) - 0.5,
                cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE
            )

            usable = (color.min(axis=-1) > self.dark) & (color.max(axis=-1) < self.saturated)

            colors.append(numpy.maximum(color, 1e-6))
            radii.append(self._radius(x, y, (height, width)))
            valid.append(inside & usable)

        return colors, radii, valid

    @staticmethod
    def _radius(x, y, shape):
        height, width = shape
        cx, cy = 0.5 * (width - 1), 0.5 * (height - 1)
        return numpy.hypot(x - cx, y - cy) / float(numpy.hypot(cx, cy))

    @staticmethod
    def _powers(r):
        return numpy.stack([r**2, r**4, r**6], axis=-1)
