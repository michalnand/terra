import cv2
import numpy


class ExposureResponse:
    """
    Converts pixel values to linear light, and estimates exposure of every image.

        log(light) = log(srgb_to_linear(z)) + c1*z + c2*z^2 + c3*z^3 - exposure[image]

    The polynomial corrects the tone curve of the camera, it is shared by all images.
    Everything is estimated from the images, EXIF is not needed.
    """

    TERMS = 3

    def __init__(self, low=0.05, high=0.95, samples=3000, working_pixels=300000):
        self.low            = low
        self.high           = high
        self.samples        = samples
        self.working_pixels = working_pixels

        self.curve     = numpy.zeros(self.TERMS)
        self.exposures = []     # for every stack : log exposure of images, 0 for the reference

    def fit(self, stacks):
        """stacks : list of (images, reference, homographies)"""
        offsets  = numpy.cumsum([0] + [len(images) for images, _, _ in stacks])
        n_images = offsets[-1]
        rng      = numpy.random.default_rng(0)

        rows, targets = [], []

        for offset, (images, _, homographies) in zip(offsets, stacks):
            small = [self._warp_small(image["data"], H) for image, H in zip(images, homographies)]

            for a in range(len(images)):
                for b in range(a + 1, len(images)):
                    exposed = [
                        (z.min(axis=-1) > self.low) & (z.max(axis=-1) < self.high)
                        for z in (small[a], small[b])
                    ]
                    selected = numpy.flatnonzero(exposed[0] & exposed[1])
                    if len(selected) < 50:
                        continue
                    selected = rng.choice(selected, min(self.samples, len(selected)), replace=False)

                    z_a = small[a].reshape(-1, 3)[selected].ravel().astype(numpy.float64)
                    z_b = small[b].reshape(-1, 3)[selected].ravel().astype(numpy.float64)

                    block = numpy.zeros((len(z_a), n_images + self.TERMS))
                    block[:, offset + a] =  1.0
                    block[:, offset + b] = -1.0
                    block[:, n_images:]  = self._powers(z_b) - self._powers(z_a)

                    rows.append(block)
                    targets.append(numpy.log(self._srgb_to_linear(z_a)) - numpy.log(self._srgb_to_linear(z_b)))

        solution = numpy.zeros(n_images + self.TERMS)
        if rows:
            solution = self._solve(numpy.concatenate(rows), numpy.concatenate(targets), n_images)

        self.curve     = self._keep_monotonic(solution[n_images:])
        self.exposures = []

        for n, (offset, (images, reference, _)) in enumerate(zip(offsets, stacks)):
            exposures = solution[offset:offset + len(images)]
            exposures = exposures - exposures[reference]
            self.exposures.append(exposures)
            print("stack ", n, "  exposures [EV] ", (exposures / numpy.log(2.0)).round(2))

    def to_linear(self, z):
        """z : float32 array, linear light not divided by exposure"""
        c1, c2, c3 = [float(value) for value in self.curve]
        return self._srgb_to_linear(z) * numpy.exp(z * (c1 + z * (c2 + z * c3)))

    def _solve(self, A, target, n_images, iterations=10, outlier=0.1):
        n_rows = len(A)

        # weak priors : exposures are around zero, and camera curve is close to sRGB
        priors = numpy.eye(A.shape[1])
        priors[:n_images] *= 1e-3 * numpy.sqrt(n_rows)
        priors[n_images:] *= 0.02 * numpy.sqrt(n_rows)

        A       = numpy.concatenate([A, priors])
        target  = numpy.concatenate([target, numpy.zeros(len(priors))])
        weights = numpy.ones(len(A))

        # reweighting suppresses moving objects (Huber loss)
        for _ in range(iterations):
            Aw       = A * weights[:, None]
            solution = numpy.linalg.solve(Aw.T @ A, Aw.T @ target)
            errors   = numpy.abs(A @ solution - target)
            weights[:n_rows] = outlier / numpy.maximum(errors[:n_rows], outlier)

        return solution

    def _keep_monotonic(self, curve):
        """brighter pixel has to mean more light"""
        z = numpy.linspace(0.01, 1.0, 200)
        while True:
            light = numpy.log(self._srgb_to_linear(z)) + self._powers(z) @ curve
            if numpy.all(numpy.diff(light) > 0):
                return curve
            curve = 0.8 * curve

    def _warp_small(self, data, H):
        height, width = data.shape[1:]
        step  = max(1, int(numpy.sqrt(width * height / self.working_pixels)))
        size  = (width // step, height // step)

        small = numpy.stack([cv2.resize(p, size, interpolation=cv2.INTER_AREA) for p in data], axis=-1)

        # original pixel -> small pixel
        sx, sy = size[0] / width, size[1] / height
        S = numpy.array([[sx, 0, 0.5 * sx - 0.5], [0, sy, 0.5 * sy - 0.5], [0, 0, 1]])

        # outside of the image is 0, which is never used as properly exposed
        return cv2.warpPerspective(small, S @ H @ numpy.linalg.inv(S), size)

    @staticmethod
    def _srgb_to_linear(z):
        z = numpy.maximum(z, 1e-4)
        return numpy.where(z <= 0.04045, z / 12.92, ((z + 0.055) / 1.055) ** 2.4)

    @staticmethod
    def _powers(z):
        return numpy.stack([z, z**2, z**3], axis=-1)
