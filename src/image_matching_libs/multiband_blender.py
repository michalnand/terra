import cv2
import numpy


class MultibandBlender:
    """
    Blends images added one by one. Low frequencies are mixed over a wide area
    (smooth sky), details over a narrow one (no ghosts).

    Only the sum is kept in memory, not the individual images.
    """

    def __init__(self, width, height, levels=None):
        # blending width grows with resolution
        if levels is None:
            levels = int(numpy.log2(min(width, height))) - 4

        self.levels = max(0, levels)
        self.width  = width
        self.height = height

        # size divisible by 2^levels, so all pyramid levels fit together
        self.block = 2 ** self.levels
        full_w     = self._round_up(width)
        full_h     = self._round_up(height)

        self.sums    = []
        self.weights = []
        for level in range(self.levels + 1):
            shape = (full_h >> level, full_w >> level)
            self.sums.append(numpy.zeros(shape + (3,), dtype=numpy.float32))
            self.weights.append(numpy.zeros(shape, dtype=numpy.float32))

    def padded_roi(self, roi):
        """area which has to be passed to add(), for image visible in roi"""
        x0, y0, x1, y1 = roi
        margin = 2 * self.block

        return (
            max(0, x0 - margin) // self.block * self.block,
            max(0, y0 - margin) // self.block * self.block,
            min(self._round_up(x1 + margin), self.weights[0].shape[1]),
            min(self._round_up(y1 + margin), self.weights[0].shape[0])
        )

    def add(self, image, mask, roi):
        """image : float32 (H, W, 3), can be overwritten, mask : float32 (H, W), roi : from padded_roi()"""
        x0, y0, x1, y1 = roi

        for level in range(self.levels + 1):
            if level < self.levels:
                smaller = cv2.pyrDown(image)
                band    = cv2.pyrUp(smaller)
                numpy.subtract(image, band, out=band)
            else:
                band    = image

            area = (slice(y0 >> level, y1 >> level), slice(x0 >> level, x1 >> level))
            band *= mask[..., None]
            self.sums[level][area]    += band
            self.weights[level][area] += mask

            if level < self.levels:
                image = smaller
                mask  = cv2.pyrDown(mask)

    def result(self):
        """returns (H, W, 3) float32, the blender can not be used after this"""
        result = None

        while self.sums:
            band = self.sums.pop()
            band /= numpy.maximum(self.weights.pop(), 1e-6)[..., None]
            if result is not None:
                band += cv2.pyrUp(result)
            result = band

        return result[:self.height, :self.width]

    def _round_up(self, value):
        return -(-value // self.block) * self.block
