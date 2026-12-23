import cv2
import numpy


class ToneMapper:
    """
    HDR -> image for a common display. Large scale brightness differences are
    compressed, local details are preserved. Then black, middle and white points are
    set. Some space is left above the white point, for later editing.

    Everything is computed from the brightest channel of a pixel, so no channel can be
    clipped, and colors are preserved in bright sky too.

    stops      : brightness range (in EV) which remains after compression,
                 larger - more contrast, smaller - more visible shadows
    middle     : wanted brightness of the median pixel, larger - brighter image
    black      : strength of the black point, 0 - shadows stay grey, 1 - the darkest
                 areas are completely black
    white      : brightness of the brightest areas, below 1 leaves space for editing
    contrast   : 0 - none, 1 - strong S curve, darkens shadows and brightens highlights
    saturation : 1 keeps original colors
    """

    def __init__(self, stops=5.0, middle=0.38, black=0.85, white=0.9, contrast=0.0,
                 saturation=0.9, working_size=1000):
        self.stops        = stops
        self.middle       = middle
        self.black        = black
        self.white        = white
        self.contrast     = contrast
        self.saturation   = saturation
        self.working_size = working_size

    def forward(self, light, valid=None):
        """light : linear (H, W, 3) BGR float32, valid : mask, returns values in <0, 1>"""
        brightest = light.max(axis=-1)
        if valid is None:
            valid = numpy.ones(brightest.shape, dtype=bool)

        middle    = max(float(numpy.median(brightest[valid][::16])), 1e-6)
        brightest = numpy.maximum(brightest, 1e-4 * middle)
        log_light = numpy.log(brightest)
        log_light[~valid] = numpy.log(middle)

        base = self._smooth(log_light)
        dark, bright = numpy.percentile(base[valid][::16], [1.0, 99.0])

        # images with small range are not changed
        compression = min(1.0, self.stops * numpy.log(2.0) / max(bright - dark, 1e-6))
        mapped      = numpy.exp((base - bright) * compression + (log_light - base))

        # curve is applied on display brightness, linear light is needed for colors
        mapped = self._apply_levels(mapped ** (1.0 / 2.2), valid) ** 2.2

        # ratio is never above 1, so the result is never above mapped
        result = (light / brightest[..., None]) ** self.saturation * mapped[..., None]
        result[~valid] = 0.0

        return numpy.clip(result, 0.0, 1.0) ** (1.0 / 2.2)

    def _apply_levels(self, image, valid):
        """black, middle and white point, and S curve. Image is display brightness"""
        dark, bright = numpy.percentile(image[valid][::16], [0.2, 99.5])
        dark = self.black * dark

        image = numpy.maximum((image - dark) / max(bright - dark, 1e-6), 0.0)

        # gamma which moves the median towards the middle. Only partially and limited :
        # night has to remain night, and shadows must not be crushed under a bright sky
        median = float(numpy.clip(numpy.median(image[valid][::16]), 0.01, 0.99))
        gamma  = float(numpy.clip(numpy.log(self.middle / self.white) / numpy.log(median), 0.4, 2.5) ** 0.6)
        image  = image ** gamma

        inner = numpy.minimum(image, 1.0)
        image = image + self.contrast * (inner * inner * (3.0 - 2.0 * inner) - inner)

        # the few brightest pixels (sun, lamps) are bent smoothly into the space above white
        space  = max(1.0 - self.white, 1e-3)
        excess = numpy.maximum(image - 1.0, 0.0) * self.white

        return numpy.minimum(image, 1.0) * self.white + space * (1.0 - numpy.exp(-excess / space))

    def _smooth(self, image, radius=0.03, edge=0.4):
        """guided filter : smooth, but keeps strong edges, so there are no halos"""
        height, width = image.shape
        scale = min(1.0, self.working_size / max(height, width))
        size  = (max(1, round(width * scale)), max(1, round(height * scale)))
        small = cv2.resize(image, size, interpolation=cv2.INTER_AREA)

        window = 2 * max(1, int(radius * max(size))) + 1

        def mean(x):
            return cv2.blur(x, (window, window))

        average  = mean(small)
        variance = numpy.maximum(mean(small * small) - average * average, 0.0)

        slope  = variance / (variance + edge * edge)
        offset = average * (1.0 - slope)

        slope  = cv2.resize(mean(slope),  (width, height), interpolation=cv2.INTER_LINEAR)
        offset = cv2.resize(mean(offset), (width, height), interpolation=cv2.INTER_LINEAR)

        return slope * image + offset
