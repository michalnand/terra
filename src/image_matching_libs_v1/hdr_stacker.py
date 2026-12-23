import cv2
import numpy

from .exposure_response import ExposureResponse
from .guided_filter     import guided_filter
from .stack_aligner     import StackAligner
from .warping           import warp_to_reference


class HdrStacker:
    """
    Merges exposure bracketing into HDR images.

    stack_size  : number of photos in one stack, photos of one stack have to follow
                  each other (sorted by file name). None : all images are one stack
    low, high   : range of pixel values used for exposure estimation, pixels above
                  high are clipped, and never used when another photo is better
    blur        : smoothing of exposure scores, relative to the longer image side
    edge        : scores are not smoothed across edges stronger than this,
                  None : plain gaussian blur
    temperature : of softmax, larger - softer mixing of photos
    deghost     : prefer the reference photo where the others differ (moving objects)

    Output images can be used in the same way as images from ImagesLoader. Pixels
    are light ^ (1 / GAMMA), so they look like common images, but can be above 1.
    """

    GAMMA = 2.2

    CLIPPED_PENALTY = 10.0

    def __init__(self, stack_size=None, low=0.05, high=0.95, blur=0.004, edge=0.05,
                 temperature=0.2, deghost=True):
        self.stack_size  = stack_size
        self.low         = low
        self.high        = high
        self.blur        = blur
        self.edge        = edge
        self.temperature = temperature
        self.deghost     = deghost
        self.aligner     = StackAligner()
        self.response    = ExposureResponse(low, high)

    def forward(self, images):
        """returns list of HDR images, one for every stack"""
        stacks = []
        for group in self._split(images):
            print("aligning ", [image["file_name"] for image in group])
            reference, homographies = self.aligner.forward(group)
            stacks.append((group, reference, homographies))

        # camera curve is common for all stacks
        self.response.fit(stacks)

        result = []
        for n, (group, reference, homographies) in enumerate(stacks):
            data = self._merge(group, reference, homographies, self.response.exposures[n])
            result.append({
                "idx"       : n,
                "file_name" : group[reference]["file_name"],
                "width"     : data.shape[2],
                "height"    : data.shape[1],
                "data"      : data
            })

        return result

    @classmethod
    def to_linear(cls, image):
        """HDR image or panorama -> linear light"""
        return numpy.maximum(image, 0.0) ** cls.GAMMA

    def _split(self, images):
        images = [images[n] for n in range(len(images))]
        size   = self.stack_size or len(images)

        if len(images) == 0 or len(images) % size != 0:
            raise ValueError(str(len(images)) + " images can not be split into stacks of " + str(size))

        return [images[n:n + size] for n in range(0, len(images), size)]

    def _merge(self, images, reference, homographies, exposures):
        """average of light, weights are softmax of smooth exposure scores"""
        aligned = [warp_to_reference(image["data"], H) for image, H in zip(images, homographies)]
        pixels  = [item[0] for item in aligned]
        inside  = [item[1] for item in aligned]
        del aligned

        weights = self._weights(pixels, inside, exposures)
        del inside

        light = numpy.zeros_like(pixels[reference])
        total = numpy.zeros_like(weights[reference])

        # one photo at a time, reference is the first because others are compared with it
        for n in [reference] + [n for n in range(len(images)) if n != reference]:
            photo  = self._to_light(pixels[n], exposures[n])
            weight = weights[n]

            if n == reference:
                weight         += 1e-6      # reference is always available
                reference_photo = photo.mean(axis=0)
            elif self.deghost:
                weight *= self._similarity(photo.mean(axis=0), reference_photo, pixels[n], pixels[reference])

            photo *= weight
            light += photo
            total += weight

            # release memory, only the reference is needed again
            if n != reference:
                pixels[n] = None
            weights[n] = None

        light /= total

        return numpy.power(light, 1.0 / self.GAMMA, out=light)

    def _to_light(self, pixels, exposure):
        """linear light, comparable between photos"""
        light = numpy.empty_like(pixels)
        for channel in range(len(pixels)):
            light[channel] = self.response.to_linear(pixels[channel])

        light *= float(numpy.exp(-exposure))
        return light

    def _weights(self, pixels, inside, exposures):
        """softmax over photos, list of float32 (H, W)"""
        luminance = [self._luminance(p) for p in pixels]

        # average of all photos has low noise, and shows edges in shadows and highlights too
        guide = sum(luminance) / len(luminance)
        sigma = max(1.0, self.blur * max(guide.shape))

        shortest = int(numpy.argmin(exposures))

        logits = []
        for n, (p, l) in enumerate(zip(pixels, luminance)):
            # too dark : decided by luminance, one noisy channel is not a signal
            score = self._smooth(self._ramp(l, 0.0, 0.25), guide, sigma)
            logit = score / self.temperature

            # longer exposure has less noise, so it is preferred from equally good photos
            logit += float(exposures[n])

            # too bright : decided by the brightest channel, one clipped channel changes
            # color. Clipped pixels are simply wrong, so the penalty is much stronger.
            # If all photos are clipped, the shorter one is always better
            if n != shortest:
                penalty = self.CLIPPED_PENALTY + 2.0 * float(exposures[n] - exposures[shortest])
                clipped = self._ramp(p.max(axis=0), self.high - 0.1, self.high)
                logit  -= penalty * self._smooth(clipped, guide, sigma * 0.25)

            # photo does not cover this place
            logit += numpy.log(inside[n] + 1e-30)
            logits.append(logit)

        # softmax
        highest = numpy.maximum.reduce(logits)
        for logit in logits:
            logit -= highest
            numpy.exp(logit, out=logit)

        total = sum(logits)
        for logit in logits:
            logit /= total

        return logits

    def _smooth(self, score, guide, sigma):
        if self.edge is None:
            return cv2.GaussianBlur(score, (0, 0), sigma)

        # box window repeated twice inside of the filter is close to gaussian
        smooth = guided_filter(score, guide, max(1, int(round(1.5 * sigma))), self.edge)
        return numpy.clip(smooth, 0.0, 1.0)

    def _similarity(self, light, reference_light, pixels, reference_pixels, sigma=0.35):
        """1 : photo is the same as the reference, 0 : something has moved there"""
        def blur(x):
            return cv2.GaussianBlur(x, (0, 0), 2.0)

        # clipped pixels can not be compared
        usable = (numpy.maximum(pixels.max(axis=0), reference_pixels.max(axis=0)) < self.high)
        usable = usable.astype(numpy.float32)

        difference = numpy.log((blur(light * usable) + 1e-5) / (blur(reference_light * usable) + 1e-5))
        moved      = 1.0 - numpy.exp(-(difference / sigma) ** 2)

        # dark reference is too noisy to judge the others
        trust = self._ramp(blur(self._luminance(reference_pixels)), 0.1, 0.25)

        return 1.0 - trust * blur(usable) * moved

    @staticmethod
    def _luminance(pixels):
        return 0.114 * pixels[0] + 0.587 * pixels[1] + 0.299 * pixels[2]

    @staticmethod
    def _ramp(x, start, end):
        """smooth transition, 0 at start and 1 at end, start can be larger than end"""
        t = numpy.clip((x - start) / (end - start), 0.0, 1.0)
        return t * t * (3.0 - 2.0 * t)
