import collections

import cv2
import numpy


class TransientFilter:
    """
    Removes satellites, planes and meteors from a time sequence of night photos.

    A star moves only a few pixels between photos, so close to every star there is a star
    in the previous or in the next photos too. A satellite is far away in the next photo.
    Every pixel is therefore limited by the maximum of its neighbourhood in the photos
    around. Common median filter can not be used, it removes stars too.

    star_step : the largest star movement between two photos, relative to the longer
                image side
    window    : how many previous, and how many next photos are checked. More than one
                is needed for satellites flying one after another
    """

    def __init__(self, star_step=0.0012, window=2):
        self.star_step = star_step
        self.window    = window

    def forward(self, images):
        """generator of (index, filtered data), only 2 * window + 1 photos are in memory"""
        count  = len(images)
        buffer = collections.OrderedDict()

        for n in range(count):
            for i in range(n, min(n + self.window + 1, count)):
                if i not in buffer:
                    buffer[i] = self._pack(images[i]["data"])
            while next(iter(buffer)) < n - self.window:
                buffer.popitem(last=False)

            before = [buffer[i] for i in range(n - 1, max(n - self.window, 0) - 1, -1)]
            after  = [buffer[i] for i in range(n + 1, min(n + self.window, count - 1) + 1)]

            yield n, self._filter(buffer[n], before, after)

    @staticmethod
    def _pack(data):
        """16 bit integers need half of memory, and are exact for raw and 16 bit files"""
        packed = numpy.empty(data.shape, dtype=numpy.uint16)
        for channel in range(len(data)):
            packed[channel] = numpy.clip(data[channel], 0.0, 1.0) * 65535.0 + 0.5
        return packed

    def _filter(self, data, before, after):
        sides = [side for side in (before, after) if side]
        step   = max(2, int(numpy.ceil(self.star_step * max(data.shape[1:]))))
        result = numpy.empty(data.shape, dtype=numpy.float32)

        for channel in range(len(data)):
            limit = None if sides else data[channel]

            # star has to be in all photos of at least one side. Not of both, because
            # stars rise and set behind the landscape
            for side in sides:
                present = None
                for distance, photo in enumerate(side, start=1):
                    size    = 2 * distance * step + 1
                    nearby  = cv2.dilate(photo[channel], numpy.ones((size, size), numpy.uint8))
                    present = nearby if present is None else numpy.minimum(present, nearby, out=present)
                limit = present if limit is None else numpy.maximum(limit, present, out=limit)

            result[channel] = numpy.minimum(data[channel], limit) * numpy.float32(1.0 / 65535.0)

        return result
