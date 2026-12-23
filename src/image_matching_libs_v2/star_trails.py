import numpy

from .transient_filter import TransientFilter


class StarTrails:
    """
    Star trails from a time sequence of photos : maximum of every pixel.

    transient_filter : removes satellites before stacking, None - simple maximum
    """

    def __init__(self, remove_satellites=True, transient_filter=None):
        self.filter = None
        if remove_satellites:
            self.filter = transient_filter or TransientFilter()

    def forward(self, images):
        """returns (H, W, 3) float32, the same encoding as input"""
        if len(images) == 0:
            raise ValueError("no images")

        if self.filter is None:
            photos = ((n, images[n]["data"]) for n in range(len(images)))
        else:
            photos = self.filter.forward(images)

        result = None
        for n, data in photos:
            print("stacking ", n)
            if result is None:
                result = data.copy()
            else:
                numpy.maximum(result, data, out=result)

        return numpy.ascontiguousarray(numpy.moveaxis(result, 0, 2))
