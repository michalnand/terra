import cv2
import numpy


def guided_filter(image, guide, radius, edge):
    """
    Smooths image, but not across edges which are visible in guide.

    radius : size of smoothing window [px]
    edge   : differences in guide much smaller than this are ignored (noise),
             much larger ones are preserved
    """
    # coefficients are smooth, so with a large radius they are computed on a small image
    height, width = image.shape
    step = max(1, radius // 6)

    if step > 1:
        small       = (max(1, width // step), max(1, height // step))
        small_image = cv2.resize(image, small, interpolation=cv2.INTER_AREA)
        small_guide = cv2.resize(guide, small, interpolation=cv2.INTER_AREA)
    else:
        small_image, small_guide = image, guide

    window = 2 * max(1, radius // step) + 1

    def mean(x):
        return cv2.blur(x, (window, window))

    mean_guide = mean(small_guide)
    mean_image = mean(small_image)

    variance   = numpy.maximum(mean(small_guide * small_guide) - mean_guide * mean_guide, 0.0)
    covariance = mean(small_guide * small_image) - mean_guide * mean_image

    slope  = covariance / (variance + edge * edge)
    offset = mean(mean_image - slope * mean_guide)
    slope  = mean(slope)

    if step > 1:
        slope  = cv2.resize(slope,  (width, height), interpolation=cv2.INTER_LINEAR)
        offset = cv2.resize(offset, (width, height), interpolation=cv2.INTER_LINEAR)

    return slope * guide + offset
