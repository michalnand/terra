import cv2
import numpy


def warp_to_reference(data, H):
    """
    data : (C, H, W) float32, H : homography data -> reference
    returns warped pixels, and mask : 1 inside of the image, fading to 0 on its border
    """
    height, width = data.shape[1:]

    if numpy.array_equal(H, numpy.eye(3)):
        return data, numpy.ones((height, width), dtype=numpy.float32)

    aligned = numpy.empty_like(data)
    for channel in range(len(data)):
        aligned[channel] = cv2.warpPerspective(
            data[channel], H, (width, height), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )

    fade     = 0.02 * max(height, width)
    distance = [
        numpy.minimum(numpy.arange(size), numpy.arange(size)[::-1]).astype(numpy.float32)
        for size in (height, width)
    ]
    inside = numpy.minimum(numpy.minimum(distance[0][:, None], distance[1][None, :]) / fade, 1.0)
    inside = cv2.warpPerspective(inside.astype(numpy.float32), H, (width, height))

    return numpy.clip(aligned, 0.0, 1.0, out=aligned), inside
