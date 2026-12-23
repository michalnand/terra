import cv2
import numpy


def save_image(file_name, image):
    """16 bit png keeps smooth gradients, and more space for editing"""
    cv2.imwrite(file_name, numpy.clip(image * 65535 + 0.5, 0, 65535).astype(numpy.uint16))


def show_image(name, image, max_size=1600):
    """shrink to screen size, and convert to 8 bit"""
    scale = min(1.0, max_size / max(image.shape[:2]))
    image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    cv2.imshow(name, numpy.clip(image * 255, 0, 255).astype(numpy.uint8))
    cv2.waitKey(0)
    cv2.destroyAllWindows()
