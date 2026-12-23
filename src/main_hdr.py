import cv2
import numpy

import image_matching_libs
import os

# number of photos with different exposure for one view
STACK_SIZE = 3


if __name__ == "__main__":

    # 3 photos make one HDR image, 3 x 5 photos make HDR panorama from 5 views.
    # order : view 1 (all exposures), view 2 (all exposures) ...
    images = image_matching_libs.ImagesLoader("images/hdr_01/", 1)

    result_file_name = "result/" + images.images_range_name + "_hdr.png"

    # align and merge exposures
    images = image_matching_libs.HdrStacker(STACK_SIZE).forward(images)

    if len(images) == 1:
        result = numpy.ascontiguousarray(numpy.moveaxis(images[0]["data"], 0, 2))
        valid  = None
    else:
        images = image_matching_libs.KeypointsDetectorSift(normalize=True).forward(images)
        images = image_matching_libs.ConnectImages().forward(images)
        images = image_matching_libs.HomographyEstimator().forward(images)

        # HDR has no saturated pixels
        compensator   = image_matching_libs.ExposureCompensator(saturated=numpy.inf)
        result, valid = image_matching_libs.PanoramaStitcher(compensator=compensator).forward(images)

    light = image_matching_libs.HdrStacker.to_linear(result)

    # linear HDR file for other programs
    #cv2.imwrite("hdr.hdr", light)

    # version for common display
    mapped = image_matching_libs.ToneMapper().forward(light, valid)
   


    if not os.path.exists("result/"):
        os.makedirs("result/")
    
    
    
    print("saving into ", result_file_name)
    
    image_matching_libs.save_image(result_file_name, mapped)
    image_matching_libs.show_image("HDR", mapped)
    
