import image_matching_libs

import os

if __name__ == "__main__":

    # second parameter : resize factor, None for full resolution
    images = image_matching_libs.ImagesLoader("images/panorama_02/", 1)

    result_file_name = "result/" + images.images_range_name + "_panorama.png"

    # find and match keypoints
    images = image_matching_libs.KeypointsDetectorSift().forward(images)
    images = image_matching_libs.ConnectImages().forward(images)
    images = image_matching_libs.HomographyEstimator().forward(images)

    panorama, valid = image_matching_libs.PanoramaStitcher().forward(images)


    if not os.path.exists("result/"):
        os.makedirs("result/")


    print("saving into ", result_file_name)

    image_matching_libs.save_image(result_file_name, panorama)
    image_matching_libs.show_image("Panorama", panorama)
