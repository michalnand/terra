import image_matching_libs


if __name__ == "__main__":

    # many photos of the same view, e.g. 30 photos 2 seconds apart.
    # lazy : only one photo is in memory, so full resolution (None) is possible
    images = image_matching_libs.ImagesLoader("images/night_04/", 1, lazy=True)

    result_file_name = "result/" + images.images_range_name + "_blend.png"

    # smooth water and clouds, without ND filter
    result = image_matching_libs.AverageBlender().forward(images)

    image_matching_libs.save_image(result_file_name, result)
    image_matching_libs.show_image("Blending", result)
        