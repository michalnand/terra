import image_matching_libs


if __name__ == "__main__":

    # photos from a static tripod, sorted by time.
    # lazy : only a few photos are in memory
    images = image_matching_libs.ImagesLoader("images/night_04/", 1, lazy=True)

    # star trails, satellites and planes are removed
    result = image_matching_libs.StarTrails().forward(images)

    image_matching_libs.save_image("startrails.png", result)
    image_matching_libs.show_image("Star trails", result)
