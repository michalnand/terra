import image_matching_libs


if __name__ == "__main__":

    # photos from a static tripod, sorted by time.
    # lazy : only a few photos are in memory
    images = image_matching_libs.ImagesLoader("images/night_04/", 1, lazy=True)

    # aligned sky + static landscape, both averaged
    stacker = image_matching_libs.NightSkyStacker()
    result  = stacker.forward(images)

    image_matching_libs.save_image("nightsky.png", result)

    # sky mask, white is sky. Useful for checking, and for separate editing of sky
    image_matching_libs.save_image("nightsky_mask.png", stacker.mask)

    image_matching_libs.show_image("Night sky", result)
