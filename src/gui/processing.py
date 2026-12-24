
import os
import tempfile
from pathlib import Path

import numpy

import image_matching_libs


STACK_SIZE = 3


def _report(progress, message):
    if progress:
        progress(message)


def _prepare_input(files):
    """Create a temporary folder with links to selected images."""
    temp_dir = tempfile.TemporaryDirectory(prefix="terra_")
    staging = Path(temp_dir.name)

    used_names = set()

    for index, source in enumerate(files):
        name = source.name

        if name in used_names:
            name = f"{source.stem}_{index:04d}{source.suffix}"

        used_names.add(name)

        (staging / name).symlink_to(source.resolve())

    return temp_dir, staging


def _output_directory(files):
    parents = [
        str(path.parent.resolve())
        for path in files
    ]

    output = Path(os.path.commonpath(parents)) / "result"
    output.mkdir(parents=True, exist_ok=True)

    return output


def _unique_output_path(output_dir, filename):
    path = output_dir / filename

    if not path.exists():
        return path

    stem = path.stem
    suffix = path.suffix
    index = 1

    while True:
        candidate = output_dir / f"{stem}_{index:03d}{suffix}"

        if not candidate.exists():
            return candidate

        index += 1


def _images_range_name(images):
    if hasattr(images, "images_range_name"):
        return images.images_range_name

    paths = images.images_path

    return (
        f"{Path(paths[0]).stem}_"
        f"{Path(paths[-1]).stem}"
    )


def _load_images(staging, lazy=False):
    return image_matching_libs.ImagesLoader(
        str(staging),
        1,
        lazy=lazy
    )


def _save_result(output_path, image, progress):
    _report(
        progress,
        f"Saving result — {output_path.name}"
    )

    image_matching_libs.save_image(
        str(output_path),
        image
    )

    _report(progress, "Done")


def process_panorama(files, progress=None):
    temp_dir, staging = _prepare_input(files)

    try:
        _report(progress, "Loading images — ImagesLoader()")

        images = _load_images(staging)
        name = _images_range_name(images) + "_panorama.png"

        _report(
            progress,
            "Detecting keypoints — KeypointsDetectorSift.forward()"
        )

        images = image_matching_libs.KeypointsDetectorSift().forward(
            images
        )

        _report(progress, "Connecting images — ConnectImages.forward()")

        images = image_matching_libs.ConnectImages().forward(images)

        _report(
            progress,
            "Estimating homographies — HomographyEstimator.forward()"
        )

        images = image_matching_libs.HomographyEstimator().forward(
            images
        )

        _report(
            progress,
            "Stitching panorama — PanoramaStitcher.forward()"
        )

        panorama, valid = (
            image_matching_libs.PanoramaStitcher().forward(images)
        )

        output = _unique_output_path(
            _output_directory(files),
            name
        )

        _save_result(output, panorama, progress)

        return output

    finally:
        temp_dir.cleanup()


def process_hdr(files, panorama=False, progress=None):
    temp_dir, staging = _prepare_input(files)

    try:
        _report(progress, "Loading images — ImagesLoader()")

        images = _load_images(staging)
        range_name = _images_range_name(images)

        _report(progress, "Merging exposures — HdrStacker.forward()")

        images = image_matching_libs.HdrStacker(
            STACK_SIZE
        ).forward(images)

        if len(images) == 1:
            result = numpy.ascontiguousarray(
                numpy.moveaxis(images[0]["data"], 0, 2)
            )

            valid = None

        else:
            _report(
                progress,
                "Detecting keypoints — KeypointsDetectorSift.forward()"
            )

            images = image_matching_libs.KeypointsDetectorSift(
                normalize=True
            ).forward(images)

            _report(
                progress,
                "Connecting images — ConnectImages.forward()"
            )

            images = image_matching_libs.ConnectImages().forward(
                images
            )

            _report(
                progress,
                "Estimating homographies — HomographyEstimator.forward()"
            )

            images = image_matching_libs.HomographyEstimator().forward(
                images
            )

            _report(
                progress,
                "Stitching HDR panorama — PanoramaStitcher.forward()"
            )

            compensator = image_matching_libs.ExposureCompensator(
                saturated=numpy.inf
            )

            result, valid = (
                image_matching_libs.PanoramaStitcher(
                    compensator=compensator
                ).forward(images)
            )

        _report(
            progress,
            "Converting HDR to linear light — HdrStacker.to_linear()"
        )

        light = image_matching_libs.HdrStacker.to_linear(result)

        _report(progress, "Tone mapping — ToneMapper.forward()")

        mapped = image_matching_libs.ToneMapper().forward(
            light,
            valid
        )

        suffix = (
            "_hdr_panorama.png"
            if panorama else "_hdr.png"
        )

        output = _unique_output_path(
            _output_directory(files),
            range_name + suffix
        )

        _save_result(output, mapped, progress)

        return output

    finally:
        temp_dir.cleanup()


def process_nd_blending(files, progress=None):
    temp_dir, staging = _prepare_input(files)

    try:
        _report(
            progress,
            "Loading image sequence — ImagesLoader(lazy=True)"
        )

        images = _load_images(staging, lazy=True)
        range_name = _images_range_name(images)

        _report(
            progress,
            "Blending frames — AverageBlender.forward()"
        )

        result = image_matching_libs.AverageBlender().forward(
            images
        )

        output = _unique_output_path(
            _output_directory(files),
            range_name + "_blend.png"
        )

        _save_result(output, result, progress)

        return output

    finally:
        temp_dir.cleanup()


# ---------------------------------------------------------
# NIGHT SKY BLENDING
# ---------------------------------------------------------

def process_nightsky(files, progress=None):
    temp_dir, staging = _prepare_input(files)

    try:
        _report(
            progress,
            "Loading nightscape sequence — ImagesLoader(lazy=True)"
        )

        images = _load_images(staging, lazy=True)
        range_name = _images_range_name(images)

        _report(
            progress,
            "Aligning sky and landscape — NightSkyStacker.forward()"
        )

        stacker = image_matching_libs.NightSkyStacker()

        result = stacker.forward(images)

        output_dir = _output_directory(files)

        output = _unique_output_path(
            output_dir,
            range_name + "_nightsky.png"
        )

        mask_output = _unique_output_path(
            output_dir,
            range_name + "_nightsky_mask.png"
        )

        _report(progress, "Saving blended night sky")

        image_matching_libs.save_image(
            str(output),
            result
        )

        _report(progress, "Saving sky mask")

        image_matching_libs.save_image(
            str(mask_output),
            stacker.mask
        )

        _report(progress, f"Saved image: {output.name}")
        _report(progress, f"Saved mask: {mask_output.name}")
        _report(progress, "Night Sky Blending completed")

        return output

    finally:
        temp_dir.cleanup()


# ---------------------------------------------------------
# STAR TRAILS
# ---------------------------------------------------------

def process_startrails(files, progress=None):
    temp_dir, staging = _prepare_input(files)

    try:
        _report(
            progress,
            "Loading nightscape sequence — ImagesLoader(lazy=True)"
        )

        images = _load_images(staging, lazy=True)
        range_name = _images_range_name(images)

        _report(
            progress,
            "Stacking star trails — StarTrails.forward()"
        )

        result = image_matching_libs.StarTrails().forward(
            images
        )

        output = _unique_output_path(
            _output_directory(files),
            range_name + "_startrails.png"
        )

        _save_result(output, result, progress)

        _report(progress, "Star Trails completed")

        return output

    finally:
        temp_dir.cleanup()


# ---------------------------------------------------------
# VALIDATION AND OPERATION DISPATCH
# ---------------------------------------------------------

def validate_input(operation, files):
    count = len(files)

    if operation == "panorama" and count < 2:
        return "Panorama requires at least 2 images."

    if operation == "hdr" and count != 3:
        return "HDR requires exactly 3 images."

    if operation == "hdr_panorama":
        if count < 6 or count % STACK_SIZE != 0:
            return (
                "HDR Panorama requires 3 images per view "
                "(6, 9, 12, ...)."
            )

    if operation == "blend" and count < 2:
        return "ND Blending requires at least 2 images."

    if operation == "nightsky" and count < 2:
        return "Night Sky Blending requires at least 2 images."

    if operation == "startrails" and count < 2:
        return "Star Trails requires at least 2 images."

    return None


def run_operation(operation, files, progress=None):
    error = validate_input(operation, files)

    if error:
        raise ValueError(error)

    if operation == "panorama":
        return process_panorama(files, progress)

    if operation == "hdr":
        return process_hdr(
            files,
            panorama=False,
            progress=progress
        )

    if operation == "hdr_panorama":
        return process_hdr(
            files,
            panorama=True,
            progress=progress
        )

    if operation == "blend":
        return process_nd_blending(files, progress)

    if operation == "nightsky":
        return process_nightsky(files, progress)

    if operation == "startrails":
        return process_startrails(files, progress)

    raise ValueError(f"Unknown operation: {operation}")
