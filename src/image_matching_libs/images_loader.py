import cv2
import numpy
import os
import re

class ImagesLoader:

    """
        Runtime images loader. Loads images from a given directory and its subdirectories, 
        shrinks them by resize_factor (if provided), 
        and returns them as float32 numpy arrays in CHW format (channels, height, width), 
        channels are in BGR order.
        8 and 16 bit images are normalized to the range [0, 1], float images are kept as they are.

        Sony ARW raw files are supported too, rawpy package is required (pip install rawpy).
        If a folder contains both raw and jpg with the same name, only raw is used.

        Raw images are sorted by capture time, the others by name, where numbers are
        compared as numbers : photo (2) is before photo (10).

        lazy : images are not kept in memory, every access loads the image from disk.
               For long sequences, where images are processed one by one.
    """

    IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png'}
    RAW_EXTENSIONS   = {'.arw', '.cr2', '.nef'}

    def __init__(self, root_path, resize_factor = None, lazy = False):

        self.resize_factor = resize_factor
        self.lazy   = lazy
        self.images = []

        images_path = self._find_images(root_path)
        if len(images_path) == 0:
            raise ValueError("no images found in " + str(root_path))

        images_path = self._sort(images_path)

        self.images_path = images_path

        self.images_range_name = self._get_image_range(self.images_path)

        if lazy:
            print("found ", len(images_path), " images")
            return

        print("loading images")

        for n in range(len(images_path)):
            self.images.append(self._load_item(n))

        

    def _load_item(self, idx):
        name = self.images_path[idx]
        print("loading ", idx, name)
        im   = self._load_image(name)

        return {"idx" : idx, "file_name" : name, "width" : im.shape[2], "height" : im.shape[1], "data" : im}

    def _get_image_range(self, files):
        first = os.path.splitext(os.path.basename(files[0]))[0]
        last = os.path.splitext(os.path.basename(files[-1]))[0]
        return f"{first}_{last}"

    def _find_images(self, root_path):
        image_paths = []

        for dirpath, dirnames, filenames in os.walk(root_path):
            for filename in filenames:

                if filename.startswith("."):
                    continue

                _, ext = os.path.splitext(filename)
                if ext.lower() in self.IMAGE_EXTENSIONS | self.RAW_EXTENSIONS:
                    image_paths.append(os.path.join(dirpath, filename))

        # camera can store raw + jpg pairs, the same photo must not be loaded twice
        raw_names = {os.path.splitext(path)[0] for path in image_paths if self._is_raw(path)}

        return [
            path for path in image_paths
            if self._is_raw(path) or os.path.splitext(path)[0] not in raw_names
        ]

    def _sort(self, paths):
        """by capture time if it is known for all images, otherwise by name"""

        # "photo (10)" -> ["photo (", 10, ")"]
        def name_key(path):
            return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", path)]

        paths = sorted(paths, key=name_key)
        times = [self._capture_time(path) for path in paths]

        if any(time is None for time in times):
            print("images sorted by name")
            return paths

        # resolution is one second, order by name is kept for photos in the same second
        print("images sorted by capture time ", min(times), " - ", max(times))
        order = sorted(range(len(paths)), key=lambda n: times[n])
        return [paths[n] for n in order]

    def _capture_time(self, file_name):
        """None if it is not known"""
        if not self._is_raw(file_name):
            return None

        import rawpy

        # only the header is read here, it is fast
        with rawpy.imread(file_name) as raw:
            time = getattr(getattr(raw, "other", None), "timestamp", None)

        # missing time is stored as zero, which is year 1970
        return time if time is not None and time.year > 1980 else None

    def _is_raw(self, file_name):
        return os.path.splitext(file_name)[1].lower() in self.RAW_EXTENSIONS


    def __len__(self):
        return len(self.images_path)

    def __getitem__(self, idx):
        return self._load_item(idx) if self.lazy else self.images[idx]

    def _load_image(self, file_name):
        if self._is_raw(file_name):
            img, height, width = self._read_raw(file_name)
        else:
            img = cv2.imread(file_name, cv2.IMREAD_COLOR | cv2.IMREAD_ANYDEPTH)
            if img is None:
                raise ValueError("can not read image " + file_name)
            height, width = img.shape[:2]

        if numpy.issubdtype(img.dtype, numpy.integer):
            scale = 1.0 / numpy.iinfo(img.dtype).max
        else:
            scale = 1.0

        if self.resize_factor is not None:
            # INTER_AREA averages pixels, INTER_NEAREST creates jagged edges and noise
            img = cv2.resize(img, (width//self.resize_factor, height//self.resize_factor), interpolation=cv2.INTER_AREA)

        img = numpy.ascontiguousarray(numpy.transpose(img, (2, 0, 1)), dtype=numpy.float32)
        img *= scale

        return img

    def _read_raw(self, file_name):
        """returns 16 bit BGR image, and size of the full resolution image"""

        # imported only when needed, jpg and png work without this package
        import rawpy

        # half size skips demosaicing, it is much faster and enough for shrunk images
        half_size = self.resize_factor is not None and self.resize_factor >= 2

        with rawpy.imread(file_name) as raw:
            img = raw.postprocess(
                output_bps     = 16,
                gamma          = (2.4, 12.92),      # sRGB curve, the same as for jpg
                use_camera_wb  = True,
                no_auto_bright = True,              # keep real exposure differences
                half_size      = half_size
            )

        # RGB -> BGR
        img = numpy.ascontiguousarray(img[:, :, ::-1])

        scale = 2 if half_size else 1
        return img, scale * img.shape[0], scale * img.shape[1]
