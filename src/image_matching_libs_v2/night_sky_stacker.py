import cv2
import numpy
from scipy.linalg import fractional_matrix_power

from .average_blender  import AverageBlender
from .transient_filter import TransientFilter


class NightSkyStacker:
    """
    Night landscape from a static tripod, photos are sorted by time.

        1, maximum - average of all photos shows star trails
        2, a star is at one end of its trail in the first photo, at the other in the last
        3, sky is where trails are, its border is found by colors and edges
        4, homography from pairs start - end, part of it is used for photos between
        5, aligned sky and static landscape are averaged and merged

    margin : landscape is made larger by this, relative to the longer image side
    After forward(), self.mask is the sky mask, 1 - sky, 0 - landscape,
    and stretch() can be used for a bright version of the result
    """

    def __init__(self, remove_satellites=True, margin=0.003, working_size=2000):
        self.filter       = TransientFilter(window=2 if remove_satellites else 0)
        self.margin       = margin
        self.working_size = working_size

    def forward(self, images):
        """returns (H, W, 3) float32, the same encoding as input"""
        if len(images) < 3:
            raise ValueError("at least 3 photos are needed")

        self._collect(images)

        trails         = self._find_trails()
        starts, ends   = self._find_ends(trails)
        self.H, starts = self._find_homography(starts, ends)
        self.mask      = self._find_mask(trails)
        print("sky covers ", round(100.0 * float(self.mask.mean()), 1), "% of photo")

        return self._blend(images, starts)

    def stretch(self, image, brightness=0.3, black=0.85):
        """
        Makes milky way visible. Averaging only removes noise, the sky stays dark, so its
        background has to be subtracted, and the rest made brighter.

        brightness : of the sky background in result
        black      : how much of the background is subtracted, larger - more contrast
        """
        light = AverageBlender._to_linear(image)
        gray  = cv2.GaussianBlur(light.mean(axis=-1), (0, 0), 2.0)
        sky   = gray[self.mask > 0.99] if numpy.any(self.mask > 0.99) else gray.ravel()

        level      = float(numpy.median(sky[::16]))
        subtracted = black * float(numpy.percentile(sky[::16], 2.0))

        # landscape has its own background, it can be darker or brighter than sky
        ground     = gray[self.whole_sky < 0.01]
        landscape  = black * float(numpy.percentile(ground[::16], 2.0)) if len(ground) else 0.0
        background = landscape + (subtracted - landscape) * self.whole_sky
        light      = numpy.maximum(light - background[..., None], 0.0)

        # asinh : linear for faint sky, and stars are not burned
        def curve(x, strength):
            return numpy.arcsinh(x * strength) / numpy.arcsinh(strength)

        # strength for the wanted brightness is found by bisection
        wanted    = float(AverageBlender._to_linear(numpy.float32(brightness)))
        low, high = 1e-3, 1e6
        for _ in range(60):
            strength = numpy.sqrt(low * high)
            if curve(level - subtracted, strength) < wanted:
                low = strength
            else:
                high = strength

        # the same gain for all channels keeps colors
        brightest = numpy.maximum(light.max(axis=-1, keepdims=True), 1e-6)
        result    = light / brightest * curve(brightest, numpy.float32(strength))

        return AverageBlender._from_linear(numpy.clip(result, 0.0, 1.0)).astype(numpy.float32)

    # --------------------------------------------- 1, trails from difference

    def _collect(self, images):
        """maximum, average and minimum of all photos, and stars in the first and last one"""
        count = len(images)

        for n, data in self.filter.forward(images):
            print("reading ", n)

            if n == 0:
                self.shape   = data.shape[1:]
                self.size    = max(self.shape)
                self.scale   = min(1.0, self.working_size / self.size)
                self.minimum = data.copy()
                self.average = 0.0
                self.maximum = 0.0
                self.first   = self._stars(data)

            if n == count - 1:
                self.last = self._stars(data)

            numpy.minimum(self.minimum, data, out=self.minimum)

            small        = self._shrink(data)
            self.average = self.average + small / count
            self.maximum = numpy.maximum(self.maximum, small)

    def _shrink(self, data):
        size = (int(round(self.shape[1] * self.scale)), int(round(self.shape[0] * self.scale)))
        return numpy.stack([cv2.resize(p, size, interpolation=cv2.INTER_AREA) for p in data], axis=-1)

    def _stars(self, data):
        """difference of gaussians, removes background and keeps small bright points"""
        gray  = data.mean(axis=0)
        sigma = max(1.0, 0.0002 * self.size)
        return cv2.GaussianBlur(gray, (0, 0), sigma) - cv2.GaussianBlur(gray, (0, 0), 4.0 * sigma)

    def _find_trails(self):
        """list of (ends (2, 2), pixels (N, 2)), in the small image"""
        difference = cv2.GaussianBlur((self.maximum - self.average).mean(axis=-1), (0, 0), 0.7)

        # noise is different in sky and landscape, so the threshold is local. The constant
        # is for black landscape without any noise
        tiles  = cv2.resize(difference, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_NEAREST)
        scale  = 255.0 / max(float(numpy.percentile(tiles, 99.0)), 1e-6)
        level  = cv2.medianBlur(numpy.clip(tiles * scale, 0, 255).astype(numpy.uint8), 31)
        level  = cv2.resize(level.astype(numpy.float32) / scale, difference.shape[::-1])
        binary = (difference > 1.6 * level + 0.003).astype(numpy.uint8)

        count, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)

        trails = []
        for i in range(1, count):
            x, y, w, h, area = stats[i]
            if max(w, h) < 6:
                continue

            py, px = numpy.nonzero(labels[y:y + h, x:x + w] == i)
            points = numpy.column_stack([px + x, py + y]).astype(numpy.float64)

            # trail is long and thin
            centre  = points - points.mean(axis=0)
            _, axes = numpy.linalg.eigh(centre.T @ centre)
            along   = centre @ axes[:, 1]
            across  = centre @ axes[:, 0]
            if numpy.ptp(along) > 3.0 * (numpy.ptp(across) + 1.0):
                trails.append((points[[along.argmin(), along.argmax()]], points))

        print("star trails ", len(trails))
        return trails

    # ------------------------------------------------------- 2, ends of trails

    def _find_ends(self, trails):
        """star positions in the first and in the last photo, full resolution"""
        if len(trails) < 10:
            raise ValueError("not enough star trails")

        ends   = (numpy.array([trail[0] for trail in trails]) + 0.5) / self.scale - 0.5
        radius = max(3, int(numpy.ceil(3.0 / self.scale)))

        # both directions are possible, stars have to be bright at the correct ends
        a_first, a_first_value = self._snap(self.first, ends[:, 0], radius)
        b_last,  b_last_value  = self._snap(self.last,  ends[:, 1], radius)
        b_first, b_first_value = self._snap(self.first, ends[:, 1], radius)
        a_last,  a_last_value  = self._snap(self.last,  ends[:, 0], radius)

        forward  = numpy.minimum(a_first_value, b_last_value)
        backward = numpy.minimum(b_first_value, a_last_value)
        choose   = (forward > backward)[:, None]

        starts = numpy.where(choose, a_first, b_first)
        ends   = numpy.where(choose, b_last,  a_last)
        clear  = numpy.maximum(forward, backward) > 3.0 * numpy.minimum(forward, backward)

        return starts[clear], ends[clear]

    @staticmethod
    def _snap(stars, points, radius):
        """the brightest place around every point : subpixel position, and brightness"""
        height, width = stars.shape
        dy, dx = [d.ravel() for d in numpy.mgrid[-radius:radius + 1, -radius:radius + 1]]

        def patches(x, y):
            inside = (x >= radius) & (x < width - radius) & (y >= radius) & (y < height - radius)
            x, y   = numpy.where(inside, x, radius), numpy.where(inside, y, radius)
            return numpy.maximum(stars[y[:, None] + dy, x[:, None] + dx], 0.0) * inside[:, None]

        x, y  = numpy.round(points).astype(int).T
        index = patches(x, y).argmax(axis=1)
        x, y  = x + dx[index], y + dy[index]

        # centre of mass, only of the bright part, because other stars can be close
        values  = patches(x, y).astype(numpy.float64)
        peak    = values.max(axis=1)
        weights = numpy.maximum(values - 0.3 * peak[:, None], 0.0) * (numpy.hypot(dx, dy) <= max(3, radius // 2))
        total   = weights.sum(axis=1) + 1e-12

        return numpy.column_stack([x + weights @ dx / total, y + weights @ dy / total]), peak

    # ----------------------------------------------------------- 4, homography

    def _find_homography(self, starts, ends):
        """returns homography first photo -> last photo, and its stars in the first photo"""
        H, inliers = self._ransac(starts, ends)
        if H is None:
            raise ValueError("sky movement was not found, stars can not be matched")

        # wrong movement is worse than no result
        if numpy.count_nonzero(inliers) < 0.4 * len(starts):
            raise ValueError(
                "only " + str(numpy.count_nonzero(inliers)) + " of " + str(len(starts)) + " star trails move together. "
                "Photos have to be from a static tripod, sorted by time, and without a long break"
            )

        moved = numpy.linalg.norm(starts - ends, axis=1)[inliers]
        print("stars matched ", len(moved), "/", len(starts), ",  moved by ", round(float(numpy.median(moved)), 1), "px")

        # rotation has determinant 1, it is needed for fractional power
        return H / numpy.cbrt(numpy.linalg.det(H)), starts[inliers]

    def _ransac(self, points_a, points_b):
        if len(points_a) < 10:
            return None, None

        H, mask = cv2.findHomography(
            points_a, points_b, cv2.RANSAC, max(1.5, 0.001 * self.size), maxIters=5000, confidence=0.999
        )
        if H is None or numpy.count_nonzero(mask) < 10:
            return None, None

        return H, mask.ravel().astype(bool)

    def _positions(self, data, starts, time):
        """
        positions of stars in a photo, time is 0 for the first, and 1 for the last photo.
        Predicted by part of the homography, then corrected to the closest star
        """
        H         = numpy.real(fractional_matrix_power(self.H, time))
        predicted = cv2.perspectiveTransform(starts[:, None, :], H)[:, 0, :]
        radius    = max(3, int(numpy.ceil(0.001 * self.size)))
        found, _  = self._snap(self._stars(data), predicted, radius)

        return found, numpy.linalg.norm(found - predicted, axis=1) < radius

    # ------------------------------------------------------------- 3, sky mask

    def _find_mask(self, trails):
        height, width = self.average.shape[:2]
        length  = max(height, width)
        to_full = numpy.diag([1.0 / self.scale, 1.0 / self.scale, 1.0])
        H       = numpy.linalg.inv(to_full) @ self.H @ to_full

        # only trails in direction of the sky movement, branches and water move differently
        certain = numpy.zeros((height, width), dtype=numpy.uint8)
        used    = 0
        for ends, points in trails:
            centre = points.mean(axis=0)
            moved  = cv2.perspectiveTransform(centre[None, None], H)[0, 0] - centre
            trail  = ends[1] - ends[0]
            size   = numpy.linalg.norm(moved) * numpy.linalg.norm(trail)
            if abs(moved @ trail) > 0.95 * size and numpy.linalg.norm(trail) < 1.5 * numpy.linalg.norm(moved) + 6.0:
                x, y = points.astype(int).T
                certain[y, x] = 1
                used += 1

        # diffusion : how far from trails can be sky, from typical distance between them
        y, x    = numpy.nonzero(certain)
        area    = cv2.contourArea(cv2.convexHull(numpy.column_stack([x, y]).astype(numpy.int32)))
        spacing = numpy.sqrt(area / used)
        away    = cv2.distanceTransform(1 - certain, cv2.DIST_L2, 5)

        # stars close to the celestial pole have no trails, nothing is known there
        grid  = numpy.stack(numpy.meshgrid(numpy.arange(width), numpy.arange(height)), axis=-1).astype(numpy.float64)
        still = numpy.linalg.norm(cv2.perspectiveTransform(grid, H) - grid, axis=-1) < 12.0

        labels = numpy.where((away < spacing) | still, cv2.GC_PR_FGD, cv2.GC_PR_BGD).astype(numpy.uint8)
        labels[(away > 2.5 * spacing) & ~still] = cv2.GC_BGD
        labels[certain > 0] = cv2.GC_FGD

        # colors and edges of the photo decide the rest
        if numpy.any(labels == cv2.GC_BGD):
            cv2.grabCut(
                self._visible(self.average), labels, None,
                numpy.zeros((1, 65)), numpy.zeros((1, 65)), 4, cv2.GC_INIT_WITH_MASK
            )
        sky = numpy.isin(labels, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(numpy.uint8)

        # remove small islands in sky and in landscape
        for value in (1, 0):
            _, parts, stats, _ = cv2.connectedComponentsWithStats((sky == value).astype(numpy.uint8), connectivity=4)
            small    = stats[:, cv2.CC_STAT_AREA] < (0.02 * length) ** 2
            small[0] = False
            sky[small[parts]] = 1 - value

        # exact border is used only for brightness, not for moving the sky
        self.whole_sky = cv2.resize(
            cv2.GaussianBlur(sky.astype(numpy.float32), (0, 0), 1.0), self.shape[::-1], interpolation=cv2.INTER_LINEAR
        )

        # safety border from landscape, then smooth transition
        distance = cv2.distanceTransform(cv2.copyMakeBorder(sky, 1, 1, 1, 1, cv2.BORDER_REPLICATE), cv2.DIST_L2, 5)
        border   = self.margin * length
        mask     = numpy.clip((distance[1:-1, 1:-1] - border) / border, 0.0, 1.0)

        return cv2.resize(mask.astype(numpy.float32), self.shape[::-1], interpolation=cv2.INTER_LINEAR)

    @staticmethod
    def _visible(image):
        """8 bit image with visible dark parts, and without stars"""
        image     = numpy.log(image + 0.01)
        low, high = numpy.percentile(image, [1.0, 99.0])
        image     = numpy.clip((image - low) / max(high - low, 1e-6) * 255, 0, 255).astype(numpy.uint8)
        image     = cv2.morphologyEx(image, cv2.MORPH_OPEN, numpy.ones((9, 9), numpy.uint8))
        return cv2.GaussianBlur(image, (0, 0), 1.0)

    # ---------------------------------------------------------------- 5, blend

    def _blend(self, images, starts):
        count      = len(images)
        reference  = count // 2
        hot_pixels = self._find_hot_pixels()

        target, target_valid = self._positions(images[reference]["data"], starts, reference / (count - 1))

        ground  = numpy.zeros((3,) + tuple(self.shape), dtype=numpy.float32)
        sky     = numpy.zeros_like(ground)
        weights = numpy.zeros(self.shape, dtype=numpy.float32)

        for n, data in self.filter.forward(images):
            found, valid = self._positions(data, starts, n / (count - 1))
            valid        = valid & target_valid

            # reference photo -> photo n
            H = numpy.eye(3) if n == reference else self._ransac(target[valid], found[valid])[0]
            print("blending ", n, "  stars ", numpy.count_nonzero(valid), "" if H is not None else "  sky not used")

            if H is not None:
                # places hidden behind landscape in this photo are not used
                visible  = self._warp(self.mask, H, cv2.INTER_LINEAR)
                weights += visible

            for channel in range(3):
                y, x   = hot_pixels[channel]
                pixels = data[channel]
                pixels[y, x] = cv2.medianBlur(pixels, 5)[y, x]

                # light has to be averaged, not encoded pixels
                light = AverageBlender._to_linear(pixels)
                ground[channel] += light
                if H is not None:
                    sky[channel] += self._warp(light, H, cv2.INTER_CUBIC) * visible

        ground /= count
        sky    /= numpy.maximum(weights, 1e-6)

        return numpy.stack([
            AverageBlender._from_linear(numpy.maximum(g + (s - g) * self.mask, 0.0))
            for g, s in zip(ground, sky)
        ], axis=-1)

    def _find_hot_pixels(self):
        """stars move, so what is bright and sharp in the minimum is a sensor defect"""
        result = []
        for channel in self.minimum:
            sharp = channel - cv2.medianBlur(channel, 5)
            noise = 1.48 * float(numpy.median(numpy.abs(sharp[::4, ::4]))) + 1e-3
            result.append(numpy.nonzero((sharp > 8.0 * noise) & (self.mask > 0)))
        return result

    def _warp(self, image, H, interpolation):
        return cv2.warpPerspective(
            image, H, self.shape[::-1], flags=interpolation | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_CONSTANT
        )
