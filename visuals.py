"""Diagnostic stereo figures and z-buffered mug and point-cloud views."""
import cv2 as cv
import numpy as np

from mug_placement import unit
from stereo_geometry import homogeneous, project


PALETTE = ((70, 212, 227), (255, 193, 81), (246, 122, 160), (172, 221, 110),
           (189, 165, 255), (255, 147, 101))
BACKGROUND = (21, 33, 45)


def write_rgb(path, image):
    if not cv.imwrite(str(path), cv.cvtColor(image, cv.COLOR_RGB2BGR)):
        raise OSError(f"Could not write {path}")


def pair(left, right, gap=18):
    divider = np.full((left.shape[0], gap, 3), 255, dtype=np.uint8)
    return np.concatenate((left, divider, right), axis=1)


def draw_feature(image, pixel, color, label=None, radius=8):
    point = tuple(np.rint(pixel).astype(int))
    cv.circle(image, point, radius + 2, BACKGROUND, 4, cv.LINE_AA)
    cv.circle(image, point, radius, color, 3, cv.LINE_AA)
    if label is not None:
        text_at = (point[0] + radius + 5, point[1] - radius - 4)
        cv.putText(image, label, text_at, cv.FONT_HERSHEY_SIMPLEX, .68, BACKGROUND, 5, cv.LINE_AA)
        cv.putText(image, label, text_at, cv.FONT_HERSHEY_SIMPLEX, .68, color, 2, cv.LINE_AA)


def epipolar_figure(images, left, right, fundamental, errors):
    height, width = images[0].shape[:2]
    band_targets = np.linspace(.15, .84, len(PALETTE)) * height
    x_targets = np.array([.36, .72, .22, .58, .77, .44]) * width
    distance_scale = np.array([width * .20, height * .065])
    selected = [
        np.argmin(np.sum(((left - [x, y]) / distance_scale) ** 2, axis=1) + errors)
        for x, y in zip(x_targets, band_targets)
    ]
    outputs = [image.copy() for image in images]
    lines = (homogeneous(right[selected]) @ fundamental,
             homogeneous(left[selected]) @ fundamental.T)
    for image, coordinates, coefficients in zip(outputs, (left[selected], right[selected]), lines):
        for index, (point, (a, b, c), color) in enumerate(zip(coordinates, coefficients, PALETTE), 1):
            if abs(b) > abs(a):
                start, end = (0, round(-c / b)), (width - 1, round(-(a * (width - 1) + c) / b))
            else:
                start, end = (round(-c / a), 0), (round(-(b * (height - 1) + c) / a), height - 1)
            cv.line(image, start, end, BACKGROUND, 5, cv.LINE_AA)
            cv.line(image, start, end, color, 2, cv.LINE_AA)
            draw_feature(image, point, color, str(index))
    return pair(*outputs)


def rectification_figure(images, left, right, valid):
    height, width = images[0].shape[:2]
    guides = np.rint(height * np.linspace(.14, .87, 6)).astype(int)
    points = left[valid]
    x_targets = np.array([.37, .66, .32, .62, .70, .43]) * width
    selected = [
        np.argmin(((points[:, 0] - x) / 95) ** 2 + ((points[:, 1] - y) / 14) ** 2)
        for x, y in zip(x_targets, guides)
    ]
    shared = np.rint(points[selected, 1]).astype(int)
    outputs = [image.copy() for image in images]
    for image, coords in zip(outputs, (points, right[valid])):
        for index, (row, color) in enumerate(zip(shared, PALETTE)):
            cv.line(image, (0, row), (width - 1, row), BACKGROUND, 5, cv.LINE_AA)
            cv.line(image, (0, row), (width - 1, row), color, 2, cv.LINE_AA)
            draw_feature(image, coords[selected[index]], color)
    return pair(*outputs)


def tabletop_figure(images, table):
    outputs = []
    for image, coordinates in zip(images, table.pixels):
        result = image.copy()
        for index, (point, included, label) in enumerate(zip(coordinates, table.support, table.ids)):
            color = (72, 222, 221) if index < 4 else (254, 192, 90)
            if not included:
                color = (248, 124, 149)
            draw_feature(result, point, color, label, radius=6)
        center_x = int(np.mean(coordinates[:, 0]))
        center_y = int((coordinates[:, 1].min() + coordinates[:, 1].max()) / 2)
        outputs.append(result[center_y - 193:center_y + 194, center_x - 353:center_x + 354])
    return pair(*outputs)


def camera_center(projection):
    return -np.linalg.solve(projection[:, :3], projection[:, 3])


def mug_shading(mug, center, table):
    light = unit(.82 * table.normal - .55 * mug.axes[:, 0] - .65 * mug.axes[:, 1])
    diffuse = np.maximum(mug.normals @ light, 0)
    view = center - mug.vertices
    view /= np.linalg.norm(view, axis=1, keepdims=True)
    halfway = view + light
    halfway /= np.linalg.norm(halfway, axis=1, keepdims=True)
    specular = np.maximum(np.sum(halfway * mug.normals, axis=1), 0) ** 22
    base = np.array([40, 146, 151])
    return np.clip(base * (.53 + .49 * diffuse[:, None]) + 92 * specular[:, None], 0, 255)


def rasterize_mug(background, projection, mug, table, scene_depth=None, valid=None):
    """Rasterize RGB with perspective-correct depth and 3x supersampling in the ROI."""
    height, width = background.shape[:2]
    pixels_h = homogeneous(mug.vertices) @ projection.T
    pixels = pixels_h[:, :2] / pixels_h[:, 2:3]
    if np.any(pixels_h[:, 2] <= 0):
        raise ValueError("A placed mug vertex is behind the rendering camera")
    x0, y0 = np.maximum(np.floor(pixels.min(axis=0)).astype(int) - 2, 0)
    x1, y1 = np.minimum(np.ceil(pixels.max(axis=0)).astype(int) + 3, (width, height))
    if x0 >= x1 or y0 >= y1:
        raise ValueError("Projected mug lies outside the rendering canvas")
    aa = 3
    shape = ((y1 - y0) * aa, (x1 - x0) * aa)
    pixels_hi = (pixels - [x0, y0] + .5) * aa - .5
    inverse_depth = 1 / pixels_h[:, 2]
    colors = mug_shading(mug, camera_center(projection), table)
    layer = np.zeros((*shape, 3), np.float32)
    zbuffer = np.zeros(shape)
    if scene_depth is not None:
        depth = scene_depth[y0:y1, x0:x1]
        zbuffer = np.repeat(np.repeat(1 / depth, aa, axis=0), aa, axis=1)
    drawn = np.zeros(shape, bool)

    for face in mug.triangles:
        triangle = pixels_hi[face]
        px0, py0 = np.maximum(np.floor(triangle.min(axis=0)).astype(int), 0)
        px1, py1 = np.minimum(np.ceil(triangle.max(axis=0)).astype(int) + 1, shape[::-1])
        if px0 >= px1 or py0 >= py1:
            continue
        a, b = triangle[1] - triangle[0], triangle[2] - triangle[0]
        determinant = a[0] * b[1] - a[1] * b[0]
        if abs(determinant) < 1e-10:
            continue
        yy, xx = np.ogrid[py0:py1, px0:px1]
        dx, dy = xx - triangle[0, 0], yy - triangle[0, 1]
        w1 = (dx * b[1] - dy * b[0]) / determinant
        w2 = (a[0] * dy - a[1] * dx) / determinant
        w0 = 1 - w1 - w2
        perspective_weights = np.stack((w0, w1, w2), axis=-1) * inverse_depth[face]
        depth = perspective_weights.sum(axis=-1)
        roi = np.s_[py0:py1, px0:px1]
        hit = (w0 >= -1e-8) & (w1 >= -1e-8) & (w2 >= -1e-8) & (depth > zbuffer[roi])
        if np.any(hit):
            zbuffer[roi][hit] = depth[hit]
            layer[roi][hit] = (perspective_weights[hit] @ colors[face]) / depth[hit, None]
            drawn[roi][hit] = True

    size = (x1 - x0, y1 - y0)
    coverage = cv.resize(drawn.astype(np.float32), size, interpolation=cv.INTER_AREA)
    rgb = cv.resize(layer, size, interpolation=cv.INTER_AREA)
    result = background.copy()
    roi = np.s_[y0:y1, x0:x1]
    blended = result[roi] * (1 - coverage[:, :, None]) + rgb
    if valid is not None:
        blended[~valid[roi]] = result[roi][~valid[roi]]
    result[roi] = np.clip(np.rint(blended), 0, 255).astype(np.uint8)
    return result, (int(x0), int(y0), int(x1), int(y1)), int(np.count_nonzero(coverage))


def contact_shadow(image, projection, table, mug, valid):
    angles = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    circle = np.cos(angles)[:, None] * mug.axes[:, 0] + np.sin(angles)[:, None] * mug.axes[:, 1]
    shade = np.zeros(image.shape[:2], np.uint8)
    for radius, strength in zip(np.linspace(1.34, .43, 13), np.linspace(3, 83, 13)):
        vertices = (table.anchor + (radius * mug.diameter / 2 * circle)
                    + .12 * mug.diameter * mug.axes[:, 0])
        contour = np.rint(project(vertices, projection) * 16).astype(np.int32)
        cv.fillConvexPoly(shade, contour, int(strength), cv.LINE_AA, shift=4)
    shade[~valid] = 0
    return np.rint(image * (1 - shade.astype(np.float32)[:, :, None] / 255)).astype(np.uint8)


def show_fitted_tabletop(image, depth, projection, table):
    """Draw the fitted tabletop polygon where it is visible through cloud gaps."""
    contour = np.rint(project(table.corners, projection) * 16).astype(np.int32)
    region = np.zeros(depth.shape, np.uint8)
    cv.fillConvexPoly(region, contour, 1, shift=4)
    y, x = np.where(region)
    center = camera_center(projection)
    inverse_camera = np.linalg.inv(projection[:, :3])
    # A ray parameter here is also the projected depth used by the cloud z-buffer.
    direction = homogeneous(np.column_stack((x, y))) @ inverse_camera.T
    plane_depth = -(table.normal @ center + table.offset) / (direction @ table.normal)
    visible = (plane_depth > 0) & (plane_depth + .07 < depth[y, x])
    y, x = y[visible], x[visible]
    fitted = image.copy()
    fitted[y, x] = (195, 220, 207)
    fitted_depth = depth.copy()
    fitted_depth[y, x] = plane_depth[visible]
    return fitted, fitted_depth


def mug_detail(images, boxes):
    crops = []
    for image, (x0, y0, x1, y1) in zip(images, boxes):
        cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
        crops.append(image[cy - 85:cy + 85, cx - 145:cx + 145])
    return pair(*crops, gap=8)


def virtual_camera(table, focus="scene"):
    """Build a reproducible oblique look-at view in the common scene frame."""
    width, height = (1440, 850) if focus == "scene" else (1250, 720)
    near = unit(table.corners[2] - table.corners[3])
    across = np.cross(table.normal, near)
    if focus == "scene":
        target = np.array([.7, -1.05, 10.1])
        center = np.array([-3.7, -3.2, -.8])
        focal = 1300
    else:
        target = table.anchor + .45 * across - .05 * table.normal
        center = target - 2.8 * near + 2.6 * table.normal - 4.8 * across
        focal = 1450
    forward = unit(target - center)
    right = unit(np.cross(forward, table.normal))
    down = np.cross(forward, right)
    rotation = np.vstack((right, down, forward))
    k = np.array([[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1]])
    return (width, height), k @ np.column_stack((rotation, -rotation @ center))


def splat_cloud(points, colors, size, projection, sparse=False):
    """Rasterize a point cloud with a nearest-point z-buffer."""
    width, height = size
    h = homogeneous(points) @ projection.T
    forward = h[:, 2] > 0
    h, colors = h[forward], colors[forward]
    xy = np.rint(h[:, :2] / h[:, 2:3]).astype(int)
    x, y = xy.T
    dx = h[:, 2]
    image = np.full((width * height, 3), BACKGROUND, np.uint8)
    if sparse:
        order = np.argsort(dx)[::-1]
        out = image.reshape(height, width, 3)
        for index in order:
            if 0 <= x[index] < width and 0 <= y[index] < height:
                pt = (int(x[index]), int(y[index]))
                cv.circle(out, pt, 5, (65, 83, 96), 1, cv.LINE_AA)
                cv.circle(out, pt, 3, tuple(map(int, colors[index])), -1, cv.LINE_AA)
        return out, None

    depth = np.full(width * height, np.inf, np.float32)
    # A cross-shaped 1 px splat bridges sampling gaps while retaining depth order.
    z_order = np.argsort(dx)
    x, y, dx, colors = x[z_order], y[z_order], dx[z_order], colors[z_order]
    for offset_x, offset_y in ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)):
        sx, sy = x + offset_x, y + offset_y
        inside = (sx >= 0) & (sx < width) & (sy >= 0) & (sy < height)
        loc = sy[inside] * width + sx[inside]
        _, nearest = np.unique(loc, return_index=True)
        loc = loc[nearest]
        sample_depth = dx[inside][nearest]
        active = sample_depth < depth[loc]
        depth[loc[active]] = sample_depth[active]
        image[loc[active]] = colors[inside][nearest][active]
    return image.reshape(height, width, 3), depth.reshape(height, width)


def disparity_figure(disparity, valid, low, high):
    normalized = np.zeros(disparity.shape, np.uint8)
    normalized[valid] = np.rint(np.clip((disparity[valid] - low) / (high - low), 0, 1) * 255)
    bgr = cv.applyColorMap(normalized, cv.COLORMAP_TURBO)
    rgb = cv.cvtColor(bgr, cv.COLOR_BGR2RGB)
    rgb[~valid] = BACKGROUND
    return rgb
