"""Masked feature matching, two-view geometry and calibrated rectification."""
from dataclasses import dataclass

import cv2 as cv
import numpy as np
from scipy.optimize import least_squares


SEED = 40231413
SAMPSON_THRESHOLD = 1.2  # pixels
LOWE_RATIO = 0.77


@dataclass
class RectifiedStereo:
    images: tuple
    masks: tuple
    rotations: tuple
    projections: tuple
    Q: np.ndarray


def feature_matches(images, masks):
    """Apply bilateral ratio and mutual-nearest checks to masked SIFT descriptors."""
    sift = cv.SIFT_create(nfeatures=8000, contrastThreshold=0.018)
    # Keep descriptor centers away from the hard boundary of the input warp.
    mask_kernel = np.ones((11, 11), np.uint8)
    features = [
        sift.detectAndCompute(cv.cvtColor(image, cv.COLOR_RGB2GRAY),
                              cv.erode(mask, mask_kernel))
        for image, mask in zip(images, masks)
    ]
    if any(desc is None or len(desc) < 2 for _, desc in features):
        raise ValueError("Too few SIFT features inside the input masks")

    matcher = cv.BFMatcher(cv.NORM_L2)
    key_left, desc_left = features[0]
    key_right, desc_right = features[1]

    def ratio_matches(source, target):
        return {
            best.queryIdx: best.trainIdx
            for best, second in matcher.knnMatch(source, target, k=2)
            if best.distance < LOWE_RATIO * second.distance
        }

    forward = ratio_matches(desc_left, desc_right)
    reverse = ratio_matches(desc_right, desc_left)
    pairs = [(i, j) for i, j in sorted(forward.items()) if reverse.get(j) == i]
    # SIFT can emit multiple dominant orientations for a single image location.
    pairs = np.unique(
        np.array([[*key_left[i].pt, *key_right[j].pt] for i, j in pairs]).reshape(-1, 4),
        axis=0,
    )
    return pairs[:, :2], pairs[:, 2:], (len(key_left), len(key_right))


def homogeneous(points):
    return np.column_stack((points, np.ones(len(points))))


def normalize_pixels(points):
    center = points.mean(axis=0)
    mean_radius = np.linalg.norm(points - center, axis=1).mean()
    if mean_radius < 1e-12:
        raise np.linalg.LinAlgError("Degenerate point normalization")
    scale = np.sqrt(2) / mean_radius
    transform = np.array([[scale, 0, -scale * center[0]],
                          [0, scale, -scale * center[1]],
                          [0, 0, 1]])
    return homogeneous(points) @ transform.T, transform


def eight_point(left, right):
    """Hartley normalization, linear solve, rank-two projection, denormalization."""
    left, tl = normalize_pixels(left)
    right, tr = normalize_pixels(right)
    design = (right[:, :, None] * left[:, None, :]).reshape(-1, 9)
    _, singular, vt = np.linalg.svd(design, full_matrices=len(design) < 9)
    if singular[7] <= singular[0] * 1e-10:
        raise np.linalg.LinAlgError("Eight-point design has rank below eight")
    u, s, vt_f = np.linalg.svd(vt[-1].reshape(3, 3))
    s[-1] = 0
    fundamental = tr.T @ (u * s) @ vt_f @ tl
    fundamental /= np.linalg.norm(fundamental)
    return fundamental * np.sign(fundamental.flat[np.argmax(np.abs(fundamental))])


def sampson_squared(fundamental, left_h, right_h):
    line_right = left_h @ fundamental.T
    line_left = right_h @ fundamental
    numerator = np.sum(right_h * line_right, axis=1) ** 2
    denominator = np.sum(line_right[:, :2] ** 2 + line_left[:, :2] ** 2, axis=1)
    return numerator / np.maximum(denominator, np.finfo(float).tiny)


def fundamental_ransac(left, right):
    """Seeded 8-point RANSAC with adaptive trial limit and consensus refitting."""
    if len(left) < 8:
        raise ValueError("At least eight matched locations are required")
    generator = np.random.default_rng(SEED)
    left_h, right_h = homogeneous(left), homogeneous(right)
    cutoff = SAMPSON_THRESHOLD ** 2
    best_score = (-1, -np.inf)
    best = None
    limit, trials = 12000, 0
    while trials < limit:
        trials += 1
        sample = generator.choice(len(left), size=8, replace=False)
        try:
            candidate = eight_point(left[sample], right[sample])
        except np.linalg.LinAlgError:
            continue
        errors = sampson_squared(candidate, left_h, right_h)
        inliers = errors <= cutoff
        count = int(inliers.sum())
        score = (count, -float(np.minimum(errors, cutoff).sum()))
        if score > best_score:
            best_score, best = score, inliers
            probability = min((count / len(left)) ** 8, 1 - 1e-12)
            if probability > 0:
                required = int(np.ceil(np.log(1 - 0.999) / np.log1p(-probability)))
                limit = min(limit, max(128, required))

    if best is None or best.sum() < 8:
        raise RuntimeError("RANSAC found no usable fundamental matrix")
    consensus = best
    for _ in range(10):
        fundamental = eight_point(left[consensus], right[consensus])
        errors = sampson_squared(fundamental, left_h, right_h)
        updated = errors <= cutoff
        if np.array_equal(consensus, updated) or updated.sum() < 8:
            break
        consensus = updated
    return fundamental, errors <= cutoff, errors, trials


def camera_matrices(intrinsics, rotation, translation):
    return (
        intrinsics[0] @ np.column_stack((np.eye(3), np.zeros(3))),
        intrinsics[1] @ np.column_stack((rotation, translation)),
    )


def triangulate(left, right, projections):
    """Solve the four linear projective constraints for each homogeneous point."""
    pl, pr = projections
    design = np.stack((left[:, 0:1] * pl[2] - pl[0],
                       left[:, 1:2] * pl[2] - pl[1],
                       right[:, 0:1] * pr[2] - pr[0],
                       right[:, 1:2] * pr[2] - pr[1]), axis=1)
    _, _, vt = np.linalg.svd(design)
    point_h = vt[:, -1]
    result = np.full((len(left), 3), np.nan)
    finite = np.abs(point_h[:, 3]) > 1e-12
    result[finite] = point_h[finite, :3] / point_h[finite, 3:4]
    return result


def two_camera_visibility(points, rotation, translation):
    return (np.isfinite(points).all(axis=1) & (points[:, 2] > 0)
            & ((points @ rotation.T + translation)[:, 2] > 0))


def recover_pose(fundamental, intrinsics, left, right):
    kl, kr = intrinsics
    raw_essential = kr.T @ fundamental @ kl
    u, values, vt = np.linalg.svd(raw_essential)
    # Flip null directions to obtain proper rotations without changing rank-two E.
    u[:, -1] *= np.linalg.det(u)
    vt[-1] *= np.linalg.det(vt)
    average = values[:2].mean()
    essential = (u * [average, average, 0]) @ vt
    w = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    direction = u[:, 2] / np.linalg.norm(u[:, 2])
    normalized_left = (homogeneous(left) @ np.linalg.inv(kl).T)[:, :2]
    normalized_right = (homogeneous(right) @ np.linalg.inv(kr).T)[:, :2]
    candidates = []
    counts = []
    for rotation in (u @ w @ vt, u @ w.T @ vt):
        for translation in (direction, -direction):
            projections = camera_matrices((np.eye(3), np.eye(3)), rotation, translation)
            points = triangulate(normalized_left, normalized_right, projections)
            counts.append(int(two_camera_visibility(points, rotation, translation).sum()))
            candidates.append((rotation, translation))
    selected = int(np.argmax(counts))
    if counts[selected] == 0:
        raise RuntimeError("No essential-matrix pose passes cheirality")
    return *candidates[selected], essential, counts, selected


def refine_pose(rotation, translation, intrinsics, left, right):
    """Refine the cheirality winner while keeping translation on the unit sphere."""
    initial_rotation = cv.Rodrigues(rotation)[0].ravel()
    _, _, tangent = np.linalg.svd(translation.reshape(1, 3))
    tangent = tangent[1:].T
    inv_left, inv_right = (np.linalg.inv(k) for k in intrinsics)
    left_h, right_h = homogeneous(left), homogeneous(right)

    def unpack(parameters):
        relative_rotation = cv.Rodrigues(initial_rotation + parameters[:3])[0]
        direction = translation + tangent @ parameters[3:]
        return relative_rotation, direction / np.linalg.norm(direction)

    def residual(parameters):
        relative_rotation, (x, y, z) = unpack(parameters)
        cross = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
        induced = inv_right.T @ cross @ relative_rotation @ inv_left
        line_right = left_h @ induced.T
        line_left = right_h @ induced
        return (np.sum(right_h * line_right, axis=1)
                / np.sqrt(np.sum(line_right[:, :2] ** 2 + line_left[:, :2] ** 2, axis=1)))

    fit = least_squares(residual, np.zeros(5), loss="soft_l1", f_scale=0.6)
    if not fit.success:
        raise RuntimeError(f"Calibrated pose refinement failed: {fit.message}")
    return unpack(fit.x)


def project(points, projection):
    coordinates = homogeneous(points) @ projection.T
    return coordinates[:, :2] / coordinates[:, 2:3]


def pixels_inside(mask, points):
    height, width = mask.shape
    valid = (np.isfinite(points).all(axis=1) & (points[:, 0] >= 0)
             & (points[:, 0] <= width - 1) & (points[:, 1] >= 0)
             & (points[:, 1] <= height - 1))
    rounded = np.rint(points[valid]).astype(int)
    valid[valid] = mask[rounded[:, 1], rounded[:, 0]] > 0
    return valid


def rectify(images, masks, intrinsics, rotation, translation):
    """Create common-principal-point pinhole cameras using the estimated pose."""
    size = images[0].shape[1::-1]
    distortion = np.zeros(5)
    rl, rr, pl, pr, q, _, _ = cv.stereoRectify(
        intrinsics[0], distortion, intrinsics[1], distortion, size, rotation,
        translation.reshape(3, 1), flags=cv.CALIB_ZERO_DISPARITY, alpha=0.6,
    )
    if abs(pr[1, 3]) > abs(pr[0, 3]) or pr[0, 3] >= 0:
        raise ValueError("Expected horizontal stereo with positive left-to-right disparity")
    rectified_images, rectified_masks = [], []
    for image, mask, k, r, p in zip(images, masks, intrinsics, (rl, rr), (pl, pr)):
        map_x, map_y = cv.initUndistortRectifyMap(k, distortion, r, p, size, cv.CV_32FC1)
        rect_image = cv.remap(image, map_x, map_y, cv.INTER_LINEAR)
        # Requiring full support avoids mixing invalid warp borders into valid pixels.
        rect_mask = cv.remap(mask.astype(np.float32) / 255, map_x, map_y,
                             cv.INTER_LINEAR) >= 1 - 1e-6
        rect_image[~rect_mask] = 0
        rectified_images.append(rect_image)
        rectified_masks.append(rect_mask)
    return RectifiedStereo(tuple(rectified_images), tuple(rectified_masks), (rl, rr), (pl, pr), q)


def rectify_points(points, intrinsic, rect_rotation, rect_projection):
    return cv.undistortPoints(points.reshape(-1, 1, 2), intrinsic, None,
                              R=rect_rotation, P=rect_projection).reshape(-1, 2)
