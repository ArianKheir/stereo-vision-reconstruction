"""Reproduce the stereo reconstruction and all report figures."""
import argparse
import json
from pathlib import Path
import platform
import warnings

import cv2 as cv
import numpy as np

from dense_stereo import (CHECKPOINT_NAME, CONSISTENCY_PX, MIN_DISPARITY_PX, backproject,
                          consistent_left_mask, infer_disparities, sha256_file)
from mug_placement import (DIAMETER_FRACTION, HANDLE_YAW_DEG, PLANE_THRESHOLD, estimate_tabletop, place_mug,
                           tabletop_reprojection, write_mug_obj)
from stereo_geometry import (LOWE_RATIO, SAMPSON_THRESHOLD, SEED, camera_matrices,
                             feature_matches, fundamental_ransac, pixels_inside, project,
                             recover_pose, rectify, rectify_points, refine_pose, triangulate,
                             two_camera_visibility)
import visuals


ROOT = Path(__file__).resolve().parent


def read_image(path, flags):
    image = cv.imread(str(path), flags)
    if image is None:
        raise FileNotFoundError(f"Unable to read image {path}")
    return image


def load_data(data):
    calibration = json.loads((data / "calibration.json").read_text())
    sides = ("left", "right")
    intrinsics = tuple(np.array(calibration[f"K_{side}"], dtype=float) for side in sides)
    images = tuple(cv.cvtColor(read_image(data / f"{side}.png", cv.IMREAD_COLOR),
                               cv.COLOR_BGR2RGB) for side in sides)
    masks = tuple((read_image(data / f"{side}_valid.png", cv.IMREAD_GRAYSCALE) == 255)
                  .astype(np.uint8) * 255 for side in sides)
    expected = calibration["height"], calibration["width"]
    if any(im.shape[:2] != expected for im in (*images, *masks)):
        raise ValueError(f"Calibration expects images and masks of size {expected[::-1]}")
    return images, masks, intrinsics, calibration


def export_ply(path, points, colors):
    """Write a standard little-endian XYZ + 8-bit RGB vertex table."""
    if points.shape != colors.shape or points.shape[1:] != (3,) or not np.isfinite(points).all():
        raise ValueError("PLY export requires finite XYZ points and one RGB triplet per point")
    data = np.empty(len(points), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                                      ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    data["x"], data["y"], data["z"] = points.T
    data["red"], data["green"], data["blue"] = colors.T
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        "comment Original left-camera coordinates: +X right, +Y down, +Z forward\n"
        "comment Units: stereo baseline equals 1\n"
        f"element vertex {len(points)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
    )
    with path.open("wb") as stream:
        stream.write(header.encode("ascii"))
        data.tofile(stream)


def quantiles(values, probabilities=(.05, .5, .95)):
    return np.quantile(values, probabilities).tolist()


def reconstruct(args):
    cv.setNumThreads(1)
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    images, masks, intrinsics, calibration = load_data(args.data)
    anchor = calibration["suggested_anchor_left_px"]

    left, right, feature_counts = feature_matches(images, masks)
    fundamental, accepted, error_squared, trials = fundamental_ransac(left, right)
    left_inliers, right_inliers = left[accepted], right[accepted]
    r_initial, t_initial, essential, counts, selected = recover_pose(
        fundamental, intrinsics, left_inliers, right_inliers)
    rotation, translation = refine_pose(r_initial, t_initial, intrinsics, left_inliers, right_inliers)
    projections = camera_matrices(intrinsics, rotation, translation)
    print(f"Geometry: {accepted.sum()} inliers from {len(left)} mutual matches", flush=True)

    rectified = rectify(images, masks, intrinsics, rotation, translation)
    rect_points = tuple(
        rectify_points(points, k, r, p)
        for points, k, r, p in zip((left_inliers, right_inliers), intrinsics,
                                   rectified.rotations, rectified.projections)
    )
    rect_left, rect_right = rect_points
    rect_valid = pixels_inside(rectified.masks[0], rect_left)
    rect_valid &= pixels_inside(rectified.masks[1], rect_right)
    if not rect_valid.any():
        raise RuntimeError("Rectification left no shared valid evaluation matches")
    before = np.abs(left_inliers[rect_valid, 1] - right_inliers[rect_valid, 1])
    after = np.abs(rect_left[rect_valid, 1] - rect_right[rect_valid, 1])

    xyz = triangulate(left_inliers, right_inliers, projections)
    visible = two_camera_visibility(xyz, rotation, translation)
    xyz = xyz[visible]
    if not len(xyz):
        raise RuntimeError("Triangulation produced no visible points")
    samples = np.rint(left_inliers[visible]).astype(int)
    sparse_rgb = images[0][samples[:, 1], samples[:, 0]]
    reprojection = [
        np.linalg.norm(project(xyz, camera) - observations[visible], axis=1)
        for camera, observations in zip(projections, (left_inliers, right_inliers))
    ]
    export_ply(output / "sparse_cloud.ply", xyz, sparse_rgb)

    table = estimate_tabletop(args.tabletop, intrinsics, projections, rotation, translation, masks, anchor)
    mug = place_mug(args.data / "mug.obj", table)
    write_mug_obj(output / "mug_placed.obj", mug)
    overlays, boxes, coverage = [], [], []
    for side, image, mask, camera in zip(("left", "right"), images, masks, projections):
        shadow = visuals.contact_shadow(image, camera, table, mug, mask > 0)
        rgb, bounds, count = visuals.rasterize_mug(shadow, camera, mug, table, valid=mask > 0)
        visuals.write_rgb(output / f"mug_{side}.png", rgb)
        overlays.append(rgb)
        boxes.append(bounds)
        coverage.append(count)

    size_scene, viewport_scene = visuals.virtual_camera(table)
    sparse_view, _ = visuals.splat_cloud(xyz, sparse_rgb, size_scene, viewport_scene, sparse=True)
    visuals.write_rgb(output / "sparse_view.png", sparse_view)
    visuals.write_rgb(output / "epipolar.png", visuals.epipolar_figure(
        images, left_inliers, right_inliers, fundamental, error_squared[accepted]))
    visuals.write_rgb(output / "rectified_guides.png", visuals.rectification_figure(
        rectified.images, rect_left, rect_right, rect_valid))
    visuals.write_rgb(output / "tabletop_controls.png", visuals.tabletop_figure(images, table))
    visuals.write_rgb(output / "mug_pair.png", visuals.pair(*overlays))
    visuals.write_rgb(output / "mug_detail.png", visuals.mug_detail(overlays, boxes))
    for side, image, mask in zip(("left", "right"), rectified.images, rectified.masks):
        visuals.write_rgb(output / f"rectified_{side}.png", image)
        if not cv.imwrite(str(output / f"rectified_{side}_valid.png"), mask.astype(np.uint8) * 255):
            raise OSError("Unable to write the rectified validity mask")

    metrics = {
        "runtime": {"python": platform.python_version(), "numpy": np.__version__, "opencv": cv.__version__},
        "image_size_wh": [calibration["width"], calibration["height"]],
        "fundamental": {
            "matrix": fundamental.tolist(), "singular_values": np.linalg.svd(fundamental, compute_uv=False).tolist(),
            "seed": SEED, "keypoint_counts": feature_counts, "mutual_matches": len(left),
            "inliers": int(accepted.sum()), "ransac_trials": trials, "lowe_ratio": LOWE_RATIO,
            "sampson_threshold_px": SAMPSON_THRESHOLD,
            "median_sampson_px": float(np.median(np.sqrt(error_squared[accepted]))),
        },
        "pose": {
            "essential_projected": essential.tolist(), "cheirality_counts": counts,
            "selected_candidate_one_based": selected + 1,
            "initial_R": r_initial.tolist(), "initial_t": t_initial.tolist(),
            "R": rotation.tolist(), "t": translation.tolist(),
            "baseline": float(np.linalg.norm(translation)),
            "P_left": projections[0].tolist(), "P_right": projections[1].tolist(),
        },
        "rectification": {
            "comparison_matches": int(rect_valid.sum()),
            "vertical_before_px": quantiles(before, (.5, .95)),
            "vertical_after_px": quantiles(after, (.5, .95)),
            "rectification_rotations": [r.tolist() for r in rectified.rotations],
            "rectification_projections": [p.tolist() for p in rectified.projections],
            "Q": rectified.Q.tolist(),
        },
        "sparse": {"points": len(xyz), "reprojection_left_px": quantiles(reprojection[0], (.5, .95)),
                   "reprojection_right_px": quantiles(reprojection[1], (.5, .95)),
                   "left_z_scene_units": quantiles(xyz[:, 2])},
        "tabletop": {
            "labels": table.ids, "annotations": len(table.ids), "inliers": int(table.support.sum()),
            "support_ids": [label for label, good in zip(table.ids, table.support) if good],
            "threshold_scene_units": PLANE_THRESHOLD, "normal": table.normal.tolist(), "offset": table.offset,
            "signed_residuals_scene_units": table.residuals.tolist(),
            "inlier_rms_scene_units": float(np.sqrt(np.mean(table.residuals[table.support] ** 2))),
            "mean_opposite_edge_lengths_scene_units": table.dimensions.tolist(),
            "median_reprojection_support_px": [
                float(np.median(e[table.support])) for e in tabletop_reprojection(table, projections)
            ],
        },
        "mug": {
            "anchor_pixel_left": anchor, "anchor_scene_units": table.anchor.tolist(),
            "projected_anchor_right_px": project(table.anchor.reshape(1, 3), projections[1])[0].tolist(),
            "axes_world_from_local": mug.axes.tolist(), "uniform_scale": mug.scale,
            "diameter_fraction": DIAMETER_FRACTION, "yaw_deg_from_near_rim": HANDLE_YAW_DEG, "body_diameter_scene_units": mug.diameter,
            "height_scene_units": mug.height, "maximum_base_plane_gap_scene_units": mug.base_gap,
            "visible_pixels_in_overlays": coverage, "triangles": len(mug.triangles),
        },
    }

    if not args.sparse_only:
        add_dense(args, metrics, rectified, rotation, translation, table, mug, (
            rect_left, rect_right, rect_valid), (size_scene, viewport_scene))
    path = output / ("metrics_sparse.json" if args.sparse_only else "metrics.json")
    path.write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")
    print(f"Wrote {path}", flush=True)


def add_dense(args, metrics, rectified, rotation, translation, table, mug, matches, viewport):
    import torch

    output = args.output
    disparity, inference_size = infer_disparities(
        rectified.images, args.checkpoint, args.model_width, args.iterations, args.device)
    accepted, statistics = consistent_left_mask(disparity, rectified.masks)
    dense_xyz, dense_rgb, valid = backproject(disparity[0], accepted, rectified, rotation, translation)
    export_ply(output / "dense_cloud.ply", dense_xyz, dense_rgb)
    np.savez_compressed(output / "disparity.npz", disparity_left=disparity[0],
                        disparity_right=disparity[1], dense_valid=valid)
    print(f"Dense reconstruction: {len(dense_xyz):,} colored points", flush=True)

    low, high = np.quantile(disparity[0][valid], [.02, .98])
    visuals.write_rgb(output / "disparity.png", visuals.disparity_figure(disparity[0], valid, low, high))
    dense_view, _ = visuals.splat_cloud(dense_xyz, dense_rgb, *viewport)
    visuals.write_rgb(output / "dense_view.png", dense_view)
    size_detail, camera_detail = visuals.virtual_camera(table, focus="tabletop")
    tabletop_scene, depth = visuals.splat_cloud(dense_xyz, dense_rgb, size_detail, camera_detail)
    tabletop_scene, depth = visuals.show_fitted_tabletop(tabletop_scene, depth, camera_detail, table)
    tabletop_scene = visuals.contact_shadow(tabletop_scene, camera_detail, table, mug, np.isfinite(depth))
    # Permit the slight depth noise around the real tabletop/virtual base contact.
    viewport_depth = np.maximum(depth + .015, 1e-6)
    tabletop_scene, _, rendered = visuals.rasterize_mug(tabletop_scene, camera_detail, mug, table,
                                                        scene_depth=viewport_depth)
    visuals.write_rgb(output / "mug_scene.png", tabletop_scene)

    left, right, evaluation_mask = matches
    evaluation_mask = evaluation_mask & pixels_inside(valid, left)
    # Sample neural disparity at subpixel feature locations using the full-resolution grid.
    map_x = left[evaluation_mask, 0].astype(np.float32).reshape(-1, 1)
    map_y = left[evaluation_mask, 1].astype(np.float32).reshape(-1, 1)
    predicted = cv.remap(disparity[0], map_x, map_y, cv.INTER_LINEAR).ravel()
    measured = left[evaluation_mask, 0] - right[evaluation_mask, 0]
    metrics["runtime"]["torch"] = torch.__version__
    metrics["dense"] = {
        **statistics, "points": len(dense_xyz), "checkpoint": args.checkpoint.name,
        "checkpoint_sha256": sha256_file(args.checkpoint), "model": "RAFT-Stereo",
        "model_input_wh": inference_size, "iterations_each_pass": args.iterations,
        "device": args.device, "minimum_disparity_px": MIN_DISPARITY_PX,
        "consistency_threshold_px": CONSISTENCY_PX,
        "coverage_of_valid_left": len(dense_xyz) / statistics["valid_left_image_pixels"],
        "display_disparity_range_px": [float(low), float(high)],
        "left_z_scene_units": quantiles(dense_xyz[:, 2]),
        "rectified_sift_comparison_matches": len(predicted),
        "disparity_error_vs_sift_px": quantiles(np.abs(predicted - measured), (.5, .95)),
        "mug_scene_visible_pixels": rendered,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--tabletop", type=Path, default=ROOT / "tabletop_matches.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "pretrained" / CHECKPOINT_NAME)
    parser.add_argument("--model-width", type=int, default=1024, help="maximum inference width before padding")
    parser.add_argument("--iterations", type=int, default=20, help="RAFT updates per direction")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--sparse-only", action="store_true", help="run geometry and original-view overlays only")
    args = parser.parse_args()
    with warnings.catch_warnings():
        # NumPy 2.0's Accelerate build can report spurious BLAS flags for finite
        # matmul results on macOS. Leave warnings from other operations enabled.
        blas = np.__config__.CONFIG["Build Dependencies"]["blas"]["name"]
        if blas == "accelerate":
            warnings.filterwarnings(
                "ignore", message=r"(divide by zero|overflow|invalid value) encountered in matmul",
                category=RuntimeWarning,
            )
        reconstruct(args)


if __name__ == "__main__":
    main()
