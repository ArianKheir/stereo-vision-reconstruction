"""Triangulate hand-marked tabletop landmarks, fit a plane and place the OBJ mesh."""
import csv
from dataclasses import dataclass
from itertools import combinations

import numpy as np

from stereo_geometry import pixels_inside, project, triangulate, two_camera_visibility


PLANE_THRESHOLD = 0.08  # baseline units
DIAMETER_FRACTION = 0.13
HANDLE_YAW_DEG = -40


@dataclass
class Tabletop:
    ids: list
    pixels: tuple
    points: np.ndarray
    support: np.ndarray
    corners: np.ndarray
    normal: np.ndarray
    offset: float
    anchor: np.ndarray
    dimensions: np.ndarray
    residuals: np.ndarray


@dataclass
class Mug:
    vertices: np.ndarray
    triangles: np.ndarray
    normals: np.ndarray
    axes: np.ndarray
    scale: float
    diameter: float
    height: float
    base_gap: float


def unit(vector):
    return vector / np.linalg.norm(vector)


def fit_plane(points):
    """Exhaustively test 3-point samples, then fit orthogonal least squares."""
    best_score = (-1, -np.inf)
    best = None
    for sample in combinations(range(len(points)), 3):
        a, b, c = points[list(sample)]
        normal = np.cross(b - a, c - a)
        if np.linalg.norm(normal) < 1e-8:
            continue
        residuals = np.abs((points - a) @ unit(normal))
        support = residuals <= PLANE_THRESHOLD
        score = (int(support.sum()), -np.minimum(residuals, PLANE_THRESHOLD).sum())
        if score > best_score:
            best_score, best = score, support
    if best is None or best.sum() < 4:
        raise ValueError("Too few non-collinear tabletop landmarks for a robust plane")
    support = best
    for _ in range(10):
        center = points[support].mean(axis=0)
        _, _, vt = np.linalg.svd(points[support] - center)
        normal = vt[-1]
        updated = np.abs((points - center) @ normal) <= PLANE_THRESHOLD
        if np.array_equal(support, updated) or updated.sum() < 4:
            break
        support = updated
    # The scene is viewed from above the tabletop, so the up normal faces camera 0.
    if normal @ -center < 0:
        normal = -normal
    return normal, -normal @ center, best if updated.sum() < 4 else updated


def estimate_tabletop(path, intrinsics, projections, rotation, translation, masks, anchor_pixel):
    with path.open(newline="") as stream:
        landmarks = list(csv.DictReader(stream))
    ids = [row["id"] for row in landmarks]
    pixels = tuple(
        np.array([[float(row[f"{side}_x"]), float(row[f"{side}_y"])] for row in landmarks])
        for side in ("left", "right")
    )
    if not all(pixels_inside(mask, points).all() for mask, points in zip(masks, pixels)):
        raise ValueError("A tabletop correspondence lies outside its valid image mask")
    xyz = triangulate(*pixels, projections)
    if not two_camera_visibility(xyz, rotation, translation).all():
        raise ValueError("A tabletop correspondence triangulates behind a camera")

    normal, offset, support = fit_plane(xyz)
    residuals = xyz @ normal + offset
    corners = xyz[[row["role"] == "boundary" for row in landmarks]]
    if len(corners) != 4:
        raise ValueError("Supply the four tabletop boundary landmarks in cyclic order")
    corners = corners - (corners @ normal + offset)[:, None] * normal
    sides = np.linalg.norm(np.roll(corners, -1, axis=0) - corners, axis=1)
    dimensions = (sides[:2] + sides[2:]) / 2

    ray = np.linalg.solve(intrinsics[0], np.r_[anchor_pixel, 1])
    incidence = normal @ ray
    if abs(incidence) < 1e-8:
        raise ValueError("Anchor ray is parallel to tabletop")
    anchor = (-offset / incidence) * ray
    edge = np.roll(corners, -1, axis=0) - corners
    signed = np.cross(edge, anchor - corners) @ normal
    if anchor[2] <= 0 or (np.any(signed > 0) and np.any(signed < 0)):
        raise ValueError("Suggested anchor ray does not intersect the tabletop interior")
    return Tabletop(ids, pixels, xyz, support, corners, normal, offset, anchor, dimensions, residuals)


def load_obj(path):
    vertices, triangles = [], []
    with path.open() as stream:
        for line in stream:
            fields = line.split()
            if not fields:
                continue
            if fields[0] == "v":
                vertices.append([float(number) for number in fields[1:4]])
            elif fields[0] == "f":
                indices = [int(token.split("/")[0]) for token in fields[1:]]
                indices = [i - 1 if i > 0 else len(vertices) + i for i in indices]
                # Supplied OBJ uses convex quads and one convex base polygon.
                triangles.extend((indices[0], a, b) for a, b in zip(indices[1:], indices[2:]))
    return np.array(vertices), np.array(triangles)


def place_mug(mesh_path, table):
    vertices, triangles = load_obj(mesh_path)
    local_range = np.ptp(vertices, axis=0)
    # Local +X contains the handle. Local Y span is the mug body diameter.
    if abs(vertices[:, 2].min()) > 1e-9:
        raise ValueError("The supplied mug base must lie at local Z = 0")
    diameter = DIAMETER_FRACTION * table.dimensions.min()
    scale = diameter / local_range[1]
    near_edge = unit(table.corners[2] - table.corners[3])
    table_forward = np.cross(table.normal, near_edge)
    yaw = np.deg2rad(HANDLE_YAW_DEG)
    axis_x = np.cos(yaw) * near_edge + np.sin(yaw) * table_forward
    axes = np.column_stack((axis_x, np.cross(table.normal, axis_x), table.normal))
    placed = (scale * vertices) @ axes.T + table.anchor

    # Area-weighted vertex normals provide a smooth shaded projection.
    corners = placed[triangles]
    face_normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    normals = np.zeros_like(placed)
    for vertex in range(3):
        np.add.at(normals, triangles[:, vertex], face_normals)
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    normals /= np.maximum(lengths, 1e-12)
    base_gap = np.max(np.abs(placed[vertices[:, 2] == 0] @ table.normal + table.offset))
    # Verify the body and handle footprint lies inside all tabletop rim edges.
    edges = np.roll(table.corners, -1, axis=0) - table.corners
    orientation = np.sign(np.cross(edges, table.anchor - table.corners) @ table.normal)
    for corner, edge, sign in zip(table.corners, edges, orientation):
        if np.any(sign * (np.cross(edge, placed - corner) @ table.normal) < -1e-10):
            raise ValueError("Placed mug extends over the tabletop boundary")
    return Mug(placed, triangles, normals, axes, scale, float(diameter),
               float(scale * local_range[2]), float(base_gap))


def write_mug_obj(path, mug):
    with path.open("w") as stream:
        stream.write("# Mug in original left-camera coordinates, baseline units\n")
        for vertex in mug.vertices:
            stream.write("v {:.10f} {:.10f} {:.10f}\n".format(*vertex))
        for triangle in mug.triangles + 1:
            stream.write("f {} {} {}\n".format(*triangle))


def tabletop_reprojection(table, projections):
    return [
        np.linalg.norm(project(table.points, p) - observed, axis=1)
        for p, observed in zip(projections, table.pixels)
    ]
