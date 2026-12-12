"""Pretrained RAFT-Stereo inference, consistency masking and metric-free backprojection."""
from pathlib import Path
import hashlib
import sys
from types import SimpleNamespace
import warnings

import cv2 as cv
import numpy as np

from stereo_geometry import two_camera_visibility


ROOT = Path(__file__).resolve().parent
CHECKPOINT_NAME = "raftstereo-sceneflow.pth"
CONSISTENCY_PX = 1.5
MIN_DISPARITY_PX = 0.5


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def infer_disparities(images, checkpoint, width_limit=1024, iterations=20, device="cpu"):
    """Estimate left and right positive disparities in the full rectified pixel grid."""
    import torch

    if not checkpoint.is_file():
        raise FileNotFoundError(f"Missing RAFT-Stereo checkpoint: {checkpoint}")
    if width_limit < 128 or iterations < 1:
        raise ValueError("RAFT-Stereo requires width limit >= 128 and iterations >= 1")
    if device == "cpu":
        torch.set_num_threads(min(6, torch.get_num_threads()))
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("The installed PyTorch does not expose a CUDA device")

    # Vendored code uses the upstream 'core' module layout.
    sys.path.insert(0, str(ROOT / "third_party" / "raft_stereo"))
    try:
        from core.raft_stereo import RAFTStereo
        from core.utils.utils import InputPadder
    finally:
        sys.path.pop(0)
    args = SimpleNamespace(
        hidden_dims=[128] * 3, context_norm="batch", n_downsample=2,
        n_gru_layers=3, shared_backbone=False, slow_fast_gru=False,
        mixed_precision=False, corr_implementation="reg", corr_levels=4, corr_radius=4,
    )
    model = RAFTStereo(args)
    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict({key.removeprefix("module."): value for key, value in weights.items()})
    model.to(device).eval()

    height, width = images[0].shape[:2]
    infer_width = min(width, width_limit)
    infer_height = round(height * infer_width / width)
    size = (infer_width, infer_height)
    tensors = [
        torch.from_numpy(cv.resize(image, size, interpolation=cv.INTER_AREA))
        .permute(2, 0, 1).unsqueeze(0).to(device, dtype=torch.float32)
        for image in images
    ]
    padder = InputPadder(tensors[0].shape, divis_by=32)

    def predict(first, second):
        a, b = padder.pad(first, second)
        _, output = model(a, b, iters=iterations, test_mode=True)
        return -padder.unpad(output)[0, 0]

    with torch.inference_mode(), warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=FutureWarning,
                                message=r"`torch.cuda.amp.autocast\(args...\)` is deprecated.*")
        warnings.filterwarnings("ignore", category=UserWarning,
                                message=r"torch.meshgrid: in an upcoming release.*")
        print(f"RAFT-Stereo left pass on {device} at {infer_width} × {infer_height}", flush=True)
        left = predict(*tensors).cpu().numpy()
        print("RAFT-Stereo flipped right pass", flush=True)
        right = predict(tensors[1].flip(-1), tensors[0].flip(-1)).flip(-1).cpu().numpy()

    factor = width / infer_width
    return tuple(
        cv.resize(disparity, (width, height), interpolation=cv.INTER_LINEAR) * factor
        for disparity in (left, right)
    ), size


def consistent_left_mask(disparities, masks):
    """Require valid image support and positive, agreeing forward/backward matches."""
    left, right = disparities
    height, width = left.shape
    yy, xx = np.indices(left.shape)
    valid = masks[0] & np.isfinite(left) & (left > MIN_DISPARITY_PX)
    match_x = xx[valid] - left[valid]
    inside = (match_x >= 0) & (match_x <= width - 1)
    y, x = yy[valid][inside], xx[valid][inside]
    match_x = match_x[inside]
    x0 = np.floor(match_x).astype(int)
    x1 = np.ceil(match_x).astype(int)
    fraction = match_x - x0
    d0, d1 = right[y, x0], right[y, x1]
    supported = (masks[1][y, x0] & masks[1][y, x1] & np.isfinite(d0)
                 & np.isfinite(d1) & (d0 > MIN_DISPARITY_PX) & (d1 > MIN_DISPARITY_PX))
    reverse = (1 - fraction) * d0 + fraction * d1
    keep = supported & (np.abs(left[y, x] - reverse) <= CONSISTENCY_PX)
    accepted = np.zeros((height, width), dtype=bool)
    accepted[y[keep], x[keep]] = True
    statistics = {"valid_left_image_pixels": int(masks[0].sum()),
                  "positive_left_disparities": int(valid.sum()),
                  "valid_right_sample_candidates": int(supported.sum()),
                  "consistent_disparities": int(accepted.sum())}
    return accepted, statistics


def backproject(disparity, mask, rectified, rotation, translation):
    """Use rectification Q, then rotate points back into the original left frame."""
    disparity_input = np.where(mask, disparity, 0).astype(np.float32)
    rect_points = cv.reprojectImageTo3D(disparity_input, rectified.Q)[mask]
    # Row-vector form of X_left = R_rect,left^T X_rect.
    points = rect_points @ rectified.rotations[0]
    visible = np.isfinite(rect_points).all(axis=1) & (rect_points[:, 2] > 0)
    visible &= two_camera_visibility(points, rotation, translation)
    final_mask = mask.copy()
    final_mask[mask] = visible
    if not np.any(visible):
        raise RuntimeError("No dense pixels passed mask, consistency and depth checks")
    return points[visible], rectified.images[0][final_mask], final_mask
