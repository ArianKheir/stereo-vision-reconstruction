# Project 02 · Stereo Vision

**Arian Kheirnadish** · Student ID **40231413**  
3D Computer Vision · Computer Engineering Department · Amirkabir University of Technology

This project estimates stereo geometry for the provided Middlebury Playtable photographs, reconstructs the scene at a unit baseline, and places the supplied mug on the reconstructed tabletop.

Part 3 triangulates the accepted feature matches. The resulting PLY samples parts of the scene with repeatable features, such as toy edges and printed patterns. Part 5 uses dense disparity to recover visible surfaces such as the tabletop and chairs. Figure 3 shows both clouds from the same viewpoint.

## Results

| Sparse cloud · 1,014 points | Dense cloud · 792,002 points |
| --- | --- |
| [![Oblique view of the triangulated SIFT points](results/sparse_view.png)](results/sparse_view.png) | [![Dense reconstruction of the tabletop, chairs, and shelves from the same viewpoint](results/dense_view.png)](results/dense_view.png) |

| Rectified stereo pair | Estimated disparity |
| --- | --- |
| [![Left and right rectified images with common horizontal guides](results/rectified_guides.png)](results/rectified_guides.png) | [![Dense left-view disparity showing depth across the scene](results/disparity.png)](results/disparity.png) |

**Virtual mug.** The same fitted 3D mug pose projected into the original left and right photographs.

[![A teal mug placed on the tabletop in both original images](results/mug_pair.png)](results/mug_pair.png)

[Project report](Project_02_Report.pdf) · [Sparse PLY](results/sparse_cloud.ply) · [Dense PLY](results/dense_cloud.ply) · [Placed mug mesh](results/mug_placed.obj)

## Install and run

The repository includes the course data and RAFT-Stereo inference modules. Python 3.9–3.12 is the intended environment. The reference run used Python 3.9 on Apple Silicon with CPU inference.

Download `raftstereo-sceneflow.pth` and save it as `pretrained/raftstereo-sceneflow.pth` before running dense reconstruction. Create the `pretrained/` directory if needed. [Official RAFT-Stereo checkpoint](https://drive.google.com/file/d/1WqCGS2DikrBE8Ax0Z52pTtyCLvkt8lR5/view)

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python run.py
python make_report.py
```

On Linux, you can install the CPU-only PyTorch wheel before `pip install -r requirements.txt` with `python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu`. The default run is CPU-compatible and completes both neural inference passes. Use `--device cuda` with a CUDA-enabled PyTorch install. To regenerate without overwriting the delivered results, run `python run.py --output reproduced`, then `python make_report.py --results reproduced --output Project_02_Reproduced.pdf`.

`python run.py --help` lists overrides for paths, model width and iteration count. `--sparse-only` runs geometry, sparse reconstruction and the original-view mug overlays. It writes `metrics_sparse.json` and can be used for a quick check. To regenerate the four-page report, use results from the full run.

## Reference results

| Measurement | Result |
| --- | ---: |
| RANSAC inliers out of 1,133 tentative matches | 1,014 |
| Median vertical mismatch on the same 1,001 valid correspondences | 31.213 px → 0.119 px |
| Median sparse reprojection error, left and right | 0.060 px / 0.059 px |
| Tabletop plane RMS on 10 landmarks | 0.039 baseline units |
| Colored dense vertices | 792,002 |
| Coverage of the valid rectified left image | 66.9% |

## Submission contents

| Path | Contents |
| --- | --- |
| `Project_02_Report.pdf` | Four-page report with figures and measured results |
| `results/sparse_cloud.ply` | Colorized, finite, positive-depth triangulated matches |
| `results/dense_cloud.ply` | Masked, left–right-consistent neural stereo reconstruction |
| `results/mug_placed.obj` | Supplied mesh transformed into the scene coordinate system |
| `results/mug_left.png`, `results/mug_right.png` | Full-resolution overlays in the original views |
| `results/metrics.json` | Counts, matrices, measurement quantiles, plane and object pose |
| `results/disparity.npz` | Left and right disparity fields in full rectified pixels and the accepted dense mask |
| `results/*.png` | Epipolar and rectification diagnostics, tabletop marks, and sparse, dense and mug views |
| `tabletop_matches.csv` | Manually marked original-image coordinates for the tabletop rim and toy contact points |
| `data/`, `third_party/raft_stereo/` | Course inputs and vendored MIT-licensed RAFT-Stereo inference code |

Both binary PLY files use `float32` XYZ and three `uint8` RGB properties. Import either PLY together with `mug_placed.obj` in a 3D viewer using a common axis convention and unit scale. All three files share the original left camera’s coordinates (+X right, +Y down, +Z forward). The camera baseline is one scene unit.

## Methods and assumptions

1. **Fundamental matrix.** `stereo_geometry.py` extracts SIFT inside the supplied masks after erosion by 5 px. Bilateral Lowe ratio 0.77 and mutual nearest-neighbor filtering determine the tentative pairs. Seeded RANSAC samples eight distinct correspondences. Hartley normalization, SVD rank-two projection, and a 1.2 px Sampson threshold yield the consensus matrix. The saved lines satisfy the convention `x_right.T @ F @ x_left = 0`.
2. **Pose and rectification.** The essential matrix is obtained from the supplied intrinsics and estimated F. Its two leading singular values are equalized, and the pose with the most positive-depth points in both cameras is selected. A five-parameter soft-L1 refinement minimizes calibrated Sampson residuals while holding the baseline at 1. The supplied intrinsics are fixed and distortion is assumed zero. Rectification uses a common principal point and `alpha=0.6`. A rectified pixel is valid when the original mask gives full bilinear support. Both mismatch measurements use the same inliers whose warped samples are valid in both views.
3. **Sparse geometry.** Homogeneous DLT triangulation uses the final calibrated cameras. Retained points are finite and in front of both cameras. Colors are sampled at the observed left pixel. Reprojection error is Euclidean distance in the original image, reported separately for each camera.
4. **Virtual mug.** Hand marks identify four cyclic rim corners and visible toy contact points on the tabletop. Exhaustive 3-point consensus with a 0.08-unit cutoff and an orthogonal least-squares refit estimate the plane. The normal facing the cameras defines up. The suggested left-image placement pixel is intersected with the plane. The mug’s body diameter is 13% of the shorter tabletop dimension, its local +Z aligns with the normal, and its handle is rotated −40° from the near-rim axis around that normal. The same transformed vertices are used for both z-buffered overlays and the 3D view. In that view, pale green marks the fitted tabletop through gaps in the dense cloud.
5. **Dense geometry.** `dense_stereo.py` runs RAFT-Stereo with the official Scene Flow weights, a maximum input width of 1,024 px and 20 updates per pass. The second pass reverses the views and flips them horizontally. Both outputs are converted to positive disparity in full rectified pixels. The acceptance mask requires a positive disparity above 0.5 px, valid source and target mask support and left–right agreement within 1.5 px. Q backprojects each valid pixel, the inverse left rectification rotation returns it to the common frame, and the rectified left image supplies color. Agreement with sparse SIFT disparity is a consistency check. Textureless surfaces, depth boundaries and occlusions can leave holes or noise.

## Sources

- Scharstein et al., *High-Resolution Stereo Datasets with Subpixel-Accurate Ground Truth*, GCPR 2014. Course photographs were derived from the [Middlebury 2014 Playtable scene](https://vision.middlebury.edu/stereo/data/scenes2014/).
- Lipson, Teed, and Deng, *RAFT-Stereo*, 3DV 2021. The [paper](https://arxiv.org/abs/2109.07547) describes the model. Inference code is vendored from [Princeton Vision & Learning Lab commit `6e93ed2`](https://github.com/princeton-vl/RAFT-Stereo/tree/6e93ed2169bd858dbb43033988563f3b0bb49506). Its MIT license is included.
- Checkpoint SHA-256 `ba75bdcb379b4c3942d1e714565d0e66e6b2450a3da8129f54073302d67e0a6d`.

AI tools assisted with implementation, debugging, and report preparation. The code, marked correspondences and output measurements are included for reproducibility.
