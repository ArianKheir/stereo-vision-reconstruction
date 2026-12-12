"""Generate the four-page report directly from pipeline measurements and figures."""
import argparse
from io import BytesIO
import json
from pathlib import Path
from PIL import Image
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph
import reportlab


ROOT = Path(__file__).resolve().parent
AUTHOR = "Arian Kheirnadish"
STUDENT_ID = "40231413"
PAGE_WIDTH, PAGE_HEIGHT = A4
MARGIN = 42
WIDTH = PAGE_WIDTH - 2 * MARGIN
INK = colors.HexColor("#192A38")
SUBTLE = colors.HexColor("#44596B")
TEAL = colors.HexColor("#076E73")
RULE = colors.HexColor("#C9D9E1")
PANEL = colors.HexColor("#EFF5F6")
WHITE = colors.white
DARK = colors.HexColor("#15212D")


def register_fonts():
    font_dir = Path(reportlab.__file__).resolve().parent / "fonts"
    pdfmetrics.registerFont(TTFont("Vera", str(font_dir / "Vera.ttf")))
    pdfmetrics.registerFont(TTFont("VeraBold", str(font_dir / "VeraBd.ttf")))
    pdfmetrics.registerFont(TTFont("VeraItalic", str(font_dir / "VeraIt.ttf")))
    pdfmetrics.registerFontFamily("Vera", normal="Vera", bold="VeraBold",
                                  italic="VeraItalic", boldItalic="VeraBold")


class Report:
    def __init__(self, path, figures, metrics):
        register_fonts()
        self.c = canvas.Canvas(str(path), pagesize=A4, pageCompression=1)
        self.c.setTitle("Stereo Vision | 3D Computer Vision Project 2")
        self.c.setAuthor(AUTHOR)
        self.c.setSubject(f"Amirkabir University of Technology • Student ID {STUDENT_ID}")
        self.figures = figures
        self.metrics = metrics

    def text(self, x, top, value, size=10, color=INK, font="Vera", align="left"):
        self.c.setFillColor(color)
        self.c.setFont(font, size)
        baseline = PAGE_HEIGHT - top - size * .82
        method = {"left": self.c.drawString, "right": self.c.drawRightString}[align]
        method(x, baseline, str(value))

    def para(self, x, top, content, width=WIDTH, size=9.6, leading=14, color=INK):
        style = ParagraphStyle("Report body", fontName="Vera", fontSize=size, leading=leading,
                               textColor=color, splitLongWords=False)
        paragraph = Paragraph(content, style)
        _, height = paragraph.wrap(width, PAGE_HEIGHT)
        paragraph.drawOn(self.c, x, PAGE_HEIGHT - top - height)
        return top + height

    def rule(self, top, x=MARGIN, width=WIDTH, color=RULE):
        self.c.setStrokeColor(color)
        self.c.setLineWidth(.6)
        self.c.line(x, PAGE_HEIGHT - top, x + width, PAGE_HEIGHT - top)

    def rect(self, x, top, width, height, color):
        self.c.setFillColor(color)
        self.c.rect(x, PAGE_HEIGHT - top - height, width, height, fill=1, stroke=0)

    def heading(self, page, title):
        self.text(MARGIN, 34, "3D COMPUTER VISION  /  PROJECT 02", 8.3, TEAL, "VeraBold")
        self.text(PAGE_WIDTH - MARGIN, 34, "AMIRKABIR UNIVERSITY OF TECHNOLOGY",
                  7.6, SUBTLE, "VeraBold", "right")
        self.rule(51)
        self.c.bookmarkPage(f"page-{page}")
        self.c.addOutlineEntry(title, f"page-{page}", 0)
        if page > 1:
            self.text(MARGIN, 69, title, 30, INK, "VeraBold")

    def footer(self, page):
        self.rule(797)
        self.text(MARGIN, 810, f"{AUTHOR}   /   {STUDENT_ID}", 8.4, SUBTLE)
        self.text(PAGE_WIDTH - MARGIN, 810, f"{page} / 4", 8.4, TEAL, "VeraBold", "right")
        self.c.showPage()

    def figure(self, name, x, top, width, height=None, filler=WHITE):
        path = self.figures / name
        with Image.open(path) as image:
            iw, ih = image.size
            natural = width * ih / iw
            if height is None:
                height = natural
            scale = min(height / ih, width / iw)
            w, h = iw * scale, ih * scale
            # Embed photographs at up to 300 dpi while retaining full PNGs in results/.
            image.thumbnail((round(w * 300 / 72), round(h * 300 / 72)), Image.Resampling.LANCZOS)
            if name in {"disparity.png", "sparse_view.png"}:
                embedded = ImageReader(image.copy())
            else:
                compressed = BytesIO()
                image.convert("RGB").save(compressed, "JPEG", quality=94, subsampling=0, optimize=True)
                compressed.seek(0)
                embedded = ImageReader(compressed)
        if abs(w - width) > .01 or abs(h - height) > .01:
            self.rect(x, top, width, height, filler)
        self.c.drawImage(embedded, x + (width - w) / 2, PAGE_HEIGHT - top - (height + h) / 2,
                         width=w, height=h)
        return top + height

    def caption(self, top, index, content, x=MARGIN, width=WIDTH):
        return self.para(x, top, f'<font color="#076E73"><b>FIG. {index:02d}</b></font>  {content}',
                         width, 8.25, 11.6, SUBTLE)

    def view_labels(self, top, x=MARGIN, width=WIDTH):
        self.text(x, top, "LEFT VIEW", 7.6, TEAL, "VeraBold")
        self.text(x + width / 2 + 3, top, "RIGHT VIEW", 7.6, TEAL, "VeraBold")

    def metric_cards(self, top, items):
        gap = 10
        w = (WIDTH - gap * (len(items) - 1)) / len(items)
        for index, (value, label) in enumerate(items):
            x = MARGIN + (gap + w) * index
            self.rect(x, top, w, 62, PANEL)
            self.text(x + 12, top + 12, value, 20, TEAL, "VeraBold")
            self.text(x + 12, top + 43, label, 8.05, SUBTLE)

    def subhead(self, top, value, x=MARGIN):
        self.text(x, top, value, 9.2, TEAL, "VeraBold")

    def rows(self, top, headers, rows, x=MARGIN, width=WIDTH):
        columns = [x + width * .63, x + width * .98]
        self.rect(x, top, width, 22, PANEL)
        self.text(x + 8, top + 7, headers[0], 8.4, TEAL, "VeraBold")
        for position, title in zip(columns, headers[1:]):
            self.text(position, top + 7, title, 8.4, TEAL, "VeraBold", "right")
        for i, row in enumerate(rows):
            y = top + 22 + 22 * i
            self.text(x + 8, y + 7, row[0], 8.9)
            for position, value in zip(columns, row[1:]):
                self.text(position, y + 7, value, 8.7, INK, "VeraBold", "right")
            self.rule(y + 22, x, width)
        return top + 22 + 22 * len(rows)

    def epipolar_page(self):
        f = self.metrics["fundamental"]
        r = self.metrics["rectification"]
        self.heading(1, "Fundamental matrix")
        self.text(MARGIN, 72, "Stereo vision", 44, INK, "VeraBold")
        self.text(MARGIN, 126, "Two-view reconstruction and virtual mug placement", 13, SUBTLE)
        self.text(MARGIN, 155, AUTHOR, 10.5, INK, "VeraBold")
        self.text(MARGIN + 131, 155, f"Student ID {STUDENT_ID}", 10.5, SUBTLE)
        self.metric_cards(182, [
            (f'{f["inliers"]:,}', "Fundamental-matrix inliers"),
            (f'{r["vertical_after_px"][0]:.3f} px', "Median rectified row error"),
            (f'{self.metrics["dense"]["points"]:,}', "Colored dense vertices"),
        ])
        self.subhead(270, "01  /  Fundamental matrix estimation")
        self.para(MARGIN, 290,
                  f'SIFT detected {f["keypoint_counts"][0]:,} left and {f["keypoint_counts"][1]:,} right '
                  f'keypoints inside the supplied validity masks, eroded by 5 px. Bilateral '
                  f'{f["lowe_ratio"]:.2f} Lowe-ratio and mutual nearest-neighbor checks retained '
                  f'{f["mutual_matches"]:,} unique coordinate pairs. Seeded RANSAC drew eight distinct '
                  f'pairs per trial and used a {f["sampson_threshold_px"]:.1f} px Sampson-distance cutoff.')
        self.para(MARGIN, 352,
                  'For each hypothesis, translate each camera’s sample to zero mean and scale it to '
                  'mean radius √2. Solve the homogeneous linear system, zero the smallest singular '
                  'value, denormalize and refit on the consensus. The fitted matrix satisfies '
                  '<i>x</i><sub>R</sub><super>T</super> <b>F</b> <i>x</i><sub>L</sub> ≈ 0.')
        self.rect(MARGIN, 407, WIDTH, 85, PANEL)
        self.text(MARGIN + 12, 419, "F  /  UNIT FROBENIUS NORM", 8.1, TEAL, "VeraBold")
        for index, row in enumerate(f["matrix"]):
            self.text(MARGIN + 12, 439 + index * 13, "   ".join(f"{term:+.5e}" for term in row),
                      9.4, INK, "Courier")
        self.text(MARGIN + 325, 437, f'{f["inliers"] / f["mutual_matches"]:.1%} inliers', 10, INK, "VeraBold")
        self.text(MARGIN + 325, 455, f'{f["median_sampson_px"]:.3f} px median Sampson distance', 8, SUBTLE)
        self.text(MARGIN + 325, 470, f'{f["ransac_trials"]} RANSAC trials', 8, SUBTLE)
        self.view_labels(513)
        end = self.figure("epipolar.png", MARGIN, 529, WIDTH)
        self.caption(end + 9, 1, "Six sampled inliers in the original views. Each numbered circle "
                     "is paired with the same-colored epipolar line computed from its match in the opposite camera.")
        self.para(MARGIN, 748, "Source imagery is the course’s resized and right-warped Middlebury 2014 "
                  "Playtable stereo pair [1].", size=8.6, leading=12, color=SUBTLE)
        self.footer(1)

    def geometry_page(self):
        p, r, sparse = (self.metrics[key] for key in ("pose", "rectification", "sparse"))
        self.heading(2, "Rectification and 3D")
        self.subhead(115, "02  /  Calibrated stereo rectification")
        self.para(MARGIN, 135,
                  f'Compute <b>E</b> = <b>K</b><sub>R</sub><super>T</super> <b>F</b> <b>K</b><sub>L</sub> '
                  'and project its singular values to (s, s, 0). Triangulated positive-depth counts '
                  f'for the four pose candidates were {", ".join(map(str, p["cheirality_counts"]))} '
                  f'in enumeration order. Refine candidate {p["selected_candidate_one_based"]} on the same '
                  'inliers with a soft-L1 Sampson loss, constraining translation to unit length.')
        self.para(MARGIN, 185, 'Warp with the estimated calibrated pose and zero distortion. The rectified cameras '
                  'share a focal length and principal point. Evaluate before and after on the same inliers that '
                  'land inside both rectified validity masks.')
        self.view_labels(231)
        end = self.figure("rectified_guides.png", MARGIN, 246, WIDTH)
        self.caption(end + 8, 2, "Shared horizontal lines at rows chosen from six left inliers. "
                     "The same-colored right markers show the remaining vertical offset.")
        before, after = r["vertical_before_px"], r["vertical_after_px"]
        self.rows(465, ("Vertical mismatch (px)", "Before", "After"), [
            (f'Median |yL − yR| on {r["comparison_matches"]:,} matches', f"{before[0]:.3f}", f"{after[0]:.3f}"),
            ("95th percentile", f"{before[1]:.3f}", f"{after[1]:.3f}"),
        ])
        self.subhead(555, "03  /  3D reconstruction from feature matches")
        end = self.para(
            MARGIN, 570,
            'DLT triangulates the RANSAC inliers with <b>K</b><sub>L</sub>[<b>I</b>|0] and '
            '<b>K</b><sub>R</sub>[<b>R</b>|<i>t</i>]. The sparse PLY retains finite points with '
            'positive depth in both views and takes RGB from the original left image. Median reprojection error is '
            f'<b>{sparse["reprojection_left_px"][0]:.3f} px</b> (left) and '
            f'<b>{sparse["reprojection_right_px"][0]:.3f} px</b> (right).',
            size=9, leading=11,
        )
        gap = 12
        photo_width = (WIDTH - gap) / 2
        dense_x = MARGIN + photo_width + gap
        dense = self.metrics["dense"]
        self.text(MARGIN, end + 4, f'SPARSE  /  {sparse["points"]:,} POINTS', 7.6, TEAL, "VeraBold")
        self.text(dense_x, end + 4, f'DENSE  /  {dense["points"]:,} POINTS', 7.6, TEAL, "VeraBold")
        top = end + 16
        self.figure("dense_view.png", dense_x, top, photo_width)
        end = self.figure("sparse_view.png", MARGIN, top, photo_width)
        self.caption(end + 6, 3, "Both PLYs from the same virtual camera. SIFT matches cluster on textured "
                     "regions, leaving gaps on the plain furniture. Dense disparity recovers more of those "
                     "surfaces (page 4).")
        self.footer(2)

    def placement_page(self):
        t, m = self.metrics["tabletop"], self.metrics["mug"]
        self.heading(3, "Mug on the tabletop")
        self.subhead(115, "04  /  Table plane and shared object pose")
        self.para(MARGIN, 135,
                  f'Manually pair {t["annotations"]} landmarks at the tabletop rim and toy contact points. '
                  f'After triangulation, test all noncollinear triples using a {t["threshold_scene_units"]:.2f}-unit '
                  f'plane distance cutoff and refit the {t["inliers"]} retained landmarks by orthogonal least squares. '
                  'Orient the normal toward the cameras to define up.')
        self.view_labels(194)
        end = self.figure("mug_pair.png", MARGIN, 210, WIDTH)
        self.caption(end + 8, 4, "One transformed mug mesh projected with the two original cameras. "
                     "Depth-tested triangles resolve mug self-occlusion. The contact shadow lies on the fitted plane.")
        large, gap = 285, 13
        small_x, small_w = MARGIN + large + gap, WIDTH - large - gap
        end = self.figure("mug_scene.png", MARGIN, 430, large, filler=DARK)
        self.caption(end + 7, 5, "Oblique 3D view of the cloud and mug. Pale green marks the fitted "
                     "tabletop in the point cloud’s gaps.",
                     width=large)
        end = self.figure("mug_detail.png", small_x, 430, small_w)
        self.caption(end + 5, 6, "Enlarged left and right projections.", small_x, small_w)
        end = self.figure("tabletop_controls.png", small_x, 523, small_w)
        self.caption(end + 5, 7, "Rim and contact marks. Pink was rejected.", small_x, small_w)
        self.rect(MARGIN, 636, WIDTH, 132, PANEL)
        n = ", ".join(f"{component:+.3f}" for component in t["normal"])
        dim = " × ".join(f"{edge:.2f}" for edge in t["mean_opposite_edge_lengths_scene_units"])
        ax, ay = m["anchor_pixel_left"]
        self.subhead(649, "Placement in baseline units", MARGIN + 12)
        self.para(MARGIN + 12, 668,
                  f'<b>Plane.</b> n = ({n}), offset d = {t["offset"]:.3f} in '
                  f'n<super>T</super>X + d = 0. Inlier plane RMS is '
                  f'{t["inlier_rms_scene_units"]:.3f} units. Mean opposite-edge lengths are {dim} units.<br/>'
                  f'<b>Pose.</b> Intersect the suggested left pixel ({ax}, {ay}) with the plane and map local +Z '
                  'onto n. Keep the base centered at the intersection. '
                  f'Body diameter is {m["body_diameter_scene_units"]:.3f} units '
                  f'({m["diameter_fraction"]:.0%} of the shorter tabletop dimension), and height is '
                  f'{m["height_scene_units"]:.3f} units. Yaw is {m["yaw_deg_from_near_rim"]:.0f}° from the near rim '
                  f'axis. Maximum base gap is {m["maximum_base_plane_gap_scene_units"]:.1e} units.',
                  WIDTH - 24, 9.05, 13.4)
        self.footer(3)

    def disparity_legend(self, x, top, width, range_px):
        import cv2 as cv
        import numpy as np
        bgr = cv.applyColorMap(np.arange(256, dtype=np.uint8).reshape(-1, 1), cv.COLORMAP_TURBO)
        for index, pixel in enumerate(bgr[:, 0]):
            self.rect(x + width * index / 256, top, width / 256 + .05, 5,
                      colors.Color(*(pixel[::-1] / 255)))
        self.text(x, top + 9, f"{range_px[0]:.0f} px", 7.5, SUBTLE)
        self.text(x + width, top + 9, f"{range_px[1]:.0f} px", 7.5, SUBTLE, align="right")

    def dense_page(self):
        d, r = (self.metrics[key] for key in ("dense", "rectification"))
        width, height = d["model_input_wh"]
        focal = r["rectification_projections"][0][0][0]
        self.heading(4, "Dense stereo")
        self.subhead(115, "05  /  Pretrained disparity and colored backprojection")
        self.para(MARGIN, 135,
                  f'Run RAFT-Stereo [2] with the authors’ Scene Flow checkpoint at {width} × {height}, '
                  f'with {d["iterations_each_pass"]} recurrent updates in each direction. Reverse the pair '
                  'and flip both images horizontally for the right-reference pass. Undo padding, resample to the '
                  'rectified image size and multiply disparities by the horizontal resize factor.')
        self.para(MARGIN, 192,
                  f'Retain positive disparity above {d["minimum_disparity_px"]:.1f} px when both masks are valid '
                  f'and the two estimates agree within {d["consistency_threshold_px"]:.1f} px. '
                  f'For shared principal points, depth in the rectified camera is Z = fB/d with f = {focal:.2f} px and B = 1.')
        gap = 12
        w = (WIDTH - gap) / 2
        x2 = MARGIN + w + gap
        end = self.figure("disparity.png", MARGIN, 253, w, 169, DARK)
        self.figure("dense_view.png", x2, 253, w, 169, DARK)
        self.disparity_legend(MARGIN, end + 5, w, d["display_disparity_range_px"])
        self.caption(end + 26, 8, "Accepted left disparity, displayed from the 2nd to 98th percentile. "
                     "Dark areas failed a validity check.",
                     width=w)
        self.caption(end + 26, 9, "Oblique view of the dense PLY. Pixels with no samples appear dark.",
                     x2, w)
        depth = d["left_z_scene_units"]
        err = d["disparity_error_vs_sift_px"]
        self.rows(485, ("Dense reconstruction measurement", "", "Result"), [
            ("Valid rectified left pixels", "", f'{d["valid_left_image_pixels"]:,}'),
            ("Exported colored vertices", "", f'{d["points"]:,} ({d["coverage_of_valid_left"]:.1%})'),
            ("Original left Z, median [5th, 95th percentile]", "", f"{depth[1]:.2f} [{depth[0]:.2f}, {depth[2]:.2f}] units"),
            ("Median disparity disagreement with SIFT", "", f'{err[0]:.2f} px over {d["rectified_sift_comparison_matches"]:,} matches'),
        ])
        self.para(MARGIN, 605,
                  'Use the calibrated Q matrix to backproject accepted pixels, then apply the inverse left '
                  'rectification rotation. Both clouds and the placed OBJ are in the original left camera frame, '
                  'with +X right, +Y down and +Z forward. All distances are relative to the unit baseline.')
        self.para(MARGIN, 666,
                  'The SIFT comparison measures agreement at textured locations. Occlusions and depth '
                  'discontinuities remain visible as holes and ragged edges in the dense view. The camera '
                  'model assumes zero distortion because the assignment supplies no coefficients.', size=8.9, leading=13)
        self.rule(723)
        self.subhead(734, "References")
        self.para(MARGIN, 751,
                  '[1] Scharstein et al., <link href="https://vision.middlebury.edu/stereo/data/scenes2014/" '
                  'color="#076E73">Middlebury 2014 Stereo Datasets</link>, GCPR 2014.<br/>'
                  '[2] Lipson, Teed &amp; Deng, <link href="https://arxiv.org/abs/2109.07547" '
                  'color="#076E73">RAFT-Stereo</link>, 3DV 2021.', size=8.2, leading=12, color=SUBTLE)
        self.footer(4)

    def save(self):
        self.epipolar_page()
        self.geometry_page()
        self.placement_page()
        self.dense_page()
        self.c.save()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--output", type=Path, default=ROOT / "Project_02_Report.pdf")
    args = parser.parse_args()
    metrics = json.loads((args.results / "metrics.json").read_text())
    Report(args.output, args.results, metrics).save()


if __name__ == "__main__":
    main()
