"""Line up our own plastic photographs with their no-plastic reference, so a restored picture can be scored against the truth.

The photographs (data/real/plastic/DIP_Images/) are 8 scenes, each taken three ways with a phone held by hand:
  normal            no plastic        -> the reference
  half_transperant  plastic over part of the lens
  full_transperant  plastic over the whole lens
Because the phone moved between shots (and the leaves moved in the wind), the reference is not pixel-for-pixel on top of the shot, and a
plain PSNR would mostly measure the camera shake. So, for each plastic shot:
  1. find SIFT keypoints in the shot and in the reference (SIFT survives the blur the plastic adds; ORB did not on foliage),
  2. match them, and keep the matches that agree on one perspective transform (RANSAC),
  3. warp the REFERENCE onto the shot (the restoration methods see the shot exactly as taken; only the reference is resampled),
  4. crop shot and reference to the rectangle that both really cover (no filled-in borders), and save them as PNG.
No learning is involved: SIFT and RANSAC are classical, and scikit-image supplies them (a generic primitive, as for the metrics).

What the alignment cannot fix, and the scores will still carry: the phone's auto-exposure and white balance differ between shots, leaves moved,
and the warp softens the reference a little. So compare METHODS on the same picture; do not compare the dB with the exact-reference sets.

Output:  data/curated/plastic/<condition>_<scene>_shot.png and _reference.png   (same size, aligned)
         data/curated/manifest_plastic.csv   (one row per shot: inliers, crop box, PSNR before and after alignment)
         data/curated/contact_sheets/plastic_registration.jpg   (shot | aligned reference | difference, for every pair)
Run from the project root:  .venv/bin/python code/data_tools/register_plastic.py
"""
import csv
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.color import rgb2gray
from skimage.feature import SIFT, match_descriptors
from skimage.measure import ransac
from skimage.transform import ProjectiveTransform, resize, warp

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from common.imageio import load_image, save_image  # noqa: E402

PROJECT = Path(__file__).resolve().parents[2]
RAW = PROJECT / "data" / "real" / "plastic" / "DIP_Images"
CURATED = PROJECT / "data" / "curated"
OUT = CURATED / "plastic"
CONDITIONS = {"half": "half_transperant", "full": "full_transperant"}  # our name -> the folder name in the zip (the spelling is the photographer's)
SCENES = range(1, 9)
SIFT_SIDE = 640         # keypoints are found on a copy this tall (the photos are 1280 tall); coordinates are scaled back afterwards
RANSAC_PIXELS = 5.0     # a match counts as agreeing if it lands within this many pixels (full size) of the fitted transform
MIN_INLIERS = 80        # fewer agreeing matches than this and the alignment is not trusted
MARGIN = 8              # pixels shaved off the shared rectangle so no half-resampled border pixel is scored


def find_picture(folder, number):
    """The file `<number>.jpg` or `<number>.jpeg` in a raw folder (one of the photos came as .jpeg)."""
    matches = sorted((RAW / folder).glob(f"{number}.*"))
    if not matches:
        raise FileNotFoundError(f"no picture {number} in {RAW / folder}")
    return matches[0]


def keypoints_and_descriptors(image):
    """SIFT keypoints (as x, y at full size) and descriptors of one colour picture, found on a half-size grey copy to save time."""
    scale = image.shape[0] / SIFT_SIDE
    grey = rgb2gray(resize(image, (SIFT_SIDE, round(image.shape[1] / scale)), anti_aliasing=True))
    detector = SIFT()
    detector.detect_and_extract(grey)
    return detector.keypoints[:, ::-1] * scale, detector.descriptors  # keypoints come as (row, column); we want (x, y)


def fit_reference_to_shot(reference, shot):
    """The perspective transform taking reference coordinates to shot coordinates, with how many matches agreed. (None, 0, n) if it fails."""
    ref_points, ref_descriptors = keypoints_and_descriptors(reference)
    shot_points, shot_descriptors = keypoints_and_descriptors(shot)
    # a match must be the best both ways (cross_check) and clearly better than the runner-up (max_ratio): this removes look-alike leaves
    pairs = match_descriptors(ref_descriptors, shot_descriptors, max_ratio=0.85, cross_check=True)
    if len(pairs) < 8:
        return None, 0, len(pairs)
    transform, agreeing = ransac((ref_points[pairs[:, 0]], shot_points[pairs[:, 1]]), ProjectiveTransform, min_samples=4,
                                 residual_threshold=RANSAC_PIXELS, max_trials=5000, rng=0)
    return transform, (0 if transform is None else int(agreeing.sum())), len(pairs)


def shared_rectangle(transform, reference_shape, shot_shape):
    """The axis-aligned rectangle (x0, y0, x1, y1) in the shot that the warped reference really covers, shrunk by MARGIN."""
    height, width = reference_shape[:2]
    corners = transform(np.array([[0, 0], [width, 0], [width, height], [0, height]], dtype=float))  # reference corners, in shot coordinates
    x0 = max(corners[0, 0], corners[3, 0]) + MARGIN      # left edge: the right-most of the two left corners
    x1 = min(corners[1, 0], corners[2, 0]) - MARGIN      # right edge: the left-most of the two right corners
    y0 = max(corners[0, 1], corners[1, 1]) + MARGIN      # top edge
    y1 = min(corners[2, 1], corners[3, 1]) - MARGIN      # bottom edge
    x0, y0 = max(x0, 0), max(y0, 0)
    x1, y1 = min(x1, shot_shape[1]), min(y1, shot_shape[0])
    return int(np.ceil(x0)), int(np.ceil(y0)), int(np.floor(x1)), int(np.floor(y1))


def psnr(a, b):
    """PSNR in dB between two float pictures in [0, 1] of the same size."""
    return float(10 * np.log10(1.0 / max(np.mean((a - b) ** 2), 1e-12)))


def register_pair(scene, condition):
    """Align scene `scene`'s reference to its `condition` shot; save the cropped pair; return the manifest row (or None if it failed)."""
    reference = load_image(find_picture("normal", scene))
    shot = load_image(find_picture(CONDITIONS[condition], scene))
    transform, inliers, matches = fit_reference_to_shot(reference, shot)
    identifier = f"{condition}_{scene}"
    if transform is None or inliers < MIN_INLIERS:
        print(f"{identifier}: NOT aligned ({inliers} agreeing of {matches} matches)")
        return None
    # warp the reference into the shot's frame (warp wants the map from shot coordinates back to reference coordinates)
    aligned = np.clip(warp(reference, transform.inverse, output_shape=shot.shape[:2], order=3, mode="edge"), 0, 1)
    x0, y0, x1, y1 = shared_rectangle(transform, reference.shape, shot.shape)
    if (x1 - x0) * (y1 - y0) < 0.4 * shot.shape[0] * shot.shape[1]:
        print(f"{identifier}: NOT used (the shared area is under 40% of the picture)")
        return None
    shot_crop, aligned_crop = shot[y0:y1, x0:x1], aligned[y0:y1, x0:x1]
    unaligned_crop = reference[y0:y1, x0:x1]  # the same box with NO warp, to show how much the alignment helped
    OUT.mkdir(parents=True, exist_ok=True)
    save_image(OUT / f"{identifier}_shot.png", shot_crop)
    save_image(OUT / f"{identifier}_reference.png", aligned_crop)
    row = {"medium": "plastic", "source": "own-photos", "id": identifier, "level": condition, "scene": scene, "inliers": inliers, "matches": matches,
           "crop_x0": x0, "crop_y0": y0, "crop_x1": x1, "crop_y1": y1, "shared_share": round((x1 - x0) * (y1 - y0) / (shot.shape[0] * shot.shape[1]), 3),
           "psnr_unaligned": round(psnr(shot_crop, unaligned_crop), 2), "psnr_aligned": round(psnr(shot_crop, aligned_crop), 2),
           "degraded_path": f"plastic/{identifier}_shot.png", "reference_path": f"plastic/{identifier}_reference.png",
           "origin": f"real/plastic/DIP_Images/{CONDITIONS[condition]}/{find_picture(CONDITIONS[condition], scene).name} against normal/{find_picture('normal', scene).name}"}
    print(f"{identifier}: {inliers:4d} of {matches:4d} matches agree, crop {x1 - x0}x{y1 - y0}, PSNR {row['psnr_unaligned']:.2f} -> {row['psnr_aligned']:.2f} dB")
    return row


def make_contact_sheet(rows):
    """One row per scene: for half and for full, the shot, the aligned reference and the (amplified) difference. A bad alignment shows as double edges."""
    thumb_w, thumb_h = 200, 267
    sheet = Image.new("RGB", (thumb_w * 6, thumb_h * len(SCENES)), (30, 30, 30))
    for r, scene in enumerate(SCENES):
        for c, condition in enumerate(CONDITIONS):
            row = next((x for x in rows if x["scene"] == scene and x["level"] == condition), None)
            if row is None:
                continue
            shot, reference = load_image(CURATED / row["degraded_path"]), load_image(CURATED / row["reference_path"])
            difference = np.clip(np.abs(shot - reference) * 3, 0, 1)
            for k, picture in enumerate((shot, reference, difference)):
                tile = Image.fromarray(np.round(picture * 255).astype(np.uint8)).resize((thumb_w, thumb_h))
                sheet.paste(tile, ((c * 3 + k) * thumb_w, r * thumb_h))
    (CURATED / "contact_sheets").mkdir(exist_ok=True)
    sheet.save(CURATED / "contact_sheets" / "plastic_registration.jpg", quality=88)


def main():
    rows = [row for scene in SCENES for condition in CONDITIONS if (row := register_pair(scene, condition)) is not None]
    with open(CURATED / "manifest_plastic.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    make_contact_sheet(rows)
    counts = {condition: sum(r["level"] == condition for r in rows) for condition in CONDITIONS}
    print(f"wrote {len(rows)} aligned pairs {counts} and data/curated/manifest_plastic.csv")


if __name__ == "__main__":
    main()
