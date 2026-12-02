"""Published methods close to our pipelines, RE-IMPLEMENTED from their published descriptions (simplified; not the authors' code), so the
difference between theirs and ours can be measured on our pictures (experiments/compare_with_literature.py).

  ancuti2018        Ancuti, Ancuti, De Vleeschouwer and Bekaert, "Color Balance and Fusion for Underwater Image Enhancement", IEEE TIP 2018:
                    red-channel compensation (same formula as our red_comp), gray-world white balance, then two inputs made from the balanced
                    picture (a gamma-corrected one and a sharpened one) blended by multi-scale (Laplacian pyramid) fusion. Simplified: our pyramid
                    blend uses contrast x saturation x well-exposedness weights (Mertens), not the paper's Laplacian, saliency and saturation weights;
                    gamma = 2 is our choice.
  blur_guided_um    the idea of blurriness-guided unsharp masking (Ye and Ma) and of defocus-guided sharpening: estimate how blurred each place is and
                    let the sharpening gain grow with it. Blurriness here = how little detail survives a further blur (re-blur ratio); the gain is a
                    FIXED function of it: 1 + 2 x blurriness.
  polesel_aum       the principle of adaptive unsharp masking (Polesel, Ramponi and Mathews, IEEE TIP 2000): sharpen where there is detail, leave
                    smooth areas alone, so the gain grows with local detail. Simplified: a fixed rule instead of their adaptive (LMS) filter.
Ours, for comparison (restore/derived.py): adaptive_sharpen, gain = (detail of THIS picture's crisp part) / (local detail), limited to 1..3.
"""
import numpy as np

from common.filters import gaussian_blur
from restore.baselines import gray_world
from restore.extra import red_channel_compensation
from restore.fusion import blend


def _fine_and_detail(image, band=0.004, detail_blur=0.010):
    side = max(image.shape[:2])
    fine = image - gaussian_blur(image, band * side)
    detail = gaussian_blur(np.abs(fine.mean(axis=2)), detail_blur * side)
    return fine, detail, side


def ancuti2018(image, gamma=2.0, levels=5, **settings):
    """Red compensation, gray-world, then fuse a gamma-corrected and a sharpened version of the balanced picture."""
    balanced = gray_world(red_channel_compensation(image))
    gamma_input = balanced ** gamma
    side = max(image.shape[:2])
    detail = balanced - gaussian_blur(balanced, 0.01 * side)
    low, high = np.percentile(detail, [1, 99])
    normalised = np.clip((detail - low) / max(high - low, 1e-6), 0, 1)   # N{I - G*I}: the detail stretched to 0..1
    sharpened = np.clip((balanced + normalised) / 2.0, 0, 1)            # (I + N{I - G*I}) / 2
    return np.clip(blend([gamma_input, sharpened], levels=levels), 0, 1)


def blur_guided_um(image, max_gain=3.0, **settings):
    """Gain grows with estimated blurriness (re-blur ratio: detail left after one more blur / detail now; near 1 = already blurred)."""
    fine, detail, side = _fine_and_detail(image)
    _, detail_reblurred, _ = _fine_and_detail(gaussian_blur(image, 0.004 * side))
    blurriness = np.clip(detail_reblurred / (detail + 1e-4), 0, 1)
    gain = 1.0 + (max_gain - 1.0) * blurriness
    return np.clip(image + (gain[:, :, None] - 1.0) * fine, 0, 1)


def polesel_aum(image, max_gain=3.0, **settings):
    """Gain grows with local detail (sharpen textured areas, leave smooth ones): the opposite of ours."""
    fine, detail, _ = _fine_and_detail(image)
    gain = 1.0 + (max_gain - 1.0) * np.clip(detail / max(np.quantile(detail, 0.95), 1e-6), 0, 1)
    return np.clip(image + (gain[:, :, None] - 1.0) * fine, 0, 1)
