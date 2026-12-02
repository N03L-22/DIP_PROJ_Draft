"""STAGE 3c - restoration steps DERIVED FROM OUR DAMAGE MODELS and from what we measured, not searched for.

The searched chains (run_pipelines.py) try combinations of existing methods and keep the best. These steps go the other way: take the model
of a medium, invert it, and put into the inverse the constants we measured while calibrating. Each step uses a constant from the project.

  dcp_prior_glow   haze I = tJ + A(1-t): DCP normally GUESSES the glow A from the brightest pixels, and an error dA becomes dA/t in the result
                   (analyse_gap.py: giving DCP the true glow gains 2 dB). We give it A = 0.65, the middle of the 0.60 / 0.65 / 0.70 we fitted to the real
                   haze pairs (configs/calibrated_presets.json), and let it estimate only t.
  dcp_milky_glow   milky tank water behaves like haze with one glow colour: (0.553, 0.519, 0.407), measured on the most turbid tank photographs
                   (configs/milky_presets.json). Same idea: the glow is a known constant, only t is estimated.
  wiener_fitted    plastic is a blur plus a per-colour map. The blur width fitted to our own photographs is 0.004 of the longer side (uniform fit 0.002 for
                   half-covered, 0.005 for fully covered lenses, 0.0039 inside the smeared part); presets use 0.003 / 0.006 / 0.012.
  adaptive_sharpen restoring fine detail only as much as it was lost. Our plastic photographs showed a trade-off: a deblur strong enough to repair the smeared
                   part over-sharpened the crisp part (detail 1.53 of the reference, against 0.96 on tiles that then repaired only 0.45 of the smear).
                   The crisp part of a picture tells how much detail the scene has, so the gain at each place is (detail level of the crisp part) / (detail
                   here), limited to 1..max_gain: a smeared place is boosted, a crisp place is left alone. No blur width has to be known.
  deblur_smeared   a sheet over only PART of the lens (validate_plastic_model.py: +2.1 dB for a covered and an uncovered part): deblur only where the
                   picture itself has lost its fine detail (the weaker half of the picture's local sharpness), leave the rest untouched.
"""
import numpy as np

from common.filters import gaussian_blur
from restore import local
from restore.baselines import wiener_deblur
from restore.dcp import dcp_restore

HAZE_GLOW = np.array([0.65, 0.65, 0.65])          # calibrated on the real haze pairs
MILKY_GLOW = np.array([0.553, 0.519, 0.407])      # measured on the real tank photographs
PLASTIC_BLUR = 0.004                              # fitted on our plastic photographs, as a fraction of the longer side


def dcp_prior_glow(image, **settings):
    """Guided DCP with the glow fixed at the calibrated haze value; only the transmission is estimated."""
    return dcp_restore(image, refine=True, airlight=HAZE_GLOW, **settings)["restored"]


def dcp_milky_glow(image, **settings):
    """Guided DCP with the glow fixed at the measured milky-water colour; only the transmission is estimated."""
    return dcp_restore(image, refine=True, airlight=MILKY_GLOW, **settings)["restored"]


def wiener_fitted(image, blur_sigma=PLASTIC_BLUR, noise_to_signal=0.01):
    """Wiener deblur with the blur width fitted on the real plastic photographs."""
    return wiener_deblur(image, blur_sigma=blur_sigma, noise_to_signal=noise_to_signal)


def deblur_where_smeared(image, blur_sigma=PLASTIC_BLUR, noise_to_signal=0.01, soft=0.02):
    """Wiener deblur only where the picture has lost its detail: the weaker half of the local sharpness, blended with a soft edge."""
    smeared = (local.sharpness_regions(image, 2) == 0).astype(np.float64)  # label 0 = weak fine detail
    weight = np.clip(gaussian_blur(smeared, soft * max(image.shape[:2])), 0.0, 1.0)[:, :, None]
    return weight * wiener_deblur(image, blur_sigma=blur_sigma, noise_to_signal=noise_to_signal) + (1.0 - weight) * image


def adaptive_sharpen(image, band=0.004, detail_blur=0.010, quantile=0.85, max_gain=3.0):
    """Boost the fine-detail layer by a gain that follows how much detail is missing at each place.

    fine detail layer  = image - blur(image, band)                     (band, detail_blur: fractions of the longer side)
    local detail       = blur(|fine detail layer|, detail_blur)        how much detail each place has
    target             = the `quantile` of the local detail             the detail level of the crisp part of THIS picture
    gain               = clip(target / local detail, 1, max_gain), smoothed
    result             = image + (gain - 1) * fine detail layer
    """
    side = max(image.shape[:2])
    fine = image - gaussian_blur(image, band * side)
    detail = gaussian_blur(np.abs(fine.mean(axis=2)), detail_blur * side)
    gain = np.clip(np.quantile(detail, quantile) / (detail + 1e-4), 1.0, max_gain)
    gain = gaussian_blur(gain, detail_blur * side)
    return np.clip(image + (gain[:, :, None] - 1.0) * fine, 0.0, 1.0)


# --- better inverses (theory: the losses come from the glow estimate, the hard floor on t, and parts of the model left un-inverted)

def per_colour_glow(image, patch=15, top_fraction=0.001):
    """Glow colour as the MEAN of the haziest 0.1% pixels, per colour (DCP takes one single pixel, so one odd pixel sets A and its error becomes dA/t)."""
    from common.filters import dark_channel
    dark = dark_channel(image, patch)
    count = max(1, int(top_fraction * dark.size))
    haziest = np.argsort(dark.ravel())[-count:]
    return image.reshape(-1, 3)[haziest].mean(axis=0)


def dcp_tikhonov(image, epsilon=0.01, patch=15, omega=0.95, **settings):
    """Haze inverse with a robust per-colour glow and a regularised division: J - A = t (I - A) / (t^2 + epsilon).

    The usual J = (I - A) / max(t, 0.1) multiplies noise and glow errors by up to 10 where t is small; t / (t^2 + epsilon) is the least-squares
    optimal gain when the observation has noise of variance epsilon (as in a Wiener filter): close to 1/t where t is large, smaller where t is tiny.
    """
    glow = per_colour_glow(image, patch)
    t = dcp_restore(image, patch=patch, omega=omega, refine=True, airlight=glow)["transmission"][:, :, None]
    return np.clip(glow + (image - glow) * t / (t * t + epsilon), 0.0, 1.0)


def match_covered_part(image, soft=0.02):
    """Undo the per-colour map (t x tint and the veil) in the part under the sheet: give it the mean and spread, per colour, of the uncovered part.

    Assumes both parts show similar scenery (true of our photographs, where the sheet covers about half of one scene).
    """
    smeared = local.sharpness_regions(image, 2) == 0
    if smeared.all() or not smeared.any():
        return image
    weight = np.clip(gaussian_blur(smeared.astype(np.float64), soft * max(image.shape[:2])), 0.0, 1.0)[:, :, None]
    covered, clear = image[smeared], image[~smeared]
    mapped = (image - covered.mean(axis=0)) / np.maximum(covered.std(axis=0), 1e-3) * clear.std(axis=0) + clear.mean(axis=0)
    return np.clip(weight * mapped + (1.0 - weight) * image, 0.0, 1.0)


def match_then_sharpen(image, **settings):
    """The full inverse of the partial-coverage model, in the order the model is undone: per-colour map of the covered part, then its blur."""
    return adaptive_sharpen(match_covered_part(image))


def wiener_regularised(image, blur_sigma=0.0049, noise_to_signal=0.05):
    """Wiener with the blur width fitted on the whole-lens photographs and a larger noise-to-signal ratio (the real smear is not Gaussian, so trust it less)."""
    return wiener_deblur(image, blur_sigma=blur_sigma, noise_to_signal=noise_to_signal)
