"""Translucent or aged plastic sheet in front of the lens: dimmer, tinted, softer, with a milky veil.

    I = blur(J) * tint * t + A * (1 - t)
t is one number for the whole picture (the sheet does not depend on scene distance).

Partial coverage (added 2026-11-21 after our own photographs, where the sheet often covers only part of the lens): with coverage below 1 the
sheet covers that share of the picture's width, starting from the left, with a soft edge; the rest is the clear picture untouched.
coverage = 1 (the default) is exactly the whole-picture model above, so every earlier result is unchanged. Python only: the demo page's
JavaScript copy (demo/synth.js) does not have this setting.
"""
import numpy as np

from common.filters import gaussian_blur

DEFAULTS = {
    "transmission": 0.70,  # fraction of light that passes (lower = more opaque)
    "tint_red": 1.00,      # per-colour gain; yellowed plastic loses blue
    "tint_green": 0.95,
    "tint_blue": 0.80,
    "blur": 0.006,         # softening, as a fraction of the longer image side
    "airlight": 0.88,      # brightness of the milky veil
    "coverage": 1.0,       # share of the picture's width under the sheet, from the left (1 = all of it)
    "edge": 0.03,          # softness of the sheet's edge, as a fraction of the longer image side (only used when coverage < 1)
}


def coverage_mask(height, width, coverage, edge):
    """Weight of the plastic at each column, shape (1, width, 1): 1 under the sheet, 0 outside, a smooth ramp across its edge."""
    edge_pixels = max(edge * max(height, width), 1.0)
    columns = np.arange(width) + 0.5
    return np.clip(0.5 + (coverage * width - columns) / edge_pixels, 0.0, 1.0)[None, :, None]


def apply(clean, depth_map=None, params=None):
    """Return `clean` as seen through the plastic. depth_map is ignored (kept so all models share a signature)."""
    settings = {**DEFAULTS, **(params or {})}
    sigma_pixels = settings["blur"] * max(clean.shape[0], clean.shape[1])
    tint = np.array([settings["tint_red"], settings["tint_green"], settings["tint_blue"]])[None, None, :]
    t = settings["transmission"]
    covered = gaussian_blur(clean, sigma_pixels) * tint * t + settings["airlight"] * (1.0 - t)
    if settings["coverage"] >= 1.0:
        return covered  # the whole picture is behind the sheet: the original model, bit for bit
    mask = coverage_mask(clean.shape[0], clean.shape[1], settings["coverage"], settings["edge"])
    return mask * covered + (1.0 - mask) * clean
