"""The main colors of a piece as it looks in its picture."""
from __future__ import annotations

import numpy as np

MOST, LEAST = 5, 0.03                # colors kept; what covers less of the piece is dropped
SHADE = 0.6                          # light and shadow of one cloth count less than another hue
ALIKE = 0.065                        # colors closer than this are one
SAMPLE = 3000
_TO_LMS = np.array([[0.4122214708, 0.5363325363, 0.0514459929], [0.2119034982, 0.6806995451, 0.1073969566], [0.0883024619, 0.2817188376, 0.6299787005]])
_TO_LAB = np.array([[0.2104542553, 0.7936177850, -0.0040720468], [1.9779984951, -2.4285922050, 0.4505937099], [0.0259040371, 0.4498260190, -0.4757300290]])
_FROM_LAB, _FROM_LMS = np.linalg.inv(_TO_LAB), np.linalg.inv(_TO_LMS)

Color = tuple[int, int, int, float]  # red, green, blue 0-255, share of the piece 0..1


def oklab(rgb) -> np.ndarray:
    c = np.asarray(rgb, "f8") / 255
    c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return np.cbrt(c @ _TO_LMS.T) @ _TO_LAB.T


def rgb_of(lab) -> tuple[int, int, int]:
    c = np.clip((np.asarray(lab) @ _FROM_LAB.T) ** 3 @ _FROM_LMS.T, 0, 1)
    c = np.where(c <= 0.0031308, 12.92 * c, 1.055 * c ** (1 / 2.4) - 0.055)
    return tuple(int(v) for v in np.floor(c * 255 + 0.5))


def dominant(pixels: np.ndarray) -> list[Color]:
    """The colors of (n, 3) picture points, the largest first. The same points always give the same colors."""
    if len(pixels) < 20:
        return []
    lab = oklab(pixels[:: max(1, len(pixels) // SAMPLE)])
    at = lab * [SHADE, 1, 1]
    centers = [np.median(at, 0)]
    while len(centers) < 8:
        far = np.min([((at - c) ** 2).sum(1) for c in centers], 0)
        centers.append(at[np.argsort(far, kind="stable")[int(len(far) * 0.985)]])      # not the very farthest: that is a stray point
    centers = np.array(centers)
    for _ in range(12):
        mine = ((at[:, None] - centers) ** 2).sum(2).argmin(1)
        centers = np.array([at[mine == i].mean(0) if (mine == i).any() else c for i, c in enumerate(centers)])
    size = np.bincount(mine, minlength=len(centers)).astype("f8")
    centers, size = centers[size > 0], size[size > 0]
    while len(centers) > 1:
        gap = np.sqrt(((centers[:, None] - centers) ** 2).sum(2)) + np.eye(len(centers)) * 9
        i, j = np.unravel_index(gap.argmin(), gap.shape)
        if gap[i, j] >= ALIKE:
            break
        centers[i] = (centers[i] * size[i] + centers[j] * size[j]) / (size[i] + size[j])
        size[i] += size[j]
        centers, size = np.delete(centers, j, 0), np.delete(size, j)
    share = size / size.sum()
    order = [i for i in np.argsort(-share, kind="stable") if share[i] >= LEAST][:MOST]
    return [(*rgb_of(centers[i] / [SHADE, 1, 1]), round(float(share[i]), 3)) for i in order]
