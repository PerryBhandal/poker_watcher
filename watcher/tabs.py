"""Read the phone's top row after registration to the table."""

import numpy as np


def _border(tile):
    # Horizontal edges span the card pair, unlike the circular +/- control.
    b, g, r = tile[:, 15:47].astype(float).mean(axis=1).T
    brightness = np.maximum.reduce([b, g, r])
    cyan = np.minimum(b, g) - r
    best = None
    for y in range(2, 13):
        edge = [y, y + 29]
        if edge[1] >= len(tile):
            break
        top = slice(y - 1, y + 2)
        base = slice(y + 27, y + 32)
        strength = min(brightness[top].max(), brightness[base].max())
        # Require a dark gap outside the rectangle. Eliminate broad white bands.
        strength -= brightness[y - 2] * 0.55
        hue = min(cyan[top].max(), cyan[base].max())
        if best is None or strength > best[0]:
            best = (strength, hue)
    return best


def detect(strip):
    """Return (tab count, zero-based active position), or None during transitions."""
    left, right = (_border(strip[:, x : x + 62]) for x in (0, 58))
    if left[0] < 48:
        return None
    # The single-table add/remove button occupies only the middle of slot two.
    sides = strip[15:28, [68, 69, 70, 108, 109, 110]].max(axis=2)
    if np.median(sides) < 30 and strip[12:33, 76:104].max() > 90:
        return (1, 0)
    if right[0] < 48 or np.median(sides) < 30:
        return None
    if max(left[1], right[1]) < 17 or abs(left[1] - right[1]) < 14:
        return None
    return (2, int(right[1] > left[1]))
