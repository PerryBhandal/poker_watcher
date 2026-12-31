"""Coordinates are relative to the felt, normalized to a 336-pixel table."""

import re
from pathlib import Path

import cv2
import numpy as np
import tesserocr
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets"


MENU = cv2.imread(str(ASSETS / "menu.png"), cv2.IMREAD_GRAYSCALE)
COMPACT_MENU = cv2.resize(MENU, (23, 24))


def red_tables(frame):
    """Register the red tournament skin using the felt height and menu position."""
    mask = cv2.inRange(frame, (0, 0, 84), (78, 75, 165))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    for contour in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[
        0
    ]:
        x, y, w, h = cv2.boundingRect(contour)
        if (
            h < 240
            or not 0.45 < w / h < 0.82
            or cv2.contourArea(contour) < 0.32 * h * h
        ):
            continue
        scale = h / 428
        x0 = max(0, round(x + w / 2 - 212 * scale))
        y0 = max(0, round(y - 115 * scale))
        area = frame[y0 : y - round(48 * scale), x0 : x + round(60 * scale)]
        if area.size == 0:
            continue
        gray = cv2.cvtColor(area, cv2.COLOR_BGR2GRAY)
        for menu in (MENU, COMPACT_MENU):
            icon = cv2.resize(menu, None, fx=scale, fy=scale)
            if any(n < m for n, m in zip(gray.shape, icon.shape)):
                continue
            match = cv2.matchTemplate(gray, icon, cv2.TM_CCOEFF_NORMED)
            _, score, _, (u, v) = cv2.minMaxLoc(match)
            if score >= 0.62:
                break
        else:
            continue
        left, top = x0 + u, y0 + v
        if menu is COMPACT_MENU:
            # The compact menu center is (16, 27) on the normalized phone.
            # Measure down to the bottom of the felt (y=531) since avatars
            # and chips can extend the top and sides of its red contour.
            cx = left + (icon.shape[1] - 1) / 2
            cy = top + (icon.shape[0] - 1) / 2
            scale = (y + h - cy) / (531 - 27)
            left, top = cx - 16 * scale, cy - 27 * scale
        else:
            top -= 6 * scale
        transform = np.float32([[scale, 0, left], [0, scale, top]])
        phone = cv2.warpAffine(
            frame, transform, (336, 675), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR
        )
        strip = (
            cv2.resize(phone[13:41, 30:114], (120, 40))
            if menu is COMPACT_MENU
            else phone[:40, 30:150]
        )
        yield phone[51:], strip


def tables(frame, *, include_tabs=False):
    for table, strip in red_tables(frame):
        yield (table, strip) if include_tabs else table
    green = cv2.inRange(
        cv2.cvtColor(frame, cv2.COLOR_BGR2HSV), (38, 90, 42), (88, 255, 255)
    )
    # Remove isolated compression noise before joining small gaps in the felt.
    green = cv2.morphologyEx(green, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    green = cv2.morphologyEx(green, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    for contour in cv2.findContours(green, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[
        0
    ]:
        x, y, w, h = cv2.boundingRect(contour)
        if (
            w < 160
            or abs(h / w - 414 / 287) > 0.045
            or cv2.contourArea(contour) < 0.55 * w * h
        ):
            continue
        # Register both axes independently to handle fractional scaling in Discord.
        transform = np.float32(
            [[w / 287, 0, x - 24 * w / 287], [0, h / 414, y - 60 * h / 414]]
        )
        offset = transform.copy()
        offset[1, 2] -= 51 * transform[1, 1]
        header = cv2.warpAffine(
            frame, offset, (150, 40), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR
        )
        menu = cv2.cvtColor(header[:35, :28], cv2.COLOR_BGR2GRAY)
        if cv2.matchTemplate(menu, COMPACT_MENU, cv2.TM_CCOEFF_NORMED).max() > 0.68:
            # On iOS the tabs are smaller and the felt occupies less of the
            # phone. Align the cards and seat labels before sampling the table.
            transform[:, 2] += transform[:, :2] @ np.float32([-4, -6])
            transform[:, :2] *= 1.025
            strip = cv2.resize(header[3:31, 25:109], (120, 40))
        else:
            strip = header[:, 30:150]
        table = cv2.warpAffine(
            frame, transform, (336, 624), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR
        )
        if table[114:141, 15:80].mean() < 155 and table[114:141, 255:317].mean() < 155:
            yield (table, strip) if include_tabs else table


def cards(table):
    """Find white card tops. Clip off player labels and changing equity badges."""
    white = cv2.inRange(table, (180, 180, 180), (255, 255, 255))
    for hero, xs, y0, w, h in [
        (True, [9, 56], 469, 46, 42),
        (False, [69, 110, 150, 191, 232], 321, 38, 53),
    ]:
        row = []
        for x0 in xs:
            # Find first solid white row through the center and the left edge.
            region = white[y0 - 10 : y0 + 10, x0 + 14 : x0 + w - 4]
            starts = np.flatnonzero(region.mean(1) > 200)
            if not len(starts):
                continue
            y = int(starts[0]) + y0 - 10
            edge = white[y + 1 : y + int(w * 0.54), x0 - 5 : x0 + 6]
            # The preceding card can fill the left of the search area. Look
            # for a white edge *after* the gap instead of taking its pixels.
            bright = edge.mean(0) > 155
            cols = np.flatnonzero(bright[1:] & ~bright[:-1])
            # If the rank obscures the edge, use the registered card position
            # and still require a white card face below.
            x = int(cols[0]) + x0 - 4 if len(cols) else x0
            while (
                x < x0 + 4 and white[y + 3 : y + 15, x - 1].mean() > 210 and x > x0 - 4
            ):
                x -= 1
            tile = table[y : y + h, x : x + w].copy()
            if white[y : y + int(w * 0.55), x : x + w].mean() > 145:
                row.append(tile)
        yield row


def features(tile):
    gray = cv2.cvtColor(tile, cv2.COLOR_BGR2GRAY)
    size = tile.shape[1]
    # A dark pixel from the rounded corner can stretch the rank's bounding box.
    gray[:3, :3] = 255

    def glyph(x1, y1, x2, y2):
        a = gray[
            round(y1 * size) : round(y2 * size), round(x1 * size) : round(x2 * size)
        ]
        ys, xs = np.where(a < 166)
        if len(xs) < 6:
            return np.zeros((32, 24), np.float32)
        a = a[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
        return cv2.resize(np.clip((221.0 - a) / 160, 0, 1), (24, 32)).astype(np.float32)

    # Only the printed corner counts. A black card can have a red border or badge.
    corner = tile[2 : round(size * 0.55), 2 : round(size * 0.32)]
    red = (corner[:, :, 2].astype(float) - corner[:, :, 0] > 70).sum() > 20
    rank = glyph(0.028, 0.025, 0.36, 0.405)
    suit = glyph(0.028, 0.41, 0.34, 0.707)
    # Clubs and spades share the stem. Compare their distinctive tops.
    return rank, suit if red else suit[:18], red


class Deck:
    def __init__(self, directory=ROOT / "data/cards"):
        self.directory = directory
        self.examples = {}
        self.votes = {}
        for folder in (ASSETS / "cards", directory):
            for path in sorted(folder.glob("*.png")):
                self.examples[path.stem] = features(cv2.imread(str(path)))

    def classify(self, tile):
        rank, suit, red = features(tile)
        labels = []
        confident = True
        for index, feature in enumerate((rank, suit)):
            scores = {}
            # Centering the ink values separates clubs and spades under compression.
            method = cv2.TM_CCOEFF_NORMED if index and not red else cv2.TM_CCORR_NORMED
            for name, ref in self.examples.items():
                if index and red != ref[2]:
                    continue
                label = name[1] if index else name[0]
                score = float(cv2.matchTemplate(feature, ref[index], method)[0, 0])
                scores[label] = max(score, scores.get(label, 0))
            top = sorted(scores, key=scores.get, reverse=True)
            if (
                len(top) < 2
                or scores[top[0]] < 0.72
                or scores[top[0]] - scores[top[1]] < 0.014
            ):
                return "??", False
            confident &= (
                scores[top[0]] > 0.87 and scores[top[0]] - scores[top[1]] > 0.035
            )
            labels.append(top[0])
        return "".join(labels), confident

    def review(self, tile):
        # Store only a bounded collection of distinct ambiguous card crops.
        folder = self.directory.parent / "review"
        folder.mkdir(parents=True, exist_ok=True)
        paths = list(folder.glob("*.png"))
        if len(paths) >= 104:
            return
        for path in paths:
            old = cv2.imread(str(path))
            if (
                old is not None
                and old.shape == tile.shape
                and cv2.absdiff(old, tile).mean() < 8
            ):
                return
        import time

        cv2.imwrite(str(folder / f"{time.time_ns()}.png"), tile)

    def learn(self, tile, label):
        key = label + ("_hole" if tile.shape[1] == 46 else "_board")
        if key in self.examples:
            return
        self.votes[key] = self.votes.get(key, 0) + 1
        if self.votes[key] >= 3:
            self.directory.mkdir(parents=True, exist_ok=True)
            if cv2.imwrite(str(self.directory / (key + ".png")), tile):
                self.examples[key] = features(tile)


def tournament(table):
    center = table[360:415, 90:245]
    return np.median(center[:, :, 2]) > np.median(center[:, :, 1]) + 40


def has_stack(table, x, y):
    # The rail and felt can look like letters to OCR at an empty seat.
    # Look for vertical contrast in the digits, ignoring the red channel.
    digits = table[y + 9 : y + 18, x - 14 : x + 14, 1]
    return np.count_nonzero(np.ptp(digits, axis=0) > 45) >= 4


def tournament_rows(table):
    # Scan the inside ends of the side nameplates. Their lower edges meet
    # the red felt 21 pixels below the name, even after a player folds.
    rows = []
    for x, edge in ((49, 76), (285, 259)):
        _, g, r = table[:330, edge - 4 : edge + 4].mean(1).T
        felt = (r - g > 30) & (r > 1.6 * g)
        for end in np.flatnonzero(felt[1:] & ~felt[:-1]) + 1:
            y = int(end) - 21
            # A card being dealt can cover the top of the nameplate.
            if not 90 <= y <= 300 or felt[end - 8 : end].sum() > 1:
                continue
            if felt[end : end + 5].sum() >= 4 and has_stack(table, x, y):
                rows.append(y)

    # Opposite seats share a row. Keep the original eight-seat coordinates
    # when only those rows are visible or no nameplates can be located.
    classic = (109, 195, 280)
    if all(any(abs(y - cy) <= 4 for cy in classic) for y in rows):
        return classic
    top, bottom = min(rows), max(rows)
    if bottom - top >= 60:
        return top, bottom
    # Short-handed tables can have an entire row empty.
    if abs(bottom - 205) <= 4:
        return 109, 205
    return (top, 280) if top < 195 else (109, bottom)


def seat_centers(table):
    if tournament(table):
        rows = tournament_rows(table)
        if len(rows) == 2:
            return [(168, 46)] + [(x, y) for y in rows for x in (49, 285)]
        return [(167, 46)] + [(x, y) for y in rows for x in (48, 287)]
    return [(48, 120), (286, 120)]


class Reader:
    def __init__(self):
        self.ocr = tesserocr.PyTessBaseAPI(path=str(ASSETS), psm=7)

    def target(self, frame):
        from .source import matches_target

        self.ocr.SetPageSegMode(11)
        try:
            self.ocr.SetImage(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
            if matches_target(self.ocr.GetUTF8Text()):
                return True
            # Small white stream labels are easy to miss on Discord's dark UI.
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            enlarged = cv2.resize(255 - gray, None, fx=2, fy=2)
            self.ocr.SetImage(Image.fromarray(enlarged))
            return matches_target(self.ocr.GetUTF8Text())
        finally:
            self.ocr.SetPageSegMode(7)

    def line(self, area):
        gray = cv2.cvtColor(area, cv2.COLOR_BGR2GRAY)
        self.ocr.SetImage(
            Image.fromarray(
                255 - cv2.resize(gray, None, fx=5, fy=5, interpolation=cv2.INTER_CUBIC)
            )
        )
        return self.ocr.GetUTF8Text().strip(" |\n")

    def amount(self, area, *, stack=False):
        if stack:
            # The moving turn timer shades part of the stack. Estimate the
            # background above and below each digit to remove the vertical edge.
            gray = cv2.cvtColor(area, cv2.COLOR_BGR2GRAY).astype(np.float32)
            bg = np.median(gray[[0, 1, -2, -1]], axis=0)
            # Highlighted stacks on the compact red table use dark digits.
            if np.median(bg) > 127:
                gray, bg = 255 - gray, 255 - bg
            ink = (gray - bg) * 255 / np.maximum(255 - bg, 1)
            area = cv2.cvtColor(
                np.clip(ink, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR
            )
        text = self.line(area)
        if stack and "all" in text.lower():
            return 0
        value = number(text)
        if value is None:
            # Small, dim stack digits disappear under a hard threshold.
            retry = (
                cv2.addWeighted(area, 1.6, area, 0, -80) if stack else contrast(area)
            )
            value = number(self.line(retry))
        return value

    def seats(self, im):
        red = tournament(im)
        centers = seat_centers(im)
        for cx, cy in centers + [(55, 470)]:
            hero = cy == 470
            if red and not hero and not has_stack(im, cx, cy):
                yield "", None
                continue
            # Exclude badges at the edges of compact nameplates.
            half = {2: 26, 5: 30, 7: 32}[len(centers)]
            x = cx - half
            if not hero and not red:
                _b, g, r = im[cy + 8 : cy + 18, cx - 27 : cx + 26].mean((0, 1))
                if g - r > 18:
                    yield "", None
                    continue
            area = (
                im[513:530, 17:97] if hero else im[cy - 6 : cy + 7, x : cx + half + 1]
            )
            name = self.line(cv2.normalize(area, None, 0, 255, cv2.NORM_MINMAX))
            name = " ".join(name.split())
            # Blue text denotes an action, even if OCR misspells it.
            if np.sum(area[:, :, 0].astype(float) - area[:, :, 2] > 40) > 14:
                name = ""
            if (
                len(name) < 3
                or name.isnumeric()
                or re.match(
                    r"^(fold|check|raise|post|call|bet|muck|all.in|won|show|sitting|time|wait|win\b)",
                    name,
                    re.IGNORECASE,
                )
            ):
                name = ""
            if not hero:
                area = (
                    im[cy + 7 : cy + 20, cx - 32 : cx + 33]
                    if red
                    else im[127:139, x : cx + half + 1]
                )
            else:
                area = im[532:550, 28:82]
            yield name, self.amount(area, stack=True)

    def amounts(self, im):
        pot = self.amount(im[305:320, 130:205])
        # Some turns have only two buttons. Look for an explicit Check or Call
        # in either position, including when the middle button is unreadable.
        for x in (122, 232):
            button = im[566:606, x : x + 90]
            if len(button) < 40 or np.median(button[:, :, 2]) < 130:
                continue
            for controls in (button, contrast(button)):
                if "check" in self.line(controls[7:34]).lower():
                    return pot, 0
                if "call" in self.line(controls[:21]).lower():
                    # An unreadable or zero call must never turn into a free check.
                    return pot, self.amount(button[20:]) or None
        return pot, None


def contrast(area):
    gray = cv2.cvtColor(area, cv2.COLOR_BGR2GRAY)
    return cv2.cvtColor(
        cv2.threshold(gray, 160, 255, cv2.THRESH_BINARY)[1], cv2.COLOR_GRAY2BGR
    )


def number(text):
    match = re.search(r"\d+", text.replace(",", "").replace(".", ""))
    return int(match[0]) if match else None
