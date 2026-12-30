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
        icon = cv2.resize(MENU, None, fx=scale, fy=scale)
        if any(n < m for n, m in zip(area.shape, icon.shape)):
            continue
        match = cv2.matchTemplate(
            cv2.cvtColor(area, cv2.COLOR_BGR2GRAY), icon, cv2.TM_CCOEFF_NORMED
        )
        _, score, _, (u, v) = cv2.minMaxLoc(match)
        if score < 0.62:
            continue
        transform = np.float32([[scale, 0, x0 + u], [0, scale, y0 + v - 6 * scale]])
        phone = cv2.warpAffine(
            frame, transform, (336, 675), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR
        )
        yield phone[51:], phone[:40, 30:150]


def tables(frame, *, include_tabs=False):
    for table, strip in red_tables(frame):
        yield (table, strip) if include_tabs else table
    green = cv2.inRange(
        cv2.cvtColor(frame, cv2.COLOR_BGR2HSV), (38, 90, 42), (88, 255, 255)
    )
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
        table = cv2.warpAffine(
            frame, transform, (336, 624), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR
        )
        if table[114:141, 15:80].mean() < 155 and table[114:141, 255:317].mean() < 155:
            if not include_tabs:
                yield table
                continue
            # The 120 x 40 strip contains only the two tab positions above the felt.
            offset = transform.copy()
            offset[:, 2] += transform[:, :2] @ np.float32([30, -51])
            strip = cv2.warpAffine(
                frame, offset, (120, 40), flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR
            )
            yield table, strip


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
            # The rank may occupy most of the first few columns.
            cols = np.flatnonzero(edge.mean(0) > 155)
            if not len(cols):
                continue
            x = int(cols[0]) + x0 - 5
            while (
                x < x0 + 4 and white[y + 3 : y + 15, x - 1].mean() > 210 and x > x0 - 4
            ):
                x -= 1
            if x == x0 - 5:  # adjacent hero cards
                x = x0
            tile = table[y : y + h, x : x + w].copy()
            if white[y : y + int(w * 0.55), x : x + w].mean() > 145:
                row.append(tile)
        yield row


def features(tile):
    gray = cv2.cvtColor(tile, cv2.COLOR_BGR2GRAY)
    size = tile.shape[1]

    def glyph(x1, y1, x2, y2):
        a = gray[
            round(y1 * size) : round(y2 * size), round(x1 * size) : round(x2 * size)
        ]
        ys, xs = np.where(a < 166)
        if len(xs) < 6:
            return np.zeros((32, 24), np.float32)
        a = a[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
        return cv2.resize(np.clip((221.0 - a) / 160, 0, 1), (24, 32)).astype(np.float32)

    red = (tile[:, :, 2].astype(float) - tile[:, :, 0] > 70).sum() > 20
    return glyph(0.028, 0.025, 0.36, 0.405), glyph(0.028, 0.41, 0.34, 0.707), red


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
            for name, ref in self.examples.items():
                if index and red != ref[2]:
                    continue
                label = name[1] if index else name[0]
                score = float(
                    cv2.matchTemplate(feature, ref[index], cv2.TM_CCORR_NORMED)[0, 0]
                )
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


def seat_centers(table):
    if tournament(table):
        return [
            (167, 46),
            (48, 109),
            (287, 109),
            (48, 195),
            (287, 195),
            (48, 280),
            (287, 280),
        ]
    return [(48, 120), (286, 120)]


class Reader:
    def __init__(self):
        self.ocr = tesserocr.PyTessBaseAPI(path=str(ASSETS), psm=7)

    def target(self, frame):
        from .source import TARGET

        self.ocr.SetPageSegMode(11)
        self.ocr.SetImage(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
        result = TARGET in self.ocr.GetUTF8Text().lower()
        self.ocr.SetPageSegMode(7)
        return result

    def line(self, area):
        gray = cv2.cvtColor(area, cv2.COLOR_BGR2GRAY)
        self.ocr.SetImage(
            Image.fromarray(
                255 - cv2.resize(gray, None, fx=5, fy=5, interpolation=cv2.INTER_CUBIC)
            )
        )
        return self.ocr.GetUTF8Text().strip(" |\n")

    def seats(self, im):
        red = tournament(im)
        for cx, cy in seat_centers(im) + [(55, 470)]:
            hero = cy == 470
            half = 40 if hero else 32
            x = cx - half
            if not hero and not red:
                _b, g, r = im[cy + 8 : cy + 18, cx - 27 : cx + 26].mean((0, 1))
                if g - r > 18:
                    yield "", None
                    continue
            if cx == 48 and not red:
                x = 21
            area = (
                im[513:530, 17:97] if hero else im[cy - 6 : cy + 7, x : cx + half + 1]
            )
            name = self.line(cv2.normalize(area, None, 0, 255, cv2.NORM_MINMAX))
            name = max(name.split(), key=len, default="")
            # Blue text denotes an action, even if OCR misspells it.
            if np.sum(area[:, :, 0].astype(float) - area[:, :, 2] > 60) > 14:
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
                    else im[128:140, x : cx + half + 1]
                )
                cash = self.line(area)
                if number(cash) is None:
                    cash = self.line(
                        cv2.threshold(area, 160, 255, cv2.THRESH_BINARY)[1]
                    )
            else:
                cash = self.line(im[532:550, 28:82])
            yield name, 0 if "all" in cash.lower() else number(cash)

    def amounts(self, im):
        pot = number(self.line(im[305:320, 130:205]))
        controls = im[566:606, 122:212]
        if len(controls) < 40:
            return pot, None
        if np.median(controls[:, :, 2]) < 130:
            # A call for the entire stack has only Fold and Call.
            controls = im[566:606, 232:322]
            if (
                np.median(controls[:, :, 2]) >= 130
                and "call" in self.line(controls[:21]).lower()
            ):
                return pot, number(self.line(controls[20:]))

            return pot, None
        label = self.line(controls[7:34])
        if "check" in label.lower():
            return pot, 0
        if "call" in self.line(controls[:21]).lower():
            return pot, number(self.line(controls[20:]))
        return pot, None


def number(text):
    match = re.search(r"\d+", text.replace(",", "").replace(".", ""))
    return int(match[0]) if match else None
