from pathlib import Path

import cv2
import numpy as np
import pytest

from watcher.monitor import Monitor, rivals
from watcher.tabs import detect
from watcher.vision import ASSETS, Deck, Reader, seat_centers, tables


def red_phone(rows=(109, 205)):
    phone = np.zeros((675, 336, 3), np.uint8)
    header = cv2.imread(str(Path(__file__).parent / "fixtures/ios-header.png"))
    phone[8:59, 4:159] = header
    phone[112:531, 43:293] = (20, 20, 110)
    table = phone[51:]

    def label(text, x, y, scale, color=245):
        cv2.putText(
            table,
            text,
            (x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            (color,) * 3,
            1,
            cv2.LINE_AA,
        )

    for x, y in [(168, 46)] + [(x, y) for y in rows for x in (49, 285)]:
        table[y - 18 : y - 7, x - 21 : x + 21] = (50, 60, 190)
        table[y - 6 : y + 21, x - 34 : x + 34] = 12
        label("Alex", x - 12, y + 4, 0.33)
        label("430", x - 11, y + 17, 0.33)
    table[532:550, 10:105] = 235
    label("910", 42, 546, 0.5, 10)
    label("Pot: 100", 138, 317, 0.4)
    table[566:606, 122:212] = (42, 44, 181)
    label("Call", 146, 581, 0.55)
    label("20", 155, 601, 0.55)
    for x, name in [(9, "5c"), (56, "9s")]:
        table[469:511, x : x + 46] = cv2.imread(str(ASSETS / f"cards/{name}_hole.png"))
    for x, name in [(69, "4h"), (110, "Kc"), (150, "Th")]:
        table[321:374, x : x + 38] = cv2.imread(str(ASSETS / f"cards/{name}_board.png"))
    return phone


@pytest.mark.parametrize("scale", [0.8, 1, 1.3])
def test_compact_tournament(tmp_path, scale):
    frame = cv2.resize(red_phone(), None, fx=scale, fy=scale)
    (capture,) = tables(frame, include_tabs=True)
    table, strip = capture
    assert detect(strip) == (1, 0)
    assert rivals(table) == 5

    monitor = Monitor()
    monitor.deck = Deck(tmp_path / "cards")
    reader = Reader()
    for _ in range(3):
        monitor.process(capture, reader, monitor.revision)
    state = monitor.state()
    assert state["live"]
    assert [p["stack"] for p in state["players"]] == [430] * 5 + [910]
    assert state["hand"] == ["5c", "9s"]
    assert state["board"] == ["4h", "Kc", "Th"]
    assert (state["pot"], state["price"]) == (100, 20)


def test_compact_short_handed_and_dealing():
    phone = red_phone(rows=(205,))
    table = phone[51:]
    # Remove one more seat, then cover the other player's name with a
    # moving card. The stack and the bottom of the nameplate remain visible.
    table[180:230, 250:] = (20, 20, 110)
    table[180:216, 58:79] = (50, 60, 190)
    table = next(tables(phone))
    assert rivals(table) == 2
    seats = list(Reader().seats(table))
    assert len(seats) == 6
    assert seats[0] == ("Alex", 430)
    assert seats[1:3] == [("", None)] * 2
    assert seats[3][1] == 430
    assert seats[4] == ("", None)
    assert seats[5][1] == 910


def test_switch_between_green_and_compact_red(tmp_path):
    fixtures = Path(__file__).parent / "fixtures"
    green = np.zeros((675, 336, 3), np.uint8)
    green[111:525, 24:311] = (49, 110, 25)
    green[:40, 30:150] = cv2.imread(str(fixtures / "left.png"))
    red = red_phone()
    red[13:41, 30:114] = cv2.resize(cv2.imread(str(fixtures / "right.png")), (84, 28))
    monitor = Monitor()
    monitor.deck = Deck(tmp_path / "cards")
    reader = Reader()

    for frame, selected in [(green, 0), (red, 1), (green, 0)]:
        capture = next(tables(frame, include_tabs=True))
        for _ in range(3):
            monitor.process(capture, reader, monitor.revision)
        assert monitor.live and monitor.selected == selected

    left, right = monitor.state()["tables"]
    assert len(left["players"]) == 3 and not left["hand"]
    assert len(right["players"]) == 6 and right["hand"] == ["5c", "9s"]


@pytest.mark.parametrize("rows", [(125, 257), (109, 195, 280)])
def test_red_seat_positions_follow_nameplates(rows):
    table = next(tables(red_phone(rows)))
    assert [y for _, y in seat_centers(table)] == [46] + [
        y for y in rows for _ in range(2)
    ]
    assert rivals(table) == 1 + 2 * len(rows)
    # Folding changes the active count, not the seat positions.
    table[rows[0] - 18 : rows[0] - 7, 28:70] = 0
    assert rivals(table) == 2 * len(rows)
    assert len(seat_centers(table)) == 1 + 2 * len(rows)
