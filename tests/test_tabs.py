from pathlib import Path

import cv2
import numpy as np
import pytest

from watcher.monitor import Monitor
from watcher.tabs import detect
from watcher.vision import ASSETS, Deck, cards, seat_centers, tables


def strip(name):
    return cv2.imread(str(Path(__file__).parent / "fixtures" / (name + ".png")))


@pytest.mark.parametrize(
    "name,index", [("left", 0), ("left-alert", 0), ("right", 1), ("backs", 1)]
)
def test_outline(name, index):
    header = strip(name)
    assert detect(header) == (2, index)
    assert detect(cv2.GaussianBlur(header, (3, 3), 0)) == (2, index)
    small = cv2.resize(header, None, fx=0.55, fy=0.55)
    enlarged = cv2.resize(small, (120, 40))
    jpeg = cv2.imencode(".jpg", enlarged, [cv2.IMWRITE_JPEG_QUALITY, 65])[1]
    assert detect(cv2.imdecode(jpeg, cv2.IMREAD_COLOR)) == (2, index)


def single(filled):
    header = strip("left-alert")
    header[:, 59:] = 0
    cv2.circle(header, (89, 22), 15, (190, 190, 190), -1 if filled else 1)
    cv2.line(header, (82, 22), (96, 22), (0, 0, 0) if filled else (220, 220, 220), 2)
    if not filled:
        cv2.line(header, (89, 15), (89, 29), (220, 220, 220), 2)
    return header


def test_count():
    assert detect(single(True)) == (1, 0)
    assert detect(single(False)) == (1, 0)
    assert detect(np.zeros((40, 120, 3), np.uint8)) is None
    ambiguous = strip("right")
    ambiguous[:, :58] = strip("left-alert")[:, :58]
    assert detect(ambiguous) is None


@pytest.mark.parametrize("scale", [1, 0.8, 1.3])
def test_ios_green_table(tmp_path, scale):
    phone = np.zeros((675, 336, 3), np.uint8)
    header = strip("ios-header")
    phone[: header.shape[0], : header.shape[1]] = header
    phone[111:525, 24:311] = (49, 110, 25)
    for x, label in [(6, "5c"), (54, "9s")]:
        phone[526:568, x : x + 46] = cv2.imread(str(ASSETS / f"cards/{label}_hole.png"))
    phone[374:427, 67:105] = cv2.imread(str(ASSETS / "cards/3d_board.png"))
    # Seat and stack centers must align even when the header itself is readable.
    for x, y in [(46, 117), (289, 130), (55, 549)]:
        cv2.circle(phone, (x, y + 51), 2, (255, 255, 255), -1)
    frame = cv2.resize(phone, None, fx=scale, fy=scale)
    table, tabs = next(tables(frame, include_tabs=True))
    assert detect(tabs) == (1, 0)
    for x, y in [(49, 120), (286, 133), (58, 541)]:
        assert table[y, x].mean() > 180
    hand, board = cards(table)
    deck = Deck(tmp_path)
    assert [deck.classify(t)[0] for t in hand + board] == ["5c", "9s", "3d"]


def test_switch_and_close():
    m = Monitor()

    def switch(header, seats):
        for _ in range(3):
            m.route(detect(header), header, seats)
        m.game.seats(seats)
        m.game.seats(seats)

    a = [("Alice", 30), ("Bob", 40), ("Hero", 300)]
    b = [("Fred", 60), ("Greg", 80), ("Hero", 500)]
    switch(strip("left"), a)
    m.game.number = 7
    m.control("practice", 0)
    m.live = True
    m.sessions[0].advice = {"action": "Check"}
    m.route((2, 1), strip("right"), b)
    assert not m.live and not m.state()["advice"]
    switch(strip("right"), b)
    assert m.game.number == 0 and not m.state()["practice"]
    m.game.number = 2
    switch(strip("left"), a)
    assert m.game.number == 7 and m.state()["practice"]
    assert m.state()["tables"][1]["players"][0]["name"] == "Fred"
    switch(single(True), b)
    assert len(m.sessions) == 1 and m.game.number == 2
    assert not m.control("new", 1)


def test_red_table_registration():
    image = np.zeros((675, 336, 3), np.uint8)
    image[6:39, :31] = cv2.imread(str(ASSETS / "menu.png"))
    image[:40, 30:150] = strip("left")
    image[107:535, 41:294] = (23, 23, 115)
    table, header = next(tables(image, include_tabs=True))
    assert detect(header) == (2, 0)
    assert len(seat_centers(table)) == 7


def test_independent_practice_and_reset(tmp_path):
    from watcher.vision import Deck

    class Reader:
        def seats(self, frame):
            return [("West", 100), ("East", 300), ("Hero", 190)]

        def amounts(self, frame):
            return 200, 20 if frame[0, 0, 0] else 0

    monitor = Monitor()
    monitor.deck = Deck(tmp_path / "cards")

    def play(name, hand, price):
        table = np.zeros((624, 336, 3), np.uint8)
        table[0, 0] = price
        table[102:113, 27:69] = (50, 60, 190)
        for x, card in zip([9, 56], hand):
            table[469:511, x : x + 46] = cv2.imread(
                str(ASSETS / f"cards/{card}_hole.png")
            )
        for _ in range(4):
            monitor.process((table, strip(name)), Reader(), monitor.revision)

    monitor.control("practice", 0)
    play("left", ["Ac", "7c"], 20)
    assert monitor.state()["advice"]["odds"] == 9.1
    monitor.control("practice", 1)
    play("right", ["5s", "Ks"], 0)
    a, b = monitor.state()["tables"]
    assert a["advice"] is None and a["hand"] == ["Ac", "7c"]
    assert b["advice"]["odds"] == 0
    monitor.control("new", 0)
    a, b = monitor.state()["tables"]
    assert a["number"] == 0 and b["number"] == 1 and b["hand"] == ["5s", "Ks"]
