from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from watcher.monitor import Monitor, TableState
from watcher.vision import ASSETS, Deck, Reader


def test_clipped_card_corners_and_badges(tmp_path):
    deck = Deck(tmp_path)
    for label in ("6c", "4c", "Qh"):
        tile = cv2.imread(str(Path(__file__).parent / "fixtures" / f"{label}.png"))
        assert deck.classify(tile)[0] == label
    club = cv2.imread(str(ASSETS / "cards/6c_board.png"))
    club[:, -1] = (0, 0, 200)
    assert deck.classify(club)[0] == "6c"


def test_stream_identity_survives_brief_drop_only(monkeypatch):
    m = Monitor()
    now = 100
    monkeypatch.setattr("watcher.monitor.time.monotonic", lambda: now)
    frame = np.zeros((675, 336, 3), np.uint8)
    frame[111:525, 24:311] = (49, 110, 25)
    frame[300:303] = 0  # narrow gap in the felt
    window = SimpleNamespace(id=10)
    source = SimpleNamespace(windows=lambda: [(window, False)], read=lambda w: frame)
    reader = SimpleNamespace(target=lambda f: False)
    assert m.locate(source, reader)[0] is None
    reader.target = lambda f: True
    assert m.locate(source, reader)[0] is not None

    # The overlay auto-hides. A continuous table should still work past 25s.
    reader.target = lambda f: False
    for _ in range(30):
        now += 1
        assert m.locate(source, reader)[0] is not None
    good = frame
    frame = None
    assert m.locate(source, reader)[0] is None
    frame = good
    now += 1
    assert m.locate(source, reader)[0] is not None
    now += 6
    assert m.locate(source, reader)[0] is None


def test_no_verification_transfer_between_streams():
    m = Monitor()
    frame = np.zeros((675, 336, 3), np.uint8)
    frame[111:525, 24:311] = (49, 110, 25)
    window = SimpleNamespace(id=10)
    source = SimpleNamespace(windows=lambda: [(window, True)], read=lambda w: frame)
    reader = SimpleNamespace(target=lambda f: False)
    assert m.locate(source, reader)[0] is not None
    source.windows = lambda: [(SimpleNamespace(id=20), False)]
    assert m.locate(source, reader)[0] is None
    source.windows = lambda: [(window, False)]
    assert m.locate(source, reader)[0] is None

    source.windows = lambda: [(window, True)]
    assert m.locate(source, reader)[0] is not None
    source.read = lambda w: np.hstack([frame, frame])
    assert m.locate(source, reader)[0] is None
    source.windows = lambda: [(window, False)]
    source.read = lambda w: frame
    assert m.locate(source, reader)[0] is None


def test_unreadable_tab_shows_preview_without_advice():
    m = Monitor()
    m.live = True
    m.sessions[0].advice = {"action": "Bet"}
    table = np.zeros((624, 336, 3), np.uint8)
    m.process((table, np.zeros((40, 120, 3), np.uint8)), None, m.revision)
    state = m.state()
    assert state["preview"] and "tab" in state["status"]
    assert not state["live"] and state["advice"] is None


def test_ios_timer_crossing_stack():
    tile = cv2.imread(str(Path(__file__).parent / "fixtures/ios-timer.png"))
    assert Reader().amount(tile, stack=True) == 120


def test_action_buttons_and_unreadable_price():
    reader = Reader()
    frame = np.zeros((624, 336, 3), np.uint8)

    def label(text, x, y, scale=0.55):
        cv2.putText(
            frame,
            text,
            (x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            (250, 250, 250),
            1,
            cv2.LINE_AA,
        )

    label("Pot: 100", 138, 317, 0.4)
    frame[566:606, 122:212] = (42, 44, 181)
    frame[566:606, 232:322] = (42, 44, 181)
    label("Call", 252, 581)
    assert reader.amounts(frame) == (100, None)
    label("20", 267, 601)
    assert reader.amounts(frame) == (100, 20)
    frame[566:606, 232:322] = 0
    label("Check", 142, 591)
    assert reader.amounts(frame) == (100, 0)


def test_confirm_amounts_only_for_same_decision():
    s = TableState(practice=True)

    def observe(pot=100, price=20, stack=200, opponents=1, board=("Qs", "Js", "Ts")):
        s.decide(["As", "Ks"], list(board), True, opponents, pot, price, stack)
        return s.advice

    assert observe() is None
    assert observe()["raise_by"] == 80
    assert observe(pot=None)["raise_by"] == 80
    assert observe(stack=None)["raise_by"] == 80
    assert observe(pot=None) is None
    assert "pot" in s.advice_wait
    assert observe(pot=130) is None
    assert observe(pot=130)["raise_by"] == 100
    assert observe(stack=80) is None
    assert observe(stack=80)["raise_by"] == 60
    assert observe(price=None) is None
    assert "Call" in s.advice_wait
    assert observe() is None
    assert observe()["action"] == "Raise"
    assert observe(opponents=0) is None
    assert "opponent" in s.advice_wait
    assert observe() is None
    assert observe(price=0) is None
    assert observe(price=0)["action"] == "Bet"
    assert observe(price=0, board=("Qs", "Js", "Ts", "2d")) is None
    s.suspend()
    assert observe(price=0, board=("Qs", "Js", "Ts", "2d")) is None
