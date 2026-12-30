import cv2
import numpy as np
import pytest

from watcher.game import Game, equity, recommend
from watcher.monitor import Monitor
from watcher.vision import ASSETS, Deck, cards, tables


@pytest.mark.parametrize("scale", [1, 0.75, 1.45, 1.5])
def test_table_registration_and_cross_matching(tmp_path, scale):
    image = np.zeros((624, 336, 3), np.uint8)
    image[60:474, 24:311] = (49, 110, 25)
    for x, label in zip([9, 56], ["Ac", "7c"]):
        image[469:511, x : x + 46] = cv2.imread(str(ASSETS / f"cards/{label}_hole.png"))
    for x, label in zip([69, 110, 150], ["4h", "Kc", "Th"]):
        image[321:374, x : x + 38] = cv2.imread(
            str(ASSETS / f"cards/{label}_board.png")
        )
    deck = Deck(tmp_path)
    del deck.examples["Ac_hole"]
    if scale != 1:
        phone = cv2.copyMakeBorder(image, 51, 0, 0, 0, cv2.BORDER_CONSTANT)
        resized = cv2.resize(phone, None, fx=scale, fy=scale)
        jpeg = cv2.imencode(".jpg", resized, [cv2.IMWRITE_JPEG_QUALITY, 75])[1]
        image = cv2.imdecode(jpeg, cv2.IMREAD_COLOR)
    hand, board = cards(next(tables(image)))
    assert [deck.classify(t)[0] for t in hand + board] == ["Ac", "7c", "4h", "Kc", "Th"]
    for _ in range(3):
        deck.learn(hand[0], "Ac")
    assert (tmp_path / "Ac_hole.png").is_file()


def test_deck(tmp_path):
    deck = Deck(tmp_path)
    assert {key[0] for key in deck.examples} == set("23456789TJQKA")
    for key in deck.examples:
        assert deck.classify(cv2.imread(str(ASSETS / f"cards/{key}.png")))[0] == key[:2]


def test_transitions():
    g = Game()
    hand = ["As", "7h"]
    flop = ["3h", "8s", "Kd"]
    for _ in range(3):
        g.observe(hand, [], 30)
    g.observe([], [], None)
    for _ in range(3):
        g.observe(hand, flop, 60)
    assert g.number == 1
    for _ in range(3):
        g.observe([], flop, 80)
    assert g.active and g.hand == hand
    for _ in range(3):
        g.observe([], [], None)
    assert not g.active and g.history[0]["street"] == "Flop"
    for h in [["Qh", "??"], ["Qh", "2h"], ["Ks", "Js"]]:
        for _ in range(2):
            g.observe(h, [], 30)
    assert g.number == 3 and len(g.history) == 2


def test_equity_and_guardrails():
    assert equity(("2c", "3s"), ("Ah", "Kh", "Qh", "Jh", "Th"), 1) == 0.5
    assert equity(("2c", "3s"), ("Ah", "Kh", "Qh", "Jh", "Th"), 2) == pytest.approx(
        1 / 3
    )
    for h in [["Qs", "Ks"], ["??", "Ks"]]:
        assert recommend(h, ["Qs", "Js", "Ts"], 1, 100, 20, 200) is None
    assert recommend(["As", "Ks"], [], 2, 100, None, 200) is None


@pytest.mark.parametrize(
    "pot,price,stack,action,raise_by",
    [
        (100, 20, 200, "Raise", 80),
        (101, 20, 200, "Raise", 81),
        (100, 20, 30, "Raise", 10),
        (100, 20, 20, "Call", None),
        (100, 0, 200, "Bet", None),
    ],
)
def test_raise_size(pot, price, stack, action, raise_by):
    advice = recommend(["As", "Ks"], ["Qs", "Js", "Ts"], 1, pot, price, stack)
    assert advice["action"] == action
    assert advice["raise_by"] == raise_by
    assert advice["bet"] == (67 if action == "Bet" else None)


def test_free_preflop_action_is_a_sized_raise():
    advice = recommend(["As", "Ac"], [], 1, 90, 0, 225)
    assert advice["action"] == "Raise"
    assert advice["raise_by"] == 60
    assert advice["bet"] is None


def test_opening_bet_is_capped_at_stack():
    advice = recommend(["As", "Ks"], ["Qs", "Js", "Ts"], 1, 100, 0, 30)
    assert advice["action"] == "Bet"
    assert advice["bet"] == 30
    assert advice["raise_by"] is None


def test_controls():
    m = Monitor()
    m.game.number = 7
    m.control("pause")
    assert not m.state()["running"]
    m.control("new")
    assert m.state()["running"] and m.state()["number"] == 0


def test_fast_runout():
    game = Game()
    hand = ["9c", "5d"]
    board = ["Kd", "5c", "Kc", "8h", "Th"]
    for size in (0, 0, 3, 4, 5):
        game.observe(hand, board[:size], 90)
    game.observe(hand, ["Qd", "??", "Th"], 90)
    for _ in range(3):
        game.observe([], [], None)
    assert game.history[0]["board"] == board


def test_web_app():
    from app import app

    client = app.test_client()
    assert client.get("/").status_code == 200
    assert client.get("/cards/Ac").mimetype == "image/png"
    assert client.post("/control/new").status_code == 400
    for action in ["pause", "new"]:
        response = client.post("/control/" + action, headers={"X-Watcher": "1"})
        assert response.json["running"] == (action == "new")
