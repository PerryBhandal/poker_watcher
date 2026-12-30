from functools import lru_cache
from itertools import combinations
from random import Random

import eval7

STREETS = {0: "Preflop", 3: "Flop", 4: "Turn", 5: "River"}


@lru_cache(maxsize=256)
def equity(hand, board, opponents):
    """Showdown pot share against uniform unseen holdings, including split pots."""
    hero = list(map(eval7.Card, hand))
    shared = list(map(eval7.Card, board))
    deck = [c for c in eval7.Deck().cards if c not in hero + shared]
    missing = 5 - len(shared)
    rng = Random("".join(hand + board))
    exact = opponents == 1 and missing <= 1
    if exact:
        deals = (
            run + pair
            for run in combinations(deck, missing)
            for pair in combinations([c for c in deck if c not in run], 2)
        )
    else:
        deals = (rng.sample(deck, missing + 2 * opponents) for _ in range(20000))
    total = share = 0
    for deal in deals:
        community = shared + list(deal[:missing])
        score = eval7.evaluate(hero + community)
        winners = 1
        total += 1
        for j in range(missing, len(deal), 2):
            rival = eval7.evaluate(community + list(deal[j : j + 2]))
            if rival > score:
                break
            winners += rival == score
        else:
            share += 1 / winners
    return share / total


def recommend(hand, board, opponents, pot, price, stack):
    if (
        len(hand) != 2
        or len(board) not in STREETS
        or not pot
        or price is None
        or not stack
        or opponents not in range(1, 8)
    ):
        return None
    cards = hand + board
    if "??" in cards or len(set(cards)) != len(cards):
        return None
    price = min(price, stack)
    chance = equity(tuple(hand), tuple(board), opponents)
    odds = price / (pot + price)
    raise_by = bet = None
    if chance > max(0.61 if opponents == 1 else 0.52, odds + 0.26) and stack > price:
        # Preflop the big blind can raise even when checking is free.
        action = "Raise" if price or not board else "Bet"
        reason = "Strong equity for value."
        # The amount is the increase above the call, never the call itself.
        target = round(2 * (pot + price) / 3)
        size = min(stack - price, max(1, price, target))
        if action == "Raise":
            raise_by = size
        else:
            bet = size
    elif not price:
        action, reason = (
            "Check",
            "See the next card for free."
            if len(board) < 5
            else "Take the free showdown.",
        )
    elif chance < odds:
        action, reason = "Fold", "Equity falls short of the call price."
    else:
        action, reason = "Call", "Equity covers the call price."
    return {
        "action": action,
        "raise_by": raise_by,
        "bet": bet,
        "reason": reason,
        "equity": round(chance * 100, 1),
        "odds": round(odds * 100, 1),
    }


class Game:
    """A hand can end without a river. Wait through transient animations and folds."""

    def __init__(self):
        self.number = 0
        self.hand = []
        self.board = []
        self.active = False
        self.history = []
        self.last = None
        self.streak = 0
        self.pot = None
        self.players = [{"name": "", "stack": None} for _ in range(3)]
        self.names = [""] * len(self.players)

    def seats(self, observations):
        observations = list(observations)
        if len(self.players) != len(observations):
            self.players = [{"name": "", "stack": None} for _ in observations]
            self.names = [""] * len(observations)
        for i, (name, cash) in enumerate(observations):
            if cash is not None:
                self.players[i]["stack"] = cash
            if name and name == self.names[i]:
                self.players[i]["name"] = name
            self.names[i] = name

    def end(self):
        if self.active:
            self.history.insert(
                0,
                {
                    "number": self.number,
                    "street": STREETS[len(self.board)],
                    "hand": self.hand,
                    "board": self.board,
                    "pot": self.pot,
                },
            )
            del self.history[10:]
        self.active = False
        self.hand = []
        self.board = []
        self.pot = None

    def observe(self, hand, board, pot):
        key = (hand, board)
        self.streak = self.streak + 1 if self.last == key else 1
        self.last = key
        if len(hand) not in (0, 2) or len(board) not in STREETS:
            return False
        known = [c for c in hand + board if c != "??"]
        # During an all-in runout the turn and river may each last one frame.
        # Accept only a clean extension of a confirmed hand, never a reset.
        runout = (
            self.active
            and hand == self.hand
            and len(board) > len(self.board)
            and board[: len(self.board)] == self.board
            and "??" not in hand + board
        )
        if len(set(known)) != len(known) or (self.streak < 2 and not runout):
            return False
        if not hand and not board:
            if self.streak >= 3:
                self.end()
            return False

        def conflict(old, new):
            return any(a != b and "??" not in (a, b) for a, b in zip(old, new))

        reset = (self.board and not board) or conflict(self.hand, hand)
        if (
            not hand
            and self.board
            and board
            and conflict(self.board, board)
            and self.streak >= 4
        ):
            reset = True
        if self.active and reset:
            self.end()
        if not self.active:
            self.number += 1
            self.active = True
        if len(board) < len(self.board) or conflict(self.board, board):
            return False
        self.board = board
        self.hand = hand or self.hand
        if pot is not None:
            self.pot = pot
        return True
