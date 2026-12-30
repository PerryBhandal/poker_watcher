import logging
import threading
import time
from base64 import b64encode
from collections import deque
from dataclasses import dataclass, field
from difflib import SequenceMatcher

import cv2
import numpy as np

from .game import STREETS, Game, recommend
from .source import TARGET, Discord
from .tabs import detect
from .vision import Deck, Reader, cards, seat_centers, tables


def rivals(frame):
    # Exposed red backs immediately above each name, absent after folding.
    return sum(
        np.count_nonzero(
            cv2.inRange(
                frame[y - 18 : y - 7, x - 21 : x + 21], (0, 0, 120), (120, 120, 255)
            )
        )
        > 85
        for x, y in seat_centers(frame)
    )


def confirmed(values):
    """Require two matching reads, allowing a single missing one in three."""
    known = [v for v in values if v is not None]
    if len(known) >= 2 and known[-1] == known[-2]:
        return known[-1]
    return None


@dataclass
class TableState:
    game: Game = field(default_factory=Game)
    practice: bool = False
    price: int | None = None
    advice: dict | None = None
    advice_wait: str | None = None
    last_decision: tuple | None = None
    amounts: deque = field(default_factory=lambda: deque(maxlen=3))
    updated: float | None = None
    pending: bool = False
    icon: str | None = None

    def suspend(self):
        self.price = self.advice = self.advice_wait = self.last_decision = None
        self.amounts.clear()
        self.game.streak = 0
        self.game.names = [""] * len(self.game.players)
        self.pending = False

    def decide(self, hand, board, good, opponents, pot, price, stack):
        self.price = price
        self.advice = self.advice_wait = None
        # Never carry a reading past a change of cards, action buttons or rivals.
        key = (hand, board, price, opponents)
        if key != self.last_decision:
            self.amounts.clear()
        self.last_decision = key
        self.amounts.append((pot, stack))
        if not self.practice:
            return
        if len(hand) != 2:
            self.advice_wait = "Waiting for both hole cards."
        elif "??" in hand + board:
            self.advice_wait = "Couldn’t identify every card."
        elif not good:
            self.advice_wait = "Confirming the cards."
        elif price is None:
            self.advice_wait = "Waiting for a readable Check or Call button."
        elif not opponents:
            self.advice_wait = "No opponent card backs detected."
        else:
            pot = confirmed(p for p, _ in self.amounts)
            stack = confirmed(s for _, s in self.amounts)
            if len(self.amounts) < 2:
                self.advice_wait = "Confirming the action."
            elif not pot:
                self.advice_wait = "Waiting for a consistent pot amount."
            elif not stack:
                self.advice_wait = "Waiting for a readable stack with chips left."
            else:
                self.advice = recommend(hand, board, opponents, pot, price, stack)

    def snapshot(self, index, live):
        g = self.game
        return {
            "index": index,
            "live": live,
            "practice": self.practice,
            "number": g.number,
            "street": STREETS[len(g.board)] if g.active else "Between hands",
            "players": [p.copy() for p in g.players],
            "hand": g.hand,
            "board": g.board,
            "pot": g.pot,
            "price": self.price if live else None,
            "advice": self.advice if live else None,
            "advice_wait": self.advice_wait if live else None,
            "history": list(g.history),
            "pending": self.pending,
            "icon": self.icon,
            "age": int(time.monotonic() - self.updated) if self.updated else None,
        }


def encode(image):
    return b64encode(
        cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 90])[1]
    ).decode()


class Monitor:
    def __init__(self):
        self.deck = Deck()
        self.sessions = [TableState()]
        self.selected = 0
        self.candidate = None
        self.frames = 0
        self.lock = threading.Lock()
        self.running = True
        self.revision = 0
        self.status = "Looking for Discord"
        self.preview = None
        self.live = False
        self.verified = {}

    @property
    def game(self):
        return self.sessions[self.selected].game

    def control(self, action, index=None):
        with self.lock:
            if index is None:
                index = self.selected
            if not 0 <= index < len(self.sessions):
                return False
            session = self.sessions[index]
            if action == "new":
                self.sessions[index] = TableState(
                    practice=session.practice, icon=session.icon
                )
                self.running = True
            elif action == "pause":
                self.running = not self.running
            elif action == "practice":
                session.practice = not session.practice
                session.advice = session.advice_wait = None
            self.revision += 1
            if action == "pause" or (action == "new" and index == self.selected):
                self.clear(f"Looking for {TARGET}" if self.running else "Paused")
            return True

    def clear(self, status):
        self.status = status
        self.live = False
        self.preview = None
        self.sessions[self.selected].suspend()
        self.candidate = None
        self.frames = 0

    def state(self):
        with self.lock:
            games = [
                s.snapshot(i, self.live and self.selected == i)
                for i, s in enumerate(self.sessions)
            ]
            return {
                **games[self.selected],
                "tables": games,
                "selected": self.selected,
                "target": TARGET,
                "status": self.status,
                "running": self.running,
                "preview": self.preview,
                "labels": sorted({key[:2] for key in self.deck.examples}),
            }

    def route(self, layout, strip, seats):
        # Never attribute a frame from an ambiguous outline or a switch animation.
        if layout is None:
            self.clear("Waiting for a clear table tab")
            return False
        count, selected = layout
        if self.candidate != layout:
            self.clear("Checking table selection")
            self.candidate = layout
        self.frames += 1
        if self.frames < (3 if count < len(self.sessions) else 2):
            return False
        if count > len(self.sessions):
            self.sessions.append(TableState())
        elif count < len(self.sessions):
            # The right table slides left if the original left table closes.
            # Match opponents, excluding the streamer who plays both games.
            def similarity(s):
                if len(s.game.players) != len(seats):
                    return -1
                return sum(
                    SequenceMatcher(None, p["name"].lower(), name.lower()).ratio()
                    for p, (name, _) in zip(s.game.players[:-1], seats[:-1])
                    if name and p["name"]
                )

            scores = list(map(similarity, self.sessions))
            keep = (
                self.selected
                if abs(scores[0] - scores[1]) < 0.4
                else int(scores[1] > scores[0])
            )
            self.sessions = [self.sessions[keep]]
        self.selected = selected
        for i, s in enumerate(self.sessions):
            s.icon = encode(strip[4:40, 4 + 58 * i : 59 + 58 * i])
        return True

    def locate(self, source, reader):
        windows = source.windows()
        now = time.monotonic()
        status = "Cannot read the Discord window" if windows else "Waiting for Discord"
        found_table = False
        for window, named in windows:
            frame = source.read(window)
            if frame is None:
                continue
            candidates = list(tables(frame, include_tabs=True))
            if len(candidates) > 1:
                self.verified.clear()
                return None, f"Expand only {TARGET}’s stream"
            if not candidates:
                status = "Discord visible · No supported poker table found"
                continue
            found_table = True
            if named or self.verified.get(window.id, 0) > now or reader.target(frame):
                # Discord auto-hides stream labels. Renew only while this window
                # still shows one table, with a short grace period for frame drops.
                self.verified = {window.id: now + 4}
                return candidates[0], f"Watching {TARGET}"
        if not any(window.id in self.verified for window, _ in windows):
            self.verified.clear()
        if found_table:
            status = f"Poker table found · Show {TARGET}’s name in Discord"
        return None, status

    def process(self, capture, reader, revision):
        table, strip = capture
        layout = detect(strip)
        with self.lock:
            if revision != self.revision:
                return
            if layout is None or self.candidate != layout:
                self.route(layout, strip, [])
                self.preview = encode(table)
                return
        holes, community = cards(table)
        readings = [self.deck.classify(t) for t in holes + community]
        labels = [r[0] for r in readings]
        hand, board = labels[: len(holes)], labels[len(holes) :]
        pot, price = reader.amounts(table)
        seats = list(reader.seats(table))
        thumbnail = encode(table)
        with self.lock:
            if revision != self.revision or not self.route(layout, strip, seats):
                return
            session = self.sessions[self.selected]
            g = session.game
            g.seats(seats)
            good = g.observe(hand, board, pot)
            if good:
                for tile, (label, confident) in zip(holes + community, readings):
                    if label == "??" and g.streak == 3:
                        self.deck.review(tile)
                    elif confident:
                        self.deck.learn(tile, label)
            self.preview = thumbnail
            session.updated = time.monotonic()
            self.live = True
            session.pending = bool(hand or board) and (not good or "??" in labels)
            self.status = f"Watching {TARGET} · Table {self.selected + 1} of {len(self.sessions)}"
            session.decide(hand, board, good, rivals(table), pot, price, seats[-1][1])

    def run(self):
        reader = Reader()
        source = None
        while True:
            time.sleep(0.35)
            if not self.running:
                continue
            revision = self.revision
            try:
                source = source or Discord()
                table, status = self.locate(source, reader)
                if table is None:
                    with self.lock:
                        retry_soon = self.live
                        if revision == self.revision:
                            self.clear(status)
                    if not retry_soon:
                        time.sleep(1)
                else:
                    self.process(table, reader, revision)
            except Exception:
                logging.getLogger(__name__).exception("Capture interrupted")
                with self.lock:
                    self.clear("Check the X11 display and Discord window")
                source = None
                time.sleep(3)
