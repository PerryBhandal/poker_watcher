"""Read Discord client windows, never the root screen or other apps."""

import re
from configparser import ConfigParser
from pathlib import Path

import cv2
import numpy as np
from Xlib import X, display, error


def load_username(path):
    config = ConfigParser(interpolation=None)
    with path.open(encoding="utf-8") as file:
        config.read_file(file)
    username = config.get("discord", "username", fallback="").strip()
    if not username:
        raise ValueError(f"Set a non-empty username under [discord] in {path}")
    return username


TARGET = load_username(Path(__file__).resolve().parents[1] / "config.ini")


def matches_target(text):
    return TARGET.casefold() in text.casefold()


class Discord:
    def __init__(self):
        self.display = display.Display()
        self.root = self.display.screen().root
        self.composite = self.display.has_extension("Composite")
        if self.composite:
            self.display.composite_query_version()

    def windows(self):
        prop = self.root.get_full_property(
            self.display.intern_atom("_NET_CLIENT_LIST_STACKING"), X.AnyPropertyType
        )
        ids = (
            reversed(prop.value)
            if prop is not None
            else [w.id for w in self.root.query_tree().children]
        )
        found = []
        for wid in ids:
            win = self.display.create_resource_object("window", int(wid))
            try:
                classes = win.get_wm_class() or ()
                name = win.get_full_property(
                    self.display.intern_atom("_NET_WM_NAME"), X.AnyPropertyType
                )
                title = (
                    name.value.decode("utf8", "ignore")
                    if name
                    else (win.get_wm_name() or "")
                )
                native = any(
                    c.lower() in ("discord", "discordcanary", "discordptb")
                    for c in classes
                )
                if not native and not re.search(r"\bDiscord\b", title, re.IGNORECASE):
                    continue
                if win.get_attributes().map_state != X.IsViewable:
                    continue
                found.append((win, matches_target(title)))
            except (error.XError, UnicodeError):
                continue
        return sorted(found, key=lambda item: not item[1])

    def read(self, win):
        pixmap = None
        try:
            geom = win.get_geometry()
            if geom.width < 200 or geom.height < 300:
                return None
            if self.composite:
                pixmap = win.composite_name_window_pixmap(onerror=lambda *_: True)
            img = (pixmap or win).get_image(
                0, 0, geom.width, geom.height, X.ZPixmap, 0xFFFFFFFF
            )
            pixels = np.frombuffer(img.data, np.uint8).reshape(
                geom.height, geom.width, 4
            )
            return cv2.cvtColor(pixels, cv2.COLOR_BGRA2BGR)
        except (error.XError, ValueError):
            return None
        finally:
            if pixmap:
                pixmap.free(onerror=lambda *_: True)

    def close(self):
        self.display.close()
