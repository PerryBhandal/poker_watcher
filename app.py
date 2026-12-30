import logging
import sys
import threading
import webbrowser

from flask import Flask, abort, request
from werkzeug.serving import make_server

from watcher.monitor import Monitor
from watcher.vision import ROOT

app = Flask(__name__)
app.config["TRUSTED_HOSTS"] = ["127.0.0.1", "localhost"]
monitor = Monitor()


@app.after_request
def headers(response):
    response.headers["Cache-Control"] = "no-store"
    response.headers["X-Frame-Options"] = "DENY"
    return response


@app.get("/")
def index():
    return app.send_static_file("index.html")


@app.get("/state")
def state():
    return monitor.state()


@app.post("/control/<action>")
def control(action):
    if request.headers.get("X-Watcher") != "1" or action not in (
        "new",
        "pause",
        "practice",
    ):
        abort(400)
    index = request.args.get("table", type=int)
    if ("table" in request.args and index is None) or not monitor.control(
        action, index
    ):
        abort(400)
    return monitor.state()


@app.get("/cards/<label>")
def card(label):
    if label not in monitor.state()["labels"]:
        abort(404)
    from flask import send_file

    for folder in (ROOT / "assets/cards", monitor.deck.directory):
        for path in folder.glob(label + "_*.png"):
            return send_file(path)
    abort(404)


if __name__ == "__main__":
    logging.getLogger("werkzeug").setLevel(logging.ERROR)
    url = "http://127.0.0.1:8765"
    from urllib.error import URLError
    from urllib.request import urlopen

    try:
        with urlopen(url + "/state", timeout=1) as response:
            if b'"labels"' in response.read():
                print("Poker Watcher already running at " + url)
                if "--no-browser" not in sys.argv:
                    webbrowser.open(url)
                sys.exit(0)
    except (URLError, TimeoutError):
        pass
    server = make_server("127.0.0.1", 8765, app)
    threading.Thread(target=monitor.run, daemon=True).start()
    print("Poker Watcher • " + url, flush=True)
    if "--no-browser" not in sys.argv:
        webbrowser.open(url)
    server.serve_forever()
