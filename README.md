# Poker Watcher

Run `./run.sh` here to start or reopen the [local dashboard](http://127.0.0.1:8765). The launcher installs dependencies into .venv the first time. Tested on Ubuntu with Python 3.12, X11 and a compositing window manager. Python's venv package must be available.

To change the Discord streamer, edit `username` under `[discord]` in [config.ini](config.ini). Enter the name without quotes. Matching ignores capitalization. The watcher reads the file at startup. To apply a change, restart the background service with `systemctl --user restart poker-watcher` or stop a foreground run with Ctrl+C and start `./run.sh` again.

Show the configured name and one portrait phone stream in an unminimized Discord window. Keep the phone's top bar visible. The watcher checks the name by title or OCR. It automatically recognizes green three-seat tables and red six-seat and eight-seat tournaments. It uses the menu icon to align the compact iOS layout and the side nameplates to locate tournament seats. It retries after interruptions. It can't join calls, change streams or click poker controls. Name matching in a sidebar can't establish who is sharing when multiple streams are present.

Once verified, the watcher follows a single table in the same Discord window even if the name overlay fades. It allows gaps of up to four seconds between detections. If the window disappears, multiple streams appear, or the gap lasts longer, show the name again. A change of streamer in the same window without a visible interruption can go undetected.

## Table switching

When two tables appear in the phone header, the dashboard shows Table 1 on the left and Table 2 on the right. The teal outline identifies the selected game. Gray and red notification borders do not switch games. An unclear outline temporarily suspends updates. Click a dashboard tab to inspect it locally. The dashboard follows the next selection change on the stream.

The icons reflect the phone header. Only the selected table exposes the board, stacks and action buttons. Hidden tables retain their last observations with an age and no current advice. Hands played entirely off-screen can be missed. When two tabs become one, the watcher compares seat counts and opponent names to identify the survivor. If those clues are inconclusive it keeps the last selected game.

- **Start new game** resets the displayed table's hand counter, players and recent hands. Card images survive resets.
- **Pause** stops capture for both tables until resumed. Closing the page leaves the watcher running. Use Ctrl+C after a foreground launch. To stop the initial background session use `systemctl --user stop poker-watcher`. The temporary service doesn't start at login.
- **Card library** shows actual recognized cards. Player names, stacks in tournament chips and ten recent hands stay in memory. Names and amounts may show the last legible value through animations. Low resolution, a new theme or skipped frames can cause misses. Check the preview.
- **Practice advice** starts off independently for each table. Use only where permitted. [PokerStars prohibits real-time action recommendations](https://www.pokerstars.com/poker/room/prohibited/). The estimate requires action buttons, a readable price, pot and stack, complete cards and an opponent showing card backs. Against one opponent the evaluator enumerates turn and river outcomes exactly. Other situations use 20,000 sampled deals. Ties share the pot. The policy compares showdown equity to pot odds and uses a value threshold for betting or raising. It assumes random holdings and ignores ranges, future betting, side pots and tournament payouts. This is a heuristic.

**Raise by** shows the extra chips above the call. For a pot of 100 and a call of 20, “Raise by 80 chips” means putting in 100 chips now. When checking is free, the amount is a raise over the blind preflop or an opening bet after the flop. The target is two-thirds of the pot after calling, rounded to whole chips, with the call amount as a floor. The watcher caps the amount at the chips left after calling and marks an all-in. It cannot see the table’s exact minimum raise.

When advice is on, the panel explains what is missing. The watcher confirms the cards, price and opponent count across two readings. For the same decision, it can use two matching pot or stack readings from the last three frames if one is unreadable. A conflicting value, missing action button or unclear table selection suspends advice. If amounts or cards are hard to read, enlarge the stream and check the preview. Repeated OCR readings can still be wrong.

## Local card learning

OpenCV compares the rank and suit independently using assets/cards. New cards enter data/cards after three confident observations and become templates immediately. Files use standard rank and suit codes, e.g. Th_board.png for ten of hearts. Repeated observations may be of the same frame and cannot independently verify a label. Ambiguous crops stay separate in data/review with a limit of 104. For a future tuning pass, ask Codex to inspect the two data folders, verify labels, promote good crops to assets/cards and rerun tests. The watcher writes no full frames. The dashboard and preview are accessible to local processes on port 8765.

Run `.venv/bin/python -m pip install pytest` then `.venv/bin/python -m pytest -q`. To serve without opening a browser use `./run.sh --no-browser`. The English OCR model comes from [tessdata_fast](https://github.com/tesseract-ocr/tessdata_fast) under the Apache 2.0 license in assets/LICENSE.tesseract.
