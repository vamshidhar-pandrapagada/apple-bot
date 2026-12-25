#!/bin/sh
# Films the runs again and rebuilds apple-bot.mp4. Free: it replays saved answers and never calls Claude. Needs a Mac with Xcode's command line tools.
set -e
cd "$(dirname "$0")"
uv run python film.py
SLOW=s uv run python film.py oily wet          # the slip and the drop, at four times the frame rate for slow motion
swiftc -O encode.swift -o encode
uv run python draw.py
