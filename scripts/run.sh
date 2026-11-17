#!/usr/bin/env bash
# Start the console on the Pi. Extra arguments go to server.py (e.g. --https).
cd "$(dirname "$0")/../pi"
exec .venv/bin/python server.py "$@"
