#!/usr/bin/env bash
cd "$(dirname "$0")"
source .venv/bin/activate
exec python node_c.py --port /dev/ttyAMA0 "$@"
