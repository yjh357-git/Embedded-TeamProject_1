#!/usr/bin/env bash
# Node C 실행 (ENV-3)
cd "$(dirname "$0")"
source .venv/bin/activate
exec python node_c.py --port /dev/ttyAMA0 "$@"
