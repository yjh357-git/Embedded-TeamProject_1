#!/usr/bin/env bash
cd "$(dirname "$0")"
source .venv/bin/activate
exec python servo_cal.py --port /dev/ttyAMA0 --axis yaw --sign -1 --then-node-c "$@"
