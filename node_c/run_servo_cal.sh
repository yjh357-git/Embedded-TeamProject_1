#!/usr/bin/env bash
# 서보 보정 (ACT-4) → Ctrl+C 하면 곧바로 node_c.py. 이걸 먼저 켜고 "지금 Node B 를 켜세요"가 나오면 B 실행
cd "$(dirname "$0")"
source .venv/bin/activate
exec python servo_cal.py --port /dev/ttyAMA0 --axis yaw --sign -1 --then-node-c "$@"
