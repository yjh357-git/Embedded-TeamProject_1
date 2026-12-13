#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"
python3 -m venv .venv            # 시스템 패키지를 쓰지 않으므로 --system-site-packages 불필요
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
echo "완료: source node_c/.venv/bin/activate"
echo "필요 그룹 확인: groups  →  i2c, dialout 포함되어야 함 (없으면 sudo usermod -aG i2c,dialout \$USER 후 재로그인)"
