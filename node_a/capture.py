# capture.py — camera.py로 학습 사진 저장
# 사용: python3 capture.py --train   (또는 --vali, --test)
import os
import re
import sys
import time

import cv2

from camera import Camera

mode = sys.argv[1].lstrip("-")                                  # train / vali / test
if mode not in ("train", "vali", "test"):
    sys.exit("사용: python3 capture.py --train | --vali | --test")
names = {"1": "pen", "2": "paper", "3": "battery", "4": "empty"}
name = names[input("1 pen / 2 paper / 3 battery / 4 empty : ").strip()]
folder = os.path.join(os.path.expanduser("~/teamproject/picture"), mode, name)
os.makedirs(folder, exist_ok=True)
nums = [int(m.group(1)) for f in os.listdir(folder)
        if (m := re.fullmatch(rf"{name}_(\d+)\.jpg", f))]
k = max(nums, default=0) + 1                                    # 마지막 번호 다음부터 이어서
n, gap = (3, 0.3) if mode == "train" else (1, 0)               # train: 엔터마다 0.5초 간격 20장

cam = Camera(source="pi")          # Pi 카메라가 안 잡히면 에러 (가짜 합성 영상 방지)
time.sleep(2)                      # 자동 노출이 자리 잡을 때까지 대기
try:
    while input(f"[{mode}/{name}] 엔터=촬영, q=종료 : ").strip().lower() != "q":
        for i in range(n):
            path = os.path.join(folder, f"{name}_{k}.jpg")
            cv2.imwrite(path, cam.read())
            print(f"저장 → {path}")
            k += 1
            if i < n - 1:
                time.sleep(gap)
finally:
    cam.close()