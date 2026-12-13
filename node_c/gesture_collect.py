#!/usr/bin/env python3
"""
gesture_collect.py — 제스처 데이터 수집 (IMU-3)   ※ 수업 23_gesture_collect.py 와 대조해 부록 A에 기록
  python3 gesture_collect.py --who hy --label idle  --reps 40
  python3 gesture_collect.py --who hy --label shake --reps 40
  python3 gesture_collect.py --who hy --label circle --reps 40
  python3 gesture_collect.py --who hy --label tap   --reps 40
  (팀원은 --who 에 본인 이니셜. 3명 모두 제공해야 조건 충족)

동작 정의 (세 명이 똑같이 하도록 문서화)
  idle   : 리모컨을 든 채 가만히, 또는 자연스럽게 조금 움직이기 (명령 아님)
  shake  : 좌우로 빠르게 2~3회 흔들기
  circle : 리모컨 끝으로 공중에 원 1개 그리기 (약 1초)
  tap    : 리모컨을 아래로 짧게 '톡' 1회 내렸다 멈추기

윈도우: 50 Hz × 1.5 s = 75 샘플, 각 샘플 [ax ay az(g, 보정) gx gy gz(dps, 바이어스 제거)]
저장  : data/gestures/<who>/<label>_<번호>.npy  +  data/gestures/index.csv (메타데이터)
"""
import argparse
import csv
import json
import os
import time

import numpy as np
from smbus2 import SMBus

ADDR = 0x68
ACC_LSB, GYR_LSB = 16384.0, 131.0
FS, WIN = 50, 75
LABELS = ["idle", "shake", "circle", "tap"]


def s16(h, l):
    v = (h << 8) | l
    return v - 65536 if v & 0x8000 else v


def init(bus):
    who = bus.read_byte_data(ADDR, 0x75)
    assert who in (0x68, 0x70, 0x71, 0x73), f"WHO_AM_I 0x{who:02X}"
    bus.write_byte_data(ADDR, 0x6B, 0x00)
    time.sleep(0.1)
    bus.write_byte_data(ADDR, 0x1A, 0x03)
    bus.write_byte_data(ADDR, 0x19, 0x13)
    bus.write_byte_data(ADDR, 0x1B, 0x00)
    bus.write_byte_data(ADDR, 0x1C, 0x00)


def read_raw(bus):
    d = bus.read_i2c_block_data(ADDR, 0x3B, 14)
    return ([s16(d[i], d[i + 1]) / ACC_LSB for i in (0, 2, 4)],
            [s16(d[i], d[i + 1]) / GYR_LSB for i in (8, 10, 12)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--who", required=True, help="수집자 이니셜 (예: hy)")
    ap.add_argument("--label", required=True, choices=LABELS)
    ap.add_argument("--reps", type=int, default=40)
    ap.add_argument("--out", default="data/gestures")
    args = ap.parse_args()

    cal = json.load(open("imu_cal.json")) if os.path.exists("imu_cal.json") else \
        {"acc_offset": [0, 0, 0], "acc_scale": [1, 1, 1]}
    off, sc = cal["acc_offset"], cal["acc_scale"]

    d = os.path.join(args.out, args.who)
    os.makedirs(d, exist_ok=True)
    idx_path = os.path.join(args.out, "index.csv")
    new_idx = not os.path.exists(idx_path)
    idx = open(idx_path, "a", newline="")
    iw = csv.writer(idx)
    if new_idx:
        iw.writerow(["file", "who", "label", "time", "dt_mean_ms", "dt_max_ms"])
    start = len([f for f in os.listdir(d) if f.startswith(args.label + "_")])

    with SMBus(1) as bus:
        init(bus)
        print("자이로 바이어스 교정 중... 2초간 움직이지 마세요")
        acc = np.zeros(3)
        t_next = time.monotonic()
        for _ in range(100):
            acc += read_raw(bus)[1]
            t_next += 1 / FS
            time.sleep(max(0, t_next - time.monotonic()))
        bias = acc / 100
        print(f"bias = {np.round(bias, 2)} dps")
        print(f"[{args.who}] '{args.label}' {args.reps}회 수집. 'GO!'가 뜨면 1.5초 안에 동작하세요\n")

        for r in range(args.reps):
            for c in ("3", "2", "1"):
                print(c, end=" ", flush=True)
                time.sleep(0.4)
            print("GO!", flush=True)
            buf, ts = [], []
            t_next = time.monotonic()
            while len(buf) < WIN:
                ts.append(time.monotonic())
                a, g = read_raw(bus)
                buf.append([(a[k] - off[k]) / sc[k] for k in range(3)] + [g[k] - bias[k] for k in range(3)])
                t_next += 1 / FS
                time.sleep(max(0, t_next - time.monotonic()))
            x = np.array(buf, np.float32)
            dt = np.diff(ts) * 1000
            name = f"{args.label}_{start + r:03d}.npy"
            np.save(os.path.join(d, name), x)
            iw.writerow([f"{args.who}/{name}", args.who, args.label, time.strftime("%F %T"),
                         f"{dt.mean():.3f}", f"{dt.max():.3f}"])
            idx.flush()
            gmax = np.linalg.norm(x[:, 3:], axis=1).max()
            print(f"  [{r + 1}/{args.reps}] 저장 {name}  (자이로 최대 {gmax:.0f} dps)")
            time.sleep(1.0)
    idx.close()
    print("\n완료. 잘못 찍힌 회차는 해당 .npy 파일과 index.csv 줄을 지우면 됩니다.")


if __name__ == "__main__":
    main()
