#!/usr/bin/env python3
"""
imu_tilt.py — 상보필터 기울기각 추정 (IMU-6)
  python3 imu_tilt.py              # 실시간 각도 표시 + CSV 저장 (Ctrl+C로 종료)
  python3 imu_tilt.py --tau 0.5    # 시정수 바꿔 보기

1) 시작 2초: 정지 상태 평균 → 자이로 바이어스 교정
2) 가속도 보정: a_cal = (a_raw - offset) / scale   (imu_cal.json, 뒤집기 시험으로 구한 값)
3) 가속도 각:  roll = atan2(ay, az),  pitch = atan2(-ax, sqrt(ay^2 + az^2))
4) 상보필터:   angle = α·(angle + gyro·dt) + (1-α)·acc_angle
   α = τ / (τ + dt)   (τ = 시정수, dt = 0.02 s)
   → τ보다 빠른 변화는 자이로(노이즈 적음), 느린 변화는 가속도(드리프트 없음)를 믿는다
"""
import argparse
import csv
import json
import math
import os
import time

from smbus2 import SMBus

ADDR = 0x68
ACC_LSB, GYR_LSB = 16384.0, 131.0
DT = 0.02  # 50 Hz
CAL_FILE = "imu_cal.json"
DEFAULT_CAL = {  # 2026-12-07 뒤집기 시험 결과 (az 위 +1.157, 아래 -0.888)
    "acc_offset": [0.0, 0.0, 0.1345],
    "acc_scale": [1.0, 1.0, 1.0225],
}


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
    a = [s16(d[i], d[i + 1]) / ACC_LSB for i in (0, 2, 4)]
    g = [s16(d[i], d[i + 1]) / GYR_LSB for i in (8, 10, 12)]
    return a, g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tau", type=float, default=0.5, help="시정수 [s]")
    ap.add_argument("--out", default=f"tilt_{time.strftime('%Y%m%d_%H%M%S')}.csv")
    args = ap.parse_args()

    if not os.path.exists(CAL_FILE):
        json.dump(DEFAULT_CAL, open(CAL_FILE, "w"), indent=2)
    cal = json.load(open(CAL_FILE))
    off, sc = cal["acc_offset"], cal["acc_scale"]

    alpha = args.tau / (args.tau + DT)
    print(f"τ = {args.tau} s, dt = {DT} s → α = τ/(τ+dt) = {alpha:.4f}")

    with SMBus(1) as bus:
        init(bus)
        # ---- 1) 자이로 바이어스 교정 (2초) ----
        print("자이로 바이어스 교정 중... 2초간 움직이지 마세요")
        acc_b = [0.0] * 3
        n = 100
        t_next = time.monotonic()
        for _ in range(n):
            _, g = read_raw(bus)
            for k in range(3):
                acc_b[k] += g[k]
            t_next += DT
            time.sleep(max(0, t_next - time.monotonic()))
        bias = [v / n for v in acc_b]
        print(f"bias gx={bias[0]:+.2f} gy={bias[1]:+.2f} gz={bias[2]:+.2f} dps")

        f = open(args.out, "w", newline="")
        w = csv.writer(f)
        w.writerow(["t_s", "roll_acc", "roll_gyro_only", "roll_cf", "pitch_acc", "pitch_gyro_only", "pitch_cf"])

        roll = pitch = None
        roll_g = pitch_g = 0.0
        t0 = time.monotonic()
        t_next = t0
        last_print = 0
        print("측정 시작 (Ctrl+C 종료). 손으로 기울여 보세요")
        try:
            while True:
                a, g = read_raw(bus)
                ax, ay, az = ((a[k] - off[k]) / sc[k] for k in range(3))
                gx, gy, _ = (g[k] - bias[k] for k in range(3))

                roll_acc = math.degrees(math.atan2(ay, az))
                pitch_acc = math.degrees(math.atan2(-ax, math.hypot(ay, az)))
                if roll is None:                       # 첫 샘플은 가속도 각으로 시작
                    roll, pitch = roll_acc, pitch_acc
                    roll_g, pitch_g = roll_acc, pitch_acc
                roll = alpha * (roll + gx * DT) + (1 - alpha) * roll_acc
                pitch = alpha * (pitch + gy * DT) + (1 - alpha) * pitch_acc
                roll_g += gx * DT                      # 비교용: 자이로만 적분 (드리프트 확인)
                pitch_g += gy * DT

                t = time.monotonic() - t0
                w.writerow([f"{t:.3f}", f"{roll_acc:.3f}", f"{roll_g:.3f}", f"{roll:.3f}",
                            f"{pitch_acc:.3f}", f"{pitch_g:.3f}", f"{pitch:.3f}"])
                if t - last_print >= 0.2:
                    last_print = t
                    print(f"\rroll {roll:+7.2f}° (acc {roll_acc:+7.2f})   "
                          f"pitch {pitch:+7.2f}° (acc {pitch_acc:+7.2f})   ", end="", flush=True)
                t_next += DT
                time.sleep(max(0, t_next - time.monotonic()))
        except KeyboardInterrupt:
            pass
        finally:
            f.close()
            print(f"\n저장: {args.out}  (가속도각·자이로 적분·상보필터 비교 그래프 원자료)")


if __name__ == "__main__":
    main()
