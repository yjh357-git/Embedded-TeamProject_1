#!/usr/bin/env python3
"""
imu_check.py — Node C IMU 점검 + IMU-1/IMU-2 근거 데이터 수집
  python3 imu_check.py            # 10초 측정
  python3 imu_check.py --sec 60   # 60초 측정 (보고서용 dt 분포는 60초 이상 권장)

IMU-1: WHO_AM_I 확인 → SLEEP 해제 → DLPF·샘플레이트·풀스케일 설정
       → 0x3B부터 14바이트 버스트 리드 → 2의 보수 변환
IMU-2: 50 Hz 고정 주기, '절대 시각' 기준으로 다음 샘플 시각을 잡음(오차 누적 없음)
       → 실측 dt를 CSV로 저장하고 평균·표준편차·최대·99% 지점 출력
"""
import argparse
import csv
import statistics
import time

from smbus2 import SMBus

ADDR = 0x68
REG_SMPLRT_DIV, REG_CONFIG, REG_GYRO_CFG, REG_ACCEL_CFG = 0x19, 0x1A, 0x1B, 0x1C
REG_ACCEL_XOUT_H, REG_PWR_MGMT_1, REG_WHO_AM_I = 0x3B, 0x6B, 0x75
WHO_OK = {0x68: "MPU-6050", 0x70: "MPU-6500", 0x71: "MPU-9250", 0x73: "MPU-9255"}

ACC_LSB = 16384.0   # ±2 g
GYR_LSB = 131.0     # ±250 dps


def s16(hi, lo):
    """2의 보수 변환: 16비트 부호 있는 정수"""
    v = (hi << 8) | lo
    return v - 65536 if v & 0x8000 else v


def init(bus):
    who = bus.read_byte_data(ADDR, REG_WHO_AM_I)
    if who not in WHO_OK:
        raise SystemExit(f"WHO_AM_I = 0x{who:02X} → 결선/주소 확인 필요")
    print(f"[1] WHO_AM_I = 0x{who:02X} ({WHO_OK[who]})")
    bus.write_byte_data(ADDR, REG_PWR_MGMT_1, 0x00)   # SLEEP 해제
    time.sleep(0.1)
    bus.write_byte_data(ADDR, REG_CONFIG, 0x03)       # DLPF 약 44 Hz
    bus.write_byte_data(ADDR, REG_SMPLRT_DIV, 0x13)   # 1 kHz / (1+19) = 50 Hz
    bus.write_byte_data(ADDR, REG_GYRO_CFG, 0x00)     # ±250 dps
    bus.write_byte_data(ADDR, REG_ACCEL_CFG, 0x00)    # ±2 g
    print("[2] SLEEP 해제, DLPF 44Hz, 샘플레이트 50Hz, ±2g/±250dps 설정 완료")


def read14(bus):
    d = bus.read_i2c_block_data(ADDR, REG_ACCEL_XOUT_H, 14)   # 14바이트 버스트 리드
    ax, ay, az = (s16(d[i], d[i + 1]) / ACC_LSB for i in (0, 2, 4))
    temp = s16(d[6], d[7])
    gx, gy, gz = (s16(d[i], d[i + 1]) / GYR_LSB for i in (8, 10, 12))
    return ax, ay, az, gx, gy, gz, temp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sec", type=float, default=10.0)
    ap.add_argument("--out", default=f"imu_dt_{time.strftime('%Y%m%d_%H%M%S')}.csv")
    args = ap.parse_args()

    period = 1.0 / 50
    with SMBus(1) as bus:
        init(bus)
        rows, dts = [], []
        t_start = time.monotonic()
        t_next = t_start
        t_prev = None
        n = int(args.sec * 50)
        print(f"[3] {args.sec:.0f}초 측정 중... 보드를 평평하게 두고 움직이지 마세요")
        for i in range(n):
            now = time.monotonic()
            ax, ay, az, gx, gy, gz, _ = read14(bus)
            dt = (now - t_prev) * 1000 if t_prev is not None else float("nan")
            t_prev = now
            if i > 0:
                dts.append(dt)
            rows.append([i, f"{now - t_start:.6f}", f"{dt:.3f}",
                         f"{ax:.4f}", f"{ay:.4f}", f"{az:.4f}", f"{gx:.3f}", f"{gy:.3f}", f"{gz:.3f}"])
            t_next += period                         # 절대 시각 기준 → 오차 누적 없음
            sleep = t_next - time.monotonic()
            if sleep > 0:
                time.sleep(sleep)

    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["i", "t_s", "dt_ms", "ax_g", "ay_g", "az_g", "gx_dps", "gy_dps", "gz_dps"])
        w.writerows(rows)

    s = sorted(dts)
    p99 = s[int(len(s) * 0.99) - 1]
    print(f"\n[4] dt (목표 20.000 ms, n={len(dts)})")
    print(f"    평균 {statistics.mean(dts):.3f} ms | 표준편차 {statistics.stdev(dts):.3f} ms | "
          f"최소 {s[0]:.3f} | 최대 {s[-1]:.3f} | 99% {p99:.3f}")
    print(f"    실제 샘플링 {1000 / statistics.mean(dts):.2f} Hz")

    def col(k):
        return [float(r[k]) for r in rows]
    print("\n[5] 정지 상태 평균 (정상 기준)")
    print(f"    가속도 ax={statistics.mean(col(3)):+.3f} ay={statistics.mean(col(4)):+.3f} "
          f"az={statistics.mean(col(5)):+.3f} g   ← 평평하면 az≈+1, 나머지≈0")
    print(f"    자이로 gx={statistics.mean(col(6)):+.2f} gy={statistics.mean(col(7)):+.2f} "
          f"gz={statistics.mean(col(8)):+.2f} dps ← 이 값이 자이로 바이어스 (IMU-6 교정에 사용)")
    print(f"\n저장: {args.out}  (보고서 4.3절 dt 분포 그래프 원자료)")


if __name__ == "__main__":
    main()
