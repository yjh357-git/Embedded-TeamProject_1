"""
node_c/imu.py — MPU-6050/9250 드라이버 + 상보필터 (IMU-1, IMU-6)
  ※ 출발 코드: mpu6050.cpp, sensors.py (Day 07-1) → Python(smbus2)으로 옮김
"""
import json
import math
import os
import time

ADDR = 0x68
WHO_OK = {0x68: "MPU-6050", 0x70: "MPU-6500", 0x71: "MPU-9250", 0x73: "MPU-9255"}
ACC_LSB, GYR_LSB = 16384.0, 131.0          # ±2 g, ±250 dps
FS = 50
DT = 1.0 / FS
HERE = os.path.dirname(os.path.abspath(__file__))
CAL_FILE = os.path.join(HERE, "imu_cal.json")
DEFAULT_CAL = {"acc_offset": [0.0, 0.0, 0.1345], "acc_scale": [1.0, 1.0, 1.0225]}


def s16(h, l):
    """2의 보수 변환"""
    v = (h << 8) | l
    return v - 65536 if v & 0x8000 else v


class IMU:
    GYRO_FS = {250: (0x00, 131.0), 500: (0x08, 65.5), 1000: (0x10, 32.8), 2000: (0x18, 16.4)}

    def __init__(self, bus=1, addr=ADDR, gyro_dps=250):
        """gyro_dps: 제스처 = 250 (학습 데이터와 동일), 서보 보정 = 2000 (빠른 회전 포화 방지)"""
        from smbus2 import SMBus
        self.bus = SMBus(bus)
        self.addr = addr
        who = self.bus.read_byte_data(addr, 0x75)          # 1) WHO_AM_I
        if who not in WHO_OK:
            raise RuntimeError(f"WHO_AM_I 0x{who:02X}")
        self.chip = WHO_OK[who]
        self.bus.write_byte_data(addr, 0x6B, 0x00)         # 2) SLEEP 해제
        time.sleep(0.1)
        self.bus.write_byte_data(addr, 0x1A, 0x03)         # 3) DLPF 약 44 Hz
        self.bus.write_byte_data(addr, 0x19, 0x13)         #    샘플레이트 1k/(1+19) = 50 Hz
        reg, self.gyr_lsb = self.GYRO_FS[gyro_dps]
        self.bus.write_byte_data(addr, 0x1B, reg)          #    자이로 풀스케일 (기본 ±250 dps)
        self.bus.write_byte_data(addr, 0x1C, 0x00)         #    가속도 ±2 g
        if not os.path.exists(CAL_FILE):
            json.dump(DEFAULT_CAL, open(CAL_FILE, "w"), indent=2)
        cal = json.load(open(CAL_FILE))
        self.off, self.sc = cal["acc_offset"], cal["acc_scale"]
        self.bias = [0.0, 0.0, 0.0]

    def read(self):
        """보정된 [ax ay az(g), gx gy gz(dps)] — 14바이트 버스트 리드"""
        d = self.bus.read_i2c_block_data(self.addr, 0x3B, 14)
        a = [(s16(d[i], d[i + 1]) / ACC_LSB - self.off[k]) / self.sc[k] for k, i in enumerate((0, 2, 4))]
        g = [s16(d[i], d[i + 1]) / self.gyr_lsb - self.bias[k] for k, i in enumerate((8, 10, 12))]
        return a + g

    def calibrate_gyro(self, seconds=2.0):
        """정지 상태 평균 = 자이로 바이어스"""
        self.bias = [0.0, 0.0, 0.0]
        n = int(seconds * FS)
        s = [0.0, 0.0, 0.0]
        t_next = time.monotonic()
        for _ in range(n):
            r = self.read()
            for k in range(3):
                s[k] += r[3 + k]
            t_next += DT
            time.sleep(max(0, t_next - time.monotonic()))
        self.bias = [v / n for v in s]
        return self.bias


class ComplementaryFilter:
    """angle = α·(angle + gyro·dt) + (1−α)·acc_angle,   α = τ/(τ+dt)"""

    def __init__(self, tau=0.5, dt=DT):
        self.alpha = tau / (tau + dt)
        self.dt = dt
        self.roll = self.pitch = None

    def update(self, s):
        ax, ay, az, gx, gy, _ = s
        r_acc = math.degrees(math.atan2(ay, az))
        p_acc = math.degrees(math.atan2(-ax, math.hypot(ay, az)))
        if self.roll is None:
            self.roll, self.pitch = r_acc, p_acc
        a = self.alpha
        self.roll = a * (self.roll + gx * self.dt) + (1 - a) * r_acc
        self.pitch = a * (self.pitch + gy * self.dt) + (1 - a) * p_acc
        return self.roll, self.pitch
