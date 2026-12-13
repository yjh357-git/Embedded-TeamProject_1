#!/usr/bin/env python3
"""
node_c/servo_cal.py — IMU 기반 서보 보정 (ACT-4, IMU-6)
  출발 코드: 11_linreg_gd.py (Day 08) + mpu6050.cpp / sensors.py (Day 07-1)
  공용 코드: common/protocol.py (팀 파일), common/link.py (ACK·재전송·HEARTBEAT), node_c/imu.py

  실행 순서 (중요): 이 프로그램을 먼저 켠다 → 그다음 Node B 를 켠다
                    (B는 부팅 3초 안에 C 하트비트가 없으면 FAULT 로 간다)
    python servo_cal.py --axis yaw --sign -1   # 우리 팀: 게이트가 수평으로 회전
    python servo_cal.py --axis pitch           # 게이트가 수직면에서 회전하는 경우
    python servo_cal.py --dry-run              # 하드웨어 없이 계산 흐름만 시험

  yaw 모드: 수평 회전은 중력 방향이 안 바뀌어 가속도(상보필터)로 잴 수 없다.
            → 자이로 z 적분. 1500 µs 위치 = 0°, 측정 시작·끝 1500 µs 값 차이로 드리프트 선형 보정.
            자이로 풀스케일 ±2000 dps (±250 dps 는 서보 회전 속도에서 포화됨 — 12/11 시험에서 확인)
절차
  1) CAL_SET 1100~1900 µs 9점 × 3회 (2회차는 내림차순 → 백래시 확인)
  2) 각 점 1.0 s 정착 후 1.0 s 각도 평균
  3) angle = slope·pulse + intercept : 경사하강법(학습률 실험) vs np.polyfit
  4) CAL_COEF(×1000) 송신 → B 가 저장하고 IDLE 로 전이
  5) 검증 5점(−30~+30°) 보정 전/후 RMSE (목표 ≤ 3°)
"""
import argparse
import csv
import json
import os
import random
import sys
import threading
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import protocol as P  # noqa: E402
from link import Link, SerialTransport  # noqa: E402

PULSES = [1100 + 100 * i for i in range(9)]
VERIFY_DEG = [-30, -15, 0, 15, 30]
NOMINAL_US_PER_DEG = 10.0            # 보정 전 가정: 1500 µs = 0°, 10 µs/도
LRS = [0.01, 0.05, 0.1, 0.5, 1.05]   # 1.05 = 발산 사례
EPOCHS = 300


class RealAngle:
    """IMU 50 Hz : roll/pitch = 상보필터 (α = τ/(τ+dt)), yaw = 자이로 z 적분"""

    def __init__(self, axis, sign, tau):
        from imu import DT, IMU, ComplementaryFilter
        self.imu = IMU(gyro_dps=2000)
        self.filt = ComplementaryFilter(tau, DT)
        self.axis, self.sign, self.dt = axis, sign, DT
        print(f"IMU {self.imu.chip}, 자이로 ±2000 dps, α = {self.filt.alpha:.4f}")
        print("자이로 바이어스 교정 2초 — 게이트를 건드리지 마세요")
        b = self.imu.calibrate_gyro()
        print(f"bias gx={b[0]:+.2f} gy={b[1]:+.2f} gz={b[2]:+.2f} dps")
        self.yaw = 0.0
        self.value = 0.0
        self.rate = 0.0
        self.win_t = self.win_rate = 0.0
        threading.Thread(target=self._loop, daemon=True).start()
        time.sleep(1.0)

    def _loop(self):
        t_next = time.monotonic()
        while True:
            s = self.imu.read()
            roll, pitch = self.filt.update(s)
            self.yaw += s[5] * self.dt
            v = {"roll": roll, "pitch": pitch, "yaw": self.yaw}[self.axis]
            self.value = self.sign * v
            self.rate = self.sign * s[5]                  # yaw 각속도 (정지 중이면 잔류 바이어스)
            t_next += self.dt
            time.sleep(max(0, t_next - time.monotonic()))

    def set_pulse(self, pulse):
        pass

    def mean(self, seconds=1.0):
        vals, rates = [], []
        t_start = time.monotonic()
        while time.monotonic() < t_start + seconds:
            vals.append(self.value)
            rates.append(self.rate)
            time.sleep(self.dt)
        self.win_t = (t_start + time.monotonic()) / 2
        self.win_rate = float(np.mean(rates))
        return float(np.mean(vals)), float(np.std(vals))


class SimAngle:
    """--dry-run: 기울기 0.092°/µs, 백래시 ±0.6°, 노이즈 0.3°,
       자이로 잔류 바이어스 0.3→0.9 °/s 로 변함 (12/12 실측 0.6 °/s 수준, 비선형)"""

    def __init__(self, settle=1.0):
        self.pulse, self.prev = 1500, 1500
        self.t, self.drift_angle, self.settle = 0.0, 0.0, settle
        self.win_t = self.win_rate = 0.0

    def bias(self):
        return 0.3 + 0.6 * min(1.0, self.t / 90.0)

    def set_pulse(self, pulse):
        self.prev, self.pulse = self.pulse, pulse

    def mean(self, seconds=1.0):
        dt = self.settle + 0.1 + seconds
        self.drift_angle += self.bias() * dt
        self.t += dt
        back = 0.6 if self.pulse >= self.prev else -0.6
        true = 0.092 * (self.pulse - 1500) - back
        self.win_t, self.win_rate = self.t - seconds / 2, self.bias() + random.gauss(0, 0.01)
        return true + self.drift_angle - self.bias() * seconds / 2 + random.gauss(0, 0.3), 0.3


def gd_fit(x, y, lr, epochs=EPOCHS):
    """경사하강법: y ≈ w·xn + c  (xn = (x−1500)/400 정규화 → 학습률 비교가 의미 있게)"""
    xn = (x - 1500.0) / 400.0
    w = c = 0.0
    hist = []
    for _ in range(epochs):
        e = w * xn + c - y
        mse = float(np.mean(e ** 2))
        if not np.isfinite(mse) or mse > 1e12:
            hist += [float("inf")] * (epochs - len(hist))
            break
        hist.append(mse)
        w -= lr * 2 * np.mean(e * xn)
        c -= lr * 2 * np.mean(e)
    return w / 400.0, c - w * 1500.0 / 400.0, hist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="/dev/ttyAMA0")
    ap.add_argument("--axis", default="yaw", choices=["roll", "pitch", "yaw"])
    ap.add_argument("--sign", type=float, default=1.0, help="펄스가 커질 때 각도가 줄면 -1")
    ap.add_argument("--tau", type=float, default=0.5)
    ap.add_argument("--settle", type=float, default=1.0)
    ap.add_argument("--wait", type=float, default=60, help="B 하트비트 대기 시간(초)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--then-node-c", action="store_true",
                    help="보정 후 Ctrl+C 하면 곧바로 node_c.py 실행 (하트비트 공백 최소화 → B FAULT 방지)")
    args = ap.parse_args()

    b_state = {"v": None}
    link = None
    if args.dry_run:
        src = SimAngle(args.settle)
        print("[dry-run] 가짜 각도로 계산 흐름만 시험합니다")
    else:
        def on_packet(f):
            if f.kind == P.Type.STATUS and f.data[0] != b_state["v"]:
                b_state["v"] = f.data[0]
                try:
                    name = P.State(f.data[0]).name
                except ValueError:
                    name = str(f.data[0])
                print(f"[B 상태] {name}")

        def on_link(up):
            print("[L2] B 링크 연결됨" if up else "[L2] 경고: B 하트비트 3회 누락 → 링크 끊김")

        link = Link(SerialTransport(args.port), "L2", on_packet, on_link, log=print)
        print(f"하트비트 송신 시작. 지금 Node B 를 켜세요 (최대 {args.wait:.0f}초 대기)")
        t0 = time.monotonic()
        while not link.up and time.monotonic() - t0 < args.wait:
            time.sleep(0.1)
        if not link.up:
            sys.exit("B 하트비트 없음 — 결선(C8→B29, C10←B7, GND)과 B 실행 확인")
        time.sleep(1.5)                                   # B STATUS 수신 대기
        if b_state["v"] == P.State.FAULT:
            sys.exit("B 가 FAULT 상태 — B 를 끄고, 이 프로그램을 먼저 켠 뒤 B 를 다시 켜세요")
        src = RealAngle(args.axis, args.sign, args.tau)

    n_fail = [0]

    def command(pulse):
        if link and not link.up:
            print("\n!! B 하트비트가 끊겼습니다 → 보정 중단. B 터미널(에러·멈춤)을 확인하고 C → B 순서로 다시 실행하세요.")
            finish(1)
        if link and b_state["v"] == P.State.FAULT:
            print("\n!! B 가 FAULT 로 바뀌어 서보가 멈췄습니다 → 보정 중단. B 로그에서 FAULT 이유 확인 후 재시작하세요.")
            finish(1)
        pulse = int(min(1900, max(1100, pulse)))
        src.set_pulse(pulse)
        if link and not link.request(P.Type.CAL_SET, pulse):
            n_fail[0] += 1
            print(f"  ! CAL_SET {pulse} ACK 없음 (B 상태 확인)")
        time.sleep(args.settle)
        return src.mean(1.0)

    zupt = {"m": None, "t": None, "r": None, "acc": 0.0, "raw0": None}

    def measure(pulse):
        """각도 측정. yaw: 앞 측정과의 각도 차 − (두 정지 구간 자이로 평균)×(시간 간격) 을 누적.
        서보가 멈춘 1초 동안 자이로 z 평균 = 그 순간의 잔류 바이어스 → 드리프트가 비선형이어도 따라감"""
        m, sd = command(pulse)
        if args.axis != "yaw":
            return m, sd
        t, r = src.win_t, src.win_rate
        if zupt["m"] is None:
            zupt["raw0"] = m
        else:
            zupt["acc"] += (m - zupt["m"]) - 0.5 * (r + zupt["r"]) * (t - zupt["t"])
        zupt.update(m=m, t=t, r=r)
        return zupt["acc"], sd

    def finish(code=0):
        if link:
            print("하트비트 유지 중 — Ctrl+C" + (" 하면 node_c.py 로 넘어갑니다" if args.then_node_c else " 로 종료"))
            try:
                while True:
                    time.sleep(1)
            except KeyboardInterrupt:
                pass
            link.close()
            if args.then_node_c and code == 0:
                print("\n→ node_c.py 로 전환 (1초 안에 하트비트 재개)")
                os.execv(sys.executable, [sys.executable, os.path.join(HERE, "node_c.py"), "--port", args.port])
        sys.exit(code)

    stamp = time.strftime("%Y%m%d_%H%M%S")
    os.makedirs(os.path.join(HERE, "logs"), exist_ok=True)

    # 기준점 (yaw 모드에서 1500 µs = 0°)
    measure(1500)
    raw_start = zupt["raw0"]

    # 1~2) 9점 × 3회
    pts, t_pts = [], []
    for rep in range(3):
        order = PULSES if rep != 1 else PULSES[::-1]
        for pu in order:
            m, s = measure(pu)
            t_pts.append(time.monotonic())
            pts.append([rep + 1, pu, m, s])
            extra = f"  bias {src.win_rate:+.2f}°/s" if args.axis == "yaw" else ""
            print(f"rep{rep + 1} {pu} µs → {m:+7.2f}° (σ {s:.2f}){extra}")
    if n_fail[0] >= 5:
        print("!! CAL_SET ACK 실패가 많습니다 — B 가 CALIB 상태가 아닙니다. 보정을 중단합니다.")
        finish(1)
    close_err, _ = measure(1500)                         # 처음과 같은 1500 µs → 0° 이어야 함

    x = np.array([p[1] for p in pts], float)
    y = np.array([p[2] for p in pts], float)
    drift = 0.0
    if args.axis == "yaw":
        drift = zupt["m"] - raw_start                     # 보정 안 했을 때 쌓인 각도
        print(f"yaw 원시 드리프트 {drift:+.2f}° → 정지 구간 보정 후 1500 µs 복귀 오차 {close_err:+.2f}°")

    # 백래시: 같은 펄스의 오름(1·3회) − 내림(2회) 평균 차
    up = {pu: np.mean([p[2] for p in pts if p[1] == pu and p[0] != 2]) for pu in PULSES}
    dn = {pu: np.mean([p[2] for p in pts if p[1] == pu and p[0] == 2]) for pu in PULSES}
    backlash = float(np.mean([up[pu] - dn[pu] for pu in PULSES[1:-1]]))
    print(f"백래시(오름−내림 평균) {backlash:+.2f}°")

    # 3) 회귀: 경사하강법 학습률 실험 vs polyfit
    gd = {}
    for lr in LRS:
        sl, ic, hist = gd_fit(x, y, lr)
        gd[lr] = dict(slope=sl, intercept=ic, final_mse=hist[-1], hist=hist)
        print(f"GD lr={lr:<5}: slope={sl:.5f} °/µs  intercept={ic:+.2f}°  MSE={hist[-1]:.4f}")
    ok_lrs = [k for k in LRS if np.isfinite(gd[k]["final_mse"])]
    best_lr = min(ok_lrs, key=lambda k: (round(gd[k]["final_mse"], 6), k))
    slope, intercept = gd[best_lr]["slope"], gd[best_lr]["intercept"]
    ps, pi = np.polyfit(x, y, 1)
    rmse_fit = float(np.sqrt(np.mean((slope * x + intercept - y) ** 2)))
    print(f"\n채택 lr={best_lr}: angle = {slope:.5f}·pulse {intercept:+.2f}")
    print(f"polyfit      : angle = {ps:.5f}·pulse {pi:+.2f}   (slope 차이 {abs(ps - slope):.2e})")
    print(f"적합 잔차 RMSE {rmse_fit:.2f}°")

    span = float(y.max() - y.min())
    if not (0.03 <= abs(slope) <= 0.3) or span < 20:
        print(f"\n!! 각도 범위 {span:.1f}°, 기울기 {slope:.5f} °/µs — 서보가 안 움직였거나 축이 맞지 않습니다.")
        print("!! CAL_COEF 를 보내지 않습니다 (서보 동작, --axis, IMU 고정 확인)")
        finish(1)
    if slope < 0:
        print("!! 기울기가 음수 — 펄스가 커질 때 각도가 줄어듭니다. --sign -1 로 다시 실행하세요.")
        finish(1)

    # 5) 검증 5점 (B 는 아직 CALIB → CAL_SET 으로 직접 펄스 지정)
    ver = []
    for deg in VERIFY_DEG:
        p_before = int(round(1500 + deg * NOMINAL_US_PER_DEG))
        p_after = int(min(1900, max(1100, round((deg - intercept) / slope))))
        a_before = measure(p_before)[0]
        a_after = measure(p_after)[0]
        ver.append((deg, p_before, round(a_before, 3), p_after, round(a_after, 3)))
        print(f"목표 {deg:+4d}° : 보정 전 {p_before} µs → {a_before:+6.2f}° | 보정 후 {p_after} µs → {a_after:+6.2f}°")
    final_close, _ = measure(1500)
    if args.axis == "yaw":
        print(f"검증 후 1500 µs 복귀 오차 {final_close:+.2f}°")
    rb = float(np.sqrt(np.mean([(v[2] - v[0]) ** 2 for v in ver])))
    ra = float(np.sqrt(np.mean([(v[4] - v[0]) ** 2 for v in ver])))
    print(f"\nRMSE 보정 전 {rb:.2f}° → 보정 후 {ra:.2f}°  (목표 ≤ 3°: {'달성' if ra <= 3 else '미달'})")

    # 4) CAL_COEF 송신 (×1000 정수) — 검증이 끝난 뒤 마지막에 보낸다.
    #    B 는 CAL_COEF 를 받으면 IDLE 로 가고, 그 뒤 CAL_SET 을 받으면 다시 CALIB 로 돌아가기 때문 (12/12 확인)
    if link:
        ok = link.request(P.Type.CAL_COEF, int(round(slope * 1000)), int(round(intercept * 1000)))
        print(f"CAL_COEF ({int(round(slope * 1000))}, {int(round(intercept * 1000))}) 전송 →",
              "ACK 받음" if ok else "ACK 없음")


    # 저장
    base = os.path.join(HERE, "logs", f"servo_cal_{stamp}")
    with open(base + "_points.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["rep", "pulse_us", "angle_mean_deg", "angle_std_deg"])
        w.writerows(pts)
    with open(base + "_gd_loss.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["epoch"] + [f"lr_{lr}" for lr in LRS])
        for i in range(EPOCHS):
            w.writerow([i + 1] + [f"{gd[lr]['hist'][i]:.5f}" for lr in LRS])
    with open(base + "_verify.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["target_deg", "pulse_before", "angle_before", "pulse_after", "angle_after"])
        w.writerows(ver)
    json.dump(dict(slope=slope, intercept=intercept, best_lr=best_lr,
                   gd={str(k): dict(slope=v["slope"], intercept=v["intercept"], final_mse=v["final_mse"])
                       for k, v in gd.items()},
                   polyfit=dict(slope=float(ps), intercept=float(pi)), fit_rmse=rmse_fit,
                   backlash_deg=backlash, yaw_raw_drift_deg=drift, close_err_deg=close_err, rmse_before=rb, rmse_after=ra,
                   axis=args.axis, sign=args.sign, dry_run=args.dry_run),
              open(base + "_result.json", "w"), indent=2)
    print(f"저장: {base}_points.csv / _gd_loss.csv / _verify.csv / _result.json")
    finish(0)


if __name__ == "__main__":
    main()
