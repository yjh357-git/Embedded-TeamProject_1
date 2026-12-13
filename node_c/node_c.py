#!/usr/bin/env python3
"""
node_c/node_c.py — Node C 메인 (Interface/HMI)
  python node_c.py                          # 실제 운전 (/dev/ttyAMA0 ↔ Node B UART2)
  python node_c.py --port /dev/ttyAMA0 --inject 0.1   # 결함 주입하며 운전
  python node_c.py --no-imu                 # IMU 없이 키보드로만 (시험용)

기능
  - IMU 50 Hz → 실시간 제스처 인식 → GESTURE 패킷 (ACK·재전송)
  - B의 HEARTBEAT 감시: 3회 누락 → L2 DOWN → 제스처 송신 중지 + 경고 (팀 합의 동작)
  - EVENT 수신 → 운영 통계 (클래스 분포·신뢰도·지연)
  - tap   = 직전 분류를 '오분류'로 표시 → logs/corrections_*.csv (SEQ로 A 로그와 병합)
  - circle = 누적 통계 출력
  - 키보드 백업: s/c/t = shake/circle/tap 송신, x = 5초 송신 중단(L2 단선 모의), q = 종료
"""
import argparse
import csv
import os
import sys
import threading
import time
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import protocol as P  # noqa: E402
from link import FaultInjector, Link, SerialTransport  # noqa: E402

CLASS_NAMES = {0: "class0", 1: "class1", 2: "class2", P.EMPTY: "EMPTY", P.UNKNOWN: "UNKNOWN"}


def state_name(v):
    try:
        return P.State(v).name
    except ValueError:
        return str(v)


class Logger:
    def __init__(self, name, header):
        os.makedirs(os.path.join(HERE, "logs"), exist_ok=True)
        self.path = os.path.join(HERE, "logs", f"{name}_{time.strftime('%Y%m%d_%H%M%S')}.csv")
        self.f = open(self.path, "w", newline="")
        self.w = csv.writer(self.f)
        self.w.writerow(["time", "t_ms"] + header)
        self.lock = threading.Lock()

    def write(self, *row):
        with self.lock:
            self.w.writerow([time.strftime("%H:%M:%S"), int(time.monotonic() * 1000)] + list(row))
            self.f.flush()


class Stats:
    """운영 통계 (EVENT 기반)"""

    def __init__(self):
        self.events = []          # (ref_seq, cls, conf, latency)
        self.corrected = set()

    def add(self, ev):
        self.events.append(ev)

    def text(self):
        if not self.events:
            return "누적 통계: 아직 분류 이벤트 없음"
        cls = Counter(CLASS_NAMES.get(e[1], str(e[1])) for e in self.events)
        conf = np.array([e[2] for e in self.events])
        lat = np.array([e[3] for e in self.events])
        return (f"누적 {len(self.events)}건 | 분포 {dict(cls)} | 신뢰도 평균 {conf.mean():.0f}% | "
                f"지연 중앙값 {np.median(lat):.0f} ms, p95 {np.percentile(lat, 95):.0f} ms | "
                f"오분류 표시 {len(self.corrected)}건")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="/dev/ttyAMA0")
    ap.add_argument("--model", default="mlp", choices=["mlp", "knn"])
    ap.add_argument("--inject", type=float, default=0.0, help="송신 프레임 손상 확률 (예: 0.1)")
    ap.add_argument("--no-imu", action="store_true")
    args = ap.parse_args()

    ev_log = Logger("node_c_events", ["event", "detail"])
    corr_log = Logger("corrections", ["ref_seq", "class_id", "conf", "latency_ms"])
    stats = Stats()
    st = dict(link_up=False, last_event=None, status=None)

    def log(ev, detail=""):
        ev_log.write(ev, detail)
        print(f"[C] {ev} {detail}")

    def on_packet(f):
        if f.kind == P.Type.EVENT:
            ref, cls, conf, lat = f.data
            st["last_event"] = (ref, cls, conf, lat)
            stats.add(st["last_event"])
            log("EVENT", f"ref_seq={ref} class={CLASS_NAMES.get(cls, cls)} conf={conf} latency={lat}ms")
        elif f.kind == P.Type.STATUS:
            state, angle, pot = f.data
            prev = st["status"][0] if st["status"] else None
            st["status"] = (state, angle, pot)
            if state != prev:
                log("B_STATE", f"{state_name(state)} angle={angle} pot={pot}"
                    + (" — servo_cal.py 로 보정 필요" if state == P.State.CALIB else ""))
        else:
            log("RX", f.kind.name)

    def on_link(up):
        st["link_up"] = up
        log("L2", "UP" if up else "DOWN — 제스처 송신 중지, B 하트비트 3회 누락")

    def on_fail(kind, seq):
        b = state_name(st["status"][0]) if st["status"] else "?"
        log("SEND_FAIL", f"{kind.name} seq={seq} (재전송 2회 후 ACK 없음, B 상태 {b})")

    inj = FaultInjector(args.inject) if args.inject > 0 else None
    link = Link(SerialTransport(args.port), "L2", on_packet, on_link, on_fail, inj, log=print)

    def send_gesture(name, prob, src):
        if not st["link_up"]:
            log("GESTURE_SKIP", f"{name} — L2 DOWN")
            return
        gid = int(P.Gesture[name.upper()])
        seq = link.send(P.Type.GESTURE, gid, max(0, min(100, int(round(prob * 100)))))
        log("GESTURE_TX", f"{name} p={prob:.2f} seq={seq} by {src}")
        if name == "tap":                                  # 직전 분류를 오분류로 표시
            e = st["last_event"]
            if e and e[0] not in stats.corrected:
                stats.corrected.add(e[0])
                corr_log.write(*e)
                log("CORRECTION", f"ref_seq={e[0]} 오분류 표시")
        elif name == "circle":
            print("[C] " + stats.text())

    # ---------------- IMU 스레드 ----------------
    if not args.no_imu:
        def imu_loop():
            try:
                from gesture_live import Recognizer
                from imu import DT, IMU
                imu = IMU()
                log("IMU", f"{imu.chip} 바이어스 교정 2초")
                imu.calibrate_gyro()
                rec = Recognizer(kind=args.model)
            except Exception as e:                          # IMU 고장이어도 링크·키보드는 유지
                log("IMU_FAIL", repr(e))
                return
            t_next = time.monotonic()
            while True:
                try:
                    r = rec.push(imu.read())
                    if r:
                        send_gesture(r[0], r[1], "IMU")
                except OSError as e:
                    log("IMU_I2C_ERR", repr(e))
                    time.sleep(0.5)
                t_next += DT
                time.sleep(max(0, t_next - time.monotonic()))
        threading.Thread(target=imu_loop, daemon=True).start()

    log("START", f"port={args.port} model={args.model} inject={args.inject}")
    print("키(입력 후 Enter): s/c/t = shake/circle/tap, f = 결함 주입 켜기/끄기, x = 5초 송신 중단, p = 통계, q = 종료")
    keymap = {"s": "shake", "c": "circle", "t": "tap"}
    try:
        while True:
            k = sys.stdin.readline().strip().lower()
            if k in keymap:
                send_gesture(keymap[k], 1.0, "key")
            elif k == "f":
                if link.inj is None:
                    link.inj = FaultInjector(0.1)
                    log("FAULT_INJECT", "ON — 송신 프레임 10% 손상 (비트 반전/바이트 삭제/헤더 손상)")
                else:
                    c = link.inj.count
                    link.inj = None
                    log("FAULT_INJECT", f"OFF — 손상 {c} | 재전송 {link.stats['retransmit']} "
                        f"NACK수신 {link.stats['nack_rx']} 실패 {link.stats['failed']}")
            elif k == "x":
                link.silence(5)
                log("FAULT", "5초 송신 중단 (L2 단선 모의)")
            elif k == "p":
                b = state_name(st["status"][0]) if st["status"] else "?"
                print("[C] " + stats.text(), f"| B 상태 {b} | link", link.stats)
            elif k == "q":
                break
    except KeyboardInterrupt:
        pass
    log("STOP", f"link={link.stats}")
    link.close()


if __name__ == "__main__":
    main()
