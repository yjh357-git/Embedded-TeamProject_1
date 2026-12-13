#!/usr/bin/env python3
"""
tools/fake_b.py — Node B 흉내 (12/11 전 Node C 단독 시험용)
  C 보드 한 대로 시험: config.txt 에 dtoverlay=uart2-pi5 추가 후 재부팅,
  점퍼 GPIO14(물리 8) → GPIO5(물리 29), GPIO4(물리 7) → GPIO15(물리 10)
  터미널 1: python tools/fake_b.py --port /dev/ttyAMA2
  터미널 2: python node_c/node_c.py --port /dev/ttyAMA0

하는 일
  - HEARTBEAT 1초, STATUS 1초 송신 / 받은 ACK 필요 메시지에 ACK (Link 가 처리)
  - --event-every N : N초마다 가짜 분류 EVENT 송신 (운영 통계·tap 정정 시험)
  - --corrupt p     : B가 보내는 프레임(ACK 포함)을 확률 p로 손상 → C의 재전송 시험
  - --silent-at T --silent-for D : T초 뒤 D초 동안 침묵 → C의 L2 DOWN 감지 시험
  - 받은 패킷 값 검사: 범위를 벗어난 값이 '처리'되면 오동작으로 집계 (손상 검출 실패 = 오동작)
"""
import argparse
import json
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import protocol as P  # noqa: E402
from link import FaultInjector, Link, SerialTransport  # noqa: E402


class FakeB:
    def __init__(self, transport, corrupt=0.0, quiet=False):
        self.rx = {"GESTURE": 0, "CAL_SET": 0, "CAL_COEF": 0}
        self.malfunction = 0
        self.gestures = []
        self.cal_set = []
        self.coef = None
        self.quiet = quiet
        self.ev_seq = 0
        self.state = P.State.CALIB
        self.pulse = 1500
        inj = FaultInjector(corrupt, modes=("bitflip",)) if corrupt > 0 else None
        self.link = Link(transport, "fakeB", self.on_packet, self.on_link, injector=inj,
                         log=(lambda *a: None) if quiet else print)

    def say(self, *a):
        if not self.quiet:
            print("[fakeB]", *a)

    def on_link(self, up):
        self.say("L2", "UP" if up else "DOWN")

    def on_packet(self, f):
        if f.kind == P.Type.GESTURE:
            gid, prob = f.data
            self.rx["GESTURE"] += 1
            if gid not in set(int(g) for g in P.Gesture) or prob > 100:
                self.malfunction += 1               # 손상 프레임이 검출되지 않고 처리됨
                self.say("!! 비정상 GESTURE 처리", f.data)
            else:
                self.gestures.append((f.seq, gid, prob))
                self.say(f"GESTURE {P.Gesture(gid).name} p={prob} seq={f.seq}")
        elif f.kind == P.Type.CAL_SET:
            pulse = f.data[0]
            self.rx["CAL_SET"] += 1
            if not 1000 <= pulse <= 2000:
                self.malfunction += 1
                self.say("!! 범위 밖 CAL_SET", pulse)
            else:
                self.cal_set.append(pulse)
                self.pulse = pulse
                self.say(f"CAL_SET {pulse} us")
        elif f.kind == P.Type.CAL_COEF:
            self.rx["CAL_COEF"] += 1
            self.coef = (f.data[0] / 1000, f.data[1] / 1000)
            self.state = P.State.IDLE
            self.say(f"CAL_COEF slope={self.coef[0]} intercept={self.coef[1]} 저장 → IDLE")

    def send_status(self):
        self.link.send(P.Type.STATUS, int(self.state), 0, 2048)

    def send_event(self):
        cls = random.choice([0, 1, 2, 0, 1, 2, P.UNKNOWN, P.EMPTY])
        self.ev_seq = (self.ev_seq + 1) & 0xFF
        self.link.send(P.Type.EVENT, self.ev_seq, cls, random.randint(60, 99), random.randint(300, 900))

    def summary(self):
        return dict(rx=self.rx, malfunction=self.malfunction, link=self.link.stats,
                    coef=self.coef)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="/dev/ttyAMA2")
    ap.add_argument("--event-every", type=float, default=0)
    ap.add_argument("--corrupt", type=float, default=0.0)
    ap.add_argument("--silent-at", type=float, default=0)
    ap.add_argument("--silent-for", type=float, default=5)
    args = ap.parse_args()
    b = FakeB(SerialTransport(args.port), args.corrupt)
    t0 = time.monotonic()
    next_s = next_e = t0
    silenced = False
    print("[fakeB] 시작 (Ctrl+C 종료 시 요약 저장)")
    try:
        while True:
            now = time.monotonic()
            if args.silent_at and not silenced and now - t0 >= args.silent_at:
                silenced = True
                b.link.silence(args.silent_for)
                print(f"[fakeB] {args.silent_for}초 침묵 (L2 단선 모의)")
            if now >= next_s:
                next_s += 1.0
                b.send_status()
            if args.event_every and now >= next_e:
                next_e = now + args.event_every
                b.send_event()
            time.sleep(0.02)
    except KeyboardInterrupt:
        pass
    s = b.summary()
    os.makedirs("logs", exist_ok=True)
    path = f"logs/fake_b_summary_{time.strftime('%Y%m%d_%H%M%S')}.json"
    json.dump(s, open(path, "w"), indent=2, ensure_ascii=False)
    print("\n[fakeB] 요약:", json.dumps(s, ensure_ascii=False))
    print(f"[fakeB] 저장: {path}")


if __name__ == "__main__":
    main()
