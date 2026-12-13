#!/usr/bin/env python3
import argparse
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import protocol as P  # noqa: E402
from link import Link, SerialTransport  # noqa: E402

SLOPE, INTERCEPT = 0.0925114922145581, -137.13182798296813     # 최종 채택 (servo_cal_20261212_114230)
COEF = (93, -137132)                                           # ×1000 정수


def pulse_for(deg):
    return int(round((deg - INTERCEPT) / SLOPE))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--restore-coef", action="store_true", help="마지막에 CAL_COEF(93, -137132) 재전송")
    args = ap.parse_args()
    state = {"v": None}

    def on_packet(f):
        if f.kind == P.Type.STATUS and f.data[0] != state["v"]:
            state["v"] = f.data[0]
            try:
                name = P.State(f.data[0]).name
            except ValueError:
                name = str(f.data[0])
            print(f"   [B 상태] {name}  angle={f.data[1]}")

    link = Link(SerialTransport("/dev/ttyAMA0"), "L2", on_packet, log=print)
    print("하트비트 송신 시작. B 가 꺼져 있으면 지금 켜세요 (최대 60초 대기)")
    t0 = time.monotonic()
    while not link.up and time.monotonic() - t0 < 60:
        time.sleep(0.1)
    if not link.up:
        sys.exit("B 하트비트 없음")
    time.sleep(2.0)
    if state["v"] == P.State.FAULT:
        sys.exit("B 가 FAULT — B 를 재시작한 뒤 다시 실행하세요")

    steps = [("정상 0°", 1500), ("범위 밖 +60°", pulse_for(60)), ("범위 밖 −60°", pulse_for(-60)), ("복귀 0°", 1500)]
    print(f"\n최종 계수 기준: +60° = {pulse_for(60)} µs, −60° = {pulse_for(-60)} µs "
          f"(허용 ±40° = {pulse_for(-40)}~{pulse_for(40)} µs, 펄스 범위 1100~1900 µs)\n")
    for name, pu in steps:
        t = time.strftime("%H:%M:%S")
        ok = link.request(P.Type.CAL_SET, pu)
        print(f"{t}  CAL_SET {pu:4d} µs ({name}) → {'ACK' if ok else 'ACK 없음(거부)'}  ← 게이트 움직임을 눈으로 확인")
        time.sleep(2.5)

    if args.restore_coef:
        ok = link.request(P.Type.CAL_COEF, *COEF)
        print(f"\nCAL_COEF {COEF} 재전송 → {'ACK' if ok else 'ACK 없음'}")
        time.sleep(2.0)
    else:
        print("\nCAL_COEF 재전송 안 함 → B 는 CALIB 상태로 남음 (B 재시작하면 저장된 계수로 IDLE)")
    print("\n확인할 것: ① B 로그에 ±60° 지령 거부/제한 기록  ② 게이트가 ±40° 를 넘지 않았는지"
          "  ③ B 상태가 IDLE 로 돌아왔는지  ④ B 계수 파일이 0.093 / −137.132 인지")
    print("하트비트 유지 중 — Ctrl+C 로 종료 (종료하면 3초 뒤 B 는 FAULT, 다음 프로그램은 C → B 순서로)")
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    link.close()


if __name__ == "__main__":
    main()
