"""
35_integrated_node.py — [3차시 통합 과제 예시] 동작 인식(MLP) + 영상 인식(CNN) 엣지 AI 노드
==========================================================================================
  · MPU-6050 을 50Hz 로 읽으며 2차시에서 학습한 MLP 로 동작을 인식한다.
  · 'shake' 가 인식되면 카메라로 촬영 → CNN 으로 인식 → 결과를 CSV 에 기록
  · 'circle' 이 인식되면 지금까지의 기록을 요약 출력
  · 'tap' 이 인식되면 인식 대상(숫자 ↔ 사물)을 전환
  $ python3 35_integrated_node.py                 # 숫자 인식부터 시작
  $ python3 35_integrated_node.py --task objects  # MobileNet 사물 인식부터 시작
하드웨어 없이 : AILAB_SIM=1 python3 35_integrated_node.py
"""
import argparse
import csv
import os
import time

import serial

from camera import Camera
from litert_helper import LiteModel
from protocol import EMPTY, UNKNOWN, Parser, Type, encode

import importlib
digits_mod = importlib.import_module("34_digits_cnn_live")


class Recognizer:
    def __init__(self):
        self.digit = LiteModel("models/digits_cnn_int8.tflite")

    def run(self, frame):
        x8, _, _ = digits_mod.preprocess(frame)
        p = self.digit.run(x8[..., None])
        return int(p.argmax()), float(p.max())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--th", type=float, default=0.85)
    ap.add_argument("--log", default="data/node_log.csv")
    a = ap.parse_args()

    rec = Recognizer()
    cam = Camera()
    ser = serial.Serial("/dev/ttyAMA0", 115200, timeout=0)   # Pi 5 는 serial0 이 아니다
    ser.reset_input_buffer()
    parser = Parser()
    seq = 0
    t0 = t_hb = time.monotonic()
    pending = None
    TIMEOUT = 3.0
    link_ok = False
    last_rx = time.monotonic()
    new = not os.path.exists(a.log)
    os.makedirs(os.path.dirname(a.log), exist_ok=True)
    logf = open(a.log, "a", newline="")
    log = csv.writer(logf)
    if new:
        log.writerow(["time", "req_seq", "seq", "class", "prob", "infer_ms", "light"])
    print(f"τ {a.th} | Ctrl+C 종료")

    def send(kind, *data):
        nonlocal seq
        seq = (seq + 1) % 256
        pkt = encode(kind, seq, *data)
        ser.write(pkt)
        return pkt, seq

    try:
        while True:
            now = time.monotonic()
            n = ser.in_waiting
            frames, errors = parser.feed(ser.read(n)) if n else ([], [])
            for s, why in errors:
                if why == "checksum":
                    send(Type.NACK, s)
            for f in frames:
                if f.kind == Type.ACK and pending and f.data[0] == pending[1]:
                    pending = None
                elif f.kind == Type.NACK and pending and f.data[0] == pending[1]:
                    pending[2] = 0
                elif f.kind == Type.HEARTBEAT:
                    last_rx = time.monotonic()
                    if not link_ok:
                        link_ok = True
                        print("[복구] 링크 연결됨")
                elif f.kind == Type.REQ_CLASSIFY:
                    _, light = f.data
                    frame = cam.read()
                    ts = time.perf_counter()
                    k, pr = rec.run(frame)
                    ms = (time.perf_counter() - ts) * 1e3
                    cls = UNKNOWN if pr < a.th else (EMPTY if k == 3 else k)
                    s = f.seq
                    pkt = encode(Type.RESULT, s, cls, round(pr * 100), min(round(ms), 65535))
                    ser.write(pkt)
                    pending = [pkt, s, time.monotonic(), 0]
                    stamp = time.strftime("%H:%M:%S")
                    log.writerow([stamp, f.seq, s, cls, f"{pr:.3f}", f"{ms:.1f}", light])
                    logf.flush()
                    print(f"[{stamp}] 분류 요청 → {cls} ({pr:.2f}, {ms:.1f} ms)")
            if pending and now - pending[2] >= 0.3:
                if pending[3] < 2:
                    ser.write(pending[0])
                    pending[2], pending[3] = now, pending[3] + 1
                else:
                    print(f"RESULT SEQ {pending[1]} : ACK 없음")
                    pending = None
            if now - t_hb >= 1.0:
                send(Type.HEARTBEAT, int(now - t0) & 0xFFFF)
                t_hb = now
            if link_ok and time.monotonic() - last_rx > TIMEOUT:
                link_ok = False
                print("[경고] 3초 동안 하트비트 없음 → 링크 끊김")
            time.sleep(0.005)                             # CPU 양보 (없으면 사용률 100 %)
    except KeyboardInterrupt:
        pass
    finally:
        logf.close()
        cam.close()
        ser.close()
    print(f"로그 → {a.log}")


if __name__ == "__main__":
    main()