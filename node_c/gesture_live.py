#!/usr/bin/env python3
"""
node_c/gesture_live.py — 실시간 제스처 인식 (IMU-5)
  ※ 출발 코드: 25_gesture_live.py (--th, 다수결)
  단독 실행:
    python gesture_live.py                 # 인식 결과 화면 출력
    python gesture_live.py --idle-test 300 # idle 5분 오트리거 시험 (가만히 들고 있기)
    python gesture_live.py --model knn     # k-NN 으로 비교

판정 순서 (0.1초마다, 최근 1.5초 윈도우)
  1) 움직임 게이트: 최근 윈도우 자이로 크기 최대 < GATE_DPS 이면 분류 생략(= idle)
  2) 분류: 특징 → 표준화 → MLP(또는 k-NN) 확률
  3) 확률 임계값: 최대 확률 < TH 이면 idle 취급
  4) 다수결: 최근 VOTE_N 번 판정 중 같은 제스처가 VOTE_K 번 이상
  5) cooldown: 확정 후 COOLDOWN 초 동안 새 확정 금지, 판정 기록 초기화
  6) 재무장: 확정 후에는 최근 0.5 초 동안 움직임이 게이트 아래로 내려가야(동작 끝) 다시 인식
     → 1초 넘게 이어지는 동작이 cooldown 뒤에 한 번 더 잡히는 중복 인식 방지
"""
import argparse
import csv
import os
import time
from collections import Counter, deque

import numpy as np

from gesture_train import KNN, LABELS, MLP, features

HERE = os.path.dirname(os.path.abspath(__file__))
WIN, STEP = 75, 5            # 1.5 s 윈도우, 0.1 s 마다 판정
GATE_DPS = 40.0
TH = 0.85
VOTE_N, VOTE_K = 5, 3
COOLDOWN = 1.5


class Recognizer:
    def __init__(self, model_path=os.path.join(HERE, "models", "gesture_model.npz"), kind="mlp",
                 th=TH, gate=GATE_DPS, vote_n=VOTE_N, vote_k=VOTE_K, cooldown=COOLDOWN):
        d = np.load(model_path)
        self.mu, self.sd = d["mu"], d["sd"]
        if kind == "knn":
            self.model = KNN(int(d["k"])).fit(d["Xtr"], d["ytr"])
        else:
            m = MLP(d["W1"].shape[0], d["W1"].shape[1], d["W2"].shape[1])
            m.W1, m.b1, m.W2, m.b2 = d["W1"], d["b1"], d["W2"], d["b2"]
            self.model = m
        self.th, self.gate, self.cooldown = th, gate, cooldown
        self.vote_k = vote_k
        self.buf = deque(maxlen=WIN)
        self.votes = deque(maxlen=vote_n)
        self.n = 0
        self.block_until = 0.0
        self.armed = True
        self.last_infer_ms = 0.0

    def push(self, sample, now=None):
        """샘플 1개 추가. 제스처가 확정되면 (label, prob) 반환, 아니면 None"""
        now = time.monotonic() if now is None else now
        self.buf.append(sample)
        self.n += 1
        if len(self.buf) < WIN or self.n % STEP or now < self.block_until:
            return None
        w = np.asarray(self.buf, np.float32)
        if not self.armed:                                               # 6) 재무장 대기
            if np.linalg.norm(w[-25:, 3:], axis=1).max() < self.gate:
                self.armed = True
                self.buf.clear()          # 끝난 동작이 남은 윈도우를 버리고 새 1.5 초부터 판정
            return None
        if np.linalg.norm(w[:, 3:], axis=1).max() < self.gate:          # 1) 움직임 게이트
            self.votes.append(("idle", 1.0))
            return None
        t0 = time.perf_counter()
        p = self.model.predict_proba((features(w) - self.mu) / self.sd)  # 2) 분류
        self.last_infer_ms = (time.perf_counter() - t0) * 1000
        i = int(np.argmax(p))
        label, prob = LABELS[i], float(p[i])
        if prob < self.th:                                               # 3) 확률 임계값
            label = "idle"
        self.votes.append((label, prob))
        c = Counter(l for l, _ in self.votes if l != "idle")             # 4) 다수결
        if c:
            best, k = c.most_common(1)[0]
            if k >= self.vote_k:
                pr = np.mean([pp for l, pp in self.votes if l == best])
                self.votes.clear()
                self.armed = False
                self.block_until = now + self.cooldown                   # 5) cooldown
                return best, float(pr)
        return None


def main():
    from imu import DT, IMU
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mlp", choices=["mlp", "knn"])
    ap.add_argument("--idle-test", type=float, default=0, help="idle 오트리거 시험 시간(초)")
    ap.add_argument("--th", type=float, default=TH)
    args = ap.parse_args()

    imu = IMU()
    print(f"{imu.chip}, 자이로 바이어스 교정 2초... 움직이지 마세요")
    imu.calibrate_gyro()
    rec = Recognizer(kind=args.model, th=args.th)
    os.makedirs(os.path.join(HERE, "logs"), exist_ok=True)
    tag = "idle_test" if args.idle_test else "live"
    path = os.path.join(HERE, "logs", f"gesture_{tag}_{args.model}_{time.strftime('%Y%m%d_%H%M%S')}.csv")
    f = open(path, "w", newline="")
    w = csv.writer(f)
    w.writerow(["t_s", "gesture", "prob", "infer_ms"])
    print("시작" + (f" — idle 시험 {args.idle_test:.0f}초: 리모컨을 든 채 자연스럽게 있기" if args.idle_test else
                  " (Ctrl+C 종료)"))
    t0 = time.monotonic()
    t_next = t0
    n_trig = 0
    try:
        while True:
            now = time.monotonic()
            if args.idle_test and now - t0 >= args.idle_test:
                break
            r = rec.push(imu.read(), now)
            if r:
                n_trig += 1
                w.writerow([f"{now - t0:.2f}", r[0], f"{r[1]:.3f}", f"{rec.last_infer_ms:.3f}"])
                f.flush()
                print(f"[{now - t0:7.1f}s] ★ {r[0]:6s} p={r[1]:.2f}  ({rec.last_infer_ms:.2f} ms)")
            t_next += DT
            time.sleep(max(0, t_next - time.monotonic()))
    except KeyboardInterrupt:
        pass
    f.close()
    if args.idle_test:
        print(f"\nidle {args.idle_test:.0f}초 동안 오트리거 {n_trig}회 (목표 ≤ 1회) → "
              f"{'달성' if n_trig <= 1 else '미달'}")
    print(f"로그: {path}")


if __name__ == "__main__":
    main()
