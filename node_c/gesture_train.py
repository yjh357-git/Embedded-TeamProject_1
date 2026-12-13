#!/usr/bin/env python3
"""
gesture_train.py — 제스처 학습: k-NN 기준선 vs MLP (IMU-4)
  ※ 수업 13_knn_posture.py / 24_gesture_train.py / mlp.py 와 대조해 부록 A에 기록
  python3 gesture_train.py                    # 기본: 층화 무작위 분할 70/30
  python3 gesture_train.py --exclude idle_004,idle_017   # 특정 샘플 빼고 재학습(튜닝 전후 비교)

출력
  models/gesture_model.npz      실시간 인식용 (표준화 μ·σ, MLP 가중치, k-NN 학습 데이터)
  models/gesture_report.json    정확도·혼동행렬·추론시간·가장 헷갈린 쌍 → 보고서 6.3절 표
  models/mlp_loss.csv           MLP 학습 손실 곡선
"""
import argparse
import csv
import glob
import json
import os
import time

import numpy as np

LABELS = ["idle", "shake", "circle", "tap"]


# ---------------- 특징 추출 (윈도우 75×6 → 30차원) ----------------
def features(w):
    """w: (N,6) [ax ay az gx gy gz]
    - 축별 평균·표준편차·최소·최대 (6축 × 4 = 24)
    - 자이로 축별 영점 교차 횟수 (3) : shake 처럼 왕복하는 동작을 구분
    - |가속도| 표준편차, |자이로| 평균, |자이로| 최대 (3) : 동작 세기
    """
    w = np.asarray(w, np.float32)
    f = [w.mean(0), w.std(0), w.min(0), w.max(0)]
    g = w[:, 3:]
    zc = (np.diff(np.sign(g - g.mean(0)), axis=0) != 0).sum(0).astype(np.float32)
    amag = np.linalg.norm(w[:, :3], axis=1)
    gmag = np.linalg.norm(g, axis=1)
    return np.concatenate(f + [zc, [amag.std(), gmag.mean(), gmag.max()]])


# ---------------- k-NN ----------------
class KNN:
    def __init__(self, k=5):
        self.k = k

    def fit(self, X, y):
        self.X, self.y = X, y
        return self

    def predict_proba(self, x):
        d = np.linalg.norm(self.X - x, axis=1)          # 유클리드 거리
        nn = np.argsort(d)[:self.k]
        p = np.bincount(self.y[nn], minlength=len(LABELS)).astype(np.float32)
        return p / p.sum()


# ---------------- MLP (NumPy 순전파·역전파 직접 구현) ----------------
class MLP:
    """입력 30 → 은닉 32 (ReLU) → 출력 4 (Softmax), 손실 = 교차엔트로피"""

    def __init__(self, n_in, n_hid=32, n_out=4, seed=0):
        r = np.random.default_rng(seed)
        self.W1 = (r.standard_normal((n_in, n_hid)) * np.sqrt(2 / n_in)).astype(np.float32)  # He 초기화
        self.b1 = np.zeros(n_hid, np.float32)
        self.W2 = (r.standard_normal((n_hid, n_out)) * np.sqrt(2 / n_hid)).astype(np.float32)
        self.b2 = np.zeros(n_out, np.float32)

    def forward(self, X):
        z1 = X @ self.W1 + self.b1
        h = np.maximum(0, z1)                          # ReLU
        z2 = h @ self.W2 + self.b2
        z2 = z2 - z2.max(axis=1, keepdims=True)        # 오버플로 방지
        e = np.exp(z2)
        return h, e / e.sum(axis=1, keepdims=True)     # Softmax

    def fit(self, X, y, epochs=300, lr=0.05, momentum=0.9, batch=16, l2=1e-4, seed=0):
        r = np.random.default_rng(seed)
        Y = np.eye(self.W2.shape[1], dtype=np.float32)[y]     # 원-핫
        params = [self.W1, self.b1, self.W2, self.b2]
        vel = [np.zeros_like(p) for p in params]
        losses = []
        for ep in range(epochs):
            idx = r.permutation(len(X))
            for s in range(0, len(X), batch):
                b = idx[s:s + batch]
                xb, yb = X[b], Y[b]
                h, p = self.forward(xb)
                # ---- 역전파 ----
                dz2 = (p - yb) / len(b)                 # Softmax + 교차엔트로피 미분
                gW2 = h.T @ dz2 + l2 * self.W2
                gb2 = dz2.sum(0)
                dh = dz2 @ self.W2.T
                dz1 = dh * (h > 0)                      # ReLU 미분
                gW1 = xb.T @ dz1 + l2 * self.W1
                gb1 = dz1.sum(0)
                for i, g in enumerate((gW1, gb1, gW2, gb2)):
                    vel[i] = momentum * vel[i] - lr * g
                    params[i] += vel[i]
            _, p = self.forward(X)
            losses.append(float(-np.mean(np.log(p[np.arange(len(y)), y] + 1e-9))))
        return losses

    def predict_proba(self, x):
        return self.forward(x[None])[1][0]


# ---------------- 평가 ----------------
def evaluate(model, X, y, name):
    t0 = time.perf_counter()
    pred = np.array([int(np.argmax(model.predict_proba(x))) for x in X])
    ms = (time.perf_counter() - t0) * 1000 / len(X)
    cm = np.zeros((len(LABELS), len(LABELS)), int)
    for t, p in zip(y, pred):
        cm[t, p] += 1
    acc = float((pred == y).mean())
    off = cm.copy()
    np.fill_diagonal(off, 0)
    pair = ""
    if off.sum():
        i, j = np.unravel_index(off.argmax(), off.shape)
        pair = f"{LABELS[i]} → {LABELS[j]} ({off[i, j]}건)"
    print(f"\n[{name}] 정확도 {acc * 100:.1f}%  |  추론 {ms:.4f} ms/샘플  |  가장 헷갈린 쌍: {pair or '없음'}")
    print("          예측→ " + " ".join(f"{l:>7s}" for l in LABELS))
    for i, l in enumerate(LABELS):
        print(f"   실제 {l:>7s} " + " ".join(f"{v:7d}" for v in cm[i]))
    return dict(acc=acc, ms_per_sample=ms, confusion=cm.tolist(), most_confused=pair)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/gestures")
    ap.add_argument("--test", type=float, default=0.3)
    ap.add_argument("--exclude", default="", help="뺄 샘플, 콤마 구분. 사람까지 지정: hy/idle_004 (이름만 쓰면 모든 사람의 같은 번호가 빠짐)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    excl = set(filter(None, args.exclude.split(",")))

    X, y, who, names = [], [], [], []
    for path in sorted(glob.glob(os.path.join(args.data, "*", "*.npy"))):
        stem = os.path.splitext(os.path.basename(path))[0]
        person = os.path.basename(os.path.dirname(path))
        if f"{person}/{stem}" in excl or stem in excl:      # "hy/idle_004" 처럼 사람까지 지정 권장
            continue
        label = stem.rsplit("_", 1)[0]
        if label not in LABELS:
            continue
        X.append(features(np.load(path)))
        y.append(LABELS.index(label))
        who.append(os.path.basename(os.path.dirname(path)))
        names.append(stem)
    X, y, who = np.array(X, np.float32), np.array(y), np.array(who)
    print(f"샘플 {len(y)}개, 특징 {X.shape[1]}차원, 제외 {len(excl)}개")
    for p in sorted(set(who)):
        print(f"  {p}: " + ", ".join(f"{l} {int(((who == p) & (y == i)).sum())}" for i, l in enumerate(LABELS)))

    # ---- 층화 분할 (클래스 비율 유지) ----
    rng = np.random.default_rng(args.seed)
    tr, te = [], []
    for c in range(len(LABELS)):
        idx = rng.permutation(np.where(y == c)[0])
        k = int(round(len(idx) * (1 - args.test)))
        tr += list(idx[:k]); te += list(idx[k:])
    tr, te = np.array(tr), np.array(te)

    # ---- 표준화: 학습 데이터의 μ·σ 만 사용 (시험 데이터 정보 누출 방지) ----
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
    Xs = (X - mu) / sd

    # ---- k-NN: 학습 데이터 안에서 5-겹 교차검증으로 k 선택 ----
    folds = np.array_split(rng.permutation(tr), 5)
    best_k, best_cv = 1, -1
    for k in (1, 3, 5, 7, 9):
        accs = []
        for f in range(5):
            va = folds[f]
            fit = np.concatenate([folds[j] for j in range(5) if j != f])
            m = KNN(k).fit(Xs[fit], y[fit])
            accs.append(np.mean([np.argmax(m.predict_proba(Xs[i])) == y[i] for i in va]))
        print(f"k={k}: 교차검증 정확도 {np.mean(accs) * 100:.1f}%")
        if np.mean(accs) > best_cv:
            best_k, best_cv = k, np.mean(accs)
    knn = KNN(best_k).fit(Xs[tr], y[tr])

    mlp = MLP(X.shape[1])
    losses = mlp.fit(Xs[tr], y[tr])

    rep = {
        "n_total": int(len(y)), "n_train": int(len(tr)), "n_test": int(len(te)),
        "n_features": int(X.shape[1]), "excluded": sorted(excl), "labels": LABELS,
        "knn": dict(evaluate(knn, Xs[te], y[te], f"k-NN (k={best_k})"), k=best_k, cv_acc=float(best_cv)),
        "mlp": dict(evaluate(mlp, Xs[te], y[te], "MLP 30-32-4"), hidden=32, final_loss=losses[-1]),
    }

    # ---- 수집자 단위 분할 (사람이 2명 이상일 때): 처음 보는 사람에게도 통하는가 ----
    people = sorted(set(who))
    if len(people) > 1:
        rep["leave_one_person_out"] = {}
        for p in people:
            trp, tep = np.where(who != p)[0], np.where(who == p)[0]
            m2, s2 = X[trp].mean(0), X[trp].std(0) + 1e-6
            mm = MLP(X.shape[1]); mm.fit((X[trp] - m2) / s2, y[trp])
            r = evaluate(mm, (X[tep] - m2) / s2, y[tep], f"MLP, {p} 제외 학습 → {p}로 시험")
            rep["leave_one_person_out"][p] = r["acc"]

    os.makedirs("models", exist_ok=True)
    np.savez("models/gesture_model.npz", mu=mu, sd=sd, W1=mlp.W1, b1=mlp.b1, W2=mlp.W2, b2=mlp.b2,
             Xtr=Xs[tr], ytr=y[tr], k=best_k, labels=np.array(LABELS))
    json.dump(rep, open("models/gesture_report.json", "w"), indent=2, ensure_ascii=False)
    with open("models/mlp_loss.csv", "w", newline="") as f:
        csv.writer(f).writerows([["epoch", "loss"]] + [[i + 1, f"{v:.5f}"] for i, v in enumerate(losses)])
    print("\n저장: models/gesture_model.npz, models/gesture_report.json, models/mlp_loss.csv")


if __name__ == "__main__":
    main()
