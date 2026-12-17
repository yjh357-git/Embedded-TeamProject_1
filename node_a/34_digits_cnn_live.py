"""
34_digits_cnn_live.py — [3차시 실습 3-②] 카메라로 손글씨 숫자 인식 (LiteRT CNN)
================================================================================
  $ python3 34_digits_cnn_live.py bench                 # FP32 vs INT8 : 정확도·속도·크기
  $ python3 34_digits_cnn_live.py live                  # 카메라 실시간 인식
  $ python3 34_digits_cnn_live.py live --image my3.jpg  # 사진 파일로 인식
흰 종이에 굵은 펜(보드마커)으로 숫자를 크게 쓰고 카메라에 비춘다.

★ 핵심 : '학습 때와 똑같은 전처리'
  scikit-learn digits 는 32×32 흑백 비트맵을 4×4 블록으로 나눠
  '켜진 픽셀 수(0~16)'를 센 8×8 영상이다. 카메라 영상도 똑같이 만들어 준다.
"""
import argparse
import os
import time

import cv2
import numpy as np

from camera import Camera, has_display
from litert_helper import LiteModel

FP32 = "models/digits_cnn_fp32.tflite"
INT8 = "models/digits_cnn_int8.tflite"


def preprocess(bgr):
    """카메라 영상 → (8×8 실수 0~1 배열, 디버그용 32×32 이진영상, 숫자 상자)"""
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    x8 = cv2.resize(g, (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    return x8, (x8 * 255).astype(np.uint8), (0, 0, g.shape[1], g.shape[0])


def bench():
    d = np.load("models/digits_test.npz")
    X, y = d["X"], d["y"]
    print(f"테스트 샘플 {len(y)}개\n")
    print(f"{'모델':26s}{'크기[KB]':>10s}{'정확도[%]':>11s}{'추론[ms]':>10s}")
    for path in (FP32, INT8):
        m = LiteModel(path, threads=1)
        for x in X[:20]:
            m.run(x)                                     # 워밍업
        t0 = time.perf_counter()
        pred = np.array([m.run(x).argmax() for x in X])
        ms = (time.perf_counter() - t0) / len(y) * 1e3
        print(f"{os.path.basename(path):26s}{os.path.getsize(path) / 1024:10.1f}"
              f"{np.mean(pred == y) * 100:11.2f}{ms:10.3f}")
    print("\n" + LiteModel(INT8).info())


def live(model_path, image):
    m = LiteModel(model_path)
    cam = Camera(source=image)
    show = has_display()
    print(f"모델 : {model_path}\n{m.info()}\n(q 키 또는 Ctrl+C 로 종료)")
    try:
        for _ in range(1 if image else 10**9):
            frame = cam.read()
            x8, bits, box = preprocess(frame)
            if x8 is not None:
                t0 = time.perf_counter()
                p = m.run(x8[..., None])
                ms = (time.perf_counter() - t0) * 1e3
                k = int(p.argmax())
                print(f"\r예측 : {k}  (확률 {p[k]:.2f}, {ms:.2f} ms)   ", end="", flush=True)
                x, y, w, h = box
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 200, 0), 2)
                cv2.putText(frame, f"{k} ({p[k]:.2f})", (x, max(30, y - 10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 200, 0), 3)
                big = cv2.resize((x8 * 255).astype(np.uint8), (128, 128),
                                 interpolation=cv2.INTER_NEAREST)
                frame[0:128, 0:128] = cv2.cvtColor(big, cv2.COLOR_GRAY2BGR)   # 8×8 입력 확대
            if show:
                cv2.imshow("digits", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
        cv2.imwrite("digits_result.png", frame)
        print("\n마지막 프레임 저장 → digits_result.png")
    except KeyboardInterrupt:
        pass
    finally:
        cam.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["bench", "live"])
    p.add_argument("--model", default=INT8)
    p.add_argument("--image", default=None)
    a = p.parse_args()
    bench() if a.mode == "bench" else live(a.model, a.image)
