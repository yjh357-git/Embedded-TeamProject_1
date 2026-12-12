"""
33_digits_cnn_train.py — [3차시 실습 3-①] 손글씨 숫자 CNN 학습 → LiteRT(.tflite) 변환
=======================================================================================
★ 이 파일은 'PC 또는 Google Colab' 에서 실행한다 (TensorFlow 필요).
  라즈베리파이에서는 학습된 .tflite 만 받아 추론한다 → 엣지 AI 의 전형적인 분업.
  (models/ 폴더에 미리 만들어 둔 digits_cnn_fp32.tflite / digits_cnn_int8.tflite 포함)

  $ pip install tensorflow scikit-learn
  $ python 33_digits_cnn_train.py

데이터 : scikit-learn 내장 digits (8×8 회색조, 값 0~16, 1797장, 인터넷 불필요)
모델   : Conv(8)-Pool-Conv(16)-Pool-Dense(32)-Dense(10)
출력   : models/digits_cnn_fp32.tflite (32비트 실수)
         models/digits_cnn_int8.tflite (전정수 INT8 양자화)
"""
import os

import numpy as np
import tensorflow as tf
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

tf.random.set_seed(0)
np.random.seed(0)
os.makedirs("models", exist_ok=True)

# ── 1. 데이터 ──
d = load_digits()
X = (d.images / 16.0).astype(np.float32)[..., None]      # (1797, 8, 8, 1), 0~1
y = d.target
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=0, stratify=y)
print(f"학습 {Xtr.shape}, 테스트 {Xte.shape}")

# ── 2. 모델 ──
model = tf.keras.Sequential([
    tf.keras.layers.Input((8, 8, 1)),
    tf.keras.layers.RandomTranslation(0.12, 0.12, fill_mode="constant"),   # 데이터 증강
    tf.keras.layers.Conv2D(8, 3, padding="same", activation="relu"),        # 8×8×8
    tf.keras.layers.MaxPooling2D(2),                                        # 4×4×8
    tf.keras.layers.Conv2D(16, 3, padding="same", activation="relu"),       # 4×4×16
    tf.keras.layers.MaxPooling2D(2),                                        # 2×2×16
    tf.keras.layers.Flatten(),                                              # 64
    tf.keras.layers.Dense(32, activation="relu"),
    tf.keras.layers.Dense(10, activation="softmax"),
])
model.summary()
model.compile(optimizer=tf.keras.optimizers.Adam(3e-3),
              loss="sparse_categorical_crossentropy", metrics=["accuracy"])
model.fit(Xtr, ytr, epochs=60, batch_size=32, validation_split=0.1, verbose=2)
loss, acc = model.evaluate(Xte, yte, verbose=0)
print(f"\nKeras 테스트 정확도 : {acc * 100:.2f} %")

# ── 3. LiteRT 변환 : FP32 ──
conv = tf.lite.TFLiteConverter.from_keras_model(model)
fp32 = conv.convert()
open("models/digits_cnn_fp32.tflite", "wb").write(fp32)


# ── 4. LiteRT 변환 : 전정수(INT8) 양자화 ──
def representative():                       # 실수 범위(min/max)를 재기 위한 대표 데이터
    for i in range(200):
        yield [Xtr[i: i + 1]]


conv = tf.lite.TFLiteConverter.from_keras_model(model)
conv.optimizations = [tf.lite.Optimize.DEFAULT]
conv.representative_dataset = representative
conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
conv.inference_input_type = tf.int8
conv.inference_output_type = tf.int8
int8 = conv.convert()
open("models/digits_cnn_int8.tflite", "wb").write(int8)
open("models/digits_labels.txt", "w").write("\n".join(str(i) for i in range(10)) + "\n")
np.savez("models/digits_test.npz", X=Xte, y=yte)          # 파이에서 정확도 비교용

print(f"FP32 모델 : {len(fp32) / 1024:6.1f} KB")
print(f"INT8 모델 : {len(int8) / 1024:6.1f} KB  (×{len(fp32) / len(int8):.1f} 작음)")

# ── 5. 변환된 모델 정확도 확인 ──
try:
    from ai_edge_litert.interpreter import Interpreter      # pip install ai-edge-litert
except ImportError:
    Interpreter = tf.lite.Interpreter                         # (구버전 경로)
for path in ["models/digits_cnn_fp32.tflite", "models/digits_cnn_int8.tflite"]:
    itp = Interpreter(model_path=path)
    itp.allocate_tensors()
    i, o = itp.get_input_details()[0], itp.get_output_details()[0]
    correct = 0
    for x, t in zip(Xte, yte):
        x = x[None]
        if i["dtype"] == np.int8:
            s, z = i["quantization"]
            x = np.clip(np.round(x / s) + z, -128, 127).astype(np.int8)
        itp.set_tensor(i["index"], x)
        itp.invoke()
        correct += int(itp.get_tensor(o["index"])[0].argmax() == t)
    print(f"{os.path.basename(path):24s} 정확도 {correct / len(yte) * 100:.2f} %")
