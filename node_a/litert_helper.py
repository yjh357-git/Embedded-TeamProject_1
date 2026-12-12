"""
litert_helper.py — LiteRT(구 TensorFlow Lite) 인터프리터 래퍼
=============================================================
사용 흐름 (모든 .tflite 모델 공통)
  1) Interpreter(model_path) 로 모델 로드
  2) allocate_tensors()        : 입력/출력/중간 텐서 메모리 확보
  3) set_tensor(입력 index, x) : 입력 데이터 복사
  4) invoke()                  : 추론 실행
  5) get_tensor(출력 index)    : 결과 읽기

양자화 모델(int8/uint8)은 실수 ↔ 정수 변환이 필요하다.
  q = round(r / scale) + zero_point        (양자화)
  r = scale × (q − zero_point)              (역양자화)
"""
import numpy as np

try:
    from ai_edge_litert.interpreter import Interpreter        # 권장 (LiteRT)
except ImportError:                                             # 구버전 호환
    from tflite_runtime.interpreter import Interpreter          # type: ignore


class LiteModel:
    def __init__(self, path, threads=4):
        self.itp = Interpreter(model_path=path, num_threads=threads)
        self.itp.allocate_tensors()
        self.inp = self.itp.get_input_details()[0]
        self.out = self.itp.get_output_details()[0]
        self.in_shape = tuple(int(s) for s in self.inp["shape"])          # 예: (1, 224, 224, 3)
        self.in_dtype = self.inp["dtype"]
        self.in_q = self.inp["quantization"]              # (scale, zero_point)
        self.out_q = self.out["quantization"]

    def info(self):
        def f(d):
            s, z = d["quantization"]
            q = f", scale={s:.6g}, zero_point={z}" if s else ""
            return f"{d['name']} {tuple(int(s) for s in d['shape'])} {np.dtype(d['dtype']).name}{q}"
        return f"입력  : {f(self.inp)}\n출력  : {f(self.out)}"

    def run(self, x_real):
        """x_real : 실수 입력 (모델이 기대하는 범위로 이미 정규화된 값) → 실수 확률/점수"""
        x = np.asarray(x_real, dtype=np.float32).reshape(self.in_shape)
        if self.in_dtype in (np.uint8, np.int8):
            s, z = self.in_q
            info = np.iinfo(self.in_dtype)
            x = np.clip(np.round(x / s) + z, info.min, info.max).astype(self.in_dtype)
        self.itp.set_tensor(self.inp["index"], x)
        self.itp.invoke()
        y = self.itp.get_tensor(self.out["index"])[0]
        if self.out["dtype"] in (np.uint8, np.int8):
            s, z = self.out_q
            y = s * (y.astype(np.float32) - z)
        return y

    def run_raw(self, x):
        """이미 모델 dtype 으로 준비된 입력을 그대로 넣는다 (예: uint8 영상)"""
        self.itp.set_tensor(self.inp["index"], np.asarray(x, self.in_dtype).reshape(self.in_shape))
        self.itp.invoke()
        y = self.itp.get_tensor(self.out["index"])[0]
        if self.out["dtype"] in (np.uint8, np.int8):
            s, z = self.out_q
            y = s * (y.astype(np.float32) - z)
        return y
