"""
common/link.py — 팀 공용 common/protocol.py(encode, Parser, Type) 위에서 동작 — UART 링크 (COM-2~5)
  - 수신 스레드: 버퍼 → 헤더 동기화 → 체크섬 검사 (틀리면 NACK)
  - ACK 필요 메시지: 300 ms 안에 ACK 없으면 최대 2회 재전송, NACK 받으면 즉시 재전송
  - 같은 SEQ 재수신: 처리하지 않고 ACK만 다시 보냄
  - HEARTBEAT 1초마다 송신, 상대 HEARTBEAT 3회 연속 누락 → 링크 DOWN
  - FaultInjector: 송신 프레임에 비트 반전 / 바이트 삭제 / 헤더 손상 (COM-5)
"""
import random
import threading
import time
from collections import deque

import protocol as P

# ACK가 필요한 메시지 (PBL 메시지 표 "ACK 필요 = 예")
NEEDS_ACK = {P.Type.RESULT, P.Type.GESTURE, P.Type.CAL_SET, P.Type.CAL_COEF}

ACK_TIMEOUT = 0.30
MAX_RETRY = 2
HB_PERIOD = 1.0
HB_MISS = 3


class SerialTransport:
    def __init__(self, port, baud=115200):
        import serial
        self.s = serial.Serial(port, baud, bytesize=8, parity="N", stopbits=1, timeout=0.02)

    def read(self, n):
        return self.s.read(n)

    def write(self, b):
        self.s.write(b)

    def close(self):
        self.s.close()


class PipeTransport:
    """PC 시험용: 두 개를 짝지으면 가상 UART 케이블"""

    def __init__(self):
        self.rx = deque()
        self.peer = None
        self.cut = False                     # True면 단선 모의
        self.cv = threading.Condition()

    @staticmethod
    def pair():
        a, b = PipeTransport(), PipeTransport()
        a.peer, b.peer = b, a
        return a, b

    def write(self, data):
        if self.cut or self.peer.cut:
            return
        with self.peer.cv:
            self.peer.rx.extend(data)
            self.peer.cv.notify()

    def read(self, n):
        with self.cv:
            if not self.rx:
                self.cv.wait(0.02)
            out = bytearray()
            while self.rx and len(out) < n:
                out.append(self.rx.popleft())
            return bytes(out)

    def close(self):
        pass


class FaultInjector:
    """확률 p로 송신 프레임을 망가뜨린다.
    modes: bitflip(임의 1비트 반전) / bytedel(1바이트 삭제) / header(헤더 손상)
           cancel(한 바이트 +d, 다른 바이트 −d → 합 체크섬이 못 잡는 오류, Q8 실험용)"""

    def __init__(self, p=0.0, modes=("bitflip", "bytedel", "header"), seed=None):
        self.p = p
        self.modes = list(modes)
        self.rng = random.Random(seed)
        self.count = {m: 0 for m in ("bitflip", "bytedel", "header", "cancel")}
        self.total = 0

    def apply(self, frame: bytes):
        self.total += 1
        if self.p <= 0 or self.rng.random() >= self.p:
            return frame, None
        f = bytearray(frame)
        mode = self.rng.choice(self.modes)
        if mode == "bitflip":
            i = self.rng.randrange(2, len(f))
            f[i] ^= 1 << self.rng.randrange(8)
        elif mode == "bytedel":
            del f[self.rng.randrange(2, len(f))]
        elif mode == "header":
            f[self.rng.randrange(0, 2)] ^= 0xFF
        elif mode == "cancel":
            if len(f) < 7:                    # PAYLOAD 2바이트 이상일 때만 의미 있음
                return frame, None
            i, j = self.rng.sample(range(5, len(f) - 1), 2)
            d = self.rng.randrange(1, 5)
            f[i] = (f[i] + d) & 0xFF
            f[j] = (f[j] - d) & 0xFF
        self.count[mode] += 1
        return bytes(f), mode


class Link:
    """한 UART 링크의 송수신 담당. protocol.py 는 팀 공용 파일을 그대로 쓴다 (COM-1)."""

    def __init__(self, transport, name="link", on_packet=None, on_link=None, on_fail=None,
                 injector=None, log=print):
        self.t = transport
        self.name = name
        self.on_packet = on_packet or (lambda f: None)
        self.on_link = on_link or (lambda up: None)
        self.on_fail = on_fail or (lambda kind, seq: None)
        self.inj = injector
        self.log = log
        self.parser = P.Parser()
        self.seq = 0
        self.lock = threading.RLock()
        self.pending = {}                     # seq → dict(frame, t, retries, kind)
        self.outcome = {}                     # seq → True(ACK) / False(재전송 2회 후 실패)
        self.recent = deque(maxlen=32)        # (kind, seq, time) : 중복 판정
        self.peer_hb = None                   # 마지막 HEARTBEAT 수신 시각
        self.up = False
        self.t0 = time.monotonic()
        self.stats = dict(sent=0, acked=0, retransmit=0, failed=0, nack_rx=0, nack_tx=0,
                          dup_rx=0, rx=0, hb_rx=0, bad_checksum=0, bad_type_length=0)
        self.silent_until = 0.0               # 송신 중단(단선 모의)
        self._run = True
        for fn in (self._rx_loop, self._timer_loop):
            threading.Thread(target=fn, daemon=True).start()

    # ---------------- 송신 ----------------
    def _write(self, frame):
        if time.monotonic() < self.silent_until:
            return
        if self.inj:
            frame, _ = self.inj.apply(frame)
        self.t.write(frame)

    def _next_seq(self):
        s = self.seq
        self.seq = (self.seq + 1) & 0xFF
        return s

    def send(self, kind, *data):
        """kind = P.Type.xxx, data = 메시지 표의 필드 값 (예: send(P.Type.GESTURE, 1, 90))"""
        with self.lock:
            seq = self._next_seq()
            frame = P.encode(kind, seq, *data)
            if kind in NEEDS_ACK:
                self.outcome.pop(seq, None)
                self.pending[seq] = dict(frame=frame, t=time.monotonic(), retries=0, kind=kind)
            self.stats["sent"] += 1
            self._write(frame)
            return seq

    def request(self, kind, *data, timeout=1.2):
        """ACK 필요 메시지를 보내고 결과(True=ACK, False=재전송 2회 후 실패)를 기다린다"""
        seq = self.send(kind, *data)
        t = time.monotonic()
        while seq in self.pending and time.monotonic() - t < timeout:
            time.sleep(0.005)
        return self.outcome.get(seq) is True

    def _send_ctrl(self, kind, target_seq):
        with self.lock:
            self._write(P.encode(kind, self._next_seq(), target_seq & 0xFF))

    def _resend(self, seq):
        p = self.pending.get(seq)
        if not p or p["retries"] >= MAX_RETRY:
            return
        p["retries"] += 1
        p["t"] = time.monotonic()
        self.stats["retransmit"] += 1
        self._write(p["frame"])

    def silence(self, seconds):
        """결함 주입: 지정 시간 동안 아무것도 보내지 않음 (HEARTBEAT 포함) → 상대가 단선 감지"""
        self.silent_until = time.monotonic() + seconds

    # ---------------- 수신 (COM-2) ----------------
    def _rx_loop(self):
        while self._run:
            try:
                data = self.t.read(64)
            except Exception as e:
                self.log(f"[{self.name}] read error {e!r}")
                time.sleep(0.1)
                continue
            if not data:
                continue
            frames, errors = self.parser.feed(data)
            for seq, why in errors:
                if why == "checksum":                    # 체크섬 오류 → NACK
                    self.stats["bad_checksum"] += 1
                    self.stats["nack_tx"] += 1
                    self._send_ctrl(P.Type.NACK, seq)
                else:                                    # TYPE/LEN 이상 → 버리고 재동기화
                    self.stats["bad_type_length"] += 1
            for f in frames:
                try:
                    self._handle(f)
                except Exception as e:                   # 처리 오류가 수신 스레드를 죽이지 않게
                    self.log(f"[{self.name}] handler error {e!r}")

    def _handle(self, f):
        self.stats["rx"] += 1
        if f.kind == P.Type.ACK:
            with self.lock:
                if self.pending.pop(f.data[0], None) is not None:
                    self.stats["acked"] += 1
                    self.outcome[f.data[0]] = True
            return
        if f.kind == P.Type.NACK:
            self.stats["nack_rx"] += 1
            with self.lock:
                self._resend(f.data[0])
            return
        if f.kind == P.Type.HEARTBEAT:
            self.stats["hb_rx"] += 1
            self.peer_hb = time.monotonic()
            if not self.up:
                self.up = True
                self.on_link(True)
            return
        if f.kind in NEEDS_ACK:                          # COM-3
            self._send_ctrl(P.Type.ACK, f.seq)
            now = time.monotonic()
            if any(k == f.kind and s == f.seq and now - ts < 3.0 for k, s, ts in self.recent):
                self.stats["dup_rx"] += 1                # 같은 SEQ 재수신 → ACK만, 처리 안 함
                return
            self.recent.append((f.kind, f.seq, now))
        self.on_packet(f)

    # ---------------- 타이머: 재전송·하트비트·단선 감시 (COM-3, COM-4) ----------------
    def _timer_loop(self):
        next_hb = time.monotonic()
        while self._run:
            now = time.monotonic()
            with self.lock:
                for seq, p in list(self.pending.items()):
                    if now - p["t"] >= ACK_TIMEOUT:
                        if p["retries"] < MAX_RETRY:
                            self._resend(seq)
                        else:
                            del self.pending[seq]
                            self.stats["failed"] += 1
                            self.outcome[seq] = False
                            self.on_fail(p["kind"], seq)
            if now >= next_hb:
                next_hb += HB_PERIOD
                with self.lock:
                    self._write(P.encode(P.Type.HEARTBEAT, self._next_seq(), int(now - self.t0) & 0xFFFF))
            if self.up and self.peer_hb and now - self.peer_hb > HB_PERIOD * HB_MISS + 0.5:
                self.up = False
                self.on_link(False)
            time.sleep(0.01)

    def close(self):
        self._run = False
        time.sleep(0.05)
        self.t.close()
