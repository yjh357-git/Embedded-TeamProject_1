#!/usr/bin/env python3
"""PC 단위시험 (하드웨어 없이):  python tests/test_node_c.py  (node_c 폴더에서)
  - 프로토콜: 인코딩 규격, 쪼개짐·붙음·쓰레기·체크섬 오류 → NACK
  - 링크: ACK, ACK 유실 시 재전송, 중복 SEQ 처리, HEARTBEAT 단선 감지·복구
  - 결함 주입 100패킷 × 10%: 검출률·오동작 (bitflip/bytedel/header) + cancel(체크섬 한계)
"""
import os
import sys
import time

NODE_C = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # node_c/
sys.path.insert(0, NODE_C)

import protocol as P  # noqa: E402
from link import FaultInjector, Link, PipeTransport  # noqa: E402


def test_protocol():
    f = P.encode(P.Type.GESTURE, 7, 2, 91)
    assert f.hex() == "aa5504030702" + "5b" + f"{(4 + 3 + 7 + 2 + 91) & 0xFF:02x}", f.hex()
    pr = P.Parser()
    corrupt = bytearray(f); corrupt[-1] ^= 1
    fr1, er1 = pr.feed(b"\x00\x13\xaa" + f[:4])              # 쓰레기 + 쪼개진 프레임
    fr2, er2 = pr.feed(f[4:] + f + bytes(corrupt) + f)        # 붙은 프레임 + 체크섬 오류
    frames, errors = fr1 + fr2, er1 + er2
    assert len(frames) == 3 and frames[0].data == (2, 91), frames
    assert errors == [(7, "checksum")], errors
    c = P.encode(P.Type.CAL_COEF, 1, 92, -136000)
    assert P.Parser().feed(c)[0][0].data == (92, -136000)
    print("protocol OK (팀 protocol.py)")


def test_link():
    a, b = PipeTransport.pair()
    got, events = [], []
    la = Link(a, "C", on_link=lambda up: events.append(("C", up)), log=lambda *x: None)
    lb = Link(b, "B", on_packet=got.append, on_link=lambda up: events.append(("B", up)), log=lambda *x: None)
    time.sleep(1.2)
    assert la.up and lb.up
    seq = la.send(P.Type.GESTURE, 1, 88)
    time.sleep(0.1)
    assert seq not in la.pending and len(got) == 1
    # ACK 유실 → 재전송 → B는 중복으로 판단해 처리 안 함
    lb.inj = FaultInjector(1.0, modes=("bitflip",), seed=3)
    seq = la.send(P.Type.GESTURE, 2, 77)
    time.sleep(0.45)
    lb.inj = None
    time.sleep(0.5)
    assert la.stats["retransmit"] >= 1 and seq not in la.pending, la.stats
    assert lb.stats["dup_rx"] >= 1 and len(got) == 2, (lb.stats, len(got))
    # 단선 → 3회 누락 후 DOWN, 재연결 → UP
    a.cut = True
    time.sleep(4.0)
    assert not la.up and not lb.up
    a.cut = False
    time.sleep(1.3)
    assert la.up and lb.up
    # 상대가 ACK 를 못 보내는 경우(예: B 가 FAULT 로 거부) → 실패로 집계돼야 함 (12/12 버그 수정)
    lb.inj = FaultInjector(1.0, modes=("header",), seed=5)
    ok = la.request(P.Type.GESTURE, 3, 66)
    lb.inj = None
    assert ok is False and la.stats["failed"] >= 1, la.stats
    print("link OK", la.stats, events)
    la.close(); lb.close()


def test_fault():
    from fault_test import run
    a, b = PipeTransport.pair()
    r = run(a, b, n=100, p=0.1, seed=7, quiet=True)
    print("fault(3종) :", {k: r[k] for k in ("first_try_corrupted", "all_corrupted_frames", "delivered", "failed",
                                             "retransmits", "link_failed", "detection_rate", "malfunction_total")})
    assert r["detection_rate"] == 1.0 and r["malfunction_total"] == 0 and r["failed"] == r["link_failed"] <= 3
    a, b = PipeTransport.pair()
    r = run(a, b, n=100, p=0.1, modes=("cancel",), seed=7, quiet=True)
    print("fault(cancel, Q8):", {k: r[k] for k in ("all_corrupted_frames", "detection_rate", "malfunction_total")})
    assert r["malfunction_total"] > 0          # 단순 합 체크섬은 상쇄 오류를 못 잡는다


def test_servo_dry():
    import subprocess
    r = subprocess.run([sys.executable, os.path.join(NODE_C, "servo_cal.py"), "--dry-run", "--settle", "0"],
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0 and "달성" in r.stdout, r.stdout[-800:] + r.stderr[-800:]
    print("servo_cal dry-run OK:", [l for l in r.stdout.splitlines() if "RMSE 보정" in l][0])


if __name__ == "__main__":
    test_protocol()
    test_link()
    test_fault()
    test_servo_dry()
    print("\nALL PASS")
