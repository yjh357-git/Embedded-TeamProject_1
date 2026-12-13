#!/usr/bin/env python3
"""
node_c/fault_test.py — 결함 주입 시험 (COM-5, 정량 목표: 손상 10%, 링크별 100패킷 이상,
                       검출률 100%, 오동작 0건)
  C 보드 혼자 (가짜 B를 같은 프로세스에서 실행, UART0↔UART2 점퍼 필요):
    python fault_test.py --port /dev/ttyAMA0 --peer-port /dev/ttyAMA2 -n 100 -p 0.1
  실제 B 상대로 (12/11):
    python fault_test.py --port /dev/ttyAMA0 -n 100 -p 0.1
  체크섬 한계 실험 (탐구 질문 Q8) — 합이 같아지게 두 바이트를 바꾸는 손상:
    python fault_test.py --port /dev/ttyAMA0 --peer-port /dev/ttyAMA2 -n 100 -p 0.1 --modes cancel

결과: logs/fault_test_*.json (+ 패킷별 CSV)
"""
import argparse
import csv
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import protocol as P  # noqa: E402
from link import FaultInjector, Link, SerialTransport  # noqa: E402


def run(tx_transport, rx_transport=None, n=100, p=0.1, modes=("bitflip", "bytedel", "header"),
        seed=1, out_dir=None, quiet=False, wait=60):
    fake = None
    if rx_transport is not None:
        from fake_b import FakeB
        fake = FakeB(rx_transport, quiet=True)
    inj = FaultInjector(p, modes, seed=seed)
    link = Link(tx_transport, "C", injector=inj, log=(lambda *a: None))
    t_wait = time.monotonic()
    if fake is None and not quiet:
        print(f"하트비트 송신 시작. 지금 Node B 를 켜세요 (최대 {wait:.0f}초 대기)")
    while not link.up and time.monotonic() - t_wait < (3 if fake else wait):   # 상대 HEARTBEAT 대기
        time.sleep(0.05)
    if fake is None:
        if not link.up:
            link.close()
            raise SystemExit("B 하트비트 없음 — 결선과 B 실행 확인")
        time.sleep(2.0)                                    # B 가 INIT → IDLE/READY 로 갈 시간

    rows = []
    for i in range(n):
        before = dict(inj.count)
        r0 = link.stats["retransmit"]
        gid = (i % 3) + 1
        seq = link.send(P.Type.GESTURE, gid, 90)
        t0 = time.monotonic()
        while seq in link.pending and time.monotonic() - t0 < 1.5:
            time.sleep(0.005)
        acked = link.outcome.get(seq) is True             # 재전송 2회 후 실패(False)와 구분
        hit = [m for m in inj.count if inj.count[m] > before[m]]
        rows.append(dict(i=i, seq=seq, gesture_id=gid, injected="+".join(hit) or "-",
                         retransmits=link.stats["retransmit"] - r0,
                         result="ACK" if acked else "FAIL",
                         ms=round((time.monotonic() - t0) * 1000, 1)))
        if not quiet and hit:
            print(f"#{i:3d} seq={seq:3d} 손상={rows[-1]['injected']:8s} 재전송 {rows[-1]['retransmits']} → {rows[-1]['result']}")
        time.sleep(0.02)
    time.sleep(1.2)

    inj_total = sum(1 for r in rows if r["injected"] != "-")
    res = dict(
        n_packets=n, corrupt_prob=p, modes=list(modes),
        first_try_corrupted=inj_total,
        all_corrupted_frames=sum(inj.count.values()),
        corrupted_by_mode=inj.count,
        delivered=sum(r["result"] == "ACK" for r in rows),
        failed=sum(r["result"] == "FAIL" for r in rows),
        retransmits=link.stats["retransmit"], nack_received=link.stats["nack_rx"],
        link_failed=link.stats["failed"],
    )
    if fake:
        got = [g for g in fake.gestures]
        res["receiver"] = dict(processed=len(got), malfunction=fake.malfunction,
                               duplicates_ignored=fake.link.stats["dup_rx"],
                               link=fake.link.stats)
        expected = {(r["seq"], r["gesture_id"]) for r in rows if r["result"] == "ACK"}
        wrong = [(s, g) for s, g, _ in got if (s, g) not in expected]
        res["receiver"]["wrong_value_processed"] = len(wrong)
        bad = fake.malfunction + len(wrong)
        res["detection_rate"] = 1.0 if res["all_corrupted_frames"] == 0 else \
            round(1 - bad / res["all_corrupted_frames"], 4)
        res["malfunction_total"] = bad
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        json.dump(res, open(os.path.join(out_dir, f"fault_test_{stamp}.json"), "w"), indent=2, ensure_ascii=False)
        with open(os.path.join(out_dir, f"fault_test_{stamp}.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    link.close()
    if fake:
        fake.link.close()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", default="/dev/ttyAMA0")
    ap.add_argument("--peer-port", default=None, help="가짜 B를 같은 보드의 이 포트로 실행 (예: /dev/ttyAMA2)")
    ap.add_argument("-n", type=int, default=100)
    ap.add_argument("-p", type=float, default=0.1)
    ap.add_argument("--modes", default="bitflip,bytedel,header")
    args = ap.parse_args()
    res = run(SerialTransport(args.port), SerialTransport(args.peer_port) if args.peer_port else None,
              args.n, args.p, tuple(args.modes.split(",")), out_dir=os.path.join(HERE, "logs"))
    print("\n" + json.dumps(res, indent=2, ensure_ascii=False))
    if "detection_rate" in res:
        ok = res["detection_rate"] == 1.0 and res["malfunction_total"] == 0 and res["failed"] == 0
        print(f"\n검출률 {res['detection_rate'] * 100:.1f}%, 오동작 {res['malfunction_total']}건, "
              f"전달 {res['delivered']}/{res['n_packets']} → {'목표 달성' if ok else '목표 미달 — 원인 분석'}")
    else:
        print("\n실제 B 상대: 오동작 여부는 B 로그(처리된 GESTURE 값)와 대조하세요.")


if __name__ == "__main__":
    main()
