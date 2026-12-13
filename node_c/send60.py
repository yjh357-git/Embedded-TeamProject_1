"""C -> B : out-of-range +60/-60 deg commands only (CAL_SET, existing packet)"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import protocol as P
from link import Link, SerialTransport

SLOPE, INTERCEPT = 0.0925, -137.13          # final calibration (12/12 11:42)
PULSE = {+60: round((60 - INTERCEPT) / SLOPE), -60: round((-60 - INTERCEPT) / SLOPE)}

link = Link(SerialTransport("/dev/ttyAMA0"), "L2", log=print)
print("waiting for B heartbeat (start B now if it is off)")
t0 = time.monotonic()
while not link.up and time.monotonic() - t0 < 60:
    time.sleep(0.1)
if not link.up:
    sys.exit("no B heartbeat")
time.sleep(1.5)

for deg in (+60, -60):
    ok = link.request(P.Type.CAL_SET, PULSE[deg])
    print(time.strftime("%H:%M:%S"), f"{deg:+d} deg -> CAL_SET {PULSE[deg]} us ->", "ACK" if ok else "NO ACK (rejected)")
    time.sleep(3)

print("done. keeping heartbeat - Ctrl+C to quit")
try:
    while True:
        time.sleep(1)
except KeyboardInterrupt:
    link.close()
