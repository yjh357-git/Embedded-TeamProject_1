from collections import deque
from statistics import mean, pstdev
import csv
import math
import time

def read_adc(spi, ch):
    if not 0 <= ch <= 7:
        raise ValueError('MCP3208 channel')
    cmd = [6 | (ch >> 2), (ch & 3) << 6, 0]
    _, high, low = spi.xfer2(cmd)
    return ((high & 15) << 8) | low

def volts(code):
    return code * 3.3 / 4096

def samples(spi, cfg):
    period = cfg['sample_ms'] / 1000
    due = time.monotonic()
    while True:
        time.sleep(max(0, due - time.monotonic()))
        now = time.monotonic()
        yield now, tuple(read_adc(spi, i) for i in range(3))
        due += period
        if due < now:
            due = now + period

class Stick:
    def __init__(self, cfg):
        self.cfg = cfg
        self.history = deque(maxlen=cfg['window'])
        self.center = None
        self.initial = []
        self.armed = False
        self.down_since = None

    def update(self, now, raw):
        self.history.append(raw)
        x, y, light = self.filtered = tuple(round(mean(c)) for c in zip(*self.history))
        if self.center is None:
            self.initial.append(raw)
            if len(self.initial) < 50:
                return 0, None
            cx, cy, _ = map(mean, zip(*self.initial))
            if not (900 < cx < 3200 and 900 < cy < 3200):
                raise ValueError('중심 ADC 이상. SPI와 전원, 스틱 중립 확인 후 재시작')
            self.center = cx, cy
        cx, cy = self.center
        dz = self.cfg['deadzone']
        dx = x - cx
        span = (4095 - cx) if dx > 0 else cx
        angle = round(40 * max(0, abs(dx) - dz) / (span - dz))
        if (dx > 0) != self.cfg['right_is_high']:
            angle = -angle
        dy = (y - cy) * (1 if self.cfg['up_is_low'] else -1)
        event = None
        if abs(dy) <= dz:
            self.armed = True
            self.down_since = None
        elif self.armed:
            if dy < -950:
                event = 'CHECK'
                self.armed = False
            elif dy > 950 and self.down_since is None:
                self.down_since = now
            if dy < 750:
                self.down_since = None
            if self.down_since is not None and now - self.down_since >= 1:
                event = 'START_STOP'
                self.armed = False
                self.down_since = None
        return angle, event

def measure(spi, cfg, path):
    stick = Stick(cfg)
    rows = []
    for t, raw in samples(spi, cfg):
        stick.update(t, raw)
        if stick.center is None:
            continue
        rows.append((t, *raw, *stick.filtered, *map(volts, raw)))
        if len(rows) == 1000:
            break
    with path.open('w', newline='') as fp:
        out = csv.writer(fp)
        out.writerow('monotonic_s x y light x_avg y_avg light_avg x_v y_v light_v'.split())
        out.writerows(rows)
    dt = [(b[0] - a[0]) * 1000 for a, b in zip(rows, rows[1:])]
    print(f"목표 {cfg['sample_ms']} ms / 실측 {mean(dt):.3f} ± {pstdev(dt):.3f} ms")
    for i, name in enumerate(['X', 'Y', 'CdS', 'X_avg', 'Y_avg', 'CdS_avg'], 1):
        values = [r[i] for r in rows]
        sigma = pstdev(values)
        bits = min(12, math.log2(4096 / sigma)) if sigma else 12
        print(f'{name:10} 평균 {mean(values):.2f}  σ {sigma:.3f}  유효 분해능(추정) {bits:.2f} bit')
    print(path)
