import json
import time
from common.protocol import Type as T, State as S, Gesture, UNKNOWN, EMPTY, Parser, encode

def valid_coef(a, b):
    return .05 <= abs(a) <= .2 and 1300 <= -b / a <= 1700

class Gate:
    def __init__(self, cfg, board, ports, log, calibration, clock=time.monotonic):
        self.cfg, self.io, self.ports, self.log = cfg, board, ports, log
        self.clock, self.file = clock, calibration
        self.boot = self.next_hb = self.next_status = clock()
        self.hb = dict.fromkeys('AC')
        self.parsers = {link: Parser() for link in 'AC'}
        self.seqs = dict.fromkeys('AC', 0)
        self.seen = {}
        self.angle = 0
        self.x = self.light = 0
        self.dark = self.centered = False
        self.notice_end = 0
        self.reset_start = None
        self.last_result = None
        self.state = S.INIT
        self.coef = None
        if calibration.exists():
            try:
                record = json.loads(calibration.read_text())
                a, b = float(record['slope']), float(record['intercept'])
                if valid_coef(a, b):
                    self.coef = (a, b)
                else:
                    self.log('bad_calibration')
            except (ValueError, TypeError, KeyError):
                self.log('bad_calibration')
        self.log('state', state='INIT', reason='boot')

    def go(self, state, reason):
        old = self.state
        if state in (S.FAULT, S.IDLE, S.CALIB):
            self.io.off()
            self.angle = 0
        self.state = state
        self.notice_end = 0
        self.next_status = 0
        self.log('state', state=state.name, previous=old.name, reason=reason)

    def fault(self, reason):
        if self.state != S.FAULT:
            self.go(S.FAULT, reason)

    def missing(self, now):
        return ''.join(k for k, last in self.hb.items() if last is None or now-last >= 3)

    def buttons(self):
        while not self.io.events.empty():
            action, t, stop, active = self.io.events.get()
            if action == 'error':
                self.fault('GPIO')
                raise RuntimeError('버튼 감시 실패') from t
            if action == 'press':
                self.reset_start = t if self.state == S.FAULT else None
                self.fault('E_STOP')
                self.log('estop', edge_s=t, off_s=stop, stop_ms=round(1000*(stop-t), 3),
                         pwm_active=int(active))
            elif self.reset_start is not None:
                if t - self.reset_start >= 2:
                    if not self.missing(self.clock()) and self.centered and self.io.reset():
                        self.go(S.IDLE if self.coef else S.CALIB, 'reset')
                    else:
                        self.log('reset_blocked', reason='heartbeat/ADC/SW')
                self.reset_start = None

    def move(self, angle):
        if not -40 <= angle <= 40:
            self.log('reject_angle', angle=angle)
            return False
        if self.state in (S.FAULT, S.INIT, S.CALIB) or not self.coef or self.io.blocked:
            return False
        a, b = self.coef
        target = round((angle - b) / a)
        us = max(1100, min(1900, target))
        if not self.io.pulse(us):
            return False
        self.angle = angle
        self.command_at = self.clock()
        if us != target:
            self.log('pulse_clamped', angle=angle, pulse_us=us, reason=str(target))
        self.log('servo', angle=angle, pulse_us=us)
        return True

    def send(self, link, kind, *args):
        seq = self.seqs[link]
        self.seqs[link] = (seq + 1) & 255
        packet = encode(kind, seq, *args)
        if self.ports[link].write(packet) != len(packet):
            raise OSError('UART partial write')
        return seq

    def read_links(self):
        for link, port in self.ports.items():
            parser = self.parsers[link]
            lost = parser.discarded
            frames, errors = parser.feed(port.read(512))
            if parser.discarded != lost:
                self.log('resync', link=link, reason=str(parser.discarded-lost))
            for seq, reason in errors:
                self.send(link, T.NACK, seq)
                self.log('nack', link=link, seq=seq, reason=reason)
            for frame in frames:
                self.buttons()
                self.receive(link, frame)

    def receive(self, link, frame):
        kind, seq, data = frame
        now = self.clock()
        if kind == T.HEARTBEAT:
            self.hb[link] = now
            return
        if kind in (T.ACK, T.NACK):
            self.log(kind.name, link=link, seq=data[0])
            return
        key = (link, kind, seq)
        if now - self.seen.get(key, -100) < 1.5:
            self.send(link, T.ACK, seq)
            self.log('duplicate', link=link, seq=seq)
            return
        accepted = False
        if self.state != S.FAULT and not self.io.blocked and not self.missing(now):
            if link == 'A' and kind == T.RESULT:
                accepted = self.result(seq, data, now)
            elif link == 'C' and kind == T.GESTURE:
                accepted = self.gesture(*data)
            elif link == 'C' and kind in (T.CAL_SET, T.CAL_COEF):
                accepted = self.calibrate(kind, data)
        if accepted:
            self.seen[key] = now
        else:
            self.log('reject', link=link, seq=seq, reason=f'{kind.name} {data} {self.state.name}')
        self.send(link, T.ACK if accepted else T.NACK, seq)

    def calibrate(self, kind, data):
        if self.state not in (S.CALIB, S.IDLE):
            return False
        if kind == T.CAL_SET:
            us = data[0]
            if not 1100 <= us <= 1900:
                return False
            if self.state == S.IDLE:
                self.go(S.CALIB, 'CAL_SET')
            if not self.io.pulse(us):
                return False
            self.angle = round((us - 1500) / 10)
            self.log('cal_set', pulse_us=us)
            return True
        a, b = (v / 1000 for v in data)
        if not valid_coef(a, b):
            return False
        self.io.off()
        tmp = self.file.with_suffix('.tmp')
        tmp.write_text(json.dumps(dict(slope=a, intercept=b)))
        tmp.replace(self.file)
        self.coef = a, b
        self.go(S.IDLE, f'CAL_COEF {a} {b}')
        return True

    def gesture(self, gid, prob):
        if gid not in list(Gesture) or prob > 100:
            return False
        action = Gesture(gid)
        self.log('gesture', reason=action.name, conf=prob, seq=self.last_result)
        if action == Gesture.SHAKE:
            if self.state in (S.IDLE, S.READY, S.MANUAL) and self.move(0):
                self.go(S.MANUAL if self.state == S.READY else S.READY, 'shake')
            else:
                self.log('ignored', reason='shake')
        elif action == Gesture.TAP and self.last_result is not None:
            self.log('correction', seq=self.last_result)
        elif action == Gesture.CIRCLE:
            self.log('stats_request', reason='C displays EVENT statistics')
        return True

    def request(self, now):
        self.checked = now
        self.request_light = self.light
        self.ref = self.send('A', T.REQ_CLASSIFY, 0, self.light)
        self.sent = self.clock()
        self.go(S.WAIT_RESULT, 'CHECK')
        self.log('request', seq=self.ref, light=self.light)

    def result(self, seq, data, now):
        cid, conf, infer = data
        if (self.state != S.WAIT_RESULT or seq != self.ref or
                cid not in (0, 1, 2, EMPTY, UNKNOWN) or conf > 100 or
                now - self.sent >= self.cfg['result_timeout_ms'] / 1000):
            return False
        if cid < 3 and conf < self.cfg['confidence_min']:
            cid = UNKNOWN
        if cid < 3:
            if not self.move(self.cfg['angles'][cid]):
                self.fault('servo_rejected')
                return False
            end = self.command_at
            self.return_at = end + self.cfg['dwell_ms']/1000
            self.go(S.SORTING, self.cfg['classes'][cid])
        else:
            end = now
            self.go(S.READY, 'EMPTY 물체 없음' if cid == EMPTY else 'UNKNOWN 재배치')
            self.notice = cid
            self.notice_end = now + 1.5
        self.last_result = seq
        ms = round(1000*(end-self.checked), 3)
        self.send('C', T.EVENT, seq, cid, conf, min(65535, round(ms)))
        self.log('result', seq=seq, class_id=cid, conf=conf, infer_ms=infer,
                 light=self.request_light, angle=self.angle, moved=int(cid < 3),
                 check_tx_ms=round((self.sent-self.checked)*1000, 3),
                 tx_rx_ms=round((now-self.sent)*1000, 3),
                 rx_pwm_ms=round((end-now)*1000, 3) if cid < 3 else '',
                 latency_ms=ms)
        return True

    def step(self, sample_time, filtered, angle, event, centered):
        self.centered = centered
        self.x, _, self.light = filtered
        was_fault = self.state == S.FAULT
        self.buttons()
        if was_fault:
            event = None
        now = self.clock()
        missing = self.missing(now)
        if missing and now - self.boot >= 3:
            self.fault('heartbeat ' + missing)
        dark = self.light < self.cfg['light_min'] + (80 if self.dark else 0)
        if dark != self.dark:
            self.dark = dark
            self.log('dark' if dark else 'light_ok', light=self.light)
        if event and self.state not in (S.READY, S.IDLE):
            self.log('ignored', reason=event)
            event = None
        match self.state:
            case S.INIT:
                if centered and not missing:
                    self.go(S.IDLE if self.coef else S.CALIB, 'selftest')
            case S.IDLE:
                if event == 'START_STOP' and self.move(0):
                    self.go(S.READY, 'start')
            case S.READY:
                if event == 'START_STOP':
                    self.go(S.IDLE, 'stop')
                elif event == 'CHECK':
                    self.request(sample_time)
            case S.WAIT_RESULT:
                if now - self.sent >= self.cfg['result_timeout_ms']/1000:
                    self.go(S.READY, 'result_timeout')
            case S.SORTING:
                if now >= self.return_at and self.move(0):
                    self.go(S.READY, 'returned')
            case S.MANUAL:
                if abs(angle-self.angle) >= 2 or (angle == 0 and self.angle):
                    self.move(angle)
        self.read_links()
        self.buttons()
        now = self.clock()
        if now >= self.next_hb:
            for link in 'AC':
                self.send(link, T.HEARTBEAT, int(now-self.boot) & 65535)
            self.next_hb += 1
            if self.next_hb <= now:
                self.next_hb = now + 1
            self.log('heartbeat', state=self.state.name, light=self.light, angle=self.angle,
                     reason='missing=' + self.missing(now))
        if now >= self.next_status:
            for link in 'AC':
                self.send(link, T.STATUS, self.state, self.angle, self.x)
            self.next_status = now + .25
        self.io.lights(self.leds(now))

    def leds(self, t):
        fast, slow = int(t*8) % 2, int(t*2) % 2
        if self.state == S.FAULT:
            return 1, 0, 0
        if self.dark:
            return fast, fast, 0
        if t < self.notice_end:
            return (1, 1, 0) if self.notice == EMPTY else (1, fast, 0)
        return {S.INIT: (slow, slow, slow), S.CALIB: (slow, 0, slow),
                S.IDLE: (0, 0, slow), S.READY: (0, 1, 0),
                S.WAIT_RESULT: (1, 1, 0), S.SORTING: (0, 1, 1),
                S.MANUAL: (0, 0, 1)}[self.state]
