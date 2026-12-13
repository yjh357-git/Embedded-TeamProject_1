import sys
import csv
from contextlib import ExitStack
from datetime import datetime
import json
from pathlib import Path
import signal
import time

from .control import Gate
from .hardware import Board, Servo, open_spi
from .inputs import Stick, samples, measure

BASE = Path(__file__).resolve().parent
COLUMNS = ('time mode mono_s event state previous reason link seq class_id conf '
           'light angle pulse_us infer_ms moved check_tx_ms tx_rx_ms rx_pwm_ms '
           'latency_ms edge_s off_s stop_ms pwm_active').split()

class Log:
    def __init__(self, file):
        self.file = file
        self.csv = csv.DictWriter(file, fieldnames=COLUMNS)
        self.csv.writeheader()

    def __call__(self, event, **fields):
        stamp = datetime.now().isoformat(timespec='milliseconds')
        self.csv.writerow(dict(time=stamp, mode="live", mono_s=time.monotonic(),
                               event=event, **fields))
        self.file.flush()
        if event not in ('heartbeat', 'servo'):
            print(stamp[11:], event, *fields.values(), flush=True)

def serial_ports(stack, cfg):
    import serial
    return {k: stack.enter_context(serial.Serial(cfg['uart_'+k.lower()], 115200,
             timeout=0, write_timeout=.05, exclusive=True)) for k in 'AC'}

def main():
    cfg = json.loads((BASE / 'config.json').read_text())
    logs = BASE / 'logs'
    logs.mkdir(exist_ok=True)
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    print('조이스틱을 중앙에 두세요.')
    with ExitStack() as stack:
        spi = open_spi(stack)
        if sys.argv[1:] == ['--adc-test']:
            return measure(spi, cfg, logs / f'adc_{stamp}.csv')
        if len(sys.argv) > 1:
            raise SystemExit('실행 옵션 확인')
        file = stack.enter_context((logs / f'live_{stamp}.csv').open('x', newline=''))
        log = Log(file)
        ports = serial_ports(stack, cfg)
        servo = Servo(stack, cfg)
        board = Board(stack, servo, cfg['rgb_common_anode'])
        gate = Gate(cfg, board, ports, log, BASE / 'calibration.json')
        stick = Stick(cfg)
        try:
            for now, raw in samples(spi, cfg):
                if raw in ((0, 0, 0), (4095, 4095, 4095)):
                    raise OSError('ADC 연결 확인')
                angle, event = stick.update(now, raw)
                gate.step(now, stick.filtered, angle, event, stick.center is not None)
        except Exception as exc:
            gate.fault(str(exc))
            raise
        finally:
            board.off()
            log('shutdown', state=gate.state.name)

def terminate(*_):
    raise SystemExit(0)

if __name__ == '__main__':
    signal.signal(signal.SIGTERM, terminate)
    signal.signal(signal.SIGHUP, terminate)
    try:
        main()
    except KeyboardInterrupt:
        print('종료')
