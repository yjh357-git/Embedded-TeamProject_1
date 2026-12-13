from pathlib import Path
from queue import SimpleQueue
from threading import Event, Lock, Thread
import os
import time

SW = 22
LEDS = (17, 27, 23)

def open_spi(stack):
    import spidev
    spi = spidev.SpiDev()
    spi.open(0, 0)
    stack.callback(spi.close)
    spi.mode = 0
    spi.max_speed_hz = 500_000
    return spi

def gpio_path():
    import gpiod
    for path in sorted(Path('/dev').glob('gpiochip*')):
        with gpiod.Chip(str(path)) as chip:
            if 'rp1' in chip.get_info().label.lower():
                return str(path)
    raise RuntimeError('RP1 GPIO를 찾지 못함. gpiodetect 및 gpio 그룹 확인')

def pwm_path(name):
    root = Path('/sys/class/pwm')
    candidates = [p for p in root.glob('pwmchip*') if '98000.pwm' in str(p.resolve())]
    if name != 'auto' and name.startswith('pwmchip') and name[7:].isdigit():
        p = root / name
        if p.exists() and '9c000.pwm' not in str(p.resolve()):
            return p
    if name == 'auto' and len(candidates) == 1:
        return candidates[0]
    raise RuntimeError('PWM0 식별 실패. ls -l /sys/class/pwm 과 GPIO12 핀 설정 확인')

class Servo:
    def __init__(self, stack, cfg):
        self.chip = pwm_path(cfg['pwmchip'])
        self.channel = self.chip / 'pwm0'
        print('PWM:', self.chip, self.chip.resolve())
        (self.chip / 'export').write_text('0')
        stack.callback((self.chip / 'unexport').write_text, '0')
        for _ in range(100):
            if os.access(self.channel / 'enable', os.W_OK):
                break
            time.sleep(.01)
        self.enabled = False
        self.write('enable', 0)
        self.write('period', 20_000_000)
        self.write('duty_cycle', 0)
        stack.callback(self.off)

    def write(self, name, value):
        (self.channel / name).write_text(str(value))

    def pulse(self, us):
        if not 1100 <= us <= 1900:
            raise ValueError('허용 펄스폭 초과')
        self.write('duty_cycle', int(us) * 1000)
        if not self.enabled:
            self.write('enable', 1)
            self.enabled = True

    def off(self):
        try:
            self.write('duty_cycle', 0)
        finally:
            self.write('enable', 0)
            self.enabled = False

class Board:
    def __init__(self, stack, servo=None, common_anode=False):
        import gpiod
        from gpiod.line import Bias, Direction, Edge, Value
        self.servo = servo
        self.lock = Lock()
        self.blocked = False
        self.events = SimpleQueue()
        self.quit = Event()
        self.last_led = None
        self.Value = Value
        path = gpio_path()
        print('GPIO:', path)
        self.led = stack.enter_context(gpiod.request_lines(path, consumer='gate-led',
            config={LEDS: gpiod.LineSettings(direction=Direction.OUTPUT,
                           active_low=common_anode, output_value=Value.INACTIVE)}))
        self.sw = stack.enter_context(gpiod.request_lines(path, consumer='gate-stop',
            config={SW: gpiod.LineSettings(direction=Direction.INPUT, bias=Bias.PULL_UP,
                                           edge_detection=Edge.BOTH)}))
        self.thread = Thread(target=self.watch, daemon=True)
        self.thread.start()
        stack.callback(self.close)

    def lights(self, rgb):
        if rgb != self.last_led:
            self.led.set_values({pin: self.Value(int(on)) for pin, on in zip(LEDS, rgb)})
            self.last_led = rgb

    def press(self, stamp):
        with self.lock:
            self.blocked = True
            active = bool(self.servo and self.servo.enabled)
            if self.servo:
                self.servo.off()
            stopped = time.monotonic()
        self.events.put(('press', stamp, stopped, active))

    def watch(self):
        from gpiod import EdgeEvent
        try:
            down = self.sw.get_value(SW) == self.Value.INACTIVE
            if down:
                self.press(time.monotonic())
            release_at = None
            while not self.quit.is_set():
                if self.sw.wait_edge_events(.005):
                    for e in self.sw.read_edge_events():
                        t = e.timestamp_ns / 1e9
                        if e.event_type == EdgeEvent.Type.FALLING_EDGE:
                            release_at = None
                            if not down:
                                down = True
                                self.press(t)
                        elif down:
                            release_at = t
                if down and self.sw.get_value(SW) == self.Value.ACTIVE:
                    if release_at is None:
                        release_at = time.monotonic()
                    if time.monotonic() - release_at >= .030:
                        down = False
                        self.events.put(('release', release_at, 0, False))
                        release_at = None
                elif down:
                    release_at = None
                elif self.sw.get_value(SW) == self.Value.INACTIVE:
                    down = True
                    self.press(time.monotonic())
        except Exception as exc:
            with self.lock:
                self.blocked = True
            self.events.put(('error', exc, 0, False))

    def pulse(self, us):
        with self.lock:
            if self.blocked or self.sw.get_value(SW) == self.Value.INACTIVE:
                return False
            self.servo.pulse(us)
            return True

    def off(self):
        with self.lock:
            if self.servo:
                self.servo.off()

    def reset(self):
        with self.lock:
            if self.sw.get_value(SW) == self.Value.INACTIVE or not self.events.empty():
                return False
            self.blocked = False
            return True

    def close(self):
        self.quit.set()
        self.thread.join()
        self.off()
        self.lights((0, 0, 0))
