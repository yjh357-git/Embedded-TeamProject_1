import struct
from enum import IntEnum
from typing import NamedTuple

class Type(IntEnum):
    REQ_CLASSIFY = 1
    RESULT = 2
    GESTURE = 3
    CAL_SET = 4
    CAL_COEF = 5
    STATUS = 6
    EVENT = 7
    HEARTBEAT = 14
    ACK = 15
    NACK = 16

class State(IntEnum):
    INIT = 0
    CALIB = 1
    IDLE = 2
    READY = 3
    WAIT_RESULT = 4
    SORTING = 5
    MANUAL = 6
    FAULT = 7

class Gesture(IntEnum):
    IDLE = 0
    SHAKE = 1
    CIRCLE = 2
    TAP = 3

EMPTY, UNKNOWN = 254, 255
HEADER = b'\xaa\x55'
FORMATS = {
    Type.REQ_CLASSIFY: '>BH', Type.RESULT: '>BBH', Type.GESTURE: '>BB',
    Type.CAL_SET: '>H', Type.CAL_COEF: '>ii', Type.STATUS: '>BbH',
    Type.EVENT: '>BBBH', Type.HEARTBEAT: '>H', Type.ACK: '>B', Type.NACK: '>B',
}

class Frame(NamedTuple):
    kind: Type
    seq: int
    data: tuple

def encode(kind, seq, *data):
    payload = struct.pack(FORMATS[kind], *data)
    body = bytes([len(payload) + 2, kind, seq]) + payload
    return HEADER + body + bytes([sum(body) & 255])

class Parser:
    def __init__(self):
        self.buf = bytearray()
        self.discarded = 0

    def feed(self, chunk):
        self.buf.extend(chunk)
        frames, errors = [], []
        b = self.buf
        while len(b) >= 2:
            pos = b.find(HEADER)
            if pos < 0:
                pos = len(b) - int(b[-1] == 0xaa)
            self.discarded += pos
            del b[:pos]
            if len(b) < 5:
                break
            length, kind, seq = b[2:5]
            if kind not in FORMATS or length != 2 + struct.calcsize(FORMATS[kind]):
                errors.append((seq, 'type_length'))
                del b[0]
                continue
            total = length + 4
            if len(b) < total:
                break
            if (sum(b[2:total-1]) & 255) != b[total-1]:
                errors.append((seq, 'checksum'))
                del b[0]
                continue
            data = struct.unpack(FORMATS[kind], b[5:total-1])
            frames.append(Frame(Type(kind), seq, data))
            del b[:total]
        return frames, errors
