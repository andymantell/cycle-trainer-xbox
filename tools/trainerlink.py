"""Trainer Link v1.0 in Python: see protocol/SPEC.md.

Used by fakebridge.py, fakegame.py and the tests. Keep it in step with
protocol/trainer_link.h; the vectors in protocol/vectors check both.
"""
import struct
from dataclasses import dataclass, field

MAJOR, MINOR = 1, 0
TCP_PORT = 36900
UDP_PORT = 36901
MAX_PAYLOAD = 2048
MAX_STRING = 32
MAX_CHARS = 62
MAX_WILL = 20

HELLO, HELLO_ACK, PING, PONG = 0x01, 0x02, 0x03, 0x04
BRIDGE_STATE, GATT_TABLE = 0x10, 0x11
READ, WRITE, SUBSCRIBE, RESULT = 0x20, 0x21, 0x22, 0x2F
NOTIFY = 0x30
INPUT, DISPLAY, LAST_WILL = 0x40, 0x41, 0x42

SCANNING, CONNECTING, DISCOVERING, READY, RELEASED = range(5)
STATE_NAMES = ["scanning", "connecting", "discovering", "ready", "released"]

OK, NOT_READY, BAD_HANDLE, BLE_ERROR, TIMEOUT, NOT_SUPPORTED, MALFORMED = range(7)
STATUS_NAMES = ["ok", "not ready", "bad handle", "Bluetooth error", "timeout", "not supported", "malformed"]

PROP_READ, PROP_WRITE_NR, PROP_WRITE, PROP_NOTIFY, PROP_INDICATE = 0x01, 0x02, 0x04, 0x08, 0x10

SHIFT_UP, SHIFT_DOWN, PAUSE = 1, 2, 3
SCREEN_MENU, SCREEN_RIDING, SCREEN_PAUSED, SCREEN_FINISHED = range(4)
MODE_HILLS, MODE_ERG, MODE_RESISTANCE = range(3)

PROBE = b"TLNK?"
PROBE_REPLY = b"TLNK!"


class ProtocolError(Exception):
    pass


def uuid_bytes(u: str) -> bytes:
    """'2ad2' or a full UUID string to 16 bytes, in text order."""
    u = u.lower().replace("-", "")
    if len(u) == 4:
        u = "0000" + u + "00001000800000805f9b34fb"
    if len(u) != 32:
        raise ValueError("not a UUID: " + u)
    return bytes.fromhex(u)


def uuid_text(b: bytes) -> str:
    """16 bytes to text: the short form for a Bluetooth base UUID."""
    h = b.hex()
    if h.startswith("0000") and h.endswith("00001000800000805f9b34fb"):
        return h[4:8]
    return f"{h[0:8]}-{h[8:12]}-{h[12:16]}-{h[16:20]}-{h[20:32]}"


def _string(s: str) -> bytes:
    b = s.encode("utf-8")[:MAX_STRING]
    return bytes([len(b)]) + b


def _read_string(p: bytes, at: int) -> str:
    if at >= len(p) or at + 1 + p[at] > len(p):
        raise ProtocolError("string runs past the payload")
    return p[at + 1 : at + 1 + p[at]].decode("utf-8", "replace")


def frame(type_: int, seq: int = 0, payload: bytes = b"") -> bytes:
    if len(payload) > MAX_PAYLOAD:
        raise ProtocolError("payload too long")
    return struct.pack("<HBB", len(payload), type_, seq) + payload


class Parser:
    """Feed it bytes; it hands back whole (type, seq, payload) frames."""

    def __init__(self):
        self.buf = b""

    def feed(self, data: bytes):
        self.buf += data
        out = []
        while len(self.buf) >= 4:
            length, type_, seq = struct.unpack_from("<HBB", self.buf)
            if length > MAX_PAYLOAD:
                raise ProtocolError("length over the limit")
            if len(self.buf) < 4 + length:
                break
            out.append((type_, seq, self.buf[4 : 4 + length]))
            self.buf = self.buf[4 + length :]
        return out


# --- payloads -------------------------------------------------------------


def hello(name: str, major=MAJOR, minor=MINOR) -> bytes:
    return bytes([major, minor]) + _string(name)


def parse_hello(p: bytes):
    if len(p) < 3:
        raise ProtocolError("short HELLO")
    return p[0], p[1], _read_string(p, 2)


def hello_ack(status: int, fw=(0, 0, 0), name="", major=MAJOR, minor=MINOR) -> bytes:
    return bytes([major, minor, status, *fw]) + _string(name)


def parse_hello_ack(p: bytes):
    if len(p) < 7:
        raise ProtocolError("short HELLO_ACK")
    return {"major": p[0], "minor": p[1], "status": p[2], "fw": tuple(p[3:6]), "name": _read_string(p, 6)}


def address_bytes(addr: str) -> bytes:
    return bytes.fromhex(addr.replace(":", "")) if addr else bytes(6)


def bridge_state(state: int, rssi: int = 0, address: str = "", name: str = "") -> bytes:
    return struct.pack("<Bb", state, rssi) + address_bytes(address) + _string(name)


def parse_bridge_state(p: bytes):
    if len(p) < 9:
        raise ProtocolError("short BRIDGE_STATE")
    state, rssi = struct.unpack_from("<Bb", p)
    addr = ":".join(f"{b:02X}" for b in p[2:8]) if any(p[2:8]) else ""
    return {"state": state, "rssi": rssi, "address": addr, "name": _read_string(p, 8)}


@dataclass
class Char:
    service: str  # short or full UUID text
    uuid: str
    props: int


def gatt_table(chars) -> bytes:
    if len(chars) > MAX_CHARS:
        raise ProtocolError("too many characteristics")
    out = bytes([len(chars)])
    for c in chars:
        out += uuid_bytes(c.service) + uuid_bytes(c.uuid) + bytes([c.props])
    return out


def parse_gatt_table(p: bytes):
    if not p or len(p) < 1 + 33 * p[0]:
        raise ProtocolError("short GATT_TABLE")
    return [
        Char(uuid_text(p[1 + 33 * i : 17 + 33 * i]), uuid_text(p[17 + 33 * i : 33 + 33 * i]), p[33 + 33 * i])
        for i in range(p[0])
    ]


def read(handle: int) -> bytes:
    return bytes([handle])


def write(handle: int, value: bytes, with_response: bool = True) -> bytes:
    return bytes([handle, 1 if with_response else 0]) + value


def subscribe(handle: int, on: bool = True) -> bytes:
    return bytes([handle, 1 if on else 0])


def result(status: int, value: bytes = b"") -> bytes:
    return bytes([status]) + value


def notify(handle: int, value: bytes) -> bytes:
    return bytes([handle]) + value


def input_event(event: int, counter: int) -> bytes:
    return bytes([event, counter & 0xFF])


@dataclass
class Display:
    screen: int = SCREEN_MENU
    gear: int = 0
    gear_count: int = 0
    mode: int = MODE_HILLS
    target_watts: int = 0
    grade_tenths: int = 0
    elapsed_s: int = 0
    distance_m: int = 0

    FORMAT = "<BBBBHhII"

    def pack(self) -> bytes:
        return struct.pack(
            self.FORMAT, self.screen, self.gear, self.gear_count, self.mode,
            self.target_watts, self.grade_tenths, self.elapsed_s, self.distance_m,
        )

    @classmethod
    def unpack(cls, p: bytes):
        if len(p) < 16:
            raise ProtocolError("short DISPLAY")
        return cls(*struct.unpack_from(cls.FORMAT, p))


def last_will(handle: int, value: bytes = b"") -> bytes:
    if len(value) > MAX_WILL:
        raise ProtocolError("will too long")
    return bytes([handle]) + value


def probe(major=MAJOR) -> bytes:
    return PROBE + bytes([major])


def probe_reply(name: str, port=TCP_PORT, major=MAJOR, minor=MINOR) -> bytes:
    return PROBE_REPLY + struct.pack("<BBH", major, minor, port) + _string(name)


def parse_probe_reply(p: bytes):
    if len(p) < 10 or p[:5] != PROBE_REPLY:
        raise ProtocolError("not a probe reply")
    major, minor, port = struct.unpack_from("<BBH", p, 5)
    return {"major": major, "minor": minor, "port": port, "name": _read_string(p, 9)}
