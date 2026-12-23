"""Trainer Link v1.3 in Python: see protocol/SPEC.md.

Used by fakebridge.py, fakegame.py and the tests. Keep it in step with
protocol/trainer_link.h; the vectors in protocol/vectors check both.
"""
import struct
from dataclasses import dataclass, field

MAJOR, MINOR = 1, 3
TCP_PORT = 36900
UDP_PORT = 36901
MAX_PAYLOAD = 2048
MAX_STRING = 32
MAX_CHARS = 62
MAX_WILL = 20
MAX_MENU_ITEMS = 16

HELLO, HELLO_ACK, PING, PONG = 0x01, 0x02, 0x03, 0x04
BRIDGE_STATE, GATT_TABLE = 0x10, 0x11
READ, WRITE, SUBSCRIBE, RESULT = 0x20, 0x21, 0x22, 0x2F
NOTIFY = 0x30
INPUT, DISPLAY, LAST_WILL, MENU = 0x40, 0x41, 0x42, 0x43
FORM = 0x44  # since 1.2
CHOICE = 0x45  # since 1.3
FORM_STRAVA_APP, FORM_STRAVA_SIGN_IN = 1, 2
MAX_FORM_FIELDS = 4

SCANNING, CONNECTING, DISCOVERING, READY, RELEASED = range(5)
STATE_NAMES = ["scanning", "connecting", "discovering", "ready", "released"]

OK, NOT_READY, BAD_HANDLE, BLE_ERROR, TIMEOUT, NOT_SUPPORTED, MALFORMED = range(7)
STATUS_NAMES = ["ok", "not ready", "bad handle", "Bluetooth error", "timeout", "not supported", "malformed"]

PROP_READ, PROP_WRITE_NR, PROP_WRITE, PROP_NOTIFY, PROP_INDICATE = 0x01, 0x02, 0x04, 0x08, 0x10

SHIFT_UP, SHIFT_DOWN, PAUSE = 1, 2, 3
MENU_BACK, MENU_CHOOSE, MENU_ACTION, MENU_LESS, MENU_MORE, MENU_FOCUS = 4, 5, 6, 7, 8, 9  # since 1.1
CHOICE_PICK = 10  # since 1.3
INPUT_NAMES = {1: "shift up", 2: "shift down", 3: "pause", 4: "menu back", 5: "menu choose", 6: "menu action",
               7: "menu less", 8: "menu more", 9: "menu focus", 10: "choice pick"}
MENU_NONE, MENU_LIST, MENU_CARDS, MENU_VALUE, MENU_SUMMARY, MENU_GRID = range(6)
MENU_LAYOUT_NAMES = ["none", "list", "cards", "value", "summary", "grid"]
MENU_HAS_BACK = 0x01
CHOICE_OPEN = 0x01
SIDE_NONE, SIDE_LEFT, SIDE_RIGHT = range(3)
MENU_NO_SELECTION = 0xFF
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


def input_event(event: int, counter: int, value=None, menu_id=None) -> bytes:
    """Two bytes for a shift or pause; four for a menu event (1.1) or a choice pick (1.3)."""
    if value is None and menu_id is None:
        return bytes([event, counter & 0xFF])
    return bytes([event, counter & 0xFF, value or 0, menu_id or 0])


def parse_input(p: bytes):
    """(event, counter, value, menu or choice id); the last two are 0 if absent."""
    if len(p) < 2:
        raise ProtocolError("short INPUT")
    return p[0], p[1], p[2] if len(p) > 2 else 0, p[3] if len(p) > 3 else 0


@dataclass
class Menu:
    """What the bridge shows while the game is in a menu (1.1)."""
    id: int = 0
    layout: int = MENU_NONE
    selected: int = MENU_NO_SELECTION
    flags: int = 0
    title: str = ""
    action: str = ""
    items: list = field(default_factory=list)  # (label, detail) pairs

    def pack(self) -> bytes:
        if len(self.items) > MAX_MENU_ITEMS:
            raise ProtocolError("too many menu items")
        out = bytes([self.id, self.layout, self.selected, self.flags, len(self.items)])
        out += _string(self.title) + _string(self.action)
        for label, detail in self.items:
            out += _string(label) + _string(detail)
        return out

    @classmethod
    def unpack(cls, p: bytes):
        if len(p) < 7 or p[4] > MAX_MENU_ITEMS:
            raise ProtocolError("bad MENU")
        at = 5

        def take():
            nonlocal at
            s = _read_string(p, at)
            at += 1 + p[at]
            return s

        title, action = take(), take()
        items = [(take(), take()) for _ in range(p[4])]
        return cls(p[0], p[1], p[2], p[3], title, action, items)


@dataclass
class Choice:
    """Two ways to go, coming up on the ride (1.3)."""
    id: int = 0
    flags: int = 0
    current: int = SIDE_NONE
    title: str = ""
    left: str = ""
    right: str = ""

    def pack(self) -> bytes:
        return bytes([self.id, self.flags, self.current]) + _string(self.title) + _string(self.left) + _string(self.right)

    @classmethod
    def unpack(cls, p: bytes):
        if len(p) < 6:
            raise ProtocolError("short CHOICE")
        at, strings = 3, []
        for _ in range(3):
            strings.append(_read_string(p, at))
            at += 1 + p[at]
        return cls(p[0], p[1], p[2], *strings)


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


def form(kind: int, fields) -> bytes:
    """A form the rider sent from a page the bridge serves (1.2)."""
    if len(fields) > MAX_FORM_FIELDS:
        raise ProtocolError("too many form fields")
    out = bytes([kind, len(fields)])
    for f in fields:
        b = f.encode("utf-8")
        if len(b) > 255:
            raise ProtocolError("form field too long")
        out += bytes([len(b)]) + b
    return out


def parse_form(p: bytes):
    if len(p) < 2 or p[1] > MAX_FORM_FIELDS:
        raise ProtocolError("bad FORM")
    at, fields = 2, []
    for _ in range(p[1]):
        if at >= len(p) or at + 1 + p[at] > len(p):
            raise ProtocolError("FORM field runs past the payload")
        fields.append(p[at + 1 : at + 1 + p[at]].decode("utf-8", "replace"))
        at += 1 + p[at]
    return p[0], fields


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
