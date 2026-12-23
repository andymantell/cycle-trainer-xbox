#!/usr/bin/env python3
"""A stand-in for the handlebar bridge with a smart trainer attached, for
building and testing the game with no hardware.

    python3 tools/fakebridge.py            # serve on 36900, answer probes on 36901
    python3 tools/fakebridge.py --port 37000 --no-discovery

It serves a made-up trainer: FTMS, cycling power and heart rate, with a
rider whose power follows what the game asks for. The characteristic table
is a guess at a Zwift Hub's until the real bridge has read one.

Keys (type then Enter): u shift up, d shift down, p pause; in a menu the
game sent: back, c <item> to choose, ok for its button, - and +; drop to lose the
trainer for a few seconds, release / attach to release it and take it back,
w <watts> to set the rider's own effort, q to quit.
"""
import argparse
import asyncio
import math
import struct
import sys

import trainerlink as tl

FIRMWARE = (0, 1, 0)
NAME = "Fake bridge"
TRAINER_NAME = "Fake Hub"
TRAINER_ADDRESS = "FA:CE:00:00:00:01"

# FTMS features: cadence, heart rate and power measured; resistance, power
# and simulation targets, spin down.
FEATURE = struct.pack("<II", (1 << 1) | (1 << 10) | (1 << 14), (1 << 2) | (1 << 3) | (1 << 13) | (1 << 15))
RESISTANCE_RANGE = struct.pack("<hhH", 0, 1000, 10)  # 0 to 100.0 in steps of 1.0
POWER_RANGE = struct.pack("<hhH", 0, 2000, 1)

TABLE = [
    tl.Char("1826", "2acc", tl.PROP_READ),
    tl.Char("1826", "2ad2", tl.PROP_NOTIFY),
    tl.Char("1826", "2ad9", tl.PROP_WRITE | tl.PROP_INDICATE),
    tl.Char("1826", "2ada", tl.PROP_NOTIFY),
    tl.Char("1826", "2ad6", tl.PROP_READ),
    tl.Char("1826", "2ad8", tl.PROP_READ),
    tl.Char("1818", "2a63", tl.PROP_NOTIFY),
    tl.Char("1818", "2a65", tl.PROP_READ),
    tl.Char("180d", "2a37", tl.PROP_NOTIFY),
    tl.Char("180a", "2a29", tl.PROP_READ),
]
H_FEATURE, H_BIKE, H_CONTROL, H_STATUS, H_RES_RANGE, H_POWER_RANGE, H_CP, H_CP_FEATURE, H_HR, H_MAKER = range(10)
READS = {
    H_FEATURE: FEATURE,
    H_RES_RANGE: RESISTANCE_RANGE,
    H_POWER_RANGE: POWER_RANGE,
    H_CP_FEATURE: bytes(4),
    H_MAKER: b"Fake",
}


class Rider:
    """Power, cadence and heart rate that respond to what the trainer is
    asked for, roughly as a person would."""

    def __init__(self):
        self.effort = 150.0  # W the rider would hold on the flat
        self.mode = "idle"  # idle, sim, erg, resistance
        self.grade = 0.0  # %
        self.target = 0  # W
        self.level = 0.0  # 0..100
        self.power = 0.0
        self.cadence = 0.0
        self.hr = 95.0
        self.t = 0.0

    def wanted(self) -> float:
        if self.mode == "erg":
            return float(self.target)
        if self.mode == "resistance":
            return 80 + self.level * 3
        # Simulation: people push harder uphill and ease off downhill.
        return max(0.0, self.effort * (1 + 0.07 * self.grade))

    def step(self, dt: float):
        self.t += dt
        wobble = 1 + 0.04 * math.sin(self.t * 1.7) + 0.02 * math.sin(self.t * 5.3)
        self.power += (self.wanted() * wobble - self.power) * min(1.0, dt * 1.5)
        wanted_cadence = 0.0 if self.power < 5 else max(55.0, 88 - 2.0 * max(0.0, self.grade))
        self.cadence += (wanted_cadence - self.cadence) * min(1.0, dt * 2)
        self.hr += (95 + self.power * 0.28 - self.hr) * min(1.0, dt * 0.05)

    def bike_data(self) -> bytes:
        speed_kmh = 3.6 * (self.power / 6.0) ** 0.5 if self.power > 0 else 0.0
        # Flags: speed (bit 0 clear), cadence (bit 2), power (bit 6), heart rate (bit 9).
        return struct.pack(
            "<HHHhB", 0x0244, int(speed_kmh * 100), int(self.cadence * 2), int(self.power), int(self.hr)
        )

    def cycling_power(self) -> bytes:
        return struct.pack("<Hh", 0, int(self.power))

    def heart_rate(self) -> bytes:
        return bytes([0, int(self.hr)])


class FakeBridge:
    def __init__(self, port=tl.TCP_PORT, discovery=True, udp_port=tl.UDP_PORT, quiet=False, data_hz=4.0):
        self.port, self.discovery, self.udp_port, self.quiet, self.data_hz = port, discovery, udp_port, quiet, data_hz
        self.rider = Rider()
        self.state = tl.READY
        self.writer = None  # the one client
        self.said_hello = False
        self.subscribed = set()
        self.will = None  # (handle, value)
        self.has_control = False
        self.input_counter = 0
        self.display = None
        self.menu = None  # the last MENU from the game
        self.choice = None  # the CHOICE open now
        self.wills_done = []  # for tests: wills carried out
        self.server = None
        self.udp = None
        self.tasks = []

    def log(self, *a):
        if not self.quiet:
            print("[bridge]", *a, flush=True)

    # --- lifecycle ---

    async def start(self):
        self.server = await asyncio.start_server(self.on_client, "0.0.0.0", self.port)
        self.port = self.server.sockets[0].getsockname()[1]
        if self.discovery:
            loop = asyncio.get_running_loop()
            self.udp, _ = await loop.create_datagram_endpoint(
                lambda: _Probe(self), local_addr=("0.0.0.0", self.udp_port), allow_broadcast=True
            )
            self.udp_port = self.udp.get_extra_info("sockname")[1]
        self.tasks.append(asyncio.ensure_future(self.run_trainer()))
        self.log(f"listening on {self.port}" + (f", probes on {self.udp_port}" if self.discovery else ""))

    async def stop(self):
        for t in self.tasks:
            t.cancel()
        if self.udp:
            self.udp.close()
        if self.writer:
            self.writer.close()
        self.server.close()
        await self.server.wait_closed()

    # --- sending ---

    def send(self, type_, payload=b"", seq=0):
        if self.writer and not self.writer.is_closing():
            self.writer.write(tl.frame(type_, seq, payload))

    def send_state(self):
        if not self.said_hello:
            return
        ready = self.state == tl.READY
        scanning = self.state == tl.SCANNING or self.state == tl.RELEASED
        self.send(
            tl.BRIDGE_STATE,
            tl.bridge_state(
                self.state, 0 if scanning else -58, "" if scanning else TRAINER_ADDRESS, "" if scanning else TRAINER_NAME
            ),
        )
        if ready:
            self.send(tl.GATT_TABLE, tl.gatt_table(TABLE))

    def set_state(self, state):
        if state == self.state:
            return
        self.state = state
        if state != tl.READY:  # the trainer went: nothing survives
            self.subscribed.clear()
            self.will = None
            self.has_control = False
            self.rider.mode = "idle"
        self.log("trainer:", tl.STATE_NAMES[state])
        self.send_state()

    def notify(self, handle, value):
        if handle in self.subscribed and self.state == tl.READY:
            self.send(tl.NOTIFY, tl.notify(handle, value))

    def press(self, event, value=None):
        """A touch. Menu events (4 to 9) carry a value and the id of the
        menu on show, and go only to a game that has sent a MENU; a choice
        pick (10) likewise, with the open CHOICE's id."""
        self.input_counter = (self.input_counter + 1) & 0xFF
        if event == tl.CHOICE_PICK:
            if self.choice is not None:
                self.send(tl.INPUT, tl.input_event(event, self.input_counter, value or 0, self.choice.id))
        elif event >= tl.MENU_BACK:
            if self.menu is None:
                return
            self.send(tl.INPUT, tl.input_event(event, self.input_counter, value or 0, self.menu.id))
        else:
            self.send(tl.INPUT, tl.input_event(event, self.input_counter))

    # --- the trainer ---

    async def run_trainer(self):
        dt = 1.0 / self.data_hz
        while True:
            await asyncio.sleep(dt)
            self.rider.step(dt)
            self.notify(H_BIKE, self.rider.bike_data())
            self.notify(H_CP, self.rider.cycling_power())
            self.notify(H_HR, self.rider.heart_rate())

    async def drop_trainer(self, seconds=3.0):
        self.set_state(tl.SCANNING)
        await asyncio.sleep(seconds)
        for s in (tl.CONNECTING, tl.DISCOVERING, tl.READY):
            self.set_state(s)
            await asyncio.sleep(0.05)

    def control_point(self, value: bytes) -> bytes:
        """What the trainer indicates back for a control point write."""
        r, op = self.rider, value[0] if value else 0xFF
        ok, fail_control = 1, 5
        if op == 0x00:  # request control
            self.has_control = True
        elif op == 0x01:  # reset
            self.has_control = False
            r.mode, r.grade, r.target, r.level = "idle", 0.0, 0, 0.0
        elif not self.has_control:
            return bytes([0x80, op, fail_control])
        elif op == 0x04 and len(value) >= 2:  # resistance, 0.1 units
            raw = struct.unpack_from("<h", value, 1)[0] if len(value) >= 3 else value[1]
            r.mode, r.level = "resistance", raw / 10.0
        elif op == 0x05 and len(value) >= 3:  # target power
            r.mode, r.target = "erg", struct.unpack_from("<h", value, 1)[0]
        elif op == 0x07:  # start or resume
            pass
        elif op == 0x11 and len(value) >= 7:  # simulation: wind, grade 0.01 %, crr, cw
            r.mode, r.grade = "sim", struct.unpack_from("<h", value, 3)[0] / 100.0
        else:
            return bytes([0x80, op, 2])  # not supported
        return bytes([0x80, op, ok])

    # --- the client ---

    async def on_client(self, reader, writer):
        if self.writer:  # a new client replaces the old
            self.log("new client: dropping the old one")
            self.writer.close()
            self.client_gone()
        self.writer = writer
        self.said_hello = False
        self.log("client connected from", writer.get_extra_info("peername")[0])
        parser = tl.Parser()
        last_heard = asyncio.get_running_loop().time()
        try:
            while True:
                try:
                    data = await asyncio.wait_for(reader.read(4096), 1.0)
                except asyncio.TimeoutError:
                    if writer is not self.writer:
                        return
                    if asyncio.get_running_loop().time() - last_heard > 4.0:
                        self.log("client silent for 4 s: closing")
                        break
                    self.send(tl.PING)
                    continue
                if not data:
                    break
                last_heard = asyncio.get_running_loop().time()
                for type_, seq, payload in parser.feed(data):
                    self.on_message(type_, seq, payload)
                await writer.drain()
        except (tl.ProtocolError, ConnectionError) as e:
            self.log("closing:", e)
        if writer is self.writer:
            self.client_gone()
            self.writer = None
        writer.close()

    def client_gone(self):
        self.log("client gone")
        if self.will and self.state == tl.READY:
            handle, value = self.will
            self.log(f"carrying out last will: write {value.hex()} to handle {handle}")
            if handle == H_CONTROL:
                self.control_point(value)
            self.wills_done.append((handle, value))
        self.will = None
        self.subscribed.clear()
        self.said_hello = False
        self.display = None
        self.menu = None
        self.choice = None

    def on_message(self, type_, seq, p):
        if type_ == tl.HELLO:
            major, minor, name = tl.parse_hello(p)
            ok = major == tl.MAJOR
            self.send(tl.HELLO_ACK, tl.hello_ack(0 if ok else 1, FIRMWARE, NAME))
            self.log(f"hello from {name!r}, protocol {major}.{minor}" + ("" if ok else ": refused"))
            if not ok:
                self.writer.close()
                return
            self.said_hello = True
            self.send_state()
            return
        if not self.said_hello:
            return
        if type_ == tl.PING:
            self.send(tl.PONG, seq=seq)
        elif type_ in (tl.READ, tl.WRITE, tl.SUBSCRIBE, tl.LAST_WILL):
            self.send(tl.RESULT, self.request(type_, p), seq)
        elif type_ == tl.MENU:
            self.on_menu(p)
        elif type_ == tl.CHOICE:
            self.on_choice(p)
        elif type_ == tl.DISPLAY:
            self.display = tl.Display.unpack(p)
            d = self.display
            if d.screen == tl.SCREEN_RIDING:
                self.menu = None  # riding clears the menu
            else:
                self.choice = None  # and anything else a choice
            self.log(
                f"display: {['menu', 'riding', 'paused', 'finished'][d.screen % 4]}, gear {d.gear}/{d.gear_count}, "
                f"grade {d.grade_tenths / 10:.1f}%, target {d.target_watts} W, {d.elapsed_s} s, {d.distance_m} m"
            )

    def on_menu(self, p):
        if self.display is not None and self.display.screen == tl.SCREEN_RIDING:
            return  # ignored while riding
        self.menu = m = tl.Menu.unpack(p)
        self.log(f"menu {m.id} ({tl.MENU_LAYOUT_NAMES[m.layout] if m.layout < 6 else m.layout}): {m.title!r}"
                 + (f", button {m.action!r}" if m.action else "") + (", back" if m.flags & tl.MENU_HAS_BACK else ""))
        for i, (label, detail) in enumerate(m.items):
            self.log(f"  {'>' if i == m.selected else ' '} {i}: {label}" + (f" ({detail})" if detail else ""))

    def on_choice(self, p):
        if self.display is None or self.display.screen != tl.SCREEN_RIDING:
            return  # only while riding
        c = tl.Choice.unpack(p)
        if not c.flags & tl.CHOICE_OPEN:
            if self.choice is not None:
                self.log(f"choice {self.choice.id} gone")
            self.choice = None
            return
        self.choice = c
        self.log(f"choice {c.id}: {c.title!r}, left {c.left!r}, right {c.right!r}, "
                 f"going {['neither', 'left', 'right'][c.current % 3]}")

    def request(self, type_, p) -> bytes:
        if not p:
            return tl.result(tl.MALFORMED)
        if self.state != tl.READY:
            return tl.result(tl.NOT_READY)
        handle = p[0]
        if handle >= len(TABLE):
            return tl.result(tl.BAD_HANDLE)
        props = TABLE[handle].props
        if type_ == tl.READ:
            if not props & tl.PROP_READ:
                return tl.result(tl.NOT_SUPPORTED)
            return tl.result(tl.OK, READS.get(handle, b""))
        if type_ == tl.SUBSCRIBE:
            if len(p) < 2:
                return tl.result(tl.MALFORMED)
            if not props & (tl.PROP_NOTIFY | tl.PROP_INDICATE):
                return tl.result(tl.NOT_SUPPORTED)
            (self.subscribed.add if p[1] else self.subscribed.discard)(handle)
            return tl.result(tl.OK)
        if type_ == tl.LAST_WILL:
            if len(p) - 1 > tl.MAX_WILL:
                return tl.result(tl.MALFORMED)
            if len(p) > 1 and not props & tl.PROP_WRITE:
                return tl.result(tl.NOT_SUPPORTED)
            self.will = (handle, bytes(p[1:])) if len(p) > 1 else None
            return tl.result(tl.OK)
        # WRITE
        if len(p) < 2:
            return tl.result(tl.MALFORMED)
        if not props & (tl.PROP_WRITE | tl.PROP_WRITE_NR):
            return tl.result(tl.NOT_SUPPORTED)
        if handle == H_CONTROL:
            reply = self.control_point(bytes(p[2:]))
            # The trainer's answer is an indication, after the write's result.
            asyncio.get_running_loop().call_soon(self.notify, H_CONTROL, reply)
        return tl.result(tl.OK)


class _Probe(asyncio.DatagramProtocol):
    def __init__(self, bridge):
        self.bridge = bridge

    def connection_made(self, transport):
        self.transport = transport

    def datagram_received(self, data, addr):
        if data[:5] == tl.PROBE:
            self.transport.sendto(tl.probe_reply(NAME, self.bridge.port), addr)


async def keys(bridge):
    loop = asyncio.get_running_loop()
    while True:
        line = (await loop.run_in_executor(None, sys.stdin.readline)).strip().split()
        if not line:
            continue
        cmd = line[0]
        if cmd == "u":
            bridge.press(tl.SHIFT_UP)
        elif cmd == "d":
            bridge.press(tl.SHIFT_DOWN)
        elif cmd == "p":
            bridge.press(tl.PAUSE)
        elif cmd == "back":
            bridge.press(tl.MENU_BACK)
        elif cmd == "c" and len(line) > 1:
            bridge.press(tl.MENU_CHOOSE, int(line[1]))
        elif cmd == "ok":
            bridge.press(tl.MENU_ACTION)
        elif cmd == "-":
            bridge.press(tl.MENU_LESS)
        elif cmd == "+":
            bridge.press(tl.MENU_MORE)
        elif cmd in ("left", "right"):
            bridge.press(tl.CHOICE_PICK, tl.SIDE_LEFT if cmd == "left" else tl.SIDE_RIGHT)
        elif cmd == "drop":
            asyncio.ensure_future(bridge.drop_trainer())
        elif cmd == "release":
            bridge.set_state(tl.RELEASED)
        elif cmd == "attach":
            bridge.set_state(tl.READY)
        elif cmd == "w" and len(line) > 1:
            bridge.rider.effort = float(line[1])
        elif cmd == "q":
            return
        else:
            print("keys: u d p drop release attach w <watts> q; menus: back, c <item>, ok, -, +; choices: left, right")


async def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=tl.TCP_PORT)
    ap.add_argument("--no-discovery", action="store_true", help="don't answer UDP probes")
    ap.add_argument("--hz", type=float, default=4.0, help="bike data notifications a second (a Hub sends 10)")
    args = ap.parse_args()
    bridge = FakeBridge(args.port, not args.no_discovery, data_hz=args.hz)
    await bridge.start()
    try:
        await keys(bridge)
    finally:
        await bridge.stop()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
