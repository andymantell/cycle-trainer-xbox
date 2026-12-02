#!/usr/bin/env python3
"""A stand-in for the game, for testing a bridge (the real ESP32, or
fakebridge.py) with no Xbox.

    python3 tools/fakegame.py                  # find the bridge by UDP probe
    python3 tools/fakegame.py 192.168.1.50     # or name it
    python3 tools/fakegame.py --grade 4        # ride a 4% hill
    python3 tools/fakegame.py --erg 180        # or hold 180 W
    python3 tools/fakegame.py --check          # run the conformance checks and exit

It says hello, prints the trainer's characteristic table, subscribes to bike
data, takes control, sets the grade (or power), leaves a last will that
resets the trainer, and then prints the rider's numbers. A shift on the
bridge's screen changes a twelve-speed virtual gear, which scales the grade
sent to the trainer, and the new gear goes back to the bridge's screen.
"""
import argparse
import asyncio
import socket
import struct
import sys
import time

import trainerlink as tl

GEARS, NEUTRAL = 12, 6
FTMS_CONTROL, FTMS_BIKE, FTMS_FEATURE = "2ad9", "2ad2", "2acc"


def discover(timeout=2.0, port=tl.UDP_PORT, target="255.255.255.255"):
    """The (address, tcp port, name) of the first bridge to answer, or None."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)
    s.settimeout(timeout)
    try:
        s.sendto(tl.probe(), (target, port))
        data, addr = s.recvfrom(256)
        r = tl.parse_probe_reply(data)
        return addr[0], r["port"], r["name"]
    except (socket.timeout, OSError, tl.ProtocolError):
        return None
    finally:
        s.close()


def parse_bike_data(b: bytes):
    """Speed km/h, cadence rpm, power W and heart rate from Indoor Bike
    Data, whichever of them the flags say are there."""
    if len(b) < 2:
        return {}
    flags, at, out = struct.unpack_from("<H", b)[0], 2, {}

    def take(fmt):
        nonlocal at
        size = struct.calcsize(fmt)
        if at + size > len(b):
            raise ValueError("bike data shorter than its flags claim")
        v = struct.unpack_from(fmt, b, at)[0]
        at += size
        return v

    if not flags & 0x001:
        out["speed"] = take("<H") / 100
    if flags & 0x002:
        take("<H")  # average speed
    if flags & 0x004:
        out["cadence"] = take("<H") / 2
    if flags & 0x008:
        take("<H")  # average cadence
    if flags & 0x010:
        at += 3  # total distance, 24 bits
    if flags & 0x020:
        take("<h")  # resistance level
    if flags & 0x040:
        out["power"] = take("<h")
    if flags & 0x080:
        take("<h")  # average power
    if flags & 0x100:
        at += 5  # energy
    if flags & 0x200:
        out["hr"] = take("<B")
    return out


class Link:
    """One connection to a bridge: requests with their replies, and the
    unsolicited messages handed to callbacks."""

    def __init__(self, quiet=False):
        self.quiet = quiet
        self.reader = self.writer = None
        self.seq = 0
        self.waiting = {}  # seq -> future
        self.table = []
        self.state = None
        self.ready = asyncio.Event()
        self.on_notify = lambda handle, value: None
        self.on_input = lambda event, counter: None
        self.on_menu_input = lambda event, counter, value, menu_id: None
        self.on_state = lambda state: None
        self.ack = None
        self.task = None
        self.closed = asyncio.Event()
        self.last_sent = time.monotonic()

    def log(self, *a):
        if not self.quiet:
            print("[game]", *a, flush=True)

    async def connect(self, host, port=tl.TCP_PORT, name="fakegame", major=tl.MAJOR):
        self.reader, self.writer = await asyncio.open_connection(host, port)
        self.send(tl.HELLO, tl.hello(name, major))
        got_ack = asyncio.get_running_loop().create_future()
        self.waiting["ack"] = got_ack
        self.task = asyncio.ensure_future(self.pump())
        self.ack = await asyncio.wait_for(got_ack, 5)
        return self.ack

    def send(self, type_, payload=b"", seq=0):
        self.writer.write(tl.frame(type_, seq, payload))
        self.last_sent = time.monotonic()

    async def request(self, type_, payload, timeout=5.0):
        self.seq = self.seq % 255 + 1
        fut = asyncio.get_running_loop().create_future()
        self.waiting[self.seq] = fut
        self.send(type_, payload, self.seq)
        try:
            return await asyncio.wait_for(fut, timeout)
        finally:
            self.waiting.pop(self.seq, None)

    async def pump(self):
        parser = tl.Parser()
        try:
            while True:
                try:
                    data = await asyncio.wait_for(self.reader.read(4096), 1.0)
                except asyncio.TimeoutError:
                    self.send(tl.PING)
                    continue
                if not data:
                    break
                if time.monotonic() - self.last_sent > 1.0:
                    self.send(tl.PING)
                for type_, seq, p in parser.feed(data):
                    self.on_message(type_, seq, p)
        except (ConnectionError, tl.ProtocolError) as e:
            self.log("link lost:", e)
        self.closed.set()
        for fut in self.waiting.values():
            if not fut.done():
                fut.set_exception(ConnectionError("link closed"))

    def on_message(self, type_, seq, p):
        if type_ == tl.HELLO_ACK:
            fut = self.waiting.pop("ack", None)
            if fut and not fut.done():
                fut.set_result(tl.parse_hello_ack(p))
        elif type_ == tl.PING:
            self.send(tl.PONG, seq=seq)
        elif type_ == tl.BRIDGE_STATE:
            self.state = tl.parse_bridge_state(p)
            if self.state["state"] != tl.READY:
                self.ready.clear()
                self.table = []
            self.on_state(self.state)
        elif type_ == tl.GATT_TABLE:
            self.table = tl.parse_gatt_table(p)
            self.ready.set()
        elif type_ == tl.RESULT:
            fut = self.waiting.get(seq)
            if fut and not fut.done():
                fut.set_result((p[0] if p else tl.MALFORMED, bytes(p[1:])))
        elif type_ == tl.NOTIFY and p:
            self.on_notify(p[0], bytes(p[1:]))
        elif type_ == tl.INPUT and len(p) >= 2:
            self.on_input(p[0], p[1])
            self.on_menu_input(*tl.parse_input(p))

    def handle(self, uuid):
        for i, c in enumerate(self.table):
            if c.uuid == uuid:
                return i
        return None

    async def close(self):
        if self.task:
            self.task.cancel()
        if self.writer:
            self.writer.close()


def print_table(link):
    names = {tl.PROP_READ: "read", tl.PROP_WRITE_NR: "write-no-reply", tl.PROP_WRITE: "write",
             tl.PROP_NOTIFY: "notify", tl.PROP_INDICATE: "indicate"}
    print(f"{len(link.table)} characteristics:")
    for i, c in enumerate(link.table):
        props = ", ".join(n for bit, n in names.items() if c.props & bit)
        print(f"  {i:2}  service {c.service}  char {c.uuid}  {props}")


def simulation(grade_pct: float, gear: int) -> bytes:
    """FTMS Set Indoor Bike Simulation: the grade scaled by the virtual
    gear, about 10% a gear either side of neutral."""
    factor = 1.1 ** (gear - NEUTRAL)
    grade = max(-40.0, min(40.0, grade_pct * factor if grade_pct > 0 else grade_pct / factor))
    return struct.pack("<BhhBB", 0x11, 0, int(round(grade * 100)), 40, 51)


async def start_ride(link, args, gear):
    """Subscribe, take control, set the load and the last will. True if
    the trainer took it all."""
    control, bike = link.handle(FTMS_CONTROL), link.handle(FTMS_BIKE)
    if control is None or bike is None:
        link.log("this trainer has no FTMS control point or bike data")
        return False
    for h in (control, bike):
        status, _ = await link.request(tl.SUBSCRIBE, tl.subscribe(h))
        if status != tl.OK:
            link.log(f"subscribe to handle {h}:", tl.STATUS_NAMES[status])
            return False
    load = struct.pack("<Bh", 0x05, args.erg) if args.erg else simulation(args.grade, gear)
    for what, value in (("request control", bytes([0x00])), ("set load", load)):
        status, _ = await link.request(tl.WRITE, tl.write(control, value))
        if status != tl.OK:
            link.log(f"{what}:", tl.STATUS_NAMES[status])
            return False
    await link.request(tl.LAST_WILL, tl.last_will(control, bytes([0x01])))  # reset if we vanish
    return True


async def ride(link, args):
    gear = NEUTRAL
    began = time.monotonic()
    latest = {}
    metres = 0.0
    link.on_notify = lambda h, v: latest.update(parse_bike_data(v)) if h == link.handle(FTMS_BIKE) else link.log(
        f"notify handle {h}: {v.hex()}")
    link.on_state = lambda s: link.log("trainer:", tl.STATE_NAMES[s["state"]], s["name"], s["address"])
    shifts = asyncio.Queue()
    link.on_input = lambda event, counter: shifts.put_nowait(event)

    def show():
        link.send(tl.DISPLAY, tl.Display(
            tl.SCREEN_RIDING, 0 if args.erg else gear, 0 if args.erg else GEARS,
            tl.MODE_ERG if args.erg else tl.MODE_HILLS, args.erg or 0, int(args.grade * 10),
            int(time.monotonic() - began), int(metres)).pack())

    while not link.closed.is_set():
        if not link.ready.is_set():
            link.log("waiting for the trainer...")
            done, _ = await asyncio.wait(
                [asyncio.ensure_future(link.ready.wait()), asyncio.ensure_future(link.closed.wait())],
                return_when=asyncio.FIRST_COMPLETED)
            if link.closed.is_set():
                break
            print_table(link)
            if not await start_ride(link, args, gear):
                return 1
            show()
        try:
            event = await asyncio.wait_for(shifts.get(), 1.0)
        except asyncio.TimeoutError:
            event = None
        if event in (tl.SHIFT_UP, tl.SHIFT_DOWN) and not args.erg and link.ready.is_set():
            gear = max(1, min(GEARS, gear + (1 if event == tl.SHIFT_UP else -1)))
            await link.request(tl.WRITE, tl.write(link.handle(FTMS_CONTROL), simulation(args.grade, gear)))
            link.log("gear", gear)
        elif event == tl.PAUSE:
            link.log("pause pressed")
        metres += latest.get("speed", 0) / 3.6
        show()
        if latest and event is None:
            link.log(" ".join(f"{k} {v:g}" for k, v in latest.items()), f"gear {gear}")
    link.log("bridge closed the connection")
    return 0


async def check(host, port):
    """The conformance checks a bridge must pass. Prints each and returns
    the number that failed."""
    failed = 0

    def report(name, ok, detail=""):
        nonlocal failed
        failed += 0 if ok else 1
        print(("ok    " if ok else "FAIL  ") + name + (": " + str(detail) if detail and not ok else ""))

    # A wrong major version is refused.
    link = Link(quiet=True)
    ack = await link.connect(host, port, major=tl.MAJOR + 1)
    report("refuses another major version", ack["status"] == 1, ack)
    await link.close()

    link = Link(quiet=True)
    ack = await link.connect(host, port)
    report("hello is acknowledged", ack["status"] == 0 and ack["major"] == tl.MAJOR, ack)
    try:
        await asyncio.wait_for(link.ready.wait(), 30)
    except asyncio.TimeoutError:
        report("trainer becomes ready within 30 s", False, link.state)
        return failed + 1
    report("state is ready and a table follows", link.state["state"] == tl.READY and len(link.table) > 0)
    control, bike, feature = link.handle(FTMS_CONTROL), link.handle(FTMS_BIKE), link.handle(FTMS_FEATURE)
    report("table has FTMS control point, bike data and feature", None not in (control, bike, feature))
    if None in (control, bike, feature):
        return failed

    status, value = await link.request(tl.READ, tl.read(feature))
    report("read FTMS feature gives 8 bytes", status == tl.OK and len(value) == 8, (status, value.hex()))
    status, _ = await link.request(tl.READ, tl.read(200))
    report("read of a bad handle is refused", status == tl.BAD_HANDLE, status)
    status, _ = await link.request(tl.SUBSCRIBE, tl.subscribe(feature))
    report("subscribe to a read-only characteristic is refused", status == tl.NOT_SUPPORTED, status)

    got = {"bike": [], "control": []}
    link.on_notify = lambda h, v: got["bike" if h == bike else "control"].append(v)
    await asyncio.sleep(1.5)
    report("no notifications before subscribing", not got["bike"] and not got["control"], got)

    for h in (control, bike):
        status, _ = await link.request(tl.SUBSCRIBE, tl.subscribe(h))
        report(f"subscribe to handle {h}", status == tl.OK, status)
    status, _ = await link.request(tl.WRITE, tl.write(control, bytes([0x00])))
    await asyncio.sleep(0.5)
    report("request control: write ok and the trainer indicates success",
           status == tl.OK and bytes([0x80, 0x00, 0x01]) in got["control"], (status, got["control"]))
    status, _ = await link.request(tl.WRITE, tl.write(control, simulation(3.0, NEUTRAL)))
    await asyncio.sleep(0.5)
    report("set simulation: the trainer indicates success",
           status == tl.OK and bytes([0x80, 0x11, 0x01]) in got["control"], (status, got["control"]))
    await asyncio.sleep(2.0)
    parsed = [parse_bike_data(v) for v in got["bike"]]
    report("bike data arrives and parses, with power", len(parsed) >= 2 and all("power" in d for d in parsed),
           parsed[:2])

    status, _ = await link.request(tl.LAST_WILL, tl.last_will(control, bytes([0x01])))
    report("last will is accepted", status == tl.OK, status)
    status, _ = await link.request(tl.LAST_WILL, bytes([control]) + bytes(tl.MAX_WILL + 1))
    report("an over-long last will is refused", status == tl.MALFORMED, status)

    link.send(tl.DISPLAY, tl.Display(tl.SCREEN_RIDING, 6, 12, tl.MODE_HILLS, 0, 30, 5, 40).pack())
    link.send(0x7E, b"from the future")  # an unknown type must be skipped
    fut = asyncio.get_running_loop().create_future()
    link.waiting[77] = fut
    link.send(tl.PING, seq=77)
    orig = link.on_message

    def watch(type_, seq, p):
        if type_ == tl.PONG and seq == 77 and not fut.done():
            fut.set_result(True)
        orig(type_, seq, p)

    link.on_message = watch
    try:
        await asyncio.wait_for(fut, 3)
        report("survives an unknown message and answers ping with its seq", True)
    except asyncio.TimeoutError:
        report("survives an unknown message and answers ping with its seq", False)

    status, _ = await link.request(tl.SUBSCRIBE, tl.subscribe(bike, False))
    await asyncio.sleep(0.5)
    got["bike"].clear()
    await asyncio.sleep(1.5)
    report("unsubscribe stops bike data", status == tl.OK and not got["bike"], len(got["bike"]))
    await link.close()
    return failed


async def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("host", nargs="?", help="the bridge's address; found by UDP probe if left out")
    ap.add_argument("--port", type=int, default=tl.TCP_PORT)
    ap.add_argument("--grade", type=float, default=2.0, help="the hill to ride, %% (default 2)")
    ap.add_argument("--erg", type=int, default=0, help="hold this power instead, W")
    ap.add_argument("--check", action="store_true", help="run the conformance checks and exit")
    args = ap.parse_args()
    host, port = args.host, args.port
    if not host:
        found = discover()
        if not found:
            print("no bridge answered the probe; give its address")
            return 2
        host, port, name = found
        print(f"found {name!r} at {host}:{port}")
    if args.check:
        failed = await check(host, port)
        print("all checks passed" if not failed else f"{failed} failed")
        return 1 if failed else 0
    link = Link()
    ack = await link.connect(host, port)
    if ack["status"] != 0:
        print("the bridge refused protocol", f"{tl.MAJOR}.{tl.MINOR}; it speaks {ack['major']}.{ack['minor']}")
        return 1
    print(f"connected to {ack['name']!r}, firmware {'.'.join(map(str, ack['fw']))}, protocol {ack['major']}.{ack['minor']}")
    try:
        return await ride(link, args)
    finally:
        await link.close()


if __name__ == "__main__":
    try:
        sys.exit(asyncio.run(main()))
    except KeyboardInterrupt:
        pass
