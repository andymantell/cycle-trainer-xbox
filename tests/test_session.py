#!/usr/bin/env python3
"""The fake game against the fake bridge, over real sockets on this
machine: the conformance checks, a trainer dropout, the last will, and
discovery. Run from the repo root: python3 tests/test_session.py
"""
import asyncio
import pathlib
import struct
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "tools"))

import fakebridge  # noqa: E402
import fakegame  # noqa: E402
import trainerlink as tl  # noqa: E402

failed = 0


def expect(name, ok, detail=""):
    global failed
    failed += 0 if ok else 1
    print(("ok    " if ok else "FAIL  ") + name + (": " + str(detail) if detail and not ok else ""))


async def main():
    bridge = fakebridge.FakeBridge(port=0, udp_port=0, quiet=True, data_hz=10)
    await bridge.start()
    host = "127.0.0.1"

    print("-- conformance")
    global failed
    failed += await fakegame.check(host, bridge.port)

    print("-- discovery")
    found = await asyncio.get_running_loop().run_in_executor(
        None, lambda: fakegame.discover(2.0, bridge.udp_port, "127.0.0.1"))
    expect("a probe finds the bridge and its TCP port", found is not None and found[1] == bridge.port, found)

    print("-- a ride, a shift, a dropout")
    link = fakegame.Link(quiet=True)
    await link.connect(host, bridge.port)
    await asyncio.wait_for(link.ready.wait(), 5)
    control, bike = link.handle("2ad9"), link.handle("2ad2")
    inputs, bikes = [], []
    link.on_input = lambda e, c: inputs.append((e, c))
    link.on_notify = lambda h, v: bikes.append(v) if h == bike else None
    for h in (control, bike):
        await link.request(tl.SUBSCRIBE, tl.subscribe(h))
    await link.request(tl.WRITE, tl.write(control, bytes([0x00])))
    await link.request(tl.WRITE, tl.write(control, fakegame.simulation(5.0, 6)))
    await link.request(tl.LAST_WILL, tl.last_will(control, bytes([0x01])))
    await asyncio.sleep(0.3)
    expect("the trainer took the grade", bridge.rider.mode == "sim" and abs(bridge.rider.grade - 5.0) < 0.01,
           (bridge.rider.mode, bridge.rider.grade))
    await link.request(tl.WRITE, tl.write(control, struct.pack("<Bh", 0x05, 200)))
    await asyncio.sleep(3.0)
    power = fakegame.parse_bike_data(bikes[-1])["power"] if bikes else 0
    expect("in ERG the rider's power heads for the target", bridge.rider.mode == "erg" and 150 < power < 250, power)

    bridge.press(tl.SHIFT_UP)
    bridge.press(tl.SHIFT_DOWN)
    await asyncio.sleep(0.2)
    expect("shifts arrive in order with a rising counter",
           [e for e, _ in inputs] == [tl.SHIFT_UP, tl.SHIFT_DOWN] and inputs[1][1] == (inputs[0][1] + 1) % 256, inputs)

    link.send(tl.DISPLAY, tl.Display(tl.SCREEN_RIDING, 7, 12, tl.MODE_HILLS, 0, 50, 10, 80).pack())
    await asyncio.sleep(0.2)
    expect("the bridge has the display", bridge.display is not None and bridge.display.gear == 7, bridge.display)

    menu_inputs = []
    link.on_menu_input = lambda e, c, v, m: menu_inputs.append((e, v, m)) if e >= tl.MENU_BACK else None
    bridge.press(tl.MENU_CHOOSE, 1)
    await asyncio.sleep(0.2)
    expect("no menu events before the game has sent a menu", not menu_inputs, menu_inputs)
    link.send(tl.DISPLAY, tl.Display(tl.SCREEN_MENU).pack())
    link.send(tl.MENU, tl.Menu(3, tl.MENU_LIST, 0, tl.MENU_HAS_BACK, "Choose a workout", "",
                               [("Climb", "45 min"), ("Rolling", "45 min")]).pack())
    await asyncio.sleep(0.2)
    expect("the bridge has the menu", bridge.menu is not None and bridge.menu.items[1][0] == "Rolling", bridge.menu)
    bridge.press(tl.MENU_CHOOSE, 1)
    bridge.press(tl.MENU_BACK)
    await asyncio.sleep(0.2)
    expect("menu events carry the item and the menu's id",
           menu_inputs == [(tl.MENU_CHOOSE, 1, 3), (tl.MENU_BACK, 0, 3)], menu_inputs)

    link.send(tl.DISPLAY, tl.Display(tl.SCREEN_RIDING, 7, 12).pack())
    link.send(tl.MENU, tl.Menu(4, tl.MENU_LIST, 0, 0, "Ignored", "", [("x", "")]).pack())
    await asyncio.sleep(0.2)
    expect("riding clears the menu, and a menu sent while riding is ignored", bridge.menu is None, bridge.menu)

    menu_inputs.clear()
    bridge.press(tl.CHOICE_PICK, tl.SIDE_LEFT)
    await asyncio.sleep(0.2)
    expect("no pick with no choice open", not menu_inputs, menu_inputs)
    link.send(tl.CHOICE, tl.Choice(7, tl.CHOICE_OPEN, tl.SIDE_RIGHT, "Oygarden ahead", "Up", "Along").pack())
    await asyncio.sleep(0.2)
    bridge.press(tl.CHOICE_PICK, tl.SIDE_LEFT)
    await asyncio.sleep(0.2)
    expect("a pick carries the side and the choice's id", menu_inputs == [(tl.CHOICE_PICK, tl.SIDE_LEFT, 7)], menu_inputs)
    link.send(tl.DISPLAY, tl.Display(tl.SCREEN_PAUSED, 7, 12).pack())
    await asyncio.sleep(0.2)
    expect("a pause clears the choice", bridge.choice is None, bridge.choice)

    states = []
    link.on_state = lambda s: states.append(s["state"])
    asyncio.ensure_future(bridge.drop_trainer(0.5))
    await asyncio.sleep(0.1)
    status, _ = await link.request(tl.READ, tl.read(0))
    expect("requests are refused while the trainer is away", status == tl.NOT_READY, status)
    await asyncio.sleep(0.2)
    await asyncio.wait_for(link.ready.wait(), 5)
    expect("the dropout runs scanning, connecting, discovering, ready",
           states == [tl.SCANNING, tl.CONNECTING, tl.DISCOVERING, tl.READY], states)
    bikes.clear()
    await asyncio.sleep(0.5)
    expect("subscriptions don't survive a dropout", not bikes, len(bikes))
    await link.request(tl.SUBSCRIBE, tl.subscribe(link.handle("2ad2")))
    await asyncio.sleep(0.5)
    expect("and work again once made again", len(bikes) >= 2, len(bikes))

    print("-- the last will")
    before = len(bridge.wills_done)  # the conformance run left without clearing its own
    await link.request(tl.WRITE, tl.write(control, bytes([0x00])))
    await link.request(tl.WRITE, tl.write(control, fakegame.simulation(8.0, 6)))
    await link.request(tl.LAST_WILL, tl.last_will(control, bytes([0x01])))
    await asyncio.sleep(0.2)
    link.writer.transport.abort()  # vanish without a word
    await asyncio.sleep(0.5)
    expect("a vanished game's will is carried out", bridge.wills_done[before:] == [(control, bytes([0x01]))], bridge.wills_done)
    expect("and it reset the trainer", bridge.rider.mode == "idle", bridge.rider.mode)

    link = fakegame.Link(quiet=True)
    await link.connect(host, bridge.port)
    await asyncio.wait_for(link.ready.wait(), 5)
    await link.request(tl.LAST_WILL, tl.last_will(control, bytes([0x01])))
    await link.request(tl.LAST_WILL, tl.last_will(control))  # cleared
    await link.close()
    await asyncio.sleep(0.5)
    expect("a cleared will is not carried out", len(bridge.wills_done) == before + 1, bridge.wills_done)

    print("-- a second client replaces the first")
    a, b = fakegame.Link(quiet=True), fakegame.Link(quiet=True)
    await a.connect(host, bridge.port)
    await b.connect(host, bridge.port)
    await asyncio.wait_for(a.closed.wait(), 3)
    await asyncio.wait_for(b.ready.wait(), 3)
    expect("the first is closed and the second is served", a.closed.is_set() and b.ready.is_set())
    await b.close()

    await bridge.stop()
    print("all passed" if not failed else f"{failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
