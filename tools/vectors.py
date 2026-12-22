#!/usr/bin/env python3
"""The golden frames in protocol/vectors: one whole frame per message, as
hex. Run with --write to regenerate them, with no arguments to check them.

protocol/test/vectors_test.c builds the same frames with trainer_link.h, so
a change here needs the same change there.
"""
import pathlib
import sys

import trainerlink as tl

DIR = pathlib.Path(__file__).resolve().parent.parent / "protocol" / "vectors"

HUB = [
    tl.Char("1826", "2acc", tl.PROP_READ),
    tl.Char("1826", "2ad2", tl.PROP_NOTIFY),
    tl.Char("1826", "2ad9", tl.PROP_WRITE | tl.PROP_INDICATE),
    tl.Char("180d", "2a37", tl.PROP_NOTIFY),
    tl.Char("00000001-19ca-4651-86e5-fa29dcdd09d1", "00000002-19ca-4651-86e5-fa29dcdd09d1", tl.PROP_NOTIFY),
]


def vectors():
    return {
        "hello": tl.frame(tl.HELLO, 0, tl.hello("xbox")),
        "hello_ack": tl.frame(tl.HELLO_ACK, 0, tl.hello_ack(0, (1, 2, 3), "Handlebar")),
        "ping": tl.frame(tl.PING, 9),
        "pong": tl.frame(tl.PONG, 9),
        "bridge_state_ready": tl.frame(
            tl.BRIDGE_STATE, 0, tl.bridge_state(tl.READY, -61, "F1:02:A3:04:B5:06", "Zwift Hub")
        ),
        "bridge_state_scanning": tl.frame(tl.BRIDGE_STATE, 0, tl.bridge_state(tl.SCANNING)),
        "gatt_table": tl.frame(tl.GATT_TABLE, 0, tl.gatt_table(HUB)),
        "read": tl.frame(tl.READ, 1, tl.read(0)),
        "write": tl.frame(tl.WRITE, 2, tl.write(2, bytes.fromhex("1100002c012821"), True)),
        "subscribe": tl.frame(tl.SUBSCRIBE, 3, tl.subscribe(1, True)),
        "result_read": tl.frame(tl.RESULT, 1, tl.result(tl.OK, bytes.fromhex("0240000008200000"))),
        "result_bad_handle": tl.frame(tl.RESULT, 4, tl.result(tl.BAD_HANDLE)),
        "notify": tl.frame(tl.NOTIFY, 0, tl.notify(1, bytes.fromhex("4402c409aa00b4008e"))),
        "input": tl.frame(tl.INPUT, 0, tl.input_event(tl.SHIFT_UP, 7)),
        "display": tl.frame(
            tl.DISPLAY, 0, tl.Display(tl.SCREEN_RIDING, 7, 12, tl.MODE_HILLS, 210, -35, 3725, 28450).pack()
        ),
        "last_will": tl.frame(tl.LAST_WILL, 5, tl.last_will(2, bytes([0x01]))),
        "input_menu": tl.frame(tl.INPUT, 0, tl.input_event(tl.MENU_CHOOSE, 8, 1, 3)),
        "menu": tl.frame(
            tl.MENU, 0,
            tl.Menu(3, tl.MENU_LIST, 1, tl.MENU_HAS_BACK, "Choose a workout", "",
                    [("Climb", "45 min, steady hill"), ("Rolling", "45 min, up and down")]).pack(),
        ),
        "menu_value": tl.frame(
            tl.MENU, 0, tl.Menu(4, tl.MENU_VALUE, tl.MENU_NO_SELECTION, tl.MENU_HAS_BACK, "How long?", "Next",
                                [("45", "minutes")]).pack(),
        ),
        "input_choice": tl.frame(tl.INPUT, 0, tl.input_event(tl.CHOICE_PICK, 9, tl.SIDE_LEFT, 7)),
        "choice": tl.frame(
            tl.CHOICE, 0,
            tl.Choice(7, tl.CHOICE_OPEN, tl.SIDE_RIGHT, "Oygarden ahead", "Up the quarry road", "By the river").pack(),
        ),
        "form": tl.frame(
            tl.FORM, 0,
            tl.form(tl.FORM_STRAVA_SIGN_IN, ["4b1c0a7e9d2f3a6b8c5e1d0f7a9b2c4e6d8f0a1b", "192.168.0.14.k3x9", "read,activity:write", ""]),
        ),
        "probe": tl.probe(),
        "probe_reply": tl.probe_reply("Handlebar"),
    }


def main():
    write = "--write" in sys.argv
    bad = 0
    DIR.mkdir(parents=True, exist_ok=True)
    for name, data in vectors().items():
        path = DIR / (name + ".hex")
        text = data.hex() + "\n"
        if write:
            path.write_text(text)
        elif not path.exists() or path.read_text() != text:
            print("differs:", name)
            bad += 1
    if not write:
        print("vectors:", "ok" if not bad else f"{bad} differ")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
