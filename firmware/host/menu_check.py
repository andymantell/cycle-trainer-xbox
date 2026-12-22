#!/usr/bin/env python3
"""A game's menu through bridge_sim over real sockets: the game sends
MENU, touches are typed at bridge_sim's keys, and the INPUT events must
come back with the item and the menu's id.

    python3 firmware/host/menu_check.py build/firmware-host/bridge_sim
"""
import asyncio
import pathlib
import subprocess
import sys
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent.parent / "tools"))
import fakegame  # noqa: E402
import trainerlink as tl  # noqa: E402

failed = 0


def expect(name, ok, detail=""):
    global failed
    failed += 0 if ok else 1
    print(("ok    " if ok else "FAIL  ") + name + (": " + str(detail) if detail and not ok else ""))


async def main(sim_path):
    with tempfile.TemporaryDirectory() as tmp:
        ports = pathlib.Path(tmp) / "ports"
        sim = subprocess.Popen([sim_path, "--port", "0", "--no-discovery", "--port-file", str(ports), "--quiet"],
                               stdin=subprocess.PIPE, text=True)
        try:
            for _ in range(50):
                if ports.exists() and ports.read_text().strip():
                    break
                await asyncio.sleep(0.1)
            port = int(ports.read_text().split()[0])

            async def keys(text):
                sim.stdin.write(text)
                sim.stdin.flush()
                await asyncio.sleep(0.4)

            link = fakegame.Link(quiet=True)
            got = []
            link.on_menu_input = lambda e, c, v, m: got.append((e, v, m)) if e >= tl.MENU_BACK else None
            await link.connect("127.0.0.1", port)
            await keys("c 1\n")
            expect("no menu events before the game has sent a menu", not got, got)

            link.send(tl.DISPLAY, tl.Display(tl.SCREEN_MENU).pack())
            link.send(tl.MENU, tl.Menu(3, tl.MENU_LIST, 1, tl.MENU_HAS_BACK, "Choose a workout", "",
                                       [("Climb", "45 min"), ("Rolling", "45 min")]).pack())
            await asyncio.sleep(0.3)
            await keys("c 1\n+\n-\nok\nback\n")
            expect("choose, more, less, action and back carry the item and the menu's id",
                   got == [(tl.MENU_CHOOSE, 1, 3), (tl.MENU_MORE, 0, 3), (tl.MENU_LESS, 0, 3), (tl.MENU_ACTION, 0, 3),
                           (tl.MENU_BACK, 0, 3)], got)

            got.clear()
            link.send(tl.DISPLAY, tl.Display(tl.SCREEN_RIDING, 6, 12).pack())
            link.send(tl.MENU, tl.Menu(4, tl.MENU_LIST, 0, 0, "Ignored", "", [("x", "")]).pack())
            await asyncio.sleep(0.3)
            await keys("c 0\n")
            expect("riding clears the menu, and a menu sent while riding is ignored", not got, got)

            link.send(tl.DISPLAY, tl.Display(tl.SCREEN_PAUSED, 6, 12).pack())
            link.send(tl.MENU, tl.Menu(5, tl.MENU_LIST, 0, 0, "End the ride?", "", [("End it", ""), ("Keep riding", "")]).pack())
            await asyncio.sleep(0.3)
            await keys("c 1\n")
            expect("a menu sent while paused is answered", got == [(tl.MENU_CHOOSE, 1, 5)], got)

            got.clear()
            link.send(tl.DISPLAY, tl.Display(tl.SCREEN_RIDING, 6, 12).pack())
            link.send(tl.CHOICE, tl.Choice(7, tl.CHOICE_OPEN, tl.SIDE_RIGHT, "Oygarden ahead", "Up", "Along").pack())
            await asyncio.sleep(0.3)
            await keys("left\n")
            link.send(tl.CHOICE, tl.Choice().pack())
            await asyncio.sleep(0.3)
            await keys("right\n")
            expect("a choice of ways is answered while it is open", got == [(tl.CHOICE_PICK, tl.SIDE_LEFT, 7)], got)
            await link.close()
        finally:
            sim.kill()
    print("all checks passed" if not failed else f"{failed} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main(sys.argv[1])))
