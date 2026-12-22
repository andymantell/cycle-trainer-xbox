# Handlebar bridge firmware

For the M5Stack CoreS3 SE (ESP32-S3, 320x240 touch). It holds the Zwift
Hub's one Bluetooth LE connection, relays it to the game over Wi-Fi with
[Trainer Link](../protocol/SPEC.md), shows watts, cadence, heart rate and
the game's gear, and sends taps and swipes as gear shifts.

**Status:** the logic is written and tested on a PC. The parts that touch
hardware (`src/`) compile but have not run on a board yet; that starts at
step E0 in [the plan](../docs/PLAN.md).

```
lib/bridge_core/   portable, no Arduino: tested on a PC
  link_server      Trainer Link, bridge side: framing, HELLO, relay queue, PING, LAST_WILL
  trainer.h        the interface link_server drives Bluetooth through
  telemetry        Indoor Bike Data, heart rate, cycling power; 3-second power
  ui, ui_menu, ui_choice   screens, layout, gestures, what a touch does; the game's menus
  xbox_portal      the Launch button's logic: Device Portal requests, package list, HTTP reader
src/               the ESP32 only (UNTESTED ON HARDWARE)
  main.cpp         Wi-Fi, TCP server, UDP probe replies, mDNS, touch, drawing
  ble_trainer      NimBLE central in its own task: scan, connect, discover, relay
  gfx_canvas.h     the UI's drawing on M5GFX
  xbox_launch      starts the game on the Xbox over HTTPS, finding the console first
host/              PC builds of the same logic
  bridge_sim       link_server on real sockets with a simulated trainer
  fake_trainer     the same made-up trainer as tools/fakebridge.py
  ui_preview       draws each screen to SVG
  conformance.sh   fakegame.py --check, a discovery probe and menu_check.py against bridge_sim
test/              unit tests
```

## On a PC

CMake 3.16+, a C++17 compiler, Python 3.8+.

```bash
cmake -S firmware/host -B build/firmware-host && cmake --build build/firmware-host -j
ctest --test-dir build/firmware-host --output-on-failure
firmware/host/conformance.sh build/firmware-host/bridge_sim

build/firmware-host/bridge_sim             # then, in another terminal:
python3 tools/fakegame.py 127.0.0.1        # ride against the firmware's link server
build/firmware-host/ui_preview out/        # SVGs of each screen
```

`bridge_sim` takes the same keys as `tools/fakebridge.py`: `u`, `d`, `p`,
`drop`, `release`, `attach`, `w <watts>`, `q`.

## On the board

[PlatformIO](https://platformio.org/) (`pip install platformio`).

1. Copy `include/secrets.example.h` to `include/secrets.h` and put the
   Wi-Fi name and password in it, and the Xbox Device Portal's user name
   and password for the Launch button. It is git-ignored; never commit it.
   Without it the firmware builds but doesn't join Wi-Fi.
2. From `firmware/`: `pio run -t upload`, then `pio device monitor`.

## The screen

- **Status** until the trainer is connected: Wi-Fi, the bridge's IP
  address (big, for typing into the game), trainer, game.
- **Launch game**, while no game is connected and the Device Portal
  details are in `secrets.h`: the whole screen is the button, with Wi-Fi
  and the trainer in small type along the bottom. A long press still
  opens Settings. It starts the game on the Xbox (Dev Mode) through Device
  Portal: `POST /api/taskmanager/app` with the game's AUMID and package
  name, base64 then percent-encoded, with basic auth and the CSRF cookie.
  It finds the console by the address that worked last time, the address
  the game last connected from, mDNS (`_wdp._tcp`), then a sweep of the
  /24 for port 11443, and only takes one that lists the game. Pressing it
  with the game already running just brings the game forward. In Retail
  mode there is no Device Portal, so it says "No Xbox found".
- **Ride** once it is: 3-second watts, cadence, heart rate (with a heart
  that beats in time), the game's
  gear, and grade or ERG target. Tap the top half or swipe up to shift
  up, the bottom half or swipe down to shift down. The **Pause** button
  (top left) sends pause; it reads Resume when the game says it is paused
  and sends the same event. The gear shown is only ever what the game
  sends back.
- **Choice** while the trail offers two ways to go (a fork, or an easier
  line round an obstacle): a big arrow for each, over what it leads to.
  Tap anywhere on a side, or swipe towards it. The lit side is the way the
  rider goes as things stand. Pause stays where it was, and swiping up or
  down still shifts. A tap in the half second after the arrows come or go
  is ignored: it was meant for what was there before.
- **Menu** whenever the game has sent one and isn't riding (before a
  ride, at the end, or on pause if the game asks something): the game's
  own menu, drawn here. A list (three rows, swipe up and down for more),
  cards (one at a time; swipe right or tap the right arrow for the next,
  which moves the TV's highlight the same way, then Select), a
  value with minus and plus, a summary with a button such as Start, or a
  grid of four tiles. The bridge only draws what the game sent and reports
  touches; choosing, stepping a value and moving on are the game's. With
  no menu from the game, the Status or Ride screen shows as before.
- **Settings** on a long press anywhere: release or take back the trainer
  (so something else can connect to the Hub), forget it (tap twice),
  brightness, and Wi-Fi setup (step E5).

## Web pages

The bridge serves a few pages on port 80 of the home network, at its IP
address (on its status screen) or `http://trainer-bridge.local` where the
phone resolves mDNS (`lib/bridge_core/web_pages.cpp`):

- `/` what the bridge is connected to.
- `/ride` the last three rides the Xbox sent, newest first, each with its
  picture and FIT file to save, and a link to Strava's upload page. After
  a ride, when the rider says yes to "Save to Strava?", the Xbox POSTs them
  to `/upload` and the TV shows a QR code of this page.

The rides are kept in memory (PSRAM) only: a restart clears them, and the
Xbox keeps every ride itself. Plain http, so they're only for a home
network.

## Not yet known (settled on the board)

- How the Hub advertises and names itself. The scan takes the saved
  trainer, else anything advertising FTMS (0x1826) or with "zwift" in its
  name. A forum post says the Hub advertises as a heart rate monitor;
  if so, the name match is what finds it. (E1)
- The Hub's real characteristic table and notification rate. (E1)
- Wi-Fi and Bluetooth sharing the radio: the scan uses half the radio
  time. (E4)
- Fonts and brightness levels are first guesses. (E0, E3)
- Whether the 16-bit off-screen sprite (150 KB) fits; if not, it draws
  straight to the screen. (E0)
- Menu text is drawn with fonts that only have ASCII. Accented letters
  in a menu from the game (a course name, say) will not draw correctly
  until a font with them is chosen. (E3)
- Bluetooth's generic access and attribute services (0x1800, 0x1801) are
  left out of the table to keep it under Trainer Link's 62 entries.

## Performance reports

At the end of a scenery tour or a ride the game sends a performance report
(per-place frame, CPU and per-pass GPU times, draws, triangles, memory, and
every stalled frame with where the rider was: `game/core/perf_report.h`) to
the bridge with `POST /perf`. The bridge keeps the last three in memory and
serves them on the home network: `http://<bridge>/perf` lists them, and
`http://<bridge>/perf/latest.txt` is the newest as plain text, so any
computer on the Wi-Fi can read it (`curl http://192.168.0.14/perf/latest.txt`).
The game also saves it as `perf-report.txt` in LocalState.
