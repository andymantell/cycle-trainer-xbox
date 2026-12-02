# The plan

Agreed with Andy on 2 December 2026. The full plan with its reasoning and
sources is a document outside this repo; this is what the build work needs.

## Decisions

- **Ride first.** Phase 1 is a full ride on the real trainer with the 3D
  world, HUD and virtual gears. Profiles, training history, FIT files and
  Strava are phase 2.
- **One repo**: `game/`, `firmware/`, `protocol/`, `tools/`. The two
  workstreams stay in their own folders. `protocol/` changes need both.
- **Builds**: GitHub Actions builds every push. Andy's Windows laptop
  (Asus) is also used for real-hardware loops when it is on.
- **Running it off the console is a requirement.** Game logic builds and
  tests headless on Linux. The same game builds as a Windows desktop exe
  that shares the renderer with the Xbox app and takes `--shot`-style
  options so a run can be driven and screenshotted without a person.
- **Engine**: native C++ UWP, Direct3D 12, x64, package type Game. No
  raylib.
- **Display**: 1920x1080 is the target. No 4K. Andy's screen may be
  1920x1200; whether the Xbox will output that is unverified, so assume
  1080p and check on the console.
- Gear and trainer logic live in the game. The ESP32 relays Bluetooth and
  reports taps (see `protocol/SPEC.md`, Rules).
- cycle-trainer's code is copied once and is free to diverge. No syncing
  back.

## Workstream A: the game (`game/`)

Reuse from cycle-trainer: workouts, courses, road, terrain, landforms,
scenery, biomes, routes, ride physics, trainer control, virtual gears,
guidance, FTP, training, bests, ghost, FIT, synth, and `ftms`,
`heart_rate`, `calibrate` unchanged on top of the `BleCentral` interface.
Replace: `ble_bluez.cpp` with a Trainer Link client (`BridgeCentral`); the
raylib window, input, text and audio layer; the OpenGL renderer and GLSL
shaders with D3D12 and HLSL (same passes: shadow map, lit scene,
half-resolution blur, FXAA and tilt-shift composite); raylib's model and
Ogg loading with cgltf and stb_vorbis. Drop: self-updater, kiosk shutdown,
Linux packaging, BlueZ tools.

```
game/
  core/      portable game logic, no platform includes
  platform/  interfaces: graphics, input, audio, files, network, clock
  d3d12/     renderer and HLSL shaders
  net/       BridgeCentral (Trainer Link over Winsock; BSD sockets for Linux tests)
  uwp/       the Xbox app: CoreWindow host, manifest, package
  win32/     a desktop host for the same game
  tests/     unit tests carried over from cycle-trainer
```

| Step | Work | Done when |
| --- | --- | --- |
| G0 Spike | Empty D3D12 UWP app: triangle, gamepad readout, TCP HELLO to `fakebridge.py`, UDP probe. Workflow builds and signs the package, and renders a desktop screenshot with WARP. | Runs on the Xbox in Game mode at feature level 11.0 and exchanges HELLO with the laptop |
| G1 Core | Copy the source, split `core/` from platform code, compatibility header for raylib's types, tests passing | Tests pass in CI on Linux and with MSVC |
| G2 Renderer | D3D12 device, mesh upload, the four passes in HLSL, model loading, MSAA, render scale | A stage renders on the desktop exe and matches the Linux game by eye |
| G3 HUD and input | 2D batch, font atlas, HUD, action-based input, gamepad menus, TV safe area | A ride can be started with only a gamepad |
| G4 Sound | XAudio2 output for the synth, Ogg decoding | Ambience and bike sounds play |
| G5 Bridge | `BridgeCentral`, discovery, connection screen, INPUT to gear shifts, DISPLAY, LAST_WILL | A full ride against `fakebridge.py`, surviving `drop` mid-ride |
| G6 Xbox fit | App data storage, suspend and resume, B button, performance at 1080p | A full hills ride on the Xbox through the real ESP32 (end of phase 1) |
| G7 Rider data | Profiles with gamepad text entry, history, training, bests, ghost, FIT, ERG and resistance, calibration | Parity with cycle-trainer's training features |
| G8 Strava | Sign-in without a local browser, upload queue | A ride appears on Strava |

G1 and G5's client can be built and tested on Linux. G0 and G2 to G4 need
Windows builds (GitHub, or the Asus).

## Workstream B: the firmware (`firmware/`)

M5Stack CoreS3 SE (ESP32-S3, 320x240 touch, USB-C power, no battery).
PlatformIO, Arduino-ESP32, M5Unified and M5GFX (M5CoreS3 library as the
fallback), NimBLE-Arduino. Our own code under MIT; nothing copied from
DirCon (GPL-3). Wi-Fi details live in a git-ignored file.

Modules: `ble_central` (scan while disconnected, since the Hub only wakes
when pedalled; connect to the saved trainer, or the first advertising FTMS
0x1826 or named like a Zwift Hub; discover everything; keep bike data and
heart rate subscribed for the screen; reconnect), `link_server` (TCP,
framing, relay, PING timeout, LAST_WILL, UDP probe reply, mDNS),
`telemetry` (Indoor Bike Data and heart rate for the screen, 3-second
power), `ui`, `settings` (flash), `ota`.

Screens: **Status** (Wi-Fi, trainer, game, IP address), **Ride** (watts
largest, cadence, heart rate, gear indicator; tap top half or swipe up to
shift up, bottom half or swipe down to shift down; shows only the gear the
game reports), **Settings** on a long press (forget trainer, release
trainer, brightness, Wi-Fi). Release matters because the Hub takes one
Bluetooth connection: while the ESP32 holds it, nothing else can.

| Step | Work | Done when |
| --- | --- | --- |
| E0 Bring-up | PlatformIO project, screen and touch test, joins Wi-Fi, CI compiles the firmware and runs host tests | Flashed over USB; status screen shows an IP address |
| E1 Trainer | `ble_central`, `telemetry`; dump the Hub's real table and update `fakebridge.py` to match | Live numbers on the screen with no Xbox; reconnects after the Hub sleeps |
| E2 Link | `link_server` and the relay | `fakegame.py --check` passes against the ESP32, and `fakegame.py --grade 6` is felt at the pedals |
| E3 Controller | Ride screen, gestures, INPUT, DISPLAY | Taps reach `fakegame.py`; its gear shows on the screen |
| E4 Robustness | Wi-Fi drop, game vanishing (LAST_WILL), radio sharing at 10 Hz, watchdog, OTA | A 60-minute soak with forced dropouts recovers every time |
| E5 Setup on screen | Wi-Fi picker and touch keyboard, release and forget trainer, brightness | A fresh unit is set up with no laptop |

Before the board arrives, everything that isn't hardware can be written
and tested on the host: the link server's logic against
`fakegame.py --check`, telemetry parsing, the UI's layout and state.

## Where the two meet

| Milestone | Test |
| --- | --- |
| M0 Contract (done) | `tests/test_session.py` passes |
| M1 Each side against its simulator | Game rides against `fakebridge.py`. `fakegame.py` drives the real Hub through the ESP32. |
| M2 Together on the desk | Desktop game, real ESP32, real Hub: ride, shift from the touchscreen, gear on both screens |
| M3 On the Xbox | The same on the Xbox, with a forced Wi-Fi drop and a Hub sleep mid-ride |
| M4 Phase 2 | G7, G8, E5 |

## Unverified, and where each gets settled

- Outbound TCP and UDP broadcast from a Dev Mode UWP app: G0.
- WARP screenshots on GitHub's Windows runners: G0.
- The Hub's real characteristic table, how it advertises, and how it
  passes on heart rate: E1.
- Wi-Fi and Bluetooth sharing the ESP32-S3's radio at 10 Hz: E4.
- Touch with sweaty fingers: E3, on the bike.
- Whether the Xbox outputs 1920x1200: on the console.
