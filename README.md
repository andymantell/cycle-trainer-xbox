# Trailhead: a cycle trainer for Xbox

A riding game for an indoor smart trainer, on an Xbox in Dev Mode, with a
handlebar controller. It grows out of
[cycle-trainer](https://github.com/andymantell/cycle-trainer), the Linux
game, and is free to go its own way.

```
Zwift Hub  <-- Bluetooth LE -->  ESP32 on the handlebars  <-- Wi-Fi (Trainer Link) -->  Xbox game
```

The Xbox can't use Bluetooth, so an M5Stack CoreS3 SE on the handlebars
holds the trainer's Bluetooth connection and relays it over the home
Wi-Fi. Its touchscreen shows watts, cadence and heart rate and shifts the
game's virtual gears.

| Folder | What's in it |
| --- | --- |
| `protocol/` | Trainer Link, the one interface between the game and the ESP32: [the spec](protocol/SPEC.md), a C header both sides include, and golden test vectors |
| `tools/` | `fakebridge.py` (stands in for the ESP32 and trainer) and `fakegame.py` (stands in for the game), so each side can be built without the other; `xbox.py` installs, starts and screenshots the game on the Dev Mode Xbox ([testing on the Xbox](docs/XBOX.md)) |
| `game/` | The Xbox game (to come) |
| `firmware/` | The ESP32 firmware (to come) |
| `docs/` | [The plan](docs/PLAN.md) |

## Strava

Strava's API now needs a paid subscription, even for a one-person app, so
the game doesn't upload rides itself. Your phone does, by hand:

1. At the end of a ride long enough to keep, with the handlebar bridge
   connected and a real trainer making the power, the game asks "Save to
   Strava?" on the TV and the handlebars.
2. A yes saves a picture of the ride (where it ended, with its numbers)
   and sends it with the ride's FIT file to the bridge, which keeps the
   last three rides until it's switched off.
3. The TV shows a QR code of `http://<the bridge's address>/ride`. Scan it
   with your phone (on the home Wi-Fi) and save the ride and its picture.
4. Open Strava's [upload page](https://www.strava.com/upload/select) (the
   ride page links to it), choose the ride's `.fit` file, then add the
   picture to the activity in the Strava app.

The FIT file also stays in the profile's rides folder on the Xbox.

## Trying the protocol

Python 3.8 or later, nothing to install.

```bash
python3 tools/fakebridge.py                 # in one terminal
python3 tools/fakegame.py 127.0.0.1         # in another: rides a 2% hill
python3 tools/fakegame.py 127.0.0.1 --check # the conformance checks
```

In the fake bridge's terminal, `u` and `d` then Enter shift up and down,
and `drop` loses the trainer for a few seconds.

## Tests

```bash
python3 tools/vectors.py                    # vectors match the Python codec
cc -std=c99 -Wall -Wextra -Werror -o vectors_test protocol/test/vectors_test.c && ./vectors_test protocol/vectors
python3 tests/test_session.py               # fake game against fake bridge
```

## Changing the protocol

`protocol/` is shared by both halves. A change there goes in a pull request
of its own, updates `SPEC.md`, `trainer_link.h`, `tools/trainerlink.py` and
the vectors together (`python3 tools/vectors.py --write`), and bumps the
minor version.

MIT licence. Nothing here is taken from Wahoo's Direct Connect or its
open-source implementations.
