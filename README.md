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
| `tools/` | `fakebridge.py` (stands in for the ESP32 and trainer) and `fakegame.py` (stands in for the game), so each side can be built without the other |
| `game/` | The Xbox game (to come) |
| `firmware/` | The ESP32 firmware (to come) |
| `docs/` | [The plan](docs/PLAN.md) |

## Strava

Each profile can connect to its own Strava account. At the end of a ride
long enough to keep, the game asks "Save to Strava?" on the TV and the
handlebars, and a yes uploads it as a virtual ride (in the background,
trying again later if the Xbox is offline).

1. **Make a Strava API app** once, at
   [strava.com/settings/api](https://www.strava.com/settings/api), with
   the **Authorization Callback Domain** set to `andymantell.github.io`.
2. **Give the Xbox its ID and secret.** On a phone or laptop on the same
   Wi-Fi, open `http://<the bridge's address>/strava` (the address is on
   the bridge's status screen) and type them in. The bridge passes them to
   the game, which keeps them in its own `config.json`.
3. **Connect the profile.** On the ride screen press **Y** (or choose the
   **Strava** card on the handlebars), then Connect Strava. Scan the QR
   code with your phone and sign in. Strava sends the phone to
   [the relay page](docs/strava/index.html) on GitHub Pages, which sends it
   on to the bridge, which hands the code to the game. The phone must be on
   the home Wi-Fi.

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
