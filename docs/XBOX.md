# Testing on the Xbox

`tools/xbox.py` drives the Dev Mode Xbox from a PC on the home network,
through the Xbox Device Portal's REST API (HTTPS port 11443). It can put a
CI build on the console, start and stop the game, take a screenshot of the
TV, and read and write the game's LocalState files.

```
python tools/xbox.py status                  # the installed version, and is the game running
python tools/xbox.py install --latest        # the newest CI package from main, if it's newer
python tools/xbox.py install --branch B      # or --run N: a pull request's package
python tools/xbox.py launch                  # does nothing if the game is already running
python tools/xbox.py stop
python tools/xbox.py shot out.png            # a 1920x1080 PNG of what the TV shows
python tools/xbox.py ls                      # the game's LocalState
python tools/xbox.py get perf-report.txt -   # print it ('-'), or save it
python tools/xbox.py put local.txt [name]    # into LocalState, overwriting
python tools/xbox.py pull backup-dir         # every LocalState file (profiles.json too)
python tools/xbox.py deploy                  # install --latest, launch, wait, shot
python tools/xbox.py shoot fjord.png --view chase --biome fjord --s 110
```

## Shots of a given place

The Device Portal can't pass a launch any arguments, so `shoot` writes
them to `launch-args.txt` in the game's LocalState, launches the game,
waits (`--wait`, 30 s by default), takes the screenshot and stops the
game. The game reads the file at startup and deletes it, so the next
launch, from the handlebars, starts as usual.

The flags are the desktop build's, as in the CI screenshots
(`.github/workflows/game.yml`): `--mode`, `--seed`, `--biome`,
`--bike road|mtb`, `--view overview|follow|chase|cockpit`, `--s` (metres
along the stage), `--zoom`, plus `--screen menu` (the ride screen instead
of a ride) and `--perf` (the GPU timings on screen). The ride is warmed up
for a minute first, as the desktop's `--shot` does. If the bridge is up,
the trainer's real power drives the rider, so with nobody pedalling they
stand still where `--s` put them.

`shoot` refuses if the game is already running, since Andy may be riding.
`--restart` stops it first, and `--keep` leaves it running after the
shot.

It needs:

- a machine on the same network as the Xbox (Andy's laptop): the console
  isn't reachable from the cloud. Its address is `192.168.0.35` (DHCP, not
  reserved); set `XBOX_HOST` if it moves.
- the Device Portal login, from `XBOX_PORTAL_USER` and
  `XBOX_PORTAL_PASSWORD` in the environment, else from the git-ignored
  `firmware/include/secrets.h` the bridge uses. The script never prints it.
- `gh`, signed in, to download CI packages.
- in Git Bash, `MSYS_NO_PATHCONV=1`, or it rewrites the API paths.

## Rules

There's one console. It's shared by every thread working on the game, and
it's what Andy rides on. One thread, on Andy's laptop, runs the hardware jobs for the others
(cloud threads can't reach the console), one at a time.

0. **Hold the lock.** Every command that changes something takes the lock
   file (`~/.xbox-lock`, or `XBOX_LOCK`) for its run and fails if someone
   else holds it. For a job of several steps, `lock "what it's for"` first
   and `unlock` at the end; `who` says who has it. A lock older than 30
   minutes counts as forgotten. Name yourself with `--who` or `XBOX_WHO`.

1. **Run `status` first.** See what's installed and whether the game is
   running before you install, launch or stop anything.
2. **Never disrupt a ride.** If the game is running and Andy might be
   riding, don't stop it, relaunch it, or install over it. Ask first.
3. **Mind the version order.** A package's version is `0.1.<CI run
   number>.0`, and the run number counts across all branches. Installing
   a pull request's build blocks every build with a lower number, main's
   included, and the same version can't be installed twice.
4. **Back up, then ask, before an uninstall.** Going back to a lower
   version means uninstalling the game, which deletes LocalState: the
   riders' profiles (`profiles.json`), their rides, and the reports. Run
   `pull` into a folder first, and ask Andy before you uninstall. The
   script has no uninstall command on purpose.
5. **Don't share screenshots of the Dev Home screen.** A shot taken when
   the game isn't in front can show Dev Home, which lists the test
   accounts' email addresses.

## What it can't do yet

- **Press buttons.** The Device Portal's remote input (`press`) sends
  gamepad buttons as key codes, which the portal accepts, but the game
  reads only `Windows.Gaming.Input` gamepads, so it doesn't react. Use
  `shoot` to start somewhere instead.
- **Turn the console on.** It has to be on already, in Dev Mode.
