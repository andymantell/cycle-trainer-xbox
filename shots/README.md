# CI screenshots

The `windows-desktop` CI job draws the game with WARP (software rendering,
no GPU on the runner), so every picture costs 30 to 60 seconds. Only draw
what someone is going to look at.

If Andy's laptop and the Xbox are on and nobody is using the Xbox, get the
picture from the Xbox instead (through the "Drive the Xbox" thread): it is
quicker and shows the real hardware. Use a shots file when the Xbox isn't
available.

## The same file on the Xbox, in one launch

```
python tools/xbox.py shots shots/autumn-woods.txt out-dir [--each="--lineup on"]
```

The game reads the whole list at start (`shot-list.txt` in LocalState),
builds each stage once for every line that shares it, and for each line
moves the rider and camera, cuts the antialiasing, exposure and shadow
history, draws 16 frames without vsync, and saves the frame itself as a JPEG
in LocalState\shots (no Device Portal screenshot, no relaunch). It closes
when done, leaving `report.txt` with each picture's time. The laptop pulls
the pictures while the rest are drawn. Lines that only differ in `--s`,
`--view`, `--zoom`, `--look` or the renderer switches (`--gi`, `--clouds`,
...) share a stage; any other option builds a new one. The game runs the lines
grouped by stage (in the order each stage first appears, each stage's lines
in their own order), so a list that alternates, such as `chase-900`,
`chase-900-old`, `chase-2200`, `chase-2200-old`, still builds each stage
once. Extra per-line options: `--frames N` (frames from
the camera's cut to the picture; a line at the same camera as the one
before carries on from its frames, so `--frames 4`, `--frames 8`, ... at one
place shows the settling), `--format png`, `--hud on` (a list's pictures are of the land alone unless a
line asks for the HUD). `--screen menu|title`,
`--probe`, the tour and bird mode aren't done in a list.

A clip (`--clip N`) saves every frame as `<name>-cNNN`; on the Xbox, once
the list is done, the game packs each clip's frames into one plain
`<name>.tar` (one fetch instead of hundreds) and `xbox.py shots` unpacks it
into the out folder. When every file has come down at the size the console
lists, `xbox.py shots` clears them off the console: a launch with
`clear-shots.txt` in LocalState makes the game delete the `.jpg`, `.png`,
`.tar`, `.part` and `.txt` files in LocalState\shots (nothing else, nothing
outside it) and close before loading anything, a second or two where the
Device Portal took ~1.3 s a file (~40 min for an 1800-frame clip run).
`--keep-on-console` skips that; `xbox.py clear-shots` does it on its own. A run refuses to start over files another run left (they may not be copied off yet) unless given `--clear-old`.

The desktop does the same with `trainer_desktop --shot-list shots/x.txt
--out dir` (PNGs, one frame each unless `--frames`).

- `core.txt` is drawn on every run. Keep it to a handful.
- A PR that needs pictures adds its own file here, such as
  `autumn-woods.txt`, and **deletes it before merging**. CI warns about any
  file other than `core.txt`.

Each line is a name, then the desktop exe's options. The picture is
`shot-<name>.png` in the run's `desktop` artifact. Blank lines and lines
starting with `#` are ignored. `--warp --no-probe` are added for you.

```
# The woods from the trail, and the same spot from above
woods-chase --view chase --bike mtb --mode rolling --biome autumn --seed 6 --s 99
woods-overview --view overview --bike mtb --mode rolling --biome autumn --seed 6
# Water from the ground (each of these takes minutes under WARP)
look-fall --view chase --no-hud --frames 8 --biome fjord --s 150 --look fall
```

Names use lower-case letters, digits and dashes. Useful options: `--view
chase|cockpit|overview`, `--bike mtb`, `--mode rolling`, `--biome <key>`,
`--seed <n>`, `--s <metres>`, `--frames <n>` (more frames let the
antialiasing settle), `--look <what>` (a model's name works, such as `lantern:2` or `bramble_:0`: the Nth nearest to `--s`), `--screen menu|title`, `--grass new|old|off`,
`--no-hud`. See `parseDemoOption` in game/core/stage_demo.cpp for the rest.

## GPU probes on the Xbox: time only what the change is about

The probe (core/gpu_probe.h) times one configuration after another at a
place, each changing one thing from the baseline, about 1.75 s each. Ask for
the narrow set your change needs, not the lot:

```
python tools/probe_for.py origin/main...HEAD        # e.g. "trees,bark": the tags your files touch
python tools/xbox.py probe out.txt --probe "woods@autumn;woods@spring" --probe-only trees,bark
```

- `--probe-only` takes tags (res shadows scenery trees land grass detail
  rocks rider fauna post bark lod weather clouds water light) or words of the
  configurations' names; the two baselines always run.
- `--probe-only baseline`: just the baselines, a few seconds a place. Enough
  for "what does the frame cost now", against main or an `--x old` launch.
- No `--probe-only`: the core set of 18. `--probe-only all`: every one (57).
- A new feature with an "as before" switch adds a probe configuration with
  its tag, so `probe_for.py` picks it up for later changes.

## Turntables (videos)

A change to the land's shape often hides in a still and shows at once when
the view moves. `--orbit DEG` turns the riding camera round the rider (use
`--zoom 3.8` to stand it 25 m back), and `tools/turntable.py` writes a list of
those steps and makes a 30 fps video (or GIF) from the pictures. Use 1 degree
steps (360) so it plays smoothly; 36 steps was a slideshow:

```
python tools/turntable.py list shots/tt.txt moor 360 --pair "--erosion off" -- --bike mtb --biome moor --seed 6 --view chase --s 1300 --zoom 3.8
python tools/xbox.py shots shots/tt.txt out
python tools/turntable.py video out moor moor.mp4   # or: gif out moor moor.gif
```

With `--pair`, the video shows the two side by side (new, before).

## A/B swipe page

`tools/abswipe/abswipe.py` makes a page where you drag a divider across the
picture to wipe between new and before, for stills or turntables (videos play
in sync, with frame stepping and a Flip button):

```
python tools/turntable.py video out moor moor.mp4 --stack     # new above before, one video
python tools/abswipe/abswipe.py ab --title "Moor" --stack turntable moor.mp4 still out/a.jpg out/b.jpg
```

Open ab/index.html, or publish the folder as a page.
