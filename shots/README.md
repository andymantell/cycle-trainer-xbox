# CI screenshots

The `windows-desktop` CI job draws the game with WARP (software rendering,
no GPU on the runner), so every picture costs 30 to 60 seconds. Only draw
what someone is going to look at.

If Andy's laptop and the Xbox are on and nobody is using the Xbox, get the
picture from the Xbox instead (through the "Drive the Xbox" thread): it is
quicker and shows the real hardware. Use a shots file when the Xbox isn't
available.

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
antialiasing settle), `--look <what>`, `--screen menu|title`, `--grass on|off`,
`--no-hud`. See `parseDemoOption` in game/core/stage_demo.cpp for the rest.
