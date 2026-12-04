# Trailhead's look

The game is called **Trailhead**, with the line "Ride somewhere real". It's a
mountain bike game, so the emblem is a dusty singletrack winding up a canyon
slope at sunset, between pines, in a disc ([emblem.svg](emblem.svg)). No
tarmac, no road lines, no race furniture.

- Name and text: Fredoka (the game's font), cream `#F4E6D0`.
- Background: warm charcoal, `#1D1A18` (the console's splash colour).
- Emblem colours: dusk `#3A2E3A` to `#E9925A`, sun `#FBD77A`, rock `#D9662C`,
  slope `#C0612E` to `#7E3315`, trail `#F2D3A6`, pines `#3F4A2A`.

Where it shows:

- The console's splash and tiles: `game/uwp/Assets` (100% and 200% scale),
  made from the SVG.
- The game's title card, drawn in code while the game loads and faded out
  over the menu: `game/core/title_card.cpp` (the emblem's shapes follow the
  SVG).
- The bridge's start-up screen and colours: `firmware/lib/bridge_core`.

The package identity stays `CycleTrainerXbox` (see the manifest).
