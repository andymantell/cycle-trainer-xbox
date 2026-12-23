// Trailhead's title card: the emblem (a dusty singletrack winding up a
// canyon slope at sunset, in a disc) and the name, on warm charcoal. Shown
// while the game loads, then faded out over the menu. Drawn with the 2D
// calls (draw2d.h), so it builds and is tested on Linux.
#pragma once
#include "draw2d.h"

constexpr const char* kGameName = "Trailhead";
constexpr const char* kTagline = "Ride somewhere real";

// The emblem: a disc of radius r centred on c. alpha fades all of it.
void drawEmblem(Vector2 c, float r, float alpha = 1);

// The whole card over the screen. font: Fredoka (any size; it is scaled).
// note: a line along the bottom ("Loading..."), or empty. alpha fades it
// out over whatever is behind (0: nothing drawn).
void drawTitleCard(const Font& font, const char* note, float alpha = 1);

// The country behind the ride screen till there is a world to draw there
// (TrainerGame::beginBackdrop): the emblem's canyon at dusk over the whole
// screen (the menu has its own shade under it). alpha fades it out
// over the world.
void drawMenuLand(float alpha = 1);

// How opaque the card is `t` seconds after the menu first shows: held for
// a moment, then faded out over kTitleFade seconds.
constexpr float kTitleHold = 0.6f, kTitleFade = 0.9f;
float titleCardAlpha(float t);
