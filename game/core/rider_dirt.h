// Mud building up on the rider and the bike (Andy, 2026-12-22): ride wet,
// muddy trail and it collects where the wheels throw it (Rider::splash:
// tyres, shoes and shins, the seat of the shorts and up the back, the down
// tube and the fork), first in the most-splashed places and spreading from
// them; on dry dusty trails it is dust instead, a paler film. It is the
// colour of the ground it came off. On firm clean ground it slowly dries,
// pales and flakes away; rain and a ford wash some of it off.
//
// One amount for the whole ride (no simulation of where each fleck went):
// the shader lays it by each vertex's share (world_ps, riderMud).
#pragma once
#include "rl.h"

struct RiderDirt {
  float amount = 0;  // 0 clean .. 1 caked
  float wet = 0;     // 1 fresh and wet (it shines) .. 0 dried on, or dust
  float dust = 0;    // how much of it is dust or snow, a film, not spattered mud (0..1)
  Vector3 colour{0.10f, 0.075f, 0.055f};  // its own colour (linear), dry

  // What the ground under the rear wheel gives off (Particles::kickAt,
  // trackGround) and the weather on it.
  struct Ground {
    float mud = 0;     // 0..1: wet mud thrown up
    float dust = 0;    // 0..1: dust, sand
    float snow = 0;    // 0..1: powder snow
    float splash = 0;  // > 0: through water (a ford, a puddle)
    bool puddle = false;  // the water is a muddy puddle's (more mud), not a stream's (which washes it off)
    Color tint{0x5a, 0x48, 0x38, 255};  // the trail's colour there (sRGB)
    float rain = 0;    // 0..1 falling now
    float soaked = 0;  // 0..1 how wet the weather has left the ground
  };
  // Ridden `metres` over it in `seconds`.
  void ride(const Ground& g, float metres, float seconds);

  // For the frame (FrameView::riderMud, riderMudLook): the colour as it
  // looks now (wet mud is darker) with the amount, and how it lies: x its
  // sheen, y how soft its edges are (spattered mud .. a film of dust), z
  // how much it hides what is under it.
  Vector4 shade() const;
  Vector4 lie() const;

  // Metres of the deepest mud that cake a clean rider half way, and of the
  // dustiest trail to dust one as far as dust goes (kDustMost).
  static constexpr float kMudMetres = 180, kDustMetres = 700, kDustMost = 0.55f;
  // Metres of clean firm ground that shed it all, and seconds of a downpour
  // there that wash it all off.
  static constexpr float kShedMetres = 9000, kWashSeconds = 400;
  static constexpr float kDrySeconds = 150;  // for wet mud to dry on
};
