#include "trail_character.h"

#include "biome.h"
#include "noise.h"

bool gTrailKinds = true;

TrailCharacter trailCharacter(const Course& c) {
  if (!gTrailKinds || c.bike != Bike::Mtb || c.plan.on || c.place || c.biome == BiomeId::CoastPath) return TrailCharacter::Mixed;
  const float r = hash01(int(c.seed), 3, 6211u);
  if (c.isClimb()) return r < 0.7f ? TrailCharacter::Switchback : TrailCharacter::Tech;
  // (A groomed snow trail has no roots or rock showing.)
  if (biome(c.biome).snowy) return r < 0.6f ? TrailCharacter::Flow : TrailCharacter::Mixed;
  return r < 0.36f ? TrailCharacter::Flow : r < 0.72f ? TrailCharacter::Tech : TrailCharacter::Mixed;
}

const char* trailCharacterName(TrailCharacter t) {
  switch (t) {
    case TrailCharacter::Flow: return "Flow trail";
    case TrailCharacter::Tech: return "Technical trail";
    case TrailCharacter::Switchback: return "Switchback climb";
    default: return "";
  }
}

const char* trailCharacterNote(TrailCharacter t) {
  switch (t) {
    case TrailCharacter::Flow: return "Linked bends, berms and rollers";
    case TrailCharacter::Tech: return "Tight turns, roots and rock";
    case TrailCharacter::Switchback: return "Hairpin after hairpin to the top";
    default: return "";
  }
}

CharacterMix characterMix(TrailCharacter t) {
  switch (t) {
    case TrailCharacter::Flow: return {{3.5f, 0.1f, 0.35f}, 0.85f, 1};
    case TrailCharacter::Tech: return {{0.2f, 1.8f, 1.2f}, 1.0f, 0};
    case TrailCharacter::Switchback: return {{0.4f, 1.3f, 0.8f}, 1.2f, 0};
    default: return {};
  }
}
