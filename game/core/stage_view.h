// Where the camera is and how a frame of a stage is lit and focused, for a
// still frame: the overview of the block (for checking a stage, --view
// overview), or the chase and first-person cameras on the road. The values are
// cycle-trainer's Game::placeCamera and drawWorld once the camera has
// settled (no fly-in, no stage change), so a --shot from the Xbox build
// matches one from the Linux game.
#pragma once
#include <cmath>
#include <string>

#include "camera.h"
#include "graphics.h"
#include "scene.h"
#include "stage_draw.h"
#include "weather.h"
#include "wind.h"

enum class ShotView { Overview, Chase, Cockpit };
bool shotViewFromKey(const std::string& key, ShotView* out);  // overview, chase|third, cockpit|first

// Where the camera sits relative to what it looks at.
Vector3 cameraOffset(float dist, float yawDeg, float pitchDeg);
float wrapDeg(float a);

struct StageShot {
  FrameView frame;
  float viewRadius = 1e9f;
  ViewTuning tune;
  bool withRider = false;
  Matrix bike = MatrixIdentity();  // the rider's pose
  Ride ride;
};

// The stage's light: its biome's under its weather (weather.h).
// s: how far along it the rider is (m), for the weather and the sun to have
// moved on (weather.h, lighting.h gLightMoves); NAN: at its most typical.
Light stageLight(const Stage& st, float s = NAN);
// The rain and the wet of that light, for the sound: the rain heard is the
// rain seen. None under a night city's own light.
RainNow stageRain(const Stage& st, float s = NAN);
// The way its shower travels and where the sun stands to it (weather.h
// Front), for a weather that brings one: the same all along the stage.
Front stageFront(const Stage& st);
// The wind there (wind.h), and the way it blows: a shower comes on it.
Vector2 stageWindWay(const Stage& st);
WindNow stageWind(const Stage& st, float s = NAN);

// s: the rider's distance along the stage; w, h: the picture's size.
StageShot stageShot(const Stage& st, const Rider& rider, ShotView view, float s, float zoom, const GraphicsPreset& gfx,
                    int w, int h, float clock, float orbitDeg = 0);
