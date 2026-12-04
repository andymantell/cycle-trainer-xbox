// Where the camera is and how a frame of a stage is lit and focused, for a
// still frame: the overview of the block, the diorama following the rider,
// or the chase and first-person cameras on the road. The values are
// cycle-trainer's Game::placeCamera and drawWorld once the camera has
// settled (no fly-in, no stage change), so a --shot from the Xbox build
// matches one from the Linux game.
#pragma once
#include <string>

#include "camera.h"
#include "graphics.h"
#include "scene.h"
#include "stage_draw.h"

enum class ShotView { Overview, Diorama, Chase, Cockpit };
bool shotViewFromKey(const std::string& key, ShotView* out);  // overview, follow|diorama, chase, cockpit|first

// Where the camera sits relative to what it looks at.
Vector3 cameraOffset(float dist, float yawDeg, float pitchDeg);
float wrapDeg(float a);

// The diorama camera's follow of the rider.
struct CameraRig {
  Vector3 target{};
  float yaw = 22;  // degrees
  int side = 1;
  bool snapped = false;
  void follow(const Stage& st, Vector3 riderPos, float s, float dt);
};

struct StageShot {
  FrameView frame;
  float viewRadius = 1e9f;
  ViewTuning tune;
  bool withRider = false;
  Matrix bike = MatrixIdentity();  // the rider's pose
  Ride ride;
};

// s: the rider's distance along the stage; w, h: the picture's size.
StageShot stageShot(const Stage& st, const Rider& rider, ShotView view, float s, float zoom, const GraphicsPreset& gfx,
                    int w, int h, float clock, float orbitDeg = 0);
