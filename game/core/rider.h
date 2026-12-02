// The rider and bike, put together each frame from the parts made in
// Blender: the frame and body fixed, the wheels and cranks turning, and
// each leg solved as two bones from the hip to its pedal.
#pragma once
#include <functional>

#include "meshes.h"
#include "profile.h"
#include "rl.h"
#include "ride.h"
#include "road.h"

class Rider {
 public:
  void load(const Jersey& kit, Bike bike = Bike::Road);
  void unload();
  // The bike's world transform for where the rider is on the road.
  Matrix pose(const Road& road, const Course& course, const Ride& ride) const;
  // Calls draw(mesh, model matrix) for each part; the renderer draws them.
  void draw(const std::function<void(const Mesh&, Matrix)>& draw, Matrix bike, const Ride& ride) const;

  float laneOffset = 1.3f;   // metres right of the centre line
  float trailOffset = 0.0f;  // the same on a mountain bike's singletrack

  // Bike geometry in model space (X forward, Y up), matching the Blender scripts.
  struct Geometry {
    Vector3 rear, front, bb;
    Vector2 hip;
  };

 private:
  Bike bike_ = Bike::Road;
  Geometry g_{};
  Mesh frame_{}, wheel_{}, crank_{}, pedal_{}, body_{}, thigh_{}, shin_{}, foot_{};
};
