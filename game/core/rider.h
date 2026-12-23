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
  float sink = 0;  // how far it has settled into soft ground (rut.h RutTrail::kSettle), metres
  float trailOffset = 0.0f;  // the same on a mountain bike's singletrack

  // Bike geometry in model space (X forward, Y up), matching the Blender scripts.
  struct Geometry {
    Vector3 rear, front, bb;
    Vector2 hip;
    Vector3 headBottom, headTop;  // two points on the steering axis
    Vector3 shoulder, hand;       // the right arm's (+Z) shoulder and where its hand holds the bar
    float wheelbase;
    Vector2 neck;                 // what the head turns about: the middle of the neck at the collar (build_rider.py HEAD_PIVOT)
  };
  // How far the bars are turned (radians about the steering axis, + to the
  // right) for this bend at this speed: what pose() last worked out.
  float steer() const { return steer_; }
  // How far ahead of the bike's origin each wheel touches the ground
  // (metres along the road): 0 the rear, 1 the front.
  float wheelX(int wheel) const { return wheel ? g_.front.x : g_.rear.x; }
  // The suspension (mountain bike): how far each wheel has come up into
  // the bike from where it sits at sag, in metres measured upright, rear
  // then front. pose() works it out as it rides over the ground.
  float travel(int wheel) const { return susp_.d[wheel]; }
  // Where the rider is looking (radians, his head against the bike): yaw +
  // to the right, into the bend ahead; pitch + up; roll + his head's top to
  // the right (it stays nearer level than the bike as it leans). What
  // pose() last worked out; draw() turns his head by it (both bikes).
  struct Look {
    float yaw = 0, pitch = 0, roll = 0;
  };
  Look look() const { return {look_.yaw, look_.pitch, look_.roll}; }
  // The most the head turns, nods and tips (radians).
  static constexpr float kLookYaw = 0.61f, kLookUp = 0.14f, kLookDown = 0.20f, kLookRoll = 0.21f;
  // How far ahead he looks (metres along the road), and the distance
  // ridden over which his head comes round to it.
  static constexpr float kLookAhead = 10.0f, kLookEase = 1.2f;
  // Where he looks, eased along the road (by the distance ridden, as the
  // suspension is stepped): s is where it was last worked out.
  struct Looking {
    float s = -1e9f;
    float yaw = 0, pitch = 0, roll = 0;
  };
  // k moved on to course distance s, looking towards yaw and pitch with
  // the bike leaning by lean (radians, + its top to the right): each kept
  // to what a neck does, then eased (a jump of more than a few metres, or
  // the first call, goes straight there; going back holds still).
  static void follow(Looking& k, float s, float yaw, float pitch, float lean);
  // How much of what the wheels throw up lands on a point of the rider or
  // the bike, 0..1 (the mountain bike's): p and its normal n in the bike's
  // space, as the parts are put together at rest. Low down and behind the
  // rear wheel most: the tyres, the shoes and shins, the seat of the
  // shorts and up the middle of the back, the down tube and fork from the
  // front wheel. Each part's vertices carry it to the shader (Soup::blend,
  // material 255; world_ps riderMud).
  static float splash(Vector3 p, Vector3 n);
  // The mountain bike's rear linkage with the rear axle d up from sag
  // (model space): the swingarm's, rocker's and seatstays' turns
  // (radians, about Z), the rear axle, where the stays meet the rocker,
  // the shock's eye and its length eye to mount.
  struct Linkage {
    float swing = 0, rocker = 0, stays = 0;
    Vector3 rear{}, top{}, eye{};
    float shock = 0;
  };
  static Linkage linkage(float d);

 private:
  Bike bike_ = Bike::Road;
  Geometry g_{};
  Mesh frame_{}, front_{}, armR_{}, armL_{}, wheel_{}, crank_{}, pedal_{}, body_{}, thigh_{}, shin_{}, foot_{};
  Mesh head_{};  // the head, neck and helmet (and glasses, straps, hair), turned about the collar
  Mesh lowers_{}, swing_{}, stays_{}, rocker_{}, shock_{}, damper_{};  // the suspension's moving parts (mountain bike)
  mutable float steer_ = 0;
  // Each end of the bike rides on a spring over its wheel: h is that end's
  // height (where the ground would be under it at sag), v its speed up.
  struct Suspension {
    float s = -1e9f;
    float h[2]{}, v[2]{}, ground[2]{}, d[2]{};
  };
  mutable Suspension susp_;
  mutable Looking look_;
};
