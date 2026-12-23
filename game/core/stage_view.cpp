#include "stage_view.h"

#include <algorithm>
#include <cmath>

#include "biome.h"
#include "lighting.h"
#include "material.h"
#include "noise.h"
#include "terrain.h"
#include "weather.h"

bool shotViewFromKey(const std::string& key, ShotView* out) {
  if (key == "overview") return *out = ShotView::Overview, true;
  if (key == "chase" || key == "third") return *out = ShotView::Chase, true;
  if (key == "cockpit" || key == "first") return *out = ShotView::Cockpit, true;
  return false;
}

Vector3 cameraOffset(float dist, float yawDeg, float pitchDeg) {
  float yaw = yawDeg * DEG2RAD, pitch = pitchDeg * DEG2RAD;
  return {dist * std::sin(yaw) * std::cos(pitch), dist * std::sin(pitch), -dist * std::cos(yaw) * std::cos(pitch)};
}

float wrapDeg(float a) {
  while (a > 180) a -= 360;
  while (a < -180) a += 360;
  return a;
}

// How far along the stage s is (0..1), as its weather moves on. (By the
// metre: far finer than a shadow's edge moves.) NAN: held still.
static float stageAlong(const Stage& st, float s) {
  return gLightMoves && !std::isnan(s) && st.course.length > 1 ? std::floor(s) / st.course.length : NAN;
}

// The way the stage heads overall (start to finish), for a low sun ahead
// and the way its weather comes. NAN: nowhere much (a loop).
static float stageAhead(const Stage& st) {
  if (st.road.pts.size() < 2) return NAN;
  const Vector3 a = st.road.pts.front().pos, b = st.road.pts.back().pos;
  return std::fabs(b.x - a.x) + std::fabs(b.z - a.z) > 50 ? std::atan2(b.z - a.z, b.x - a.x) : NAN;
}

Front stageFront(const Stage& st) {
  // The trail winds, so what counts is the way it heads while the shower is
  // there to be seen: coming, or going. Whichever of the two the trail
  // holds its line better over is the way round it has it (from the start
  // of that stretch to its end, against the trail between).
  const WeatherKind w = WeatherKind(st.course.weather);
  const auto& pts = st.road.pts;
  const float n = float(pts.size());
  auto heads = [&](FrontStretch k, float* bearing) {
    if (n < 100 || k.to <= k.from) return 0.0f;
    const size_t i = size_t(k.from * (n - 1)), j = size_t(k.to * (n - 1));
    const float x = pts[j].pos.x - pts[i].pos.x, z = pts[j].pos.z - pts[i].pos.z;
    *bearing = std::atan2(z, x);
    return std::sqrt(x * x + z * z) / float(j - i);
  };
  float before = 0, after = 0;
  const float straightBefore = heads(frontBefore(w), &before), straightAfter = heads(frontAfter(w), &after);
  bool meets = straightBefore > straightAfter;
  if (gWeatherFronts == 2 && straightBefore > 0) meets = true;
  if (gWeatherFronts == 3) meets = false;
  return stageFront(meets ? before : after, meets, st.course.seed, st.course.surveyed());
}

RainNow stageRain(const Stage& st, float s) {
  if (biome(st.course.biome).light.glow > 0) return {};
  return weatherRain(WeatherKind(st.course.weather), stageAlong(st, s), gWeatherFronts > 0);
}

Vector2 stageWindWay(const Stage& st) {
  if (gWeatherFronts > 0 && weatherHasFront(WeatherKind(st.course.weather))) {
    const float a = stageFront(st).toward;
    return {std::cos(a), std::sin(a)};
  }
  return windToward(st.course);
}

WindNow stageWind(const Stage& st, float s) {
  WindNow w = windFor(st.course, WeatherKind(st.course.weather), stageAlong(st, s));
  w.toward = st.windWay;
  return w;
}

Light stageLight(const Stage& st, float s) {
  // The stage's low ground, where a morning's mist lies: the lowest of
  // the road's line (the valley floor it runs along).
  float low = 0;
  bool any = false;
  for (size_t i = 0; i < st.road.pts.size(); i += 20)
    if (!any || st.road.pts[i].pos.y < low) low = st.road.pts[i].pos.y, any = true;
  Light l = biome(st.course.biome).light;
  if (st.course.surveyed()) {
    // A real place's ground (only Lustleigh Cleave so far, in the autumn
    // woods' light, which already has its granite and churned mud): the
    // Dartmoor bridleways are stony. (Dry-grass patches through the turf
    // were tried: under the woods' palette they read as bare sand.)
    l.ground.slot[int(Material::Dirt) - 1].layer = materialLayer("stony_path");
  }
  const float along = stageAlong(st, s);
  const float ahead = stageAhead(st);
  const Front front = stageFront(st);
  return weatherLight(l, st.course.biome, WeatherKind(st.course.weather), low, ahead, along, gWeatherFronts > 0 ? &front : nullptr);
}

StageShot stageShot(const Stage& st, const Rider& rider, ShotView view, float s, float zoom, const GraphicsPreset& gfx,
                    int w, int h, float clock, float orbitDeg) {
  StageShot out;
  FrameView& f = out.frame;
  Camera3D& cam = f.cam;
  cam.up = {0, 1, 0};
  cam.projection = CAMERA_PERSPECTIVE;
  f.time = clock;
  const BlockView bv = blockOf(st);
  out.tune.lodDistance = kLodDistance * gfx.lodScale;
  out.tune.farShadow = gfx.farShadowDistance;

  if (view == ShotView::Overview) {
    // An aerial photo of the woods and lakes: near enough that the block
    // fills the frame at any bearing (its narrower side across the long
    // lens's width), its far edge lost in the haze. (Out at 2.5 times its
    // longer side, the whole block sat in the frame as a tile, the bare
    // land round it a hard edge: Xbox 0.1.454.58.)
    const Terrain& t = *st.terrain;
    const float across = std::min(t.maxX - t.minX, t.maxZ - t.minZ);
    cam.target = bv.centre;
    cam.target.y = t.heightAt(bv.centre.x, bv.centre.z);
    cam.position = Vector3Add(cam.target, cameraOffset(across * 1.6f, 25 + clock * 3, 32));
    cam.fovy = kLongLensFov;
    f.lens.depth = DepthRange{1, 60000, 0, 0};
    f.lens.focusY = 0.55f;
    f.lens.bandHalf = 0.35f;  // (0.16: a tilt-shift toy town; a photo keeps most of it sharp)
    f.lens.radius = 7;
    f.shadowCentre = cam.target;
    f.shadowExtent = bv.size * 1.4f;
  } else {
    out.withRider = true;
    out.ride.s = s;
    out.ride.v = 8;
    out.bike = rider.pose(st.road, st.course, out.ride);
    Vector3 riderPos{out.bike.m12, out.bike.m13, out.bike.m14};
    CamMode m = view == ShotView::Chase ? CamMode::Chase : CamMode::Cockpit;
    RoadRig rig;
    rig.follow(roadShot(m, st.road, s, riderPos, zoom, [&](float x, float z) { return st.terrain->heightAt(x, z); }),
               m, 10);
    cam.position = rig.shot.eye;
    cam.target = rig.shot.target;
    if (orbitDeg != 0) {
      // Round the rider (in first person, the head turning).
      auto turn = [&](Vector3 p) {
        const float a = orbitDeg * DEG2RAD, dx = p.x - riderPos.x, dz = p.z - riderPos.z;
        return Vector3{riderPos.x + dx * std::cos(a) - dz * std::sin(a), p.y, riderPos.z + dx * std::sin(a) + dz * std::cos(a)};
      };
      cam.position = turn(cam.position), cam.target = turn(cam.target);
      cam.position.y = std::max(cam.position.y, st.terrain->heightAt(cam.position.x, cam.position.z) + 1.2f);
    }
    cam.fovy = rig.shot.fovy;
    f.lens.depth = roadDepth(m);
    f.lens.depth.fogEnd = gfx.roadFogEnd;
    f.lens.bandHalf = 1.2f;  // all of it sharp (behind the menu, game.cpp blurs it)
    f.lens.radius = 0;
    out.tune.lodDistance = lodDistanceFor(cam.fovy) * gfx.lodScale;
    out.tune.sceneryReach = gfx.roadSceneryReach;
    out.tune.drawRider = m != CamMode::Cockpit;
    Vector3 fwd = Vector3Subtract(cam.target, cam.position);
    fwd.y = 0;
    if (gShadowFade) {
      // The far shadow map over much more of the land ahead (Andy
      // 2026-12-17: shadows popping in along a line ~180 m ahead): from
      // 70 m behind the camera to 410 m in front, 240 m either side, a
      // texel ~0.23 m (2048) where only the far scenery reads it; its edge
      // fades out (world_ps shadowFrom). Its centre moves in 8 m steps,
      // so the map holds still between them and is redrawn only every
      // few frames (Renderer::frame kFarShadowEvery).
      Vector3 c = Vector3Add(cam.position, Vector3Scale(Vector3Normalize(fwd), 170));
      c.x = std::round(c.x / 8) * 8, c.z = std::round(c.z / 8) * 8;
      c.y = std::round(cam.position.y / 8) * 8;
      f.shadowCentre = c;
      f.shadowExtent = 480;
    } else {
      f.shadowCentre = Vector3Add(cam.position, Vector3Scale(Vector3Normalize(fwd), 70));
      f.shadowExtent = 220;
    }
    Vector2 sp = worldToScreen(riderPos, cam, w, h);
    f.lens.focusY = std::clamp(sp.y / float(h), 0.15f, 0.85f);
  }
  f.light = stageLight(st, s);
  f.wind = stageWind(st, s), f.windMap = &st.wind;
  const Terrain& t = *st.terrain;
  f.horizon = {t.centreX, t.centreZ, t.horizonStart, t.horizonEnd};
  return out;
}
