#include "stage_view.h"

#include <algorithm>
#include <cmath>

#include "biome.h"
#include "noise.h"
#include "terrain.h"

bool shotViewFromKey(const std::string& key, ShotView* out) {
  if (key == "overview") return *out = ShotView::Overview, true;
  if (key == "follow" || key == "diorama") return *out = ShotView::Diorama, true;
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

void CameraRig::follow(const Stage& st, Vector3 riderPos, float s, float dt) {
  RoadPoint rp = st.road.at(s);
  Vector3 want = Vector3Lerp(riderPos, st.road.at(s + 12).pos, 0.35f);
  want.y += 1.0f;
  // Look from whichever side is lower; change sides only when the other
  // is clearly lower.
  auto groundAt = [&](int sd) {
    Vector3 p = Vector3Add(rp.pos, Vector3Scale(rp.right, sd * 45.0f));
    return st.terrain->heightAt(p.x, p.z);
  };
  if (groundAt(-side) < groundAt(side) - 12) side = -side;
  Vector3 dir = Vector3Normalize(Vector3Subtract(Vector3Scale(rp.right, float(side)), Vector3Scale(rp.forward, 0.4f)));
  float wantYaw = std::atan2(dir.x, -dir.z) * RAD2DEG;
  if (!snapped) {
    target = want;
    yaw = wantYaw;
    snapped = true;
  }
  target = Vector3Lerp(target, want, 1 - std::exp(-dt * 3.0f));
  yaw += wrapDeg(wantYaw - yaw) * (1 - std::exp(-dt * 0.35f));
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
    cam.target = bv.centre;
    cam.position = Vector3Add(bv.centre, cameraOffset(bv.size * 2.5f, 25 + clock * 3, 40));
    cam.fovy = kDioramaFov;
    f.lens.depth = DepthRange{1, 60000, 0, 0};
    f.lens.focusY = 0.55f;
    f.lens.bandHalf = 0.16f;
    f.lens.radius = 7;
    f.shadowCentre = cam.target;
    f.shadowExtent = bv.size * 1.4f;
  } else {
    out.withRider = true;
    out.ride.s = s;
    out.ride.v = 8;
    out.bike = rider.pose(st.road, st.course, out.ride);
    Vector3 riderPos{out.bike.m12, out.bike.m13, out.bike.m14};
    if (view == ShotView::Diorama) {
      CameraRig rig;
      rig.follow(st, riderPos, s, 10);
      cam.target = rig.target;
      cam.position = Vector3Add(rig.target, cameraOffset(100 * zoom, 25 + wrapDeg(rig.yaw - 25) + orbitDeg, 36));
      cam.fovy = kDioramaFov;
      f.lens.depth = DepthRange{1, 60000, 0, 0};
      f.lens.bandHalf = 0.06f;
      f.lens.radius = 9;
      f.shadowCentre = cam.target;
      f.shadowExtent = 180 * zoom;
      out.viewRadius = Vector3Distance(cam.position, cam.target) * 0.55f + 120;
      // Singletrack in the woods: keep the line of sight to the rider clear.
      if (st.course.bike == Bike::Mtb) f.peek = {riderPos.x, riderPos.y + 0.9f, riderPos.z, kPeekRadius};
    } else {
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
      f.lens.bandHalf = 1.2f;  // no tilt-shift from the road
      f.lens.radius = 0;
      out.tune.lodDistance = lodDistanceFor(cam.fovy) * gfx.lodScale;
      out.tune.sceneryReach = gfx.roadSceneryReach;
      out.tune.drawRider = m != CamMode::Cockpit;
      Vector3 fwd = Vector3Subtract(cam.target, cam.position);
      fwd.y = 0;
      f.shadowCentre = Vector3Add(cam.position, Vector3Scale(Vector3Normalize(fwd), 70));
      f.shadowExtent = 220;
    }
    Vector2 sp = worldToScreen(riderPos, cam, w, h);
    f.lens.focusY = std::clamp(sp.y / float(h), 0.15f, 0.85f);
  }
  f.light = biome(st.course.biome).light;
  const Terrain& t = *st.terrain;
  f.horizon = {t.centreX, t.centreZ, t.horizonStart, t.horizonEnd};
  return out;
}
