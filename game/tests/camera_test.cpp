// The riding cameras (camera.h): their names and keys, where the chase and
// first-person cameras sit on a real road, how they follow it, and the
// lens, depth and level of detail each gets. No window.
#include <algorithm>
#include "paths.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>

#include "camera.h"
#include "profile.h"
#include "stage.h"

static int failures = 0;
#define CHECK(cond, ...)                               \
  do {                                                 \
    if (!(cond)) {                                     \
      failures++;                                      \
      std::printf("FAIL %s:%d: ", __FILE__, __LINE__); \
      std::printf(__VA_ARGS__);                        \
      std::printf("\n");                               \
    }                                                  \
  } while (0)

namespace {

void testNames() {
  CamMode m = CamMode::Cockpit;
  CHECK(nextCam(CamMode::Chase) == CamMode::Cockpit && nextCam(CamMode::Cockpit) == CamMode::Chase,
        "C swaps chase and first person");
  for (int i = 0; i < kCamModes; i++) {
    CamMode back = CamMode(kCamModes - 1 - i);
    CHECK(camFromKey(camKey(CamMode(i)), &back) && back == CamMode(i), "%s reads back", camKey(CamMode(i)));
  }
  CHECK(camFromKey("first", &m) && m == CamMode::Cockpit, "--camera first");
  CHECK(camFromKey("third", &m) && m == CamMode::Chase, "--camera third");
  CHECK(!camFromKey("helicopter", &m) && m == CamMode::Chase, "no such camera: left as it was");
  CHECK(!camFromKey("diorama", &m) && m == CamMode::Chase, "the diorama is gone");
}

// A rolling stage's road, with the rider in the lane 1.2 m right of the centre line.
struct OnRoad {
  Road road;
  float s;
  Vector3 rider;
};
OnRoad place(const Road& road, float s) {
  RoadPoint rp = road.at(s);
  return {road, s, Vector3Add(rp.pos, Vector3Scale(rp.right, 1.2f))};
}

void testShots() {
  WorkoutSpec spec = defaultSpec(Mode::Rolling);
  spec.seed = 7;
  Journey j(spec, false);
  Course c = j.nextCourse();
  Road road = buildRoad(c);
  auto flat = [](float, float) { return -1e9f; };
  for (float s = 0; s < c.length; s += 250) {
    OnRoad o = place(road, s);
    RoadPoint rp = road.at(s);
    // Chase: behind the rider, above their head, looking past them.
    CamShot ch = roadShot(CamMode::Chase, road, s, o.rider, 1, flat);
    Vector3 toEye = Vector3Subtract(ch.eye, o.rider);
    float behind = -Vector3DotProduct(toEye, rp.forward);
    CHECK(Vector3Distance(ch.eye, o.rider) > 4 && Vector3Distance(ch.eye, o.rider) < 12, "chase at %.0f: %.1f m off", s,
          Vector3Distance(ch.eye, o.rider));
    CHECK(behind > 2, "chase at %.0f: behind the rider (%.1f m)", s, behind);
    CHECK(ch.eye.y > o.rider.y + 1.8f || std::fabs(road.at(s - 6.5f).pos.y - rp.pos.y) > 0.5f,
          "chase at %.0f: above the rider's head", s);
    CHECK(Vector3DotProduct(Vector3Subtract(ch.target, o.rider), rp.forward) > 2, "chase at %.0f: looks past the rider", s);
    CHECK(ch.fovy == kChaseFov, "chase lens");
    // In the rider's lane: the line from the eye to the target passes the rider.
    Vector3 dir = Vector3Normalize(Vector3Subtract(ch.target, ch.eye));
    Vector3 off = Vector3Subtract(Vector3Subtract(o.rider, ch.eye), Vector3Scale(dir, Vector3DotProduct(Vector3Subtract(o.rider, ch.eye), dir)));
    CHECK(Vector3Length(off) < 3, "chase at %.0f: the rider is in the middle of the view (%.1f m off the line)", s, Vector3Length(off));
    // First person: at the rider's eyes, a touch forward, looking down the road.
    CamShot fp = roadShot(CamMode::Cockpit, road, s, o.rider, 3, flat);
    CHECK(std::fabs(fp.eye.y - o.rider.y - 1.45f) < 0.1f, "first person at %.0f: eye height", s);
    CHECK(Vector3Distance({fp.eye.x, 0, fp.eye.z}, {o.rider.x, 0, o.rider.z}) < 0.5f, "first person at %.0f: over the bike", s);
    CHECK(Vector3DotProduct(Vector3Subtract(fp.target, fp.eye), rp.forward) > 20, "first person at %.0f: looks ahead", s);
    CHECK(fp.fovy == kCockpitFov, "first-person lens");
    CamShot fp1 = roadShot(CamMode::Cockpit, road, s, o.rider, 1, flat);
    CHECK(Vector3Distance(fp.eye, fp1.eye) < 1e-4f, "the mouse wheel doesn't move first person");
  }
  // Zoom moves the chase camera, within limits.
  OnRoad o = place(road, 1000);
  float d1 = Vector3Distance(roadShot(CamMode::Chase, road, 1000, o.rider, 1, flat).eye, o.rider);
  float d3 = Vector3Distance(roadShot(CamMode::Chase, road, 1000, o.rider, 3, flat).eye, o.rider);
  float d0 = Vector3Distance(roadShot(CamMode::Chase, road, 1000, o.rider, 0.01f, flat).eye, o.rider);
  CHECK(d3 > d1 * 2 && d0 > 2.5f && d0 < d1, "zoom: %.1f, %.1f, %.1f m", d0, d1, d3);
  // Never under the ground.
  auto hill = [&](float, float) { return o.rider.y + 10; };
  CamShot ch = roadShot(CamMode::Chase, road, 1000, o.rider, 1, hill);
  CHECK(ch.eye.y >= o.rider.y + 11 - 1e-3f, "the chase camera stays above the ground");

  // Following: the first frame is where it wants to be; then the chase
  // camera eases, first person keeps its eye with the bike.
  RoadRig rig;
  CamShot a = roadShot(CamMode::Chase, road, 1000, o.rider, 1, flat);
  rig.follow(a, CamMode::Chase, 1.0f / 60);
  CHECK(Vector3Distance(rig.shot.eye, a.eye) < 1e-4f, "snapped on the first frame");
  OnRoad o2 = place(road, 1010);
  CamShot b = roadShot(CamMode::Chase, road, 1010, o2.rider, 1, flat);
  rig.follow(b, CamMode::Chase, 1.0f / 60);
  float moved = Vector3Distance(rig.shot.eye, a.eye), gap = Vector3Distance(a.eye, b.eye);
  CHECK(moved > 0 && moved < gap * 0.5f, "the chase camera eases (%.2f of %.2f m)", moved, gap);
  for (int i = 0; i < 300; i++) rig.follow(b, CamMode::Chase, 1.0f / 60);
  CHECK(Vector3Distance(rig.shot.eye, b.eye) < 0.01f, "and catches up");
  CamShot f = roadShot(CamMode::Cockpit, road, 1010, o2.rider, 1, flat);
  rig.follow(f, CamMode::Cockpit, 1.0f / 60);
  CHECK(Vector3Distance(rig.shot.eye, f.eye) < 1e-4f, "first person: the eye goes with the bike");
  CHECK(rig.shot.fovy == kCockpitFov, "and has its lens at once");
}

// Round the tight switchbacks of MTB singletrack, first person looks the
// way the bike is going (turned a little into the bend), never off to the
// side at the trail 30 m on, and turns smoothly from frame to frame.
void testSwitchbacks() {
  WorkoutSpec spec = defaultSpec(Mode::Rolling);
  spec.seed = 7;
  spec.bike = 1;  // mountain bike: singletrack
  Journey j(spec, false);
  Course c = j.nextCourse();
  Road road = buildRoad(c);
  auto flat = [](float, float) { return -1e9f; };
  // Degrees between the view and the bike's line, seen from above (+ right).
  auto offLine = [&](const CamShot& sh, float s) {
    RoadPoint rp = road.at(s);
    Vector3 d = Vector3Subtract(sh.target, sh.eye);
    return std::atan2(Vector3DotProduct(d, rp.right), Vector3DotProduct(d, rp.forward)) * RAD2DEG;
  };
  float sharpest = 0;
  for (float s = 0; s + 1 < c.length; s += 1)
    sharpest = std::max(sharpest, std::acos(std::clamp(Vector3DotProduct(road.at(s).forward, road.at(s + 1).forward), -1.0f, 1.0f)) * RAD2DEG);
  CHECK(sharpest > 5, "the singletrack has tight bends to test on (%.1f deg a metre)", sharpest);

  float worst = 0;
  for (float s = 0; s < c.length; s += 0.5f) {
    OnRoad o = place(road, s);
    o.rider = road.at(s).pos;  // the trail's single line
    CamShot fp = roadShot(CamMode::Cockpit, road, s, o.rider, 1, flat);
    float a = offLine(fp, s);
    worst = std::max(worst, std::fabs(a));
    CHECK(std::fabs(a) <= kCockpitTurnIn + 0.01f, "first person at %.1f m looks %.0f deg off the bike's line", s, a);
    // Not straight up or down, either.
    Vector3 d = Vector3Normalize(Vector3Subtract(fp.target, fp.eye));
    CHECK(std::fabs(d.y) < 0.5f, "first person at %.1f m: pitched %.2f", s, d.y);
  }
  CHECK(worst > 5, "it does turn into the bends (%.0f deg at most)", worst);

  // Riding it at 6 m/s, 60 frames a second: the eased view stays on the
  // bike's line and turns no faster than a head would.
  RoadRig rig;
  float worstRide = 0, fastest = 0, lastYaw = 0;
  for (int f = 0; f * 0.1f < c.length; f++) {
    float s = f * 0.1f;
    rig.follow(roadShot(CamMode::Cockpit, road, s, road.at(s).pos, 1, flat), CamMode::Cockpit, 1.0f / 60);
    worstRide = std::max(worstRide, std::fabs(offLine(rig.shot, s)));
    Vector3 d = Vector3Subtract(rig.shot.target, rig.shot.eye);
    float yaw = std::atan2(d.x, d.z) * RAD2DEG;
    if (f > 0) fastest = std::max(fastest, std::fabs(std::remainder(yaw - lastYaw, 360.0f)));
    lastYaw = yaw;
  }
  CHECK(worstRide < 45, "riding: the view at most %.0f deg off the bike's line", worstRide);
  CHECK(fastest < 3, "riding: it turns at most %.1f deg a frame", fastest);
}

// Over a rock garden only the bike and rider bounce: both cameras glide,
// yet still go up and down the hill it lies on, and down a drop.
void testGlide() {
  // A straight trail over rolling ground, 3 m up and down every 100 m.
  auto hill = [](float s) { return 3 * std::sin(s * 2 * PI / 100); };
  Road road;
  for (int i = 0; i <= 400; i++) {
    RoadPoint p{};
    p.pos = {float(i), hill(float(i)), 0}, p.forward = {1, 0, 0}, p.right = {0, 0, 1};
    road.pts.push_back(p);
  }
  // Rocks from 100 to 160 m, square-edged, up to 25 cm; at 250 m, a
  // 40 cm drop (the lip built up over the metres before it).
  Road::Over rocks, lip;
  rocks.from = 100, rocks.step = 0.125f;
  unsigned r = 7;
  float top = 0;
  for (int i = 0; i <= 480; i++) {
    if (i % 5 == 0) r = r * 1103515245u + 12345u, top = float((r >> 16) % 26) / 100;
    rocks.y.push_back(i == 0 || i == 480 ? 0 : top);
  }
  lip.from = 240, lip.step = 0.125f;
  for (int i = 0; i <= 80; i++) lip.y.push_back(i == 80 ? 0 : 0.4f * float(i) / 79);
  road.over = {rocks, lip};
  auto flat = [](float, float) { return -1e9f; };
  for (CamMode m : {CamMode::Chase, CamMode::Cockpit})
    for (float v : {2.0f, 5.0f, 9.0f}) {
      // The jolt: how fast the height's speed changes, m/s2; and how fast the view tips, deg/s.
      const float dt = 1.0f / 60;
      float jolt = 0, tips = 0, riderJolt = 0, off = 0, y[2]{}, ry[2]{}, pitch = 0;
      int f = 0;
      for (float s = 30; s < 350; s += v * dt, f++) {
        const Vector3 rider = road.at(s).pos;
        const CamShot c = roadShot(m, road, s, rider, 1, flat);
        const Vector3 d = Vector3Subtract(c.target, c.eye);
        const float p = std::atan2(d.y, std::hypot(d.x, d.z)) * RAD2DEG;
        const float at = m == CamMode::Chase ? s - 6.5f : s, up = m == CamMode::Chase ? 2.95f : 1.45f;
        if (f > 1) {
          jolt = std::max(jolt, std::fabs(c.eye.y - 2 * y[0] + y[1]) / (dt * dt));
          riderJolt = std::max(riderJolt, std::fabs(rider.y - 2 * ry[0] + ry[1]) / (dt * dt));
          tips = std::max(tips, std::fabs(p - pitch) / dt);
        }
        off = std::max(off, std::fabs(c.eye.y - up - hill(at)));
        y[1] = y[0], y[0] = c.eye.y, ry[1] = ry[0], ry[0] = rider.y, pitch = p;
      }
      CHECK(riderJolt > 20, "%s at %.0f m/s: the rider bounces (%.0f m/s2)", camKey(m), v, riderJolt);
      CHECK(jolt < 4, "%s at %.0f m/s: the camera doesn't (%.1f m/s2)", camKey(m), v, jolt);
      CHECK(tips < 10, "%s at %.0f m/s: nor does the view nod (%.1f deg/s)", camKey(m), v, tips);
      CHECK(off < 0.4f, "%s at %.0f m/s: it follows the hill (%.2f m off)", camKey(m), v, off);
    }
}

void testLensAndDepth() {
  CHECK(std::fabs(lodDistanceFor(kLongLensFov) - kLodDistance) < 1e-3f, "a long lens keeps the LOD distance");
  CHECK(lodDistanceFor(kChaseFov) < kLodDistance && lodDistanceFor(kChaseFov) >= kLodMin, "a wider lens: stand-ins nearer");
  CHECK(lodDistanceFor(kCockpitFov) == kLodMin && lodDistanceFor(120) == kLodMin, "but no nearer than kLodMin");
  CHECK(kLodMin < kStreamIn, "full detail is streamed in before the LOD distance (%.0f < %.0f)", kLodMin, kStreamIn);
  for (float fov = 18; fov < 90; fov += 5) CHECK(lodDistanceFor(fov + 5) <= lodDistanceFor(fov), "LOD distance falls with the lens");

  DepthRange d = overviewDepth(100);
  CHECK(d.nearPlane == 3 && d.fogStart == 110 && d.fogEnd == 1000 && d.farPlane == 60000, "the overview's depth as before");
  CHECK(overviewDepth(10).nearPlane == 1 && overviewDepth(1e6f).nearPlane == 400, "its near plane's limits");
  for (CamMode m : {CamMode::Chase, CamMode::Cockpit}) {
    DepthRange r = roadDepth(m);
    CHECK(r.nearPlane <= 0.5f && r.farPlane >= 20000, "%s sees from under a metre to the horizon", camKey(m));
    CHECK(r.fogStart < r.fogEnd && r.fogEnd < kRoadSceneryReach * 2, "%s: haze before the scenery stops", camKey(m));
    // 24-bit depth: what two surfaces 2 km off need between them.
    float step = 2000.0f * 2000.0f / (r.nearPlane * 16777216.0f);
    CHECK(step < 1.0f, "%s: depth steps of %.2f m at 2 km", camKey(m), step);
  }
}

// The camera is kept with the profile.
void testSaved() {
  std::string dir = std::string(TEST_TMP) + "/camera_test_cfg";
  std::filesystem::remove_all(dir);
  setSaveRoot(std::string(dir.c_str()) + "/cycle-trainer");
  Profiles ps;
  ps.load();
  if (ps.list.empty()) ps.list.push_back(Profile{});
  CHECK(ps.list[0].camera == int(CamMode::Chase), "a new profile has the chase (third person) camera");
  ps.list[0].camera = int(CamMode::Cockpit);
  ps.list.push_back(Profile{});
  ps.list[1].camera = int(CamMode::Chase);
  ps.save();
  Profiles back;
  back.load();
  CHECK(back.list.size() == 2, "two profiles");
  if (back.list.size() < 2) return;
  CHECK(back.list[0].camera == int(CamMode::Cockpit) && back.list[1].camera == int(CamMode::Chase), "each keeps its camera");
}

// Profiles saved with the diorama (the tilt-shift camera, since dropped),
// from before "camera_v" or after: they ride the chase camera; other
// choices are kept.
void testOldProfiles() {
  std::string dir = std::string(TEST_TMP) + "/camera_test_old";
  std::filesystem::remove_all(dir);
  setSaveRoot(std::string(dir.c_str()) + "/cycle-trainer");
  {
    Profiles ps;
    ps.load();
    ps.list.assign(3, Profile{});
    ps.save();  // to find where the file lives
  }
  std::string path;
  for (auto& e : std::filesystem::recursive_directory_iterator(dir))
    if (e.path().filename() == "profiles.json") path = e.path().string();
  CHECK(!path.empty(), "profiles.json written");
  if (path.empty()) return;
  std::ifstream in(path);
  std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  in.close();
  // Rewrite as an older version would have: no "camera_v", and the three
  // cameras in turn.
  auto strip = [&](const std::string& s) {
    std::string out = s;
    for (size_t at; (at = out.find("\"camera_v\":2,")) != std::string::npos;) out.erase(at, 13);
    for (size_t at; (at = out.find("\"camera_v\": 2,")) != std::string::npos;) out.erase(at, 14);
    return out;
  };
  text = strip(text);
  const char* keys[] = {"diorama", "cockpit", "chase"};
  size_t from = 0;
  for (const char* k : keys) {
    size_t at = text.find("\"camera\":", from);
    if (at == std::string::npos) break;
    size_t q1 = text.find('"', text.find(':', at) + 1), q2 = text.find('"', q1 + 1);
    text.replace(q1 + 1, q2 - q1 - 1, k);
    from = q1 + 1;
  }
  CHECK(text.find("camera_v") == std::string::npos, "old file has no camera_v");
  std::ofstream(path, std::ios::trunc) << text;
  Profiles old;
  old.load();
  CHECK(old.list.size() == 3, "three old profiles");
  if (old.list.size() < 3) return;
  CHECK(old.list[0].camera == int(CamMode::Chase), "an old diorama moves to the chase camera");
  // And one written as the diorama with "camera_v" (chosen after it stopped being the default).
  std::ofstream(path, std::ios::trunc) << text.substr(0, text.find("\"camera\":")) + "\"camera_v\":2," +
                                              text.substr(text.find("\"camera\":"));
  Profiles chosen;
  chosen.load();
  CHECK(chosen.list.size() == 3 && chosen.list[0].camera == int(CamMode::Chase), "a chosen diorama moves to chase too");
  CHECK(old.list[1].camera == int(CamMode::Cockpit), "an old first person is kept");
  CHECK(old.list[2].camera == int(CamMode::Chase), "an old chase is kept");
}

}  // namespace

int main() {
  testNames();
  testShots();
  testSwitchbacks();
  testGlide();
  testLensAndDepth();
  testSaved();
  testOldProfiles();
  if (failures) std::printf("%d failure(s)\n", failures);
  else std::printf("camera: all passed\n");
  return failures ? 1 : 0;
}
