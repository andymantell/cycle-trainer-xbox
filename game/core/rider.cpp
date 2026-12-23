#include "rider.h"

#include <algorithm>
#include <cmath>


namespace {
// Bike geometry in model space (X forward, Y up, Z to the right), matching
// blender/assets.py (road) and blender/biomes.py (mountain bike).
// (tools/rider/build_rider.py: ROAD and MTB head_bot/head_top, hood/grip
// and hand_z, and the shoulder its body() works out.)
const Rider::Geometry kRoad{{-0.5f, 0.34f, 0},     {0.5f, 0.34f, 0},          {-0.08f, 0.27f, 0}, {-0.25f, 1.0f},
                            {0.352f, 0.695f, 0},   {0.31f, 0.835f, 0},        {0.161f, 1.356f, 0.166f},
                            {0.505f, 0.915f, 0.2f}, 1.0f,                 {0.250f, 1.425f}};
const Rider::Geometry kMtb{{-0.62f, 0.372f, 0},    {0.625f, 0.372f, 0},       {-0.182f, 0.297f, 0}, {-0.270f, 1.042f},
                           {0.3568f, 0.8322f, 0},  {0.303f, 0.945f, 0},       {0.030f, 1.448f, 0.166f},
                           {0.306f, 1.03f, 0.335f}, 1.245f,              {0.098f, 1.517f}};
const float kCrank = 0.17f, kThigh = 0.44f, kShin = 0.45f;
// The mountain bike's rear linkage (tools/rider/build_rider.py, MTB.pivot
// and the rest): the main pivot, the rocker's pivot, the seatstays' top and
// the shock's eye on the rocker, and the shock's mount on the down tube.
const Vector3 kPivot{-0.153f, 0.372f, 0}, kRock{-0.153f, 0.539f, 0}, kStayTop{-0.2292f, 0.5826f, 0}, kEye{-0.1028f, 0.5937f, 0},
    kMount{-0.052f, 0.413f, 0};
// How far a wheel can come up into the bike from sag (about 150 mm of
// travel with 25% sag, measured upright), and drop below it.
const float kTravelUp = 0.11f, kTravelDown = 0.04f;
// Each end bounces at about 1.6 Hz. Damped lightly going in, so a sharp
// hit goes into the suspension, not up through the bike, and heavily on the
// way back out, so it doesn't spring the rider up after it.
const float kSpringHz = 1.6f, kCompression = 0.2f, kRebound = 0.8f;

Matrix at(Vector3 p) { return MatrixTranslate(p.x, p.y, p.z); }
float smooth01(float a, float b, float x) {
  const float t = std::clamp((x - a) / (b - a), 0.0f, 1.0f);
  return t * t * (3 - 2 * t);
}

// A part's vertices marked with how much mud lands on each (Rider::splash),
// the part standing where `rest` puts it on the bike. A wheel turns, so it
// goes by how far out from the axle: the tyre most.
void splashed(Soup& s, Matrix rest, bool wheel = false) {
  Matrix turn = rest;
  turn.m12 = turn.m13 = turn.m14 = 0;
  s.blend.assign(s.pos.size(), 0);
  for (size_t i = 0; i < s.pos.size(); i++) {
    float w;
    if (wheel) {
      w = 0.5f + 0.5f * smooth01(0.2f, 0.34f, std::hypot(s.pos[i].x, s.pos[i].y));
    } else {
      const Vector3 n = i < s.nrm.size() ? Vector3Transform(s.nrm[i], turn) : Vector3{0, 1, 0};
      w = Rider::splash(Vector3Transform(s.pos[i], rest), n);
    }
    s.blend[i] = uint16_t(255 | (int(std::lround(std::clamp(w, 0.0f, 1.0f) * 255)) << 8));
  }
}

// p turned by a radians about c, in the bike's side view (about Z).
Vector3 turned(Vector3 p, Vector3 c, float a) {
  float dx = p.x - c.x, dy = p.y - c.y, cs = std::cos(a), sn = std::sin(a);
  return {c.x + cs * dx - sn * dy, c.y + sn * dx + cs * dy, p.z};
}
float side(Vector3 v) { return std::atan2(v.y, v.x); }
float dist(Vector3 a, Vector3 b) { return std::hypot(a.x - b.x, a.y - b.y); }
Matrix turnAbout(Vector3 c, float a) { return MatrixMultiply(MatrixMultiply(MatrixTranslate(-c.x, -c.y, 0), MatrixRotateZ(a)), MatrixTranslate(c.x, c.y, 0)); }

// Turning by a about the line through p along axis.
Matrix about(Vector3 p, Vector3 axis, float a) {
  return MatrixMultiply(MatrixMultiply(MatrixTranslate(-p.x, -p.y, -p.z), MatrixRotate(axis, a)), at(p));
}

// An arm from its shoulder s, made reaching to h, swung and stretched to
// reach h2 from s2 instead (the bars turned, the body bobbing).
Matrix reach(Vector3 s, Vector3 h, Vector3 s2, Vector3 h2) {
  Vector3 d = Vector3Subtract(h, s), d2 = Vector3Subtract(h2, s2);
  float l = Vector3Length(d), l2 = Vector3Length(d2);
  Vector3 u = Vector3Scale(d, 1 / l), u2 = Vector3Scale(d2, 1 / l2);
  float k = l2 / l - 1;
  Matrix stretch = MatrixIdentity();  // 1 + k along u
  stretch.m0 += k * u.x * u.x, stretch.m4 += k * u.x * u.y, stretch.m8 += k * u.x * u.z;
  stretch.m1 += k * u.y * u.x, stretch.m5 += k * u.y * u.y, stretch.m9 += k * u.y * u.z;
  stretch.m2 += k * u.z * u.x, stretch.m6 += k * u.z * u.y, stretch.m10 += k * u.z * u.z;
  Vector3 axis = Vector3CrossProduct(u, u2);
  float sn = Vector3Length(axis), cs = Vector3DotProduct(u, u2);
  Matrix turn = sn > 1e-6f ? MatrixRotate(Vector3Scale(axis, 1 / sn), std::atan2(sn, cs)) : MatrixIdentity();
  return MatrixMultiply(MatrixMultiply(MatrixMultiply(MatrixTranslate(-s.x, -s.y, -s.z), stretch), turn), at(s2));
}
}  // namespace

float Rider::splash(Vector3 p, Vector3 n) {
  // Along the bike's middle, where the tyres throw it.
  const float mid = std::exp(-(p.z * p.z) / (0.14f * 0.14f));
  // Everything down at the wheels' height is in the spray off both tyres.
  const float low = 1 - smooth01(0.30f, 0.95f, p.y);
  // The rear wheel's roost (no mudguard): onto what faces back and down
  // behind the saddle's nose, the seat most, and from there a stripe up
  // the spine, a hand wide at the seat narrowing to a few fingers at the
  // shoulder blades and thinning as it goes (a pack on the back takes a
  // few specks low down, little more).
  const float rise = smooth01(0.98f, 1.42f, p.y);
  const float half = 0.085f - 0.05f * rise;
  const float stripe = std::exp(-(p.z * p.z) / (half * half));
  const float back = std::clamp(0.35f - 0.75f * n.x - 0.25f * n.y, 0.0f, 1.0f);
  const float roost = stripe * back * (1 - smooth01(-0.15f, 0.10f, p.x)) * (1 - 0.95f * rise);
  // The front wheel's: onto what faces forward and down ahead of the
  // cranks (the down tube's underside, the fork's crown), up to the chest.
  const float fore = std::clamp(0.25f + 0.6f * n.x - 0.6f * n.y, 0.0f, 1.0f);
  const float front = mid * fore * smooth01(-0.25f, 0.0f, p.x) * (1 - smooth01(0.5f, 1.25f, p.y));
  return std::clamp(0.05f + 0.85f * low + 0.9f * roost + 0.5f * front, 0.0f, 1.0f);
}

void Rider::follow(Looking& k, float s, float yaw, float pitch, float lean) {
  yaw = std::clamp(yaw, -kLookYaw, kLookYaw);
  pitch = std::clamp(pitch, -kLookDown, kLookUp);
  // (He keeps his eyes nearer level than the bike: about half its lean.)
  const float roll = std::clamp(-0.45f * lean, -kLookRoll, kLookRoll);
  const float ds = s - k.s;
  if (!(std::fabs(ds) < 3)) {
    k.yaw = yaw, k.pitch = pitch, k.roll = roll;
  } else if (ds > 0) {
    const float e = 1 - std::exp(-ds / kLookEase);
    k.yaw += (yaw - k.yaw) * e, k.pitch += (pitch - k.pitch) * e, k.roll += (roll - k.roll) * e;
  }
  k.s = s;
}

void Rider::load(const Jersey& kit, Bike bike) {
  bike_ = bike;
  bool mtb = bike == Bike::Mtb;
  g_ = mtb ? kMtb : kRoad;
  // The models are made in the default kit; swap its colours for the profile's.
  Soup body = loadPart(mtb ? "mtb_body" : "rider_body"), armR = loadPart(mtb ? "mtb_arm_r" : "rider_arm_r"),
       armL = loadPart(mtb ? "mtb_arm_l" : "rider_arm_l"), head = loadPart(mtb ? "mtb_head" : "rider_head");
  // Each kit colour is in the model twice: as it is, and darker for the
  // undersides (KIT_SHADE in blender/assets.py).
  for (Soup* s : {&body, &armR, &armL, &head})
    for (float f : {1.0f, 0.86f}) {
      recolour(*s, shade(kJerseys[0].colour, f), shade(kit.colour, f));
      recolour(*s, shade(kJerseys[0].trim, f), shade(kit.trim, f));
    }
  // The mountain bike's parts carry where the mud lands on them (splash),
  // each as it stands on the bike with the cranks level-ish: the legs about
  // mid-stroke. (The road bike rides on tarmac, and stays clean.)
  auto part = [&](const char* name, Matrix rest, bool wheel = false) {
    Soup s = loadPart(name);
    if (mtb) splashed(s, rest, wheel);
    return s.upload();
  };
  const Matrix id = MatrixIdentity();
  if (mtb) splashed(body, id), splashed(armR, id), splashed(armL, id), splashed(head, at({g_.neck.x, g_.neck.y, 0}));
  head_ = head.upload();
  front_ = part(mtb ? "mtb_front" : "bike_front", id);
  armR_ = armR.upload();
  armL_ = armL.upload();
  frame_ = part(mtb ? "mtb_frame" : "bike_frame", id);
  wheel_ = part(mtb ? "mtb_wheel" : "bike_wheel", id, true);
  crank_ = part(mtb ? "mtb_crank" : "bike_crank", at(g_.bb));
  pedal_ = part(mtb ? "mtb_pedal" : "bike_pedal", at({g_.bb.x, g_.bb.y, 0.125f}));
  body_ = body.upload();
  // (The hip, the knee and the ankle with the pedals half way round.)
  thigh_ = part(mtb ? "mtb_thigh" : "rider_thigh", MatrixMultiply(MatrixRotateZ(0.73f), at({g_.hip.x, g_.hip.y, 0.09f})));
  shin_ = part(mtb ? "mtb_shin" : "rider_shin", MatrixMultiply(MatrixRotateZ(-0.67f), at({0.023f, 0.714f, 0.1f})));
  foot_ = part(mtb ? "mtb_foot" : "rider_foot", at({-0.247f, 0.372f, 0.125f}));
  if (mtb) {
    lowers_ = part("mtb_lowers", id);
    swing_ = part("mtb_swing", id);
    stays_ = part("mtb_stays", id);
    rocker_ = part("mtb_rocker", id);
    shock_ = part("mtb_shock", id);
    damper_ = part("mtb_damper", id);
  }
  susp_ = {};
  look_ = {};
}

void Rider::unload() {
  for (Mesh* m : {&frame_, &front_, &armR_, &armL_, &wheel_, &crank_, &pedal_, &body_, &head_, &thigh_, &shin_, &foot_, &lowers_, &swing_,
                  &stays_, &rocker_, &shock_, &damper_})
    if (m->vertexCount) UnloadMesh(*m), *m = Mesh{};
  susp_ = {};
  look_ = {};
}

Rider::Linkage Rider::linkage(float d) {
  Linkage k;
  // The swingarm turns about the main pivot to lift its axle d.
  Vector3 arm = Vector3Subtract(kMtb.rear, kPivot);
  float len = std::hypot(arm.x, arm.y);
  float y = std::clamp(arm.y + d, -0.9f * len, 0.9f * len);
  k.swing = std::remainder(PI - std::asin(y / len) - side(arm), 2 * PI);
  k.rear = turned(kMtb.rear, kPivot, k.swing);
  // Where the seatstays meet the rocker: the circle the rocker's end swings
  // on, met by the one the stays reach round their dropout.
  float rr = dist(kStayTop, kRock), rs = dist(kStayTop, kMtb.rear), dd = dist(k.rear, kRock);
  float along = (rr * rr - rs * rs + dd * dd) / (2 * dd), off = std::sqrt(std::max(rr * rr - along * along, 0.0f));
  Vector3 u{(k.rear.x - kRock.x) / dd, (k.rear.y - kRock.y) / dd, 0}, mid{kRock.x + u.x * along, kRock.y + u.y * along, 0};
  Vector3 top1{mid.x - u.y * off, mid.y + u.x * off, 0}, top2{mid.x + u.y * off, mid.y - u.x * off, 0};
  k.top = dist(top1, kStayTop) < dist(top2, kStayTop) ? top1 : top2;
  k.rocker = std::remainder(side(Vector3Subtract(k.top, kRock)) - side(Vector3Subtract(kStayTop, kRock)), 2 * PI);
  k.stays = std::remainder(side(Vector3Subtract(k.top, k.rear)) - side(Vector3Subtract(kStayTop, kMtb.rear)), 2 * PI);
  k.eye = turned(kEye, kRock, k.rocker);
  k.shock = dist(k.eye, kMount);
  return k;
}

Matrix Rider::pose(const Road& road, const Course& course, const Ride& ride) const {
  RoadPoint rp = road.at(ride.s);
  (void)course;
  // Pitch from the road itself, which also covers the run-out past the summit.
  float grade = (road.at(ride.s + 1).pos.y - road.at(ride.s - 1).pos.y) / 2.0f;
  float lift = 0;  // how far the bike rides above the road, on its springs
  if (bike_ == Bike::Mtb) {
    // Each wheel follows the ground under it; each end of the bike rides
    // over its wheel on a spring and damper, so a quick bump goes into
    // the fork or the shock and only a long rise lifts the bike. Stepping
    // through it by the distance ridden (the time that took at this speed);
    // a jump along the route (a scrub, a new ride) starts it settled.
    const float x[2] = {g_.rear.x, g_.front.x};
    float ground[2];
    for (int i = 0; i < 2; i++) ground[i] = road.at(ride.s + x[i]).pos.y;
    Suspension& q = susp_;
    float ds = ride.s - q.s;
    if (!(std::fabs(ds) < 3)) {
      for (int i = 0; i < 2; i++) q.h[i] = ground[i], q.v[i] = 0;
    } else if (ds > 0) {
      float dt = std::min(ds / std::max(ride.v, 0.5f), 0.1f);
      const float w = 2 * PI * kSpringHz;
      int n = int(std::ceil(dt / 0.004f));
      float step = dt / float(n);
      for (int i = 0; i < 2; i++) {
        float g0 = q.ground[i], dg = (ground[i] - g0) / float(n);
        for (int k = 1; k <= n; k++) {
          float g = g0 + dg * float(k);
          float closing = dg / step - q.v[i];  // > 0: the wheel coming up into the bike
          // (Off a lip the ground falls away faster than the wheel can
          // follow: that end is in the air, and only falls.)
          const bool air = g < q.h[i] - kTravelDown;
          q.v[i] += (air ? -9.81f : w * w * (g - q.h[i]) + 2 * (closing > 0 ? kCompression : kRebound) * w * closing) * step;
          q.h[i] += q.v[i] * step;
          // Bottomed out: the wheel carries that end up with it.
          if (g - q.h[i] > kTravelUp) q.h[i] = g - kTravelUp, q.v[i] = std::max(q.v[i], dg / step);
        }
      }
    }
    q.s = ride.s;
    for (int i = 0; i < 2; i++) {
      q.ground[i] = ground[i];
      q.d[i] = std::clamp(ground[i] - q.h[i], -kTravelDown, kTravelUp);
    }
    grade = (q.h[1] - q.h[0]) / (x[1] - x[0]);
    lift = q.h[0] + grade * -x[0] - rp.pos.y;
  }
  Vector3 fwd = Vector3Normalize({rp.forward.x, grade, rp.forward.z});
  Vector3 right = rp.right;
  // Lean into bends: the angle that balances the turn at this speed, from
  // how fast the road's heading changes over the next few metres (a rider
  // tips in a little before the bend and is upright again a little before
  // its end, rather than rolling in on it). turn > 0 is a right-hand bend;
  // lean > 0 tips the top of the bike right.
  Vector3 f0 = road.at(ride.s - 3).forward, f1 = road.at(ride.s + 6).forward;
  float turn = std::atan2(f0.x * f1.z - f0.z * f1.x, f0.x * f1.x + f0.z * f1.z) / 9.0f;  // rad per metre
  // No further than about 30 degrees, even flat out round a switchback.
  float lean = std::clamp(std::atan(ride.v * ride.v * turn / 9.81f), -0.5f, 0.5f);
  // Rolling "right" about the direction of travel by +lean takes it below
  // level, so "up" swings over to the inside of the bend.
  right = Vector3RotateByAxisAngle(right, fwd, lean);
  // The bars: at speed a bike is steered by leaning and they hardly turn,
  // only as far as the bend needs (about wheelbase x curvature); slowly
  // round a hairpin they turn a lot. On top of that, the small corrections
  // that keep it upright, bigger the slower it goes, a sway with each
  // pedal stroke when grinding uphill. (About the steering axis, which
  // leans back, so a little more than on the ground.)
  float tilt = std::cos(std::atan2(g_.headTop.x - g_.headBottom.x, g_.headTop.y - g_.headBottom.y));
  float slow = 1 / std::max(ride.v, 2.0f);
  float wobble = 0.05f * slow * std::sin(ride.crank) + 0.03f * slow * std::sin(ride.s * 0.37f + 1.3f * std::sin(ride.s * 0.11f));
  steer_ = std::clamp(std::atan(g_.wheelbase * turn) / tilt + wobble, -0.6f, 0.6f);
  Vector3 up = Vector3Normalize(Vector3CrossProduct(right, fwd));
  right = Vector3Normalize(Vector3CrossProduct(fwd, up));
  float lane = bike_ == Bike::Mtb ? trailOffset : laneOffset;  // singletrack: the middle, normally
  Vector3 p = Vector3Add(rp.pos, Vector3Scale(rp.right, lane));
  p.y += 0.03f + lift - sink;
  // His head: he looks where he is going, at the trail a few bike lengths
  // on, so it turns into a bend before the bike does and comes back as
  // the trail straightens; down over a crest and into a drop, up out of a
  // dip and a little with the slope itself. Eased along the road (by the
  // distance ridden: a jump along the route starts it there), and kept to
  // what a neck does. And where the bike leans his head leans less: he
  // keeps his eyes nearer level.
  {
    const RoadPoint to = road.at(ride.s + kLookAhead);
    const Vector3 d = Vector3Subtract(to.pos, rp.pos);
    float yaw = std::atan2(Vector3DotProduct(d, rp.right), std::max(Vector3DotProduct(d, rp.forward), 0.5f)) * 1.15f;
    yaw += 0.03f * std::sin(ride.s * 0.083f + 1.9f * std::sin(ride.s * 0.027f));  // (never held dead still)
    // (Up or down from the bike's own slope to the trail ahead.)
    const float pitch = 0.8f * (std::atan2(d.y, kLookAhead) - std::atan(grade)) + 0.35f * std::atan(grade);
    follow(look_, ride.s, yaw, pitch, lean);
  }
  Matrix m = MatrixIdentity();
  m.m0 = fwd.x, m.m1 = fwd.y, m.m2 = fwd.z;
  m.m4 = up.x, m.m5 = up.y, m.m6 = up.z;
  m.m8 = right.x, m.m9 = right.y, m.m10 = right.z;
  m.m12 = p.x, m.m13 = p.y, m.m14 = p.z;
  return m;
}

void Rider::draw(const std::function<void(const Mesh&, Matrix)>& draw, Matrix bike, const Ride& ride) const {
  auto drawAt = [&](const Mesh& mesh, Matrix local) { draw(mesh, MatrixMultiply(local, bike)); };
  // A little bob in time with the pedals.
  float bob = 0.006f * std::sin(ride.crank * 2.0f);
  // The trunk isn't bolted upright: the hips rock a little towards the leg
  // pushing down and turn with it, harder the harder he pedals, and over
  // that he slowly shifts on the saddle (never quite square to the bike).
  // Turned about the middle of the hips; the shoulders, so the arms, and
  // each hip joint go with it.
  float push = std::sin(-ride.crank);  // 1 with the right pedal level and ahead (its power stroke), -1 the left's
  float effort = std::clamp(ride.power / 250.0f, 0.3f, 1.5f);
  float roll = 0.012f * effort * push + 0.012f + 0.010f * std::sin(ride.s * 0.043f + 0.7f);
  float yaw = 0.016f * effort * push + 0.008f * std::sin(ride.s * 0.031f + 2.1f);
  Vector3 hips{g_.hip.x, g_.hip.y, 0};
  Matrix trunk = MatrixMultiply(MatrixMultiply(about(hips, {1, 0, 0}, roll), about(hips, {0, 1, 0}, yaw)), MatrixTranslate(0, bob, 0));
  drawAt(frame_, MatrixIdentity());
  drawAt(body_, trunk);
  // His head goes with the trunk, turned about the neck at the collar to
  // look where pose() has him looking: a nod, then round (+yaw to the
  // right: clockwise from above), then tipped against the bike's lean.
  if (head_.vertexCount) {
    const Matrix turn = MatrixMultiply(MatrixMultiply(MatrixRotateZ(look_.pitch), MatrixRotateY(-look_.yaw)), MatrixRotateX(look_.roll));
    drawAt(head_, MatrixMultiply(MatrixMultiply(turn, at({g_.neck.x, g_.neck.y, 0})), trunk));
  }
  // The front end turns about the steering axis (+steer to the right, so
  // clockwise seen from above, about an axis pointing up).
  Vector3 axis = Vector3Normalize(Vector3Subtract(g_.headTop, g_.headBottom));
  Matrix bars = about(g_.headBottom, axis, -steer_);
  drawAt(front_, bars);
  // Each hand stays where it holds the bar; the arm swings from the shoulder to follow it.
  for (float side : {1.0f, -1.0f}) {
    Vector3 s{g_.shoulder.x, g_.shoulder.y, side * g_.shoulder.z}, h{g_.hand.x, g_.hand.y, side * g_.hand.z};
    drawAt(side > 0 ? armR_ : armL_, reach(s, h, Vector3Transform(s, trunk), Vector3Transform(h, bars)));
  }
  Matrix spin = MatrixRotateZ(-ride.wheel);
  Vector3 rear = g_.rear, front = g_.front;
  if (bike_ == Bike::Mtb) {
    // The fork: the lowers, the brake and the wheel slide up the stanchions
    // (along the steering axis) far enough to lift the axle d upright.
    Matrix fork = MatrixTranslate(axis.x * susp_.d[1] / axis.y, axis.y * susp_.d[1] / axis.y, 0);
    drawAt(lowers_, MatrixMultiply(fork, bars));
    front = Vector3Transform(front, fork);
    // The back: the swingarm turns about the main pivot to lift its axle d;
    // the seatstays, from its dropouts to the rocker, turn the rocker
    // about its pivot, and that pushes the shock's body up its shaft.
    const Linkage k = linkage(susp_.d[0]);
    rear = k.rear;
    drawAt(swing_, turnAbout(kPivot, k.swing));
    drawAt(stays_, MatrixMultiply(turnAbout(kMtb.rear, k.stays), MatrixTranslate(rear.x - kMtb.rear.x, rear.y - kMtb.rear.y, 0)));
    drawAt(rocker_, turnAbout(kRock, k.rocker));
    // The shock stays one straight line from its mount to the rocker: the
    // damper body turns about the mount to point at the eye, and the air
    // can, hung from the eye, slides down over it.
    Vector3 a = Vector3Normalize(Vector3Subtract(kEye, kMount));
    float longer = dist(k.eye, kMount) - dist(kEye, kMount);
    Matrix aim = turnAbout(kMount, side(Vector3Subtract(k.eye, kMount)) - side(Vector3Subtract(kEye, kMount)));
    drawAt(damper_, aim);
    drawAt(shock_, MatrixMultiply(MatrixTranslate(a.x * longer, a.y * longer, 0), aim));
  }
  drawAt(wheel_, MatrixMultiply(spin, at(rear)));
  drawAt(wheel_, MatrixMultiply(MatrixMultiply(spin, at(front)), bars));
  drawAt(crank_, MatrixMultiply(MatrixRotateZ(-ride.crank), at(g_.bb)));

  for (int leg = 0; leg < 2; leg++) {
    float side = leg == 0 ? 1.0f : -1.0f;  // right (+Z), left (-Z)
    float a = -ride.crank + (leg == 0 ? 0.0f : PI);
    // The right arm points down at crank angle 0; rotate (0,-r) by a.
    Vector2 pedal{g_.bb.x + kCrank * std::sin(a), g_.bb.y - kCrank * std::cos(a)};
    Vector3 pedal3{pedal.x, pedal.y, side * 0.125f};
    drawAt(pedal_, at(pedal3));

    // Two-bone leg from hip to ankle, knee forward. The hip joint goes
    // with the trunk's rock. The foot isn't held level: the heel drops
    // as it pushes over the front of the stroke and the toes point a
    // little on the way back up, the shoe turning about the pedal's axle.
    Vector3 hip3 = Vector3Transform({g_.hip.x, g_.hip.y, side * 0.09f}, trunk);
    Vector2 hip{hip3.x, hip3.y};
    float heel = 0.10f * std::sin(a) + 0.03f;
    float ch = std::cos(heel), sh = std::sin(heel);
    Vector2 ankle{pedal.x - 0.065f * ch - 0.075f * sh, pedal.y - 0.065f * sh + 0.075f * ch};
    Vector2 d{ankle.x - hip.x, ankle.y - hip.y};
    float len = std::clamp(std::sqrt(d.x * d.x + d.y * d.y), std::fabs(kThigh - kShin) + 0.01f, kThigh + kShin - 0.002f);
    float base = std::atan2(d.y, d.x);
    float cosA = (kThigh * kThigh + len * len - kShin * kShin) / (2 * kThigh * len);
    float alpha = std::acos(std::clamp(cosA, -1.0f, 1.0f));
    Vector2 knee{hip.x + kThigh * std::cos(base + alpha), hip.y + kThigh * std::sin(base + alpha)};
    // A limb hangs down -Y; turn it about Z to point from p to q.
    auto limb = [](Vector2 p, Vector2 q) {
      return std::atan2(q.x - p.x, -(q.y - p.y));
    };
    float z = side * 0.09f;
    drawAt(thigh_, MatrixMultiply(MatrixRotateZ(limb(hip, knee)), at({hip.x, hip.y, z})));
    drawAt(shin_, MatrixMultiply(MatrixRotateZ(limb(knee, ankle)), at({knee.x, knee.y, z * 1.1f})));
    // The shoe stays flat on the pedal (turned with it about the axle), so
    // it never tips through it.
    drawAt(foot_, MatrixMultiply(MatrixRotateZ(heel), at({ankle.x, ankle.y, side * 0.125f})));
  }
}
