#include "mapped.h"

#include <algorithm>
#include <array>
#include <cmath>

#include "biome.h"
#include "landform.h"
#include "material.h"
#include "noise.h"
#include "terrain.h"

namespace {

constexpr float kPi = 3.14159265f;

Color mixTo(Color a, Color b, float t) {
  auto m = [&](unsigned char x, unsigned char y) { return (unsigned char)std::lround(float(x) + (float(y) - float(x)) * std::clamp(t, 0.0f, 1.0f)); };
  return {m(a.r, b.r), m(a.g, b.g), m(a.b, b.b), 255};
}
Color lit(Color c, float k) {
  auto m = [&](unsigned char x) { return (unsigned char)std::clamp(std::lround(float(x) * k), 0L, 255L); };
  return {m(c.r), m(c.g), m(c.b), 255};
}
constexpr Color rgb(uint32_t v) { return {(unsigned char)(v >> 16), (unsigned char)(v >> 8), (unsigned char)v, 255}; }

uint8_t atlas(const char* name) {
  const int a = plantAtlas(name);
  return a >= 0 ? uint8_t(kPlantMaterial + a) : uint8_t(0);
}

// A flat face, its corners in order round it, turned to face `towards`.
void face(Soup& s, const Vector3 (&p)[4], const Vector2 (&uv)[4], Color k, uint8_t m, Vector3 towards) {
  Vector3 n = Vector3CrossProduct(Vector3Subtract(p[2], p[0]), Vector3Subtract(p[3], p[1]));
  if (Vector3LengthSqr(n) < 1e-12f) return;
  n = Vector3Normalize(n);
  const bool turn = Vector3DotProduct(n, towards) < 0;
  if (turn) n = Vector3Negate(n);
  const Vector3 ns[3] = {n, n, n};
  static constexpr int kTri[2][2][3] = {{{0, 1, 2}, {0, 2, 3}}, {{0, 2, 1}, {0, 3, 2}}};
  for (const auto& t : kTri[turn]) {
    const Vector3 q[3] = {p[t[0]], p[t[1]], p[t[2]]};
    const Vector2 u[3] = {uv[t[0]], uv[t[1]], uv[t[2]]};
    s.tri(q, ns, u, k, m);
  }
}

// The frame a piece is built in: its origin, and its own axes in the world.
struct Frame {
  Vector3 o, x, y, z;
  Vector3 at(float a, float b, float c) const {
    return {o.x + x.x * a + y.x * b + z.x * c, o.y + x.y * a + y.y * b + z.y * c, o.z + x.z * a + y.z * b + z.z * c};
  }
  Vector3 dir(float a, float b, float c) const { return Vector3Subtract(at(a, b, c), o); }
};
Frame turned(Vector3 at, float yaw) {
  const float c = std::cos(yaw), s = std::sin(yaw);
  return {at, {c, 0, -s}, {0, 1, 0}, {s, 0, c}};
}

// A box in a frame, its faces under a repeating photo `span` metres across.
// along: which axis the photo's grain (its v) runs along: 0 x, 1 y, 2 z.
void box(Soup& s, const Frame& f, Vector3 lo, Vector3 hi, Color k, uint8_t m, float span, int along = 1, float shift = 0) {
  const float l[3] = {lo.x, lo.y, lo.z}, h[3] = {hi.x, hi.y, hi.z};
  for (int ax = 0; ax < 3; ax++)
    for (int side = 0; side < 2; side++) {
      int a = (ax + 1) % 3, b = (ax + 2) % 3;
      if (a == along) std::swap(a, b);  // (b runs up the grain, on the four faces that have it)
      Vector3 p[4];
      Vector2 uv[4];
      static constexpr int kC[4][2] = {{0, 0}, {1, 0}, {1, 1}, {0, 1}};
      for (int i = 0; i < 4; i++) {
        float q[3];
        q[ax] = side ? h[ax] : l[ax];
        q[a] = kC[i][0] ? h[a] : l[a], q[b] = kC[i][1] ? h[b] : l[b];
        p[i] = f.at(q[0], q[1], q[2]);
        uv[i] = {q[a] / span + shift, (b == 1 ? -q[b] : q[b]) / span + shift * 1.7f};
      }
      const float n = side ? 1.0f : -1.0f;
      face(s, p, uv, k, m, f.dir(ax == 0 ? n : 0, ax == 1 ? n : 0, ax == 2 ? n : 0));
    }
}

// A round pole from a to b.
void pole(Soup& s, Vector3 a, Vector3 b, float r0, float r1, int n, Color k, uint8_t m, float shift, bool caps = true) {
  const Vector3 d = Vector3Normalize(Vector3Subtract(b, a));
  const Vector3 u = Vector3Normalize(Vector3CrossProduct(d, std::fabs(d.y) > 0.9f ? Vector3{1, 0, 0} : Vector3{0, 1, 0}));
  const Vector3 v = Vector3CrossProduct(u, d);
  const float len = Vector3Distance(a, b);
  auto dirAt = [&](int i) {
    const float an = 2 * kPi * float(i) / float(n);
    return Vector3Add(Vector3Scale(u, std::cos(an)), Vector3Scale(v, std::sin(an)));
  };
  for (int i = 0; i < n; i++) {
    const Vector3 e = dirAt(i), g = dirAt(i + 1);
    const Vector3 p[4] = {Vector3Add(a, Vector3Scale(e, r0)), Vector3Add(a, Vector3Scale(g, r0)), Vector3Add(b, Vector3Scale(g, r1)), Vector3Add(b, Vector3Scale(e, r1))};
    const float t0 = shift + 0.11f * float(i) / float(n), t1 = shift + 0.11f * float(i + 1) / float(n);
    const Vector2 uv[4] = {{t0, 0}, {t1, 0}, {t1, len / 1.6f}, {t0, len / 1.6f}};
    face(s, p, uv, k, m, Vector3Add(e, g));
    if (!caps) continue;
    for (int end = 0; end < 2; end++) {
      const Vector3 c = end ? b : a;
      const Vector3 q[4] = {c, end ? p[3] : p[0], end ? p[2] : p[1], c};
      const Vector2 w[4] = {{shift, 0}, {shift + 0.05f, 0}, {shift + 0.05f, 0.05f}, {shift, 0}};
      Vector3 nn = Vector3Scale(d, end ? 1.0f : -1.0f);
      const Vector3 t3[3] = {q[0], q[1], q[2]}, n3[3] = {nn, nn, nn};
      const Vector2 u3[3] = {w[0], w[1], w[2]};
      const Vector3 t4[3] = {q[0], q[2], q[1]};
      const bool ok = Vector3DotProduct(Vector3CrossProduct(Vector3Subtract(q[1], q[0]), Vector3Subtract(q[2], q[0])), nn) > 0;
      s.tri(ok ? t3 : t4, n3, u3, lit(k, 1.1f), m);
    }
  }
}

// A weathered block of granite: a box rounded at its edges and corners
// (a superellipsoid), its sides scooped and lumpy. n: squares along each side of a face.
void boulderBlock(Soup& s, const Frame& f, Vector3 half, int n, uint32_t seed, Color stone, Color lichen, Color moss) {
  auto shape = [&](Vector3 d) {  // d: on the unit cube
    const float p = 5.0f;
    const float r = std::pow(std::pow(std::fabs(d.x), p) + std::pow(std::fabs(d.y), p) + std::pow(std::fabs(d.z), p), -1 / p);
    Vector3 q{d.x * r, d.y * r, d.z * r};
    const int sx = int(seed & 1023), sz = int((seed >> 10) & 1023);
    const float a = fbm(q.x * half.x * 0.55f + float(sx) + q.y * 0.9f, q.z * half.z * 0.55f + float(sz) - q.y * 0.7f, seed, 3);
    const float k = 1 + 0.2f * a;
    q.x *= k, q.z *= k, q.y *= 1 + 0.22f * fbm(q.x * half.x * 0.4f + 9, q.z * half.z * 0.4f + 7, seed + 5, 2);
    return f.at(q.x * half.x, q.y * half.y, q.z * half.z);
  };
  for (int ax = 0; ax < 3; ax++)
    for (int side = 0; side < 2; side++) {
      auto cube = [&](float a, float b) {
        float q[3];
        q[ax] = side ? 1.0f : -1.0f, q[(ax + 1) % 3] = a, q[(ax + 2) % 3] = b;
        return Vector3{q[0], q[1], q[2]};
      };
      auto P = [&](int i, int j) { return shape(cube(-1 + 2 * float(i) / float(n), -1 + 2 * float(j) / float(n))); };
      auto N = [&](int i, int j) {
        const float a = -1 + 2 * float(i) / float(n), b = -1 + 2 * float(j) / float(n), e = 0.04f;
        // (By the shape's own slope: the same from both faces along an edge.)
        const Vector3 c = Vector3Normalize(cube(a, b));
        const Vector3 u = Vector3Normalize(Vector3CrossProduct(c, std::fabs(c.y) > 0.8f ? Vector3{1, 0, 0} : Vector3{0, 1, 0})), v = Vector3CrossProduct(c, u);
        auto on = [&](Vector3 d) {
          const float m = std::max({std::fabs(d.x), std::fabs(d.y), std::fabs(d.z)});
          return shape(Vector3Scale(d, 1 / m));
        };
        const Vector3 du = Vector3Subtract(on(Vector3Add(c, Vector3Scale(u, e))), on(Vector3Subtract(c, Vector3Scale(u, e))));
        const Vector3 dv = Vector3Subtract(on(Vector3Add(c, Vector3Scale(v, e))), on(Vector3Subtract(c, Vector3Scale(v, e))));
        Vector3 nn = Vector3Normalize(Vector3CrossProduct(du, dv));
        return Vector3DotProduct(nn, f.dir(c.x, c.y, c.z)) < 0 ? Vector3Negate(nn) : nn;
      };
      std::vector<Vector3> p(size_t((n + 1) * (n + 1))), nn(p.size());
      std::vector<Color> k(p.size());
      for (int i = 0; i <= n; i++)
        for (int j = 0; j <= n; j++) {
          const size_t q = size_t(i * (n + 1) + j);
          p[q] = P(i, j), nn[q] = N(i, j);
          const float patch = fbm(p[q].x * 1.7f, p[q].z * 1.7f + p[q].y * 1.3f, seed + 21, 3);
          Color c = lit(stone, 0.9f + 0.25f * patch + 0.06f * nn[q].y);
          c = mixTo(c, lichen, smoothstep(0.05f, 0.35f, patch) * 0.55f * (0.5f + 0.5f * std::max(0.0f, nn[q].y)));
          c = mixTo(c, moss, smoothstep(0.1f, 0.4f, -patch) * 0.5f * std::max(0.0f, nn[q].y));
          // (Dark where two slabs meet and the wet lies.)
          if (nn[q].y < -0.2f) c = lit(c, 0.75f);
          k[q] = c;
        }
      for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++) {
          const size_t q[4] = {size_t(i * (n + 1) + j), size_t((i + 1) * (n + 1) + j), size_t((i + 1) * (n + 1) + j + 1), size_t(i * (n + 1) + j + 1)};
          for (const auto& t : {std::array<int, 3>{0, 1, 2}, std::array<int, 3>{0, 2, 3}}) {
            size_t a = q[size_t(t[0])], b = q[size_t(t[1])], c = q[size_t(t[2])];
            if (Vector3DotProduct(Vector3CrossProduct(Vector3Subtract(p[b], p[a]), Vector3Subtract(p[c], p[a])), nn[a]) < 0) std::swap(b, c);
            const Color k3[3] = {k[a], k[b], k[c]};
            const uint8_t rock = mat(Material::Rock), m3[3] = {rock, rock, rock};
            s.tri(p[a], p[b], p[c], k3, m3);
            s.nrm.resize(s.pos.size());
            s.nrm[s.pos.size() - 3] = nn[a], s.nrm[s.pos.size() - 2] = nn[b], s.nrm[s.pos.size() - 1] = nn[c];
          }
        }
    }
}

const Color kGranite = rgb(0x8b8880), kLichen = rgb(0xb4b8a2), kMoss = rgb(0x5d6b34);

// One slope of a roof: from the eave (at z = out, y = low) to the ridge (z = 0, y = high), side +1 or -1 along z.
void slope(Soup& s, const Frame& f, float x0, float x1, float out, float low, float high, float side, bool thatch, bool fine, uint32_t seed) {
  const float len = std::hypot(out, high - low), ny = out / len, nz = (high - low) / len;
  auto at = [&](float x, float up, float lift) { return f.at(x, low + (high - low) * up / len + ny * lift, side * (out * (1 - up / len) + nz * lift)); };
  const Vector3 n = f.dir(0, ny, side * nz);
  const Vector2 zero[4] = {};
  if (!fine) {
    const Vector3 p[4] = {at(x0, 0, 0.02f), at(x1, 0, 0.02f), at(x1, len, 0.02f), at(x0, len, 0.02f)};
    face(s, p, zero, thatch ? rgb(0x7b6d55) : rgb(0x5e6163), 0, n);
    return;
  }
  if (thatch) {
    // Combed reed or straw: darker and lighter down the slope in streaks a
    // hand wide, greyed with age, moss where the wet lingers low down.
    const int nx = std::max(4, int((x1 - x0) / 0.22f)), nu = 6;
    auto h = [&](int i, int j) {
      const float u = float(j) / float(nu), x = x0 + (x1 - x0) * float(i) / float(nx);
      const float round = 0.10f * std::sin(kPi * std::min(1.0f, u * 1.1f));  // (it bellies a little)
      return at(x, u * len, round + 0.03f * fbm(x * 0.9f, u * 3, seed, 2));
    };
    auto k = [&](int i, int j) {
      const float x = x0 + (x1 - x0) * float(i) / float(nx), u = float(j) / float(nu);
      Color c = mixTo(rgb(0x6f6049), rgb(0x9a8a6c), 0.5f + 0.9f * fbm(x * 4.5f, u * 0.8f, seed + 3, 2));
      c = mixTo(c, rgb(0x6b7040), smoothstep(0.0f, 0.35f, fbm(x * 0.6f, u * 1.6f + 4, seed + 4, 2)) * 0.5f * (1 - 0.6f * u));
      return lit(c, 0.92f + 0.16f * hash01(i, 3, seed));
    };
    for (int i = 0; i < nx; i++)
      for (int j = 0; j < nu; j++) {
        const Vector3 p[4] = {h(i, j), h(i + 1, j), h(i + 1, j + 1), h(i, j + 1)};
        face(s, p, zero, k(i, j), 0, n);
      }
    // The eave, cut thick.
    for (int i = 0; i < nx; i++) {
      const float xa = x0 + (x1 - x0) * float(i) / float(nx), xb = x0 + (x1 - x0) * float(i + 1) / float(nx);
      const Vector3 p[4] = {h(i, 0), h(i + 1, 0), at(xb, 0.1f, -0.34f), at(xa, 0.1f, -0.34f)};
      face(s, p, zero, lit(rgb(0x5c4f3a), 0.85f + 0.3f * hash01(i, 5, seed)), 0, f.dir(0, -0.3f, side));
    }
    return;
  }
  // Slates in courses, each lapped over the one below: its foot a finger's
  // breadth proud, no two quite one colour.
  const float gauge = 0.3f;
  const int rows = std::max(2, int(std::ceil(len / gauge)));
  for (int r = 0; r < rows; r++) {
    const float u0 = len * float(r) / float(rows), u1 = len * float(r + 1) / float(rows);
    float x = x0 - 0.2f * float(r % 2);
    for (int i = 0; x < x1; i++) {
      const float w = 0.34f + 0.16f * hash01(i, r, seed + 7), a = std::max(x, x0), b = std::min(x + w - 0.008f, x1);
      x += w;
      if (b - a < 0.03f) continue;
      const float slip = hash01(i, r, seed + 8) > 0.985f ? 0.05f : 0.0f;
      Color c = mixTo(rgb(0x55585c), rgb(0x73736e), hash01(i, r, seed + 9));
      const float damp = fbm(a * 0.7f, u0 * 0.7f, seed + 10, 2);
      c = mixTo(c, damp > 0 ? rgb(0x7d8268) : rgb(0x4b4d4c), std::fabs(damp) * 0.9f);
      const Vector3 p[4] = {at(a, u0 - slip, 0.035f), at(b, u0 - slip, 0.035f), at(b, u1, 0.012f), at(a, u1, 0.012f)};
      face(s, p, zero, c, 0, n);
      const Vector3 q[4] = {p[0], p[1], at(b, u0 - slip, 0.0f), at(a, u0 - slip, 0.0f)};
      face(s, q, zero, lit(c, 0.6f), 0, f.dir(0, -0.4f, side));
    }
  }
}

}  // namespace

MappedPiece mappedBuilding(const std::string& style, float w, float d, Vector3 at, float yaw, float rise, uint32_t seed, int stacks) {
  MappedPiece out;
  const bool thatch = style.rfind("thatched", 0) == 0, house = style == "thatched_house", shed = style == "shed";
  const Frame f = turned(at, yaw);
  const float hx = w / 2, hz = d / 2;
  const float eave = rise + (house ? 4.1f : shed ? 2.1f : 3.0f);
  const float over = thatch ? 0.5f : 0.18f;
  // (Steep for thatch, to shed the wet; a very deep plan's is let down.)
  const float up = std::min(house ? 4.4f : 4.0f, hz * (thatch ? 1.15f : shed ? 0.75f : 0.85f));
  const uint8_t M = atlas("masonry"), T = atlas("timber");
  // Whitewashed or bare granite: from photos of Foxworthy, bare.
  const Color stone = mixTo(rgb(0x8d877a), rgb(0x9c9484), hash01(int(seed), 1, 3));
  for (int level = 0; level < 2; level++) {
    const bool fine = level == 0;
    Soup& s = fine ? out.full : out.lite;
    box(s, f, {-hx, -1.2f, -hz}, {hx, eave, hz}, stone, M, 3.0f);
    // The gables.
    for (float side : {-1.0f, 1.0f}) {
      const Vector3 p[4] = {f.at(side * hx, eave, -hz), f.at(side * hx, eave, hz), f.at(side * hx, eave + up, 0), f.at(side * hx, eave + up, 0)};
      const Vector3 n = f.dir(side, 0, 0), n3[3] = {n, n, n};
      const Vector2 uv[3] = {{-hz / 3, -eave / 3}, {hz / 3, -eave / 3}, {0, -(eave + up) / 3}};
      const Vector3 a[3] = {p[0], p[1], p[2]}, b[3] = {p[0], p[2], p[1]};
      const Vector2 ub[3] = {uv[0], uv[2], uv[1]};
      const bool ok = Vector3DotProduct(Vector3CrossProduct(Vector3Subtract(p[1], p[0]), Vector3Subtract(p[2], p[0])), n) > 0;
      s.tri(ok ? a : b, n3, ok ? uv : ub, stone, M);
    }
    const float drop = up / hz * over, thick = thatch ? 0.36f : 0.05f;
    const float ex = thatch ? 0.3f : 0.12f;
    for (float side : {-1.0f, 1.0f})
      slope(s, f, -hx - ex, hx + ex, hz + over, eave - drop + thick, eave + up + thick, side, thatch, fine, seed + (side > 0 ? 40u : 80u));
    const Vector2 zero[4] = {};
    // The roof's thickness at the gables (thatch), and the ridge: a raised
    // cap of thatch, or clay ridge tiles.
    for (float gx : {-1.0f, 1.0f})
      for (float side : {-1.0f, 1.0f}) {
        const float x = gx * (hx + ex);
        const Vector3 p[4] = {f.at(x, eave - drop + thick, side * (hz + over)), f.at(x, eave + up + thick, 0), f.at(x, eave + up - 0.05f, 0), f.at(x, eave - drop - 0.05f, side * (hz + over))};
        face(s, p, zero, thatch ? rgb(0x64563f) : rgb(0x55534c), 0, f.dir(gx, 0, 0));
      }
    const float rw = thatch ? 0.42f : 0.14f, ry = eave + up + thick;
    for (float side : {-1.0f, 1.0f}) {
      const Vector3 p[4] = {f.at(-hx - ex, ry + 0.09f, 0), f.at(hx + ex, ry + 0.09f, 0), f.at(hx + ex, ry + 0.09f - rw * up / hz, side * rw), f.at(-hx - ex, ry + 0.09f - rw * up / hz, side * rw)};
      face(s, p, zero, thatch ? rgb(0x8a7b5e) : rgb(0x7a5a48), 0, f.dir(0, 1, side * 0.8f));
    }
    // Doors and windows, standing a hand's breadth proud on their frames
    // (where they are is a guess, but for the barns' big doors).
    auto opening = [&](float x, float y0, float ww, float hh, float side, bool door) {
      const float z = side * hz;
      auto put = [&](float xa, float ya, float xb, float yb, float out0, float out1, Color k, uint8_t m) {
        box(s, f, {xa, ya, std::min(z + side * out0, z + side * out1)}, {xb, yb, std::max(z + side * out0, z + side * out1)}, k, m, 1.6f, 1, hash01(int(x * 7), int(y0 * 5), seed));
      };
      if (door) {
        put(x - ww / 2, y0, x + ww / 2, y0 + hh, -0.05f, 0.03f, house ? rgb(0x3f5348) : rgb(0x6a5b4a), T);
        if (fine) put(x - ww / 2 - 0.12f, y0 + hh, x + ww / 2 + 0.12f, y0 + hh + 0.22f, -0.05f, 0.06f, rgb(0x7d766a), 0);
        return;
      }
      put(x - ww / 2, y0, x + ww / 2, y0 + hh, -0.05f, 0.015f, rgb(0x22282c), 0);
      if (!fine) return;
      const Color frame = house ? rgb(0xd8d6cc) : rgb(0x6d6558);
      for (float a : {-0.5f, 0.0f, 0.5f}) put(x + a * ww - 0.03f, y0, x + a * ww + 0.03f, y0 + hh, 0.0f, 0.045f, frame, 0);
      for (float b : {0.0f, 0.5f, 1.0f}) put(x - ww / 2, y0 + b * hh - 0.025f, x + ww / 2, y0 + b * hh + 0.025f, 0.0f, 0.04f, frame, 0);
      put(x - ww / 2 - 0.08f, y0 - 0.1f, x + ww / 2 + 0.08f, y0, -0.02f, 0.09f, rgb(0x8b867a), 0);
    };
    if (house) {
      const int bays = std::max(3, int(w / 3.2f));
      for (int i = 0; i < bays; i++) {
        const float x = -hx + w * (float(i) + 0.5f) / float(bays);
        if (i == bays / 2) opening(x, rise, 0.95f, 2.0f, 1, true);
        else opening(x, rise + 0.85f, 1.05f, 1.0f, 1, false);
        opening(x, rise + 2.75f, 0.95f, 0.8f, 1, false);
        if (i % 2 == 0) opening(x, rise + 0.95f, 0.9f, 0.9f, -1, false);
      }
      for (float side : {-1.0f, 1.0f}) {
        if (!(stacks & (side < 0 ? 1 : 2))) continue;
        const float x = side * (hx - 0.6f), top = eave + up + 1.3f;
        box(s, f, {x - 0.42f, eave, -0.4f}, {x + 0.42f, top, 0.4f}, lit(stone, 0.95f), M, 3.0f);
        if (fine) box(s, f, {x - 0.5f, top - 0.2f, -0.48f}, {x + 0.5f, top - 0.08f, 0.48f}, rgb(0x7f7a6f), 0, 1);
        if (fine) box(s, f, {x - 0.13f, top, -0.13f}, {x + 0.13f, top + 0.35f, 0.13f}, rgb(0x8e5a40), 0, 1);
      }
    } else {
      const float door = std::min(shed ? 1.1f : 2.6f, w * 0.4f);
      const int doors = std::max(1, int(w / 14));
      for (int i = 0; i < doors; i++) opening(-hx + w * (float(i) + 0.45f) / float(doors), rise, door, shed ? 1.85f : 2.5f, 1, true);
      if (!shed)
        for (int i = 0; i < doors * 2; i++) opening(-hx + w * (float(i) + 0.08f + 0.3f * hash01(i, 2, seed)) / float(doors * 2) + 0.8f, rise + 1.2f, 0.6f, 0.75f, 1, false);
    }
  }
  return out;
}

MappedPiece granitePile(Vector3 at, float spread, int stacks, uint32_t seed, const std::function<float(float, float)>& ground, const Road* keepOff) {
  MappedPiece out;
  for (int k = 0; k < stacks; k++) {
    const float a = 2.4f * float(k) + hash01(k, 1, seed), r = spread * std::sqrt((float(k) + 0.3f) / float(stacks));
    const float x = at.x + r * std::cos(a), z = at.z + r * std::sin(a);
    float w = 2.0f + 1.3f * hash01(k, 2, seed), d = 1.4f + 0.9f * hash01(k, 3, seed);
    w *= 1 - 0.35f * r / std::max(1.0f, spread), d *= 1 - 0.35f * r / std::max(1.0f, spread);
    if (keepOff && keepOff->distTo(x, z, 0, float(keepOff->pts.size())) < w + 1.6f) continue;
    float y = ground(x, z);
    for (float q = 0; q < 6.2f; q += 1.57f) y = std::min(y, ground(x + w * 0.8f * std::cos(q), z + w * 0.8f * std::sin(q)));
    const float yaw = 0.5f + 0.5f * (hash01(k, 4, seed) - 0.5f);  // (the joints run one way through the hill)
    const int slabs = 2 + int(3.2f * hash01(k, 5, seed) * (1.25f - r / std::max(1.0f, spread)));
    float ox = 0, oz = 0;
    y -= 0.35f;
    for (int i = 0; i < slabs; i++) {
      const uint32_t sd = seed * 31 + uint32_t(k * 17 + i);
      const float th = (i == 0 ? 0.62f : 0.34f) + 0.22f * hash01(i, 6, sd);
      Frame f = turned({x + ox, y + th, z + oz}, yaw + 0.16f * (hash01(i, 7, sd) - 0.5f));
      // (Each lies nearly level, a degree or two off.)
      const float tip = 0.07f * (hash01(i, 8, sd) - 0.5f), tip2 = 0.07f * (hash01(i, 9, sd) - 0.5f);
      f.y = Vector3Normalize({f.y.x + tip, 1, f.y.z + tip2});
      f.x = Vector3Normalize(Vector3CrossProduct(f.y, f.z)), f.z = Vector3CrossProduct(f.x, f.y);
      const float in = 1 - 0.1f * float(i) + 0.12f * (hash01(i, 10, sd) - 0.5f);
      const Color stone = lit(kGranite, 0.92f + 0.16f * hash01(i, 11, sd));
      boulderBlock(out.full, f, {w * in, th, d * in}, 9, sd, stone, kLichen, kMoss);
      boulderBlock(out.lite, f, {w * in, th, d * in}, 2, sd, stone, kLichen, kMoss);
      y += 2 * th * 0.93f;
      ox += 0.35f * (hash01(i, 12, sd) - 0.5f), oz += 0.35f * (hash01(i, 13, sd) - 0.5f);
      w *= 0.93f, d *= 0.95f;
    }
  }
  return out;
}

MappedPiece timberFootbridge(const Bridge& b, const Road& road, const Terrain& t) {
  MappedPiece out;
  const Vector3 a = road.at(b.from).pos, z = road.at(b.to).pos;
  const float len = std::hypot(z.x - a.x, z.z - a.z);
  Frame f;
  f.o = a, f.x = Vector3Normalize(Vector3Subtract(z, a)), f.z = Vector3Normalize(Vector3CrossProduct(f.x, {0, 1, 0})), f.y = Vector3CrossProduct(f.z, f.x);
  const uint8_t T = atlas("timber"), D = atlas("drystone");
  const Color grey = rgb(0x8c8271), dark = rgb(0x6b6151), stone = rgb(0x7f7d74);
  const float half = 0.78f;
  for (int level = 0; level < 2; level++) {
    const bool fine = level == 0;
    Soup& s = fine ? out.full : out.lite;
    // The deck: boards across, a finger apart.
    if (fine) {
      const int n = int(len / 0.16f);
      for (int i = 0; i < n; i++) {
        const float x = len * float(i) / float(n);
        box(s, f, {x + 0.006f, -0.05f, -half}, {x + len / float(n) - 0.006f, 0.012f, half}, lit(grey, 0.86f + 0.26f * hash01(i, 1, 71)), T, 1.6f, 2, hash01(i, 2, 71));
      }
    } else
      box(s, f, {0, -0.05f, -half}, {len, 0.012f, half}, grey, T, 1.6f, 2);
    // Its beams, boarded over, and the rails and posts.
    for (float side : {-1.0f, 1.0f}) {
      const float zz = side * half;
      box(s, f, {-0.3f, -0.48f, zz - 0.07f}, {len + 0.3f, -0.02f, zz + 0.07f}, dark, T, 1.6f, 0);
      for (float y : {0.42f, 0.8f, 1.2f})
        box(s, f, {-0.1f, y - 0.06f, zz - side * 0.1f - 0.025f}, {len + 0.1f, y + 0.06f, zz - side * 0.1f + 0.025f}, lit(grey, 1.05f), T, 1.6f, 0, y);
      const int posts = std::max(2, int(std::lround(len / 1.7f)));
      for (int i = 0; i <= posts; i++) {
        const float x = len * float(i) / float(posts);
        box(s, f, {x - 0.06f, -0.45f, zz - 0.06f}, {x + 0.06f, 1.3f, zz + 0.06f}, lit(grey, 0.95f), T, 1.6f, 1, 0.13f * float(i));
      }
    }
    // Its piers: squared granite, mossy, one out in the river (the spans
    // are 13.4 and 9.3 m in an account of its building) and one at each bank.
    for (float at : {0.0f, len * 13.4f / 22.7f, len}) {
      const Vector3 p = f.at(at, 0, 0);
      float low = t.heightAt(p.x, p.z);
      for (float dx : {-0.8f, 0.8f})
        for (float dz : {-1.1f, 1.1f}) low = std::min(low, t.surfaceAt(f.at(at + dx, 0, dz).x, f.at(at + dx, 0, dz).z));
      const float foot = low - a.y - 0.9f, hw = 0.55f;
      if (foot > -0.5f) continue;
      Frame g = f;
      g.y = {0, 1, 0};
      box(s, g, {at - hw, foot, -half - 0.25f}, {at + hw, -0.48f, half + 0.25f}, stone, D, 2.0f);
      if (fine) box(s, g, {at - hw - 0.08f, -0.6f, -half - 0.33f}, {at + hw + 0.08f, -0.46f, half + 0.33f}, mixTo(stone, kMoss, 0.45f), D, 2.0f);
    }
  }
  return out;
}

MappedPiece logClam(Vector3 a, Vector3 b, float rail, const Terrain& t) {
  MappedPiece out;
  const uint8_t T = atlas("timber");
  const Color pale = rgb(0xb39b74), bark = rgb(0x6e5d49);
  a.y = t.surfaceAt(a.x, a.z) + 0.62f, b.y = t.surfaceAt(b.x, b.z) + 0.62f;
  a.y = b.y = std::max(a.y, b.y);
  const Vector3 mid = Vector3Lerp(a, b, 0.52f);
  auto trunk = [&](Vector3 p, Vector3 q, float r0, float r1, int seed) {
    Frame f;
    f.o = p, f.x = Vector3Normalize(Vector3Subtract(q, p)), f.z = Vector3Normalize(Vector3CrossProduct(f.x, {0, 1, 0})), f.y = Vector3CrossProduct(f.z, f.x);
    const float len = Vector3Distance(p, q);
    // Round below, hewn flat on top; a groove across the top every foot or so.
    constexpr int kN = 10;
    for (int level = 0; level < 2; level++) {
      Soup& s = level ? out.lite : out.full;
      const int n = level ? 4 : std::max(8, int(len / 0.14f));
      auto at = [&](int i, int k) {
        const float x = len * float(i) / float(n), r = r0 + (r1 - r0) * float(i) / float(n);
        const float bend = 0.05f * std::sin(x * 0.7f + float(seed));
        const float an = kPi * (0.22f + 1.56f * float(k) / float(kN)) + kPi / 2;  // from one edge of the flat, under, to the other
        return f.at(x, r * std::sin(an) - 0.1f, r * std::cos(an) * 1.02f + bend);
      };
      for (int i = 0; i < n; i++) {
        for (int k = 0; k < kN; k++) {
          const Vector3 q4[4] = {at(i, k), at(i + 1, k), at(i + 1, k + 1), at(i, k + 1)};
          const float an = kPi * (0.22f + 1.56f * (float(k) + 0.5f) / float(kN)) + kPi / 2;
          const Vector2 uv[4] = {{0.11f * float(k) / kN, len * float(i) / float(n) / 1.6f}, {0.11f * float(k) / kN, len * float(i + 1) / float(n) / 1.6f}, {0.11f * float(k + 1) / kN, len * float(i + 1) / float(n) / 1.6f}, {0.11f * float(k + 1) / kN, len * float(i) / float(n) / 1.6f}};
          face(s, q4, uv, mixTo(pale, bark, k > 1 && k < kN - 2 ? 0.75f : 0.35f), T, f.dir(0, std::sin(an), std::cos(an)));
        }
        Vector3 e[4] = {at(i, 0), at(i + 1, 0), at(i + 1, kN), at(i, kN)};
        const bool groove = !level && i % 3 == 1;
        if (groove)
          for (Vector3& v : e) v.y -= 0.02f;
        const Vector2 uv[4] = {{0.12f, len * float(i) / float(n) / 1.6f}, {0.12f, len * float(i + 1) / float(n) / 1.6f}, {0.22f, len * float(i + 1) / float(n) / 1.6f}, {0.22f, len * float(i) / float(n) / 1.6f}};
        face(s, e, uv, groove ? lit(pale, 0.62f) : lit(pale, 0.97f + 0.1f * hash01(i, seed, 5)), T, {0, 1, 0});
      }
      // Its cut ends.
      for (int end : {0, n})
        for (int k = 0; k < kN; k++) {
          const Vector3 c = Vector3Scale(Vector3Add(at(end, 0), at(end, kN)), 0.5f);
          const Vector3 q4[4] = {c, at(end, k), at(end, k + 1), c};
          Vector3 nn = f.dir(end ? 1 : -1, 0, 0), n3[3] = {nn, nn, nn};
          Vector3 x0[3] = {q4[0], q4[1], q4[2]};
          const Vector2 uv[3] = {};
          if (Vector3DotProduct(Vector3CrossProduct(Vector3Subtract(x0[1], x0[0]), Vector3Subtract(x0[2], x0[0])), nn) < 0) std::swap(x0[1], x0[2]);
          s.tri(x0, n3, uv, rgb(0xc7ae84), 0);
        }
    }
  };
  trunk(a, Vector3Lerp(mid, a, 0.01f), 0.34f, 0.29f, 1);
  trunk(Vector3Lerp(mid, b, 0.01f), b, 0.31f, 0.27f, 2);
  // The handrail: poles, on stakes pegged to the trunks' side.
  const Vector3 along = Vector3Normalize(Vector3Subtract(b, a)), side = Vector3Scale(Vector3Normalize(Vector3CrossProduct(along, {0, 1, 0})), rail);
  const float len = Vector3Distance(a, b);
  const int posts = 7;
  Vector3 last{};
  for (int i = 0; i <= posts; i++) {
    const float x = 0.3f + (len - 0.6f) * float(i) / float(posts);
    const Vector3 foot = Vector3Add(Vector3Add(a, Vector3Scale(along, x)), Vector3Add(Vector3Scale(side, 0.32f), {0, -0.3f, 0}));
    const Vector3 top = Vector3Add(foot, Vector3Add(Vector3Scale(side, 0.1f + 0.05f * hash01(i, 1, 9)), {0, 1.32f, 0}));
    for (Soup* s : {&out.full, &out.lite}) {
      pole(*s, foot, Vector3Add(top, {0, 0.06f, 0}), 0.045f, 0.035f, s == &out.full ? 6 : 3, bark, T, 0.1f * float(i));
      if (i) pole(*s, Vector3Subtract(last, Vector3Scale(along, 0.12f)), Vector3Add(top, Vector3Scale(along, 0.12f)), 0.04f, 0.036f, s == &out.full ? 6 : 3, lit(bark, 1.15f), T, 0.13f * float(i));
    }
    last = top;
  }
  // The boulders it lies on: at the banks, and one in the stream.
  const Vector3 rests[3] = {a, mid, b};
  for (int i = 0; i < 3; i++) {
    const Vector3 p = rests[i];
    const float g = std::min(t.heightAt(p.x, p.z), p.y - 0.6f) - 0.3f, top = p.y - 0.36f, h = (top - g) / 2;
    Frame f = turned({p.x, g + h, p.z}, 0.7f * float(i));
    const float w = i == 1 ? 1.2f : 0.95f;
    boulderBlock(out.full, f, {w, h, w * 0.8f}, 8, uint32_t(90 + i), lit(kGranite, 0.85f), kLichen, kMoss);
    boulderBlock(out.lite, f, {w, h, w * 0.8f}, 2, uint32_t(90 + i), lit(kGranite, 0.85f), kLichen, kMoss);
  }
  return out;
}
