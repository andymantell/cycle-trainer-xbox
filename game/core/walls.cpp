#include "walls.h"

#include <algorithm>
#include <cmath>
#include <array>
#include <map>
#include <string>

#include "material.h"
#include "noise.h"

bool gWallsOn = true;

namespace {

constexpr float kStep = 0.5f;   // between the wall's stations along it, metres
constexpr int kCoarse = 3;      // a stretch without modelled stones: every 3rd station
constexpr int kFar = 6;         // its far copy: every 6th
constexpr int kChunk = 30;      // stations to a piece of the soup (15 m)
constexpr float kTile = 2.0f;   // the drystone photo spans 2 m (Poly Haven stone_wall)
constexpr float kGateMax = 10;  // a cut longer than this along the wall is no gateway

Color mixc(Color a, Color b, float t) {
  t = std::clamp(t, 0.0f, 1.0f);
  return {(unsigned char)(a.r + (b.r - a.r) * t), (unsigned char)(a.g + (b.g - a.g) * t), (unsigned char)(a.b + (b.b - a.b) * t), 255};
}
Color mul(Color c, float f) {
  auto ch = [&](unsigned char v) { return (unsigned char)std::clamp(int(float(v) * f + 0.5f), 0, 255); };
  return {ch(c.r), ch(c.g), ch(c.b), 255};
}
Vector3 add3(Vector3 a, Vector3 b, Vector3 c) { return Vector3Add(Vector3Add(a, b), c); }

// One stone: a box of half sizes h along ax, ay (up-ish) and az, its
// corners pushed about so no two are alike. Round: each corner's normal
// points out from the middle, so it shades as a rounded boulder (granite)
// though it's 10 triangles; otherwise its faces are flat (split stone).
// Under the rock photo, in colour k, its foot (-ay) darker.
void stone(Soup& sp, Vector3 c, Vector3 ax, Vector3 ay, Vector3 az, Vector3 h, uint32_t key, Color k, bool round,
           bool bottom = false, bool back = true, bool ends = true) {
  Vector3 v[8], rn[8];
  for (int i = 0; i < 8; i++) {
    const float sx = (i & 1) ? 1.0f : -1.0f, sy = (i & 2) ? 1.0f : -1.0f, sz = (i & 4) ? 1.0f : -1.0f;
    auto j = [&](int a) { return 1.0f + 0.34f * (hash01(int(key), i * 3 + a, 7121) - 0.5f); };
    // (Round: the corners in a little, as if knocked off.)
    const float in = round ? 0.84f : 1.0f;
    const float x = sx * h.x * j(0) * in, y = sy * h.y * j(1) * in, z = sz * h.z * j(2) * in;
    v[i] = add3(c, Vector3Scale(ax, x), Vector3Add(Vector3Scale(ay, y), Vector3Scale(az, z)));
    rn[i] = Vector3Normalize(add3(Vector3Scale(ax, sx / h.x), Vector3Scale(ay, sy / h.y * 1.3f), Vector3Scale(az, sz / h.z)));
  }
  const Color top = k, foot = mul(k, 0.7f);
  const uint8_t M = mat(Material::Rock);
  // The faces, each corner list going round its outward normal.
  static const int faces[6][4] = {{0, 2, 6, 4}, {1, 5, 7, 3}, {0, 4, 5, 1}, {2, 3, 7, 6}, {0, 1, 3, 2}, {4, 6, 7, 5}};
  for (int f = 0; f < 6; f++) {
    if (f == 2 && !bottom) continue;  // (its underside, in the ground or on the wall)
    if (f == 4 && !back) continue;    // (its back, in the wall)
    if (f < 2 && !ends) continue;     // (its ends, against its neighbours': a cope's)
    const int* q = faces[f];
    Vector3 fn = Vector3Normalize(Vector3CrossProduct(Vector3Subtract(v[q[1]], v[q[0]]), Vector3Subtract(v[q[2]], v[q[0]])));
    // (Wound round its outward normal, whichever way round the axes are.)
    const Vector3 mid = Vector3Scale(add3(v[q[0]], v[q[1]], Vector3Add(v[q[2]], v[q[3]])), 0.25f);
    const bool flip = Vector3DotProduct(fn, Vector3Subtract(mid, c)) < 0;
    if (flip) fn = Vector3Negate(fn);
    for (int tri = 0; tri < 2; tri++) {
      int a = q[0], b = q[1 + tri], d = q[2 + tri];
      if (flip) std::swap(b, d);
      const Vector3 p[3] = {v[a], v[b], v[d]};
      const Vector3 n[3] = {round ? rn[a] : fn, round ? rn[b] : fn, round ? rn[d] : fn};
      const Vector2 uv[3] = {{0, 0}, {0, 0}, {0, 0}};
      sp.tri(p, n, uv, k, M);
      const size_t s = sp.col.size() - 3;
      for (int e = 0; e < 3; e++) sp.col[s + e] = ((e == 0 ? a : e == 1 ? b : d) & 2) ? top : foot;
    }
  }
}


// The stones' shapes by role (walls.h wallStoneParts): length (X), height
// (Y) and depth (Z), metres at scale 1.
struct Shape {
  float x, y, z;
};
constexpr Shape kFace[3] = {{1, 0.55f, 0.5f}, {1, 0.45f, 0.5f}, {1, 0.68f, 0.55f}};
constexpr Shape kTop[3] = {{1, 0.5f, 1.05f}, {1, 0.45f, 1.3f}, {1, 0.55f, 1.6f}};
constexpr Shape kRubble[3] = {{1, 0.55f, 0.75f}, {1, 0.45f, 0.9f}, {1, 0.7f, 0.8f}};
constexpr Shape kPost[3] = {{0.34f, 1.9f, 0.4f}, {0.3f, 1.8f, 0.45f}, {0.38f, 2.0f, 0.36f}};

// A rounded stone: a superellipsoid (exponent e: 1 an ellipsoid, towards 0
// a box) of half sizes h, its surface knocked about by a noise of the
// direction (the same at every level of detail), cut flat underneath at
// the lowest ring. Rings: latitudes (degrees) from the bottom up, then the
// top. Its foot at y = 0. Colour by palette, per vertex.
Soup roundStone(Shape sh, float e, const std::vector<float>& rings, int segs, uint32_t key, bool woods) {
  const Vector3 h{sh.x / 2, sh.y / 2, sh.z / 2};
  auto spow = [](float v, float k) { return (v < 0 ? -1.0f : 1.0f) * std::pow(std::fabs(v), k); };
  std::vector<Vector3> v;  // rings * segs, then the top, then the bottom's middle
  for (size_t r = 0; r < rings.size(); r++) {
    const float lat = rings[r] * 0.0174533f;
    for (int j = 0; j < segs; j++) {
      const float lon = 6.2831853f * (float(j) + 0.5f * float(r & 1)) / float(segs);
      const float cl = std::cos(lat);
      Vector3 q{h.x * spow(cl, e) * spow(std::cos(lon), e), h.y * spow(std::sin(lat), e), h.z * spow(cl, e) * spow(std::sin(lon), e)};
      const float bump = 1 + 0.11f * noise2(lon * 1.1f + lat * 0.6f + float(key % 7), lat * 1.7f + 3.1f, key) +
                         0.05f * noise2(lon * 3.1f, lat * 3.3f + 1.3f, key + 1);
      v.push_back(Vector3Scale(q, bump));
    }
  }
  const float topBump = 1 + 0.08f * noise2(0.3f, 9.1f, key);
  v.push_back({0, h.y * topBump, 0});
  float lo = 1e9f;
  for (const Vector3& q : v) lo = std::min(lo, q.y);
  Vector3 bottom{0, 0, 0};
  for (int j = 0; j < segs; j++) bottom = Vector3Add(bottom, v[size_t(j)]);
  bottom = Vector3Scale(bottom, 1.0f / float(segs));
  v.push_back(bottom);
  for (Vector3& q : v) q.y -= lo;
  const int R = int(rings.size()), top = R * segs, bot = top + 1;
  std::vector<std::array<int, 3>> tris;
  for (int r = 0; r + 1 < R; r++)
    for (int j = 0; j < segs; j++) {
      const int a = r * segs + j, b = r * segs + (j + 1) % segs, c = (r + 1) * segs + j, d = (r + 1) * segs + (j + 1) % segs;
      tris.push_back({a, c, b}), tris.push_back({b, c, d});
    }
  for (int j = 0; j < segs; j++) {
    tris.push_back({(R - 1) * segs + j, top, (R - 1) * segs + (j + 1) % segs});
    tris.push_back({j, (j + 1) % segs, bot});
  }
  // Smooth normals, each the faces' round it; the winding made outward.
  std::vector<Vector3> n(v.size(), Vector3{0, 0, 0});
  Vector3 mid{0, h.y, 0};
  for (auto& tr : tris) {
    Vector3 fn = Vector3CrossProduct(Vector3Subtract(v[size_t(tr[1])], v[size_t(tr[0])]), Vector3Subtract(v[size_t(tr[2])], v[size_t(tr[0])]));
    const Vector3 c = Vector3Scale(add3(v[size_t(tr[0])], v[size_t(tr[1])], v[size_t(tr[2])]), 1.0f / 3);
    if (Vector3DotProduct(fn, Vector3Subtract(c, mid)) < 0) std::swap(tr[1], tr[2]), fn = Vector3Negate(fn);
    for (int k : tr) n[size_t(k)] = Vector3Add(n[size_t(k)], fn);
  }
  // Colour: lichened granite (pale grey-green and yellow-grey patches, as
  // on Dartmoor's walls) or, in the woods, damp stone with moss over its
  // top and in patches down its sides. Darker underneath.
  const Color stoneK = woods ? Color{119, 115, 106, 255} : Color{146, 141, 131, 255};
  const Color lichen = Color{190, 194, 172, 255}, lichenY = Color{190, 182, 128, 255};
  const Color moss = Color{92, 112, 52, 255};
  std::vector<Color> k(v.size());
  for (size_t i = 0; i < v.size(); i++) {
    n[i] = Vector3Normalize(n[i]);
    const Vector3 q = v[i];
    Color c = mul(stoneK, 0.9f + 0.18f * (0.5f + 0.5f * noise2(q.x * 3.1f + q.y * 2.3f, q.z * 3.3f, key + 5)));
    const float patch = noise2(q.x * 2.4f + q.z * 1.3f, q.y * 2.6f - q.z * 1.1f, key + 9);
    if (!woods) {
      c = mixc(c, (key & 1) ? lichen : lichenY, 0.65f * smoothstep(0.05f, 0.4f, patch) * (0.6f + 0.4f * std::max(n[i].y, 0.0f)));
    } else {
      const float m = std::max(smoothstep(0.1f, 0.7f, n[i].y) * (0.7f + 0.3f * patch), 0.8f * smoothstep(0.15f, 0.45f, patch));
      c = mixc(mixc(c, lichen, 0.25f * smoothstep(-0.4f, -0.1f, patch)), moss, 0.85f * m);
    }
    k[i] = mul(c, n[i].y < -0.3f ? 0.68f : 1.0f);
  }
  Soup s;
  for (auto& tr : tris) {
    const Vector3 p[3] = {v[size_t(tr[0])], v[size_t(tr[1])], v[size_t(tr[2])]};
    const Vector3 nn[3] = {n[size_t(tr[0])], n[size_t(tr[1])], n[size_t(tr[2])]};
    const Vector2 uv[3] = {{0, 0}, {0, 0}, {0, 0}};
    s.tri(p, nn, uv, k[size_t(tr[0])], 0);
    s.col[s.col.size() - 2] = k[size_t(tr[1])], s.col[s.col.size() - 1] = k[size_t(tr[2])];
  }
  return s;
}

const Shape& shapeOf(char role, int i) {
  switch (role) {
    case 't': return kTop[i];
    case 'r': return kRubble[i];
    case 'p': return kPost[i];
    default: return kFace[i];
  }
}

}  // namespace

void wallStoneParts(std::vector<std::pair<std::string, Soup>>& out) {
  for (const char* pal : {"moor", "woods"})
    for (char role : {'f', 't', 'r', 'p'})
      for (int i = 0; i < 3; i++) {
        const bool woods = pal[0] == 'w';
        const float e = role == 'p' ? 0.22f : 0.55f;
        const uint32_t key = uint32_t(role) * 31u + uint32_t(i) * 7u + (woods ? 1000u : 0u);
        const std::string name = std::string("wallstone_") + pal + "_" + role + std::to_string(i);
        const Shape& sh = shapeOf(role, i);
        out.push_back({name, roundStone(sh, e, {-55, -25, 10, 40, 68}, 11, key, woods)});
        out.push_back({name + "_mid", roundStone(sh, e, {-45, 0, 45}, 7, key, woods)});
        out.push_back({name + "_far", roundStone(sh, e, {-35, 35}, 5, key, woods)});
      }
}

namespace {
// A line resampled: where along it, which way it runs.
struct Path {
  std::vector<Vector3> pts;
  std::vector<float> cum;
  explicit Path(const std::vector<Vector3>& line) : pts(line) {
    cum.push_back(0);
    for (size_t i = 1; i < pts.size(); i++) cum.push_back(cum.back() + std::hypot(pts[i].x - pts[i - 1].x, pts[i].z - pts[i - 1].z));
  }
  float length() const { return cum.back(); }
  Vector3 at(float s) const {
    s = std::clamp(s, 0.0f, length());
    size_t i = size_t(std::upper_bound(cum.begin(), cum.end(), s) - cum.begin());
    i = std::clamp(i, size_t(1), pts.size() - 1);
    float f = (s - cum[i - 1]) / std::max(cum[i] - cum[i - 1], 1e-4f);
    return {pts[i - 1].x + (pts[i].x - pts[i - 1].x) * f, 0, pts[i - 1].z + (pts[i].z - pts[i - 1].z) * f};
  }
  // (Eased round a corner: over a metre and a half each way.)
  Vector3 dir(float s) const {
    Vector3 a = at(s - 0.75f), b = at(s + 0.75f);
    Vector3 d{b.x - a.x, 0, b.z - a.z};
    float l = Vector3Length(d);
    return l > 1e-4f ? Vector3Scale(d, 1 / l) : Vector3{1, 0, 0};
  }
};

// The wall across at one station.
struct Section {
  Vector3 c, along, side;  // middle (on the ground), its run, to its left
  float g = 0;             // the ground there
  float h = 0;             // how high its core stands
  float f = 1;             // how much of it still stands (1 whole, lower: tumbled)
  Vector3 p[7];            // left foot, left middle, left top, the ridge, right top, right middle, right foot
  Vector3 n[7];
  Color k[7];
};

}  // namespace

void WallMap::add(Vector3 at, float half) {
  const int r = int(std::ceil(half / 0.5f));
  const int cx = int(std::floor(at.x / 0.5f)), cz = int(std::floor(at.z / 0.5f));
  for (int i = -r; i <= r; i++)
    for (int j = -r; j <= r; j++)
      if (float(i * i + j * j) * 0.25f <= (half + 0.35f) * (half + 0.35f)) cells_.insert((int64_t(cx + i) << 32) ^ int64_t(uint32_t(cz + j)));
}

bool WallMap::on(float x, float z, float r) const {
  if (cells_.empty()) return false;
  const int k = int(std::ceil(r / 0.5f));
  const int cx = int(std::floor(x / 0.5f)), cz = int(std::floor(z / 0.5f));
  for (int i = -k; i <= k; i++)
    for (int j = -k; j <= k; j++)
      if (cells_.count((int64_t(cx + i) << 32) ^ int64_t(uint32_t(cz + j)))) return true;
  return false;
}

void buildWall(TiledSoup& soup, const Terrain& t, const std::vector<Vector3>& line, const WallLook& look, uint32_t seed,
               const std::function<WallCut(float, float)>& cut, const std::function<bool(float, float)>& detail, WallMap* map,
               WallStats* stats, Detail* det, const char* palette) {
  if (line.size() < 2) return;
  const Path path(line);
  const int n = int(path.length() / kStep);
  if (n < 4) return;
  const bool granite = look.kind == WallLook::Granite;
  const int atlas = plantAtlas("drystone");
  const uint8_t body = atlas >= 0 ? uint8_t(kPlantMaterial + atlas) : mat(Material::Rock);
  const float bw = look.base / 2, tw = look.top / 2;

  // What stops it at each station; a long run of "gateway" (the wall
  // alongside the trail, not across it) is only a gap.
  std::vector<WallCut> cuts(size_t(n) + 1);
  for (int i = 0; i <= n; i++) {
    Vector3 c = path.at(float(i) * kStep);
    cuts[size_t(i)] = cut(c.x, c.z);
  }
  for (int i = 0; i <= n;) {
    if (cuts[size_t(i)] != WallCut::Gate) {
      i++;
      continue;
    }
    int j = i;
    while (j <= n && cuts[size_t(j)] != WallCut::None) j++;
    bool gap = float(j - i) * kStep > kGateMax;
    for (int q = i; q < j; q++)
      if (gap || cuts[size_t(q)] == WallCut::Gap) gap = true;
    if (gap)
      for (int q = i; q < j; q++) cuts[size_t(q)] = WallCut::Gap;
    i = j;
  }

  const float L0 = float(seed % 997) * 3.1f;  // (each wall its own stretch of the noise)
  auto noise = [&](float s, float f, float row) { return noise2((s + L0) * f, row, seed); };

  // How far each station is from a tumbled end (a gap's) and from a
  // gateway's, along the wall.
  std::vector<float> fromGap(size_t(n) + 1, 1e9f), fromGate(size_t(n) + 1, 1e9f);
  for (int pass = 0; pass < 2; pass++) {
    float dGap = 1e9f, dGate = 1e9f;
    for (int q = 0; q <= n; q++) {
      const int i = pass ? n - q : q;
      if (cuts[size_t(i)] == WallCut::Gap) dGap = 0;
      if (cuts[size_t(i)] == WallCut::Gate) dGate = 0;
      fromGap[size_t(i)] = std::min(fromGap[size_t(i)], dGap), fromGate[size_t(i)] = std::min(fromGate[size_t(i)], dGate);
      dGap += kStep, dGate += kStep;
    }
  }

  auto section = [&](int i) {
    Section S;
    const float s = float(i) * kStep;
    S.c = path.at(s), S.along = path.dir(s), S.side = {-S.along.z, 0, S.along.x};
    S.g = t.surfaceAt(S.c.x, S.c.z);
    // Standing or tumbled: long slumps where the noise is high (more of
    // them the more ruined it is), short notches where a few top stones
    // have gone, and tumbling down to its end at a gap.
    const float slumpAt = 0.62f - 0.9f * look.ruin;
    const float slump = smoothstep(slumpAt, slumpAt + 0.18f, noise(s, 1 / 23.0f, 0.5f));
    const float notch = look.ruin > 0.02f ? 0.35f * smoothstep(0.55f, 0.75f, noise(s, 1 / 3.5f, 9.5f)) : 0.0f;
    S.f = (1 - 0.78f * slump) * (1 - notch);
    const float dg = fromGap[size_t(i)];
    if (dg < 3.5f) S.f *= 0.25f + 0.75f * smoothstep(0.0f, 3.5f, dg - kStep);
    S.f = std::clamp(S.f, 0.18f, 1.0f);
    S.h = look.height * (1 + 0.07f * noise(s, 1 / 6.0f, 2.5f) + 0.035f * noise(s, 1 / 1.3f, 3.5f)) * S.f;
    // Tumbled, it spreads: a low hump, wider than the wall stood.
    const float spread = (1 - S.f);
    const float hb = bw + 0.5f * spread, ht = tw + 0.25f * spread;
    const float lean = 0.07f * noise(s, 1 / 14.0f, 4.5f) * S.h * S.f;  // settled to one side
    const float bulgeL = 0.035f + 0.03f * noise(s, 1 / 2.2f, 5.5f), bulgeR = 0.035f + 0.03f * noise(s, 1 / 2.2f, 6.5f);
    auto jit = [&](int row) { return 0.02f * (hash01(i, row, seed + 31) - 0.5f); };
    const float gl = t.surfaceAt(S.c.x - S.side.x * hb, S.c.z - S.side.z * hb), gr = t.surfaceAt(S.c.x + S.side.x * hb, S.c.z + S.side.z * hb);
    auto at = [&](float off, float y) { return Vector3{S.c.x + S.side.x * off, y, S.c.z + S.side.z * off}; };
    const float midH = 0.42f * S.h, mid = (hb + ht) / 2;
    // (side +: left. Feet a little into the ground, so no edge shows.)
    S.p[0] = at(hb + jit(0), std::min(gl, S.g) - 0.15f);
    S.p[1] = at(mid + bulgeL + 0.45f * lean + jit(1), S.g + midH);
    S.p[2] = at(ht + lean + jit(2), S.g + S.h);
    S.p[3] = at(lean, S.g + S.h + (granite ? 0.04f : 0.02f) + 0.15f * spread * S.h);
    S.p[4] = at(-ht + lean + jit(4), S.g + S.h);
    S.p[5] = at(-mid - bulgeR + 0.45f * lean + jit(5), S.g + midH);
    S.p[6] = at(-hb + jit(6), std::min(gr, S.g) - 0.15f);
    // Normals across (the run's own way in is the same everywhere).
    auto across = [&](Vector3 a, Vector3 b) {  // outward from the edge a->b going round the top, left to right
      Vector3 e = Vector3Subtract(b, a);
      return Vector3Normalize(Vector3CrossProduct(S.along, e));
    };
    Vector3 e01 = across(S.p[0], S.p[1]), e12 = across(S.p[1], S.p[2]), e23 = across(S.p[2], S.p[3]);
    Vector3 e34 = across(S.p[3], S.p[4]), e45 = across(S.p[4], S.p[5]), e56 = across(S.p[5], S.p[6]);
    S.n[0] = e01, S.n[1] = Vector3Normalize(Vector3Add(e01, e12)), S.n[2] = Vector3Normalize(Vector3Add(e12, e23));
    S.n[3] = Vector3Normalize(Vector3Add(e23, e34));
    S.n[4] = Vector3Normalize(Vector3Add(e34, e45)), S.n[5] = Vector3Normalize(Vector3Add(e45, e56)), S.n[6] = e56;
    // Colour: the stone's, a shade either way stone to stone, darker and
    // damp at its foot; lichen in pale patches, moss (in a wood) on its
    // top and its damp foot.
    static const float ao[7] = {0.6f, 0.88f, 1.0f, 1.04f, 1.0f, 0.88f, 0.6f};
    static const float mossRow[7] = {0.8f, 0.45f, 0.75f, 1.0f, 0.75f, 0.45f, 0.8f};
    for (int r = 0; r < 7; r++) {
      Color k = mul(look.stone, 0.92f + 0.14f * hash01(i / 2, r, seed + 41));
      const float li = look.lichenAmt * smoothstep(-0.15f, 0.45f, noise(s, 1 / 1.7f, 11.5f + float(r) * 1.3f));
      k = mixc(k, look.lichen, 0.7f * li);
      const float mo = look.mossAmt * mossRow[r] * smoothstep(-0.35f, 0.35f, noise(s, 1 / 2.6f, 21.5f + float(r) * 0.9f));
      k = mixc(k, look.moss, 0.85f * mo);
      S.k[r] = mul(k, ao[r]);
    }
    return S;
  };

  // The core between two stations: six strips round it from foot to foot.
  // rows: which of the section's points it goes round (all of them near
  // the road; further off, foot, top and ridge; its far copy, foot and ridge).
  static const std::vector<int> kAll{0, 1, 2, 3, 4, 5, 6}, kLess{0, 2, 3, 4, 6}, kLeast{0, 3, 6};
  auto core = [&](Soup& sp, const Section& a, const Section& b, float sa, float sb, const std::vector<int>& rows) {
    for (size_t ri = 0; ri + 1 < rows.size(); ri++) {
      const int r = rows[ri], r1 = rows[ri + 1];
      // Texture: u along the wall, v up it from the ground (the courses
      // follow the land), each face its own part of the photo.
      auto uv = [&](const Section& S, int q, float s) {
        const float off = q <= 2 ? 0.0f : 0.43f;
        const float up = q == 3 ? S.h + 0.3f : S.p[q].y - S.g;
        return Vector2{(s / kTile) + off, -up / kTile};
      };
      const Vector3 p0[3] = {a.p[r], b.p[r], b.p[r1]}, p1[3] = {a.p[r], b.p[r1], a.p[r1]};
      const Vector3 n0[3] = {a.n[r], b.n[r], b.n[r1]}, n1[3] = {a.n[r], b.n[r1], a.n[r1]};
      const Vector2 t0[3] = {uv(a, r, sa), uv(b, r, sb), uv(b, r1, sb)}, t1[3] = {uv(a, r, sa), uv(b, r1, sb), uv(a, r1, sa)};
      sp.tri(p0, n0, t0, a.k[r], body);
      size_t s = sp.col.size() - 3;
      sp.col[s] = a.k[r], sp.col[s + 1] = b.k[r], sp.col[s + 2] = b.k[r1];
      sp.tri(p1, n1, t1, a.k[r], body);
      s = sp.col.size() - 3;
      sp.col[s] = a.k[r], sp.col[s + 1] = b.k[r1], sp.col[s + 2] = a.k[r1];
    }
  };
  // Its end: where it stops, the section closed (square at a gateway, a
  // tumbled end's hump).
  auto endCap = [&](Soup& sp, const Section& S, bool atStart) {
    Vector3 cen{S.c.x, S.g + 0.3f * S.h, S.c.z};
    const Vector3 out = atStart ? Vector3Negate(S.along) : S.along;
    for (int r = 0; r < 6; r++) {
      const Vector3 p[3] = {cen, atStart ? S.p[r + 1] : S.p[r], atStart ? S.p[r] : S.p[r + 1]};
      const Vector3 nn[3] = {out, out, out};
      const Vector2 tt[3] = {{0.3f, -0.3f * S.h / kTile}, {0.3f + float(r) * 0.12f, -(p[1].y - S.g) / kTile}, {0.42f + float(r) * 0.12f, -(p[2].y - S.g) / kTile}};
      sp.tri(p, nn, tt, mul(S.k[r], 0.9f), body);
    }
  };

  std::vector<Section> secs(size_t(n) + 1);
  std::vector<bool> made(size_t(n) + 1, false);
  auto sec = [&](int i) -> const Section& {
    if (!made[size_t(i)]) secs[size_t(i)] = section(i), made[size_t(i)] = true;
    return secs[size_t(i)];
  };

  long stones = 0;
  // Each run of standing wall, in pieces of up to kChunk stations.
  for (int i = 0; i <= n;) {
    if (cuts[size_t(i)] != WallCut::None) {
      i++;
      continue;
    }
    int j = i;
    while (j < n && cuts[size_t(j + 1)] == WallCut::None) j++;
    if (j - i < 2) {
      i = j + 1;
      continue;
    }
    const WallCut before = i > 0 ? cuts[size_t(i - 1)] : WallCut::None, after = j < n ? cuts[size_t(j + 1)] : WallCut::None;
    for (int a = i; a < j; a += kChunk) {
      const int b = std::min(a + kChunk, j);
      const Section& mid = sec((a + b) / 2);
      const bool fine = detail(mid.c.x, mid.c.z);
      Soup& sp = soup.at({mid.c.x, mid.g, mid.c.z});
      Soup& far = soup.farAt({mid.c.x, mid.g, mid.c.z});
      // The core: every station near the road, every third further off;
      // its far copy every sixth (the same stations at the joins).
      const int stepN = fine ? 1 : kCoarse;
      for (int q = a; q < b;) {
        int r = std::min(q + stepN, b);
        core(sp, sec(q), sec(r), float(q) * kStep, float(r) * kStep, fine ? kAll : kLess);
        q = r;
      }
      for (int q = a; q < b;) {
        int r = std::min(q + kFar, b);
        core(far, sec(q), sec(r), float(q) * kStep, float(r) * kStep, kLeast);
        q = r;
      }
      if (a == i) endCap(sp, sec(a), true), endCap(far, sec(a), true);
      if (b == j) endCap(sp, sec(b), false), endCap(far, sec(b), false);
      if (map)
        for (int q = a; q <= b; q++) map->add(sec(q).c, bw + 0.5f * (1 - sec(q).f));
      if (stats) stats->length += float(b - a) * kStep;
      if (!fine) continue;

      // The stones, near the road only.
      // A stone: modelled in the soup, or (granite, with a palette) one of
      // the rounded stone models drawn instanced, the same size and lie:
      // c its middle, ay its up, half its half sizes along ax, ay, az.
      const bool inst = det && palette && granite;
      auto put = [&](char role, Vector3 c, Vector3 ax, Vector3 ay, Vector3 az, Vector3 half, uint32_t key, Color k, bool round, bool back) {
        stones++;
        if (!inst || role == 'c') {
          stone(sp, c, ax, ay, az, half, key, k, round, false, back, role != 'c' || half.x > 0.1f);
          return;
        }
        const int vi = int(key % 3u);
        const Shape& sh = shapeOf(role, vi);
        const float scale = role == 't' ? 2 * half.z / sh.z : role == 'p' ? 2 * half.y / sh.y : 2 * half.x / sh.x;
        Vector3 base = Vector3Subtract(c, Vector3Scale(ay, half.y));
        // (A face's stone: its outer face where the soup's would be.)
        if (role == 'f') base = Vector3Add(base, Vector3Scale(az, half.z - scale * sh.z / 2));
        DetailPiece pc;
        pc.kind = det->kind(std::string("wallstone_") + palette + "_" + role + char('0' + vi), false, role != 'r', mat(Material::Rock));
        pc.at = base;
        pc.yaw = std::atan2(-ax.z, ax.x);
        const Vector3 axis = Vector3CrossProduct({0, 1, 0}, Vector3Normalize(ay));
        const float l = Vector3Length(axis);
        if (l > 1e-4f) pc.tiltAxis = Vector3Scale(axis, 1 / l), pc.tilt = std::asin(std::min(l, 1.0f));
        pc.scale = scale;
        const float bright = float(k.r + k.g + k.b) / std::max(1.0f, float(look.stone.r + look.stone.g + look.stone.b));
        pc.tint = std::clamp(bright, 0.75f, 1.25f);
        pc.rank = hash01(int(key), 3, 4117);
        pc.reach = role == 'r' ? 60.0f : 120.0f;
        det->add(pc);
      };
      auto H = [&](int q, int salt) { return hash01(q, salt, seed + 977); };
      auto stoneColour = [&](int q, int salt, float mossy) {
        Color k = mul(look.stone, 0.82f + 0.3f * H(q, salt));
        if (H(q, salt + 1) < look.lichenAmt * 0.8f) k = mixc(k, look.lichen, 0.3f + 0.4f * H(q, salt + 2));
        if (H(q, salt + 3) < look.mossAmt * mossy) k = mixc(k, look.moss, 0.45f + 0.4f * H(q, salt + 4));
        return k;
      };
      // Footing stones each side (Dartmoor's are boulders the size of a
      // sheep), and on granite more big stones set in the face.
      for (int sd = 0; sd < 2; sd++) {
        float s = float(a) * kStep + 0.3f * H(a, 100 + sd);
        while (s < float(b) * kStep) {
          const int q = std::clamp(int(s / kStep + 0.5f), a, b);
          // (Stones closer than the stations are apart: each its own, moved along to where it falls.)
          const float off = s - float(q) * kStep;
          const int hq = q * 16 + std::clamp(int((off + kStep) / kStep * 8), 0, 15);
          const Section& S = sec(q);
          const float len = granite ? 0.6f + 0.55f * H(hq, 110 + sd) : 0.28f + 0.3f * H(hq, 110 + sd);
          // (Coursed: the photo's courses are the face; its stones are the copes and through-stones.)
          if (S.f > 0.5f && granite) {
            const float hy = (granite ? 0.17f + 0.13f * H(hq, 120 + sd) : 0.11f + 0.07f * H(hq, 120 + sd)) * std::min(1.0f, S.h / 0.9f);
            const Vector3 foot = S.p[sd ? 6 : 0], midp = S.p[sd ? 5 : 1];
            const Vector3 face = Vector3Normalize(Vector3Subtract(midp, foot));          // up the face
            const Vector3 out = Vector3Normalize(Vector3CrossProduct(sd ? Vector3Negate(S.along) : S.along, face));  // out of it
            const Vector3 ax = Vector3Normalize(Vector3Add(S.along, Vector3Scale(out, 0.15f * (H(hq, 130 + sd) - 0.5f))));
            const float hz = 0.17f;
            const float protrude = 0.01f + 0.04f * H(hq, 140 + sd);
            Vector3 c = Vector3Add(Vector3Add(foot, Vector3Scale(face, 0.12f + hy * 0.75f)), Vector3Scale(out, protrude - hz + 0.02f));
            c = Vector3Add(c, Vector3Scale(S.along, off));
            put('f', c, ax, face, out, {len / 2, hy, hz}, uint32_t(seed * 31 + hq * 2 + sd), stoneColour(hq, 150 + sd * 7, 0.8f), granite, false);
            // Granite: the course above, big stones too, set in the face
            // here and there (the core's photo is the smaller ones between).
            if (granite && H(hq, 160 + sd) < 0.5f && S.h > 0.8f) {
              const float up = (0.42f + 0.22f * H(hq, 170 + sd)) * S.h;
              const float fy = 0.12f + 0.07f * H(hq, 180 + sd), fl = 0.35f + 0.35f * H(hq, 190 + sd);
              const float k = up / std::max(S.h, 0.1f);
              const Vector3 top = S.p[sd ? 4 : 2];
              Vector3 at = k < 0.42f ? Vector3Lerp(foot, midp, k / 0.42f) : Vector3Lerp(midp, top, (k - 0.42f) / 0.58f);
              const float s2 = s + len * (0.3f + 0.4f * H(hq, 200 + sd));
              const Section& S2 = sec(std::clamp(int(s2 / kStep + 0.5f), a, b));
              {
                // (Moved along the wall, it keeps its height over the ground:
                // down a steep gully side the ground falls away under it.)
                const Vector3 moved = Vector3Add(at, Vector3Scale(S2.along, s2 - s + off));
                at = {moved.x, at.y + t.surfaceAt(moved.x, moved.z) - t.surfaceAt(at.x, at.z), moved.z};
              }
              Vector3 c2 = Vector3Add(at, Vector3Scale(out, 0.005f + 0.025f * H(hq, 210 + sd) - 0.14f));
              put('f', c2, ax, face, out, {fl / 2, fy, 0.14f}, uint32_t(seed * 37 + hq * 2 + sd), stoneColour(hq, 220 + sd * 7, 0.4f), true, false);
              }
          }
          s += len * (0.92f + 0.12f * H(hq, 230 + sd)) + (H(hq, 240 + sd) < 0.12f ? 0.2f : 0.0f);
        }
      }
      // The top: granite's rounded stones in a lumpy line; or copes on
      // edge, leaning together in runs, as a waller sets them.
      {
        float s = float(a) * kStep + 0.2f * H(a, 300);
        while (s < float(b) * kStep) {
          const int q = std::clamp(int(s / kStep + 0.5f), a, b);
          const float off = s - float(q) * kStep;
          const int hq = q * 16 + std::clamp(int((off + kStep) / kStep * 8), 0, 15);
          const Section& S = sec(q);
          const float wide = std::max(0.2f, Vector3Distance(S.p[2], S.p[4]) / 2);
          if (granite) {
            // (Across the top: as deep as the top is wide or a little over;
            // the instanced models' own proportions then set the length.)
            const uint32_t key = uint32_t(seed * 41 + hq);
            const float halfZ = wide * (0.95f + 0.3f * H(hq, 380)) + 0.04f;
            float len = 0.4f + 0.38f * H(hq, 310);
            if (inst) len = 2 * halfZ / kTop[key % 3u].z * kTop[key % 3u].x;
            if (S.f > 0.72f && H(hq, 320) > 0.05f) {
              const float hy = inst ? halfZ / kTop[key % 3u].z * kTop[key % 3u].y : 0.13f + 0.08f * H(hq, 330);
              const Vector3 up = Vector3Normalize({0.35f * (H(hq, 340) - 0.5f), 1, 0.35f * (H(hq, 350) - 0.5f)});
              const Vector3 ax = Vector3Normalize(Vector3Add(S.along, Vector3Scale(S.side, 0.3f * (H(hq, 360) - 0.5f))));
              const Vector3 az = Vector3Normalize(Vector3CrossProduct(ax, up)), ay = Vector3CrossProduct(az, ax);
              Vector3 c = Vector3Add(Vector3Add(S.p[3], Vector3Scale(S.along, off)), Vector3Scale(ay, hy * 0.55f));
              c = Vector3Add(c, Vector3Scale(S.side, 0.06f * (H(hq, 370) - 0.5f)));
              put('t', c, ax, ay, az, {len / 2, hy, halfZ}, key, stoneColour(hq, 390, 1.2f), true, true);
            }
            s += len * (0.58f + 0.14f * H(hq, 400));
          } else {
            const float thick = 0.1f + 0.08f * H(hq, 410);
            if (S.f > 0.72f && H(hq, 420) > 0.04f) {
              const float tilt = 0.22f * noise(s, 1 / 5.0f, 31.5f) + 0.08f * (H(hq, 430) - 0.5f);
              const float hy = 0.11f + 0.06f * H(hq, 440);
              const Vector3 up = Vector3Normalize(Vector3Add({0, 1, 0}, Vector3Scale(S.along, tilt)));
              const Vector3 ax = Vector3Normalize(Vector3CrossProduct(up, S.side));
              const Vector3 ay = up, az = Vector3CrossProduct(ax, ay);
              Vector3 c = Vector3Add(Vector3Add(S.p[3], Vector3Scale(S.along, off)), Vector3Scale(ay, hy * 0.8f));
              put('c', c, ax, ay, az, {thick / 2, hy, wide + 0.03f + 0.03f * H(hq, 450)}, uint32_t(seed * 43 + hq), stoneColour(hq, 460, 1.2f), false, true);
              }
            s += thick + 0.012f;
          }
        }
      }
      // Through-stones (coursed): long ones right through, their ends out
      // of both faces, every metre or so halfway up.
      if (!granite)
        for (float s = float(a) * kStep + 0.5f; s < float(b) * kStep; s += 0.9f + 0.5f * H(int(s * 10), 500)) {
          const int q = std::clamp(int(s / kStep + 0.5f), a, b);
          const Section& S = sec(q);
          if (S.f < 0.8f || S.h < 0.7f) continue;
          const float wide = Vector3Distance(S.p[1], S.p[5]) / 2 + 0.1f;
          Vector3 c{(S.p[1].x + S.p[5].x) / 2, S.p[1].y, (S.p[1].z + S.p[5].z) / 2};
          put('c', c, S.along, {0, 1, 0}, S.side, {0.16f + 0.06f * H(q, 510), 0.045f, wide}, uint32_t(seed * 47 + q), stoneColour(q, 520, 0.6f), false, true);
        }
      // The tumbled stones: spilt either side where it has slumped (as
      // much as it has lost), on its hump, and the odd one at the foot of
      // a sound stretch.
      for (int q = a; q < (b == j ? b + 1 : b); q++) {  // (a join's station once: the next chunk's)
        const Section& S = sec(q);
        const float lost = 1 - S.f;
        for (int sd = 0; sd < 2; sd++) {
          const int count = int(lost * 2.4f + H(q, 600 + sd) + (granite ? 0.05f : 0.03f));
          for (int e = 0; e < count; e++) {
            const int key = q * 8 + sd * 4 + e;
            const float side = sd ? -1.0f : 1.0f;
            const float out = Vector3Distance(S.p[0], S.p[6]) / 2 + 0.05f + 1.3f * H(key, 610) * H(key, 611) * (0.4f + lost);
            const float along = (H(key, 620) - 0.5f) * kStep;
            const float x = S.c.x + S.side.x * side * out + S.along.x * along, z = S.c.z + S.side.z * side * out + S.along.z * along;
            const float sz = (granite ? 0.13f : 0.1f) + 0.12f * H(key, 630);
            if (cut(x, z) != WallCut::None) continue;  // (not out onto the trail through a gateway, nor in the water)
            const float y = t.surfaceAt(x, z);
            const Vector3 nrm = t.normalAt(x, z);
            const float yaw = H(key, 640) * 6.2831853f;
            const Vector3 ax0{std::cos(yaw), 0, std::sin(yaw)};
            const Vector3 az = Vector3Normalize(Vector3CrossProduct(ax0, nrm)), ax = Vector3CrossProduct(nrm, az);
            const Vector3 hs{sz * (1 + 0.5f * H(key, 650)), sz * (0.45f + 0.3f * H(key, 660)), sz * (0.7f + 0.4f * H(key, 670))};
            put('r', {x, y + hs.y * 0.25f, z}, ax, nrm, az, hs, uint32_t(seed * 53 + key), stoneColour(key, 680, 1.4f), granite, true);
          }
        }
        // On a tumbled hump: stones lying along its top.
        if (S.f < 0.72f && (q & 1) == 0) {
          const int key = q * 8 + 7;
          const float sz = 0.15f + 0.12f * H(key, 700);
          const Vector3 ax = Vector3Normalize(Vector3Add(S.along, Vector3Scale(S.side, H(key, 710) - 0.5f)));
          const Vector3 up{0, 1, 0};
          const Vector3 az = Vector3CrossProduct(ax, up);
          Vector3 c = Vector3Add(S.p[3], Vector3Scale(S.side, 0.25f * (H(key, 720) - 0.5f)));
          // (Where a slumped stretch crosses a steep gully side, the hump's
          // top line can stand off the land beside it: no higher than a
          // hump stands.)
          c.y = std::min(c.y, t.surfaceAt(c.x, c.z) + 0.9f);
          put('r', c, ax, up, az, {sz, sz * 0.55f, sz * 0.8f}, uint32_t(seed * 59 + key), stoneColour(key, 730, 1.4f), granite, true);
        }
      }
      // A gateway's posts: a granite post each side, a man's height, set
      // deep (Dartmoor's are single stones, often an old one reused).
      auto post = [&](const Section& S, float dir) {
        const Vector3 ax = S.along, ay{0.03f * (H(int(S.c.x), 800) - 0.5f), 1, 0.03f * (H(int(S.c.z), 801) - 0.5f)};
        const Vector3 up = Vector3Normalize(ay), az = Vector3CrossProduct(ax, up);
        const float hy = 0.85f + 0.15f * H(int(S.c.x), 802);
        // (Standing just past the wall's end, the head built against it:
        // set inside it, only its top showed over the wall.)
        Vector3 c = Vector3Add({S.c.x, S.g + hy - 0.35f, S.c.z}, Vector3Scale(S.along, dir * 0.19f));
        put('p', c, ax, up, az, {0.17f, hy, 0.2f}, uint32_t(seed * 61 + int(S.c.x * 10)), mul(stoneColour(int(S.c.z), 810, 0.5f), 1.05f), false, true);
      };
      // A wall's end, its head: big stones laid across it course on course,
      // as a waller finishes one (the photo stretched over a flat end read
      // as a cut through a slab).
      auto head = [&](const Section& S, float dir) {
        if (!granite) return;
        const Vector3 out = Vector3Scale(S.along, dir);
        const int courses = 4;
        const uint32_t k0 = uint32_t(int(S.c.x * 7) * 31 + int(S.c.z * 7));
        float y = 0.02f;
        for (int e = 0; e < courses; e++) {
          // (The stone model's own proportions set its height from its
          // length across: the courses are as deep as their stones.)
          const float f = std::clamp((y + 0.15f) / std::max(S.h, 0.1f), 0.0f, 1.0f);  // up the wall: narrower
          const float wide = ((1 - f) * (bw + 0.5f * (1 - S.f)) + f * (tw + 0.25f * (1 - S.f))) * (0.9f + 0.15f * H(int(k0) + e, 940));
          const uint32_t key = k0 * 5u + uint32_t(e);
          const float hy = wide * kFace[key % 3u].y;
          const Vector3 ax = Vector3Normalize(Vector3Add(S.side, Vector3Scale(S.along, 0.12f * (H(int(k0) + e, 910) - 0.5f))));
          const Vector3 up{0, 1, 0};
          const Vector3 az = Vector3Normalize(Vector3CrossProduct(ax, up));
          const Vector3 faceOut = Vector3DotProduct(az, out) < 0 ? Vector3Negate(az) : az;
          const float hz = wide * kFace[key % 3u].z;
          const Vector3 c = Vector3Add(Vector3Add({S.c.x, S.g + y + hy, S.c.z}, Vector3Scale(S.side, 0.08f * (H(int(k0) + e, 920) - 0.5f))),
                                       Vector3Scale(faceOut, 0.03f + 0.03f * H(int(k0) + e, 930) - hz));
          put('f', c, ax, up, faceOut, {wide, hy, hz}, key, stoneColour(int(k0) + e, 950, 0.7f), true, false);
          y += 2 * hy * 0.85f;
          if (y > S.h - 0.15f) break;
        }
      };
      if (a == i) head(sec(a), -1);
      if (b == j) head(sec(b), 1);
      if (a == i && before == WallCut::Gate) post(sec(a), -1);
      if (b == j && after == WallCut::Gate) post(sec(b), 1);
    }
    i = j + 1;
  }
  if (stats) stats->stones += stones;
}

namespace {

// Lines kept only where allowed: split where they aren't, short bits dropped.
void clipInto(std::vector<std::vector<Vector3>>& out, const std::vector<Vector3>& line, const std::function<bool(float, float)>& allowed,
              float minLen) {
  std::vector<Vector3> cur;
  float curLen = 0;
  auto flush = [&]() {
    if (cur.size() >= 2 && curLen >= minLen) out.push_back(cur);
    cur.clear(), curLen = 0;
  };
  for (size_t i = 0; i + 1 < line.size(); i++) {
    const Vector3 a = line[i], b = line[i + 1];
    const float len = std::hypot(b.x - a.x, b.z - a.z);
    const int n = std::max(1, int(len / 2));
    for (int k = (i == 0 ? 0 : 1); k <= n; k++) {
      Vector3 p = Vector3Lerp(a, b, float(k) / float(n));
      if (allowed(p.x, p.z)) {
        if (!cur.empty()) curLen += std::hypot(p.x - cur.back().x, p.z - cur.back().z);
        cur.push_back(p);
      } else {
        flush();
      }
    }
  }
  flush();
}

}  // namespace

std::vector<std::vector<Vector3>> fieldWalls(const Terrain& t, const Road& road, uint32_t seed,
                                             const std::function<bool(float, float)>& allowed, float* intakeOut) {
  std::vector<std::vector<Vector3>> out;
  // The intake: about where the trail runs, so it passes in and out of the
  // fields; never down at the water.
  std::vector<float> hs;
  for (size_t i = 0; i < road.pts.size(); i += 10) hs.push_back(road.pts[i].pos.y);
  if (hs.empty()) return out;
  std::sort(hs.begin(), hs.end());
  const float intake = std::max(hs[size_t(float(hs.size() - 1) * (0.5f + 0.15f * hash01(1, 2, seed)))] + 4, t.waterY + 10);
  if (intakeOut) *intakeOut = intake;
  auto below = [&](float x, float z) { return allowed(x, z) && t.surfaceAt(x, z) < intake; };

  // The fields: a grid turned to suit the land, its corners pushed about,
  // each side a run of wall with a bend or two.
  const float ang = hash01(3, 4, seed) * 3.14159f;
  const Vector3 ux{std::cos(ang), 0, std::sin(ang)}, uz{-ux.z, 0, ux.x};
  const float sa = 120 + 70 * hash01(5, 6, seed), sb = 90 + 60 * hash01(7, 8, seed);
  const Vector3 o{(t.minX + t.maxX) / 2, 0, (t.minZ + t.maxZ) / 2};
  const float reach = 0.75f * std::hypot(t.maxX - t.minX, t.maxZ - t.minZ);
  const int ni = int(reach / sa) + 1, nj = int(reach / sb) + 1;
  auto corner = [&](int i, int j) {
    const float x = float(i) * sa + 0.22f * sa * (hash01(i, j, seed + 11) - 0.5f) * 2;
    const float z = float(j) * sb + 0.22f * sb * (hash01(i, j, seed + 12) - 0.5f) * 2;
    return Vector3Add(o, Vector3Add(Vector3Scale(ux, x), Vector3Scale(uz, z)));
  };
  auto side = [&](Vector3 a, Vector3 b, int key) {
    std::vector<Vector3> l{a};
    const Vector3 d{b.x - a.x, 0, b.z - a.z};
    const Vector3 nrm = Vector3Normalize({-d.z, 0, d.x});
    const int bends = 1 + int(hash01(key, 1, seed + 13) * 2.5f);
    for (int k = 1; k <= bends; k++) {
      const float f = float(k) / float(bends + 1) + 0.12f * (hash01(key, k, seed + 14) - 0.5f);
      l.push_back(Vector3Add(Vector3Lerp(a, b, f), Vector3Scale(nrm, 5.0f * (hash01(key, k, seed + 15) - 0.5f))));
    }
    l.push_back(b);
    return l;
  };
  for (int i = -ni; i <= ni; i++)
    for (int j = -nj; j <= nj; j++) {
      const Vector3 c = corner(i, j);
      if (c.x < t.minX - sa || c.x > t.maxX + sa || c.z < t.minZ - sa || c.z > t.maxZ + sa) continue;
      // (A field thrown into the next long ago: its wall gone. Not too many, or the land reads as open moor.)
      if (hash01(i, j, seed + 16) > 0.2f) clipInto(out, side(c, corner(i + 1, j), i * 7919 + j * 2), below, 14);
      if (hash01(i, j, seed + 17) > 0.2f) clipInto(out, side(c, corner(i, j + 1), i * 7919 + j * 2 + 1), below, 14);
    }

  // The intake wall: along the hillside at the intake's height (a contour
  // traced on a 12 m grid), the fields' walls running up to it.
  const float cs = 12;
  const int gx = int((t.maxX - t.minX) / cs), gz = int((t.maxZ - t.minZ) / cs);
  std::vector<float> v(size_t((gx + 1) * (gz + 1)));
  for (int i = 0; i <= gx; i++)
    for (int j = 0; j <= gz; j++) v[size_t(i * (gz + 1) + j)] = t.surfaceAt(t.minX + float(i) * cs, t.minZ + float(j) * cs) - intake;
  // Traced on the hillside's broad lie, 60 m across: the wall crosses a
  // gully rather than following the contour up into each one and out
  // again. (On the worn land (erosion.h) the contour itself broke into
  // short wiggles and loops, and the wall was all but gone.)
  for (int pass = 0; pass < 2; pass++) {
    std::vector<float> src = v;
    for (int i = 0; i <= gx; i++)
      for (int j = 0; j <= gz; j++) {
        float sum = 0;
        int n = 0;
        for (int o = -2; o <= 2; o++) {
          const int ii = pass == 0 ? i + o : i, jj = pass == 0 ? j : j + o;
          if (ii < 0 || ii > gx || jj < 0 || jj > gz) continue;
          sum += src[size_t(ii * (gz + 1) + jj)], n++;
        }
        v[size_t(i * (gz + 1) + j)] = sum / float(n);
      }
  }
  auto V = [&](int i, int j) { return v[size_t(i * (gz + 1) + j)]; };
  auto P = [&](int i, int j) { return Vector3{t.minX + float(i) * cs, 0, t.minZ + float(j) * cs}; };
  // Segments, keyed by the grid edge each end lies on, then chained.
  std::vector<std::pair<int64_t, int64_t>> segs;
  std::map<int64_t, Vector3> pointOf;
  auto edgeKey = [&](int i, int j, int dir) { return (int64_t(i) * 4096 + j) * 2 + dir; };
  auto crossing = [&](int i, int j, int dir) {  // on the edge from (i, j) along x (dir 0) or z (1)
    const int i2 = i + (dir == 0), j2 = j + (dir == 1);
    const float a = V(i, j), b = V(i2, j2);
    const float f = a / (a - b);
    const int64_t k = edgeKey(i, j, dir);
    pointOf[k] = Vector3Lerp(P(i, j), P(i2, j2), f);
    return k;
  };
  for (int i = 0; i < gx; i++)
    for (int j = 0; j < gz; j++) {
      std::vector<int64_t> ks;
      if ((V(i, j) < 0) != (V(i + 1, j) < 0)) ks.push_back(crossing(i, j, 0));
      if ((V(i + 1, j) < 0) != (V(i + 1, j + 1) < 0)) ks.push_back(crossing(i + 1, j, 1));
      if ((V(i, j + 1) < 0) != (V(i + 1, j + 1) < 0)) ks.push_back(crossing(i, j + 1, 0));
      if ((V(i, j) < 0) != (V(i, j + 1) < 0)) ks.push_back(crossing(i, j, 1));
      if (ks.size() == 2) segs.push_back({ks[0], ks[1]});
      else if (ks.size() == 4) segs.push_back({ks[0], ks[1]}), segs.push_back({ks[2], ks[3]});
    }
  std::multimap<int64_t, size_t> ends;
  for (size_t s = 0; s < segs.size(); s++) ends.insert({segs[s].first, s}), ends.insert({segs[s].second, s});
  std::vector<bool> used(segs.size(), false);
  for (size_t s0 = 0; s0 < segs.size(); s0++) {
    if (used[s0]) continue;
    used[s0] = true;
    std::vector<int64_t> chain{segs[s0].first, segs[s0].second};
    for (int dirn = 0; dirn < 2; dirn++) {
      for (;;) {
        const int64_t tip = chain.back();
        size_t next = segs.size();
        auto range = ends.equal_range(tip);
        for (auto it = range.first; it != range.second; ++it)
          if (!used[it->second]) next = it->second;
        if (next == segs.size()) break;
        used[next] = true;
        chain.push_back(segs[next].first == tip ? segs[next].second : segs[next].first);
      }
      std::reverse(chain.begin(), chain.end());
    }
    std::vector<Vector3> line;
    for (int64_t k : chain) line.push_back(pointOf[k]);
    // (Not round a hummock: an intake wall runs along a hillside.)
    float len = 0;
    for (size_t q = 1; q < line.size(); q++) len += std::hypot(line[q].x - line[q - 1].x, line[q].z - line[q - 1].z);
    if (len < 250 || (chain.front() == chain.back() && len < 900)) continue;
    clipInto(out, line, allowed, 20);
  }
  return out;
}

std::vector<std::vector<Vector3>> woodWalls(const Terrain& t, const Road& road, uint32_t seed,
                                            const std::function<bool(float, float)>& allowed) {
  (void)t;
  std::vector<std::vector<Vector3>> out;
  // A few long lines, each crossing the trail somewhere (so the rider
  // meets them), in a straight-ish run with bends, as old field walls go.
  const int count = 4 + int(hash01(1, 1, seed) * 3);
  for (int k = 0; k < count; k++) {
    const float s = road.first() + (road.last() - road.first()) * (float(k) + 0.25f + 0.5f * hash01(k, 2, seed)) / float(count);
    const RoadPoint rp = road.at(s);
    // (Across the trail, at an angle; sometimes nearly along it a while, as
    // a path often follows the old wall.)
    const float ang = (hash01(k, 3, seed) - 0.5f) * (hash01(k, 4, seed) < 0.3f ? 2.6f : 1.4f);
    Vector3 d = Vector3Normalize(Vector3Add(Vector3Scale(rp.right, std::cos(ang)), Vector3Scale(rp.forward, std::sin(ang))));
    const float half = 120 + 160 * hash01(k, 5, seed);
    std::vector<Vector3> line;
    Vector3 p = Vector3Subtract(rp.pos, Vector3Scale(d, half));
    float heading = std::atan2(d.z, d.x);
    for (float run = 0; run <= 2 * half; run += 30) {
      line.push_back({p.x, 0, p.z});
      heading += 0.25f * (hash01(k, int(run), seed + 7) - 0.5f);
      p = Vector3Add(p, {30 * std::cos(heading), 0, 30 * std::sin(heading)});
    }
    clipInto(out, line, allowed, 15);
  }
  return out;
}
