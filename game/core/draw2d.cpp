#include "draw2d.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <map>
#include <memory>

#define STB_TRUETYPE_IMPLEMENTATION
#include "stb_truetype.h"
#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_JPEG
#define STBI_NO_STDIO
#include "stb_image.h"

namespace {

struct State {
  int w = 1920, h = 1080;
  float dt = 1.0f / 60;
  float safe = 1, ox = 0, oy = 0;
  std::vector<Vertex2D> verts;
  // The atlas: rows of glyphs packed left to right (a simple shelf packer).
  int aw = 2048, ah = 1024, version = 1;
  std::vector<uint8_t> atlas = std::vector<uint8_t>(size_t(2048) * 1024, 0);
  int penX = 4, penY = 4, shelf = 0;
  unsigned nextFont = 1;
  std::vector<uint8_t> pics;  // the pictures' sheet, RGBA
  int pw = 0, ph = 0, picVersion = 0;
  State() {
    // The white texel the shapes use (a 2x2 block, sampled in its middle).
    for (int y = 0; y < 2; y++)
      for (int x = 0; x < 2; x++) atlas[size_t(y) * size_t(aw) + size_t(x)] = 255;
  }
};
State& S() {
  static State s;
  return s;
}
constexpr float kWhiteU = 1.0f / 2048, kWhiteV = 1.0f / 1024;

void vert(float x, float y, float u, float v, Color c) {
  State& s = S();
  s.verts.push_back({s.ox + x * s.safe, s.oy + y * s.safe, u, v, c.r, c.g, c.b, c.a});
}
void tri(Vector2 a, Vector2 b, Vector2 c, Color col) {
  vert(a.x, a.y, kWhiteU, kWhiteV, col);
  vert(b.x, b.y, kWhiteU, kWhiteV, col);
  vert(c.x, c.y, kWhiteU, kWhiteV, col);
}
void quad(float x0, float y0, float x1, float y1, Color top, Color bottom) {
  vert(x0, y0, kWhiteU, kWhiteV, top);
  vert(x1, y0, kWhiteU, kWhiteV, top);
  vert(x1, y1, kWhiteU, kWhiteV, bottom);
  vert(x0, y0, kWhiteU, kWhiteV, top);
  vert(x1, y1, kWhiteU, kWhiteV, bottom);
  vert(x0, y1, kWhiteU, kWhiteV, bottom);
}

// The outline of a rounded rectangle, clockwise from the top left corner's start.
std::vector<Vector2> roundedOutline(Rectangle r, float roundness, int segments, float inset = 0) {
  r.x += inset, r.y += inset, r.width -= 2 * inset, r.height -= 2 * inset;
  float rad = std::max(0.0f, std::min(r.width, r.height) * std::clamp(roundness, 0.0f, 1.0f) / 2);
  segments = std::max(segments, 2);
  std::vector<Vector2> pts;
  const Vector2 centres[4] = {{r.x + rad, r.y + rad},
                              {r.x + r.width - rad, r.y + rad},
                              {r.x + r.width - rad, r.y + r.height - rad},
                              {r.x + rad, r.y + r.height - rad}};
  for (int c = 0; c < 4; c++) {
    float a0 = PI + c * PI / 2;
    for (int i = 0; i <= segments; i++) {
      float a = a0 + PI / 2 * float(i) / float(segments);
      pts.push_back({centres[c].x + std::cos(a) * rad, centres[c].y + std::sin(a) * rad});
    }
  }
  return pts;
}

// UTF-8 to codepoints; bad bytes come out as '?'.
int nextCodepoint(const char*& p) {
  unsigned char c = (unsigned char)*p++;
  if (c < 0x80) return c;
  int n = c >= 0xF0 ? 3 : c >= 0xE0 ? 2 : c >= 0xC0 ? 1 : -1;
  if (n < 0) return '?';
  int cp = c & (0x3F >> n);
  for (int i = 0; i < n; i++) {
    unsigned char d = (unsigned char)*p;
    if ((d & 0xC0) != 0x80) return '?';
    cp = (cp << 6) | (d & 0x3F);
    p++;
  }
  return cp;
}

const GlyphInfo* glyph(const Font& f, int cp) {
  for (auto& g : f.glyphs)
    if (g.value == cp) return &g;
  for (auto& g : f.glyphs)
    if (g.value == '?') return &g;
  return nullptr;
}

}  // namespace

namespace ui2d {
void begin(int w, int h, float dt, float safe) {
  State& s = S();
  s.w = w, s.h = h, s.dt = dt;
  s.safe = std::clamp(safe, 0.5f, 1.0f);
  s.ox = float(w) * (1 - s.safe) / 2, s.oy = float(h) * (1 - s.safe) / 2;
  S().verts.clear();
}
const std::vector<Vertex2D>& vertices() { return S().verts; }
const std::vector<uint8_t>& atlas(int* w, int* h, int* version) {
  *w = S().aw, *h = S().ah, *version = S().version;
  return S().atlas;
}
const std::vector<uint8_t>& pictures(int* w, int* h, int* version) {
  *w = S().pw, *h = S().ph, *version = S().picVersion;
  return S().pics;
}
}  // namespace ui2d

int GetScreenWidth() { return S().w; }
int GetScreenHeight() { return S().h; }
float GetFrameTime() { return S().dt; }

Color ColorAlpha(Color c, float a) {
  c.a = (unsigned char)std::lround(255 * std::clamp(a, 0.0f, 1.0f));
  return c;
}
Color Fade(Color c, float a) { return ColorAlpha(c, a); }

void DrawRectangle(int x, int y, int w, int h, Color c) { quad(float(x), float(y), float(x + w), float(y + h), c, c); }
void DrawRectangleRec(Rectangle r, Color c) { quad(r.x, r.y, r.x + r.width, r.y + r.height, c, c); }
void DrawRectangleGradientV(int x, int y, int w, int h, Color top, Color bottom) {
  quad(float(x), float(y), float(x + w), float(y + h), top, bottom);
}

void DrawRectangleRounded(Rectangle r, float roundness, int segments, Color c) {
  if (r.width <= 0 || r.height <= 0) return;
  auto pts = roundedOutline(r, roundness, segments);
  Vector2 mid{r.x + r.width / 2, r.y + r.height / 2};
  for (size_t i = 0; i < pts.size(); i++) tri(mid, pts[i], pts[(i + 1) % pts.size()], c);
}

void DrawRectangleRoundedLinesEx(Rectangle r, float roundness, int segments, float thick, Color c) {
  // A band from the rectangle's edge outwards by thick, as raylib draws it.
  Rectangle outer{r.x - thick, r.y - thick, r.width + 2 * thick, r.height + 2 * thick};
  float rad = std::min(r.width, r.height) * std::clamp(roundness, 0.0f, 1.0f) / 2;
  float outerRound = std::min(outer.width, outer.height) > 0 ? 2 * (rad + thick) / std::min(outer.width, outer.height) : 0;
  auto a = roundedOutline(outer, outerRound, segments);
  auto b = roundedOutline(r, roundness, segments);
  for (size_t i = 0; i < a.size(); i++) {
    size_t j = (i + 1) % a.size();
    tri(a[i], a[j], b[j], c);
    tri(a[i], b[j], b[i], c);
  }
}

void DrawTriangle(Vector2 a, Vector2 b, Vector2 c, Color col) { tri(a, b, c, col); }
void DrawTriangleLines(Vector2 a, Vector2 b, Vector2 c, Color col) {
  DrawLineEx(a, b, 1, col);
  DrawLineEx(b, c, 1, col);
  DrawLineEx(c, a, 1, col);
}

void DrawLineEx(Vector2 a, Vector2 b, float thick, Color c) {
  Vector2 d{b.x - a.x, b.y - a.y};
  float len = std::sqrt(d.x * d.x + d.y * d.y);
  if (len <= 0) return;
  Vector2 n{-d.y / len * thick / 2, d.x / len * thick / 2};
  Vector2 p0{a.x + n.x, a.y + n.y}, p1{b.x + n.x, b.y + n.y}, p2{b.x - n.x, b.y - n.y}, p3{a.x - n.x, a.y - n.y};
  tri(p0, p1, p2, c);
  tri(p0, p2, p3, c);
}

void DrawQuadGradient(Vector2 a, Vector2 b, Vector2 c, Vector2 d, Color ca, Color cb, Color cc, Color cd) {
  vert(a.x, a.y, kWhiteU, kWhiteV, ca);
  vert(b.x, b.y, kWhiteU, kWhiteV, cb);
  vert(c.x, c.y, kWhiteU, kWhiteV, cc);
  vert(a.x, a.y, kWhiteU, kWhiteV, ca);
  vert(c.x, c.y, kWhiteU, kWhiteV, cc);
  vert(d.x, d.y, kWhiteU, kWhiteV, cd);
}

void DrawCircleV(Vector2 c, float r, Color col) { DrawRing(c, 0, r, 0, 360, 0, col); }
void DrawCircle(int x, int y, float r, Color col) { DrawCircleV({float(x), float(y)}, r, col); }
void DrawCircleLinesV(Vector2 c, float r, Color col) { DrawRing(c, r - 0.5f, r + 0.5f, 0, 360, 0, col); }

void DrawRing(Vector2 c, float inner, float outer, float startDeg, float endDeg, int segments, Color col) {
  if (outer <= 0) return;
  // Enough sides to look round at this size.
  int n = std::max(segments, std::clamp(int(outer * 0.6f), 16, 96));
  float a0 = startDeg * PI / 180, a1 = endDeg * PI / 180;
  for (int i = 0; i < n; i++) {
    float t0 = a0 + (a1 - a0) * float(i) / float(n), t1 = a0 + (a1 - a0) * float(i + 1) / float(n);
    Vector2 o0{c.x + std::cos(t0) * outer, c.y + std::sin(t0) * outer}, o1{c.x + std::cos(t1) * outer, c.y + std::sin(t1) * outer};
    if (inner <= 0) {
      tri(c, o0, o1, col);
    } else {
      Vector2 i0{c.x + std::cos(t0) * inner, c.y + std::sin(t0) * inner}, i1{c.x + std::cos(t1) * inner, c.y + std::sin(t1) * inner};
      tri(i0, o0, o1, col);
      tri(i0, o1, i1, col);
    }
  }
}

bool LoadPictures(const char* path) {
  State& s = S();
  if (!s.pics.empty()) return true;
  std::ifstream in(path, std::ios::binary);
  const std::vector<unsigned char> file((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  int n = 0;
  unsigned char* px = file.empty() ? nullptr : stbi_load_from_memory(file.data(), int(file.size()), &s.pw, &s.ph, &n, 4);
  if (!px) {
    std::fprintf(stderr, "couldn't load the pictures %s\n", path);
    s.pw = s.ph = 0;
    return false;
  }
  s.pics.assign(px, px + size_t(s.pw) * size_t(s.ph) * 4);
  stbi_image_free(px);
  s.picVersion++;
  return true;
}

void DrawPicture(Rectangle part, Rectangle r, Color tint) {
  if (S().pics.empty()) return;
  const float u0 = kPictureU + part.x, u1 = u0 + part.width, v0 = part.y, v1 = v0 + part.height;
  const float x1 = r.x + r.width, y1 = r.y + r.height;
  vert(r.x, r.y, u0, v0, tint);
  vert(x1, r.y, u1, v0, tint);
  vert(x1, y1, u1, v1, tint);
  vert(r.x, r.y, u0, v0, tint);
  vert(x1, y1, u1, v1, tint);
  vert(r.x, y1, u0, v1, tint);
}

Font LoadFontEx(const char* path, int size, const int* codepoints, int count) {
  Font f;
  std::ifstream in(path, std::ios::binary);
  std::vector<unsigned char> ttf((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  stbtt_fontinfo info;
  if (ttf.empty() || !stbtt_InitFont(&info, ttf.data(), stbtt_GetFontOffsetForIndex(ttf.data(), 0))) {
    std::fprintf(stderr, "couldn't load the font %s\n", path);
    return f;
  }
  std::vector<int> cps;
  if (codepoints) cps.assign(codepoints, codepoints + count);
  else
    for (int c = 32; c < 127; c++) cps.push_back(c);
  State& s = S();
  const float scale = stbtt_ScaleForPixelHeight(&info, float(size));
  int ascent, descent, gap;
  stbtt_GetFontVMetrics(&info, &ascent, &descent, &gap);
  const float top = float(ascent) * scale;
  const int pad = 2;
  f.baseSize = size;
  for (int cp : cps) {
    GlyphInfo g;
    g.value = cp;
    int adv, lsb, x0, y0, x1, y1;
    stbtt_GetCodepointHMetrics(&info, cp, &adv, &lsb);
    stbtt_GetCodepointBitmapBox(&info, cp, scale, scale, &x0, &y0, &x1, &y1);
    g.advance = float(adv) * scale;
    int gw = x1 - x0, gh = y1 - y0;
    if (gw > 0 && gh > 0) {
      if (s.penX + gw + pad > s.aw) s.penX = 4, s.penY += s.shelf + pad, s.shelf = 0;
      if (s.penY + gh + pad > s.ah) {
        std::fprintf(stderr, "the font atlas is full\n");
        break;
      }
      stbtt_MakeCodepointBitmap(&info, &s.atlas[size_t(s.penY) * size_t(s.aw) + size_t(s.penX)], gw, gh, s.aw, scale,
                                scale, cp);
      g.x0 = float(x0), g.x1 = float(x1);
      g.y0 = top + float(y0), g.y1 = top + float(y1);
      g.u0 = float(s.penX) / float(s.aw), g.v0 = float(s.penY) / float(s.ah);
      g.u1 = float(s.penX + gw) / float(s.aw), g.v1 = float(s.penY + gh) / float(s.ah);
      s.penX += gw + pad;
      s.shelf = std::max(s.shelf, gh);
    }
    f.glyphs.push_back(g);
  }
  s.version++;
  f.texture.id = s.nextFont++;
  return f;
}

void UnloadFont(Font& f) {
  f.glyphs.clear();
  f.texture.id = 0;  // its atlas space isn't reused; fonts load once
}

void DrawTextEx(const Font& f, const char* text, Vector2 pos, float size, float spacing, Color tint) {
  if (!f.baseSize || !text) return;
  const float k = size / float(f.baseSize);
  float x = pos.x, y = pos.y;
  for (const char* p = text; *p;) {
    int cp = nextCodepoint(p);
    if (cp == '\n') {
      x = pos.x, y += size * 1.2f;
      continue;
    }
    const GlyphInfo* g = glyph(f, cp);
    if (!g) continue;
    if (g->x1 > g->x0) {
      float x0 = x + g->x0 * k, x1 = x + g->x1 * k, y0 = y + g->y0 * k, y1 = y + g->y1 * k;
      vert(x0, y0, g->u0, g->v0, tint);
      vert(x1, y0, g->u1, g->v0, tint);
      vert(x1, y1, g->u1, g->v1, tint);
      vert(x0, y0, g->u0, g->v0, tint);
      vert(x1, y1, g->u1, g->v1, tint);
      vert(x0, y1, g->u0, g->v1, tint);
    }
    x += g->advance * k + spacing;
  }
}

Vector2 MeasureTextEx(const Font& f, const char* text, float size, float spacing) {
  if (!f.baseSize || !text) return {0, 0};
  const float k = size / float(f.baseSize);
  float w = 0, line = 0, h = size;
  int n = 0;
  for (const char* p = text; *p;) {
    int cp = nextCodepoint(p);
    if (cp == '\n') {
      w = std::max(w, line), line = 0, n = 0, h += size * 1.2f;
      continue;
    }
    const GlyphInfo* g = glyph(f, cp);
    if (!g) continue;
    line += g->advance * k + (n++ ? spacing : 0);
  }
  return {std::max(w, line), h};
}
