// 2D drawing over the finished frame: the HUD and the menus. The calls are
// named and shaped like raylib's (DrawRectangleRounded, DrawTextEx, ...)
// so cycle-trainer's HUD and menu code carries over almost as it is, but
// they only append triangles to a list; the renderer draws that list each
// frame. No graphics API here, so it builds and is tested on Linux.
//
// Fonts are baked with stb_truetype into one shared atlas (single channel,
// coverage), which also holds a white texel for the solid shapes. Beside it
// there can be one sheet of pictures, in colour (LoadPictures).
#pragma once
#include <cstdint>
#include <string>
#include <vector>

#include "rl.h"

// <windows.h> has a DrawTextEx of its own (a macro), for whoever includes
// both: the Windows hosts include it first. It also has a Rectangle()
// function, which hides the struct: headers say `struct Rectangle`.
#ifdef DrawTextEx
#undef DrawTextEx
#endif

#ifndef PI
#define PI 3.14159265358979323846f
#endif

// One vertex of the 2D list: screen pixels (y down), atlas uv, colour. A u of
// kPictureU or more is in the pictures' sheet instead, kPictureU to the right.
constexpr float kPictureU = 2;
struct Vertex2D {
  float x, y, u, v;
  uint8_t r, g, b, a;
};

struct GlyphInfo {
  int value = 0;                     // the codepoint
  float x0 = 0, y0 = 0, x1 = 0, y1 = 0;  // where it sits from the pen, at baseSize, y down from the line's top
  float u0 = 0, v0 = 0, u1 = 0, v1 = 0;  // in the atlas
  float advance = 0;
};

struct Font {
  int baseSize = 0;
  std::vector<GlyphInfo> glyphs;
  struct {
    unsigned id = 0;  // non-zero once loaded (as raylib's texture.id)
  } texture;
};

constexpr Color BLACK{0, 0, 0, 255};
constexpr Color BLANK{0, 0, 0, 0};

// The frame's 2D list and its screen.
namespace ui2d {
// Clears the list. safe: the share of the screen the 2D is kept inside, in
// the middle (a TV that overscans hides the edges: 0.9 keeps clear of
// them); everything drawn is shrunk into it, so code lays out for the
// whole screen as before.
void begin(int screenW, int screenH, float frameSeconds, float safe = 1);
const std::vector<Vertex2D>& vertices();                   // triangles
// The atlas: w x h bytes of coverage. version goes up when it changes.
const std::vector<uint8_t>& atlas(int* w, int* h, int* version);
// The pictures' sheet: w x h RGBA texels, empty until one is loaded.
const std::vector<uint8_t>& pictures(int* w, int* h, int* version);
}  // namespace ui2d

int GetScreenWidth();
int GetScreenHeight();
float GetFrameTime();

Color ColorAlpha(Color c, float alpha);
Color Fade(Color c, float alpha);

void DrawRectangle(int x, int y, int w, int h, Color c);
void DrawRectangleRec(struct Rectangle r, Color c);
void DrawRectangleGradientV(int x, int y, int w, int h, Color top, Color bottom);
void DrawRectangleRounded(struct Rectangle r, float roundness, int segments, Color c);
void DrawRectangleRoundedLinesEx(struct Rectangle r, float roundness, int segments, float thick, Color c);
void DrawTriangle(Vector2 a, Vector2 b, Vector2 c, Color col);  // either winding
void DrawTriangleLines(Vector2 a, Vector2 b, Vector2 c, Color col);
void DrawLineEx(Vector2 a, Vector2 b, float thick, Color c);
// A four-cornered shape, a to d in order round it, each corner its own colour
// (blended across).
void DrawQuadGradient(Vector2 a, Vector2 b, Vector2 c, Vector2 d, Color ca, Color cb, Color cc, Color cd);
void DrawCircleV(Vector2 c, float r, Color col);
void DrawCircle(int x, int y, float r, Color col);
void DrawCircleLinesV(Vector2 c, float r, Color col);
void DrawRing(Vector2 c, float inner, float outer, float startDeg, float endDeg, int segments, Color col);

// The sheet of pictures (a JPEG), once; false if it can't be read.
bool LoadPictures(const char* path);
// A part of the sheet (0..1 across and down it) filling r; tint as text's.
void DrawPicture(struct Rectangle part, struct Rectangle r, Color tint);

// codepoints: the characters to bake (null: printable ASCII).
Font LoadFontEx(const char* path, int size, const int* codepoints, int count);
void UnloadFont(Font& f);
inline void SetTextureFilter(const decltype(Font::texture)&, int) {}
constexpr int TEXTURE_FILTER_BILINEAR = 1;
// UTF-8 text from pos (its top left); spacing: extra pixels between characters.
void DrawTextEx(const Font& f, const char* text, Vector2 pos, float size, float spacing, Color tint);
Vector2 MeasureTextEx(const Font& f, const char* text, float size, float spacing);
