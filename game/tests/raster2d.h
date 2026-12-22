// The 2D list (draw2d.h) drawn on the CPU over a sky-coloured gradient and
// written to a PNG, for tests to leave a picture a person can look at.
// Nearest texel, straight alpha: close enough to what the GPU draws.
#pragma once
#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

#include "draw2d.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

// Triangles over an image, blended as the renderer does (premultiplied by
// the atlas's coverage, nearest texel: good enough to look at).
inline void raster(std::vector<uint8_t>& img, int w, int h) {
  int aw, ah, ver;
  const auto& atlas = ui2d::atlas(&aw, &ah, &ver);
  int pw, phh, pver;
  const auto& pics = ui2d::pictures(&pw, &phh, &pver);
  const auto& v = ui2d::vertices();
  for (size_t t = 0; t + 2 < v.size(); t += 3) {
    const Vertex2D &a = v[t], &b = v[t + 1], &c = v[t + 2];
    float area = (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
    if (std::fabs(area) < 1e-6f) continue;
    int x0 = std::max(0, int(std::floor(std::min({a.x, b.x, c.x})))), x1 = std::min(w - 1, int(std::ceil(std::max({a.x, b.x, c.x}))));
    int y0 = std::max(0, int(std::floor(std::min({a.y, b.y, c.y})))), y1 = std::min(h - 1, int(std::ceil(std::max({a.y, b.y, c.y}))));
    for (int y = y0; y <= y1; y++)
      for (int x = x0; x <= x1; x++) {
        float px = float(x) + 0.5f, py = float(y) + 0.5f;
        float wa = ((b.x - px) * (c.y - py) - (b.y - py) * (c.x - px)) / area;
        float wb = ((c.x - px) * (a.y - py) - (c.y - py) * (a.x - px)) / area;
        float wc = 1 - wa - wb;
        if (wa < 0 || wb < 0 || wc < 0) continue;
        float u = wa * a.u + wb * b.u + wc * c.u, vv = wa * a.v + wb * b.v + wc * c.v;
        const uint8_t* pic = nullptr;
        if (u >= kPictureU && !pics.empty())
          pic = &pics[(size_t(std::clamp(int(vv * float(phh)), 0, phh - 1)) * size_t(pw) + size_t(std::clamp(int((u - kPictureU) * float(pw)), 0, pw - 1))) * 4];
        int tx = std::clamp(int(u * float(aw)), 0, aw - 1), ty = std::clamp(int(vv * float(ah)), 0, ah - 1);
        float cov = pic ? 1.0f : atlas[size_t(ty) * size_t(aw) + size_t(tx)] / 255.0f;
        // Each corner's colour, blended across (as the GPU does).
        float al = (wa * a.a + wb * b.a + wc * c.a) / 255.0f * cov;
        uint8_t* p = &img[(size_t(y) * size_t(w) + size_t(x)) * 3];
        float col[3] = {wa * a.r + wb * b.r + wc * c.r, wa * a.g + wb * b.g + wc * c.g, wa * a.b + wb * b.b + wc * c.b};
        for (int i = 0; pic && i < 3; i++) col[i] *= pic[i] / 255.0f;
        for (int i = 0; i < 3; i++) p[i] = uint8_t(std::clamp(p[i] * (1 - al) + col[i] * al + 0.5f, 0.0f, 255.0f));
      }
  }
}


inline bool writeUi(const std::string& path, int w, int h) {
  std::vector<uint8_t> img(size_t(w) * size_t(h) * 3);
  for (int y = 0; y < h; y++)
    for (int x = 0; x < w; x++) {
      uint8_t* p = &img[(size_t(y) * size_t(w) + size_t(x)) * 3];
      p[0] = uint8_t(120 + y * 80 / h), p[1] = uint8_t(150 + y * 60 / h), p[2] = uint8_t(200 - y * 60 / h);
    }
  raster(img, w, h);
  return stbi_write_png(path.c_str(), w, h, 3, img.data(), w * 3) != 0;
}
