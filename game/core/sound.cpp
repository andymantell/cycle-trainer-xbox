#include "sound.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#if defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-value"
#pragma GCC diagnostic ignored "-Wunused-parameter"
#pragma GCC diagnostic ignored "-Wsign-compare"
#pragma GCC diagnostic ignored "-Wimplicit-fallthrough"
#pragma GCC diagnostic ignored "-Wmisleading-indentation"
#elif defined(_MSC_VER)
#pragma warning(push, 0)
#endif
#define STB_VORBIS_NO_PUSHDATA_API
#include "stb_vorbis.c"
#if defined(__GNUC__)
#pragma GCC diagnostic pop
#elif defined(_MSC_VER)
#pragma warning(pop)
#endif
// stb_vorbis leaves these defined for its own use.
#undef L
#undef C
#undef R

namespace sound {

std::shared_ptr<const sfx::Recording> loadRecording(const std::string& path) {
  int channels = 0, rate = 0;
  short* pcm = nullptr;
  const int frames = stb_vorbis_decode_filename(path.c_str(), &channels, &rate, &pcm);
  if (frames <= 0 || !pcm || channels < 1) {
    std::free(pcm);
    return nullptr;
  }
  auto rec = std::make_shared<sfx::Recording>();
  // The files are made at the engine's rate in stereo (tools/sounds);
  // anything else is mixed to stereo and resampled linearly.
  const auto sample = [&](int frame, int ch) { return float(pcm[size_t(frame) * size_t(channels) + size_t(ch < channels ? ch : 0)]); };
  if (rate == sfx::kRate && channels == 2) {
    rec->lr.assign(pcm, pcm + size_t(frames) * 2);
  } else {
    const double step = double(rate) / sfx::kRate;
    const int out = int(double(frames) / step);
    rec->lr.resize(size_t(out) * 2);
    for (int i = 0; i < out; i++) {
      const double at = i * step;
      const int a = int(at), b = a + 1 < frames ? a + 1 : a;
      const float t = float(at - a);
      for (int ch = 0; ch < 2; ch++)
        rec->lr[size_t(i) * 2 + size_t(ch)] = int16_t(sample(a, ch) + (sample(b, ch) - sample(a, ch)) * t);
    }
  }
  std::free(pcm);
  return rec;
}

int loadRecordings(sfx::Engine& e, const std::string& dir) {
  int n = 0;
  for (int i = 0; i < int(sfx::Rec::Count); i++) {
    auto r = sfx::Rec(i);
    if (auto rec = loadRecording(dir + "/" + sfx::recName(r) + ".ogg")) e.setRecording(r, std::move(rec)), n++;
  }
  return n;
}

}  // namespace sound
