// The sound engine, without a sound card: the recordings (they load, loop
// cleanly and match in loudness), levels per biome with and without them,
// mute and the volumes, the freewheel, gear shifts, interval cues, every cue,
// settings, and what it costs a second.
//
//   sound_test               run the checks
//   sound_test --wav DIR     also write a WAV of each biome, bike and the cues to listen to,
//                            as the game plays them (recordings where there are some)
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <tuple>
#include <vector>

#include "paths.h"
#include "sound.h"
#include "sound_settings.h"
#include "synth.h"
#include "weather.h"

using namespace sfx;

static int failures = 0;
#define CHECK(c)                                                         \
  do {                                                                   \
    if (!(c)) std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c), failures++; \
  } while (0)

static const char* kBiomeNames[] = {"alpine", "autumn", "canyon", "winter", "coast", "tuscany", "moor", "dunes", "volcano", "rainforest", "savanna", "fjord", "provence", "sakura", "coastpath", "spring", "neon"};
static const int kBiomeNameCount = int(sizeof(kBiomeNames) / sizeof(kBiomeNames[0]));

struct Stats {
  double rms = 0;
  float peak = 0;
  bool finite = true;
};

static std::vector<float> renderSecs(Engine& e, float secs) {
  std::vector<float> buf(size_t(secs * kRate) * 2);
  // In chunks like a sound card asks for.
  for (size_t at = 0; at < buf.size(); at += 1024 * 2) e.render(buf.data() + at, int(std::min<size_t>(1024, (buf.size() - at) / 2)));
  return buf;
}
static Stats stats(const std::vector<float>& b, size_t from = 0) {
  Stats s;
  double sum = 0;
  for (size_t i = from; i < b.size(); i++) {
    if (!std::isfinite(b[i])) s.finite = false;
    s.peak = std::max(s.peak, std::fabs(b[i]));
    sum += double(b[i]) * b[i];
  }
  s.rms = std::sqrt(sum / double(std::max<size_t>(1, b.size() - from)));
  return s;
}

// The recordings in assets/sounds, loaded once and given to an engine.
static std::vector<std::shared_ptr<const Recording>> recs;
static Engine& withRecs(Engine& e) {
  for (size_t i = 0; i < recs.size(); i++)
    if (recs[i]) e.setRecording(Rec(i), recs[i]);
  return e;
}

static void writeWav(const std::string& path, const std::vector<float>& lr) {
  std::ofstream f(path, std::ios::binary);
  auto u32 = [&](uint32_t v) { f.write(reinterpret_cast<const char*>(&v), 4); };
  auto u16 = [&](uint16_t v) { f.write(reinterpret_cast<const char*>(&v), 2); };
  uint32_t bytes = uint32_t(lr.size() * 2);
  f.write("RIFF", 4), u32(36 + bytes), f.write("WAVE", 4);
  f.write("fmt ", 4), u32(16), u16(1), u16(2), u32(kRate), u32(kRate * 4), u16(4), u16(16);
  f.write("data", 4), u32(bytes);
  for (float x : lr) u16(uint16_t(int16_t(std::lround(std::clamp(x, -1.0f, 1.0f) * 32767))));
}

int main(int argc, char** argv) {
  setDataRoot(TRAINER_ROOT);
  std::string wavDir;
  for (int i = 1; i < argc; i++)
    if (std::string(argv[i]) == "--wav" && i + 1 < argc) wavDir = argv[++i];
  if (!wavDir.empty()) std::filesystem::create_directories(wavDir);

  // The recordings: every one there, at the engine's rate, the beds long
  // enough to loop without it showing, and running on from their end into
  // their start without a click.
  {
    std::string dir = dataRoot() + "/assets/sounds";
    CHECK(sound::loadRecording(dir + "/no_such_sound.ogg") == nullptr);
    for (int i = 0; i < int(Rec::Count); i++) {
      auto r = sound::loadRecording(dir + "/" + recName(Rec(i)) + ".ogg");
      if (!r) std::printf("FAIL missing recording %s\n", recName(Rec(i))), failures++;
      recs.push_back(r);
    }
    Engine e(1);
    CHECK(sound::loadRecordings(e, dir) == int(Rec::Count));
    CHECK(kBedCount == kBiomeNameCount);
    std::vector<double> bedRms;
    for (int b = 0; b < kBedCount; b++) {
      auto& r = recs[size_t(b)];
      if (!r) continue;
      CHECK(r->frames() >= 30 * kRate);
      // Loudness, roughly as an ear hears it: rumble under 300 Hz counts for little.
      double sum = 0, step = 0, low[2] = {0, 0};
      const double a = 1 - std::exp(-2 * 3.14159265 * 300 / kRate);
      for (size_t i = 0; i < r->lr.size(); i++) {
        double x = r->lr[i], &lp = low[i & 1];
        lp += a * (x - lp);
        sum += (x - lp) * (x - lp);
      }
      for (size_t i = 2; i < r->lr.size(); i++) step += std::abs(r->lr[i] - r->lr[i - 2]);
      step /= double(r->lr.size() - 2);
      size_t n = r->lr.size();
      double seam = 0.5 * (std::abs(r->lr[0] - r->lr[n - 2]) + std::abs(r->lr[1] - r->lr[n - 1]));
      double rms = std::sqrt(sum / double(n)) / 32768;
      bedRms.push_back(rms);
      std::printf("%-8s recording level %.4f, loop seam %.0f (a typical step %.0f)\n", kBiomeNames[b], rms, seam, step);
      CHECK(seam < 8 * step);
    }
    // Levelled to the same loudness when they were made: within 4 dB.
    if (!bedRms.empty()) {
      auto [lo, hi] = std::minmax_element(bedRms.begin(), bedRms.end());
      std::printf("beds: level %.4f to %.4f\n", *lo, *hi);
      CHECK(*hi / *lo < 1.6);
    }
  }

  // Each biome on its own, from the menus (no bike): audible, never clipping,
  // made in code and from the recordings, which sit at about the same level.
  for (bool recorded : {false, true}) {
    double sum = 0;
    for (int b = 0; b < kBiomeNameCount; b++) {
      Engine e(100 + b);
      if (recorded) withRecs(e);
      Scene sc;
      sc.biome = b;
      e.setScene(sc);
      auto buf = renderSecs(e, 30);
      Stats s = stats(buf, size_t(kRate) * 2 * 4);  // past the fade in
      std::printf("%-8s ambient %s rms %.4f peak %.3f\n", kBiomeNames[b], recorded ? "recorded" : "in code ", s.rms, double(s.peak));
      CHECK(s.finite);
      CHECK(s.peak < 0.95f);
      CHECK(s.rms > 0.004);
      CHECK(s.rms < 0.2);
      sum += s.rms;
      if (recorded && !wavDir.empty()) writeWav(wavDir + "/ambient_" + kBiomeNames[b] + ".wav", buf);
    }
    std::printf("ambient %s: mean rms %.4f\n", recorded ? "recorded" : "in code", sum / kBiomeNameCount);
    CHECK(sum / kBiomeNameCount > 0.015 && sum / kBiomeNameCount < 0.05);
  }

  // A recording arriving mid-stage fades in over the bed made in code; taking
  // it away fades the made-in-code bed back.
  {
    Engine e(12);
    Scene sc;
    sc.biome = 14;
    e.setScene(sc);
    renderSecs(e, 3);
    e.setRecording(bedRec(14), recs[size_t(bedRec(14))]);
    auto buf = renderSecs(e, 0.1f);
    CHECK(stats(buf).rms > 0.004);  // no gap
    renderSecs(e, 8);
    e.setRecording(bedRec(14), nullptr);
    buf = renderSecs(e, 8);
    CHECK(stats(buf, buf.size() / 2).rms > 0.004);
  }

  // The same seed makes the same sound.
  {
    Engine a(7), b(7);
    Scene sc;
    sc.biome = 4;
    a.setScene(sc), b.setScene(sc);
    CHECK(renderSecs(a, 2) == renderSecs(b, 2));
  }

  // Mute fades to silence; the volumes scale it.
  {
    Engine e(3);
    Scene sc;
    sc.biome = 3;
    e.setScene(sc);
    Mix m;
    m.muted = true;
    e.setMix(m);
    auto buf = renderSecs(e, 3);
    CHECK(stats(buf, size_t(kRate)).peak < 1e-4f);
    m.muted = false;
    e.setMix(m);
    CHECK(stats(renderSecs(e, 2), size_t(kRate)).rms > 0.004);
  }
  {
    auto level = [](float master, float ambient) {
      Engine e(5);
      Scene sc;
      sc.biome = 6;
      e.setScene(sc);
      Mix m;
      m.master = master, m.ambient = ambient;
      e.setMix(m);
      return stats(renderSecs(e, 12), size_t(kRate) * 2 * 2).rms;
    };
    double full = level(0.8f, 0.8f), half = level(0.4f, 0.8f), none = level(0.8f, 0);
    std::printf("volume: master 0.8 %.4f, 0.4 %.4f, ambient off %.6f\n", full, half, none);
    CHECK(half / full > 0.2 && half / full < 0.3);  // volumes are squared: half the slider, a quarter the level
    CHECK(none < 1e-4);
  }

  // Coasting at 10 m/s: the freewheel ticks at the hub's rate, and a
  // mountain bike's hub ticks faster. Pedalling: silent hub.
  auto ride = [&](bool mtb, float speed, float cadence, float power, float secs, const char* wav) {
    Engine e(11);
    Scene sc;
    sc.biome = 0, sc.riding = true, sc.mtb = mtb, sc.speed = speed, sc.cadence = cadence, sc.power = power;
    e.setScene(sc);
    Mix m;
    m.ambient = 0;
    e.setMix(m);
    auto buf = renderSecs(e, secs);
    Stats s = stats(buf, size_t(kRate));
    CHECK(s.finite);
    CHECK(s.peak < 0.95f);
    if (wav && !wavDir.empty()) writeWav(wavDir + "/" + wav, buf);
    return std::make_pair(e.freewheelClicks(), s.rms);
  };
  {
    auto [roadClicks, roadRms] = ride(false, 10, 0, 0, 5, "bike_road_freewheel.wav");
    auto [mtbClicks, mtbRms] = ride(true, 10, 0, 0, 5, "bike_mtb_freewheel.wav");
    auto [pedalClicks, pedalRms] = ride(false, 10, 90, 250, 5, "bike_road_pedalling.wav");
    float expect = 10 / (2 * 3.14159265f * 0.34f) * 24 * 5;  // a 24-pawl hub, 5 s
    std::printf("freewheel clicks: road %d (about %.0f), mtb %d, pedalling %d; rms road %.4f mtb %.4f pedalling %.4f\n",
                roadClicks, double(expect), mtbClicks, pedalClicks, roadRms, mtbRms, pedalRms);
    CHECK(roadClicks > expect * 0.85f && roadClicks < expect * 1.02f);
    CHECK(mtbClicks > roadClicks * 2);
    CHECK(pedalClicks == 0);
    CHECK(roadRms > 0.004 && pedalRms > 0.004);
    ride(true, 6, 80, 200, 5, "bike_mtb_dirt.wav");
    ride(false, 16, 0, 0, 5, "bike_road_descent.wav");
    // Stopped: the bike makes no sound.
    auto [stillClicks, stillRms] = ride(false, 0, 0, 0, 3, nullptr);
    CHECK(stillClicks == 0);
    CHECK(stillRms < 1e-3);
  }

  // The place (soundscape.h): water heard where it is and from its side,
  // the trees' wind under them, nothing of it in the menus; and the tyres
  // on each surface, from the recordings: about as loud as the road bike's
  // tarmac, grains scattered over mud, leaves and snow, a hub of recorded clicks.
  {
    auto place = [&](const PlaceSound& p, bool riding, const char* wav) {
      Engine e(21);
      withRecs(e);
      Scene sc;
      sc.biome = int(14), sc.riding = riding, sc.mtb = true, sc.speed = 0.0f, sc.place = p;
      e.setScene(sc);
      auto buf = renderSecs(e, 6);
      if (wav && !wavDir.empty()) writeWav(wavDir + "/" + wav, buf);
      double l = 0, r = 0;
      for (size_t i = size_t(kRate) * 2 * 2; i + 1 < buf.size(); i += 2) l += double(buf[i]) * buf[i], r += double(buf[i + 1]) * buf[i + 1];
      Stats st = stats(buf, size_t(kRate) * 2 * 2);
      CHECK(st.finite && st.peak < 0.95f);
      return std::make_tuple(st.rms, std::sqrt(l), std::sqrt(r));
    };
    PlaceSound none, brook, brookRight, falls, woods;
    brook.brook = 1;
    brookRight.brook = 0.6f, brookRight.brookPan = 1;
    falls.falls = 1;
    woods.woods = 1;
    auto [n0, nl, nr] = place(none, true, nullptr);
    auto [b0, bl, br] = place(brook, true, "place_brook.wav");
    auto [r0, rl, rr] = place(brookRight, true, nullptr);
    auto [f0, fl, fr] = place(falls, true, "place_falls.wav");
    auto [w0, wl, wr] = place(woods, true, "place_woods.wav");
    auto [m0, ml, mr] = place(falls, false, nullptr);
    auto [mn, mnl, mnr] = place(none, false, nullptr);
    std::printf("place: none %.4f, brook %.4f (to the right: L %.1f R %.1f), falls %.4f, woods %.4f, falls from the menus %.4f\n", n0, b0,
                rl, rr, f0, w0, m0);
    CHECK(b0 > n0 * 1.3 && f0 > n0 * 1.5 && w0 > n0 * 1.2);
    CHECK(rr > rl * 1.5);
    CHECK(std::fabs(m0 - mn) < 0.1 * mn);  // (the menus are no place)
    (void)nl, (void)nr, (void)bl, (void)br, (void)fl, (void)fr, (void)wl, (void)wr, (void)ml, (void)mr, (void)mnl, (void)mnr;

    auto tyres = [&](bool mtb, Surface su, float speed, int* grains, const char* wav) {
      Engine e(31);
      withRecs(e);
      Scene sc;
      sc.biome = 0, sc.riding = true, sc.mtb = mtb, sc.speed = speed, sc.cadence = 85, sc.power = 180;
      sc.place.surface = su;
      e.setScene(sc);
      Mix m;
      m.ambient = 0;
      e.setMix(m);
      auto buf = renderSecs(e, 5);
      if (wav && !wavDir.empty()) writeWav(wavDir + "/" + wav, buf);
      if (grains) *grains = e.grainsPlayed();
      Stats st = stats(buf, size_t(kRate) * 2);
      CHECK(st.finite && st.peak < 0.95f);
      return st.rms;
    };
    double road = tyres(false, Surface::Tarmac, 8, nullptr, nullptr);
    std::printf("tyres at 8 m/s: road bike on tarmac %.4f\n", road);
    for (int k = 0; k < kSurfaces; k++) {
      int g = 0;
      std::string wav = std::string("tyres_") + surfaceName(Surface(k)) + ".wav";
      double v = tyres(true, Surface(k), 8, &g, wav.c_str());
      double slow = tyres(true, Surface(k), 2.5f, nullptr, nullptr);
      std::printf("  mtb on %-7s %.4f (%.1f dB on the road bike's), at 2.5 m/s %.4f, %d grains\n", surfaceName(Surface(k)), v,
                  20 * std::log10(v / road), slow, g);
      CHECK(v > road * 0.5 && v < road * 2.5);  // within about 6 dB down, 8 up
      CHECK(slow < v);
      const bool grainy = Surface(k) == Surface::Mud || Surface(k) == Surface::Leaves || Surface(k) == Surface::Snow;
      CHECK(grainy ? g > 5 : g == 0);
    }
    // Coasting on the mountain bike: the hub's recorded clicks, as many as made in code.
    {
      Engine e(41);
      withRecs(e);
      Scene sc;
      sc.biome = 0, sc.riding = true, sc.mtb = true, sc.speed = 10;
      e.setScene(sc);
      renderSecs(e, 5);
      float expect = 10 / (2 * 3.14159265f * 0.34f) * 54 * 5;
      std::printf("hub: %d recorded clicks (about %.0f)\n", e.freewheelClicks(), double(expect));
      CHECK(e.freewheelClicks() > expect * 0.8f && e.freewheelClicks() < expect * 1.05f);
    }
  }

  // Rain (weather.h): heard as it falls, louder the harder it does, through
  // the leaves in the woods, dripping from them after; not in the menus.
  {
    auto rain = [&](float fall, float wet, float woods, bool riding, bool recorded) {
      Engine e(51);
      if (recorded) withRecs(e);
      Scene sc;
      sc.biome = int(BiomeId::Spring), sc.riding = riding, sc.mtb = true, sc.rain = fall, sc.wet = wet;
      sc.place.woods = woods, sc.place.surface = Surface::Dirt;
      e.setScene(sc);
      auto buf = renderSecs(e, 20);
      Stats st = stats(buf, size_t(kRate) * 2 * 10);
      CHECK(st.finite && st.peak < 0.95f);
      return st.rms;
    };
    for (float woods : {0.0f, 1.0f}) {
      const double dry = rain(0, 0, woods, true, true), light = rain(0.4f, 0.6f, woods, true, true), heavy = rain(1, 1, woods, true, true);
      std::printf("rain, woods %.0f: dry %.4f, light %.4f, heavy %.4f, just after %.4f\n", double(woods), dry, light, heavy,
                  rain(0, 0.9f, woods, true, true));
      CHECK(light > dry * 1.05 && heavy > light * 1.2 && heavy > dry * 1.5 && heavy < dry * 6);
    }
    CHECK(rain(0, 0.9f, 0, true, true) < 1.02 * rain(0, 0, 0, true, true));  // nothing to drip from
    CHECK(std::fabs(rain(1, 1, 1, false, true) - rain(0, 0, 1, false, true)) < 1e-4);
    CHECK(rain(1, 1, 0, true, false) > 1.2 * rain(0, 0, 0, true, false));  // made in code without the recordings

    // A whole shower as a stage has one, squeezed into 100 s, to listen to.
    auto shower = [&](const char* wav, BiomeId b, float woods, bool mtb, Surface su) {
      Engine e(52);
      withRecs(e);
      std::vector<float> all;
      for (int i = 0; i < 1000; i++) {
        const float along = 0.12f + 0.66f * float(i) / 1000;
        const RainNow w = weatherRain(WeatherKind::Showers, along);
        Scene sc;
        sc.biome = int(b), sc.riding = true, sc.mtb = mtb, sc.speed = mtb ? 4.5f : 8.0f, sc.cadence = 80, sc.power = 170;
        sc.rain = w.rain / kShowerRain, sc.wet = w.wet;
        sc.place.woods = woods, sc.place.open = 0.3f * (1 - woods), sc.place.surface = su;
        e.setScene(sc);
        auto buf = renderSecs(e, 0.1f);
        all.insert(all.end(), buf.begin(), buf.end());
      }
      auto part = [&](float from, float to) {
        std::vector<float> x(all.begin() + long(from * kRate) * 2, all.begin() + long(to * kRate) * 2);
        return stats(x).rms;
      };
      const double before = part(2, 6), full = part(35, 50), after = part(85, 99);
      std::printf("shower %s: before %.4f, raining %.4f, after %.4f, peak %.2f\n", wav, before, full, after, double(stats(all).peak));
      CHECK(full > before * 1.3 && full > after * 1.3);
      CHECK(stats(all).peak < 0.95f);
      if (!wavDir.empty()) writeWav(wavDir + "/" + wav, all);
    };
    shower("shower_woods.wav", BiomeId::Spring, 1, true, Surface::Dirt);
    shower("shower_moor.wav", BiomeId::Moor, 0, true, Surface::Gravel);
    shower("shower_road.wav", BiomeId::Alpine, 0.3f, false, Surface::Tarmac);
  }

  // Gears: speeding up at a steady cadence shifts up one cog at a time,
  // never twice within half a second, and onto the big ring.
  {
    Gears g;
    g.bigRing = false;
    g.cog = 10;
    int ups = 0, fronts = 0, downs = 0;
    float last = -1, minGap = 99, t = 0;
    for (float v = 3; v < 16; v += 0.002f) {
      int d = g.update(v, 90, 1.0f / 600);
      t += 1.0f / 600;
      if (d != 0) {
        ups += d == 1, fronts += d == 2, downs += d == -1;
        if (last >= 0) minGap = std::min(minGap, t - last);
        last = t;
      }
    }
    std::printf("gears: %d rear shifts, %d front, closest %.2f s apart, ending in %d teeth\n", ups, fronts,
                double(minGap), g.cogs()[size_t(g.cog)]);
    CHECK(ups >= 6);
    CHECK(fronts == 1);
    CHECK(downs <= 3);  // only to make up for the move to the big ring
    CHECK(g.bigRing);
    CHECK(minGap >= 0.5f);
    CHECK(g.cogs()[size_t(g.cog)] <= 13);  // 16 m/s at 90 rpm is about 50x12
    // Freewheeling doesn't shift.
    Gears h;
    int before = h.cog;
    for (int i = 0; i < 6000; i++) h.update(15, 0, 0.01f);
    CHECK(h.cog == before);
    // A climb on the mountain bike ends up in the big cogs.
    Gears m;
    m.mtb = true;
    for (int i = 0; i < 6000; i++) m.update(2.5f, 75, 0.01f);
    CHECK(m.cogs()[size_t(m.cog)] >= 33);
  }
  {
    // Shifts happen in the engine too, when pedalling.
    Engine e(2);
    Scene sc;
    sc.riding = true, sc.cadence = 90, sc.power = 250;
    for (int i = 0; i < 40; i++) {
      sc.speed = 3 + 0.3f * float(i);
      e.setScene(sc);
      renderSecs(e, 0.5f);
    }
    std::printf("engine shifts over 20 s of speeding up: %d\n", e.shifts());
    CHECK(e.shifts() >= 5);
  }

  // Interval cues: 3, 2, 1, go; 3, 2, 1, recover.
  {
    CueTracker ct;
    std::vector<bool> eff = {false, true, false};
    std::vector<float> tgt = {0, 105, 0}, ends = {100, 200, 300};
    std::vector<Cue> got;
    for (float s = 0; s < 299; s += 0.1f) ct.update(eff, tgt, ends, s, 10, got);
    std::vector<Cue> want = {Cue::Countdown, Cue::Countdown, Cue::Countdown, Cue::EffortStart,
                             Cue::EndCountdown, Cue::EndCountdown, Cue::EndCountdown, Cue::EffortEnd};
    CHECK(got == want);
    // Over-unders: a new target inside an effort pings; a split segment with
    // the same target doesn't; an effort carries across a new stage.
    CueTracker ou;
    got.clear();
    std::vector<bool> e2 = {true, true, true};
    std::vector<float> t2 = {95, 105, 105}, n2 = {100, 200, 300};
    for (float s = 0; s < 299; s += 0.1f) ou.update(e2, t2, n2, s, 10, got);
    CHECK(got.size() == 2 && got[0] == Cue::EffortStart && got[1] == Cue::EffortChange);
    ou.newStage();
    got.clear();
    ou.update(e2, t2, n2, 1, 10, got);
    CHECK(got.empty());
    // A wobbling speed doesn't repeat a number.
    CueTracker w;
    got.clear();
    for (float s = 60; s < 100; s += 0.1f) w.update(eff, tgt, ends, s, 10 + 3 * std::sin(s), got);
    int counts = 0;
    for (Cue c : got) counts += c == Cue::Countdown;
    CHECK(counts <= 3);
  }

  // Every cue sounds, stays in range, and its voices end.
  {
    Engine e(9);
    withRecs(e);
    Scene sc;
    e.setScene(sc);
    Mix m;
    m.ambient = 0;
    e.setMix(m);
    std::vector<float> all;
    for (int c = 0; c <= int(Cue::Easier); c++) {
      e.cue(Cue(c));
      auto buf = renderSecs(e, c == int(Cue::Summit) ? 5.0f : 1.2f);
      Stats s = stats(buf);
      std::printf("cue %d peak %.3f\n", c, double(s.peak));
      CHECK(s.finite);
      CHECK(s.peak > 0.01f);
      CHECK(s.peak < 0.95f);
      all.insert(all.end(), buf.begin(), buf.end());
    }
    renderSecs(e, 4);
    CHECK(e.voicesActive() == 0);
    if (!wavDir.empty()) writeWav(wavDir + "/game_cues.wav", all);
  }

  // A biome change crossfades rather than cutting.
  {
    Engine e(6);
    withRecs(e);
    Scene sc;
    sc.biome = 4;
    e.setScene(sc);
    renderSecs(e, 5);
    sc.biome = 5;
    e.setScene(sc);
    auto buf = renderSecs(e, 0.2f);
    CHECK(stats(buf).rms > 0.004);
  }

  // Cost: a minute of the busiest scene (the moor, mountain bike, the summit fanfare).
  {
    Engine e(8);
    withRecs(e);
    Scene sc;
    sc.biome = 6, sc.riding = true, sc.mtb = true, sc.speed = 8, sc.cadence = 85, sc.power = 280;
    e.setScene(sc);
    e.cue(Cue::Summit);
    auto t0 = std::chrono::steady_clock::now();
    renderSecs(e, 60);
    double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::printf("cost: 60 s of sound rendered in %.0f ms (%.2f%% of one core)\n", ms, ms / 600);
    CHECK(ms < 60000 * 0.04);  // under 4% here; it's far less in practice
  }

  // Settings: kept, and read back; nonsense clamped; a missing file is the defaults.
  {
    std::string dir = std::string(TEST_TMP) + "/sound_settings";
    std::filesystem::remove_all(dir);
    Mix d = loadSoundSettings(dir);
    CHECK(d.master == Mix{}.master && !d.muted);
    Mix m;
    m.master = 0.5f, m.ambient = 0.3f, m.bike = 1, m.game = 0, m.muted = true;
    CHECK(saveSoundSettings(dir, m));
    Mix r = loadSoundSettings(dir);
    CHECK(std::fabs(r.master - 0.5f) < 1e-6f && std::fabs(r.ambient - 0.3f) < 1e-6f && r.bike == 1 && r.game == 0 && r.muted);
    {
      std::ofstream f(dir + "/sound.json");
      f << R"({"master": 7, "ambient": -1, "muted": "yes"})";
    }
    r = loadSoundSettings(dir);
    CHECK(r.master == 1 && r.ambient == 0 && !r.muted);
    {
      std::ofstream f(dir + "/sound.json");
      f << "not json";
    }
    r = loadSoundSettings(dir);
    CHECK(r.master == Mix{}.master);
  }

  if (failures) std::printf("%d failure(s)\n", failures);
  else std::printf("sound: all passed\n");
  return failures ? 1 : 0;
}
