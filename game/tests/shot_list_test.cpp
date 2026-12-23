// A shot list (shot_list.h): the lines read as the shots/*.txt files are,
// the stage built once for the pictures that share it, the camera cut only
// when it moves, and every picture asked for at the frame it should be.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <filesystem>
#include <string>

#include "game.h"
#include "input.h"
#include "paths.h"
#include "shot_list.h"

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

int main() {
  std::vector<ShotLine> l;
  std::string err;
  CHECK(parseShotList("# a comment\n\n"
                      "a --view chase --biome alpine --s 100 --frames 4\n"
                      "b --s 200 --biome alpine --view chase --hud on --format png\n"
                      "c --biome alpine --view chase --s 200 --gi off\r\n"
                      "d --biome fjord --view chase --s 200\n"
                      "e --biome fjord --view chase --s 200 --warp --no-probe\n",
                      &l, &err),
        "parse: %s", err.c_str());
  CHECK(l.size() == 5, "five lines, not %d", int(l.size()));
  if (l.size() == 5) {
    CHECK(l[0].name == "a" && l[0].args.demo.biome == "alpine" && l[0].args.demo.s == 100 && l[0].args.frames == 4, "a's options");
    CHECK(l[1].args.hud && l[1].args.format == "png" && !l[0].args.hud, "no HUD unless --hud on; --format");
    CHECK(l[0].stageKey == l[1].stageKey && l[1].stageKey == l[2].stageKey, "the camera and switches aren't the stage");
    CHECK(l[0].cameraKey != l[1].cameraKey, "--s moves the camera");
    CHECK(l[1].cameraKey != l[2].cameraKey, "a switch cuts too");
    CHECK(l[2].stageKey != l[3].stageKey, "another biome, another stage");
    CHECK(l[3].cameraKey == l[4].cameraKey && l[4].args.unknown.empty(), "--warp --no-probe are nothing here");
  }
  CHECK(!parseShotList("Bad_Name --s 1\n", &l, &err) && err.find("line 1") == 0, "bad name refused: %s", err.c_str());
  CHECK(!parseShotList("a --s 1\na --s 2\n", &l, &err) && err.find("twice") != std::string::npos, "a name twice refused");

  setDataRoot(TRAINER_ROOT);
  const std::string save = std::string(TEST_TMP) + "/shot_list_test_save";
  std::filesystem::remove_all(save);
  std::filesystem::create_directories(save);
  setSaveRoot(save);
  // A run: two pictures on one stage, the second at the same place, then
  // one somewhere else on it, then a line the list can't do.
  TrainerGame game;
  CHECK(game.init(Quality::Low, &err, false), "init: %s", err.c_str());
  CHECK(parseShotList("one --biome alpine --s 300 --frames 3\n"
                      "two --biome alpine --s 300 --frames 5\n"
                      "three --biome alpine --s 900 --view cockpit\n"
                      "menu --screen menu\n",
                      &l, &err),
        "parse: %s", err.c_str());
  ShotRunner run;
  const std::string dir = std::string(TEST_TMP) + "/shot-list-test";
  run.start(l, dir, "jpg", 2);
  struct Seen {
    std::string name, save;
    bool begin, cut;
    float s;
    bool held;
  };
  std::vector<Seen> seen;
  Input input;
  for (int i = 0; i < 50 && !run.done(); i++) {
    ShotRunner::Frame f = run.step(game);
    if (run.done()) break;
    CHECK(f.line != nullptr, "a frame of a shot");
    if (!f.line) break;
    game.update(input, 1.0f / 60);
    seen.push_back({f.line->name, f.save, f.begin, f.cut, game.world().s(), game.world().hold});
    if (!f.save.empty()) run.saved(true, "");
  }
  CHECK(run.done(), "the run ends");
  // one: built, cut, 3 frames; two: no cut, 2 more frames (5 from the cut);
  // three: cut, the list's 2 frames.
  std::string order;
  for (const Seen& s : seen) order += s.name.substr(0, 2) + (s.save.empty() ? "." : "!") + (s.cut ? "c" : "") + " ";
  CHECK(order == "on.c on. on! tw. tw! th.c th! ", "frames: %s", order.c_str());
  for (const Seen& s : seen) CHECK(s.held, "the rider held for %s", s.name.c_str());
  if (seen.size() == 7) {
    CHECK(seen[0].s == 300 && seen[4].s == 300, "rider at 300 m, still: %.1f %.1f", seen[0].s, seen[4].s);
    CHECK(seen[5].s == 900 && game.world().view == ShotView::Cockpit, "then at 900 m, cockpit: %.1f", seen[5].s);
    CHECK(seen[2].save == dir + "/one.jpg", "saved as %s", seen[2].save.c_str());
  }
  CHECK(!run.allMade(), "the menu line isn't made");
  const std::string r = run.report();
  CHECK(r.find("menu\t") != std::string::npos && r.find("not in a shot list") != std::string::npos, "the report says why:\n%s", r.c_str());
  CHECK(r.find("3 of 4 pictures") != std::string::npos, "report's count:\n%s", r.c_str());
  // A clip: after the settle, the rider rides on and every frame is saved;
  // the next line (same camera) is placed back where it asked.
  {
    std::vector<ShotLine> cl;
    CHECK(parseShotList("go --biome alpine --s 300 --frames 2 --clip 3\n"
                        "go-off --biome alpine --s 300 --frames 2 --motion-blur off --lod-fade off --upscale old --res 70 --local-exposure off\n",
                        &cl, &err),
          "parse clip: %s", err.c_str());
    CHECK(cl.size() == 2 && cl[0].args.clip == 3 && !cl[1].args.motionBlur && !cl[1].args.demo.lodFade, "clip options");
    CHECK(cl[0].args.upscale && cl[0].args.res == 0 && !cl[1].args.upscale && std::fabs(cl[1].args.res - 0.7f) < 1e-4f, "upscaling options");
    CHECK(cl[0].args.localExposure == 1 && cl[1].args.localExposure == 0, "local exposure on, then off");
    CHECK(localExposureArg("1.5") == 1.5f && localExposureArg("on") == 1, "local exposure by how much");
    ShotRunner cr;
    cr.start(cl, dir, "jpg", 2);
    std::string got;
    float last = 0, after = -1;
    for (int i = 0; i < 30 && !cr.done(); i++) {
      ShotRunner::Frame f = cr.step(game);
      if (cr.done()) break;
      game.world().hold = !f.ride;
      game.update(input, f.ride ? 1.0f / 30 : 1.0f / 60);
      if (f.ride) last = game.world().s();
      if (f.line->name == "go-off" && after < 0) after = game.world().s();
      got += f.save.empty() ? std::string(".") : f.save.substr(f.save.rfind('/') + 1) + " ";
      if (!f.save.empty()) cr.saved(true, "");
    }
    CHECK(got == ".go-c000.jpg go-c001.jpg go-c002.jpg .go-off.jpg ", "clip frames: %s", got.c_str());
    CHECK(last > 300, "the rider rode on in the clip: %.2f", last);
    CHECK(after == 300, "the next line placed back: %.2f", after);
  }
  // A clip's frames packed into one plain tar (packClip), the frames gone;
  // the report names the pack. Then the folder cleared of the shot list's
  // files and nothing else (clearShotFiles: LocalState's clear-shots.txt).
  {
    const std::string pd = dir + "-pack";
    std::filesystem::remove_all(pd);
    std::filesystem::create_directories(pd + "/sub");
    for (int i = 0; i < 3; i++) {
      char n[32];
      std::snprintf(n, sizeof n, "/go-c%03d.jpg", i);  // (the folder apart: CI's is longer than a fixed buffer)
      std::ofstream(pd + n, std::ios::binary) << std::string(size_t(700 + i * 300), char('a' + i));
    }
    std::ofstream(pd + "/still.jpg") << "x";
    std::ofstream(pd + "/report.txt") << "r";
    std::ofstream(pd + "/half.jpg.part") << "p";
    std::ofstream(pd + "/profiles.json") << "{}";
    std::ofstream(pd + "/notes.log") << "keep";
    std::ofstream(pd + "/sub/deep.jpg") << "keep";
    std::string e;
    CHECK(!packClip(pd, "go", "jpg", 4, &e) && e.find("go-c003") != std::string::npos, "a missing frame refused: %s", e.c_str());
    CHECK(std::filesystem::exists(pd + "/go-c000.jpg") && !std::filesystem::exists(pd + "/go.tar"), "frames kept when the pack fails");
    CHECK(packClip(pd, "go", "jpg", 3, &e), "pack: %s", e.c_str());
    CHECK(!std::filesystem::exists(pd + "/go-c000.jpg") && !std::filesystem::exists(pd + "/go-c002.jpg"), "frames gone once packed");
    std::ifstream t(pd + "/go.tar", std::ios::binary);
    std::string tar((std::istreambuf_iterator<char>(t)), std::istreambuf_iterator<char>());
    CHECK(tar.size() >= 512, "go.tar read back: %d bytes", int(tar.size()));
    if (tar.size() < 512) tar.resize(512);  // (the checks below then fail rather than throw)
    // Three headers, the frames padded to 512, then two zero blocks.
    CHECK(tar.size() == size_t(3 * 512 + 1024 + 1024 + 1536 + 1024), "tar size %d", int(tar.size()));
    CHECK(tar.compare(0, 11, "go-c000.jpg") == 0 && tar.compare(257, 5, "ustar") == 0, "a ustar header first");
    CHECK(tar.compare(124, 11, "00000001274") == 0, "the first frame's size in octal (700)");
    CHECK(tar.size() > 512 + 700 && tar[512] == 'a' && tar[512 + 699] == 'a' && tar[512 + 700] == 0, "the first frame's bytes, then padding");
    if (tar.size() > 512) {
      unsigned sum = 0;
      for (int i = 0; i < 512; i++) sum += (i >= 148 && i < 156) ? unsigned(' ') : unsigned(char(tar[i]) & 0xff);
      CHECK(std::strtoul(tar.substr(148, 7).c_str(), nullptr, 8) == sum, "the header's checksum");
    }
    t.close();
    const int gone = clearShotFiles(pd);
    CHECK(gone == 4, "pack, still, report and part gone: %d", gone);
    CHECK(!std::filesystem::exists(pd + "/go.tar") && !std::filesystem::exists(pd + "/still.jpg") &&
              !std::filesystem::exists(pd + "/report.txt") && !std::filesystem::exists(pd + "/half.jpg.part"),
          "the shot list's files gone");
    CHECK(std::filesystem::exists(pd + "/profiles.json") && std::filesystem::exists(pd + "/notes.log") &&
              std::filesystem::exists(pd + "/sub/deep.jpg"),
          "nothing else touched");
    CHECK(clearShotFiles(pd + "/missing") == 0, "no folder, nothing gone");
  }
  // Grouped by stage: a new/old list alternating builds each stage once.
  {
    std::vector<ShotLine> g;
    CHECK(parseShotList("a1 --screen menu --biome alpine --s 300\n"
                        "b1 --screen menu --biome fjord --s 300\n"
                        "a2 --screen menu --biome alpine --s 900\n"
                        "b2 --screen menu --biome fjord --s 900\n"
                        "a3 --screen menu --biome alpine --s 1500\n",
                        &g, &err),
          "parse: %s", err.c_str());
    ShotRunner gr;
    gr.start(g, dir + "-grouped", "jpg", 1);
    for (int i = 0; i < 10 && !gr.done(); i++) gr.step(game);
    const std::string rep = gr.report();
    const size_t a1 = rep.find("a1\t"), a2 = rep.find("a2\t"), a3 = rep.find("a3\t"), b1 = rep.find("b1\t"), b2 = rep.find("b2\t");
    CHECK(a1 < a2 && a2 < a3 && a3 < b1 && b1 < b2 && b2 != std::string::npos, "grouped by stage:\n%s", rep.c_str());
  }
  std::printf(failures ? "%d failure(s)\n" : "ok\n", failures);
  return failures ? 1 : 0;
}
