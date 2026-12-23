// A list of pictures made in one run of the game, without a restart for
// each: the Xbox (shot-list.txt in LocalState: tools/xbox.py shots) and
// the desktop (--shot-list). The stage is built once for every shot that
// shares it; between those only the rider and camera move, the renderer's
// history is cut, a few frames settle, and the game saves the frame itself.
//
// The file is the shots/*.txt format (shots/README.md): a name, then the
// options, a line a picture; blank lines and lines starting with # skipped.
// Each line's options are parseLaunchArgs's, with
//   --frames N        frames drawn from the camera's cut to the picture
//                     (the list's default otherwise; the same camera as the
//                     line before goes on counting from its cut)
//   --hud on          the ride's HUD over the picture (off by default: the land alone)
//   --format jpg|png  the picture's format (the list's default otherwise)
#pragma once
#include <chrono>
#include <string>
#include <vector>

#include "stage_demo.h"

class TrainerGame;

// The files a shot list leaves in its folder: pictures (.jpg, .png), a
// clip's pack (.tar), half-written ones (.part) and the report (.txt).
// Removes those in dir alone (not in folders under it, nothing else), and
// says how many went. The start of a run, and LocalState's clear-shots.txt
// (tools/xbox.py clears the console's copies with one launch, not a
// Device Portal call a file at ~1.3 s each).
int clearShotFiles(const std::string& dir);

// A clip's frames (<name>-c000.<ext> ... -c<n-1>) into one plain tar,
// <name>.tar beside them, and the frames removed: one file to fetch and
// one to delete instead of hundreds. false (and *err; the frames left as
// they were) if one is missing or the pack can't be written.
bool packClip(const std::string& dir, const std::string& name, const std::string& ext, int frames, std::string* err);

struct ShotLine {
  std::string name;
  LaunchArgs args;
  // The options that need the stage built afresh when they change (all but
  // the camera's and the renderer's switches), and those plus the camera's
  // and the renderer's: the same as the line before, the picture goes on
  // from the last one's frames, with no cut.
  std::string stageKey, cameraKey;
};

// The lines of a list; false (and *err, with the line's number) if a name
// isn't lower-case letters, digits and dashes, or a name comes twice.
bool parseShotList(const std::string& text, std::vector<ShotLine>* out, std::string* err);

class ShotRunner {
 public:
  // dir: where the pictures go (made if missing); ext: "jpg" or "png" for
  // lines without --format; frames: for lines without --frames. The lines
  // run grouped by stage (first come, first built; their order kept within
  // a stage), so a stage is built once however the list mixes them.
  void start(std::vector<ShotLine> lines, std::string dir, std::string ext, int frames);
  bool on() const { return on_; }
  bool done() const { return on_ && next_ >= lines_.size() && !current_; }

  // This frame of the run, before the game's update.
  struct Frame {
    const ShotLine* line = nullptr;  // the shot being made (null: done)
    bool begin = false;              // its first frame: the host applies its renderer switches
    bool cut = false;                // the camera jumped: the renderer's history goes (Renderer::cut)
    std::string save;                // save this frame here
    // A clip (--clip N): the rider rides on, a fixed frame time (1/--fps)
    // each frame, and each frame is saved (<name>-cNNN): for motion, which
    // a still camera hasn't (flicker, levels of detail popping, motion blur).
    bool ride = false;
  };
  // Builds or moves the world for a new shot (game.rideDemo, or the world's
  // place). A line whose stage won't build is skipped, said in the report.
  Frame step(TrainerGame& game);
  void saved(bool ok, const std::string& err);  // after the frame that had save

  // Once done, and every picture is written (Renderer::finishShots): each
  // clip's frames packed into <name>.tar (packClip), said in the report.
  void packClips();

  // What was made and how long each took (report.txt beside the pictures).
  std::string report() const;
  bool allMade() const;  // every line's picture saved
  const std::string& dir() const { return dir_; }

 private:
  using clk = std::chrono::steady_clock;
  std::vector<ShotLine> lines_;
  std::string dir_, ext_;
  int frames_ = 16;
  bool on_ = false;
  size_t next_ = 0;                  // the next line to start
  const ShotLine* current_ = nullptr;
  const ShotLine* last_ = nullptr;   // the last line begun (its stage and camera are up)
  bool built_ = false;               // last_'s stage built
  int left_ = 0, sinceCut_ = 0;
  int clipAt_ = -1;         // the clip frame being made (-1: not in a clip)
  bool mustCut_ = false;   // a clip moved the rider: the next line places it again
  clk::time_point from_, began_;
  float setupMs_ = 0;
  struct Done {
    std::string name, file, note;
    bool ok = false, built = false, cut = false;
    int frames = 0;
    float setupMs = 0, totalMs = 0;
  };
  std::vector<Done> done_;
};
