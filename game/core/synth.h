// The game's sound: free recordings where we have them (assets/sounds, see
// CREDITS.md there), and the rest made in code. An Engine is fed what is
// happening (where the rider is, how fast, pedalling or not) and one-off cues
// (a menu move, an interval countdown, a summit), and renders stereo on
// demand. It knows nothing of raylib or files, so the tests can render it
// without a sound card; sound.h loads the recordings and plays it. Until a
// recording arrives, or if it's missing, its part is synthesised instead.
//
// Three groups, each with its own volume:
//   ambient  each biome's bed (its birds, insects and weather) and its
//            callers (cowbells, birds, gulls, a church bell, sheep...), and
//            the place: brooks, rivers, waterfalls, surf and lakes, heard
//            from where they are, wind in the trees under them and an open
//            wind on the tops (Scene::place); and the rain as it falls
//            (Scene::rain): on open ground, on the leaves in the woods,
//            then dripping from them after, the birds quieter through it
//   bike     air rush, tyres on whatever is under them (tarmac, dirt,
//            gravel, mud, leaves, sand, snow, rock, boards, a ford's
//            water; tarmac hissing when it's wet), the chain, the freewheel ticking, gear shifts
//   game     menu blips, interval cues and the summit fanfare
//
// It runs at 22 050 Hz in blocks of 32 frames, with filters and envelopes
// updated once a block, so it costs well under 1% of one core of an old
// laptop (the tests measure it).
#pragma once
#include <cstdint>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

#include "soundscape.h"

namespace sfx {

constexpr int kRate = 22050;
constexpr int kBlock = 32;

enum class Cue {
  UiMove,        // a menu cursor move
  UiSelect,      // Enter, a click
  UiBack,        // Esc
  UiToggle,      // a value changed with Left/Right
  Countdown,     // 3, 2, 1 before an effort starts
  EffortStart,   // go
  EndCountdown,  // 3, 2, 1 before an effort ends
  EffortEnd,     // recover
  EffortChange,  // a new target inside an effort (over-unders)
  Summit,        // a fanfare
  StageDone,     // off one diorama, on to the next
  RideEnd,       // the results screen
  Obstacle,      // the wheels thumping up onto something on a trail
  Harder,        // difficulty up
  Easier,        // difficulty down
};

// A recording decoded to kRate, interleaved stereo.
struct Recording {
  std::vector<int16_t> lr;
  int frames() const { return int(lr.size() / 2); }
};

// The recordings the engine can use, each assets/sounds/<recName()>.ogg.
enum class Rec {
  Bed,        // each biome's ambience loop, in BiomeId order (Bed + biome)
  Gull1 = 17, Gull2, Gull3,  // (Gull1 = kBiomeCount)
  UiMove, UiToggle, UiSelect, UiBack,
  EffortStart, EffortEnd, StageDone, Obstacle,
  // The place round the rider (soundscape.h), each a loop: water, and the
  // wind in the trees.
  Brook, River, Falls, Surf, Lake, Trees,
  // The rain (loops too): falling on open ground, on the leaves overhead
  // and the undergrowth, and the trees dripping once it has passed.
  Rain, RainLeaves, RainDrips,
  // The tyres: loops for the ground they roll on, and banks of short
  // grains to scatter over them (a squelch, a crackle of leaves, a crunch
  // of snow, each grain kGrainSecs long), and the freehub's clicks.
  TyreDirt, TyreGravel, TyreFord, GrainMud, GrainLeaves, GrainSnow, HubClicks,
  // The animals the rider sees (fauna.h), each heard from where it is.
  CallCrow, CallRaven, CallBuzzard, CallPheasant, CallWings, CallWings2, CallHeron, CallMacaw, CallRoedeer,
  CallGuineafowl, CallBlackbird, CallChough,
  Count
};
// How long each grain of a grain bank is: the file is grains end to end.
float grainSecs(Rec r);
constexpr int kBedCount = int(Rec::Gull1);
const char* recName(Rec r);
inline Rec bedRec(int biome) { return Rec(int(Rec::Bed) + biome); }

// What the world is doing, set once a frame.
struct Scene {
  int biome = 0;          // BiomeId as an int (course.h)
  bool riding = false;    // false in the menus: no bike, ambience a little quieter
  bool paused = false;
  bool mtb = false;       // knobbly tyres on dirt, a 1x drivetrain and a loud hub
  float speed = 0;        // m/s
  float cadence = 0;      // rpm, 0 freewheeling
  float power = 0;        // W
  float grade = 0;        // percent
  // Where they are (soundscape.h): water about, the trees, open ground, and
  // what the tyres are on. Default: nowhere in particular, on tarmac.
  PlaceSound place;
  // The weather (weather.h): the rain falling now, 1 a shower at its
  // heaviest, and how wet everything is.
  float rain = 0, wet = 0;
  // The one wind (wind.h): the gust at the rider, 0..1 (below 0: none
  // given, it gusts by itself), and its strength of the place's usual.
  float gust = -1, blows = 1;
};

// Volumes 0..1. Muted fades everything out without losing the levels.
struct Mix {
  float master = 0.8f, ambient = 0.8f, bike = 0.8f, game = 0.8f;
  bool muted = false;
};

// A virtual drivetrain: which cog the rider would be in for this speed and
// cadence, shifting one cog at a time, with some hysteresis and never
// faster than twice a second, so a shift is a real event to hear.
struct Gears {
  bool mtb = false;
  int cog = 5;       // index into cogs()
  bool bigRing = true;  // road: the 50 or the 34
  float since = 9;   // seconds since the last shift
  const std::vector<int>& cogs() const;
  int ring() const { return mtb ? 32 : bigRing ? 50 : 34; }
  // +1 shifted to a smaller cog (harder), -1 bigger, 2 the front ring, 0 none.
  int update(float speed, float cadence, float dt);
};

// Which interval cues the rider is due, from where they are on the stage:
// a countdown in the last three seconds before an effort starts or ends,
// then the start or end itself, and a ping when an effort's target changes.
struct CueTracker {
  int seg = -1;            // segment index last update
  bool inEffort = false;   // kept across stages
  float lastTarget = 0;
  int lastCount = 0;       // the countdown number last sounded
  void newStage() { seg = -1; lastCount = 0; }
  // `efforts`/`targets`/`ends`: the stage's segments' effort flags, power
  // targets and end distances. Appends cues to `out`.
  void update(const std::vector<bool>& efforts, const std::vector<float>& targets, const std::vector<float>& ends,
              float s, float speed, std::vector<Cue>& out);
};

class Engine {
 public:
  explicit Engine(uint32_t seed = 1);
  ~Engine();
  Engine(const Engine&) = delete;
  Engine& operator=(const Engine&) = delete;

  // Any thread.
  void setScene(const Scene& s);
  void setMix(const Mix& m);
  void cue(Cue c);
  // A recording heard once from somewhere: gain 0..1, pan -1 (left) .. 1,
  // rate (pitch) about 1. On the ambience's bus (an animal's call).
  void callAt(Rec r, float gain, float pan, float rate = 1);
  // Hand over a recording (from a loading thread, say); it is used from the
  // next render on. Null takes it away again.
  void setRecording(Rec r, std::shared_ptr<const Recording> rec);

  // The audio thread: `frames` interleaved stereo frames into lr, -1..1.
  void render(float* lr, int frames);

  // For the tests.
  int shifts() const { return shifts_; }
  int voicesActive() const;
  int freewheelClicks() const { return clicks_; }
  int grainsPlayed() const { return grains_; }

  struct State;  // the DSP state, only touched by render()

 private:
  std::mutex m_;
  Scene scene_;
  Mix mix_;
  std::vector<Cue> pending_;
  struct Heard {
    Rec r;
    float gain, pan, rate;
  };
  std::vector<Heard> calls_;
  std::vector<std::pair<Rec, std::shared_ptr<const Recording>>> recs_;
  State* st_;
  int shifts_ = 0, clicks_ = 0, grains_ = 0;
};

}  // namespace sfx
