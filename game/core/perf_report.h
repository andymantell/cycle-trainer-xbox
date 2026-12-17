// The performance report: every frame of a scenery tour or a ride timed
// in detail (CPU update and render, the GPU pass by pass, draws,
// triangles, memory), summed up place by place, with the frames that
// stalled and where the rider was. At the end it goes to the handlebar
// bridge (perf_share.h), which serves it on the home network at /perf so
// it can be fetched without copying files off the Xbox, and it is saved
// as perf-report.txt beside the profiles.
//
// Plain logic and text, no window or GPU: the hosts fill in the samples.
#pragma once
#include <string>
#include <vector>

// The GPU's passes, as the renderer times them (renderer.h GpuTimes).
enum PerfPass { kPerfShadow, kPerfScene, kPerfAo, kPerfBlur, kPerfComposite, kPerfUi, kPerfGpuTotal, kPerfPasses };
const char* perfPassName(int pass);  // "shadow", "scene", "ao+taa", ...

// One frame. Below 0 means not measured.
struct PerfSample {
  float frameMs = 0;         // start of one frame to the start of the next
  float cpuUpdateMs = -1;    // the game's update (input, riding, the stage)
  float cpuRenderMs = -1;    // recording and submitting the frame, waits included
  float waitMs = -1;         // of that, waiting for the GPU and for vsync
  float drawMs = -1;         // of that, in the game's drawing (the scene and shadow passes' draw calls)
  float gpu[kPerfPasses] = {-1, -1, -1, -1, -1, -1, -1};  // the last finished frame's
  // Parts of the update (below 0: not known): streaming near scenery up to
  // the GPU, sending the next stage up, particles, the wake and tyre tracks;
  // and whether the next stage was being built on the worker threads.
  float updStreamMs = -1, updAheadMs = -1, updParticlesMs = -1, updWakeMs = -1;
  long updStreamVerts = 0;
  bool building = false;
  // Meshes sent to the GPU on the main thread (in all of the frame): how
  // many, and the time packing them and making their buffers.
  int uploads = 0;
  float uploadPackMs = 0, uploadBufferMs = 0;
  int shadowDraws = 0, sceneDraws = 0;
  long shadowTris = 0, sceneTris = 0;
  float resScale = 1;        // dynamic resolution, 1 = full
  float appMemMB = -1;       // the app's memory in use
  float gpuMemMB = -1;       // video memory in use
};

// What the frames were drawn on and with.
struct PerfSetup {
  std::string version;   // the build (trainerVersion())
  std::string host;      // "Xbox (UWP)", "Windows desktop"
  std::string adapter;   // the GPU's name
  bool warp = false;     // software rendering
  int width = 0, height = 0, msaa = 1, refreshHz = 60;
  std::string quality;   // "High"
  std::string materials; // "loaded", or why not
  std::string pipeline;  // how the frame is drawn: "async compute on"
  float appMemLimitMB = -1, gpuBudgetMB = -1;  // below 0: not known
};

class PerfRecorder {
 public:
  // A new report: what it is ("Scenery tour", "Ride: Rolling hills") and
  // its start (unix seconds, for its id and date).
  void start(const std::string& kind, long startTime);
  bool started() const { return started_; }
  void setSetup(const PerfSetup& s) { setup_ = s; }
  // Where the frames that follow are: a tour stop, a ride's stage. A new
  // label starts a section; a section also closes after splitSeconds of
  // frames (a long ride reads minute by minute), 0 never.
  void section(const std::string& label, float splitSeconds = 0);
  // A frame, in the section, with where the rider is (for stalls).
  void add(const PerfSample& s, const std::string& where);
  // A note for the report ("stage built in 2.1 s").
  void note(const std::string& line);
  int frames() const { return frames_; }
  long startTime() const { return startTime_; }
  const std::string& kind() const { return kind_; }

  // The report. finished: false if it was ended part way.
  std::string text(bool finished) const;

  struct Stall {
    float at = 0;  // seconds of timed frames before it
    std::string section, where;
    PerfSample s;
  };
  static constexpr int kMaxStalls = 150;  // listed; all are counted

 private:
  struct Section {
    std::string label;
    float seconds = 0;
    std::vector<float> frame, gpuTotal, cpuUpdate, cpuRender;
    double wait = 0;
    int waitN = 0;
    double gpu[kPerfPasses] = {};
    int gpuN = 0;
    double shadowDraws = 0, sceneDraws = 0, shadowTris = 0, sceneTris = 0, scale = 0;
    float minScale = 1;
    float appMem = -1, gpuMem = -1;  // peaks
    int vblanks[3] = {};             // frames shown for 1, 2, 3+ refreshes
    double upd[4] = {}, updVerts = 0; // stream, ahead, particles, wake (sums)
    int updN = 0, buildingN = 0;
    double uploads = 0, uploadPack = 0, uploadBuffer = 0;
  };
  bool started_ = false;
  std::string kind_;
  long startTime_ = 0;
  PerfSetup setup_;
  std::vector<Section> sections_;
  std::string label_;
  float split_ = 0;
  int part_ = 0;
  int frames_ = 0;
  float clock_ = 0;
  std::vector<float> recent_;  // the last frames, for what a stall is
  std::vector<Stall> stalls_;
  int stallCount_ = 0;
  std::vector<std::string> notes_;
};

// A time as "12:03.2" (minutes, seconds).
std::string perfClock(float seconds);
