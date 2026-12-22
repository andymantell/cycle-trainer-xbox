// The game for phase 1, on any host: the ride screen over a ride going on
// behind it, then the ride with its HUD, gears, pause and camera, and back.
// All of it is driven by actions (input.h) and drawn through the
// renderer's DrawFn and the 2D list, so it runs and is tested headless on
// Linux as well as on the desktop and the Xbox.
//
// The trainer is the fake one for now; the real one through the bridge
// comes with G6.
#pragma once
#include <memory>
#include <string>
#include <thread>

#include "bests.h"
#include "ghost.h"
#include "guidance.h"
#include "history.h"
#include "hr_zones.h"
#include "hud.h"
#include "input.h"
#include "profile.h"
#include "ride_log.h"
#include "results.h"
#include "ride_menu.h"
#include "riders.h"
#include "perf_report.h"
#include "perf_share.h"
#include "ride_share.h"
#include "control.h"
#include "ftms.h"
#include "obstacle.h"
#include "stage_demo.h"
#include "synth.h"

// What the handlebar bridge's screen shows (Trainer Link's DISPLAY).
struct GameDisplay {
  enum Screen { Menu = 0, Riding = 1, Paused = 2, Finished = 3 } screen = Menu;
  int gear = 0, gearCount = 0;  // 0: no virtual gears
  int mode = 0;                 // 0 hills, 1 ERG, 2 fixed resistance
  int targetWatts = 0;          // 0: none
  float grade = 0;              // %
  float elapsed = 0, distance = 0;  // s, m
};

class TrainerGame {
 public:
  TrainerGame();
  ~TrainerGame();
  // Profiles from saveRoot(), the font, and the ride behind the menu.
  // backdrop false: no ride behind the menu yet (a start straight into a
  // ride, rideDemo); buildBackdrop makes it if the menu is wanted after all.
  bool init(Quality quality, std::string* err, bool backdrop = true);
  bool buildBackdrop(std::string* err);
  // The same behind the menu while it's in use: the menu comes up without
  // it, and update() puts it in place once it's built, and once the host
  // has set worldReady (its renderer can draw a world). Till worldUp()
  // there is no 3D frame to draw (shot, draw); the menu's 2D goes over
  // drawMenuLand (title_card.h). Picking a ride first calls it off.
  void beginBackdrop();
  bool worldReady = false;
  bool worldUp() const { return world_.hasStage() && warmLeft_ <= 0; }
  // One frame's actions and dt seconds of riding.
  void update(Input& in, float dt);
  // The 3D frame for a w x h picture, and its meshes, pass by pass.
  StageShot shot(int w, int h);
  void draw(const StageShot& sh, SceneSink& out, Pass pass, const Matrix& viewProj, const Matrix& camViewProj);
  // The 2D: the menu, or the HUD (call after ui2d::begin).
  void drawUi();

  // Results: the ride's over, its numbers on show (and, with the handlebar
  // bridge connected, the question of whether this one goes to Strava: a
  // yes sends it to the bridge for the phone, see ride_share.h).
  enum class State { Menu, Loading, Riding, Results };
  State state() const { return state_; }
  bool paused() const { return world_.paused; }
  int gear() const { return gear_; }
  GameDisplay display() const;
  // What the bridge's screen shows when not riding (once a frame, after
  // drawUi): the ride screen's cards and settings, or the pause menu.
  // Touches on it come back through Input::menuTap.
  GameMenu handlebarMenu();
  // The choice of ways the bridge's arrows are for, while riding up to one
  // (once a frame). Touches on them come back through Input::choiceTap.
  GameChoice handlebarChoice() const;
  // The game's sound (synth.h), fed each update; the host plays it
  // (render() on its audio thread). Until loadSounds() has the recordings
  // in, their parts are made in code.
  sfx::Engine& sound() { return *sound_; }
  void loadSounds();  // on a thread of its own
  // The real trainer (through the bridge), once the host has one. The
  // game rides it whenever it is live, sends it the road, the workout's
  // power or the resistance, and rides the fake one until it has been
  // seen (control.h, powerSource).
  void setTrainer(FtmsTrainer* hub) { hub_ = hub; }
  PowerSource powerSource() const { return source_; }
  Hud& hud() { return hud_; }
  // Where the ride is, for the timings readout: "Canyon, stage 2, 3.42 km".
  std::string where() const;
  StageDemo& world() { return world_; }
  // Start a ride of this card's spec (from the next update).
  void startRide(const WorkoutSpec& spec, int card);
  // Pause the ride, if there is one going (the app is being suspended).
  void pauseRide() {
    if (state_ == State::Riding) world_.paused = true;
  }
  Profiles& profiles() { return profiles_; }
  // The ride just ended, while State::Results shows it.
  const RideSummary& results() const { return result_; }
  // The handlebar bridge's address while it's connected, else "" (the
  // hosts, every frame): where a ride for Strava goes.
  void setBridgeAddress(const std::string& ip) { bridgeIp_ = ip; }
  // The ride's picture for the phone: while picturing(), this frame is the
  // picture (the scene in focus, the ride's card over it; the hosts leave
  // off their own lines). When shotWanted() names a file, the host saves
  // this frame there (a JPEG) and says how that went with shotTaken. A
  // host that never does: the ride goes without a picture after a moment.
  bool picturing() const { return shotFrames_ >= 0; }
  // Bird mode (--bird-mode on): the host draws nothing over the picture either.
  bool birdMode() const { return state_ == State::Riding && world_.birdMode(); }
  std::string shotWanted() const { return shotFrames_ >= kShotSettle ? shotPath_ : std::string(); }
  void shotTaken(bool ok);
  const RideShare& share() const { return share_; }
  // Treat the ride as a real trainer's (tests: the fake trainer's rides
  // never go to Strava).
  void countAsReal() { fakeSeconds_ = 0, forceReal_ = true; }
  // The host's timing of the frame just drawn (gpuMs below 0: not
  // measured), for the scenery tour's report.
  void frameTimed(float frameMs, float gpuMs) { world_.tourFrame(frameMs, gpuMs); }
  // The host's full timing of the frame just drawn (perf_report.h): the
  // tour's timings as frameTimed, and every riding frame of a tour or a
  // ride into the performance report that goes to the bridge at the end.
  void framePerf(const PerfSample& s);
  // What the frames are drawn on (the host's, once at start; the game
  // fills in the version and quality).
  void setPerfSetup(const PerfSetup& s) { perfSetup_ = s; }
  const PerfRecorder& perf() const { return perf_; }
  const PerfShare& perfShare() const { return perfShare_; }
  // The last report's text ("" before the first), as saved in perf-report.txt.
  const std::string& lastPerfReport() const { return perfText_; }
  bool touring() const { return touring_; }
  Profile& profile() { return profiles_.list[size_t(profiles_.last)]; }  // who's riding
  std::string rideName() const;
  // Over a named route's finish, or today's 15 minutes done.
  bool finished() const { return finished_; }
  // The menus: who's riding, their rides so far, or the ride screen.
  enum class Screen { Rides, Riders, History };
  Screen screen() const { return screen_; }
  // What the results screen says, and the ghost ridden against ("" key and
  // empty when there's none).
  const RideResults& shown() const { return shown_; }
  const GhostTrace& ghost() const { return ghost_; }
  size_t placesPassed() const { return placeNext_; }  // on this stage
  float sectionTime() const { return sectionTime_; }
  // The GPU probe (gpu_probe.h) is done: its report into gpu-probe.txt
  // beside the profiles and, with the bridge connected, to the bridge for
  // /perf as the performance reports go. Returns the text.
  // With more places to probe (DemoOptions::probe "a;b"), the next one is
  // built and probed, and the report saved so far; the bridge gets the whole
  // report at the end.
  std::string finishProbe();
  // Ride the --shot stage straight away (the hosts' screenshots).
  bool rideDemo(const DemoOptions& o, std::string* err);
  // Another of the menu's screens (--screen places|routes|riders), for its picture, with the
  // backdrop built if init was told to leave it. False if there's no such screen.
  bool openPage(const std::string& page);

 private:
  Profiles profiles_;
  Hud hud_;
  std::unique_ptr<RideMenu> menu_;
  std::unique_ptr<RidersScreen> riders_;
  std::unique_ptr<HistoryScreen> history_;
  Screen screen_ = Screen::Rides;
  void openRiders();
  void drawMenus();
  StageDemo world_;  // the ride: behind the menu, or the rider's own
  Quality quality_ = Quality::Medium;
  State state_ = State::Menu;
  MenuResult pending_;  // what Loading is about to build
  WorkoutSpec spec_;
  int card_ = 0;
  int gear_ = 0;  // virtual gear, 1..kGears; 0 off (not a hills ride)
  bool confirmEnd_ = false;
  // Inspecting: the ride held while the d-pad moves the rider along the
  // road (up on, down back) faster the longer it's held; A rides on.
  bool inspecting_ = false;
  float scrubHeld_ = 0;
  int scrubDir_ = 0;
  int wayTold_ = -1, wayStage_ = -1, forkTold_ = -1;  // the last choice of line pointed out, and on which stage
  bool wayKey_ = false;               // left or right is held from choosing one: not looking round
  float warmLeft_ = 0;  // seconds of the backdrop's warm-up ride still to do (beginBackdrop)
  GameChoice choice_;       // as last offered (rideKeys)
  int choiceKey_ = -1;      // which choice it is, so it's known when to change its id
  float choiceStays_ = 0;   // seconds a fork's arrows stay up once one is picked, to show it was
  int loadingFrames_ = 0;
  std::string lastRide_;  // said on the ride screen after a ride
  const Input* menuInput_ = nullptr;  // this frame's, for the menu as it draws
  std::vector<MenuEvent> touches_;    // this frame's, for the menu showing
  int barId_ = 0, barKey_ = -1;       // the handlebar menu last given out

  void pauseTouches();

  // The ride's record (ride_log.h), and what became of it at the end.
  RideLog log_;
  float fakeSeconds_ = 0;  // riding the fake trainer: not a real ride
  bool forceReal_ = false;
  bool logging_ = false;
  // The places a named route passes, and whether its finish (or the end of
  // today's trail) has gone by.
  void alongTheWay();
  int placeStage_ = -1;
  size_t section_ = 0;     // the next of the stage's named sections, or the one being ridden
  float sectionTime_ = -1;  // the last one ridden from end to end, seconds
  float sectionFrom_ = -1;  // the ride's time as it began; below 0: not on it
  int kindStage_ = -1;  // the stage whose kind of trail has been said (trail_character.h)
  size_t placeNext_ = 0;
  bool finished_ = false;
  RideSummary result_;
  bool kept_ = false;     // filed in the profile's rides
  int stravaAsk_ = 0;     // 0 no question, 1 asking, 2 yes (sent to the bridge), 3 no, 4 yes and seen
  // Rides that count: what this one is ridden against (the rider's bests
  // and their fastest ride of this road), the climbs timed so far, and
  // what the results say.
  RideResults shown_;
  Bests bests_;
  GhostTrace ghost_;
  Pacer pacer_;  // the dog or cat, running it
  std::string routeKey_;
  std::vector<ClimbTime> climbs_;
  float climbStart_ = -1, climbFrom_ = -1;  // where this stage's timed climb starts (m), and when they got there (s)
  bool moved_ = false;  // looked along the road from the d-pad: no times or ghost from this ride
  void startCounting(const WorkoutSpec& road);
  bool addClimb(ClimbTime t, NewBest* nb);
  void countRide(RideSummary& sum, bool keep);
  bool feelAsked() const { return stravaAsk_ != 1 && stravaAsk_ != 2 && kept_; }
  void keepFeel();
  void drawGhostChip();
  // The HUD's prompts (guidance.h, hr_zones.h).
  PowerAverage power3s_;
  StepTimer stepTimer_;
  CadenceHint cadenceHint_;
  DrinkPrompt drink_;
  HrZoneTracker hrZones_;
  void guideRider(float dt);
  void resultsTouches(const Input& in);
  void drawResults();
  void drawPictureCard();
  void drawShareCode();
  // Sharing the ride with the phone through the bridge.
  std::string bridgeIp_, shareIp_;
  RideShare share_;
  static constexpr int kShotSettle = 4;   // frames in focus before the picture's taken
  static constexpr int kShotGiveUp = 45;  // frames to wait for a host to take it
  int shotFrames_ = -1;                   // picturing: frames so far; -1 not
  std::string shotPath_;
  void sendRide(bool withPicture);

  // The scenery tour (tour.h): ridden on the fake trainer, not logged.
  bool touring_ = false;
  int tourShown_ = -1;           // the stop the caption is for
  std::vector<std::string> tourReport_;  // once it's over, for Results
  bool tourSaved_ = false;
  void endTour();
  void drawTourReport();

  // The performance report (perf_report.h) of the tour or ride going on,
  // and its sending to the bridge once it's over.
  PerfRecorder perf_;
  PerfSetup perfSetup_;
  PerfShare perfShare_;
  std::string perfText_;
  std::string probeReport_;  // the GPU probe's places so far (finishProbe)
  int places_ = 0;
  int perfStage_ = -1;  // the stage the last timed frame was on
  void startPerf(const std::string& kind);
  void finishPerf(bool finished);

  // The real trainer.
  struct Silent : Trainer {
    std::string name() const override { return "no trainer"; }
    float watts(const Course&, const Ride&) override { return 0; }
  } silent_;
  FtmsTrainer* hub_ = nullptr;
  bool hubLive_ = false, hubSeen_ = false, haveSent_ = false;
  TrainerAsk sent_;
  PowerSource source_ = PowerSource::Fake;
  void talkToTrainer();

  // Sound.
  std::unique_ptr<sfx::Engine> sound_;
  std::thread soundLoader_;
  sfx::Mix mix_;
  sfx::CueTracker cueTracker_;
  ObstacleWatch obstacles_;
  int soundStage_ = -1;      // the stage the cues are for
  bool summitHeard_ = false;
  void playSound(const Input& in, State was, bool wasPaused, int wasGear, bool wasConfirm);
  void stageCues();

  void rideKeys(Input& in, float dt);
  void endRide();
  void backToMenu();
};
