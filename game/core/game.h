// The game for phase 1, on any host: the ride screen over a ride going on
// behind it, then the ride with its HUD, gears, pause and camera, and back.
// All of it is driven by actions (input.h) and drawn through the
// renderer's DrawFn and the 2D list, so it runs and is tested headless on
// Linux as well as on the desktop and the Xbox.
//
// The trainer is the fake one for now; the real one through the bridge
// comes with G6. Results, profiles and the rest of the menus come with
// phase 2.
#pragma once
#include <memory>
#include <mutex>
#include <string>
#include <thread>

#include "hud.h"
#include "input.h"
#include "profile.h"
#include "ride_log.h"
#include "ride_menu.h"
#include "control.h"
#include "ftms.h"
#include "obstacle.h"
#include "stage_demo.h"
#include "strava_connect.h"
#include "strava_queue.h"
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
  bool init(Quality quality, std::string* err);
  // One frame's actions and dt seconds of riding.
  void update(Input& in, float dt);
  // The 3D frame for a w x h picture, and its meshes, pass by pass.
  StageShot shot(int w, int h);
  void draw(const StageShot& sh, SceneSink& out, Pass pass, const Matrix& viewProj, const Matrix& camViewProj);
  // The 2D: the menu, or the HUD (call after ui2d::begin).
  void drawUi();

  // Results: the ride's over, its numbers on show (and, when the profile
  // uploads, the question of whether this one goes to Strava).
  // Strava: connecting the profile to Strava, and its uploads (game_strava.cpp).
  enum class State { Menu, Loading, Riding, Results, Strava };
  State state() const { return state_; }
  bool paused() const { return world_.paused; }
  int gear() const { return gear_; }
  GameDisplay display() const;
  // What the bridge's screen shows when not riding (once a frame, after
  // drawUi): the ride screen's cards and settings, or the pause menu.
  // Touches on it come back through Input::menuTap.
  GameMenu handlebarMenu();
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
  // ---- Strava (game_strava.cpp) ----
  // A form the rider sent from the bridge's web pages (Trainer Link FORM:
  // tl_form_kind and its fields). Any thread; handled on the next update.
  void bridgeForm(int kind, std::vector<std::string> fields);
  // The bridge's address on the home network, once a frame from the host
  // ("" while there's no bridge): its setup page, and where a Strava
  // sign-in ends.
  void setBridgeAddress(const std::string& ip) { bridgeIp_ = ip; }
  void openStrava();  // the Strava screen (Y on the ride screen, or the bridge's Strava card)
  StravaQueue& stravaQueue() { return strava_; }
  StravaConnect& stravaConnect() { return connect_; }
  // The ride just ended, while State::Results shows it.
  const RideSummary& results() const { return result_; }
  // Treat the ride as a real trainer's (tests: the fake trainer's rides
  // never go to Strava).
  void countAsReal() { fakeSeconds_ = 0, forceReal_ = true; }
  // Ride the --shot stage straight away (the hosts' screenshots).
  bool rideDemo(const DemoOptions& o, std::string* err);

 private:
  Profiles profiles_;
  Hud hud_;
  std::unique_ptr<RideMenu> menu_;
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
  RideSummary result_;
  bool kept_ = false;     // filed in the profile's rides
  int stravaAsk_ = 0;     // 0 no question, 1 asking, 2 yes (queued), 3 no
  bool stravaQueued_ = false;
  void resultsTouches(const Input& in);
  // Strava (game_strava.cpp).
  StravaQueue strava_;
  StravaConnect connect_;
  std::mutex formsMutex_;
  std::vector<std::pair<int, std::vector<std::string>>> forms_;  // from the bridge's thread
  std::string bridgeIp_;
  int stravaRow_ = 0;
  void stravaUpdate();               // every frame, whatever the state: forms, the queue, a sign-in
  void stravaTouches(const Input& in);
  void drawStrava();
  GameMenu stravaMenu() const;
  std::vector<std::pair<std::string, std::string>> stravaRows() const;
  void stravaRow(int row);           // A on a row

  void drawResults();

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

  bool buildBackdrop(std::string* err);
  void rideKeys(Input& in, float dt);
  void endRide();
  void backToMenu();
  Profile& profile() { return profiles_.list[size_t(profiles_.last)]; }
};
