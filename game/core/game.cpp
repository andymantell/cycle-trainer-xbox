#include "game.h"
#include "trail_character.h"
#include "load_log.h"

#include <cstring>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>

#include "biome.h"
#include "control.h"
#include "feel.h"
#include "ftp.h"
#include "guidance.h"
#include "hr_zones.h"
#include "legible.h"
#include "line_choice.h"
#include "paths.h"
#include "qrcodegen.hpp"
#include "rewards.h"
#include "ride_keep.h"
#include "route.h"
#include "sound.h"
#include "sound_settings.h"
#include "tour.h"
#include "training.h"
#include "units.h"

TrainerGame::TrainerGame() : sound_(std::make_unique<sfx::Engine>(uint32_t(std::rand()))) {}
TrainerGame::~TrainerGame() {
  if (soundLoader_.joinable()) soundLoader_.join();
}

void TrainerGame::loadSounds() {
  if (soundLoader_.joinable()) return;
  soundLoader_ = std::thread([e = sound_.get()] {
    LoadTimer t("sound recordings (own thread)");
    int n = sound::loadRecordings(*e, dataRoot() + "/assets/sounds");
    std::printf("sound: %d recordings loaded\n", n);
  });
}

namespace {
std::string watts(float w) { return std::to_string(int(std::lround(w))) + " W"; }
}  // namespace

bool TrainerGame::init(Quality quality, std::string* err, bool backdrop) {
  quality_ = quality;
  loadMark("game start");
  profiles_.load();
  if (profiles_.list.empty()) profiles_.list.push_back(Profile{});
  profiles_.last = std::clamp(profiles_.last, 0, int(profiles_.list.size()) - 1);
  // Rides a run never got to end (a crash, the console turned off): filed now.
  if (int n = recoverRides(profiles_)) std::printf("rides: %d picked up from their journals\n", n);
  hud_.load();
  mix_ = loadSoundSettings(saveRoot());
  sound_->setMix(mix_);
  menu_ = std::make_unique<RideMenu>(profiles_, hud_);
  riders_ = std::make_unique<RidersScreen>(profiles_, hud_);
  history_ = std::make_unique<HistoryScreen>(hud_);
  menu_->open();
  if (profiles_.list.size() > 1) openRiders();  // a household: ask who it is
  loadMark("profiles, HUD, menu");
  if (!backdrop) return true;  // (a ride straight away: rideDemo builds the world)
  const bool ok = buildBackdrop(err);
  loadMark("menu's backdrop ride");
  return ok;
}

// Behind the ride screen: a ride going on by itself, from the chase camera
// (out of focus, see shot()).
static WorkoutSpec backdropSpec() {
  WorkoutSpec spec = defaultSpec(Mode::Rolling);
  spec.seed = 7;
  return spec;
}
constexpr float kBackdropWatts = 180, kBackdropWarm = 20;

void TrainerGame::beginBackdrop() {
  world_.friendKind = CompanionKind::None;
  world_.beginBehind(backdropSpec(), false, quality_, ShotView::Chase);
}

bool TrainerGame::buildBackdrop(std::string* err) {
  const WorkoutSpec spec = backdropSpec();
  warmLeft_ = 0;
  world_.friendKind = CompanionKind::None;
  if (!world_.build(spec, false, quality_, ShotView::Chase, err)) return false;
  world_.loop = true;
  world_.trainer().target = kBackdropWatts;
  world_.warmUp(kBackdropWarm);
  return true;
}

void TrainerGame::startRide(const WorkoutSpec& spec, int card) {
  pending_ = MenuResult{};
  pending_.start = true;
  pending_.spec = spec;
  pending_.card = card;
  warmLeft_ = 0;
  state_ = State::Loading;
  loadingFrames_ = 0;
}

bool TrainerGame::rideDemo(const DemoOptions& o, std::string* err) {
  if (!o.probe.empty()) {  // (a new probe: no earlier run's report to be mistaken for its own)
    std::remove((saveRoot() + "/gpu-probe.txt").c_str());
    std::remove((saveRoot() + "/gpu-probe-part.txt").c_str());
    probeReport_.clear(), places_ = 0;
  }
  if (!world_.build(o, err)) return false;
  world_.loop = !world_.tour().on;  // (--mode tour: the scenery tour, from its first stop)
  touring_ = world_.tour().on, tourShown_ = -1;
  spec_ = defaultSpec(Mode::Climb);
  spec_.ftp = profile().ftp;
  card_ = 0;
  gear_ = kNeutralGear;
  if (touring_) {  // as from the ride screen: timed into perf-report.txt
    tourReport_.clear();
    startPerf("Scenery tour");
    gear_ = 0;
  }
  confirmEnd_ = false;
  state_ = State::Riding;
  return true;
}

bool TrainerGame::openPage(const std::string& page) {
  const bool riders = page == "riders", routes = page == "routes";
  if (!riders && !routes && page != "places") return false;
  // (A host started for something other than the menu hasn't built what's behind it: init's backdrop.)
  std::string err;
  if (!world_.hasStage() && !world_.behind() && !buildBackdrop(&err)) std::fprintf(stderr, "backdrop: %s\n", err.c_str());
  state_ = State::Menu;
  if (riders) return openRiders(), true;
  screen_ = Screen::Rides;  // (a household starts at who's riding)
  menu_->openScenery(routes);
  return true;
}

void TrainerGame::update(Input& in, float dt) {
  const State was = state_;
  const bool wasPaused = world_.paused, wasConfirm = confirmEnd_;
  const int wasGear = gear_;
  talkToTrainer();
  share_.poll();
  perfShare_.poll();
  // Touches on a menu the bridge no longer shows are stale (SPEC.md, INPUT).
  touches_.clear();
  for (const MenuEvent& e : in.menuEvents())
    if (barId_ != 0 && e.menu == barId_) touches_.push_back(e);
  switch (state_) {
    case State::Menu:
      if (world_.behind() && worldReady && world_.behindReady()) {
        std::string err;
        if (world_.finishBehind(&err)) {
          world_.loop = true;
          world_.trainer().target = kBackdropWatts;
          warmLeft_ = kBackdropWarm;
          loadMark("backdrop in place");
        } else {
          std::fprintf(stderr, "backdrop: %s\n", err.c_str());
        }
      } else if (warmLeft_ > 0) {
        // (The warm-up a little each frame, the menu carrying on over it.)
        world_.warmUp(0.5f);
        warmLeft_ -= 0.5f;
      } else if (world_.hasStage()) {
        world_.advance(dt);
      }
      menuInput_ = &in;  // the menu takes its actions as it draws (drawUi)
      break;
    case State::Loading: {
      // Draw "Building the ride" once before the wait.
      if (loadingFrames_++ < 1) break;
      if (!pending_.start) {  // a ride just ended: the backdrop behind the menu
        std::string err;
        if (worldReady) beginBackdrop();  // (the menu at once, that to follow)
        else if (!buildBackdrop(&err)) std::fprintf(stderr, "backdrop: %s\n", err.c_str());
        state_ = State::Menu;
        screen_ = Screen::Rides;
        menu_->open();
        break;
      }
      loadMark("ride chosen");
      spec_ = pending_.spec;
      card_ = pending_.card;
      Profile& p = profile();
      spec_.ftp = p.ftp;
      spec_.mass = p.mass();
      std::string err;
      CamMode cam = CamMode(std::clamp(p.camera, 0, kCamModes - 1));
      ShotView v = cam == CamMode::Cockpit ? ShotView::Cockpit : ShotView::Chase;
      if (card_ == kTourCard) {
        if (!world_.buildTour(quality_, v, &err)) {
          std::fprintf(stderr, "tour: %s\n", err.c_str());
          buildBackdrop(nullptr);
          state_ = State::Menu;
          break;
        }
        touring_ = true, tourShown_ = -1, tourReport_.clear();
        loadMark("tour ready");
        startPerf("Scenery tour");
        gear_ = 0;
        confirmEnd_ = false;
        state_ = State::Riding;
        break;
      }
      // (Today's trail is laid for its own rider, not this one, so it's the
      // same road for everyone; how fast they go along it is theirs.)
      WorkoutSpec road = spec_;
      if (card_ == kTodayCard) road.ftp = pending_.spec.ftp, road.mass = pending_.spec.mass;
      world_.jersey = p.jersey;
      world_.friendKind = CompanionKind(p.companion);
      if (!world_.build(road, card_ == kClassicCard, quality_, v, &err)) {
        std::fprintf(stderr, "ride: %s\n", err.c_str());
        buildBackdrop(nullptr);
        state_ = State::Menu;
        break;
      }
      loadMark("ride ready");
      world_.loop = false;
      world_.params().mass = spec_.mass;
      // The ground's drag, where there's no target power to hold (feel.h).
      if (!hasTargets(spec_.mode)) world_.feel = p.young() ? std::min(spec_.feel, int(kFeelGentle)) : spec_.feel;
      world_.trainer().target = std::max(120.0f, p.ftp * 0.8f);
      // Virtual gears on rides the trainer makes hills for (control.h).
      gear_ = spec_.control == 0 ? kNeutralGear : 0;
      confirmEnd_ = false;
      state_ = State::Riding;
      // The ride's record, written to disk as it goes in case it never ends
      // properly (recoverRides picks it up at the next start).
      if (p.id.empty()) profiles_.save();  // gives it an id for its ride folder
      placeStage_ = -1, kindStage_ = -1, wayStage_ = -1, forkTold_ = -1, placeNext_ = 0, finished_ = false;
      const std::string ride = rideName();
      log_.start(long(std::time(nullptr)), ride, p.ftp);
      if (!p.id.empty()) log_.journal(journalPath(profiles_, p));
      startCounting(road);
      logging_ = true;
      startPerf("Ride: " + ride);
      fakeSeconds_ = 0;
      forceReal_ = false;
      hud_.toast(ride, "LB and RB shift  \xC2\xB7  Menu pauses", 4);
      break;
    }
    case State::Riding:
      pauseTouches();
      if (state_ == State::Riding) rideKeys(in, dt);
      if (state_ == State::Riding && world_.wantsNextBirdStage()) {
        // Bird mode: on to the next place (built here, a pause while it is).
        std::string err;
        if (!world_.build(world_.nextBirdOptions(), &err)) std::fprintf(stderr, "bird mode: %s\n", err.c_str());
      }
      if (state_ == State::Riding && touring_) {
        world_.advance(dt);
        const StageDemo::Tour& t = world_.tour();
        if (t.done) endTour();
        else if (t.changed != tourShown_ && !t.stops.empty()) {
          tourShown_ = t.changed;
          hud_.toast(world_.tourLegName() + "  \xC2\xB7  " + t.stops[size_t(t.stop)].what,
                     "Leg " + std::to_string(world_.stageIndex() + 1) + " of " + std::to_string(tourLegs().size()) + ", stop " +
                         std::to_string(t.stop + 1) + " of " + std::to_string(t.stops.size()) +
                         "  \xC2\xB7  LB/RB: last/next   B: end",
                     kTourDwell);
        }
      } else if (state_ == State::Riding) {
        // The dog (or cat) keeps the pace of the rider's best (companion.h).
        const Ride& now = world_.ride();
        const float ahead = ghost_.empty() || moved_ || !logging_ ? -1 : pacer_.ahead(ghost_, now.distance, now.time);
        world_.bestAhead = ahead < 0 ? Companion::kNoPace : ahead;
        world_.advance(dt);
        if (!world_.paused && !confirmEnd_ && source_ == PowerSource::Fake && !forceReal_) fakeSeconds_ += dt, log_.markFake();
        if (logging_ && world_.hasStage()) {
          const Course& c = world_.stage().course;
          log_.update(world_.ride(), c.startElevation + c.heightAt(world_.ride().s));
        }
        alongTheWay();
        guideRider(dt);
      }
      break;
    case State::Results:
      world_.advance(dt);
      if (shotFrames_ >= 0 && ++shotFrames_ > kShotGiveUp) sendRide(false);  // no host took the picture
      if (shotFrames_ < 0) resultsTouches(in);
      break;
  }
  playSound(in, was, wasPaused, wasGear, wasConfirm);
}

// What this ride is called: on screen as it starts, and in its record.
std::string TrainerGame::rideName() const {
  if (card_ == kTodayCard) return "Today's trail";
  if (card_ == kClassicCard)
    if (const Route* r = findRoute(spec_.route)) return r->name;
  return spec_.mode == Mode::Climb ? "Big climb" : modeName(spec_.mode);
}

// A named route's places as the rider reaches them, and the end of the
// ride's plan: a route's finish, or the last of today's minutes. The road
// carries on after either.
void TrainerGame::alongTheWay() {
  if (!world_.hasStage() || world_.paused) return;
  const Course& c = world_.stage().course;
  const Ride& r = world_.ride();
  if (world_.stageIndex() != placeStage_) {
    placeStage_ = world_.stageIndex(), placeNext_ = 0, section_ = 0, sectionFrom_ = -1;
    climbStart_ = c.isClimb() ? climbStartAt(c) : -1, climbFrom_ = -1;
  }
  if (climbStart_ >= 0 && climbFrom_ < 0 && r.s >= climbStart_ && r.s < c.summitAt()) climbFrom_ = r.time;
  // What the trail is like, once under way on it.
  if (r.s >= 25 && kindStage_ != world_.stageIndex()) {
    kindStage_ = world_.stageIndex();
    const TrailCharacter kind = trailCharacter(c);
    if (r.s < 150 && kind != TrailCharacter::Mixed) hud_.toast(trailCharacterName(kind), c.obstacles.empty() ? "" : trailCharacterNote(kind), 5);
  }
  const auto& sections = c.plan.sections;
  if (section_ < sections.size()) {
    const TimedSection& q = sections[section_];
    const std::string key = sectionKey(c, q);
    if (inspecting_ && sectionFrom_ >= 0) sectionFrom_ = -1, section_++;  // (looked along from the d-pad: no longer a time)
    else if (sectionFrom_ < 0 && r.s >= q.from) {
      // (One come at from the middle, after a look round, isn't timed.)
      if (inspecting_ || r.s > q.from + 20) section_++;
      else {
        sectionFrom_ = r.time;
        const ClimbTime* best = bests_.climb(key);
        char b[96];
        std::snprintf(b, sizeof b, "Timed for %s%s%s", yardsText(q.to - q.from).c_str(), best ? "  \xC2\xB7  Your best is " : "", best ? shortTime(best->seconds).c_str() : "");
        hud_.toast(q.name, b, 5);
      }
    } else if (sectionFrom_ >= 0 && r.s >= q.to) {
      ClimbTime t;
      t.key = key, t.name = q.name, t.seconds = r.time - sectionFrom_;
      t.metres = std::max(0.0f, c.heightAt(q.to) - c.heightAt(q.from));
      const ClimbTime* best = bests_.climb(key);
      const std::string was = best ? shortTime(best->seconds) : "";
      NewBest nb;
      sectionTime_ = t.seconds;
      if (addClimb(t, &nb)) hud_.toast("New best: " + q.name, nb.now + ", was " + nb.was, 7);
      else hud_.toast(q.name + "  \xC2\xB7  " + shortTime(t.seconds), was.empty() ? "" : "Your best is " + was, 6);
      sectionFrom_ = -1, section_++;
    }
  }
  const auto& places = c.plan.places;
  while (placeNext_ < places.size() && r.s >= places[placeNext_].at) {
    const Place& pl = places[placeNext_++];
    if (r.s < pl.at + 80) hud_.toast(pl.name, pl.note, 5);  // (not one looked past from the d-pad)
  }
  if (finished_) return;
  const bool route = card_ == kClassicCard && c.plan.finish >= 0 && r.s >= c.plan.finish;
  if (!route && !(card_ == kTodayCard && r.time >= float(spec_.minutes * 60))) return;
  finished_ = true;
  char b[96];
  std::snprintf(b, sizeof b, "%s in %d:%02d  \xC2\xB7  Ride on, or B to end", milesText(r.distance).c_str(), int(r.time) / 60, int(r.time) % 60);
  std::string head = rideName() + (route ? ": you made it" : " done");
  if (route) {
    // Its time, kept as a climb's is: a personal best to beat.
    const Route* rt = findRoute(spec_.route);
    ClimbTime t;
    t.key = "route " + spec_.route;
    t.name = rideName();
    t.seconds = r.time;
    t.metres = rt ? rt->gain() : 0;
    if (rt && rt->divides()) {
      // (Each way round is a ride of its own.)
      const std::vector<int> legs = world_.legs();
      for (int l : legs) t.key += " " + std::to_string(l + 1);
      t.name += ", " + milesText(rt->length(legs));
      t.metres = rt->gain(legs);
    }
    NewBest nb;
    if (addClimb(t, &nb)) {
      head = "New best: " + rideName();
      std::snprintf(b, sizeof b, "%s, was %s  \xC2\xB7  Ride on, or B to end", nb.now.c_str(), nb.was.c_str());
    }
  }
  hud_.toast(head, b, 10);
  sound_->cue(sfx::Cue::Summit);
}

// While riding: gears, camera, difficulty, pause, and ending the ride.
void TrainerGame::rideKeys(Input& in, float dt) {
  if (confirmEnd_) {
    if (in.pressed(Action::Accept)) endRide();
    else if (in.pressed(Action::Back) || in.pressed(Action::Pause)) confirmEnd_ = false;
    return;
  }
  if (touring_) {
    // LB and RB step through the stops; B ends it (with its report so far).
    if (in.pressed(Action::ShiftUp)) world_.tourStep(1);
    if (in.pressed(Action::ShiftDown)) world_.tourStep(-1);
    if (in.pressed(Action::Back)) {
      world_.tourEnd();
      endTour();
      return;
    }
  }
  // Shifting: with virtual gears, a gear; the fake trainer pushes 10 W
  // more or less, as a rider would in a bigger gear (as cycle-trainer).
  int du = (in.pressed(Action::ShiftUp) ? 1 : 0) - (in.pressed(Action::ShiftDown) ? 1 : 0);
  // The d-pad: up and down move along the road to look at it (holding the
  // ride), left and right look round the rider; A rides on from there.
  const int along = (in.held(Action::Up) ? 1 : 0) - (in.held(Action::Down) ? 1 : 0);
  if (along != 0) {
    if (!inspecting_) hud_.toast("Inspecting", "D-pad: up and down move, left and right look round  \xC2\xB7  A rides on", 4);
    inspecting_ = true;
    world_.paused = true;
    // A walk to start with (3 m/s), up to 80 m/s after two seconds held.
    if (along != scrubDir_) scrubHeld_ = 0, scrubDir_ = along;  // turning round starts slow again
    scrubHeld_ += dt;
    moved_ = true;
    world_.scrub(float(along) * std::min(80.0f, 3.0f + 38.0f * scrubHeld_ * scrubHeld_) * dt);
  } else {
    scrubHeld_ = 0, scrubDir_ = 0;
  }
  const int round = (in.held(Action::Right) ? 1 : 0) - (in.held(Action::Left) ? 1 : 0);
  // Coming up to an obstacle with an easier way round (line_choice.h), left
  // and right pick the line instead: towards the way round to take it, the
  // other way for the main line.
  // The handlebar screen has an arrow for each way, and a touch on one is
  // the same as the key.
  bool offered = false;
  auto offer = [&](int which, int current, const std::string& title, const std::string& left, const std::string& right) {
    const int key = world_.stageIndex() * 1000 + which;
    if (key != choiceKey_) choiceKey_ = key, choice_.id = choice_.id % 255 + 1;
    choice_.open = offered = true;
    choice_.current = current;
    choice_.title = title, choice_.left = left, choice_.right = right;
    choiceStays_ = 0;
    int pick = (in.pressed(Action::Right) ? 1 : 0) - (in.pressed(Action::Left) ? 1 : 0);
    for (const ChoiceEvent& e : in.choiceEvents())
      if (e.choice == choice_.id) pick = e.side;
    return pick;
  };
  if (wayStage_ != world_.stageIndex()) wayStage_ = world_.stageIndex(), wayTold_ = -1;
  Stage& st = world_.stage();
  const int way = touring_ || inspecting_ || world_.paused ? -1 : wayAhead(st.road, world_.ride().s);
  if (way >= 0) {
    const Road::Way& w = st.road.ways[size_t(way)];
    const Obstacle& ob = st.course.obstacles[size_t(w.obstacle)];
    if (way != wayTold_) {
      wayTold_ = way;
      hud_.toast(std::string(obstacleName(ob.kind)) + " ahead", w.side > 0 ? "Right for the easier way round" : "Left for the easier way round", 4);
    }
    const int pick = offer(way, w.taken ? w.side : -w.side, std::string(obstacleName(ob.kind)) + " ahead",
                           w.side < 0 ? "Easier way" : "Main line", w.side < 0 ? "Main line" : "Easier way");
    if (pick != 0) {
      choice_.current = pick;
      wayKey_ = true;
      const bool easier = pick == w.side;
      takeWay(st.course, st.road, way, easier);
      hud_.toast(easier ? "The easier way round" : "The main line", obstacleName(ob.kind), 2);
    }
  }
  // And where the trail divides ahead (Curation::forks), which way to go.
  if (way < 0 && !touring_ && !inspecting_ && !world_.paused && world_.forkOpen()) {
    const Curation& plan = st.course.plan;
    auto on = [&](int side) {
      for (int i = 0; i < int(plan.forks.size()); i++)
        if (plan.forks[size_t(i)].side == side) return i;
      return -1;
    };
    const int l = on(-1), r = on(1);
    if (forkTold_ != world_.stageIndex() && l >= 0 && r >= 0) {
      forkTold_ = world_.stageIndex();
      hud_.toast(plan.junction + " ahead", "Left: " + plan.forks[size_t(l)].name + "  \xC2\xB7  Right: " + plan.forks[size_t(r)].name, 12);
    }
    // (Unless one is picked, the first is the one ridden.)
    const int pick = l < 0 || r < 0 ? (in.pressed(Action::Right) ? 1 : 0) - (in.pressed(Action::Left) ? 1 : 0)
                                    : offer(999, plan.forks[0].side, plan.junction + " ahead", plan.forks[size_t(l)].name, plan.forks[size_t(r)].name);
    if (const int i = pick != 0 ? on(pick) : -1; i >= 0) {
      wayKey_ = true;
      world_.pickFork(i);
      if (offered) choice_.current = pick, choiceStays_ = 1.5f;
      hud_.toast(plan.forks[size_t(i)].name, plan.forks[size_t(i)].note, 5);
    }
  }
  // A fork's choice is made once: its arrows stay up a moment to show which.
  if (!offered) choiceStays_ = std::max(0.0f, choiceStays_ - dt), choice_.open = choiceStays_ > 0;
  if (round == 0) wayKey_ = false;
  if (round != 0 && !wayKey_) world_.orbit = std::remainder(world_.orbit + float(round) * 90.0f * dt, 360.0f);
  if (inspecting_ && in.pressed(Action::Accept)) {
    inspecting_ = false;
    world_.paused = false;
    world_.orbit = 0;
  }
  if (touring_) du = 0;
  if (du != 0 && !world_.paused) {
    if (gear_ > 0) gear_ = std::clamp(gear_ + du, 1, kGears);
    FakeTrainer& f = world_.trainer();
    f.target = std::max(0.0f, f.target + 10.0f * float(du));
  }
  int dd = (in.pressed(Action::Harder) ? 1 : 0) - (in.pressed(Action::Easier) ? 1 : 0);
  if (dd != 0 && spec_.control == 0) {
    RideParams& rp = world_.params();
    int pct = std::clamp(int(std::lround(rp.difficulty * 10)) * 10 + dd * 10, 0, 150);
    rp.difficulty = float(pct) / 100.0f;
    hud_.toast("Difficulty " + std::to_string(pct) + "%",
               pct < 100 ? "Hills feel easier" : pct > 100 ? "Hills feel harder" : "Hills as they are", 2);
  }
  if (in.pressed(Action::Camera)) {
    world_.view = world_.view == ShotView::Chase ? ShotView::Cockpit : ShotView::Chase;
    CamMode m = world_.view == ShotView::Cockpit ? CamMode::Cockpit : CamMode::Chase;
    hud_.toast(std::string("Camera: ") + camName(m), "Y to switch", 2);
    profile().camera = int(m);
    profiles_.save();
  }
  // Pause toggles (the bridge's pause tap too).
  if (in.pressed(Action::Pause)) world_.paused = !world_.paused, inspecting_ = false;
  if (!touring_ && in.pressed(Action::Back)) {
    if (world_.ride().distance < 50) endRide();  // barely started: nothing to keep
    else confirmEnd_ = true;
  }
}

// Ride the real trainer while it's there, and tell it what the road (or
// the workout) asks for; as cycle-trainer's Game::talkToTrainer.
void TrainerGame::talkToTrainer() {
  if (hub_ && hub_->live() != hubLive_) {
    hubLive_ = !hubLive_;
    haveSent_ = false;
    if (hubLive_) hubSeen_ = true;
    if (hubLive_) hud_.toast(hub_->name() + " connected", "Pedal to ride", 3);
    else hud_.toast("Trainer disconnected", "No power until it's back", 4);
    std::printf("%s\n", hub_->status().c_str());
  }
  source_ = ::powerSource(hubLive_, hubSeen_);
  const bool riding = state_ == State::Riding;
  // The menu's backdrop rides itself; the rider's own ride rides the trainer.
  world_.source = !riding || touring_ || source_ == PowerSource::Fake ? nullptr
                  : source_ == PowerSource::Trainer   ? static_cast<Trainer*>(hub_)
                                                      : &silent_;
  if (!hubLive_) return;
  ControlInput ci;
  TrainerMode mode = TrainerMode(std::clamp(spec_.control, 0, 2));
  if (mode == TrainerMode::Erg && !hasTargets(spec_.mode)) mode = TrainerMode::Hills;
  ci.mode = riding && !touring_ ? mode : TrainerMode::Hills;  // menus (and the tour): a flat road
  ci.course = riding && !touring_ ? &world_.stage().course : nullptr;
  ci.s = world_.ride().s;
  ci.difficulty = world_.params().difficulty;
  ci.ftp = spec_.ftp;
  ci.resistance = float(std::clamp(spec_.resistance, 0, 100)) / 100.0f;
  ci.paused = world_.paused || confirmEnd_;
  ci.young = profile().young();
  if (riding && !touring_ && world_.feel != kFeelOff && world_.stage().course.bike == Bike::Mtb)
    ci.drag = dragGrade(world_.params().crr);
  ci.gear = gear_;
  const ftms::Features f = hub_->features();
  ci.ergSupported = f.target == 0 || f.powerTarget();  // 0: it didn't say
  const TrainerAsk a = trainerAsk(ci);
  if (!haveSent_ || a.differs(sent_)) {
    if (a.kind == TrainerAsk::Power) hub_->setTargetPower(a.watts);
    else if (a.kind == TrainerAsk::Level) hub_->setResistance(a.level);
    else hub_->setGrade(a.grade, a.gear);
    sent_ = a, haveSent_ = true;
  }
}

// What the world sounds like this frame, and the one-off cues: the menu's
// moves, shifts, pause, difficulty, the efforts' countdowns, summits, new
// stages and the trail's obstacles (as cycle-trainer's Game::playSound).
void TrainerGame::playSound(const Input& in, State was, bool wasPaused, int wasGear, bool wasConfirm) {
  using sfx::Cue;
  sfx::Scene sc;
  if (world_.hasStage()) sc.biome = int(world_.stage().course.biome);
  if (state_ == State::Riding) {
    const Ride& r = world_.ride();
    sc.riding = true;
    sc.paused = world_.paused || confirmEnd_;
    sc.mtb = world_.stage().course.bike == Bike::Mtb;
    sc.speed = r.v, sc.cadence = r.cadence, sc.power = r.power;
    sc.grade = world_.stage().course.gradeAt(r.s);
    sc.place = world_.stage().sound.at(r.s);
    const RainNow w = stageRain(world_.stage(), r.s);
    sc.rain = w.rain / kShowerRain, sc.wet = w.wet;
    if (gOneWind) {
      // (The gust they see bend the trees by them is the one they hear.)
      const WindNow wind = stageWind(world_.stage(), r.s);
      const Vector3 ear = world_.eye();
      sc.gust = windGust(wind, ear.x, ear.z, world_.clock());
      sc.blows = std::clamp(std::sqrt(wind.speed / windUsual(world_.stage().course.biome)), 0.4f, 1.5f);
    }
  }
  sound_->setScene(sc);
  sfx::Engine& e = *sound_;
  // The animals about (fauna.h), each heard from where it is: fainter with
  // distance, panned to its side of the picture.
  for (const Fauna::Heard& h : world_.fauna().takeHeard()) {
    if (state_ != State::Riding) continue;
    static const std::pair<const char*, sfx::Rec> kCalls[] = {
        {"crow", sfx::Rec::CallCrow},         {"raven", sfx::Rec::CallRaven},       {"buzzard", sfx::Rec::CallBuzzard},
        {"pheasant", sfx::Rec::CallPheasant}, {"wings", sfx::Rec::CallWings},       {"wings2", sfx::Rec::CallWings2},
        {"heron", sfx::Rec::CallHeron},       {"macaw", sfx::Rec::CallMacaw},       {"roedeer", sfx::Rec::CallRoedeer},
        {"guineafowl", sfx::Rec::CallGuineafowl}, {"blackbird", sfx::Rec::CallBlackbird}, {"chough", sfx::Rec::CallChough},
        {"gull", sfx::Rec::Gull1}};
    sfx::Rec rec = sfx::Rec::Count;
    for (const auto& [name, r] : kCalls)
      if (std::strcmp(name, h.call) == 0) rec = r;
    if (rec == sfx::Rec::Count) continue;
    const Vector3 to = Vector3Subtract(h.p, world_.eye());
    const float d = std::max(1.0f, Vector3Length(to));
    const float gain = std::min(1.0f, 12.0f / d);  // (as a point source: -6 dB a doubling past 12 m)
    if (gain < 0.03f) continue;
    const float pan = std::clamp(Vector3DotProduct(Vector3Scale(to, 1 / d), world_.eyeRight()), -1.0f, 1.0f) * 0.9f;
    e.callAt(rec, gain, pan, h.rate);
  }
  if (was == State::Menu && state_ == State::Menu) {
    if (in.pressed(Action::Up) || in.pressed(Action::Down)) e.cue(Cue::UiMove);
    if (in.pressed(Action::Left) || in.pressed(Action::Right)) e.cue(Cue::UiToggle);
    if (in.pressed(Action::Back)) e.cue(Cue::UiBack);
  }
  if (was == State::Menu) {
    for (const MenuEvent& t : in.menuEvents())
      e.cue(t.kind == MenuEvent::Back ? Cue::UiBack
            : t.kind == MenuEvent::Choose || t.kind == MenuEvent::Act ? Cue::UiSelect
                                                                       : Cue::UiToggle);
  }
  if (state_ == State::Loading && was == State::Menu) e.cue(Cue::UiSelect);
  if (state_ != State::Riding) {
    if (was == State::Riding) e.cue(Cue::RideEnd);
    soundStage_ = -1;
    return;
  }
  if (was != State::Riding) return;  // the ride's first frame: cues from the next
  if (gear_ != wasGear || world_.paused != wasPaused) e.cue(Cue::UiToggle);
  if (confirmEnd_ != wasConfirm) e.cue(confirmEnd_ ? Cue::UiMove : Cue::UiBack);
  if (in.pressed(Action::Harder) && spec_.control == 0) e.cue(Cue::Harder);
  if (in.pressed(Action::Easier) && spec_.control == 0) e.cue(Cue::Easier);
  if (in.pressed(Action::Camera)) e.cue(Cue::UiMove);
  stageCues();
}

void TrainerGame::stageCues() {
  const Course& c = world_.stage().course;
  const Ride& r = world_.ride();
  if (soundStage_ != world_.stageIndex()) {
    if (soundStage_ >= 0) sound_->cue(sfx::Cue::StageDone);
    soundStage_ = world_.stageIndex();
    cueTracker_.newStage();
    obstacles_.newStage();
    summitHeard_ = false;
  }
  std::vector<bool> efforts;
  std::vector<float> targets, ends;
  float at = 0;
  for (const Segment& seg : c.segments) efforts.push_back(seg.effort), targets.push_back(seg.target), ends.push_back(at += seg.length);
  std::vector<sfx::Cue> out;
  cueTracker_.update(efforts, targets, ends, r.s, r.v, out);
  const bool climb = c.isClimb();
  for (sfx::Cue q : out) {
    // A big climb's end is the summit, which has its own fanfare.
    if (climb && (q == sfx::Cue::EndCountdown || q == sfx::Cue::EffortEnd)) continue;
    sound_->cue(q);
  }
  if (const Obstacle* ob = obstacles_.update(c, r.s); ob && obstacleThumps(ob->kind)) sound_->cue(sfx::Cue::Obstacle);
  if (climb && !summitHeard_ && r.s > c.summitAt()) {
    summitHeard_ = true;
    sound_->cue(sfx::Cue::Summit);
    // The time up, and whether it's the rider's best.
    NewBest nb;
    ClimbTime t;
    t.key = climbKey(c);
    t.name = c.name;
    t.seconds = r.time - climbFrom_;
    t.metres = c.top() - c.heightAt(std::max(0.0f, climbStart_));
    if (climbFrom_ >= 0 && addClimb(t, &nb)) hud_.toast("Summit! New best", c.name + "  \xC2\xB7  " + nb.now + ", was " + nb.was, 7);
    else hud_.toast("Summit!", c.name, 6);
    climbFrom_ = -1;
  }
}

// The pause menu on the handlebars: carry on, or end the ride (asking first).
void TrainerGame::pauseTouches() {
  std::vector<MenuEvent> touches;
  touches.swap(touches_);  // all for this menu: none for the ride screen after it
  for (const MenuEvent& e : touches) {
    if (e.kind != MenuEvent::Choose) continue;
    if (confirmEnd_) {
      if (e.value == 0) return endRide();
      confirmEnd_ = false;
    } else if (world_.paused) {
      if (e.value == 0) world_.paused = false;
      else if (touring_) return world_.tourEnd(), endTour();
      else if (world_.ride().distance < 50) return endRide();
      else confirmEnd_ = true;
    }
  }
}

GameChoice TrainerGame::handlebarChoice() const {
  if (choice_.open && display().screen == GameDisplay::Riding) return choice_;
  return GameChoice{};
}

GameMenu TrainerGame::handlebarMenu() {
  GameMenu m;
  switch (state_) {
    case State::Menu:
      m = screen_ == Screen::Riders ? riders_->handlebar() : screen_ == Screen::History ? history_->handlebar() : menu_->handlebar();
      m.key += int(screen_) * 1000000;  // (each screen's menus are different ones)
      break;
    case State::Results:
      if (touring_) {
        m.layout = GameMenu::Summary;
        m.title = "Scenery tour done";
        m.action = "Done";
        int legs = 0;
        for (size_t i = 1; i < tourReport_.size(); i++) legs += tourReport_[i].rfind("  ", 0) != 0;
        m.items = {{"Places", std::to_string(legs)}, {"Report", "on the TV"}};
        m.key = 6;
      } else if (stravaAsk_ == 1) {
        m.layout = GameMenu::List;
        m.title = "Save to Strava?";
        m.items = {{"Yes", ""}, {"No", ""}};
        m.key = 5;
      } else if (stravaAsk_ == 2) {
        // Where the phone finds it, while the TV shows the QR code.
        m.layout = GameMenu::Summary;
        const RideShare::Step st = share_.step();
        m.title = st == RideShare::Step::Sent ? "On your phone" : st == RideShare::Step::Failed ? "Couldn't send it" : "Sending...";
        m.action = "Done";
        m.items = {{"Open", shareIp_ + "/ride"}, {"Time", clockText(result_.seconds)}, {"Distance", milesText(result_.distance)}};
        m.key = st == RideShare::Step::Sent ? 7 : st == RideShare::Step::Failed ? 8 : 6;
      } else if (feelAsked()) {
        m.layout = GameMenu::List;
        m.title = "How did that feel?";
        m.back = true;
        for (Feel f : {Feel::TooEasy, Feel::AboutRight, Feel::TooHard}) m.items.push_back({feelName(f), ""});
        m.selected = int(shown_.feel) - 1;
        m.key = 9;
      } else {
        // Three rows fit with the button.
        m.layout = GameMenu::Summary;
        m.title = "Ride done";
        m.action = "Done";
        m.items = {{"Time", clockText(result_.seconds)}, {"Distance", milesText(result_.distance)}, {"Power", watts(result_.avgPower) + " average"}};
        m.key = 4;
      }
      break;
    case State::Loading:
      m.title = "Loading...";  // layout none with a title: the bridge shows it as a note
      m.key = 1;
      break;
    case State::Riding:
      // Sent only while paused (the bridge drops a menu while riding).
      m.layout = GameMenu::List;
      if (confirmEnd_) {
        m.title = "End the ride?";
        m.items = {{"End it", ""}, {"Keep riding", ""}};
        m.key = 3;
      } else {
        m.title = "Paused";
        m.items = {{"Carry on", ""}, {"End the ride", ""}};
        m.key = 2;
      }
      break;
  }
  if (m.key != barKey_) barKey_ = m.key, barId_ = barId_ % 255 + 1;
  m.id = barId_;
  return m;
}

// The ride's over: file it (if it's long enough to count) and show what
// it came to, asking first whether it goes to Strava when a real trainer
// rode it and the handlebar bridge is there to take it to the phone. Too
// short to count: straight back to the ride screen.
void TrainerGame::endRide() {
  const Ride& r = world_.ride();
  char buf[96];
  int t = int(r.time);
  std::snprintf(buf, sizeof buf, "Last ride: %s in %d:%02d, %d W average", milesText(r.distance).c_str(), t / 60, t % 60,
                int(std::lround(r.avgPower())));
  lastRide_ = r.distance >= 50 ? buf : "";
  confirmEnd_ = false;
  inspecting_ = false;
  gear_ = 0;
  Profile& p = profile();
  result_ = log_.summary(r);
  finishPerf(true);
  const bool keep = logging_ && worthKeeping(result_);
  countRide(result_, keep);
  kept_ = false, stravaAsk_ = 0, shotFrames_ = -1;
  share_.reset();
  if (keep && !p.id.empty()) {
    // The FIT file goes beside the rides, where a yes sends it from.
    kept_ = keepRide(profiles_, p, result_, log_.samples(), false);
    if (kept_ && realRide(fakeSeconds_) && !bridgeIp_.empty()) stravaAsk_ = 1;
  }
  if (keep) {
    // How the week's going, with this ride in it, and what it earned.
    const long now = long(std::time(nullptr));
    const std::vector<RideSummary> all = loadRides(profiles_.ridesDir(p));
    shown_.week = weekProgressText(recentWeeks(all, p.ftp, now, 1, p.weeklyGoal).back().rides, p.weeklyGoal, weekStreak(all, now, p.weeklyGoal));
    if (p.young() && kept_) {
      shown_.stickers = newStickers(all, p.weeklyGoal);
      shown_.weekNote = thisWeek(all, now, p.weeklyGoal).message;
    }
  }
  if (logging_) log_.finish();  // filed (or too short to keep): the journal has done its job
  logging_ = false;
  if (keep) {
    world_.paused = true;  // the ride stays behind the results, held
    state_ = State::Results;
    return;
  }
  backToMenu();
}

void TrainerGame::backToMenu() {
  touring_ = false;
  // Building the backdrop takes seconds: show Loading (here and on the
  // handlebars) first, rather than freeze with no answer. Loading builds it
  // and opens the menu.
  pending_ = MenuResult{};
  state_ = State::Loading;
  loadingFrames_ = 0;
}

// The results: the Strava question first, if there is one, then Done. From
// the gamepad (A yes or done, B no or done) or the handlebars.
void TrainerGame::resultsTouches(const Input& in) {
  int yes = -1;  // 1 yes, 0 no, for the question
  bool done = false;
  for (const MenuEvent& e : touches_) {
    if (stravaAsk_ == 1 && e.kind == MenuEvent::Choose) yes = e.value == 0 ? 1 : 0;
    else if (stravaAsk_ == 1 && e.kind == MenuEvent::Back) yes = 0;
    else if (stravaAsk_ != 1 && (e.kind == MenuEvent::Act || e.kind == MenuEvent::Back || e.kind == MenuEvent::Choose)) {
      done = true;
      if (feelAsked() && e.kind == MenuEvent::Choose && e.value >= 0 && e.value < 3) shown_.feel = Feel(e.value + 1);
    }
  }
  touches_.clear();
  if (stravaAsk_ == 1 && yes < 0) {
    if (in.pressed(Action::Accept)) yes = 1;
    else if (in.pressed(Action::Back)) yes = 0;
  } else if (stravaAsk_ != 1 && (in.pressed(Action::Accept) || in.pressed(Action::Back))) {
    done = true;
  }
  // How it felt: nothing lit until they say, starting in the middle.
  const int side = (in.pressed(Action::Right) ? 1 : 0) - (in.pressed(Action::Left) ? 1 : 0);
  if (feelAsked() && side != 0)
    shown_.feel = shown_.feel == Feel::Unsaid ? Feel::AboutRight : Feel(std::clamp(int(shown_.feel) + side, 1, 3));
  if (yes == 1) {
    // The picture first (a few frames from now), then off to the bridge.
    stravaAsk_ = 2;
    shareIp_ = bridgeIp_;
    shotPath_ = profiles_.ridesDir(profile()) + "/" + std::to_string(result_.start) + ".jpg";
    shotFrames_ = 0;
  } else if (yes == 0) {
    stravaAsk_ = 3;
  } else if (done && stravaAsk_ == 2) {
    stravaAsk_ = 4;  // on to how it felt
  } else if (done) {
    keepFeel();
    backToMenu();
  }
}

// --- rides that count ----------------------------------------------------------

// As a ride starts: what it's ridden against.
void TrainerGame::startCounting(const WorkoutSpec& road) {
  const Profile& p = profile();
  routeKey_ = routeKey(road, card_ == kClassicCard);
  bests_ = Bests{};
  ghost_ = GhostTrace{};
  pacer_.reset();
  if (!p.id.empty()) {
    const std::string dir = profiles_.ridesDir(p);
    bests_ = loadBests(dir);
    if (bests_.longest.value <= 0) seedBests(bests_, loadRides(dir));
    ghost_ = loadGhost(dir, routeKey_);
  }
  climbs_.clear();
  climbStart_ = climbFrom_ = -1;
  moved_ = false;
  power3s_.reset();
  stepTimer_ = StepTimer{};
  cadenceHint_ = CadenceHint{};
  drink_ = DrinkPrompt{};
  hrZones_ = HrZoneTracker{};
}

// A climb topped or a route finished: kept for the end of the ride. True
// if it beats the rider's best.
bool TrainerGame::addClimb(ClimbTime t, NewBest* nb) {
  if (moved_ || touring_ || !logging_) return false;
  t.difficulty = int(std::lround(world_.params().difficulty * 100));
  t.when = log_.startTime();
  climbs_.push_back(t);
  return realRide(fakeSeconds_) && beatsClimb(bests_, t, nb);
}

// The ride's over, and not filed yet: the FTP and maximum heart rate it
// shows, the bests it beat, its time against the rider's best on this road.
// Only a real trainer's rides change any of them.
void TrainerGame::countRide(RideSummary& sum, bool keep) {
  Profile& p = profile();
  shown_ = RideResults{};
  shown_.rider = p.name;
  shown_.young = p.young();
  shown_.samples = log_.samples();
  shown_.adjust = spec_.mode == Mode::RampTest                       ? Adjust::Nothing  // to the rider's limit either way
                  : hasIntensity(spec_.mode) && card_ != kClassicCard ? Adjust::Intensity
                  : spec_.control == 0                               ? Adjust::Difficulty
                                                                     : Adjust::Nothing;
  shown_.adjustNow = shown_.adjust == Adjust::Intensity ? spec_.intensity : int(std::lround(world_.params().difficulty * 100));
  const bool real = realRide(fakeSeconds_);
  if (keep && real && !p.id.empty()) {
    const std::string dir = profiles_.ridesDir(p);
    const FtpChange f = ftpAfterRide(p.ftp, sum, log_.samples(), spec_);
    sum.ftpEstimate = float(f.found);
    shown_.ftp = f.line();
    if (f.changed()) p.ftp = float(f.to);
    const int maxHr = maxHrAfterRide(p, heldPeakHr(log_.samples()));
    if (maxHr > 0) shown_.hrNote = "New max heart rate " + std::to_string(maxHr) + ": zones updated";
    if (f.changed() || maxHr > 0) profiles_.save();
    for (const NewBest& nb : updateBests(bests_, sum, log_.samples(), climbs_))
      shown_.bests.push_back(nb.what + " " + nb.now + (nb.was.empty() ? "" : " (was " + nb.was + ")"));
    shown_.newBests = int(shown_.bests.size());
    if (!saveBests(dir, bests_)) std::printf("couldn't save the bests to %s\n", dir.c_str());
    if (!moved_) {
      const Route* r = card_ == kClassicCard ? findRoute(spec_.route) : nullptr;
      if (r && r->divides()) routeKey_ = routeKey(spec_, true, world_.legs()), ghost_ = loadGhost(dir, routeKey_);
      const GhostTrace now = traceFrom(log_.samples(), routeKey_, sum.start, int(std::lround(world_.params().difficulty * 100)),
                                       !r ? 0 : r->divides() ? r->length(world_.legs()) : r->length());
      if (!ghost_.empty() && now.length() >= ghost_.length() - now.step / 2) {
        const float t = now.timeAt(std::min(ghost_.length(), now.length())), d = ghost_.seconds() - t;
        if (t >= 0 && d > 0.5f) shown_.bests.push_back("Beat your best time on this trail by " + clockText(d));
        else if (t >= 0) shown_.bests.push_back(clockText(std::max(1.0f, -d)) + " off your best time on this trail");
      }
      if (!now.empty()) recordGhost(dir, now, ghost_);
    }
  }
  shown_.ride = sum;
  shown_.maxHr = maxHrOf(p).bpm;
  if (!shown_.young) shown_.load = rideLoad(sum, p.ftp);
}

// The answer to "how did that feel?", with the ride, and into next time's
// difficulty or intensity.
void TrainerGame::keepFeel() {
  if (!kept_ || shown_.feel == Feel::Unsaid) return;
  Profile& p = profile();
  result_.feel = shown_.feel;
  saveRide(profiles_.ridesDir(p), result_, true);
  WorkoutSpec& w = p.rides[size_t(card_)];
  if (shown_.adjust == Adjust::Difficulty) w.difficulty = nextDifficulty(shown_.adjustNow, shown_.feel);
  else if (shown_.adjust == Adjust::Intensity) w.intensity = nextIntensity(shown_.adjustNow, shown_.feel);
  profiles_.save();
}

// The prompts while riding: 3 s power, the cadence in ERG, a drink.
void TrainerGame::guideRider(float dt) {
  if (world_.paused || confirmEnd_ || !world_.hasStage()) return;
  const Ride& r = world_.ride();
  power3s_.add(r.power, dt);
  const Segment* seg = world_.stage().course.segmentAt(r.s);
  if (seg) stepTimer_.elapsed(*seg, r.time);
  const bool holding = spec_.control == 1 && hasTargets(spec_.mode) && seg && seg->target > 0 && r.power > 0;
  cadenceHint_.update(r.cadence, holding, dt);
  if (logging_ && !hud_.toastShowing() && drink_.update(r.time, seg && seg->effort)) {
    hud_.toast("Time for a drink", profile().young() ? "Grab your bottle and have a few sips" : "A few sips now keeps you going", 5);
    sound_->cue(sfx::Cue::UiSelect);
  }
}

// How far ahead of (or behind) their best ride of this road the rider is.
void TrainerGame::drawGhostChip() {
  if (ghost_.empty() || moved_ || touring_) return;
  bool ok = false;
  const Ride& r = world_.ride();
  const float ahead = aheadBy(ghost_, r.distance, r.time, &ok);
  if (!ok) return;
  const int secs = int(std::lround(std::fabs(ahead)));
  hud_.ghost(secs == 0 ? "Level with your best" : clockText(float(secs)) + (ahead > 0 ? " ahead of your best" : " behind your best"), secs > 0 && ahead > 0);
}

void TrainerGame::openRiders() {
  screen_ = Screen::Riders;
  riders_->open(mix_, long(std::time(nullptr)));
}

// The menus over the backdrop: who's riding, their rides so far, the ride.
void TrainerGame::drawMenus() {
  static const Input none;
  const Input& in = menuInput_ ? *menuInput_ : none;
  menuInput_ = nullptr;  // each frame's actions once
  std::vector<MenuEvent> touches;
  touches.swap(touches_);
  if (screen_ == Screen::Riders) {
    const RidersScreen::Go go = riders_->frame(in, touches);
    if (riders_->mixChanged()) {
      mix_ = riders_->mix();
      sound_->setMix(mix_);
      saveSoundSettings(saveRoot(), mix_);
    }
    if (go == RidersScreen::Go::Ride) screen_ = Screen::Rides, lastRide_.clear(), menu_->open();
    else if (go == RidersScreen::Go::History) screen_ = Screen::History, history_->open(profiles_, long(std::time(nullptr)));
    return;
  }
  if (screen_ == Screen::History) {
    if (history_->frame(in, touches)) openRiders();
    return;
  }
  const MenuResult r = menu_->frame(in, touches);
  if (!lastRide_.empty() && !menu_->picking())
    hud_.textOnScene(lastRide_, float(GetScreenWidth()) - kMargin * screenK(), 136 * screenK(), 28 * screenK(), kDim, -1);
  if (r.start) startRide(r.spec, r.card);
  else if (r.back) openRiders();
}


void TrainerGame::drawResults() {
  if (picturing()) {
    drawPictureCard();
    return;
  }
  const float k = GetScreenHeight() / 1080.0f, W = float(GetScreenWidth());
  if (stravaAsk_ == 2) {
    // The code for the phone, on its own; how it felt comes after.
    hud_.heading("Ride done");
    drawShareCode();
    hud_.textOnPill("A: carry on", W / 2, 870 * k, 30 * k);
    return;
  }
  float y = ::drawResults(shown_, hud_);
  if (!kept_) {
    hud_.textOnPill("Couldn't save this ride", W / 2, y, 30 * k);
    hud_.textOnPill("A: done", W / 2, y + 70 * k, 30 * k);
  } else if (stravaAsk_ == 1) {
    hud_.textOnPill("Save to Strava?", W / 2, y, 48 * k);
    hud_.textOnPill("A: yes    B: no", W / 2, y + 90 * k, 30 * k);
  } else {
    y = drawFeel(shown_, hud_, y);
    if (!shown_.ftp.empty()) hud_.textOnPill(shown_.ftp, W / 2, y, 26 * k), y += 48 * k;
    if (!shown_.young && !shown_.week.empty()) hud_.textOnPill(shown_.week, W / 2, y, 26 * k), y += 48 * k;
    hud_.hints("A: done   Left/Right: how it felt", kMargin * k);
  }
}

namespace {
// "4 December 2026", in the rider's time zone.
std::string dateText(long start) {
  std::time_t t = std::time_t(start);
  std::tm tm{};
#ifdef _WIN32
  localtime_s(&tm, &t);
#else
  localtime_r(&t, &tm);
#endif
  char b[64];
  std::strftime(b, sizeof b, "%d %B %Y", &tm);
  return b[0] == '0' ? b + 1 : b;
}
}  // namespace

// The ride's picture: the scene where the ride ended, in focus, with the
// ride across the top and its numbers along the bottom. Nothing to press:
// it's only on screen for the few frames it takes to save it.
void TrainerGame::drawPictureCard() {
  const float k = GetScreenHeight() / 1080.0f, W = float(GetScreenWidth()), H = float(GetScreenHeight());
  const RideSummary& s = result_;
  hud_.titleBand();
  hud_.textOnScene("TRAILHEAD  \xC2\xB7  RIDE SOMEWHERE REAL", W / 2, 40 * k, 24 * k, {255, 255, 255, 215}, 1);
  hud_.textOnScene(s.workout, W / 2, 80 * k, 76 * k, WHITE, 1);
  hud_.textOnScene(profile().name + "  \xC2\xB7  " + dateText(s.start), W / 2, 178 * k, 32 * k, {255, 255, 255, 235}, 1);
  // The numbers on a band darkening to the bottom edge.
  const float band = 300 * k;
  Color clear = legible::kBand, dark = legible::kBand;
  clear.a = 0, dark.a = 200;
  DrawRectangleGradientV(0, int(H - band), int(W), int(band), clear, dark);
  std::vector<std::pair<std::string, std::string>> cols = {
      {milesText(s.distance), "distance"}, {clockText(s.seconds), "time"},
      {std::to_string(int(std::lround(s.climbed))) + " m", "climbed"}, {watts(s.avgPower), "average power"}};
  if (s.avgHeartRate > 0) cols.push_back({std::to_string(int(std::lround(s.avgHeartRate))) + " bpm", "heart rate"});
  const float cw = std::min(360 * k, (W - 120 * k) / float(cols.size())), x0 = W / 2 - cw * float(cols.size()) / 2;
  for (size_t i = 0; i < cols.size(); i++) {
    const float cx = x0 + cw * (float(i) + 0.5f);
    hud_.textOnScene(cols[i].first, cx, H - 170 * k, 60 * k, WHITE, 1);
    hud_.textOnScene(cols[i].second, cx, H - 92 * k, 28 * k, {255, 255, 255, 210}, 1);
  }
}

// Once the rider said yes: the QR code of the
// bridge's ride page, for the phone's camera, and how the sending went.
void TrainerGame::drawShareCode() {
  const float k = GetScreenHeight() / 1080.0f, W = float(GetScreenWidth());
  const float pw = 580 * k, px = W / 2 - pw / 2, py = 234 * k;
  const std::string url = share_.pageUrl().empty() ? "http://" + shareIp_ + "/ride" : share_.pageUrl();
  const RideShare::Step st = share_.step();
  hud_.panel({px, py, pw, 600 * k});
  const char* head = st == RideShare::Step::Sent     ? "On your phone"
                     : st == RideShare::Step::Failed ? "Couldn't send it"
                                                     : "Sending to the handlebars...";
  hud_.text(head, px + pw / 2, py + 22 * k, 34 * k, kChalk, 1);
  if (st == RideShare::Step::Failed) {
    hud_.textFit(share_.error(), px + pw / 2, py + 80 * k, 26 * k, pw - 40 * k, kDim, 1);
    hud_.textFit("The ride is kept: say yes on the next one, or try again later.", px + pw / 2, py + 120 * k, 24 * k,
                 pw - 40 * k, kDim, 1);
    return;
  }
  // The code, with its quiet zone, on white.
  const qrcodegen::QrCode qr = qrcodegen::QrCode::encodeText(url.c_str(), qrcodegen::QrCode::Ecc::MEDIUM);
  const int n = qr.getSize();
  const float side = 340 * k, cell = std::floor(side / float(n + 8)), size = cell * float(n + 8);
  const float qx = px + (pw - size) / 2, qy = py + 76 * k;
  DrawRectangleRec({qx, qy, size, size}, WHITE);
  const Color ink = st == RideShare::Step::Sent ? Color{0, 0, 0, 255} : Color{0, 0, 0, 90};  // faint until it's there
  for (int y = 0; y < n; y++)
    for (int x = 0; x < n; x++)
      if (qr.getModule(x, y)) DrawRectangleRec({qx + cell * float(x + 4), qy + cell * float(y + 4), cell, cell}, ink);
  const float ty = qy + size + 18 * k;
  hud_.textFit(url.substr(7), px + pw / 2, ty, 28 * k, pw - 40 * k, kChalk, 1);
  hud_.textFit("Scan it to save the ride and its picture,", px + pw / 2, ty + 48 * k, 26 * k, pw - 40 * k, kDim, 1);
  hud_.textFit("then add the ride on Strava's upload page.", px + pw / 2, ty + 78 * k, 26 * k, pw - 40 * k, kDim, 1);
}

void TrainerGame::shotTaken(bool ok) {
  if (shotFrames_ < kShotSettle) return;  // not asked for
  if (!ok) std::printf("couldn't save the ride's picture to %s\n", shotPath_.c_str());
  sendRide(ok);
}

void TrainerGame::sendRide(bool withPicture) {
  shotFrames_ = -1;
  const std::string fit = profiles_.ridesDir(profile()) + "/" + std::to_string(result_.start) + ".fit";
  share_.send(shareIp_, result_.start, result_.workout + ", " + dateText(result_.start), fit, withPicture ? shotPath_ : "");
}

StageShot TrainerGame::shot(int w, int h) {
  StageShot sh = world_.shot(w, h);
  if (state_ != State::Riding && !picturing()) {
    // Behind the menu: the scene softly out of focus, as a backdrop.
    sh.frame.lens.radius = std::max(sh.frame.lens.radius, 9.0f);
    sh.frame.lens.bandHalf = 0.02f;
  }
  return sh;
}

void TrainerGame::draw(const StageShot& sh, SceneSink& out, Pass pass, const Matrix& viewProj,
                       const Matrix& camViewProj) {
  world_.draw(sh, out, pass, viewProj, camViewProj);
}

GameDisplay TrainerGame::display() const {
  GameDisplay d;
  if (state_ == State::Results) d.screen = GameDisplay::Finished;
  if (state_ != State::Riding) return d;
  const Ride& r = world_.ride();
  const Course& c = world_.stage().course;
  d.screen = world_.paused || confirmEnd_ ? GameDisplay::Paused : GameDisplay::Riding;
  d.gear = gear_;
  d.gearCount = gear_ > 0 ? kGears : 0;
  d.mode = spec_.control;
  if (const Segment* seg = c.segmentAt(r.s); seg && seg->target > 0)
    d.targetWatts = int(std::lround(spec_.ftp * seg->target / 100));
  d.grade = c.gradeAt(r.s);
  d.elapsed = r.time;
  d.distance = r.distance;
  return d;
}

void TrainerGame::drawUi() {
  const float k = GetScreenHeight() / 1080.0f, W = float(GetScreenWidth()), H = float(GetScreenHeight());
  switch (state_) {
    case State::Menu:
      drawMenus();
      return;
    case State::Loading:
      hud_.textOnPill(pending_.start ? "Building the ride..." : "Loading...", W / 2, H / 2, 40 * k);
      return;
    case State::Results:
      if (touring_) drawTourReport();
      else drawResults();
      return;
    case State::Riding: {
      if (world_.birdMode()) return;  // (nothing over the birds)
      const Profile& p = profiles_.list[size_t(profiles_.last)];
      std::string note;
      if (gear_ > 0) note = "Gear " + std::to_string(gear_) + " of " + std::to_string(kGears);
      if (std::fabs(world_.params().difficulty - 1) > 0.01f && spec_.control == 0)
        note += (note.empty() ? "" : "  \xC2\xB7  ") + std::string("difficulty ") +
                std::to_string(int(std::lround(world_.params().difficulty * 100))) + "%";
      if (spec_.mode == Mode::RampTest && logging_) note = "Ramp test: B when you can't hold it" + (note.empty() ? "" : "  \xC2\xB7  " + note);
      HudGuide guide;
      if (!touring_ && logging_) guide.power = power3s_.value();
      guide.zone = powerZone(guide.power >= 0 ? guide.power : world_.ride().power, p.ftp);
      guide.young = p.young();
      guide.cadenceHint = cadenceHint_.showing;
      guide.hrZone = hrZones_.update(world_.ride().heartRate, maxHrOf(p).bpm);
      if (const Segment* seg = world_.stage().course.segmentAt(world_.ride().s); seg && seg->target != 0) {
        Pace pace;
        pace.speed = world_.ride().v;
        pace.watts = guide.power >= 0 ? guide.power : world_.ride().power;
        pace.ftp = p.ftp;
        pace.mass = p.mass();
        pace.difficulty = world_.params().difficulty;
        guide.step = stepAt({&world_.stage().course, world_.courseAhead()}, world_.ride().s, pace);
        guide.step.progress = StepTimer::progress(stepTimer_.elapsed(*seg, world_.ride().time), guide.step.left);
      }
      hud_.draw(world_.stage().course, world_.ride(), world_.stageIndex(), world_.params().difficulty, p.ftp, note, &guide);
      drawGhostChip();
      if (confirmEnd_) {
        hud_.textOnPill("End the ride?", W / 2, H * 0.42f, 56 * k);
        hud_.textOnPill("A: end it    B: keep riding", W / 2, H * 0.42f + 100 * k, 30 * k);
      } else if (inspecting_) {
        hud_.textOnPill("Inspecting  \xC2\xB7  A rides on", W / 2, H * 0.12f, 30 * k);
      } else if (world_.paused) {
        hud_.textOnPill("Paused", W / 2, H * 0.42f, 56 * k);
        hud_.textOnPill("Menu: carry on    B: end the ride", W / 2, H * 0.42f + 100 * k, 30 * k);
      }
      return;
    }
  }
}

std::string TrainerGame::where() const {
  if (!world_.hasStage()) return "no stage";
  char b[96];
  std::snprintf(b, sizeof b, "%s, stage %d, %.2f km", biome(world_.stage().course.biome).name, world_.stageIndex() + 1,
                world_.s() / 1000);
  return b;
}

// The tour's over (or was ended): its report on screen and in
// scenery-tour.txt beside the profiles, where the Device Portal's file
// explorer can fetch it (LocalState).
void TrainerGame::endTour() {
  const StageDemo::Tour& t = world_.tour();
  const bool finished = t.done && world_.stageIndex() + 1 >= int(tourLegs().size()) && t.stop >= int(t.stops.size());
  tourReport_ = tourText(t.timings, finished);
  const std::string path = saveRoot() + "/scenery-tour.txt";
  tourSaved_ = false;
  if (FILE* f = std::fopen(path.c_str(), "w")) {
    for (const std::string& l : tourReport_) std::fprintf(f, "%s\n", l.c_str());
    tourSaved_ = std::fclose(f) == 0;
  }
  for (const std::string& l : tourReport_) std::printf("%s\n", l.c_str());
  finishPerf(finished);
  stravaAsk_ = 0;
  shotFrames_ = -1;  // (no picture of a tour to send)
  world_.paused = true;
  state_ = State::Results;
}

void TrainerGame::drawTourReport() {
  const float k = GetScreenHeight() / 1080.0f, W = float(GetScreenWidth());
  hud_.titleBand();
  hud_.textOnScene("Scenery tour", W / 2, 70 * k, 84 * k, WHITE, 1);
  hud_.textOnScene(tourSaved_ ? "Every stop's timings are in scenery-tour.txt (LocalState)" : "Couldn't save the report",
                   W / 2, 170 * k, 30 * k, {255, 255, 255, 235}, 1);
  std::string sent;
  switch (perfShare_.step()) {
    case PerfShare::Step::Sending: sent = "Sending the performance report to the handlebars..."; break;
    case PerfShare::Step::Sent: sent = "Performance report on the handlebars: " + perfShare_.pageUrl(); break;
    case PerfShare::Step::Failed: sent = "Couldn't send the performance report: " + perfShare_.error(); break;
    case PerfShare::Step::Idle: sent = perfText_.empty() ? "" : "Performance report in perf-report.txt (no handlebars connected)"; break;
  }
  if (!sent.empty()) hud_.textOnScene(sent, W / 2, 205 * k, 24 * k, {255, 255, 255, 215}, 1);
  // Each leg's line (the stops' lines start with two spaces).
  std::vector<std::string> rows;
  for (size_t i = 1; i < tourReport_.size(); i++)
    if (tourReport_[i].rfind("  ", 0) != 0) rows.push_back(tourReport_[i]);
  if (rows.empty()) rows.push_back("No frames timed");
  const float rw = 1500 * k, rh = std::min(42.0f, 680.0f / float(rows.size())) * k, x = W / 2 - rw / 2, y0 = 240 * k;
  hud_.panel({x - 20 * k, y0 - 12 * k, rw + 40 * k, float(rows.size()) * rh + 24 * k});
  for (size_t i = 0; i < rows.size(); i++) hud_.textFit(rows[i], x + 20 * k, y0 + float(i) * rh, rh * 0.72f, rw - 40 * k, kChalk);
  hud_.textOnPill("A: done", W / 2, y0 + float(rows.size()) * rh + 60 * k, 30 * k);
}

// --- the performance report (perf_report.h) ----------------------------------

void TrainerGame::startPerf(const std::string& kind) {
  perf_.start(kind, long(std::time(nullptr)));
  PerfSetup su = perfSetup_;
  su.version = trainerVersion();
  su.quality = qualityName(quality_);
  perf_.setSetup(su);
  perfStage_ = -1;
}

std::string TrainerGame::finishProbe() {
  PerfSetup su = perfSetup_;
  su.version = trainerVersion();
  su.quality = qualityName(quality_);
  const std::string text = world_.probe.text(su);
  probeReport_ += (probeReport_.empty() ? "" : "\n\n") + text;
  places_++;
  auto save = [&](const char* name) {
    if (FILE* f = std::fopen((saveRoot() + "/" + name).c_str(), "w")) {
      std::fwrite(probeReport_.data(), 1, probeReport_.size(), f);
      std::fclose(f);
    }
  };
  // The places so far in gpu-probe-part.txt, so a run stopped part way
  // keeps what it timed; gpu-probe.txt only once every place is done (what
  // tools/xbox.py waits for: it mustn't take the first place for the lot).
  std::string err;
  if (world_.nextProbeSpot(&err)) {
    save("gpu-probe-part.txt");
    return text;  // the next place: the probe starts again
  }
  if (!err.empty()) probeReport_ += "\n(the next place didn't build: " + err + ")\n";
  probeReport_ += "\n(GPU probe finished: " + std::to_string(places_) + (places_ == 1 ? " place)\n" : " places)\n");
  places_ = 0;
  save("gpu-probe.txt");
  perfShare_.reset();
  if (!bridgeIp_.empty()) perfShare_.send(bridgeIp_, long(std::time(nullptr)), "GPU probe", probeReport_);
  const std::string all = probeReport_;
  probeReport_.clear();
  return all;
}

void TrainerGame::framePerf(const PerfSample& s) {
  const UploadStats us = takeUploadStats();  // (this thread's, since the last frame: taken every frame)
  frameTimed(s.frameMs, s.gpu[kPerfGpuTotal]);
  if (!perf_.started() || state_ != State::Riding || world_.paused || !world_.hasStage() || confirmEnd_) return;
  if (touring_) {
    // As the tour's own timings: from a second after each jump to a stop.
    const StageDemo::Tour& t = world_.tour();
    if (t.done || t.atStop < 1 || t.stops.empty()) return;
    perf_.section(world_.tourLegName() + ": " + t.stops[size_t(t.stop)].what);
  } else {
    perf_.section("Stage " + std::to_string(world_.stageIndex() + 1) + " (" + biome(world_.stage().course.biome).name + ")",
                  60);
  }
  if (world_.stageIndex() != perfStage_) {
    perfStage_ = world_.stageIndex();
    char b[96];
    std::snprintf(b, sizeof b, "stage %d (%s), %.1f km", perfStage_ + 1, biome(world_.stage().course.biome).name,
                  double(world_.stage().course.length) / 1000);
    perf_.note(b);
  }
  PerfSample ps = s;
  const StageDemo::UpdateParts& up = world_.updateParts();
  ps.updStreamMs = up.stream, ps.updAheadMs = up.ahead, ps.updParticlesMs = up.particles, ps.updWakeMs = up.wake;
  ps.updStreamVerts = up.streamVerts, ps.building = up.building;
  ps.uploads = us.count, ps.uploadPackMs = us.packMs, ps.uploadBufferMs = us.bufferMs;
  perf_.add(ps, where());
}

// The ride or tour is over: the report into perf-report.txt (LocalState)
// and, with the bridge connected, to the bridge for /perf.
void TrainerGame::finishPerf(bool finished) {
  if (!perf_.started()) return;
  perfShare_.reset();
  perfText_.clear();
  if (perf_.frames() >= 60) {  // a second or so, else nothing to say
    perfText_ = perf_.text(finished);
    if (FILE* f = std::fopen((saveRoot() + "/perf-report.txt").c_str(), "w")) {
      std::fwrite(perfText_.data(), 1, perfText_.size(), f);
      std::fclose(f);
    }
    if (!bridgeIp_.empty()) perfShare_.send(bridgeIp_, perf_.startTime(), perf_.kind(), perfText_);
  }
  perf_ = PerfRecorder();
}
