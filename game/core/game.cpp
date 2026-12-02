#include "game.h"

#include <algorithm>
#include <cmath>
#include <cstdio>

#include "control.h"
#include "guidance.h"
#include "hr_zones.h"
#include "legible.h"

TrainerGame::TrainerGame() = default;
TrainerGame::~TrainerGame() = default;

bool TrainerGame::init(Quality quality, std::string* err) {
  quality_ = quality;
  profiles_.load();
  if (profiles_.list.empty()) profiles_.list.push_back(Profile{});
  profiles_.last = std::clamp(profiles_.last, 0, int(profiles_.list.size()) - 1);
  hud_.load();
  menu_ = std::make_unique<RideMenu>(profiles_, hud_);
  menu_->open();
  return buildBackdrop(err);
}

// Behind the ride screen: a ride going on by itself, seen from above.
bool TrainerGame::buildBackdrop(std::string* err) {
  WorkoutSpec spec = defaultSpec(Mode::Rolling);
  spec.seed = 7;
  if (!world_.build(spec, false, quality_, ShotView::Diorama, err)) return false;
  world_.loop = true;
  world_.trainer().target = 180;
  world_.warmUp(20);
  return true;
}

void TrainerGame::startRide(const WorkoutSpec& spec, int card) {
  pending_ = MenuResult{};
  pending_.start = true;
  pending_.spec = spec;
  pending_.card = card;
  state_ = State::Loading;
  loadingFrames_ = 0;
}

bool TrainerGame::rideDemo(const DemoOptions& o, std::string* err) {
  if (!world_.build(o, err)) return false;
  world_.loop = true;
  spec_ = defaultSpec(Mode::Climb);
  spec_.ftp = profile().ftp;
  card_ = 0;
  gear_ = kNeutralGear;
  confirmEnd_ = false;
  state_ = State::Riding;
  return true;
}

void TrainerGame::update(Input& in, float dt) {
  // Touches on a menu the bridge no longer shows are stale (SPEC.md, INPUT).
  touches_.clear();
  for (const MenuEvent& e : in.menuEvents())
    if (barId_ != 0 && e.menu == barId_) touches_.push_back(e);
  switch (state_) {
    case State::Menu:
      world_.advance(dt);
      menuInput_ = &in;  // the menu takes its actions as it draws (drawUi)
      break;
    case State::Loading: {
      // Draw "Building the ride" once before the wait.
      if (loadingFrames_++ < 1) break;
      spec_ = pending_.spec;
      card_ = pending_.card;
      Profile& p = profile();
      spec_.ftp = p.ftp;
      spec_.mass = p.mass();
      std::string err;
      CamMode cam = CamMode(std::clamp(p.camera, 0, kCamModes - 1));
      ShotView v = cam == CamMode::Diorama ? ShotView::Diorama : cam == CamMode::Cockpit ? ShotView::Cockpit : ShotView::Chase;
      if (!world_.build(spec_, card_ == kClassicCard, quality_, v, &err)) {
        std::fprintf(stderr, "ride: %s\n", err.c_str());
        buildBackdrop(nullptr);
        state_ = State::Menu;
        break;
      }
      world_.loop = false;
      world_.trainer().target = std::max(120.0f, p.ftp * 0.8f);
      // Virtual gears on rides the trainer makes hills for (control.h).
      gear_ = spec_.control == 0 ? kNeutralGear : 0;
      confirmEnd_ = false;
      state_ = State::Riding;
      hud_.toast(spec_.mode == Mode::Climb ? "Big climb" : modeName(spec_.mode), "LB and RB shift  \xC2\xB7  Menu pauses", 4);
      break;
    }
    case State::Riding:
      pauseTouches();
      if (state_ == State::Riding) rideKeys(in);
      if (state_ == State::Riding) world_.advance(dt);
      break;
  }
}

// While riding: gears, camera, difficulty, pause, and ending the ride.
void TrainerGame::rideKeys(Input& in) {
  if (confirmEnd_) {
    if (in.pressed(Action::Accept)) endRide();
    else if (in.pressed(Action::Back) || in.pressed(Action::Pause)) confirmEnd_ = false;
    return;
  }
  // Shifting: with virtual gears, a gear; the fake trainer pushes 10 W
  // more or less, as a rider would in a bigger gear (as cycle-trainer).
  int du = (in.pressed(Action::ShiftUp) || in.pressed(Action::Up) ? 1 : 0) -
           (in.pressed(Action::ShiftDown) || in.pressed(Action::Down) ? 1 : 0);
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
    world_.view = world_.view == ShotView::Chase     ? ShotView::Cockpit
                  : world_.view == ShotView::Cockpit ? ShotView::Diorama
                                                     : ShotView::Chase;
    CamMode m = world_.view == ShotView::Diorama ? CamMode::Diorama
                : world_.view == ShotView::Cockpit ? CamMode::Cockpit
                                                   : CamMode::Chase;
    hud_.toast(std::string("Camera: ") + camName(m), "Y for the next one", 2);
    profile().camera = int(m);
    profiles_.save();
  }
  // Pause toggles (the bridge's pause tap too).
  if (in.pressed(Action::Pause)) world_.paused = !world_.paused;
  if (in.pressed(Action::Back)) {
    if (world_.ride().distance < 50) endRide();  // barely started: nothing to keep
    else confirmEnd_ = true;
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
      else if (world_.ride().distance < 50) return endRide();
      else confirmEnd_ = true;
    }
  }
}

GameMenu TrainerGame::handlebarMenu() {
  GameMenu m;
  switch (state_) {
    case State::Menu:
      m = menu_->handlebar();
      break;
    case State::Loading:
      m.title = "Building the ride";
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

void TrainerGame::endRide() {
  const Ride& r = world_.ride();
  char buf[96];
  int t = int(r.time);
  std::snprintf(buf, sizeof buf, "Last ride: %.1f km in %d:%02d, %d W average", r.distance / 1000, t / 60, t % 60,
                int(std::lround(r.avgPower())));
  lastRide_ = r.distance >= 50 ? buf : "";
  confirmEnd_ = false;
  gear_ = 0;
  state_ = State::Menu;
  menu_->open();
  std::string err;
  if (!buildBackdrop(&err)) std::fprintf(stderr, "backdrop: %s\n", err.c_str());
}

StageShot TrainerGame::shot(int w, int h) {
  StageShot sh = world_.shot(w, h);
  if (state_ != State::Riding) {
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
    case State::Menu: {
      static const Input none;
      MenuResult r = menu_->frame(menuInput_ ? *menuInput_ : none, touches_);
      menuInput_ = nullptr;  // each frame's actions once
      touches_.clear();
      if (!lastRide_.empty()) hud_.textOnPill(lastRide_, W / 2, H - 150 * k, 26 * k);
      if (r.start) startRide(r.spec, r.card);
      return;
    }
    case State::Loading:
      hud_.textOnPill("Building the ride...", W / 2, H / 2, 40 * k);
      return;
    case State::Riding: {
      const Profile& p = profiles_.list[size_t(profiles_.last)];
      std::string note;
      if (gear_ > 0) note = "Gear " + std::to_string(gear_) + " of " + std::to_string(kGears);
      if (std::fabs(world_.params().difficulty - 1) > 0.01f && spec_.control == 0)
        note += (note.empty() ? "" : "  \xC2\xB7  ") + std::string("difficulty ") +
                std::to_string(int(std::lround(world_.params().difficulty * 100))) + "%";
      HudGuide guide;
      guide.zone = powerZone(world_.ride().power, p.ftp);
      if (world_.ride().heartRate > 0) guide.hrZone = hrZone(world_.ride().heartRate, maxHrOf(p).bpm);
      if (const Segment* seg = world_.stage().course.segmentAt(world_.ride().s); seg && seg->target != 0) {
        Pace pace;
        pace.speed = world_.ride().v;
        pace.watts = world_.ride().power;
        pace.ftp = p.ftp;
        pace.mass = p.mass();
        pace.difficulty = world_.params().difficulty;
        guide.step = stepAt({&world_.stage().course}, world_.ride().s, pace);
      }
      hud_.draw(world_.stage().course, world_.ride(), world_.stageIndex(), world_.params().difficulty, p.ftp, note, &guide);
      if (confirmEnd_) {
        hud_.textOnPill("End the ride?", W / 2, H * 0.42f, 56 * k);
        hud_.textOnPill("A: end it    B: keep riding", W / 2, H * 0.42f + 100 * k, 30 * k);
      } else if (world_.paused) {
        hud_.textOnPill("Paused", W / 2, H * 0.42f, 56 * k);
        hud_.textOnPill("Menu: carry on    B: end the ride", W / 2, H * 0.42f + 100 * k, 30 * k);
      }
      return;
    }
  }
}
