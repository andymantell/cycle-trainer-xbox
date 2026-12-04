// The game's Strava: the bridge's forms (the API app, a sign-in's answer),
// the upload queue, and the Strava screen, on the TV and the handlebars.
// See strava.h for the way a sign-in goes round through the phone.
#include <algorithm>

#include "game.h"
#include "qrcodegen.hpp"

namespace {
// Where the Strava screen is, for both screens.
enum class Phase { Setup, NotConnected, Waiting, Exchanging, Failed, Connected };
}  // namespace

static Phase phaseOf(const Profiles& ps, const Profile& p, const StravaConnect& c) {
  if (!ps.app.stravaReady()) return Phase::Setup;
  const bool mine = c.profileId() == p.id;
  if (mine && c.step() == StravaConnect::Step::Waiting) return Phase::Waiting;
  if (mine && c.step() == StravaConnect::Step::Exchanging) return Phase::Exchanging;
  if (p.strava.connected()) return Phase::Connected;
  if (mine && c.step() == StravaConnect::Step::Failed) return Phase::Failed;
  return Phase::NotConnected;
}

void TrainerGame::bridgeForm(int kind, std::vector<std::string> fields) {
  std::lock_guard<std::mutex> l(formsMutex_);
  forms_.emplace_back(kind, std::move(fields));
}

void TrainerGame::stravaUpdate() {
  std::vector<std::pair<int, std::vector<std::string>>> forms;
  {
    std::lock_guard<std::mutex> l(formsMutex_);
    forms.swap(forms_);
  }
  for (auto& [kind, f] : forms) {
    if (kind == kFormStravaApp && f.size() >= 2 && !f[0].empty() && !f[1].empty()) {
      profiles_.app.stravaClientId = f[0];
      profiles_.app.stravaClientSecret = f[1];
      bool ok = profiles_.saveApp();
      hud_.toast(ok ? "Strava app saved" : "Couldn't save the Strava app", "Y on the ride screen connects a profile", 6);
    } else if (kind == kFormStravaSignIn) {
      if (!connect_.answer(f)) std::printf("strava: a sign-in answer that isn't for the one going (if any)\n");
    }
  }
  StravaLink link;
  std::string id;
  if (connect_.poll(&link, &id)) {
    for (auto& p : profiles_.list) {
      if (p.id != id) continue;
      link.enabled = true;
      p.strava = link;
      profiles_.save();
      hud_.toast("Connected to Strava", link.athlete, 5);
      strava_.nudge();
    }
  }
  strava_.poll(profiles_);
}

void TrainerGame::openStrava() {
  state_ = State::Strava;
  stravaRow_ = 0;
}

std::vector<std::pair<std::string, std::string>> TrainerGame::stravaRows() const {
  const Profile& p = profiles_.list[size_t(profiles_.last)];
  switch (phaseOf(profiles_, p, connect_)) {
    case Phase::NotConnected: return {{"Connect Strava", ""}};
    case Phase::Failed: return {{"Try again", ""}};
    case Phase::Connected: return {{"Uploads", p.strava.enabled ? "On" : "Off"}, {"Disconnect", ""}};
    default: return {};
  }
}

void TrainerGame::stravaRow(int row) {
  Profile& p = profile();
  switch (phaseOf(profiles_, p, connect_)) {
    case Phase::NotConnected:
    case Phase::Failed:
      if (bridgeIp_.empty()) {
        hud_.toast("The handlebars aren't connected", "The Strava sign-in comes back through them", 5);
        return;
      }
      if (p.id.empty()) profiles_.save();  // a lasting id, for the answer to find it
      connect_.begin(profiles_.app, bridgeIp_, p.id);
      return;
    case Phase::Connected:
      if (row == 0) {
        p.strava.enabled = !p.strava.enabled;
      } else {
        p.strava = StravaLink{};  // forgets the tokens; Strava's own access can be revoked on strava.com
        stravaRow_ = 0;
      }
      profiles_.save();
      return;
    default:
      return;
  }
}

void TrainerGame::stravaTouches(const Input& in) {
  const Profile& p = profiles_.list[size_t(profiles_.last)];
  const Phase ph = phaseOf(profiles_, p, connect_);
  const int rows = int(stravaRows().size());
  bool back = in.pressed(Action::Back);
  int chosen = -1;
  for (const MenuEvent& e : touches_) {
    if (e.kind == MenuEvent::Back) back = true;
    else if (e.kind == MenuEvent::Choose && e.value >= 0 && e.value < rows) chosen = e.value;
  }
  touches_.clear();
  if (rows > 0) {
    if (in.pressed(Action::Down)) stravaRow_ = std::min(stravaRow_ + 1, rows - 1);
    if (in.pressed(Action::Up)) stravaRow_ = std::max(stravaRow_ - 1, 0);
    stravaRow_ = std::clamp(stravaRow_, 0, rows - 1);
    if (in.pressed(Action::Accept)) chosen = stravaRow_;
  }
  if (back) {
    // From the QR code: back to the Strava screen. Else back to the rides.
    if (ph == Phase::Waiting || ph == Phase::Failed) connect_.cancel();
    else state_ = State::Menu;
    return;
  }
  if (chosen >= 0) stravaRow(chosen);
}

GameMenu TrainerGame::stravaMenu() const {
  const Profile& p = profiles_.list[size_t(profiles_.last)];
  const Phase ph = phaseOf(profiles_, p, connect_);
  GameMenu m;
  m.key = 900000 + int(ph);
  m.back = true;
  switch (ph) {
    case Phase::Setup:
      m.layout = GameMenu::Summary;
      m.title = "Strava setup";
      m.items = {{"On a phone, open", bridgeIp_.empty() ? std::string("(no bridge)") : bridgeIp_ + "/strava"}};
      break;
    case Phase::Waiting:
      m.title = "Scan the code on the TV";  // layout none: a note
      break;
    case Phase::Exchanging:
      m.title = "Connecting to Strava...";
      break;
    default: {
      m.layout = GameMenu::List;
      m.title = ph == Phase::Connected ? "Strava" : ph == Phase::Failed ? "Didn't connect" : "Strava";
      for (auto& [label, detail] : stravaRows()) m.items.push_back({label, detail});
      m.selected = stravaRow_;
      break;
    }
  }
  return m;
}

void TrainerGame::drawStrava() {
  const float k = GetScreenHeight() / 1080.0f, W = float(GetScreenWidth()), H = float(GetScreenHeight());
  const Profile& p = profiles_.list[size_t(profiles_.last)];
  const Phase ph = phaseOf(profiles_, p, connect_);
  hud_.titleBand();
  hud_.textOnScene("Strava", W / 2, 70 * k, 84 * k, WHITE, 1);
  hud_.textOnScene(p.name, W / 2, 170 * k, 30 * k, {255, 255, 255, 235}, 1);
  const float pw = 1000 * k, x = W / 2 - pw / 2, y0 = 250 * k;
  auto lines = [&](const std::vector<std::string>& ls, float y) {
    hud_.panel({x, y, pw, float(ls.size()) * 46 * k + 36 * k});
    for (size_t i = 0; i < ls.size(); i++) hud_.textFit(ls[i], W / 2, y + 18 * k + float(i) * 46 * k, 30 * k, pw - 60 * k, kInk, 1);
    return y + float(ls.size()) * 46 * k + 36 * k;
  };
  std::string hint = "B: back";
  switch (ph) {
    case Phase::Setup: {
      std::vector<std::string> ls = {"First, your Strava API app (once for the Xbox).",
                                     "Make one at strava.com/settings/api, with the",
                                     "Authorization Callback Domain andymantell.github.io."};
      if (bridgeIp_.empty()) ls.push_back("Then connect the handlebars, and come back here.");
      else ls.push_back("Then on a phone or laptop on this Wi-Fi, open  http://" + bridgeIp_ + "/strava");
      lines(ls, y0);
      break;
    }
    case Phase::Waiting: {
      // The sign-in page as a QR code, dark on light, with the quiet zone.
      const qrcodegen::QrCode qr = qrcodegen::QrCode::encodeText(connect_.url().c_str(), qrcodegen::QrCode::Ecc::LOW);
      const int n = qr.getSize();
      const float side = 520 * k, cell = side / float(n + 8), qx = W / 2 - side / 2, qy = y0;
      DrawRectangleRec({qx, qy, side, side}, WHITE);
      for (int yy = 0; yy < n; yy++)
        for (int xx = 0; xx < n; xx++)
          if (qr.getModule(xx, yy)) DrawRectangleRec({qx + cell * float(xx + 4), qy + cell * float(yy + 4), cell + 0.5f, cell + 0.5f}, BLACK);
      lines({"Scan with your phone and sign in to Strava.", "Keep the phone on this Wi-Fi: it comes back through the handlebars."},
            qy + side + 24 * k);
      hint = "B: cancel";
      break;
    }
    case Phase::Exchanging:
      lines({"Connecting to Strava..."}, y0);
      break;
    default: {
      std::vector<std::string> ls;
      if (ph == Phase::Connected) {
        ls.push_back("Connected as " + (p.strava.athlete.empty() ? std::string("a Strava athlete") : p.strava.athlete));
        std::string st = strava_.status(p);
        if (!st.empty()) ls.push_back(st);
      } else if (ph == Phase::Failed) {
        ls.push_back(connect_.message());
      } else {
        ls.push_back("Not connected. Rides can go to Strava once this profile is.");
        if (bridgeIp_.empty()) ls.push_back("The handlebars need to be connected first: the sign-in comes back through them.");
      }
      float y = lines(ls, y0) + 30 * k;
      const auto rows = stravaRows();
      const float rh = 64 * k, rw = 600 * k, rx = W / 2 - rw / 2;
      for (size_t i = 0; i < rows.size(); i++) {
        Rectangle r{rx, y + float(i) * (rh + 14 * k), rw, rh};
        hud_.panel(r);
        if (int(i) == stravaRow_) DrawRectangleRoundedLinesEx(r, 0.3f, 8, 4 * k, kAccent);
        hud_.text(rows[i].first, rx + 28 * k, r.y + 14 * k, 32 * k, kInk);
        if (!rows[i].second.empty()) hud_.text(rows[i].second, rx + rw - 28 * k, r.y + 14 * k, 32 * k, kSoft, -1);
      }
      hint = "Up/Down: choose   A: select   B: back";
      break;
    }
  }
  float hw = hud_.measure(hint, 24 * k) + 60 * k;
  hud_.panel({W / 2 - hw / 2, H - 80 * k, hw, 50 * k});
  hud_.text(hint, W / 2, H - 68 * k, 24 * k, kSoft, 1);
}
