#include "strava_connect.h"

#include <chrono>
#include <thread>

#include "strava.h"

void StravaConnect::begin(const AppConfig& app, const std::string& bridgeIp, const std::string& profileId) {
  cancel();
  app_ = app;
  profileId_ = profileId;
  state_ = stravaState(bridgeIp);
  url_ = stravaAuthorizeUrl(app, state_);
  message_.clear();
  step_ = Step::Waiting;
}

void StravaConnect::cancel() {
  // An exchange already going finishes on its own; its answer is dropped.
  step_ = Step::Idle;
  state_.clear();
  url_.clear();
}

bool StravaConnect::answer(const std::vector<std::string>& f) {
  auto field = [&](size_t i) { return i < f.size() ? f[i] : std::string(); };
  const std::string code = field(0), state = field(1), scope = field(2), error = field(3);
  if (step_ != Step::Waiting || state.empty() || state != state_) return false;
  state_.clear();  // one answer per sign-in
  if (!error.empty()) {
    step_ = Step::Failed;
    message_ = error == "access_denied" ? "Strava wasn't given permission" : "Strava said " + error;
    return true;
  }
  if (scope.find("activity:write") == std::string::npos) {
    step_ = Step::Failed;
    message_ = "Strava needs permission to upload: tick it when signing in";
    return true;
  }
  step_ = Step::Exchanging;
  std::packaged_task<Got()> task([app = app_, code] {
    Got g;
    g.ok = stravaExchangeCode(app, code, g.link, g.error);
    return g;
  });
  exchange_ = task.get_future();
  std::thread(std::move(task)).detach();  // quitting mid-exchange doesn't wait for it
  return true;
}

bool StravaConnect::poll(StravaLink* link, std::string* profileId) {
  if (!exchange_.valid() || exchange_.wait_for(std::chrono::seconds(0)) != std::future_status::ready) return false;
  Got g = exchange_.get();
  if (step_ != Step::Exchanging) return false;  // cancelled meanwhile
  if (!g.ok) {
    step_ = Step::Failed;
    message_ = "Couldn't connect: " + g.error;
    return false;
  }
  step_ = Step::Idle;
  *link = g.link;
  *profileId = profileId_;
  return true;
}
