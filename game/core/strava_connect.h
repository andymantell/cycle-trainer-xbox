// Connecting one profile to Strava from the TV (see strava.h for the way
// round through the phone, the relay page and the bridge): begin() makes
// the sign-in address for the QR code; the bridge's FORM brings Strava's
// answer to answer(); the code is swapped for tokens on a thread of its
// own; poll() hands over the result.
#pragma once
#include <future>
#include <string>
#include <vector>

#include "profile.h"

class StravaConnect {
 public:
  enum class Step {
    Idle,        // nothing going on
    Waiting,     // the QR code is up, waiting for the phone
    Exchanging,  // the code is in, swapping it for tokens
    Failed       // message() says why; begin() again to retry
  };
  // A new sign-in for this profile; the bridge at bridgeIp will catch the
  // answer. Any sign-in already going is dropped.
  void begin(const AppConfig& app, const std::string& bridgeIp, const std::string& profileId);
  void cancel();
  // A Strava sign-in FORM from the bridge: code, state, scope, error.
  // False if it isn't the answer to this sign-in (another, or a stale one).
  bool answer(const std::vector<std::string>& fields);
  // Every frame. True once, when the profile is connected: link and
  // profileId are filled.
  bool poll(StravaLink* link, std::string* profileId);

  Step step() const { return step_; }
  const std::string& url() const { return url_; }      // for the QR code, while Waiting
  const std::string& message() const { return message_; }
  const std::string& profileId() const { return profileId_; }

 private:
  struct Got {
    bool ok = false;
    StravaLink link;
    std::string error;
  };
  Step step_ = Step::Idle;
  AppConfig app_;
  std::string state_, url_, message_, profileId_;
  std::future<Got> exchange_;
};
