// Connecting a profile to Strava (OAuth, developers.strava.com/docs/
// authentication) and sending it rides (docs/uploads), over http.h.
//
// The Xbox can't take a browser's redirect, so the sign-in goes round:
// the TV shows Strava's sign-in page as a QR code; the phone signs in;
// Strava sends it to the relay page on GitHub Pages (kStravaRelay, so the
// API app's callback domain is andymantell.github.io); that page sends the
// phone on to the handlebar bridge, whose address is the front of `state`;
// and the bridge hands the code to the game (Trainer Link FORM). Then the
// game swaps the code for tokens here.
//
// Not yet tried against Strava itself: it needs the rider's own API app.
#pragma once
#include <string>

#include "profile.h"

// Where Strava sends the phone after the sign-in (docs/strava/index.html).
constexpr const char* kStravaRelay = "https://andymantell.github.io/cycle-trainer-xbox/strava/";

// The sign-in page, for the QR code. `state` comes back with the code.
std::string stravaAuthorizeUrl(const AppConfig& app, const std::string& state);
// "<bridge IPv4>.<nonce>": what the relay page needs to find the bridge,
// and what tells the game the answer is to its own question.
std::string stravaState(const std::string& bridgeIp);
// Swap the code for tokens; fills link on success, else returns false with
// the reason.
bool stravaExchangeCode(const AppConfig& app, const std::string& code, StravaLink& link, std::string& error);
// Make sure link.accessToken is good for at least an hour. `rejected` (if
// given) is set when Strava turned the refresh token down, so trying again
// won't help: the profile needs connecting again.
bool stravaRefresh(const AppConfig& app, StravaLink& link, std::string& error, bool* rejected = nullptr);

struct UploadResult {
  bool done = false;      // on Strava (or Strava already had it): don't send again
  long long activityId = 0;
  std::string error;      // why not, when not done
  // Not done, and trying again won't help: Strava read the file and turned
  // it down (refused), or no longer accepts this profile's sign-in
  // (unauthorised). Otherwise it's worth trying again later.
  bool refused = false, unauthorised = false;
};
// Upload one FIT file as a virtual ride and wait (up to about a minute)
// for Strava to make it an activity. `pollSeconds` between checks (Strava
// asks for no more than one a second; tests use 0).
UploadResult stravaUpload(const std::string& accessToken, const std::string& fitPath, const std::string& name,
                          const std::string& externalId, double pollSeconds = 2);
