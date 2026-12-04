// Getting a ride onto the rider's phone, for Strava: Strava's API now
// needs a paid subscription, so the ride goes up by hand from the phone
// instead. When the rider says yes to "Save to Strava?", the game sends
// the ride's FIT file and a picture of it to the handlebar bridge (POST
// /upload, firmware/lib/bridge_core/web_pages.h), and the TV shows a QR
// code of the bridge's ride page, where the phone saves both and goes on
// to Strava's upload page.
//
// The Xbox can't be reached from the LAN, but it can reach the bridge, so
// it sends; the bridge keeps the last few rides in memory.
#pragma once
#include <future>
#include <string>

class RideShare {
 public:
  enum class Step { Idle, Sending, Sent, Failed };
  // Send this ride (on a thread of its own). picturePath may be "" (or
  // missing): the ride goes without one.
  void send(const std::string& bridgeIp, long start, const std::string& title, const std::string& fitPath,
            const std::string& picturePath);
  // Every frame: picks up how the sending went.
  void poll();
  void reset();
  Step step() const { return step_; }
  const std::string& error() const { return error_; }
  // The bridge's ride page, for the QR code.
  const std::string& pageUrl() const { return page_; }
  // For tests: wait for the sending, if any.
  void settle() {
    if (job_.valid()) job_.wait();
  }

 private:
  Step step_ = Step::Idle;
  std::string error_, page_;
  std::future<std::string> job_;  // "" sent, else why not
};
