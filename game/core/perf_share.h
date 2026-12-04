// Sending a performance report (perf_report.h) to the handlebar bridge,
// which keeps the last few and serves them on the home network at /perf
// (firmware/lib/bridge_core/web_pages.h). From there it can be read on
// any computer on the Wi-Fi, without copying files off the Xbox.
//
// The Xbox can't be reached from the LAN, but it can reach the bridge, so
// it sends: POST /perf?id=<start>&size=<bytes>&title=<kind>, the text as
// a multipart file, as rides go to /upload (ride_share.h).
#pragma once
#include <future>
#include <string>

class PerfShare {
 public:
  enum class Step { Idle, Sending, Sent, Failed };
  // On a thread of its own.
  void send(const std::string& bridgeIp, long id, const std::string& title, const std::string& text);
  void poll();  // every frame
  void reset() { step_ = Step::Idle, error_.clear(), page_.clear(), job_ = {}; }
  Step step() const { return step_; }
  const std::string& error() const { return error_; }
  // Where the bridge shows it: http://<bridge>/perf
  const std::string& pageUrl() const { return page_; }
  void settle() {  // tests
    if (job_.valid()) job_.wait();
  }

 private:
  Step step_ = Step::Idle;
  std::string error_, page_;
  std::future<std::string> job_;
};

// The request itself (tests check it).
struct HttpRequest;
HttpRequest perfRequest(const std::string& bridgeIp, long id, const std::string& title, const std::string& text);
