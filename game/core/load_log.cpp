#include "load_log.h"
#include "threads.h"

#include <chrono>
#include <cstdio>
#include <mutex>

namespace {
std::mutex gM;
std::vector<std::string> gMarks;
double gLast = -1;
double now() {
  static const auto t0 = std::chrono::steady_clock::now();
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}
void put(const std::string& what, double took, double at) {
  char b[64];
  std::snprintf(b, sizeof b, " %.2f s (at %.1f s)", took, at);
  gMarks.push_back("load: " + what + b);
}
}  // namespace

void loadMark(const std::string& what) {
  // (Not a stage built ahead while riding: its lines would go to the log
  // file on the frame's thread, mid-ride. Tour 3ea2a1d's one stall.)
  if (thisThreadLowered()) return;
  std::lock_guard<std::mutex> l(gM);
  const double t = now();
  put(what, gLast < 0 ? t : t - gLast, t);
  gLast = t;
}

std::vector<std::string> takeLoadMarks() {
  std::lock_guard<std::mutex> l(gM);
  std::vector<std::string> out;
  out.swap(gMarks);
  return out;
}

LoadTimer::LoadTimer(std::string what) : what_(std::move(what)), from_(now()) {}

LoadTimer::~LoadTimer() {
  if (thisThreadLowered()) return;
  std::lock_guard<std::mutex> l(gM);
  const double t = now();
  put(what_, t - from_, t);
}
