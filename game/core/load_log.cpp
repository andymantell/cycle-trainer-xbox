#include "load_log.h"
#include "threads.h"

#include <chrono>
#include <cstdio>
#include <mutex>

namespace {
std::mutex gM;
std::vector<std::string> gMarks;
std::function<void(const std::string&)> gSink;
std::function<std::string()> gNote;
double gLast = -1;  // the last mark of any thread
thread_local double tLast = -1;  // and of this one: a load is on several at once
double now() {
  static const auto t0 = std::chrono::steady_clock::now();
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}
void put(const std::string& what, double took, double at) {
  char b[64];
  std::snprintf(b, sizeof b, " %.2f s (at %.1f s)", took, at);
  std::string line = "load: " + what + b;
  if (gNote) line += gNote();
  if (gSink) gSink(line);
  else gMarks.push_back(std::move(line));
}
}  // namespace

void loadMark(const std::string& what) {
  // (Not a stage built ahead while riding: its lines would go to the log
  // file on the frame's thread, mid-ride. Tour 3ea2a1d's one stall.)
  if (thisThreadLowered()) return;
  std::lock_guard<std::mutex> l(gM);
  const double t = now();
  const double from = tLast >= 0 ? tLast : gLast;
  put(what, from < 0 ? t : t - from, t);
  gLast = tLast = t;
}

void setLoadSink(std::function<void(const std::string&)> sink, std::function<std::string()> note) {
  std::lock_guard<std::mutex> l(gM);
  gSink = std::move(sink), gNote = std::move(note);
  if (gSink)
    for (const std::string& m : gMarks) gSink(m);
  if (gSink) gMarks.clear();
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
