#include "threads.h"

#include <algorithm>
#include <thread>
#include <vector>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#endif

int backgroundThreads() { return std::clamp(int(std::thread::hardware_concurrency()) - 1, 1, 8); }

namespace {
thread_local bool tLowered = false;
thread_local const std::atomic<bool>* tCalledOff = nullptr;
}

bool thisThreadLowered() { return tLowered; }

void lowerThisThread() {
  tLowered = true;
#ifdef _WIN32
  SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
#endif
}

void quietThisThread() {
#ifdef _WIN32
  SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
#endif
}

void watchForCallingOff(const std::atomic<bool>* off) { tCalledOff = off; }

void stopIfCalledOff() {
  if (tCalledOff && *tCalledOff) throw CalledOff{};
}

void parallelRows(int n, const std::function<void(int)>& fn) {
  stopIfCalledOff();
  const std::atomic<bool>* off = tCalledOff;
  const int threads = backgroundThreads();
  std::vector<std::thread> pool;
  for (int t = 0; t < threads; t++)
    pool.emplace_back([&, t] {
      lowerThisThread();
      for (int r = t; r < n && !(off && *off); r += threads) fn(r);
    });
  for (auto& th : pool) th.join();
  stopIfCalledOff();
}

void loadRows(int n, const std::function<void(int)>& fn) {
  if (thisThreadLowered()) {
    for (int r = 0; r < n; r++) fn(r);
  } else {
    parallelRows(n, fn);
  }
}
