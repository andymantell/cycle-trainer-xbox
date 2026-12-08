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

void lowerThisThread() {
#ifdef _WIN32
  SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
#endif
}

void parallelFor(int n, const std::function<void(int)>& fn) {
  const int threads = std::min(backgroundThreads(), std::max(n, 1));
  std::vector<std::thread> pool;
  for (int k = 0; k < threads; k++)
    pool.emplace_back([&, k] {
      lowerThisThread();
      for (int i = k; i < n; i += threads) fn(i);
    });
  for (auto& th : pool) th.join();
}
