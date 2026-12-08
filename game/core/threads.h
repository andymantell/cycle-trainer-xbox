#pragma once
#include <functional>
// Background work (building the stage ahead) must not take the CPU from
// the thread that renders: on the Xbox a game gets few cores, and a build
// that fills them all left the frame waiting tens of milliseconds.

// How many threads a background build may use: one core fewer than there
// are, so the render thread keeps one to itself (at least 1, at most 8).
int backgroundThreads();
// Lowers the calling thread's priority below the render thread's (Windows
// and the Xbox; elsewhere nothing).
void lowerThisThread();
// fn(i) for i in [0, n) across backgroundThreads() lowered threads,
// interleaved (i, i + threads, ...); returns when all are done. fn must
// only read what it shares.
void parallelFor(int n, const std::function<void(int)>& fn);
