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
// Whether lowerThisThread was called on this thread (a background build).
bool thisThreadLowered();
// Runs fn(row) for rows [0, n) on backgroundThreads() threads (lowered),
// and returns when all are done.
void parallelRows(int n, const std::function<void(int)>& fn);
// parallelRows for work a load waits on; on a lowered thread (the stage
// built ahead) the rows run one after another on that thread instead, so a
// build while riding never takes every core (ce1d3c7: six 42-94 ms frames).
void loadRows(int n, const std::function<void(int)>& fn);
