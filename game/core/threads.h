#pragma once
#include <atomic>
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
// The priority alone: for a build on a thread of its own that a load waits
// on, so may take every core (loadRows), but behind a screen being drawn.
void quietThisThread();
// Whether lowerThisThread was called on this thread (a background build).
bool thisThreadLowered();
// Runs fn(row) for rows [0, n) on backgroundThreads() threads (lowered),
// and returns when all are done.
void parallelRows(int n, const std::function<void(int)>& fn);
// parallelRows for work a load waits on; on a lowered thread (the stage
// built ahead) the rows run one after another on that thread instead, so a
// build while riding never takes every core (ce1d3c7: six 42-94 ms frames).
void loadRows(int n, const std::function<void(int)>& fn);

// A long build that may be called off part way (the ride behind the ride
// screen, once a ride has been picked: StageDemo::beginBehind). The thread
// building says what to watch; the build looks now and then (stopIfCalledOff,
// and before and after parallelRows) and throws CalledOff out of the lot.
// Only that thread throws: the rows' own just stop short.
struct CalledOff {};
void watchForCallingOff(const std::atomic<bool>* off);  // nullptr: no more
void stopIfCalledOff();
