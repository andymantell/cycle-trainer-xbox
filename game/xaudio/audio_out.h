// Plays a stereo float stream through XAudio2 (Windows 10 and the Xbox):
// the game's sound engine renders each buffer on XAudio2's own thread as
// the last one finishes, three buffers of 512 frames (about 23 ms each at
// 22 050 Hz) in the queue. With no audio device, start() fails and the
// game carries on silently.
#pragma once
#include <functional>
#include <memory>
#include <string>

class AudioOut {
 public:
  // lr: `frames` interleaved stereo frames, -1..1, to fill.
  using Render = std::function<void(float* lr, int frames)>;
  AudioOut();
  ~AudioOut();
  bool start(int rate, Render render, std::string* err);
  void stop();
  bool running() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
