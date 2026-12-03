// The sound engine's recordings (assets/sounds/*.ogg), decoded with
// stb_vorbis instead of raylib. Playing the engine is the host's: XAudio2
// on Windows and the Xbox (xaudio/audio_out.h); the tests just render it.
#pragma once
#include <memory>
#include <string>

#include "synth.h"

namespace sound {

// One recording, decoded to the engine's rate in stereo; null if it can't be read.
std::shared_ptr<const sfx::Recording> loadRecording(const std::string& path);
// Every recording in `dir` the engine knows of, handed to it; how many there were.
int loadRecordings(sfx::Engine& e, const std::string& dir);

}  // namespace sound
