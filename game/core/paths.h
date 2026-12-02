// Where the game finds its files. The host (the Xbox app, the desktop exe,
// a test) says where at startup; core code only asks.
#pragma once
#include <string>

// The folder holding assets/ and courses/ (read-only).
std::string dataRoot();
// The folder the game may write: profiles, rides, settings.
std::string saveRoot();
void setDataRoot(const std::string& dir);
void setSaveRoot(const std::string& dir);
// The version the build was given (TRAINER_VERSION), "dev" if none.
const char* trainerVersion();
