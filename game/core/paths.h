// Where the game finds its files. The host (the Xbox app, the desktop exe,
// a test) says where at startup; core code only asks.
#pragma once
#include <string>

// The folder holding assets/ and courses/ (read-only).
std::string dataRoot();
// The folder the game may write: profiles, rides, settings.
std::string saveRoot();
void setDataRoot(const std::string& dir);
// The photo materials and impostors (assets/materials: albedo.dds,
// plants_*.dds, impostor_*.dds, impostors.json): the package's, else the
// ones sent straight into saveRoot() for a lean test package
// (tools/xbox_build.py --lean, tools/xbox.py sync-assets), else the
// package's path anyway (missing: the game draws plain).
std::string materialsRoot();
void setSaveRoot(const std::string& dir);
// The version the build was given (TRAINER_VERSION), "dev" if none.
const char* trainerVersion();
