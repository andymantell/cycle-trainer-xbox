#include "paths.h"

#ifndef TRAINER_VERSION
#define TRAINER_VERSION "dev"
#endif
#ifndef TRAINER_DATA
#define TRAINER_DATA "."
#endif

namespace {
std::string& data() {
  static std::string d = TRAINER_DATA;
  return d;
}
std::string& save() {
  static std::string s = ".";
  return s;
}
}  // namespace

std::string dataRoot() { return data(); }
std::string saveRoot() { return save(); }
void setDataRoot(const std::string& dir) { data() = dir; }
void setSaveRoot(const std::string& dir) { save() = dir; }
const char* trainerVersion() { return TRAINER_VERSION; }
