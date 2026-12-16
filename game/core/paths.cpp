#include "paths.h"

#include <cstdio>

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
std::string materialsRoot() {
  auto has = [](const std::string& dir) {
    std::FILE* f = std::fopen((dir + "/impostors.json").c_str(), "rb");
    if (f) std::fclose(f);
    return f != nullptr;
  };
  const std::string packaged = dataRoot() + "/assets/materials";
  if (has(packaged) || !has(saveRoot())) return packaged;
  return saveRoot();
}
const char* trainerVersion() { return TRAINER_VERSION; }
