// Who's riding: the household's riders, each with their own weight, FTP,
// rides, bests and settings. Pick one, add one, change one; and the sound
// volumes, which are everyone's. On the TV with a gamepad and on the
// handlebars, except a name, which is spelled out on the TV.
#pragma once
#include <string>
#include <utility>
#include <vector>

#include "handlebar.h"
#include "hud.h"
#include "input.h"
#include "profile.h"
#include "synth.h"

class RidersScreen {
 public:
  enum class Go { Stay, Ride, History };  // on to the ride screen, or to the rider's rides
  static constexpr int kMaxRiders = 8;

  RidersScreen(Profiles& ps, Hud& hud) : profiles_(ps), hud_(hud) {}
  void open(const sfx::Mix& mix, long now);  // on the rider picked last
  Go frame(const Input& in, const std::vector<MenuEvent>& touches);
  GameMenu handlebar() const;
  // The volumes as they stand, and whether a step just changed them (once).
  const sfx::Mix& mix() const { return mix_; }
  bool mixChanged() { return std::exchange(mixChanged_, false); }

 private:
  enum class At { List, Edit, Name, Value, Sound } at_ = At::List;
  enum Field { Name, Age, Weight, BikeWeight, Ftp, MaxHr, Kit, Goal, Friend, Save, Remove, Fields };
  enum Level { On, Master, Ambient, Bike, Game, Done, Levels };
  Profiles& profiles_;
  Hud& hud_;
  int cursor_ = 0;
  std::vector<std::string> about_;  // a line for each rider: their week, stickers
  long now_ = 0;
  sfx::Mix mix_;
  bool mixChanged_ = false;
  // Editing: a copy, kept on Save.
  Profile draft_;
  int editing_ = -1;  // which rider; -1 a new one
  int estimate_ = 0;  // the FTP their rides say
  bool sureRemove_ = false;
  std::string name_;  // as it's being spelled
  int letter_ = 0;

  // The list's rows: the riders, then these.
  int riders() const { return int(profiles_.list.size()); }
  enum Extra { Add, EditThis, Rides, Sound, Extras };
  std::string extraText(int e) const;
  int fields() const { return riders() > 1 && editing_ >= 0 ? Fields : Fields - 1; }
  void describe();
  Go chooseRow(int row);
  void edit(int which);
  void chooseField(int f);
  void step(int f, int dir);
  std::string fieldText(int f) const;
  void stepLevel(int l, int dir);
  std::string levelText(int l) const;
  void typeLetter(int l);
  void saveDraft();
  void title(const std::string& t, const std::string& sub) const;
  void hint(const std::string& h) const;
  void drawList() const;
  void drawEdit() const;
  void drawName() const;
  void drawSound() const;
};
