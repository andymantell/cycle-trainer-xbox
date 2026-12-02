// The ride screen: a card for each kind of ride, its settings under it,
// and Start. From cycle-trainer's Menu::workoutScreen, driven by actions
// (input.h) rather than keys and the mouse, so a gamepad does all of it.
// The profiles screen, the named routes and the rest of the menus come
// with phase 2.
#pragma once
#include "hud.h"
#include "input.h"
#include "profile.h"
#include "workout.h"

struct MenuResult {
  bool start = false;  // ride this
  bool back = false;   // B on the ride screen
  int card = 0;        // which card, for kRideCards
  WorkoutSpec spec;
};

class RideMenu {
 public:
  RideMenu(Profiles& profiles, Hud& hud) : profiles_(profiles), hud_(hud) {}
  // Draws the screen (2D, over whatever is behind) and takes this frame's actions.
  MenuResult frame(const Input& in);
  Profile& profile() { return profiles_.list[size_t(profiles_.last)]; }
  void open();  // on the card the rider picked last

 private:
  Profiles& profiles_;
  Hud& hud_;
  int cursor_ = 0;  // 0 the cards, 1.. the settings, then Start
  int mode_ = 0;    // the card
  void title(const std::string& t, const std::string& sub);
  void hint(const std::string& h);
};
