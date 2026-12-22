// A rider's rides so far: the weeks against their goal, every ride, their
// bests, and (under 14) their stickers. The TV shows it; the handlebars
// pick which page.
#pragma once
#include <string>
#include <vector>

#include "bests.h"
#include "handlebar.h"
#include "hud.h"
#include "input.h"
#include "profile.h"
#include "ride_log.h"
#include "training.h"

class HistoryScreen {
 public:
  explicit HistoryScreen(Hud& hud) : hud_(hud) {}
  void open(const Profiles& ps, long now);  // the rider picked last
  // Draws it; true once they're done looking.
  bool frame(const Input& in, const std::vector<MenuEvent>& touches);
  GameMenu handlebar() const;

 private:
  enum Tab { Weeks, Rides, BestsTab, Stickers };
  Hud& hud_;
  Profile p_;
  long now_ = 0;
  int tab_ = Weeks, top_ = 0;
  std::vector<RideSummary> rides_, history_;  // oldest first, newest first
  std::vector<WeekSummary> weekList_;
  std::vector<TrainingState> trend_;
  int streak_ = 0;
  Bests bests_;
  int tabs() const;
  void hint(const std::string& h) const;
  void scroll(const Input& in, int shown, int n);
  void weeksView();
  void ridesTable(const Input& in);
  void bestsView(const Input& in);
  void stickersView();
};
