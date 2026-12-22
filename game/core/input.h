// What the rider asks for, whatever they pressed: the hosts turn the
// gamepad (and the keyboard, on the desktop) into which actions are held
// each frame, and the handlebar bridge's taps (INPUT events) into one-off
// presses. The game only ever asks about actions.
#pragma once
#include <array>
#include <mutex>
#include <vector>

#include "handlebar.h"

enum class Action {
  Up, Down, Left, Right,  // menus; while riding, up/down move along the road to inspect it, left/right look round
  Accept,                 // A / Enter
  Back,                   // B / Esc
  Pause,                  // Menu (Start) / Space / the bridge's pause tap: toggles
  ShiftUp, ShiftDown,     // RB, LB / ] [ / the bridge's taps
  Camera,                 // Y / C
  Harder, Easier,         // right, left on the d-pad while riding / + -
  Count
};
constexpr int kActions = int(Action::Count);

class Input {
 public:
  using Held = std::array<bool, kActions>;
  // Once a frame, from the host: what is held now, and the time (seconds).
  void update(const Held& held, double now);
  // A press from elsewhere (the bridge's thread is fine): seen as pressed
  // on the next update.
  void tap(Action a);
  // Went down this frame, or (the four directions) repeating while held.
  bool pressed(Action a) const { return pressed_[size_t(a)]; }
  bool held(Action a) const { return held_[size_t(a)]; }
  bool any() const;  // anything pressed this frame
  // A touch on the bridge's menu (any thread): in menuEvents() after the next update.
  void menuTap(const MenuEvent& e);
  const std::vector<MenuEvent>& menuEvents() const { return menuEvents_; }

  // A touch on the bridge's arrows (any thread), likewise.
  void choiceTap(const ChoiceEvent& e);
  const std::vector<ChoiceEvent>& choiceEvents() const { return choiceEvents_; }

 private:
  Held held_{}, pressed_{};
  std::array<double, kActions> downAt_{}, repeatAt_{};
  std::mutex m_;
  std::vector<Action> taps_;
  std::vector<MenuEvent> menuTaps_, menuEvents_;
  std::vector<ChoiceEvent> choiceTaps_, choiceEvents_;
};
