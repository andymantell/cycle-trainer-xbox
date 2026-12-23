#include "input.h"

namespace {
// A held direction repeats after this long, this often (menus).
constexpr double kRepeatAfter = 0.4, kRepeatEvery = 0.09;
bool repeats(int a) { return a <= int(Action::Right); }
}  // namespace

void Input::update(const Held& held, double now) {
  std::vector<Action> taps;
  {
    std::lock_guard<std::mutex> l(m_);
    taps.swap(taps_);
    menuEvents_.clear();
    menuEvents_.swap(menuTaps_);
    choiceEvents_.clear();
    choiceEvents_.swap(choiceTaps_);
  }
  for (int a = 0; a < kActions; a++) {
    const bool was = held_[size_t(a)], is = held[size_t(a)];
    bool p = is && !was;
    if (p) downAt_[size_t(a)] = now, repeatAt_[size_t(a)] = now + kRepeatAfter;
    if (is && was && repeats(a) && now >= repeatAt_[size_t(a)]) p = true, repeatAt_[size_t(a)] = now + kRepeatEvery;
    pressed_[size_t(a)] = p;
    held_[size_t(a)] = is;
  }
  for (Action a : taps) pressed_[size_t(a)] = true;
}

void Input::tap(Action a) {
  std::lock_guard<std::mutex> l(m_);
  taps_.push_back(a);
}

void Input::menuTap(const MenuEvent& e) {
  std::lock_guard<std::mutex> l(m_);
  menuTaps_.push_back(e);
}

void Input::choiceTap(const ChoiceEvent& e) {
  std::lock_guard<std::mutex> l(m_);
  choiceTaps_.push_back(e);
}

bool Input::any() const {
  for (bool p : pressed_)
    if (p) return true;
  return false;
}
