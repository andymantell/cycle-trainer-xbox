// The handlebar bridge's menus (Trainer Link 1.1, protocol/SPEC.md, MENU):
// what the game asks the bridge's screen to show, and the rider's touches
// on it, without the protocol's bytes (spike.h converts). The game owns
// the menu; the bridge only draws it and reports touches.
#pragma once
#include <string>
#include <vector>

// A touch on the bridge's menu (INPUT events 4 to 9).
struct MenuEvent {
  enum Kind { Back = 4, Choose = 5, Act = 6, Less = 7, More = 8, Focus = 9 } kind = Back;
  int value = 0;  // Choose, Focus: the item
  int menu = 0;   // the id of the menu it answers
};

// The forms the bridge's web pages send (Trainer Link FORM, tl_form_kind).
constexpr int kFormStravaApp = 1;     // client id, client secret
constexpr int kFormStravaSignIn = 2;  // code, state, scope, error

// What the bridge's screen shows (MENU), while the game isn't riding.
struct GameMenu {
  enum Layout { None = 0, List = 1, Cards = 2, Value = 3, Summary = 4, Grid = 5 } layout = None;
  int id = 0;         // 1..255: the game's, changed whenever the menu is a different one
  int selected = -1;  // the item marked, -1 none
  bool back = false;  // show Back
  std::string title, action;  // action: the button's label, empty for none
  struct Item {
    std::string label, detail;
  };
  std::vector<Item> items;  // at most 16
  int key = 0;  // which menu this is, so the game knows when to change id
};
