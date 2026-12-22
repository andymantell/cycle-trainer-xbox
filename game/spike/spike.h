// What the hosts share about the bridge and the pad, beside the game:
// the bridge's state as a colour (grey looking for it, amber
// talking to it with no trainer, green with the trainer ready, red if it
// refused our protocol version), one line for the log, the bridge's
// screen and taps, and the bridge's state in words.
#pragma once
#include "bridge_central.h"
#include "game.h"
#include "hud.h"
#include "input.h"
#include "stage_demo.h"

struct PadState {
  bool connected = false;
  float lx = 0, ly = 0;  // -1..1, up is +
  float rt = 0;          // 0..1
  bool a = false, b = false;
  bool view = false;  // the View (Back) button: the timings on and off
};

void bridgeBadge(const BridgeCentral::Status& bridge, float rgba[4]);
// One line for the log: "bridge up (Fake bridge), trainer ready: Fake Hub; pad: A".
std::string spikeLine(const BridgeCentral::Status& bridge, const PadState& pad);


// The bridge's screen, from the game's.
tl_display toDisplay(const GameDisplay& d);
// A tap on the bridge (tl_input) as the action it stands for; false if
// it's none we know.
bool inputAction(int event, Action* out);
// The bridge's menu, from the game's (strings cut to fit).
tl_menu toMenu(const GameMenu& m);
// A menu event on the bridge (1.1) as the game's; false if it's not one.
bool menuEvent(const tl_input_event& e, MenuEvent* out);
// The choice of ways (1.3), and a touch on one of its arrows; false if
// it's not one.
tl_choice toChoice(const GameChoice& c);
bool choiceEvent(const tl_input_event& e, ChoiceEvent* out);
// The bridge's state in words, bottom left (over the menu or the HUD).
void drawBridgeLine(Hud& hud, const BridgeCentral::Status& bridge, bool riding = false);
// The renderer's timings (Renderer::gpuLine and the frame rate), top
// centre, while the player has them on (View on the pad, F3 on the desktop).
// row 0 is the top line, each row below the last.
void drawPerfLine(Hud& hud, const std::string& line, int row = 0);
// The last few seconds' frame times as bars (newest on the right), under
// the readout's rows, with lines at one and two vblanks (16.7, 33.3 ms):
// with vsync on, a frame that misses one shows as a bar up to the second.
void drawFrameGraph(Hud& hud, const float* ms, int n, int row);
