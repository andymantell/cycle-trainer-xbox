// Draws each screen in a few states as SVG files, to see the layout
// without the board:  ./ui_preview out/   (CI keeps them as an artifact)
#include <stdio.h>
#include <string.h>

#include <string>

#include "svg_canvas.h"
#include "ui.h"

using namespace bridge;

namespace {

View riding() {
  View v;
  v.wifi = true;
  v.ssid = "HomeNet";
  v.ip = "192.168.1.50";
  v.trainer.state = TL_READY;
  v.trainer.rssi = -58;
  strcpy(v.trainer.name, "Zwift Hub");
  v.game = true;
  v.game_name = "Xbox";
  v.has_display = true;
  v.display = tl_display{TL_SCREEN_RIDING, 7, 12, TL_MODE_HILLS, 0, 42, 1534, 12400};
  v.has_power = v.has_cadence = v.has_hr = true;
  v.power = 238;
  v.cadence = 88;
  v.hr = 152;
  return v;
}

void write(const std::string& dir, const char* name, Ui& ui, const View& v, uint32_t now) {
  SvgCanvas c;
  ui.draw(c, v, now);
  std::string path = dir + "/" + name + ".svg";
  FILE* f = fopen(path.c_str(), "w");
  if (!f) {
    perror(path.c_str());
    return;
  }
  fputs(c.svg().c_str(), f);
  fclose(f);
  printf("%s\n", path.c_str());
}

}  // namespace

int main(int argc, char** argv) {
  std::string dir = argc > 1 ? argv[1] : ".";
  uint32_t now = 100000;

  {
    Ui ui;
    View v;
    v.trainer.state = TL_SCANNING;
    write(dir, "status_starting", ui, v, now);
    v = riding();
    v.trainer = tl_bridge_state{};
    v.trainer.state = TL_SCANNING;
    v.game = false;
    write(dir, "status_scanning", ui, v, now);
  }
  {
    Ui ui;
    write(dir, "ride_hills", ui, riding(), now);
    View v = riding();
    v.display.mode = TL_MODE_ERG;
    v.display.target_watts = 220;
    v.display.elapsed_s = 3725;
    write(dir, "ride_erg", ui, v, now);
    v = riding();
    v.display.screen = TL_SCREEN_PAUSED;
    write(dir, "ride_paused", ui, v, now);
    v = riding();
    v.game = false;
    v.has_display = false;
    write(dir, "ride_no_game", ui, v, now);
    v = riding();
    v.has_power = v.has_cadence = v.has_hr = false;
    v.display.gear_count = v.display.gear = 0;
    write(dir, "ride_no_numbers", ui, v, now);
    Gesture g;
    g.kind = Gesture::Tap;
    g.x = 100;
    g.y = 60;
    ui.handle(g, riding(), now);
    write(dir, "ride_shift_up", ui, riding(), now + 10);
  }
  {
    Ui ui;
    Gesture g;
    g.kind = Gesture::LongPress;
    ui.handle(g, riding(), now);
    write(dir, "settings", ui, riding(), now);
  }
  return 0;
}
