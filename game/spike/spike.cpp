#include "spike.h"

#include <algorithm>
#include <cmath>
#include <cstring>



void bridgeBadge(const BridgeCentral::Status& s, float v[4]) {
  auto set = [&](float r, float g, float b) { v[0] = r, v[1] = g, v[2] = b, v[3] = 1; };
  using L = BridgeCentral::Link;
  if (s.link == L::Refused) set(0.85f, 0.15f, 0.15f);
  else if (s.link == L::Up && s.trainerState == TL_READY) set(0.15f, 0.75f, 0.25f);
  else if (s.link == L::Up) set(0.95f, 0.65f, 0.10f);
  else set(0.55f, 0.55f, 0.58f);
}

std::string spikeLine(const BridgeCentral::Status& s, const PadState& pad) {
  using L = BridgeCentral::Link;
  static const char* links[] = {"idle", "searching", "connecting", "hello", "up", "refused"};
  std::string line = std::string("bridge ") + links[int(s.link)];
  if (!s.host.empty()) line += " " + s.host;
  if (s.link == L::Up) line += " (" + s.bridgeName + ")";
  if (s.trainerState == TL_READY) line += ", trainer ready: " + s.trainerName;
  else if (s.trainerState >= 0) line += ", trainer state " + std::to_string(s.trainerState);
  line += pad.connected ? std::string("; pad") + (pad.a ? " A" : "") + (pad.b ? " B" : "") : "; no pad";
  return line;
}

void drawBridgeLine(Hud& hud, const BridgeCentral::Status& s, bool riding) {
  // Bottom right, under everything else; nothing while riding with all well.
  using L = BridgeCentral::Link;
  if (riding && s.link == L::Up && s.trainerState == TL_READY) return;
  std::string line;
  if (s.link == L::Refused) line = "Bridge refused this version";
  else if (s.link == L::Up && s.trainerState == TL_READY) line = "Trainer: " + s.trainerName;
  else if (s.link == L::Up) line = "Bridge " + s.bridgeName + ": no trainer yet";
  else line = "Looking for the bridge...";
  float rgba[4];
  bridgeBadge(s, rgba);
  const float k = screenK(), R = float(GetScreenWidth()) - kMargin * k, size = 26 * k, y = 1046 * k;
  DrawCircleV({R - hud.measure(line, size) - 18 * k, y + size / 2}, 8 * k,
              Color{(unsigned char)(rgba[0] * 255), (unsigned char)(rgba[1] * 255), (unsigned char)(rgba[2] * 255), 255});
  hud.textOnScene(line, R, y, size, kDim, -1);
}

void drawPerfLine(Hud& hud, const std::string& line, int row) {
  const float k = hudK(), W = float(GetScreenWidth()), size = 22 * k;
  const float w = hud.measure(line, size) + 40 * k;
  struct Rectangle r{(W - w) / 2, (28 + 50 * float(row)) * k, w, 44 * k};
  hud.panel(r);
  hud.text(line, r.x + 20 * k, r.y + (r.height - size) / 2, size, kChalk);
}

void drawFrameGraph(Hud& hud, const float* ms, int n, int row) {
  const float k = hudK(), W = float(GetScreenWidth());
  const float bar = 3 * k, h = 120 * k, top = (28 + 50 * float(row)) * k;
  const float w = bar * float(n) + 40 * k;
  struct Rectangle r{(W - w) / 2, top, w, h + 30 * k};
  hud.panel(r);
  const float x0 = r.x + 20 * k, base = top + 15 * k + h, perMs = h / 50.0f;  // 0..50 ms
  for (int i = 0; i < n; i++) {
    float v = std::min(ms[i], 50.0f);
    Color c = ms[i] < 20 ? Color{60, 170, 90, 255} : ms[i] < 37 ? Color{230, 160, 40, 255} : Color{210, 60, 50, 255};
    DrawRectangleRec({x0 + bar * float(i), base - v * perMs, bar * 0.8f, v * perMs}, c);
  }
  for (float line : {16.7f, 33.3f})
    DrawLineEx({x0, base - line * perMs}, {x0 + bar * float(n), base - line * perMs}, 1.5f * k, Color{40, 40, 40, 160});
}

tl_display toDisplay(const GameDisplay& g) {
  tl_display d{};
  d.screen = uint8_t(g.screen == GameDisplay::Riding    ? TL_SCREEN_RIDING
                     : g.screen == GameDisplay::Paused   ? TL_SCREEN_PAUSED
                     : g.screen == GameDisplay::Finished ? TL_SCREEN_FINISHED
                                                         : TL_SCREEN_MENU);
  d.gear = uint8_t(g.gear);
  d.gear_count = uint8_t(g.gearCount);
  d.mode = uint8_t(g.mode == 1 ? TL_MODE_ERG : g.mode == 2 ? TL_MODE_RESISTANCE : TL_MODE_HILLS);
  d.target_watts = uint16_t(std::clamp(g.targetWatts, 0, 65535));
  d.grade_tenths = int16_t(std::lround(std::clamp(g.grade, -100.0f, 100.0f) * 10));
  d.elapsed_s = uint32_t(std::max(0.0f, g.elapsed));
  d.distance_m = uint32_t(std::max(0.0f, g.distance));
  return d;
}

// A string cut to what the protocol carries.
static void put(char* dst, const std::string& src) {
  size_t n = std::min(src.size(), size_t(TL_MAX_STRING));
  // Not through the middle of a UTF-8 character.
  while (n > 0 && n < src.size() && (uint8_t(src[n]) & 0xC0) == 0x80) n--;
  std::memcpy(dst, src.data(), n);
  dst[n] = 0;
}

tl_menu toMenu(const GameMenu& g) {
  tl_menu m{};
  m.id = uint8_t(g.id);
  m.layout = uint8_t(g.layout);
  m.count = uint8_t(std::min(g.items.size(), size_t(TL_MAX_MENU_ITEMS)));
  m.selected = g.selected >= 0 && g.selected < m.count ? uint8_t(g.selected) : uint8_t(TL_MENU_NO_SELECTION);
  m.flags = g.back ? TL_MENU_HAS_BACK : 0;
  put(m.title, g.title);
  put(m.action, g.action);
  for (int i = 0; i < m.count; i++) {
    put(m.items[i].label, g.items[size_t(i)].label);
    put(m.items[i].detail, g.items[size_t(i)].detail);
  }
  return m;
}

bool menuEvent(const tl_input_event& e, MenuEvent* out) {
  if (e.event < TL_MENU_BACK || e.event > TL_MENU_FOCUS) return false;
  out->kind = MenuEvent::Kind(e.event);
  out->value = e.value;
  out->menu = e.menu_id;
  return true;
}

tl_choice toChoice(const GameChoice& g) {
  auto side = [](int s) { return uint8_t(s < 0 ? TL_SIDE_LEFT : s > 0 ? TL_SIDE_RIGHT : TL_SIDE_NONE); };
  tl_choice c{};
  if (!g.open) return c;
  c.id = uint8_t(g.id);
  c.flags = TL_CHOICE_OPEN;
  c.current = side(g.current);
  put(c.title, g.title);
  put(c.left, g.left);
  put(c.right, g.right);
  return c;
}

bool choiceEvent(const tl_input_event& e, ChoiceEvent* out) {
  if (e.event != TL_CHOICE_PICK || (e.value != TL_SIDE_LEFT && e.value != TL_SIDE_RIGHT)) return false;
  out->side = e.value == TL_SIDE_LEFT ? -1 : 1;
  out->choice = e.menu_id;
  return true;
}

bool inputAction(int event, Action* out) {
  switch (event) {
    case TL_SHIFT_UP: return *out = Action::ShiftUp, true;
    case TL_SHIFT_DOWN: return *out = Action::ShiftDown, true;
    case TL_PAUSE: return *out = Action::Pause, true;  // a toggle, as the game treats it
    default: return false;
  }
}
