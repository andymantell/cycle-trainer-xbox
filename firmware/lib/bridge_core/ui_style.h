// Colours and shapes shared by the screens (ui.cpp, ui_menu.cpp).
#pragma once

#include "ui.h"

namespace bridge {

// Trailhead's colours (docs/brand): warm charcoal, cream text, sandstone
// for what's selected. Green, amber and red keep their meanings.
const Colour kBack = 0x14110F, kCard = 0x26201C, kCardLit = 0x5A3A28, kText = 0xF4E6D0, kDim = 0xA8998A,
             kFaint = 0x3B332D, kGearCol = 0xF6C863, kPauseCol = 0xB3362F, kPauseOff = 0x2A2420, kGood = 0x3FB950,
             kWarn = 0xD29922, kHeart = 0xE5484D, kSelected = 0xB8522A, kGo = 0x2EA043;
const int kRadius = 8;

}  // namespace bridge
