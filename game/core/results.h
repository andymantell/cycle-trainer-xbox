// The screen after a ride: what it added up to, the road's profile, what
// it beat, and "how did that feel?", whose answer nudges the difficulty
// (hills) or the intensity (sessions with target powers) for next time.
// Only the drawing: the game (game.cpp) fills it in and takes the answer.
#pragma once
#include <string>
#include <vector>

#include "hud.h"
#include "rewards.h"
#include "ride_log.h"

struct RideResults {
  RideSummary ride;
  std::vector<RideSample> samples;
  std::string rider;
  bool saved = false;
  Adjust adjust = Adjust::Nothing;  // what the answer changes for next time
  int adjustNow = 100;              // the difficulty or intensity this ride had
  Feel feel = Feel::Unsaid;         // the answer lit
  std::string ftp;                  // what the ride did to the rider's FTP (FtpChange::line), if anything
  std::string week;                 // how the week's going
  float load = -1;                  // the ride's training load; below 0 not shown (young riders)
  std::vector<std::string> bests;   // personal bests this ride set, then how it went against the last best time
  int newBests = 0;                 // how many of those lines are personal bests
  // Riders under 14 (rewards.h): stickers this ride earned, and a line on
  // the week or tomorrow's rest day.
  bool young = false;
  std::vector<int> stickers;
  std::string weekNote;
  int maxHr = 0;       // the maximum the heart rate zones are from
  std::string hrNote;  // when this ride raised it
};

// Down to the question; returns the y the rest can go from.
float drawResults(const RideResults& r, const Hud& hud);
// The question, its three answers with r.feel lit, and what next time will
// be like; returns the y below it.
float drawFeel(const RideResults& r, const Hud& hud, float y);

std::string clockText(float seconds);  // 4:05 or 1:02:03
// A sticker (rewards.h) as a round badge at `c`: in its colour once
// earned, a grey outline until then.
void drawSticker(const Sticker& s, Vector2 c, float r, bool got, const Hud& hud);
