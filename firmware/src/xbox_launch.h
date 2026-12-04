// Starts the game on the Xbox through its Device Portal (Dev Mode), over
// HTTPS, in a task of its own so the screen and the trainer never wait on
// it. See lib/bridge_core/xbox_portal.h for the API.
//
// Finding the console, in order, until one has the game installed:
//   1. XBOX_HOST from secrets.h, if set;
//   2. the address that worked last time (kept in flash);
//   3. the address the game last connected to the bridge from;
//   4. mDNS: Device Portal advertises _wdp._tcp (only Dev Mode consoles do);
//   5. a sweep of the local /24 for port 11443.
// Each candidate must log in with the portal details in secrets.h and list
// the game's package before the launch goes to it.
#pragma once

#include <IPAddress.h>
#include <Preferences.h>

#include "xbox_portal.h"

class XboxLauncher {
 public:
  // The portal details; empty user means not set up.
  void begin(const char* host, const char* user, const char* password, const char* family);
  bool set_up() const { return user_[0] != 0; }
  // The game connected from here: worth trying first next time.
  void game_seen(IPAddress ip);
  // Starts a launch in the background. False if one is already running.
  bool start();
  // Once, when a launch has finished: true, with its outcome.
  bool finished(bridge::LaunchError* e);

 private:
  static void task(void* self);
  bridge::LaunchError run();
  bridge::LaunchError try_console(IPAddress ip, uint16_t port);
  bool already_tried(IPAddress ip);

  Preferences prefs_;  // its own namespace, "xbox": the address that worked
  char host_[64] = "", user_[64] = "", password_[96] = "", family_[96] = "";
  IPAddress game_ip_;
  volatile bool busy_ = false, done_ = false;
  volatile bridge::LaunchError result_ = bridge::LaunchError::None;
  IPAddress tried_[8];
  int tried_count_ = 0;
};
