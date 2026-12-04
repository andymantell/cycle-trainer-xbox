// Starts the game on the Xbox through its Device Portal (Dev Mode), over
// HTTPS, in a task of its own so the screen and the trainer never wait on
// it. See lib/bridge_core/xbox_portal.h for the API.
//
// Finding the console, in order, until one has the game installed:
//   1. XBOX_HOST from secrets.h, if set;
//   2. the address that worked last time (kept in flash);
//   3. the address the game last connected to the bridge from;
//   4. mDNS: Device Portal advertises _wdp._tcp (only Dev Mode consoles do);
//   5. if nothing answered: wake it (SmartGlass power-on with its Live ID,
//      learned the last time it was awake, or XBOX_LIVE_ID), then wait for
//      Device Portal to come up;
//   6. a sweep of the local /24 for port 11443.
// Each candidate must log in with the portal details in secrets.h and list
// the game's package before the launch goes to it.
#pragma once

#include <IPAddress.h>
#include <Preferences.h>

#include "xbox_portal.h"

class XboxLauncher {
 public:
  // The portal details; empty user means not set up.
  void begin(const char* host, const char* user, const char* password, const char* family, const char* live_id);
  bool set_up() const { return user_[0] != 0; }
  // The game connected from here: worth trying first next time.
  void game_seen(IPAddress ip);
  // Starts a launch in the background. False if one is already running.
  bool start();
  // Turns the console off (Device Portal's shutdown: in the Sleep power
  // mode that's sleep, so Launch can wake it again). Same rules as start().
  bool start_power_off();
  bool powering_off() const { return power_off_; }  // what the next finished() is about
  // Once, when a launch has finished: true, with its outcome.
  bool finished(bridge::LaunchError* e);
  // What it's doing now, for the screen: "Waking the Xbox" and so on.
  const char* step() const { return step_; }

 private:
  static void task(void* self);
  bridge::LaunchError run();
  bridge::LaunchError try_console(IPAddress ip, uint16_t port);
  bridge::LaunchError run_power_off();
  bridge::LaunchError try_power_off(IPAddress ip, uint16_t port);
  bool begin_task(bool power_off);
  bool already_tried(IPAddress ip);
  void learn_live_id(IPAddress ip);
  void send_power_on(const char* live_id, IPAddress ip);

  Preferences prefs_;  // its own namespace, "xbox": the address that worked
  char host_[64] = "", user_[64] = "", password_[96] = "", family_[96] = "", live_id_[20] = "";
  const char* volatile step_ = "";
  IPAddress game_ip_;
  volatile bool busy_ = false, done_ = false, power_off_ = false;
  volatile bridge::LaunchError result_ = bridge::LaunchError::None;
  IPAddress tried_[8];
  int tried_count_ = 0;
};
