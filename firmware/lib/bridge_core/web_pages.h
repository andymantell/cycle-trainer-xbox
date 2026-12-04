// The bridge's small web pages, on port 80 of the home network, with no
// sockets in them: main.cpp hands each request to answer() and sends back
// what it returns. Tested on a PC (test/test_web_pages.cpp).
//
//   /                  what the bridge is connected to, and a link to:
//   /strava            the Strava API app's client id and secret, typed in
//                      once and passed to the game (FORM, Strava app).
//                      The bridge keeps neither.
//   /strava/return     where a Strava sign-in ends: the phone is sent here
//                      (by the relay page on GitHub Pages) with Strava's
//                      code, which goes to the game (FORM, Strava sign-in).
//
// Plain http on the home network: anyone on the Wi-Fi could read the
// secret as it is typed in. The same is true of the Linux trainer's
// config.json on its own disk; it is a home setup.
#pragma once

#include <string>
#include <utility>
#include <vector>

#include "link_server.h"

namespace bridge {

struct WebRequest {
  bool post = false;
  std::string path;  // without the query
  std::vector<std::pair<std::string, std::string>> params;  // query and form fields, decoded
  const std::string* param(const char* name) const;
};

struct WebReply {
  int status = 200;
  std::string type = "text/html; charset=utf-8";
  std::string body;
};

WebReply answer(const WebRequest& req, LinkServer& link);

// For pages: & < > " ' made safe to show.
std::string html_escape(const std::string& s);

}  // namespace bridge
