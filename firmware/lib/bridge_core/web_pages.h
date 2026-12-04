// The bridge's small web pages, on port 80 of the home network, with no
// sockets in them: main.cpp hands each request to answer() and sends back
// what it returns. Tested on a PC (test/test_web_pages.cpp).
//
//   /                  what the bridge is connected to, and a link to:
//   /ride              the rides the Xbox sent (ride_store.h), newest
//                      first: each one's picture and FIT file to save, and
//                      a link to Strava's upload page. The TV shows a QR
//                      code of this address after a ride.
//   /ride/<id>.fit     a ride's FIT file, and /ride/<id>.jpg its picture.
//                      The Xbox POSTs them to the same addresses (the
//                      bytes as the body, ?size= and ?title=); main.cpp
//                      streams those into the store.
//   /perf              the performance reports the Xbox sent after a
//                      scenery tour or a ride (game/core/perf_report.h),
//                      newest first, kept in a RideStore of their own
//                      (each report in its first file). For reading on
//                      any computer on the Wi-Fi, e.g. curl.
//   /perf/latest.txt   the newest report as plain text, and
//                      /perf/<id>.txt any of them. The Xbox POSTs one to
//                      /perf (the text as the body, ?id=, ?size= and
//                      ?title=); main.cpp streams it into the store.
//
// Plain http on the home network: it's a home setup.
#pragma once

#include <string>
#include <utility>
#include <vector>

#include "link_server.h"
#include "ride_store.h"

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
  // A file to send instead of body (bytes in the store), saved under this
  // name; with no name it's shown in the browser.
  const uint8_t* data = nullptr;
  size_t size = 0;
  std::string filename;
};

WebReply answer(const WebRequest& req, LinkServer& link, const RideStore& rides, const RideStore& perf);

// "/ride/<id>.fit" or ".jpg": the ride and which file. False for any other path.
bool ride_file_path(const std::string& path, std::string* id, RideStore::Kind* kind);
// What an upload gets back: 200 "ok", or 400 with why.
WebReply upload_reply(bool ok, const std::string& error);

// For pages: & < > " ' made safe to show.
std::string html_escape(const std::string& s);

}  // namespace bridge
