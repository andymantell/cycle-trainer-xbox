// Starting the game on the Xbox from the bridge, through the console's
// Device Portal (Dev Mode only): the parts with no network in them, so they
// can be tested on a PC. src/xbox_launch.cpp does the HTTPS.
//
// The Device Portal REST API (checked on Andy's Xbox One X, 2026-12-04):
//   - every request: basic auth (the portal's own user name and password);
//   - every request that changes something: the CSRF-Token cookie the portal
//     hands out on any reply, sent back as a cookie and as X-CSRF-Token;
//   - GET  /api/app/packagemanager/packages lists what's installed, with each
//     app's PackageFullName and PackageRelativeId (the AUMID, "family!App");
//   - POST /api/taskmanager/app?appid=<base64 AUMID>&package=<base64 full
//     name> starts it. The base64 goes in a query string, so it is
//     percent-encoded too: a raw '+' would arrive as a space.
#pragma once

#include <stddef.h>
#include <stdint.h>

namespace bridge {

// Standard base64 with padding. Returns the length written (not counting
// the terminating zero), or 0 if it doesn't fit.
size_t base64(const uint8_t* in, size_t n, char* out, size_t cap);
// Percent-encodes everything but A-Z a-z 0-9 - _ . ~. Same return.
size_t url_encode(const char* in, char* out, size_t cap);
// "Basic <base64 user:password>", for the Authorization header.
size_t basic_auth(const char* user, const char* password, char* out, size_t cap);
// The launch request's path and query.
size_t launch_path(const char* aumid, const char* package_full_name, char* out, size_t cap);

// The token from a Set-Cookie header such as "CSRF-Token=abc; path=/".
// Returns false if the header isn't the CSRF cookie.
bool csrf_from_set_cookie(const char* header, char* out, size_t cap);

// Finds one app in the installed-packages list (the JSON from
// /api/app/packagemanager/packages), by package family name. Feed it the
// body in pieces as they arrive; it keeps only a small window, so the whole
// list (tens of kilobytes) never has to be in memory.
class PackageFinder {
 public:
  static constexpr size_t kField = 160;
  explicit PackageFinder(const char* family);
  void feed(const char* data, size_t n);
  bool found() const { return full_name_[0] && aumid_[0]; }
  const char* full_name() const { return full_name_; }
  const char* aumid() const { return aumid_; }

 private:
  void field(const char* key, const char* value);
  const char* family_;
  // A tiny tokenizer: inside a string or not, the last key, the current string.
  bool in_string_ = false, escape_ = false, after_colon_ = false;
  char str_[kField + 1] = "";
  size_t len_ = 0;
  bool overflow_ = false;
  char key_[32] = "";
  int depth_ = 0;
  // The package being read: its fields, and how deep its object is.
  int fields_at_ = -1;
  char cur_full_[kField + 1] = "", cur_aumid_[kField + 1] = "";
  char full_name_[kField + 1] = "", aumid_[kField + 1] = "";
};

// Reads an HTTP/1.1 response as it arrives: the status, the CSRF cookie,
// and the body (de-chunked) handed on in pieces. One per response.
class HttpReader {
 public:
  using BodyFn = void (*)(void* ctx, const char* data, size_t n);
  HttpReader(BodyFn body = nullptr, void* ctx = nullptr) : body_(body), ctx_(ctx) {}
  void feed(const char* data, size_t n);
  int status() const { return status_; }  // 0 until the status line is in
  bool done() const { return state_ == Done; }
  bool failed() const { return state_ == Bad; }
  bool keep_alive() const { return !close_; }
  const char* csrf() const { return csrf_; }  // empty if the reply set none

 private:
  enum State : uint8_t { StatusLine, Headers, Body, ChunkSize, ChunkData, ChunkEnd, Trailers, Done, Bad };
  void line(const char* l);
  void deliver(const char* data, size_t n);
  BodyFn body_;
  void* ctx_;
  State state_ = StatusLine;
  char line_[200] = "";
  size_t line_len_ = 0;
  int status_ = 0;
  long long length_ = -1;  // Content-Length, or -1
  bool chunked_ = false, close_ = false;
  long long left_ = 0;     // body or chunk bytes still to come
  char csrf_[64] = "";
};

// Waking the Xbox from sleep (SmartGlass, UDP 5050). Device Portal is
// gone while the console sleeps, but in the Sleep power mode the console
// still answers SmartGlass, and a power-on packet with its Live ID wakes it.
constexpr uint16_t kSmartGlassPort = 5050;
// A discovery request (0xDD00). Returns its length, or 0 if out is too small.
size_t smartglass_discovery(uint8_t* out, size_t cap);
// A power-on request (0xDD02) for this Live ID, such as "FD00AE44DA7E0E91".
size_t smartglass_power_on(const char* live_id, uint8_t* out, size_t cap);
// The Live ID from a discovery reply (0xDD01): the common name in the
// console's certificate, 16 characters starting FD. False if it has none.
bool smartglass_live_id(const uint8_t* reply, size_t n, char* out, size_t cap);

enum class LaunchError : uint8_t {
  None,
  NotSetUp,      // no portal details in secrets.h
  NoAddress,     // no address in secrets.h, and the game has never connected to learn it from
  NoConsole,     // nothing answered: off, asleep, Retail mode, or the wrong address
  NoWake,        // woken (or tried), but Device Portal never came up
  BadLogin,      // 401: the portal's user name or password
  NotInstalled,  // the game isn't in the console's list
  Refused,       // the portal said no to the launch
};
const char* launch_error_text(LaunchError e);
// What an HTTP status from the launch POST means.
LaunchError launch_error_for_status(int status);

// The Launch button: what it shows, and when a press may start a request.
class Launcher {
 public:
  enum class State : uint8_t { Idle, Starting, Started, Failed };
  // Starting may include waking the console and waiting for it to boot.
  static constexpr uint32_t kStartedMs = 60000;  // Loading, while the game starts on the Xbox and finds the bridge
  static constexpr uint32_t kFailedMs = 8000;    // the error stays this long, then Launch again

  // A press. Returns true if a request should go out now.
  bool press(uint32_t now);
  // The request's outcome.
  void finished(LaunchError e, uint32_t now);
  State state(uint32_t now);
  LaunchError error() const { return error_; }

 private:
  State state_ = State::Idle;
  uint32_t at_ = 0;
  LaunchError error_ = LaunchError::None;
};

}  // namespace bridge
