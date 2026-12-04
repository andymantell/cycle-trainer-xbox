// HTTPS requests for the core (Strava), with the transport left to the
// host: WinRT's HttpClient on the Xbox, WinHTTP on the desktop. The core
// builds the request (form fields, multipart bodies) and reads the reply,
// so all of that is tested on Linux against a stand-in (setHttp).
//
// Blocking: call it from a worker thread, never the frame loop.
#pragma once
#include <functional>
#include <string>
#include <utility>
#include <vector>

struct HttpRequest {
  std::string method = "GET";  // GET or POST
  std::string url;
  std::vector<std::pair<std::string, std::string>> headers;  // Content-Type goes here too
  std::string body;            // bytes, for POST
  int timeoutSeconds = 60;
};

struct HttpResponse {
  long status = 0;    // 0: no answer at all (offline, a timeout): see error
  std::string body;
  std::string error;  // why there was no answer
};

using HttpTransport = std::function<HttpResponse(const HttpRequest&)>;

// The hosts set theirs at start; tests set a stand-in. With none set,
// every request answers status 0, "no network on this build".
void setHttp(HttpTransport t);
HttpResponse httpSend(const HttpRequest& r);

// application/x-www-form-urlencoded: each value percent-encoded.
std::string formEncode(const std::vector<std::pair<std::string, std::string>>& fields);
std::string percentEncode(const std::string& s);

// multipart/form-data: text fields, then one file. Returns the body and
// sets contentType (with its boundary).
struct MultipartFile {
  std::string field, filename, contentType, bytes;
};
std::string multipartBody(const std::vector<std::pair<std::string, std::string>>& fields, const MultipartFile& file,
                          std::string& contentType);
