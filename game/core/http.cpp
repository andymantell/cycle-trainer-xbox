#include "http.h"

#include <cstdio>
#include <mutex>
#include <random>

namespace {
std::mutex g_mutex;
HttpTransport g_transport;
}  // namespace

void setHttp(HttpTransport t) {
  std::lock_guard<std::mutex> l(g_mutex);
  g_transport = std::move(t);
}

HttpResponse httpSend(const HttpRequest& r) {
  HttpTransport t;
  {
    std::lock_guard<std::mutex> l(g_mutex);
    t = g_transport;
  }
  if (!t) {
    HttpResponse none;
    none.error = "no network on this build";
    return none;
  }
  return t(r);
}

std::string percentEncode(const std::string& s) {
  static const char* hex = "0123456789ABCDEF";
  std::string out;
  for (unsigned char c : s) {
    if ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '-' || c == '_' ||
        c == '.' || c == '~') {
      out += char(c);
    } else {
      out += '%';
      out += hex[c >> 4];
      out += hex[c & 15];
    }
  }
  return out;
}

std::string formEncode(const std::vector<std::pair<std::string, std::string>>& fields) {
  std::string out;
  for (auto& [k, v] : fields) {
    if (!out.empty()) out += '&';
    out += percentEncode(k) + "=" + percentEncode(v);
  }
  return out;
}

std::string multipartBody(const std::vector<std::pair<std::string, std::string>>& fields, const MultipartFile& file,
                          std::string& contentType) {
  // A boundary that can't be in a FIT file by chance (and is checked anyway).
  static std::mt19937_64 rng(std::random_device{}());
  std::string boundary;
  do {
    char b[48];
    std::snprintf(b, sizeof b, "----cycle-trainer-%016llx", (unsigned long long)rng());
    boundary = b;
  } while (file.bytes.find(boundary) != std::string::npos);
  std::string out;
  for (auto& [k, v] : fields)
    out += "--" + boundary + "\r\nContent-Disposition: form-data; name=\"" + k + "\"\r\n\r\n" + v + "\r\n";
  out += "--" + boundary + "\r\nContent-Disposition: form-data; name=\"" + file.field + "\"; filename=\"" +
         file.filename + "\"\r\nContent-Type: " + file.contentType + "\r\n\r\n";
  out += file.bytes;
  out += "\r\n--" + boundary + "--\r\n";
  contentType = "multipart/form-data; boundary=" + boundary;
  return out;
}
