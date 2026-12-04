// http.h's transport on the desktop: WinHTTP. Called from worker threads.
#include <windows.h>
#include <winhttp.h>

#include <string>

#include "http.h"

namespace {
std::wstring wide(const std::string& s) {
  if (s.empty()) return {};
  int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), int(s.size()), nullptr, 0);
  std::wstring w(size_t(n), L'\0');
  MultiByteToWideChar(CP_UTF8, 0, s.data(), int(s.size()), w.data(), n);
  return w;
}
struct Handle {
  HINTERNET h = nullptr;
  ~Handle() {
    if (h) WinHttpCloseHandle(h);
  }
};
std::string why(const char* step) { return std::string(step) + " failed (" + std::to_string(GetLastError()) + ")"; }
}  // namespace

HttpResponse winHttp(const HttpRequest& r) {
  HttpResponse out;
  std::wstring url = wide(r.url);
  URL_COMPONENTS u{};
  u.dwStructSize = sizeof u;
  wchar_t host[256], path[2048];
  u.lpszHostName = host;
  u.dwHostNameLength = 256;
  u.lpszUrlPath = path;
  u.dwUrlPathLength = 2048;
  u.dwSchemeLength = 1;
  u.dwExtraInfoLength = 1;
  if (!WinHttpCrackUrl(url.c_str(), 0, 0, &u)) return out.error = why("reading the address"), out;
  std::wstring target(path, u.dwUrlPathLength);
  if (u.lpszExtraInfo) target.append(u.lpszExtraInfo, u.dwExtraInfoLength);
  Handle session, connect, request;
  session.h = WinHttpOpen(L"cycle-trainer", WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY, WINHTTP_NO_PROXY_NAME,
                          WINHTTP_NO_PROXY_BYPASS, 0);
  if (!session.h) return out.error = why("WinHttpOpen"), out;
  const int ms = r.timeoutSeconds * 1000;
  WinHttpSetTimeouts(session.h, ms, ms, ms, ms);
  connect.h = WinHttpConnect(session.h, std::wstring(host, u.dwHostNameLength).c_str(), u.nPort, 0);
  if (!connect.h) return out.error = why("connecting"), out;
  request.h = WinHttpOpenRequest(connect.h, wide(r.method).c_str(), target.c_str(), nullptr, WINHTTP_NO_REFERER,
                                 WINHTTP_DEFAULT_ACCEPT_TYPES, u.nScheme == INTERNET_SCHEME_HTTPS ? WINHTTP_FLAG_SECURE : 0);
  if (!request.h) return out.error = why("opening the request"), out;
  std::wstring headers;
  for (auto& [k, v] : r.headers) headers += wide(k) + L": " + wide(v) + L"\r\n";
  if (!WinHttpSendRequest(request.h, headers.empty() ? WINHTTP_NO_ADDITIONAL_HEADERS : headers.c_str(),
                          headers.empty() ? 0 : DWORD(-1), r.body.empty() ? WINHTTP_NO_REQUEST_DATA : (LPVOID)r.body.data(),
                          DWORD(r.body.size()), DWORD(r.body.size()), 0) ||
      !WinHttpReceiveResponse(request.h, nullptr))
    return out.error = why("sending"), out;
  DWORD status = 0, size = sizeof status;
  WinHttpQueryHeaders(request.h, WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER, WINHTTP_HEADER_NAME_BY_INDEX,
                      &status, &size, WINHTTP_NO_HEADER_INDEX);
  for (;;) {
    DWORD avail = 0;
    if (!WinHttpQueryDataAvailable(request.h, &avail) || avail == 0) break;
    std::string chunk(avail, '\0');
    DWORD got = 0;
    if (!WinHttpReadData(request.h, chunk.data(), avail, &got) || got == 0) break;
    out.body.append(chunk.data(), got);
  }
  out.status = long(status);
  return out;
}
