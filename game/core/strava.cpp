#include "strava.h"

#include <chrono>
#include <cstdio>
#include <ctime>
#include <fstream>
#include <iterator>
#include <random>
#include <sstream>
#include <thread>

#include <nlohmann/json.hpp>

#include "http.h"

namespace {

const char* kOauth = "https://www.strava.com/oauth/token";
const char* kApi = "https://www.strava.com/api/v3";

// POST form fields to the token endpoint; the parsed body.
bool postToken(const std::vector<std::pair<std::string, std::string>>& fields, nlohmann::json& body,
               std::string& error, long* statusOut = nullptr) {
  HttpRequest r;
  r.method = "POST";
  r.url = kOauth;
  r.headers = {{"Content-Type", "application/x-www-form-urlencoded"}};
  r.body = formEncode(fields);
  r.timeoutSeconds = 20;
  HttpResponse a = httpSend(r);
  if (statusOut) *statusOut = a.status;
  if (a.status == 0) return error = a.error.empty() ? "no answer from Strava" : a.error, false;
  body = nlohmann::json::parse(a.body, nullptr, false);
  if (a.status != 200 || body.is_discarded() || !body.is_object())
    return error = "Strava said " + std::to_string(a.status), false;
  return true;
}

void take(const nlohmann::json& b, StravaLink& link) {
  link.accessToken = b.value("access_token", "");
  link.refreshToken = b.value("refresh_token", link.refreshToken);
  link.expiresAt = b.value("expires_at", 0L);
  if (b.contains("athlete") && b["athlete"].is_object())
    link.athlete = b["athlete"].value("firstname", "") + " " + b["athlete"].value("lastname", "");
}

HttpResponse api(const std::string& method, const std::string& path, const std::string& token,
                 const std::string& contentType = "", const std::string& body = "") {
  HttpRequest r;
  r.method = method;
  r.url = std::string(kApi) + path;
  r.headers = {{"Authorization", "Bearer " + token}};
  if (!contentType.empty()) r.headers.push_back({"Content-Type", contentType});
  r.body = body;
  return httpSend(r);
}

// An upload's state from Strava's reply: done, failed for good, or not yet.
bool settle(const nlohmann::json& b, UploadResult& r) {
  if (b.contains("activity_id") && b["activity_id"].is_number()) {
    r.activityId = b["activity_id"].get<long long>();
    r.done = true;
    return true;
  }
  if (b.contains("error") && b["error"].is_string() && !b["error"].get<std::string>().empty()) {
    r.error = b["error"].get<std::string>();
    // Strava already has this ride: as good as done.
    if (r.error.find("duplicate") != std::string::npos) r.done = true, r.error.clear();
    else r.refused = true;
    return true;
  }
  return false;
}

}  // namespace

std::string stravaAuthorizeUrl(const AppConfig& app, const std::string& state) {
  return "https://www.strava.com/oauth/authorize?client_id=" + percentEncode(app.stravaClientId) +
         "&redirect_uri=" + percentEncode(kStravaRelay) +
         "&response_type=code&approval_prompt=auto&scope=activity:write,read&state=" + percentEncode(state);
}

std::string stravaState(const std::string& bridgeIp) {
  static std::mt19937 rng(std::random_device{}());
  static const char* chars = "abcdefghijkmnpqrstuvwxyz23456789";
  std::string nonce;
  for (int i = 0; i < 10; i++) nonce += chars[rng() % 32];
  return bridgeIp + "." + nonce;
}

bool stravaExchangeCode(const AppConfig& app, const std::string& code, StravaLink& link, std::string& error) {
  nlohmann::json b;
  if (!postToken({{"client_id", app.stravaClientId},
                  {"client_secret", app.stravaClientSecret},
                  {"code", code},
                  {"grant_type", "authorization_code"}},
                 b, error))
    return false;
  take(b, link);
  link.enabled = true;
  return !link.refreshToken.empty() || (error = "no token in Strava's reply", false);
}

bool stravaRefresh(const AppConfig& app, StravaLink& link, std::string& error, bool* rejected) {
  if (rejected) *rejected = false;
  if (!link.accessToken.empty() && link.expiresAt - long(std::time(nullptr)) > 3600) return true;
  nlohmann::json b;
  long status = 0;
  if (!postToken({{"client_id", app.stravaClientId},
                  {"client_secret", app.stravaClientSecret},
                  {"grant_type", "refresh_token"},
                  {"refresh_token", link.refreshToken}},
                 b, error, &status)) {
    if (rejected) *rejected = status == 400 || status == 401;
    return false;
  }
  take(b, link);  // Strava may hand back a new refresh token; the old one stops working
  return true;
}

UploadResult stravaUpload(const std::string& accessToken, const std::string& fitPath, const std::string& name,
                          const std::string& externalId, double pollSeconds) {
  UploadResult r;
  std::ifstream in(fitPath, std::ios::binary);
  if (!in) return r.error = "the ride's file is missing", r;
  MultipartFile file{"file", externalId + ".fit", "application/octet-stream",
                     std::string(std::istreambuf_iterator<char>(in), {})};
  std::string type;
  std::string body = multipartBody({{"data_type", "fit"},
                                    {"name", name},
                                    {"sport_type", "VirtualRide"},
                                    {"trainer", "1"},
                                    {"external_id", externalId}},
                                   file, type);
  HttpResponse a = api("POST", "/uploads", accessToken, type, body);
  if (a.status == 0) return r.error = a.error.empty() ? "no answer from Strava" : a.error, r;
  nlohmann::json b = nlohmann::json::parse(a.body, nullptr, false);
  if (a.status != 201 && a.status != 200) {
    if (b.is_object() && settle(b, r)) {
      if (a.status != 400) r.refused = false;  // a busy or broken Strava isn't a verdict on the file
      return r;
    }
    r.unauthorised = a.status == 401;
    r.error = "Strava said " + std::to_string(a.status);
    return r;
  }
  if (!b.is_object() || !b.contains("id") || !b["id"].is_number()) return r.error = "no upload id in Strava's reply", r;
  if (settle(b, r)) return r;
  const std::string id = std::to_string(b["id"].get<long long>());
  for (int i = 0; i < 30; i++) {
    std::this_thread::sleep_for(std::chrono::duration<double>(pollSeconds));
    HttpResponse p = api("GET", "/uploads/" + id, accessToken);
    nlohmann::json pb = nlohmann::json::parse(p.body, nullptr, false);
    if (p.status == 200 && pb.is_object() && settle(pb, r)) return r;
  }
  r.error = "Strava is still processing it";
  return r;
}
