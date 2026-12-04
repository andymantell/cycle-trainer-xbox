#include "xbox_portal.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

namespace bridge {

size_t base64(const uint8_t* in, size_t n, char* out, size_t cap) {
  static const char kAlphabet[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  size_t need = (n + 2) / 3 * 4;
  if (need + 1 > cap) return 0;
  size_t o = 0;
  for (size_t i = 0; i < n; i += 3) {
    uint32_t v = (uint32_t)in[i] << 16;
    if (i + 1 < n) v |= (uint32_t)in[i + 1] << 8;
    if (i + 2 < n) v |= in[i + 2];
    out[o++] = kAlphabet[(v >> 18) & 63];
    out[o++] = kAlphabet[(v >> 12) & 63];
    out[o++] = i + 1 < n ? kAlphabet[(v >> 6) & 63] : '=';
    out[o++] = i + 2 < n ? kAlphabet[v & 63] : '=';
  }
  out[o] = 0;
  return o;
}

size_t url_encode(const char* in, char* out, size_t cap) {
  static const char kHex[] = "0123456789ABCDEF";
  size_t o = 0;
  for (; *in; in++) {
    unsigned char c = (unsigned char)*in;
    bool plain = (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '-' || c == '_' ||
                 c == '.' || c == '~';
    if (o + (plain ? 1 : 3) + 1 > cap) return 0;
    if (plain) {
      out[o++] = (char)c;
    } else {
      out[o++] = '%';
      out[o++] = kHex[c >> 4];
      out[o++] = kHex[c & 15];
    }
  }
  if (o + 1 > cap) return 0;
  out[o] = 0;
  return o;
}

size_t basic_auth(const char* user, const char* password, char* out, size_t cap) {
  char plain[160];
  int n = snprintf(plain, sizeof plain, "%s:%s", user, password);
  if (n < 0 || (size_t)n >= sizeof plain || cap < 7) return 0;
  memcpy(out, "Basic ", 6);
  size_t b = base64((const uint8_t*)plain, (size_t)n, out + 6, cap - 6);
  memset(plain, 0, sizeof plain);
  return b ? b + 6 : 0;
}

size_t launch_path(const char* aumid, const char* package_full_name, char* out, size_t cap) {
  char b64[2][240], enc[2][400];
  const char* in[2] = {aumid, package_full_name};
  for (int i = 0; i < 2; i++) {
    if (!base64((const uint8_t*)in[i], strlen(in[i]), b64[i], sizeof b64[i])) return 0;
    if (!url_encode(b64[i], enc[i], sizeof enc[i])) return 0;
  }
  int n = snprintf(out, cap, "/api/taskmanager/app?appid=%s&package=%s", enc[0], enc[1]);
  return n > 0 && (size_t)n < cap ? (size_t)n : 0;
}

bool csrf_from_set_cookie(const char* header, char* out, size_t cap) {
  while (*header == ' ') header++;
  static const char kName[] = "CSRF-Token=";
  if (strncmp(header, kName, sizeof kName - 1) != 0) return false;
  header += sizeof kName - 1;
  size_t n = strcspn(header, "; \r\n");
  if (n == 0 || n + 1 > cap) return false;
  memcpy(out, header, n);
  out[n] = 0;
  return true;
}

// ---------------------------------------------------------------- the package list

PackageFinder::PackageFinder(const char* family) : family_(family) {}

void PackageFinder::field(const char* key, const char* value) {
  if (strcmp(key, "PackageFullName") != 0 && strcmp(key, "PackageRelativeId") != 0) return;
  if (fields_at_ != depth_) cur_full_[0] = cur_aumid_[0] = 0;  // a new package
  fields_at_ = depth_;
  if (strcmp(key, "PackageFullName") == 0) snprintf(cur_full_, sizeof cur_full_, "%s", value);
  if (strcmp(key, "PackageRelativeId") == 0) snprintf(cur_aumid_, sizeof cur_aumid_, "%s", value);
}

void PackageFinder::feed(const char* data, size_t n) {
  for (size_t i = 0; i < n; i++) {
    char c = data[i];
    if (in_string_) {
      if (escape_) {
        escape_ = false;
      } else if (c == '\\') {
        escape_ = true;
        continue;
      } else if (c == '"') {
        in_string_ = false;
        str_[len_] = 0;
        if (after_colon_) {  // a value
          if (!overflow_) field(key_, str_);
          after_colon_ = false;
        } else {  // a key, if a colon follows; values in arrays never matter here
          size_t k = overflow_ || len_ >= sizeof key_ ? 0 : len_;  // a key too long to matter is no key
          memcpy(key_, str_, k);
          key_[k] = 0;
        }
        continue;
      }
      if (len_ < kField)
        str_[len_++] = c;
      else
        overflow_ = true;
      continue;
    }
    switch (c) {
      case '"':
        in_string_ = true;
        len_ = 0;
        overflow_ = false;
        break;
      case ':': after_colon_ = true; break;
      case ',': after_colon_ = false; break;
      case '{':
        depth_++;
        after_colon_ = false;
        break;
      case '}':
        // An object ends. If it's the one that held the fields (not one
        // inside it, such as Version) and it's the app we want, keep it.
        if (depth_ != fields_at_) {
          depth_--;
          after_colon_ = false;
          break;
        }
        if (cur_full_[0] && cur_aumid_[0] && !found()) {
          size_t fl = strlen(family_);
          // A full name is "<name>_<version>_<arch>_<resource>_<publisher id>", the family "<name>_<publisher id>";
          // the AUMID is "<family>!<app>", so it names the family outright.
          if (strncmp(cur_aumid_, family_, fl) == 0 && cur_aumid_[fl] == '!') {
            memcpy(full_name_, cur_full_, sizeof full_name_);
            memcpy(aumid_, cur_aumid_, sizeof aumid_);
          }
        }
        cur_full_[0] = cur_aumid_[0] = 0;
        fields_at_ = -1;
        depth_--;
        after_colon_ = false;
        break;
      case '[': after_colon_ = false; break;
      default: break;
    }
  }
}

// ---------------------------------------------------------------- HTTP

namespace {
bool starts_with_ci(const char* s, const char* prefix) {
  for (; *prefix; s++, prefix++) {
    char a = *s, b = *prefix;
    if (a >= 'A' && a <= 'Z') a = (char)(a - 'A' + 'a');
    if (b >= 'A' && b <= 'Z') b = (char)(b - 'A' + 'a');
    if (a != b) return false;
  }
  return true;
}
bool contains_ci(const char* s, const char* word) {
  for (; *s; s++)
    if (starts_with_ci(s, word)) return true;
  return false;
}
}  // namespace

void HttpReader::deliver(const char* data, size_t n) {
  if (body_ && n) body_(ctx_, data, n);
}

void HttpReader::line(const char* l) {
  switch (state_) {
    case StatusLine: {
      int code = 0;
      if (sscanf(l, "HTTP/%*d.%*d %d", &code) != 1 || code < 100) {
        state_ = Bad;
        return;
      }
      status_ = code;
      state_ = Headers;
      return;
    }
    case Headers:
      if (!*l) {  // end of the headers
        if (status_ == 204 || status_ == 304 || (status_ >= 100 && status_ < 200))
          state_ = Done;
        else if (chunked_)
          state_ = ChunkSize;
        else if (length_ >= 0)
          state_ = (left_ = length_) == 0 ? Done : Body;
        else
          state_ = Body, left_ = -1;  // until the connection closes
        return;
      }
      if (starts_with_ci(l, "content-length:")) length_ = atoll(l + 15);
      if (starts_with_ci(l, "transfer-encoding:") && contains_ci(l, "chunked")) chunked_ = true;
      if (starts_with_ci(l, "connection:") && contains_ci(l, "close")) close_ = true;
      if (starts_with_ci(l, "set-cookie:")) csrf_from_set_cookie(l + 11, csrf_, sizeof csrf_);
      return;
    case ChunkSize:
      left_ = strtoll(l, nullptr, 16);
      state_ = left_ > 0 ? ChunkData : Trailers;
      return;
    case ChunkEnd:
      state_ = ChunkSize;  // the CRLF after a chunk's data
      return;
    case Trailers:
      if (!*l) state_ = Done;
      return;
    default: return;
  }
}

void HttpReader::feed(const char* data, size_t n) {
  size_t i = 0;
  while (i < n && state_ != Done && state_ != Bad) {
    if (state_ == Body || state_ == ChunkData) {
      size_t take = n - i;
      if (left_ >= 0 && (long long)take > left_) take = (size_t)left_;
      deliver(data + i, take);
      i += take;
      if (left_ >= 0) {
        left_ -= (long long)take;
        if (left_ == 0) state_ = state_ == Body ? Done : ChunkEnd;
      }
      continue;
    }
    char c = data[i++];
    if (c == '\r') continue;
    if (c == '\n') {
      line_[line_len_] = 0;
      line_len_ = 0;
      line(line_);
      continue;
    }
    if (line_len_ + 1 < sizeof line_) line_[line_len_++] = c;  // long header lines are cut; none we read are long
  }
}

// ---------------------------------------------------------------- SmartGlass

namespace {
size_t sg_header(uint16_t type, size_t payload, uint8_t* out) {
  out[0] = (uint8_t)(type >> 8);
  out[1] = (uint8_t)type;
  out[2] = (uint8_t)(payload >> 8);
  out[3] = (uint8_t)payload;
  out[4] = out[5] = 0;  // version
  return 6;
}
}  // namespace

size_t smartglass_discovery(uint8_t* out, size_t cap) {
  // flags (u32) 0, client type (u16) 3, minimum and maximum version (u16) 0 and 2
  static const uint8_t kPayload[] = {0, 0, 0, 0, 0, 3, 0, 0, 0, 2};
  if (cap < 6 + sizeof kPayload) return 0;
  size_t o = sg_header(0xDD00, sizeof kPayload, out);
  memcpy(out + o, kPayload, sizeof kPayload);
  return o + sizeof kPayload;
}

size_t smartglass_power_on(const char* live_id, uint8_t* out, size_t cap) {
  size_t n = strlen(live_id);
  size_t payload = 2 + n + 1;  // a SmartGlass string: u16 length, the bytes, a zero
  if (n == 0 || n > 64 || cap < 6 + payload) return 0;
  size_t o = sg_header(0xDD02, payload, out);
  out[o++] = (uint8_t)(n >> 8);
  out[o++] = (uint8_t)n;
  memcpy(out + o, live_id, n);
  o += n;
  out[o++] = 0;
  return o;
}

bool smartglass_live_id(const uint8_t* reply, size_t n, char* out, size_t cap) {
  if (n < 6 || reply[0] != 0xDD || reply[1] != 0x01 || cap < 17) return false;
  // The certificate is DER; rather than parse it, find the 16-character
  // Live ID, "FD" then 14 upper-case hex digits, as the console writes it.
  for (size_t i = 6; i + 16 <= n; i++) {
    if (reply[i] != 'F' || reply[i + 1] != 'D') continue;
    bool ok = true;
    for (size_t k = 2; k < 16 && ok; k++) {
      uint8_t c = reply[i + k];
      ok = (c >= '0' && c <= '9') || (c >= 'A' && c <= 'F');
    }
    if (!ok) continue;
    memcpy(out, reply + i, 16);
    out[16] = 0;
    return true;
  }
  return false;
}

// ---------------------------------------------------------------- the button

const char* launch_error_text(LaunchError e) {
  switch (e) {
    case LaunchError::None: return "";
    case LaunchError::NotSetUp: return "Xbox not set up";
    case LaunchError::NoAddress: return "Xbox not seen yet";
    case LaunchError::NoConsole: return "No Xbox found";
    case LaunchError::NoWake: return "Xbox didn't wake";
    case LaunchError::BadLogin: return "Portal login wrong";
    case LaunchError::NotInstalled: return "Game not installed";
    case LaunchError::Refused: return "Xbox said no";
  }
  return "?";
}

LaunchError launch_error_for_status(int status) {
  if (status >= 200 && status < 300) return LaunchError::None;
  if (status == 401 || status == 403) return LaunchError::BadLogin;
  if (status <= 0) return LaunchError::NoConsole;
  return LaunchError::Refused;
}

bool Launcher::press(uint32_t now) {
  if (state(now) == State::Starting || state_ == State::Started) return false;
  state_ = State::Starting;
  at_ = now;
  error_ = LaunchError::None;
  return true;
}

void Launcher::finished(LaunchError e, uint32_t now) {
  if (state_ != State::Starting) return;
  error_ = e;
  state_ = e == LaunchError::None ? State::Started : State::Failed;
  at_ = now;
}

Launcher::State Launcher::state(uint32_t now) {
  if (state_ == State::Started && now - at_ >= kStartedMs) state_ = State::Idle;
  if (state_ == State::Failed && now - at_ >= kFailedMs) state_ = State::Idle;
  return state_;
}

}  // namespace bridge
