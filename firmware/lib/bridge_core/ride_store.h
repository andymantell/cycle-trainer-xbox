// The last few rides the Xbox sent the bridge, so a phone on the home
// Wi-Fi can fetch them from the bridge's ride page (web_pages.h): each
// ride's FIT file, for uploading to Strava by hand, and a picture of it.
// The Xbox can't be reached from the LAN, so it sends them here (an HTTP
// POST to the bridge) when the rider says yes to "Save to Strava?".
//
// Kept in memory only (PSRAM on the board, through the allocator given):
// they go when the bridge restarts, which is fine, since the Xbox keeps
// every ride itself.
#pragma once

#include <stddef.h>
#include <stdint.h>

#include <string>
#include <vector>

namespace bridge {

class RideStore {
 public:
  static constexpr size_t kMaxRides = 3;
  static constexpr size_t kMaxFile = 2 * 1024 * 1024;  // a FIT file or a picture

  enum Kind { Fit = 0, Picture = 1 };

  struct Blob {
    uint8_t* data = nullptr;
    size_t size = 0;
  };
  struct Ride {
    std::string id;     // the ride's start (unix seconds), as the Xbox names it
    std::string title;  // "Rolling hills, 4 Dec, 24.3 km"
    Blob files[2];      // Fit, Picture; size 0 if not (yet) sent
  };

  // alloc/release: where the bytes go (ps_malloc on the board); defaults
  // to malloc/free.
  using Alloc = void* (*)(size_t);
  using Release = void (*)(void*);
  explicit RideStore(Alloc alloc = nullptr, Release release = nullptr);
  ~RideStore();
  RideStore(const RideStore&) = delete;
  RideStore& operator=(const RideStore&) = delete;

  // An upload: begin with the size it will be, append the bytes as they
  // come, then finish. A new id makes room by dropping the oldest ride.
  // False (with error()) if it can't be taken: a bad id, too big, no memory,
  // or the bytes didn't add up to the size.
  bool begin(const std::string& id, Kind kind, size_t size, const std::string& title);
  bool append(const uint8_t* data, size_t n);
  bool finish();
  void abort();
  const std::string& error() const { return error_; }

  // Newest first.
  const std::vector<Ride>& rides() const { return rides_; }
  const Ride* find(const std::string& id) const;

  // A ride id is digits only (it goes into file names and links).
  static bool valid_id(const std::string& id);

 private:
  Alloc alloc_;
  Release release_;
  std::vector<Ride> rides_;
  // The upload in progress.
  bool open_ = false;
  std::string id_, title_;
  Kind kind_ = Fit;
  uint8_t* buf_ = nullptr;
  size_t want_ = 0, got_ = 0;
  std::string error_;
  void free_ride(Ride& r);
};

}  // namespace bridge
