// The rider's numbers for the bridge's own screen, read from the trainer's
// notifications: FTMS Indoor Bike Data (0x2AD2), Heart Rate Measurement
// (0x2A37) and Cycling Power Measurement (0x2A63). The game reads the same
// notifications for itself; nothing here goes back over Trainer Link.
#pragma once

#include <stddef.h>
#include <stdint.h>

namespace bridge {

constexpr uint16_t kUuidBikeData = 0x2AD2;
constexpr uint16_t kUuidHeartRate = 0x2A37;
constexpr uint16_t kUuidCyclingPower = 0x2A63;

// One notification's fields. has_* says which were in it.
struct BikeData {
  bool has_speed = false, has_cadence = false, has_power = false, has_hr = false;
  float speed_kmh = 0;
  float cadence_rpm = 0;
  int16_t power_w = 0;
  uint8_t hr_bpm = 0;
};

// FTMS Indoor Bike Data. False if it is shorter than its flags say.
bool parse_bike_data(const uint8_t* p, size_t n, BikeData* out);

// Heart Rate Measurement: bpm, or false if malformed.
bool parse_heart_rate(const uint8_t* p, size_t n, uint16_t* bpm);

struct PowerData {
  int16_t power_w = 0;
  bool has_crank = false;
  uint16_t crank_revs = 0;      // cumulative
  uint16_t crank_time_1024 = 0;  // last crank event, 1/1024 s
};
// Cycling Power Measurement. False if malformed.
bool parse_cycling_power(const uint8_t* p, size_t n, PowerData* out);

// What the screen shows. A number not heard for kStaleMs is gone (shown
// as "--").
class Telemetry {
 public:
  static constexpr uint32_t kStaleMs = 3000;
  static constexpr uint32_t kWindowMs = 3000;  // the power average

  // A notification from the characteristic with this 16-bit UUID.
  void feed(uint16_t uuid, const uint8_t* p, size_t n, uint32_t now);
  void clear();  // the trainer went

  bool power(uint32_t now, int* watts) const;       // the last reading
  bool power_3s(uint32_t now, int* watts) const;    // mean over the last 3 seconds
  bool cadence(uint32_t now, int* rpm) const;
  bool heart_rate(uint32_t now, int* bpm) const;
  bool speed(uint32_t now, float* kmh) const;

 private:
  struct Sample {
    uint32_t t;
    int16_t w;
  };
  void add_power(int16_t w, uint32_t now);
  static bool fresh(uint32_t at, uint32_t now) { return at != 0 && now - at <= kStaleMs; }

  // Power from bike data wins; cycling power fills in if bike data has none.
  uint32_t bike_power_at_ = 0;
  int16_t power_ = 0;
  uint32_t power_at_ = 0;
  Sample samples_[64] = {};  // 3 s at up to 20 a second. How often a Hub sends is unverified.
  size_t sample_head_ = 0, sample_count_ = 0;

  float cadence_ = 0;
  uint32_t cadence_at_ = 0;
  bool bike_cadence_ = false;  // bike data has given cadence: ignore crank maths
  bool have_crank_ = false;
  uint16_t last_revs_ = 0, last_crank_time_ = 0;
  uint32_t crank_moved_at_ = 0;

  int hr_ = 0;
  uint32_t hr_at_ = 0;
  uint32_t hr_strap_at_ = 0;  // a Heart Rate Measurement wins over bike data's heart rate

  float speed_ = 0;
  uint32_t speed_at_ = 0;
};

}  // namespace bridge
