#include "telemetry.h"

namespace bridge {

namespace {
// Reads little-endian fields in turn; ok goes false on a short buffer.
struct Reader {
  const uint8_t* p;
  size_t n, at;
  bool ok;
  bool skip(size_t k) {
    if (at + k > n) ok = false;
    if (ok) at += k;
    return ok;
  }
  uint8_t u8() { return skip(1) ? p[at - 1] : 0; }
  uint16_t u16() { return skip(2) ? (uint16_t)(p[at - 2] | (p[at - 1] << 8)) : 0; }
  int16_t s16() { return (int16_t)u16(); }
};
}  // namespace

bool parse_bike_data(const uint8_t* p, size_t n, BikeData* out) {
  Reader r{p, n, 0, true};
  *out = BikeData{};
  uint16_t flags = r.u16();
  if (!r.ok) return false;
  if (!(flags & 0x0001)) {  // bit 0 "more data" clear: speed is here
    out->speed_kmh = r.u16() / 100.0f;
    out->has_speed = true;
  }
  if (flags & 0x0002) r.skip(2);  // average speed
  if (flags & 0x0004) {
    out->cadence_rpm = r.u16() / 2.0f;
    out->has_cadence = true;
  }
  if (flags & 0x0008) r.skip(2);  // average cadence
  if (flags & 0x0010) r.skip(3);  // total distance, 24 bits
  if (flags & 0x0020) r.skip(2);  // resistance level
  if (flags & 0x0040) {
    out->power_w = r.s16();
    out->has_power = true;
  }
  if (flags & 0x0080) r.skip(2);  // average power
  if (flags & 0x0100) r.skip(5);  // energy: total, per hour, per minute
  if (flags & 0x0200) {
    out->hr_bpm = r.u8();
    out->has_hr = true;
  }
  // Later fields (metabolic equivalent, elapsed and remaining time) aren't shown.
  if (!r.ok) *out = BikeData{};
  return r.ok;
}

bool parse_heart_rate(const uint8_t* p, size_t n, uint16_t* bpm) {
  Reader r{p, n, 0, true};
  uint8_t flags = r.u8();
  uint16_t v = (flags & 0x01) ? r.u16() : r.u8();
  if (!r.ok) return false;
  *bpm = v;
  return true;
}

bool parse_cycling_power(const uint8_t* p, size_t n, PowerData* out) {
  Reader r{p, n, 0, true};
  *out = PowerData{};
  uint16_t flags = r.u16();
  out->power_w = r.s16();  // always there, straight after the flags
  if (flags & 0x0001) r.skip(1);  // pedal power balance
  if (flags & 0x0004) r.skip(2);  // accumulated torque
  if (flags & 0x0010) r.skip(6);  // wheel revolutions u32, last wheel event u16
  if (flags & 0x0020) {
    out->crank_revs = r.u16();
    out->crank_time_1024 = r.u16();
    out->has_crank = true;
  }
  if (!r.ok) *out = PowerData{};
  return r.ok;
}

void Telemetry::feed(uint16_t uuid, const uint8_t* p, size_t n, uint32_t now) {
  if (now == 0) now = 1;  // 0 means "never" below
  if (uuid == kUuidBikeData) {
    BikeData d;
    if (!parse_bike_data(p, n, &d)) return;
    if (d.has_power) {
      bike_power_at_ = now;
      add_power(d.power_w, now);
    }
    if (d.has_cadence) {
      bike_cadence_ = true;
      cadence_ = d.cadence_rpm;
      cadence_at_ = now;
    }
    if (d.has_hr && !fresh(hr_strap_at_, now) && d.hr_bpm) {
      hr_ = d.hr_bpm;
      hr_at_ = now;
    }
    if (d.has_speed) {
      speed_ = d.speed_kmh;
      speed_at_ = now;
    }
  } else if (uuid == kUuidHeartRate) {
    uint16_t bpm;
    if (!parse_heart_rate(p, n, &bpm) || bpm == 0) return;
    hr_ = bpm;
    hr_at_ = hr_strap_at_ = now;
  } else if (uuid == kUuidCyclingPower) {
    PowerData d;
    if (!parse_cycling_power(p, n, &d)) return;
    if (!fresh(bike_power_at_, now)) add_power(d.power_w, now);
    if (d.has_crank && !bike_cadence_) {
      if (have_crank_) {
        uint16_t revs = (uint16_t)(d.crank_revs - last_revs_);
        uint16_t ticks = (uint16_t)(d.crank_time_1024 - last_crank_time_);
        if (revs && ticks) {
          cadence_ = revs * 60.0f * 1024.0f / ticks;
          cadence_at_ = crank_moved_at_ = now;
        } else if (now - crank_moved_at_ > 2500) {  // no new pedal stroke: stopped
          cadence_ = 0;
          cadence_at_ = now;
        }
      } else {
        crank_moved_at_ = now;
      }
      have_crank_ = true;
      last_revs_ = d.crank_revs;
      last_crank_time_ = d.crank_time_1024;
    }
  }
}

void Telemetry::clear() { *this = Telemetry{}; }

void Telemetry::add_power(int16_t w, uint32_t now) {
  power_ = w;
  power_at_ = now;
  samples_[(sample_head_ + sample_count_) % 64] = Sample{now, w};
  if (sample_count_ < 64)
    sample_count_++;
  else
    sample_head_ = (sample_head_ + 1) % 64;
}

bool Telemetry::power(uint32_t now, int* watts) const {
  if (!fresh(power_at_, now)) return false;
  *watts = power_;
  return true;
}

bool Telemetry::power_3s(uint32_t now, int* watts) const {
  if (!fresh(power_at_, now)) return false;
  long sum = 0;
  int n = 0;
  for (size_t i = 0; i < sample_count_; i++) {
    const Sample& s = samples_[(sample_head_ + i) % 64];
    if (now - s.t < kWindowMs) {
      sum += s.w;
      n++;
    }
  }
  if (!n) return false;
  *watts = (int)((sum + (sum >= 0 ? n / 2 : -n / 2)) / n);
  return true;
}

bool Telemetry::cadence(uint32_t now, int* rpm) const {
  if (!fresh(cadence_at_, now)) return false;
  *rpm = (int)(cadence_ + 0.5f);
  return true;
}

bool Telemetry::heart_rate(uint32_t now, int* bpm) const {
  if (!fresh(hr_at_, now)) return false;
  *bpm = hr_;
  return true;
}

bool Telemetry::speed(uint32_t now, float* kmh) const {
  if (!fresh(speed_at_, now)) return false;
  *kmh = speed_;
  return true;
}

}  // namespace bridge
