#include "fake_trainer.h"

#include <math.h>
#include <string.h>

namespace bridge {

namespace {
const char* kName = "Fake Hub";
const uint8_t kAddress[6] = {0xFA, 0xCE, 0x00, 0x00, 0x00, 0x01};

void put16(std::vector<uint8_t>& v, int x) {
  v.push_back((uint8_t)(x & 0xFF));
  v.push_back((uint8_t)((x >> 8) & 0xFF));
}
void put32(std::vector<uint8_t>& v, uint32_t x) {
  put16(v, (int)(x & 0xFFFF));
  put16(v, (int)(x >> 16));
}
int16_t get16(const std::vector<uint8_t>& v, size_t at) { return (int16_t)(v[at] | (v[at + 1] << 8)); }
}  // namespace

FakeTrainer::FakeTrainer() {
  struct {
    uint16_t service, uuid;
    uint8_t props;
  } rows[kCount] = {
      {0x1826, 0x2ACC, TL_PROP_READ},   {0x1826, 0x2AD2, TL_PROP_NOTIFY},
      {0x1826, 0x2AD9, TL_PROP_WRITE | TL_PROP_INDICATE},
      {0x1826, 0x2ADA, TL_PROP_NOTIFY}, {0x1826, 0x2AD6, TL_PROP_READ},
      {0x1826, 0x2AD8, TL_PROP_READ},   {0x1818, 0x2A63, TL_PROP_NOTIFY},
      {0x1818, 0x2A65, TL_PROP_READ},   {0x180D, 0x2A37, TL_PROP_NOTIFY},
      {0x180A, 0x2A29, TL_PROP_READ},
  };
  for (int i = 0; i < kCount; i++) {
    tl_uuid16(rows[i].service, chars_[i].service);
    tl_uuid16(rows[i].uuid, chars_[i].uuid);
    chars_[i].props = rows[i].props;
  }
  notify_ = (1ull << kBike) | (1ull << kHr);  // the bridge's own screen
}

tl_bridge_state FakeTrainer::describe() const {
  tl_bridge_state s{};
  s.state = state_;
  bool none = state_ == TL_SCANNING || state_ == TL_RELEASED;
  s.rssi = none ? 0 : -58;
  if (!none) {
    memcpy(s.address, kAddress, 6);
    strcpy(s.name, kName);
  }
  return s;
}

size_t FakeTrainer::table(const tl_char** chars) const {
  *chars = chars_;
  return state_ == TL_READY ? kCount : 0;
}

bool FakeTrainer::notifying(uint8_t handle) const { return handle < 64 && (notify_ >> handle) & 1; }

void FakeTrainer::done(uint32_t token, uint8_t status, std::vector<uint8_t> value) {
  if (async) {
    replies_.push_back(Reply{token, status, std::move(value), -1, {}});
  } else if (link_) {
    link_->done(token, status, value.data(), value.size());
  }
}

void FakeTrainer::read(uint32_t token, uint8_t handle) {
  std::vector<uint8_t> v;
  switch (handle) {
    case kFeature:  // cadence, heart rate and power measured; resistance, power and simulation targets, spin down
      put32(v, (1u << 1) | (1u << 10) | (1u << 14));
      put32(v, (1u << 2) | (1u << 3) | (1u << 13) | (1u << 15));
      break;
    case kResRange:
      put16(v, 0), put16(v, 1000), put16(v, 10);
      break;
    case kPowerRange:
      put16(v, 0), put16(v, 2000), put16(v, 1);
      break;
    case kCpFeature:
      v.assign(4, 0);
      break;
    case kMaker:
      v = {'F', 'a', 'k', 'e'};
      break;
  }
  done(token, TL_OK, v);
}

void FakeTrainer::write(uint32_t token, uint8_t handle, const uint8_t* value, size_t n, bool) {
  std::vector<uint8_t> v(value, value + n);
  writes.emplace_back(handle, v);
  if (handle != kControl) return done(token, TL_OK);
  std::vector<uint8_t> answer = control_point(v);
  // The trainer's answer is an indication, after the write's result.
  if (async) {
    replies_.push_back(Reply{token, TL_OK, {}, kControl, answer});
  } else {
    if (link_) link_->done(token, TL_OK, nullptr, 0);
    emit(kControl, answer);
  }
}

void FakeTrainer::set_notify(uint32_t token, uint8_t handle, bool on) {
  if (on)
    notify_ |= 1ull << handle;
  else
    notify_ &= ~(1ull << handle);
  done(token, TL_OK);
}

std::vector<uint8_t> FakeTrainer::control_point(const std::vector<uint8_t>& v) {
  uint8_t op = v.empty() ? 0xFF : v[0];
  const uint8_t ok = 1, unsupported = 2, fail_control = 5;
  if (op == 0x00) {
    has_control_ = true;
  } else if (op == 0x01) {
    has_control_ = false;
    mode = "idle", grade = target = level = 0;
  } else if (!has_control_) {
    return {0x80, op, fail_control};
  } else if (op == 0x04 && v.size() >= 2) {
    mode = "resistance", level = (v.size() >= 3 ? get16(v, 1) : v[1]) / 10.0;
  } else if (op == 0x05 && v.size() >= 3) {
    mode = "erg", target = get16(v, 1);
  } else if (op == 0x07) {
  } else if (op == 0x11 && v.size() >= 7) {
    mode = "sim", grade = get16(v, 3) / 100.0;
  } else {
    return {0x80, op, unsupported};
  }
  return {0x80, op, ok};
}

void FakeTrainer::emit(uint8_t handle, const std::vector<uint8_t>& v) {
  if (state_ != TL_READY || !notifying(handle)) return;
  if (on_notify) on_notify(handle, tl_uuid_short(chars_[handle].uuid), v.data(), v.size());
  if (link_) link_->notified(handle, v.data(), v.size());
}

void FakeTrainer::set_state(uint8_t s) {
  if (s == state_) return;
  state_ = s;
  if (s != TL_READY) {
    replies_.clear();
    has_control_ = false;
    mode = "idle";
    notify_ = 0;
  } else {
    notify_ = (1ull << kBike) | (1ull << kHr);  // the bridge turns its own back on
  }
  if (link_) link_->trainer_changed();
}

void FakeTrainer::drop(uint32_t now, uint32_t ms) {
  set_state(TL_SCANNING);
  wake_at_ = now + ms;
  if (!wake_at_) wake_at_ = 1;
}

void FakeTrainer::release() {
  wake_at_ = 0;
  set_state(TL_RELEASED);
}

void FakeTrainer::attach_trainer() {
  wake_at_ = 0;
  set_state(TL_READY);
}

void FakeTrainer::step(uint32_t now) {
  if (!last_step_) last_step_ = now;
  double dt = (now - last_step_) / 1000.0;
  last_step_ = now;
  now_ = now;

  if (wake_at_ && (int32_t)(now - wake_at_) >= 0) {
    wake_at_ = 0;
    set_state(TL_CONNECTING);
    set_state(TL_DISCOVERING);
    set_state(TL_READY);
  }

  while (!replies_.empty()) {
    Reply r = std::move(replies_.front());
    replies_.pop_front();
    if (link_) link_->done(r.token, r.status, r.value.data(), r.value.size());
    if (r.indicate >= 0) emit((uint8_t)r.indicate, r.extra);
  }

  // The rider, as in fakebridge.py.
  t_ += dt;
  double wanted = mode == "erg" ? target : mode == "resistance" ? 80 + level * 3 : fmax(0.0, effort * (1 + 0.07 * grade));
  double wobble = 1 + 0.04 * sin(t_ * 1.7) + 0.02 * sin(t_ * 5.3);
  power += (wanted * wobble - power) * fmin(1.0, dt * 1.5);
  double wanted_cadence = power < 5 ? 0.0 : fmax(55.0, 88 - 2.0 * fmax(0.0, grade));
  cadence += (wanted_cadence - cadence) * fmin(1.0, dt * 2);
  hr += (95 + power * 0.28 - hr) * fmin(1.0, dt * 0.05);

  if (state_ == TL_READY && (int32_t)(now - next_data_) >= 0) {
    next_data_ = now + (uint32_t)(1000 / hz);
    double kmh = power > 0 ? 3.6 * sqrt(power / 6.0) : 0;
    std::vector<uint8_t> bike;
    put16(bike, 0x0244);  // speed, cadence, power, heart rate
    put16(bike, (int)(kmh * 100));
    put16(bike, (int)(cadence * 2));
    put16(bike, (int)power);
    bike.push_back((uint8_t)hr);
    emit(kBike, bike);
    std::vector<uint8_t> cp;
    put16(cp, 0);
    put16(cp, (int)power);
    emit(kCp, cp);
    emit(kHr, {0, (uint8_t)hr});
  }
}

}  // namespace bridge
