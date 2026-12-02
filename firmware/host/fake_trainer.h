// A simulated trainer behind the Trainer interface, for running the link
// server on a PC. It is the same made-up trainer as tools/fakebridge.py:
// the same characteristic table, the same FTMS control point answers, and
// a rider whose power follows what the game asks for.
#pragma once

#include <deque>
#include <functional>
#include <string>
#include <vector>

#include "link_server.h"
#include "trainer.h"

namespace bridge {

class FakeTrainer : public Trainer {
 public:
  // Handles, as in fakebridge.py.
  enum : uint8_t { kFeature, kBike, kControl, kStatus, kResRange, kPowerRange, kCp, kCpFeature, kHr, kMaker, kCount };

  FakeTrainer();
  void attach(LinkServer* link) { link_ = link; }
  // Called with every notification Bluetooth would deliver (for telemetry).
  std::function<void(uint8_t handle, uint16_t uuid, const uint8_t*, size_t)> on_notify;

  // ---- Trainer ----
  tl_bridge_state describe() const override;
  size_t table(const tl_char** chars) const override;
  bool notifying(uint8_t handle) const override;
  bool keeps(uint8_t handle) const override { return handle == kBike || handle == kHr; }
  void read(uint32_t token, uint8_t handle) override;
  void write(uint32_t token, uint8_t handle, const uint8_t* value, size_t n, bool with_response) override;
  void set_notify(uint32_t token, uint8_t handle, bool on) override;

  // ---- the simulation ----
  // Advance time: the rider, pending replies, a dropout in progress.
  void step(uint32_t now);
  void drop(uint32_t now, uint32_t ms = 3000);  // the trainer goes to sleep for a while
  void release();
  void attach_trainer();
  // Replies come back on the next step() instead of at once, as Bluetooth's would.
  bool async = true;
  double effort = 150;  // W the rider holds on the flat
  std::vector<std::pair<uint8_t, std::vector<uint8_t>>> writes;  // every write made, for tests
  double hz = 10;  // bike data notifications a second

  // The rider, for tests.
  std::string mode = "idle";
  double grade = 0, target = 0, level = 0, power = 0, cadence = 0, hr = 95;

 private:
  void set_state(uint8_t s);
  std::vector<uint8_t> control_point(const std::vector<uint8_t>& v);
  void emit(uint8_t handle, const std::vector<uint8_t>& v);
  void done(uint32_t token, uint8_t status, std::vector<uint8_t> value = {});

  LinkServer* link_ = nullptr;
  tl_char chars_[kCount];
  uint8_t state_ = TL_READY;
  uint64_t notify_ = 0;
  bool has_control_ = false;
  uint32_t now_ = 0, last_step_ = 0, next_data_ = 0, wake_at_ = 0;
  double t_ = 0;
  struct Reply {
    uint32_t token;
    uint8_t status;
    std::vector<uint8_t> value;
    int indicate = -1;  // a handle to send `extra` on afterwards
    std::vector<uint8_t> extra;
  };
  std::deque<Reply> replies_;
};

}  // namespace bridge
