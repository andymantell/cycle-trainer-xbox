// The trainer's one Bluetooth LE connection, through NimBLE-Arduino, behind
// the Trainer interface the link server uses (docs/PLAN.md, ble_central).
//
// UNTESTED ON HARDWARE: written before the board arrived. It compiles in
// CI; step E1 is where it first meets a Zwift Hub.
//
// Bluetooth runs in its own FreeRTOS task, because NimBLE-Arduino's read,
// write and subscribe calls block. The task and the Arduino loop talk only
// through two queues and a snapshot under a mutex; poll() in the loop
// hands what came back to the link server and the telemetry.
#pragma once

#include <Arduino.h>
#include <freertos/FreeRTOS.h>
#include <freertos/queue.h>
#include <freertos/semphr.h>

#include "link_server.h"
#include "telemetry.h"
#include "trainer.h"

namespace bridge {

class BleTrainer : public Trainer {
 public:
  void begin(LinkServer* link, Telemetry* telemetry);
  void poll(uint32_t now);  // in loop(): results, notifications and state changes

  void release();      // let go of the trainer so something else can have it
  void take();         // look for it again
  void forget();       // forget the saved trainer and look for any
  bool released() const { return snap_.state == TL_RELEASED; }
  bool debug_notify = false;    // true: print every notification on the serial port
  uint32_t notified_count = 0;  // notifications from the trainer, for the serial log
  uint32_t done_errors = 0;     // requests that finished with an error, for the serial log
  uint16_t uuid16(uint8_t handle) const { return handle < count_ ? uuid16_[handle] : 0; }

  // ---- Trainer ----
  tl_bridge_state describe() const override { return snap_; }
  size_t table(const tl_char** chars) const override;
  bool notifying(uint8_t handle) const override { return handle < 64 && (notifying_ >> handle) & 1; }
  bool keeps(uint8_t handle) const override { return handle < 64 && (keeps_ >> handle) & 1; }
  void read(uint32_t token, uint8_t handle) override;
  void write(uint32_t token, uint8_t handle, const uint8_t* value, size_t n, bool with_response) override;
  void set_notify(uint32_t token, uint8_t handle, bool on) override;

  // Used by the Bluetooth task (public for its callbacks).
  enum Cmd : uint8_t { kRead, kWrite, kWriteNoResponse, kNotifyOn, kNotifyOff, kRelease, kTake, kForget };
  struct Request {
    Cmd cmd;
    uint8_t handle;
    uint16_t len;
    uint32_t token;
    uint32_t generation;
    uint8_t value[LinkServer::kMaxValue];
  };
  enum EventKind : uint8_t { kChanged, kDone, kNotified };
  struct Event {
    EventKind kind;
    uint8_t handle;
    uint8_t status;
    uint16_t len;
    uint32_t token;
    uint8_t value[LinkServer::kMaxValue];
  };

 private:
  void send(Request& r);

  LinkServer* link_ = nullptr;
  Telemetry* telemetry_ = nullptr;
  QueueHandle_t requests_ = nullptr;
  QueueHandle_t events_ = nullptr;
  Request req_;  // built here: too big for the loop's stack
  Event ev_;

  // The loop's copy of the Bluetooth side, refreshed on kChanged.
  tl_bridge_state snap_{};
  tl_char table_[TL_MAX_CHARS];
  uint16_t uuid16_[TL_MAX_CHARS] = {};
  size_t count_ = 0;
  uint64_t notifying_ = 0, keeps_ = 0;
  uint32_t generation_ = 0;
};

}  // namespace bridge
