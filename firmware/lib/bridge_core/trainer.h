// The trainer as the link server sees it: the one Bluetooth LE connection,
// behind an interface so the same link server runs against the real
// NimBLE central on the ESP32 and a simulated trainer on a PC.
#pragma once

#include <stddef.h>
#include <stdint.h>

#include "trainer_link.h"

namespace bridge {

class Trainer {
 public:
  virtual ~Trainer() = default;

  // Where the Bluetooth link is: state (tl_state), signal, address, name.
  virtual tl_bridge_state describe() const = 0;

  // The characteristic table, valid while the state is ready. A handle is
  // an index into it.
  virtual size_t table(const tl_char** chars) const = 0;

  // Whether notifications (or indications) are on in Bluetooth right now
  // for this handle, for any reason.
  virtual bool notifying(uint8_t handle) const = 0;

  // Whether the bridge wants this handle's notifications for its own
  // screen, so they stay on when the game unsubscribes.
  virtual bool keeps(uint8_t handle) const = 0;

  // Start one Bluetooth operation. The trainer calls LinkServer::done()
  // with the same token when it finishes, exactly once, possibly before
  // returning. The link server runs one at a time.
  virtual void read(uint32_t token, uint8_t handle) = 0;
  virtual void write(uint32_t token, uint8_t handle, const uint8_t* value, size_t n, bool with_response) = 0;
  virtual void set_notify(uint32_t token, uint8_t handle, bool on) = 0;
};

}  // namespace bridge
