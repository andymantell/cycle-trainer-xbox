// The bridge's side of Trainer Link (protocol/SPEC.md), with no sockets
// and no Bluetooth in it: bytes come in through received(), frames go out
// through a Sink, and Bluetooth work goes to a Trainer. The ESP32 wires it
// to a WiFiServer and NimBLE; the host build wires it to POSIX sockets and
// a simulated trainer, so tools/fakegame.py --check can run against it.
//
// Not thread-safe: call everything from one task (the Arduino loop).
#pragma once

#include <stddef.h>
#include <stdint.h>

#include "trainer.h"
#include "trainer_link.h"

namespace bridge {

// Where frames go: the one TCP client.
class Sink {
 public:
  virtual ~Sink() = default;
  virtual void send(const uint8_t* data, size_t n) = 0;
  virtual void close() = 0;  // drop the client; the link server has already let it go
};

struct Firmware {
  uint8_t major, minor, patch;
};

class LinkServer {
 public:
  static constexpr size_t kQueue = 8;          // Bluetooth operations held, the one running included
  static constexpr size_t kMaxValue = 512;     // the longest attribute value Bluetooth allows
  static constexpr uint32_t kOpTimeoutMs = 3000;

  LinkServer(Trainer& trainer, Sink& sink, const char* name, Firmware fw);

  // ---- from the transport ----
  void connected(uint32_t now);  // a new client (the transport has dropped any old one, calling disconnected())
  void received(const uint8_t* data, size_t n, uint32_t now);
  void disconnected();  // the client went (closed, error)
  void tick(uint32_t now);  // call often: pings, silence, operation timeouts

  // ---- from the trainer ----
  void trainer_changed();  // describe() changed: state, or the trainer's name or address
  void notified(uint8_t handle, const uint8_t* value, size_t n);
  void done(uint32_t token, uint8_t status, const uint8_t* value, size_t n);

  // ---- from the screen ----
  // Sends INPUT (tl_input). False if no game is connected to hear it.
  bool input(uint8_t event);
  // Sends a menu event (TL_MENU_BACK and up) with a value and the id of
  // the menu on show. False if the game hasn't sent a MENU to answer.
  bool menu_input(uint8_t event, uint8_t value);
  // Sends a pick (TL_CHOICE_PICK) of a tl_side for the choice that is open.
  // False if none is.
  bool choice_input(uint8_t side);

  // ---- from the web pages (web_pages.h) ----
  // Sends FORM (1.2). False if no game has said hello to hear it.
  bool form(const tl_form& f);

  // ---- for the screen ----
  bool has_client() const { return client_; }
  bool game_ready() const { return client_ && hello_; }  // the game has said hello
  const char* game_name() const { return game_name_; }
  bool has_display() const { return has_display_; }
  const tl_display& display() const { return display_; }
  uint32_t display_count() const { return display_count_; }  // bumps on every DISPLAY
  bool has_menu() const { return has_menu_; }  // the game's MENU, until riding or the connection ends
  const tl_menu& menu() const { return menu_; }
  uint32_t menu_count() const { return menu_count_; }  // bumps on every MENU taken
  bool has_choice() const { return has_choice_; }  // the game's CHOICE, while it is open
  const tl_choice& choice() const { return choice_; }
  uint32_t choice_count() const { return choice_count_; }  // bumps on every CHOICE taken

  // ---- for tests ----
  bool subscribed(uint8_t handle) const { return handle < 64 && (subs_ >> handle) & 1; }
  bool has_will() const { return will_len_ > 0; }
  uint64_t subscriptions() const { return subs_; }  // for the serial log
  size_t queued() const { return count_; }

 private:
  enum Kind : uint8_t { kRead, kWrite, kNotifyOn, kNotifyOff };
  struct Op {
    Kind kind;
    uint8_t seq;        // 0: the bridge's own, no RESULT
    uint8_t handle;
    bool with_response;
    uint32_t conn;      // which connection asked
    uint32_t token;
    uint32_t started;
    size_t len;
    uint8_t value[kMaxValue];
  };

  void on_frame(uint8_t type, uint8_t seq, const uint8_t* p, size_t n);
  void on_hello(const uint8_t* p, size_t n);
  void on_request(uint8_t type, uint8_t seq, const uint8_t* p, size_t n);
  void send(uint8_t type, uint8_t seq, const uint8_t* payload, size_t n);
  void send_result(uint8_t seq, uint8_t status, const uint8_t* value = nullptr, size_t n = 0);
  void send_state();
  void close_client();
  void client_gone();
  Op* push();
  void pump();
  void start(Op& op);
  void finish(uint8_t status, const uint8_t* value, size_t n);
  void flush(uint8_t status);
  bool ready() const;
  uint8_t props(uint8_t handle) const;  // 0 if no such handle
  size_t table_size() const;

  Trainer& trainer_;
  Sink& sink_;
  char name_[TL_MAX_STRING + 1];
  Firmware fw_;

  bool client_ = false;
  bool hello_ = false;
  uint32_t conn_ = 0;
  char game_name_[TL_MAX_STRING + 1] = "";
  uint8_t rx_[TL_HEADER + TL_MAX_PAYLOAD];
  size_t rx_len_ = 0;
  uint8_t tx_[TL_HEADER + TL_MAX_PAYLOAD];
  uint8_t scratch_[TL_MAX_PAYLOAD];  // payloads are built here, then framed into tx_
  uint32_t last_rx_ = 0, last_tx_ = 0;
  uint8_t ping_seq_ = 0;
  uint8_t input_counter_ = 0;

  uint64_t subs_ = 0;  // handles the game has subscribed to on this connection
  uint8_t will_handle_ = 0;
  uint8_t will_[TL_MAX_WILL];
  size_t will_len_ = 0;

  bool has_display_ = false;
  tl_display display_{};
  uint32_t display_count_ = 0;
  bool has_menu_ = false;
  tl_menu menu_{};
  tl_menu scratch_menu_{};  // parsed here first, so a bad MENU can't half-overwrite the good one
  uint32_t menu_count_ = 0;
  bool has_choice_ = false;
  tl_choice choice_{};
  uint32_t choice_count_ = 0;

  Op ops_[kQueue];
  size_t head_ = 0, count_ = 0;
  bool running_ = false;  // ops_[head_] is with the trainer
  bool pumping_ = false;
  uint32_t next_token_ = 1;
  uint32_t now_ = 0;
};

}  // namespace bridge
