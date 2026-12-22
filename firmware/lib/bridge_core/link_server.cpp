#include "link_server.h"

#include <string.h>

namespace bridge {

namespace {
void copy_name(char* dst, const char* src) {
  size_t n = src ? strlen(src) : 0;
  if (n > TL_MAX_STRING) n = TL_MAX_STRING;
  if (n) memcpy(dst, src, n);
  dst[n] = 0;
}
}  // namespace

LinkServer::LinkServer(Trainer& trainer, Sink& sink, const char* name, Firmware fw)
    : trainer_(trainer), sink_(sink), fw_(fw) {
  copy_name(name_, name);
}

// ---------------------------------------------------------------- transport

void LinkServer::connected(uint32_t now) {
  if (client_) client_gone();
  now_ = now;
  client_ = true;
  hello_ = false;
  rx_len_ = 0;
  last_rx_ = last_tx_ = now;
}

void LinkServer::received(const uint8_t* data, size_t n, uint32_t now) {
  if (!client_) return;
  now_ = now;
  last_rx_ = now;
  uint32_t conn = conn_;
  while (n > 0 && client_ && conn == conn_) {
    size_t take = sizeof rx_ - rx_len_;
    if (take > n) take = n;
    memcpy(rx_ + rx_len_, data, take);
    rx_len_ += take;
    data += take;
    n -= take;

    size_t used = 0;
    for (;;) {
      uint8_t type, seq;
      const uint8_t* payload;
      size_t len;
      int got = tl_next(rx_ + used, rx_len_ - used, &type, &seq, &payload, &len);
      if (got < 0) {  // a length over the limit: a protocol error
        close_client();
        return;
      }
      if (got == 0) break;
      on_frame(type, seq, payload, len);
      if (!client_ || conn != conn_) return;  // the frame closed the connection
      used += (size_t)got;
    }
    if (used) {
      memmove(rx_, rx_ + used, rx_len_ - used);
      rx_len_ -= used;
    }
  }
}

void LinkServer::disconnected() {
  if (client_) client_gone();
}

void LinkServer::tick(uint32_t now) {
  now_ = now;
  if (running_ && count_ && now - ops_[head_].started > kOpTimeoutMs) finish(TL_TIMEOUT, nullptr, 0);
  if (!client_) return;
  if (now - last_rx_ > TL_DEAD_AFTER_MS) {
    close_client();
    return;
  }
  if (hello_ && now - last_tx_ >= TL_PING_AFTER_MS) {
    ping_seq_ = (uint8_t)(ping_seq_ % 255 + 1);
    send(TL_PING, ping_seq_, nullptr, 0);
  }
}

void LinkServer::close_client() {
  if (!client_) return;
  client_gone();
  sink_.close();
}

void LinkServer::client_gone() {
  client_ = false;
  hello_ = false;
  conn_++;  // results still on their way belong to nobody now
  rx_len_ = 0;
  game_name_[0] = 0;
  has_display_ = false;
  has_menu_ = false;
  has_choice_ = false;

  // The gone client's queued requests need not run. Keep the running one
  // (Bluetooth is busy with it) and the bridge's own.
  size_t kept = 0;
  for (size_t i = 0; i < count_; i++) {
    Op& op = ops_[(head_ + i) % kQueue];
    bool keep = (i == 0 && running_) || op.seq == 0;
    if (keep) {
      if (kept != i) ops_[(head_ + kept) % kQueue] = op;
      kept++;
    }
  }
  count_ = kept;

  if (will_len_ && ready()) {
    if (Op* op = push()) {
      op->kind = kWrite;
      op->seq = 0;
      op->handle = will_handle_;
      op->with_response = true;
      op->len = will_len_;
      memcpy(op->value, will_, will_len_);
    }
  }
  will_len_ = 0;

  // Subscriptions die with the connection. Turn off the ones the screen
  // doesn't need.
  if (ready()) {
    for (uint8_t h = 0; h < 64; h++) {
      if (!((subs_ >> h) & 1) || trainer_.keeps(h)) continue;
      if (Op* op = push()) {
        op->kind = kNotifyOff;
        op->seq = 0;
        op->handle = h;
        op->len = 0;
      }
    }
  }
  subs_ = 0;
  pump();
}

// ---------------------------------------------------------------- sending

void LinkServer::send(uint8_t type, uint8_t seq, const uint8_t* payload, size_t n) {
  if (!client_) return;
  size_t len = tl_frame(tx_, sizeof tx_, type, seq, payload, n);
  if (!len) return;
  sink_.send(tx_, len);
  last_tx_ = now_;
}

void LinkServer::send_result(uint8_t seq, uint8_t status, const uint8_t* value, size_t n) {
  if (n > kMaxValue) n = kMaxValue;
  send(TL_RESULT, seq, scratch_, tl_pack_result(scratch_, sizeof scratch_, status, value, n));
}

void LinkServer::send_state() {
  tl_bridge_state s = trainer_.describe();
  uint8_t* p = scratch_;
  send(TL_BRIDGE_STATE, 0, p, tl_pack_bridge_state(p, sizeof scratch_, &s));
  if (s.state == TL_READY) {
    const tl_char* chars = nullptr;
    size_t count = trainer_.table(&chars);
    if (count > TL_MAX_CHARS) count = TL_MAX_CHARS;
    send(TL_GATT_TABLE, 0, p, tl_pack_gatt_table(p, sizeof scratch_, chars, count));
  }
}

bool LinkServer::input(uint8_t event) {
  if (!game_ready()) return false;
  input_counter_ = (uint8_t)(input_counter_ + 1);
  uint8_t p[2];
  send(TL_INPUT, 0, p, tl_pack_input(p, sizeof p, event, input_counter_));
  return true;
}

bool LinkServer::menu_input(uint8_t event, uint8_t value) {
  if (!game_ready() || !has_menu_) return false;  // only to a game that sent a MENU
  input_counter_ = (uint8_t)(input_counter_ + 1);
  uint8_t p[4];
  send(TL_INPUT, 0, p, tl_pack_input_menu(p, sizeof p, event, input_counter_, value, menu_.id));
  return true;
}

bool LinkServer::choice_input(uint8_t side) {
  if (!game_ready() || !has_choice_) return false;
  input_counter_ = (uint8_t)(input_counter_ + 1);
  uint8_t p[4];
  send(TL_INPUT, 0, p, tl_pack_input_menu(p, sizeof p, TL_CHOICE_PICK, input_counter_, side, choice_.id));
  return true;
}

bool LinkServer::form(const tl_form& f) {
  if (!game_ready()) return false;
  size_t n = tl_pack_form(scratch_, sizeof scratch_, &f);
  if (!n) return false;
  send(TL_FORM, 0, scratch_, n);
  return true;
}

// ---------------------------------------------------------------- receiving

void LinkServer::on_frame(uint8_t type, uint8_t seq, const uint8_t* p, size_t n) {
  if (type == TL_HELLO) {
    on_hello(p, n);
    return;
  }
  if (!hello_) return;  // nothing counts before HELLO
  switch (type) {
    case TL_PING:
      send(TL_PONG, seq, nullptr, 0);
      break;
    case TL_PONG:
      break;
    case TL_READ:
    case TL_WRITE:
    case TL_SUBSCRIBE:
    case TL_LAST_WILL:
      on_request(type, seq, p, n);
      break;
    case TL_DISPLAY: {
      tl_display d;
      if (tl_parse_display(p, n, &d)) {
        display_ = d;
        has_display_ = true;
        display_count_++;
        if (d.screen == TL_SCREEN_RIDING) has_menu_ = false;  // riding clears the menu
        else has_choice_ = false;                             // and anything else a choice of ways
      }
      break;
    }
    case TL_MENU:
      // Ignored while riding. A menu that doesn't parse leaves the last one.
      if (has_display_ && display_.screen == TL_SCREEN_RIDING) break;
      if (tl_parse_menu(p, n, &scratch_menu_)) {
        menu_ = scratch_menu_;
        has_menu_ = true;
        menu_count_++;
      }
      break;
    case TL_CHOICE: {
      // Ignored unless riding. One that doesn't parse leaves the last one.
      if (!has_display_ || display_.screen != TL_SCREEN_RIDING) break;
      tl_choice c;
      if (tl_parse_choice(p, n, &c)) {
        choice_ = c;
        has_choice_ = c.flags & TL_CHOICE_OPEN;
        choice_count_++;
      }
      break;
    }
    default:
      break;  // a type from a later version: skip it
  }
}

void LinkServer::on_hello(const uint8_t* p, size_t n) {
  tl_hello h;
  if (!tl_parse_hello(p, n, &h)) {
    close_client();
    return;
  }
  bool ok = h.major == TL_MAJOR;
  send(TL_HELLO_ACK, 0, scratch_,
       tl_pack_hello_ack(scratch_, sizeof scratch_, ok ? TL_HELLO_OK : TL_HELLO_BAD_MAJOR, fw_.major, fw_.minor, fw_.patch,
                         name_));
  if (!ok) {
    close_client();
    return;
  }
  hello_ = true;
  copy_name(game_name_, h.name);
  send_state();
}

void LinkServer::on_request(uint8_t type, uint8_t seq, const uint8_t* p, size_t n) {
  if (n < 1) return send_result(seq, TL_MALFORMED);
  if (!ready()) return send_result(seq, TL_NOT_READY);
  uint8_t handle = p[0];
  if (handle >= table_size()) return send_result(seq, TL_BAD_HANDLE);
  uint8_t pr = props(handle);

  if (type == TL_LAST_WILL) {
    if (n - 1 > TL_MAX_WILL) return send_result(seq, TL_MALFORMED);
    if (n == 1) {
      will_len_ = 0;
      return send_result(seq, TL_OK);
    }
    if (!(pr & TL_PROP_WRITE)) return send_result(seq, TL_NOT_SUPPORTED);
    will_handle_ = handle;
    will_len_ = n - 1;
    memcpy(will_, p + 1, will_len_);
    return send_result(seq, TL_OK);
  }

  Kind kind;
  bool with_response = false;
  if (type == TL_READ) {
    if (!(pr & TL_PROP_READ)) return send_result(seq, TL_NOT_SUPPORTED);
    kind = kRead;
  } else if (type == TL_WRITE) {
    if (n < 2 || n - 2 > kMaxValue) return send_result(seq, TL_MALFORMED);
    if (!(pr & (TL_PROP_WRITE | TL_PROP_WRITE_NR))) return send_result(seq, TL_NOT_SUPPORTED);
    // Use the kind of write asked for where the characteristic has it,
    // else the one it has.
    with_response = (p[1] & 1) ? (pr & TL_PROP_WRITE) != 0 : (pr & TL_PROP_WRITE_NR) == 0;
    kind = kWrite;
  } else {  // SUBSCRIBE
    if (n < 2) return send_result(seq, TL_MALFORMED);
    if (!(pr & (TL_PROP_NOTIFY | TL_PROP_INDICATE))) return send_result(seq, TL_NOT_SUPPORTED);
    kind = p[1] ? kNotifyOn : kNotifyOff;
    if (kind == kNotifyOff) subs_ &= ~((uint64_t)1 << handle);  // stop forwarding now
  }

  Op* op = push();
  if (!op) return send_result(seq, TL_TIMEOUT);  // the queue is full
  op->kind = kind;
  op->seq = seq;
  op->handle = handle;
  op->with_response = with_response;
  op->len = kind == kWrite ? n - 2 : 0;
  if (op->len) memcpy(op->value, p + 2, op->len);
  pump();
}

// ---------------------------------------------------------------- the trainer

void LinkServer::trainer_changed() {
  tl_bridge_state s = trainer_.describe();
  if (s.state != TL_READY) {  // the trainer went: every handle is void
    subs_ = 0;
    will_len_ = 0;
    flush(TL_NOT_READY);
  }
  if (hello_) send_state();
}

void LinkServer::notified(uint8_t handle, const uint8_t* value, size_t n) {
  if (!hello_ || !subscribed(handle) || !ready()) return;
  if (n > kMaxValue) n = kMaxValue;
  send(TL_NOTIFY, 0, scratch_, tl_pack_notify(scratch_, sizeof scratch_, handle, value, n));
}

void LinkServer::done(uint32_t token, uint8_t status, const uint8_t* value, size_t n) {
  if (!running_ || !count_ || ops_[head_].token != token) return;  // timed out or flushed already
  finish(status, value, n);
}

// ---------------------------------------------------------------- the queue

LinkServer::Op* LinkServer::push() {
  if (count_ == kQueue) return nullptr;
  Op* op = &ops_[(head_ + count_) % kQueue];
  op->conn = conn_;
  op->token = 0;
  op->started = 0;
  count_++;
  return op;
}

void LinkServer::pump() {
  if (pumping_) return;  // done() came back inside start(): the loop below carries on
  pumping_ = true;
  while (!running_ && count_) {
    Op& op = ops_[head_];
    if (op.seq != 0 && op.conn != conn_) {  // its client has gone
      head_ = (head_ + 1) % kQueue;
      count_--;
      continue;
    }
    start(op);
  }
  pumping_ = false;
}

void LinkServer::start(Op& op) {
  if (!ready()) return finish(TL_NOT_READY, nullptr, 0);
  running_ = true;
  op.token = next_token_++;
  if (next_token_ == 0) next_token_ = 1;
  op.started = now_;
  switch (op.kind) {
    case kRead:
      trainer_.read(op.token, op.handle);
      break;
    case kWrite:
      trainer_.write(op.token, op.handle, op.value, op.len, op.with_response);
      break;
    case kNotifyOn:
      if (trainer_.notifying(op.handle)) return finish(TL_OK, nullptr, 0);
      trainer_.set_notify(op.token, op.handle, true);
      break;
    case kNotifyOff:
      // Leave it on if the screen wants it, or if the game subscribed again meanwhile.
      if (trainer_.keeps(op.handle) || subscribed(op.handle) || !trainer_.notifying(op.handle))
        return finish(TL_OK, nullptr, 0);
      trainer_.set_notify(op.token, op.handle, false);
      break;
  }
}

void LinkServer::finish(uint8_t status, const uint8_t* value, size_t n) {
  Op& op = ops_[head_];
  bool mine = op.seq != 0 && op.conn == conn_ && hello_;
  if (mine) {
    if (op.kind == kNotifyOn && status == TL_OK) subs_ |= (uint64_t)1 << op.handle;
    if (op.kind == kRead && status == TL_OK)
      send_result(op.seq, status, value, n);
    else
      send_result(op.seq, status);
  }
  head_ = (head_ + 1) % kQueue;
  count_--;
  running_ = false;
  pump();
}

void LinkServer::flush(uint8_t status) {
  for (size_t i = 0; i < count_; i++) {
    Op& op = ops_[(head_ + i) % kQueue];
    if (op.seq != 0 && op.conn == conn_ && hello_) send_result(op.seq, status);
  }
  head_ = 0;
  count_ = 0;
  running_ = false;  // a reply still on its way has a token nobody holds
}

// ---------------------------------------------------------------- helpers

bool LinkServer::ready() const { return trainer_.describe().state == TL_READY; }

size_t LinkServer::table_size() const {
  const tl_char* chars = nullptr;
  size_t n = trainer_.table(&chars);
  return n > TL_MAX_CHARS ? TL_MAX_CHARS : n;
}

uint8_t LinkServer::props(uint8_t handle) const {
  const tl_char* chars = nullptr;
  size_t n = trainer_.table(&chars);
  return handle < n && chars ? chars[handle].props : 0;
}

}  // namespace bridge
