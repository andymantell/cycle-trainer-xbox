#include "ble_trainer.h"

#include <NimBLEDevice.h>
#include <Preferences.h>

#include <atomic>
#include <string>
#include <vector>

namespace bridge {

namespace {

// ---- shared between the Bluetooth task and the loop, under g_mutex ----
SemaphoreHandle_t g_mutex;
tl_bridge_state g_state{};
tl_char g_table[TL_MAX_CHARS];
uint16_t g_uuid16[TL_MAX_CHARS];
size_t g_count = 0;
uint64_t g_notifying = 0, g_keeps = 0;
uint32_t g_generation = 0;

// ---- the Bluetooth task's own ----
QueueHandle_t g_requests, g_events;
NimBLEClient* g_client = nullptr;
std::vector<NimBLERemoteCharacteristic*> g_chars;  // by handle; changed only while nothing is subscribed
std::atomic<bool> g_found{false};
NimBLEAddress g_found_address;
std::string g_found_name;
int8_t g_found_rssi = 0;
std::string g_saved;  // the remembered trainer's address, "" for any
Preferences g_prefs;
BleTrainer::Event g_notify_event;  // built in NimBLE's task, one at a time

bool looks_like_trainer(const NimBLEAdvertisedDevice* d) {
  if (!g_saved.empty()) return d->getAddress().toString() == g_saved;
  // UNVERIFIED for the Zwift Hub: whether it advertises FTMS (0x1826) and
  // what name it uses. A forum post says it advertises as a heart rate
  // monitor. Step E1 settles it; until then, FTMS or a name with "Zwift".
  if (d->isAdvertisingService(NimBLEUUID((uint16_t)0x1826))) return true;
  std::string name = d->getName();
  for (auto& c : name) c = (char)tolower((unsigned char)c);
  return name.find("zwift") != std::string::npos;
}

class ScanCallbacks : public NimBLEScanCallbacks {
  void onResult(const NimBLEAdvertisedDevice* d) override {
    if (g_found || !looks_like_trainer(d)) return;
    g_found_address = d->getAddress();
    g_found_name = d->getName();
    g_found_rssi = (int8_t)d->getRSSI();
    g_found = true;
    NimBLEDevice::getScan()->stop();
  }
} g_scan_callbacks;

void post(BleTrainer::Event& e, TickType_t wait) { xQueueSend(g_events, &e, wait); }

void set_state(uint8_t state) {
  xSemaphoreTake(g_mutex, portMAX_DELAY);
  bool none = state == TL_SCANNING || state == TL_RELEASED;
  g_state.state = state;
  g_state.rssi = none ? 0 : g_found_rssi;
  memset(g_state.address, 0, 6);
  g_state.name[0] = 0;
  if (!none) {
    const uint8_t* v = g_found_address.getVal();  // NimBLE keeps it least significant byte first
    for (int i = 0; i < 6; i++) g_state.address[i] = v[5 - i];
    snprintf(g_state.name, sizeof g_state.name, "%s", g_found_name.c_str());
  }
  if (state != TL_READY) {
    g_count = 0;
    g_notifying = g_keeps = 0;
    g_generation++;
  }
  xSemaphoreGive(g_mutex);
  BleTrainer::Event e{};
  e.kind = BleTrainer::kChanged;
  post(e, portMAX_DELAY);
}

void to_text_order(const NimBLEUUID& in, uint8_t out[16], uint16_t* short_uuid) {
  NimBLEUUID u = in;
  *short_uuid = 0;
  if (u.bitSize() == 16) {
    const uint8_t* v = u.getValue();
    *short_uuid = (uint16_t)(v[0] | (v[1] << 8));
    tl_uuid16(*short_uuid, out);
    return;
  }
  u.to128();
  const uint8_t* v = u.getValue();  // least significant byte first
  for (int i = 0; i < 16; i++) out[i] = v[15 - i];
  *short_uuid = tl_uuid_short(out);
}

void on_notify(NimBLERemoteCharacteristic* chr, uint8_t* data, size_t len, bool) {
  for (size_t h = 0; h < g_chars.size(); h++) {
    if (g_chars[h] != chr) continue;
    g_notify_event.kind = BleTrainer::kNotified;
    g_notify_event.handle = (uint8_t)h;
    g_notify_event.len = (uint16_t)(len > LinkServer::kMaxValue ? LinkServer::kMaxValue : len);
    memcpy(g_notify_event.value, data, g_notify_event.len);
    post(g_notify_event, 0);  // if the loop is behind, drop it: the next one is 100 ms away
    return;
  }
}

void set_notify_bit(uint8_t h, bool on) {
  xSemaphoreTake(g_mutex, portMAX_DELAY);
  if (on)
    g_notifying |= 1ull << h;
  else
    g_notifying &= ~(1ull << h);
  xSemaphoreGive(g_mutex);
}

// Connects to what the scan found, lists every characteristic, and turns
// on the ones the screen needs. False if any of it failed.
bool connect_and_discover() {
  set_state(TL_CONNECTING);
  if (!g_client) {
    g_client = NimBLEDevice::createClient();
    g_client->setConnectTimeout(10 * 1000);
  }
  if (!g_client->connect(g_found_address)) return false;
  Serial.printf("[ble] connected to %s, MTU %u\n", g_found_address.toString().c_str(), (unsigned)g_client->getMTU());
  set_state(TL_DISCOVERING);

  g_chars.clear();
  tl_char table[TL_MAX_CHARS];
  uint16_t uuid16[TL_MAX_CHARS];
  const auto& services = g_client->getServices(true);
  for (NimBLERemoteService* s : services) {
    uint8_t service[16];
    uint16_t service16;
    to_text_order(s->getUUID(), service, &service16);
    if (service16 == 0x1800 || service16 == 0x1801) continue;  // generic access and attribute: the game doesn't need them
    for (NimBLERemoteCharacteristic* c : s->getCharacteristics(true)) {
      if (g_chars.size() >= TL_MAX_CHARS) break;
      tl_char& t = table[g_chars.size()];
      memcpy(t.service, service, 16);
      to_text_order(c->getUUID(), t.uuid, &uuid16[g_chars.size()]);
      t.props = (c->canRead() ? TL_PROP_READ : 0) | (c->canWriteNoResponse() ? TL_PROP_WRITE_NR : 0) |
                (c->canWrite() ? TL_PROP_WRITE : 0) | (c->canNotify() ? TL_PROP_NOTIFY : 0) |
                (c->canIndicate() ? TL_PROP_INDICATE : 0);
      g_chars.push_back(c);
    }
  }
  if (!g_client->isConnected()) return false;

  // The screen's own: bike data and heart rate; cycling power if there's no bike data.
  bool has_bike = false;
  for (size_t h = 0; h < g_chars.size(); h++) has_bike |= uuid16[h] == kUuidBikeData;
  uint64_t keeps = 0, notifying = 0;
  for (size_t h = 0; h < g_chars.size(); h++) {
    bool want = uuid16[h] == kUuidBikeData || uuid16[h] == kUuidHeartRate || (!has_bike && uuid16[h] == kUuidCyclingPower);
    if (!want || !(table[h].props & (TL_PROP_NOTIFY | TL_PROP_INDICATE))) continue;
    keeps |= 1ull << h;
    if (g_chars[h]->subscribe(g_chars[h]->canNotify(), on_notify)) notifying |= 1ull << h;
  }

  if (g_saved.empty()) {  // the first trainer found is the one from now on
    g_saved = g_found_address.toString();
    g_prefs.putString("trainer", g_saved.c_str());
  }

  xSemaphoreTake(g_mutex, portMAX_DELAY);
  memcpy(g_table, table, sizeof(tl_char) * g_chars.size());
  memcpy(g_uuid16, uuid16, sizeof(uint16_t) * g_chars.size());
  g_count = g_chars.size();
  g_keeps = keeps;
  g_notifying = notifying;
  xSemaphoreGive(g_mutex);
  set_state(TL_READY);
  return true;
}

void drop_link(uint8_t next_state) {
  g_chars.clear();
  if (g_client && g_client->isConnected()) g_client->disconnect();
  g_found = false;
  set_state(next_state);
}

void run(BleTrainer::Request& r) {
  BleTrainer::Event e{};
  e.kind = BleTrainer::kDone;
  e.token = r.token;
  e.status = TL_OK;
  uint32_t gen;
  uint8_t state;
  xSemaphoreTake(g_mutex, portMAX_DELAY);
  gen = g_generation;
  state = g_state.state;
  xSemaphoreGive(g_mutex);
  if (state != TL_READY || r.generation != gen || r.handle >= g_chars.size()) {
    e.status = TL_NOT_READY;
    post(e, portMAX_DELAY);
    return;
  }
  NimBLERemoteCharacteristic* c = g_chars[r.handle];
  switch (r.cmd) {
    case BleTrainer::kRead: {
      // NimBLE-Arduino's readValue doesn't say whether it failed; an empty
      // value from a dropped link is caught by isConnected() below.
      NimBLEAttValue v = c->readValue();
      e.len = (uint16_t)(v.size() > LinkServer::kMaxValue ? LinkServer::kMaxValue : v.size());
      memcpy(e.value, v.data(), e.len);
      break;
    }
    case BleTrainer::kWrite:
    case BleTrainer::kWriteNoResponse:
      if (!c->writeValue(r.value, r.len, r.cmd == BleTrainer::kWrite)) e.status = TL_BLE_ERROR;
      break;
    case BleTrainer::kNotifyOn:
      if (c->subscribe(c->canNotify(), on_notify))
        set_notify_bit(r.handle, true);
      else
        e.status = TL_BLE_ERROR;
      break;
    case BleTrainer::kNotifyOff:
      if (c->unsubscribe())
        set_notify_bit(r.handle, false);
      else
        e.status = TL_BLE_ERROR;
      break;
    default:
      break;
  }
  if (!g_client->isConnected()) e.status = TL_BLE_ERROR;
  post(e, portMAX_DELAY);
}

void task(void*) {
  NimBLEScan* scan = NimBLEDevice::getScan();
  scan->setScanCallbacks(&g_scan_callbacks, false);
  scan->setActiveScan(true);  // for the name in the scan response
  scan->setInterval(100);
  scan->setWindow(50);  // half the radio time, so Wi-Fi gets the rest (UNVERIFIED: tune at E4)
  BleTrainer::Request r;
  for (;;) {
    if (xQueueReceive(g_requests, &r, pdMS_TO_TICKS(50)) == pdTRUE) {
      if (r.cmd == BleTrainer::kRelease) {
        scan->stop();
        drop_link(TL_RELEASED);
      } else if (r.cmd == BleTrainer::kTake) {
        if (g_state.state == TL_RELEASED) set_state(TL_SCANNING);
      } else if (r.cmd == BleTrainer::kForget) {
        g_saved.clear();
        g_prefs.remove("trainer");
        scan->stop();
        drop_link(TL_SCANNING);
      } else {
        run(r);
      }
      continue;
    }
    switch (g_state.state) {
      case TL_RELEASED:
        break;
      case TL_SCANNING:
        if (g_found) {
          if (!connect_and_discover()) drop_link(TL_SCANNING);
        } else if (!scan->isScanning()) {
          scan->start(0, false, true);  // until stopped; the Hub only wakes when pedalled
        }
        break;
      case TL_READY:
        if (!g_client->isConnected()) drop_link(TL_SCANNING);  // asleep, or out of range
        break;
      default:
        break;
    }
  }
}

}  // namespace

void BleTrainer::begin(LinkServer* link, Telemetry* telemetry) {
  link_ = link;
  telemetry_ = telemetry;
  g_mutex = xSemaphoreCreateMutex();
  g_requests = xQueueCreate(LinkServer::kQueue + 4, sizeof(Request));
  g_events = xQueueCreate(24, sizeof(Event));
  requests_ = g_requests;
  events_ = g_events;
  g_prefs.begin("ble", false);
  g_saved = g_prefs.getString("trainer", "").c_str();
  g_state.state = TL_SCANNING;
  snap_.state = TL_SCANNING;
  NimBLEDevice::init("");
  NimBLEDevice::setMTU(247);
  xTaskCreatePinnedToCore(task, "ble_trainer", 8192, nullptr, 2, nullptr, 0);
}

void BleTrainer::poll(uint32_t now) {
  while (xQueueReceive(events_, &ev_, 0) == pdTRUE) {
    switch (ev_.kind) {
      case kChanged: {
        xSemaphoreTake(g_mutex, portMAX_DELAY);
        snap_ = g_state;
        count_ = g_state.state == TL_READY ? g_count : 0;
        memcpy(table_, g_table, sizeof(tl_char) * count_);
        memcpy(uuid16_, g_uuid16, sizeof(uint16_t) * count_);
        notifying_ = g_notifying;
        keeps_ = g_keeps;
        generation_ = g_generation;
        xSemaphoreGive(g_mutex);
        if (snap_.state != TL_READY) telemetry_->clear();
        link_->trainer_changed();
        break;
      }
      case kDone:
        xSemaphoreTake(g_mutex, portMAX_DELAY);
        notifying_ = g_notifying;
        xSemaphoreGive(g_mutex);
        if (ev_.status != TL_OK) done_errors++;
        link_->done(ev_.token, ev_.status, ev_.value, ev_.len);
        break;
      case kNotified:
        notified_count++;
        if (debug_notify) {
          Serial.printf("[notify] h%u %04x len %u:", ev_.handle, ev_.handle < count_ ? uuid16_[ev_.handle] : 0,
                        ev_.len);
          for (uint16_t i = 0; i < ev_.len; i++) Serial.printf(" %02x", ev_.value[i]);
          Serial.println();
        }
        if (ev_.handle < count_) telemetry_->feed(uuid16_[ev_.handle], ev_.value, ev_.len, now);
        link_->notified(ev_.handle, ev_.value, ev_.len);
        break;
    }
  }
}

size_t BleTrainer::table(const tl_char** chars) const {
  *chars = table_;
  return count_;
}

void BleTrainer::send(Request& r) {
  r.generation = generation_;
  if (xQueueSend(requests_, &r, 0) != pdTRUE && r.token) link_->done(r.token, TL_TIMEOUT, nullptr, 0);
}

void BleTrainer::read(uint32_t token, uint8_t handle) {
  req_.cmd = kRead;
  req_.handle = handle;
  req_.len = 0;
  req_.token = token;
  send(req_);
}

void BleTrainer::write(uint32_t token, uint8_t handle, const uint8_t* value, size_t n, bool with_response) {
  req_.cmd = with_response ? kWrite : kWriteNoResponse;
  req_.handle = handle;
  req_.len = (uint16_t)(n > LinkServer::kMaxValue ? LinkServer::kMaxValue : n);
  memcpy(req_.value, value, req_.len);
  req_.token = token;
  send(req_);
}

void BleTrainer::set_notify(uint32_t token, uint8_t handle, bool on) {
  req_.cmd = on ? kNotifyOn : kNotifyOff;
  req_.handle = handle;
  req_.len = 0;
  req_.token = token;
  send(req_);
}

void BleTrainer::release() {
  req_.cmd = kRelease;
  req_.token = 0;
  send(req_);
}

void BleTrainer::take() {
  req_.cmd = kTake;
  req_.token = 0;
  send(req_);
}

void BleTrainer::forget() {
  req_.cmd = kForget;
  req_.token = 0;
  send(req_);
}

}  // namespace bridge
