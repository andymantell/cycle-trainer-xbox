#include "ride_store.h"

#include <stdlib.h>
#include <string.h>

namespace bridge {

RideStore::RideStore(Alloc alloc, Release release)
    : alloc_(alloc ? alloc : malloc), release_(release ? release : free) {}

RideStore::~RideStore() {
  abort();
  for (Ride& r : rides_) free_ride(r);
}

void RideStore::free_ride(Ride& r) {
  for (Blob& b : r.files) {
    if (b.data) release_(b.data);
    b = Blob{};
  }
}

bool RideStore::valid_id(const std::string& id) {
  if (id.empty() || id.size() > 12) return false;
  for (char c : id)
    if (c < '0' || c > '9') return false;
  return true;
}

const RideStore::Ride* RideStore::find(const std::string& id) const {
  for (const Ride& r : rides_)
    if (r.id == id) return &r;
  return nullptr;
}

bool RideStore::begin(const std::string& id, Kind kind, size_t size, const std::string& title) {
  abort();
  error_.clear();
  if (!valid_id(id)) return error_ = "bad ride id", false;
  if (size == 0 || size > kMaxFile) return error_ = "the file is empty or too big", false;
  buf_ = static_cast<uint8_t*>(alloc_(size));
  if (!buf_) return error_ = "no room on the bridge", false;
  open_ = true;
  id_ = id;
  kind_ = kind;
  title_ = title;
  want_ = size;
  got_ = 0;
  return true;
}

bool RideStore::append(const uint8_t* data, size_t n) {
  if (!open_) return false;
  if (got_ + n > want_) {
    abort();
    error_ = "more bytes than the size given";
    return false;
  }
  memcpy(buf_ + got_, data, n);
  got_ += n;
  return true;
}

bool RideStore::finish() {
  if (!open_) return false;
  if (got_ != want_) {
    abort();
    error_ = "the upload stopped short";
    return false;
  }
  open_ = false;
  // The ride, at the front: found, or new (dropping the oldest).
  size_t at = rides_.size();
  for (size_t i = 0; i < rides_.size(); i++)
    if (rides_[i].id == id_) at = i;
  Ride r;
  if (at < rides_.size()) {
    r = rides_[at];
    rides_.erase(rides_.begin() + (long)at);
  } else {
    r.id = id_;
    while (rides_.size() >= kMaxRides) {
      free_ride(rides_.back());
      rides_.pop_back();
    }
  }
  if (!title_.empty()) r.title = title_;
  Blob& b = r.files[kind_];
  if (b.data) release_(b.data);
  b.data = buf_;
  b.size = got_;
  buf_ = nullptr;
  rides_.insert(rides_.begin(), r);
  return true;
}

void RideStore::abort() {
  if (buf_) release_(buf_);
  buf_ = nullptr;
  open_ = false;
  want_ = got_ = 0;
}

}  // namespace bridge
