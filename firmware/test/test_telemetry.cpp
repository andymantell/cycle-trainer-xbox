// Parsing the trainer's notifications for the screen.
#include <vector>

#include "check.h"
#include "telemetry.h"

using namespace bridge;
using Bytes = std::vector<uint8_t>;

namespace {

void put16(Bytes& b, int v) {
  b.push_back((uint8_t)(v & 0xFF));
  b.push_back((uint8_t)((v >> 8) & 0xFF));
}

TEST(bike_data_as_fakebridge_sends_it) {
  // Flags 0x0244: speed, cadence, power, heart rate. 30.00 km/h, 90 rpm, 215 W, 141 bpm.
  Bytes b;
  put16(b, 0x0244);
  put16(b, 3000);
  put16(b, 180);
  put16(b, 215);
  b.push_back(141);
  BikeData d;
  CHECK(parse_bike_data(b.data(), b.size(), &d));
  CHECK(d.has_speed && d.has_cadence && d.has_power && d.has_hr);
  CHECK(d.speed_kmh > 29.99f && d.speed_kmh < 30.01f);
  CHECK(d.cadence_rpm > 89.9f && d.cadence_rpm < 90.1f);
  CHECK_EQ(d.power_w, 215);
  CHECK_EQ(d.hr_bpm, 141);
}

TEST(bike_data_with_every_field_before_power) {
  // More data set (no speed), average speed, cadence, average cadence,
  // distance, resistance, power, average power, energy, heart rate.
  Bytes b;
  put16(b, 0x0001 | 0x0002 | 0x0004 | 0x0008 | 0x0010 | 0x0020 | 0x0040 | 0x0080 | 0x0100 | 0x0200);
  put16(b, 2500);           // average speed
  put16(b, 170);            // cadence 85
  put16(b, 160);            // average cadence
  b.insert(b.end(), {1, 2, 3});  // distance
  put16(b, -5);             // resistance
  put16(b, -12);            // power: negative is allowed (sint16)
  put16(b, 200);            // average power
  b.insert(b.end(), {0, 0, 0, 0, 0});  // energy
  b.push_back(99);
  BikeData d;
  CHECK(parse_bike_data(b.data(), b.size(), &d));
  CHECK(!d.has_speed);
  CHECK(d.cadence_rpm > 84.9f && d.cadence_rpm < 85.1f);
  CHECK_EQ(d.power_w, -12);
  CHECK_EQ(d.hr_bpm, 99);
}

TEST(bike_data_shorter_than_its_flags) {
  Bytes b;
  put16(b, 0x0044);
  put16(b, 3000);
  put16(b, 180);
  b.push_back(1);  // half a power field
  BikeData d;
  CHECK(!parse_bike_data(b.data(), b.size(), &d));
  CHECK(!d.has_power && !d.has_cadence);
  CHECK(!parse_bike_data(b.data(), 1, &d));
}

TEST(heart_rate) {
  uint16_t bpm = 0;
  Bytes u8{0x00, 72};
  CHECK(parse_heart_rate(u8.data(), u8.size(), &bpm));
  CHECK_EQ(bpm, 72);
  Bytes u16{0x01, 0x2C, 0x01};  // 300, in the 16-bit form
  CHECK(parse_heart_rate(u16.data(), u16.size(), &bpm));
  CHECK_EQ(bpm, 300);
  CHECK(!parse_heart_rate(u16.data(), 2, &bpm));
}

TEST(cycling_power_with_crank) {
  Bytes b;
  put16(b, 0x0020 | 0x0001);  // crank data, pedal balance
  put16(b, 250);
  b.push_back(50);  // balance
  put16(b, 1000);   // crank revs
  put16(b, 2048);   // 2 s
  PowerData p;
  CHECK(parse_cycling_power(b.data(), b.size(), &p));
  CHECK_EQ(p.power_w, 250);
  CHECK(p.has_crank);
  CHECK_EQ(p.crank_revs, 1000);
  CHECK_EQ(p.crank_time_1024, 2048);
  CHECK(!parse_cycling_power(b.data(), b.size() - 1, &p));
}

Bytes bike(int power, int cadence2, int hr = 0) {
  Bytes b;
  put16(b, hr ? 0x0245 : 0x0045);  // no speed; cadence and power; maybe heart rate
  put16(b, cadence2);
  put16(b, power);
  if (hr) b.push_back((uint8_t)hr);
  return b;
}

TEST(three_second_power_and_staleness) {
  Telemetry t;
  uint32_t now = 10000;
  int w = 0;
  CHECK(!t.power_3s(now, &w));
  for (int i = 0; i < 40; i++, now += 100) {  // 4 s at 10 a second
    Bytes b = bike(i < 10 ? 500 : 200, 180);
    t.feed(kUuidBikeData, b.data(), b.size(), now);
  }
  CHECK(t.power_3s(now - 100, &w));
  CHECK_EQ(w, 200);  // the 500s are more than 3 s old
  CHECK(t.power(now - 100, &w));
  CHECK_EQ(w, 200);
  int rpm = 0;
  CHECK(t.cadence(now, &rpm));
  CHECK_EQ(rpm, 90);
  now += Telemetry::kStaleMs + 100;
  CHECK(!t.power_3s(now, &w));
  CHECK(!t.cadence(now, &rpm));
}

TEST(three_second_power_mixes) {
  Telemetry t;
  uint32_t now = 5000;
  int w = 0;
  for (int i = 0; i < 30; i++, now += 100) {
    Bytes b = bike(i % 2 ? 300 : 100, 0);
    t.feed(kUuidBikeData, b.data(), b.size(), now);
  }
  CHECK(t.power_3s(now - 100, &w));
  CHECK_EQ(w, 200);
}

TEST(heart_rate_strap_wins) {
  Telemetry t;
  int bpm = 0;
  Bytes b = bike(100, 0, 120);
  t.feed(kUuidBikeData, b.data(), b.size(), 1000);
  CHECK(t.heart_rate(1000, &bpm));
  CHECK_EQ(bpm, 120);
  Bytes hr{0x00, 130};
  t.feed(kUuidHeartRate, hr.data(), hr.size(), 1100);
  t.feed(kUuidBikeData, b.data(), b.size(), 1200);
  CHECK(t.heart_rate(1200, &bpm));
  CHECK_EQ(bpm, 130);
  Bytes zero{0x00, 0};  // no contact: ignored
  t.feed(kUuidHeartRate, zero.data(), zero.size(), 1300);
  CHECK(t.heart_rate(1300, &bpm));
  CHECK_EQ(bpm, 130);
}

Bytes cp(int power, int revs, int time1024) {
  Bytes b;
  put16(b, 0x0020);
  put16(b, power);
  put16(b, revs);
  put16(b, time1024);
  return b;
}

TEST(cycling_power_fills_in) {
  Telemetry t;
  int w = 0, rpm = 0;
  Bytes a = cp(180, 65530, 64000), b = cp(190, 65532, 64000 + 1365);  // 2 revs in 1.333 s, across the wrap
  t.feed(kUuidCyclingPower, a.data(), a.size(), 1000);
  t.feed(kUuidCyclingPower, b.data(), b.size(), 2000);
  CHECK(t.power(2000, &w));
  CHECK_EQ(w, 190);
  CHECK(t.cadence(2000, &rpm));
  CHECK_EQ(rpm, 90);
  // No new pedal stroke for a while: stopped.
  t.feed(kUuidCyclingPower, b.data(), b.size(), 3000);
  CHECK(t.cadence(3000, &rpm));
  CHECK_EQ(rpm, 90);
  t.feed(kUuidCyclingPower, b.data(), b.size(), 5000);
  CHECK(t.cadence(5000, &rpm));
  CHECK_EQ(rpm, 0);

  // Bike data's power and cadence win once they are there.
  Bytes bd = bike(250, 160);
  t.feed(kUuidBikeData, bd.data(), bd.size(), 5100);
  t.feed(kUuidCyclingPower, a.data(), a.size(), 5200);
  CHECK(t.power(5200, &w));
  CHECK_EQ(w, 250);
  CHECK(t.cadence(5200, &rpm));
  CHECK_EQ(rpm, 80);
}

TEST(clear_forgets_everything) {
  Telemetry t;
  Bytes b = bike(100, 100, 100);
  t.feed(kUuidBikeData, b.data(), b.size(), 1000);
  t.clear();
  int v;
  CHECK(!t.power(1000, &v));
  CHECK(!t.heart_rate(1000, &v));
  CHECK(!t.cadence(1000, &v));
}

}  // namespace

int main() {
  RUN(bike_data_as_fakebridge_sends_it);
  RUN(bike_data_with_every_field_before_power);
  RUN(bike_data_shorter_than_its_flags);
  RUN(heart_rate);
  RUN(cycling_power_with_crank);
  RUN(three_second_power_and_staleness);
  RUN(three_second_power_mixes);
  RUN(heart_rate_strap_wins);
  RUN(cycling_power_fills_in);
  RUN(clear_forgets_everything);
  return report();
}
