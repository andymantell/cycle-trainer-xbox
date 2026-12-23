/* Builds every golden frame with trainer_link.h and compares it with
 * protocol/vectors/<name>.hex, then parses each back. The same frames are
 * built in Python by tools/vectors.py.
 *
 *   cc -std=c99 -Wall -Wextra -Werror -o vectors_test protocol/test/vectors_test.c
 *   ./vectors_test protocol/vectors
 */
#include <stdio.h>
#include <stdlib.h>

#include "../trainer_link.h"

static const char* dir;
static int failures;

static void check(const char* name, const uint8_t* got, size_t n) {
  char path[512], want[2 * (TL_HEADER + TL_MAX_PAYLOAD) + 8], hex[2 * (TL_HEADER + TL_MAX_PAYLOAD) + 8];
  size_t i, len;
  FILE* f;
  snprintf(path, sizeof path, "%s/%s.hex", dir, name);
  f = fopen(path, "r");
  if (!f || !fgets(want, sizeof want, f)) {
    printf("FAIL  %s: can't read %s\n", name, path);
    failures++;
    if (f) fclose(f);
    return;
  }
  fclose(f);
  len = strlen(want);
  while (len && (want[len - 1] == '\n' || want[len - 1] == '\r')) want[--len] = 0;
  for (i = 0; i < n; i++) snprintf(hex + 2 * i, 3, "%02x", got[i]);
  hex[2 * n] = 0;
  if (n == 0 || strcmp(hex, want) != 0) {
    printf("FAIL  %s\n  want %s\n  got  %s\n", name, want, hex);
    failures++;
  } else {
    printf("ok    %s\n", name);
  }
}

#define EXPECT(what) \
  do { \
    if (!(what)) { \
      printf("FAIL  %s (line %d)\n", #what, __LINE__); \
      failures++; \
    } \
  } while (0)

/* A frame of `type` and `seq` round the payload in p[0..n). */
static size_t framed(uint8_t* out, uint8_t type, uint8_t seq, const uint8_t* p, size_t n) {
  size_t total = tl_frame(out, TL_HEADER + TL_MAX_PAYLOAD, type, seq, p, n);
  uint8_t t, s;
  const uint8_t* payload;
  size_t len;
  EXPECT(total == TL_HEADER + n);
  EXPECT(tl_next(out, total, &t, &s, &payload, &len) == (int)total);
  EXPECT(t == type && s == seq && len == n);
  EXPECT(tl_next(out, total - 1, &t, &s, &payload, &len) == 0); /* a byte short: wait */
  return total;
}

int main(int argc, char** argv) {
  static uint8_t p[TL_MAX_PAYLOAD], f[TL_HEADER + TL_MAX_PAYLOAD];
  size_t n;
  dir = argc > 1 ? argv[1] : "protocol/vectors";

  { /* hello */
    tl_hello h;
    n = tl_pack_hello(p, sizeof p, "xbox");
    check("hello", f, framed(f, TL_HELLO, 0, p, n));
    EXPECT(tl_parse_hello(p, n, &h) && h.major == TL_MAJOR && h.minor == TL_MINOR && strcmp(h.name, "xbox") == 0);
    EXPECT(!tl_parse_hello(p, n - 1, &h));
  }
  { /* hello_ack */
    tl_hello_ack a;
    n = tl_pack_hello_ack(p, sizeof p, TL_HELLO_OK, 1, 2, 3, "Handlebar");
    check("hello_ack", f, framed(f, TL_HELLO_ACK, 0, p, n));
    EXPECT(tl_parse_hello_ack(p, n, &a) && a.status == 0 && a.fw[0] == 1 && a.fw[2] == 3 &&
           strcmp(a.name, "Handlebar") == 0);
  }
  check("ping", f, framed(f, TL_PING, 9, NULL, 0));
  check("pong", f, framed(f, TL_PONG, 9, NULL, 0));
  { /* bridge_state */
    tl_bridge_state s, back;
    const uint8_t addr[6] = {0xF1, 0x02, 0xA3, 0x04, 0xB5, 0x06};
    memset(&s, 0, sizeof s);
    s.state = TL_READY;
    s.rssi = -61;
    memcpy(s.address, addr, 6);
    strcpy(s.name, "Zwift Hub");
    n = tl_pack_bridge_state(p, sizeof p, &s);
    check("bridge_state_ready", f, framed(f, TL_BRIDGE_STATE, 0, p, n));
    EXPECT(tl_parse_bridge_state(p, n, &back) && back.state == TL_READY && back.rssi == -61 &&
           memcmp(back.address, addr, 6) == 0 && strcmp(back.name, "Zwift Hub") == 0);
    memset(&s, 0, sizeof s);
    n = tl_pack_bridge_state(p, sizeof p, &s);
    check("bridge_state_scanning", f, framed(f, TL_BRIDGE_STATE, 0, p, n));
  }
  { /* gatt_table */
    static const uint8_t zwift_service[16] = {0x00, 0x00, 0x00, 0x01, 0x19, 0xCA, 0x46, 0x51,
                                              0x86, 0xE5, 0xFA, 0x29, 0xDC, 0xDD, 0x09, 0xD1};
    tl_char c[5], back[5];
    size_t count = 0;
    memset(c, 0, sizeof c);
    tl_uuid16(0x1826, c[0].service);
    tl_uuid16(0x2ACC, c[0].uuid);
    c[0].props = TL_PROP_READ;
    tl_uuid16(0x1826, c[1].service);
    tl_uuid16(0x2AD2, c[1].uuid);
    c[1].props = TL_PROP_NOTIFY;
    tl_uuid16(0x1826, c[2].service);
    tl_uuid16(0x2AD9, c[2].uuid);
    c[2].props = TL_PROP_WRITE | TL_PROP_INDICATE;
    tl_uuid16(0x180D, c[3].service);
    tl_uuid16(0x2A37, c[3].uuid);
    c[3].props = TL_PROP_NOTIFY;
    memcpy(c[4].service, zwift_service, 16);
    memcpy(c[4].uuid, zwift_service, 16);
    c[4].uuid[3] = 0x02;
    c[4].props = TL_PROP_NOTIFY;
    n = tl_pack_gatt_table(p, sizeof p, c, 5);
    check("gatt_table", f, framed(f, TL_GATT_TABLE, 0, p, n));
    EXPECT(tl_parse_gatt_table(p, n, back, 5, &count) && count == 5);
    EXPECT(tl_uuid_short(back[2].uuid) == 0x2AD9 && back[2].props == (TL_PROP_WRITE | TL_PROP_INDICATE));
    EXPECT(tl_uuid_short(back[4].service) == 0 && memcmp(back[4].service, zwift_service, 16) == 0);
    EXPECT(!tl_parse_gatt_table(p, n - 1, back, 5, &count));
  }
  n = tl_pack_read(p, sizeof p, 0);
  check("read", f, framed(f, TL_READ, 1, p, n));
  {
    static const uint8_t sim[7] = {0x11, 0x00, 0x00, 0x2C, 0x01, 0x28, 0x21};
    n = tl_pack_write(p, sizeof p, 2, 1, sim, sizeof sim);
    check("write", f, framed(f, TL_WRITE, 2, p, n));
  }
  n = tl_pack_subscribe(p, sizeof p, 1, 1);
  check("subscribe", f, framed(f, TL_SUBSCRIBE, 3, p, n));
  {
    static const uint8_t feature[8] = {0x02, 0x40, 0x00, 0x00, 0x08, 0x20, 0x00, 0x00};
    n = tl_pack_result(p, sizeof p, TL_OK, feature, sizeof feature);
    check("result_read", f, framed(f, TL_RESULT, 1, p, n));
    n = tl_pack_result(p, sizeof p, TL_BAD_HANDLE, NULL, 0);
    check("result_bad_handle", f, framed(f, TL_RESULT, 4, p, n));
  }
  {
    static const uint8_t bike[9] = {0x44, 0x02, 0xC4, 0x09, 0xAA, 0x00, 0xB4, 0x00, 0x8E};
    n = tl_pack_notify(p, sizeof p, 1, bike, sizeof bike);
    check("notify", f, framed(f, TL_NOTIFY, 0, p, n));
  }
  n = tl_pack_input(p, sizeof p, TL_SHIFT_UP, 7);
  check("input", f, framed(f, TL_INPUT, 0, p, n));
  { /* display */
    tl_display d = {TL_SCREEN_RIDING, 7, 12, TL_MODE_HILLS, 210, -35, 3725, 28450}, back;
    n = tl_pack_display(p, sizeof p, &d);
    check("display", f, framed(f, TL_DISPLAY, 0, p, n));
    EXPECT(tl_parse_display(p, n, &back) && back.gear == 7 && back.gear_count == 12 && back.target_watts == 210 &&
           back.grade_tenths == -35 && back.elapsed_s == 3725 && back.distance_m == 28450);
    EXPECT(!tl_parse_display(p, n - 1, &back));
  }
  {
    static const uint8_t reset[1] = {0x01};
    static const uint8_t toolong[TL_MAX_WILL + 1] = {0};
    n = tl_pack_last_will(p, sizeof p, 2, reset, 1);
    check("last_will", f, framed(f, TL_LAST_WILL, 5, p, n));
    EXPECT(tl_pack_last_will(p, sizeof p, 2, toolong, sizeof toolong) == 0);
  }
  { /* menu events and MENU (1.1) */
    tl_input_event e;
    static tl_menu m, back;
    n = tl_pack_input_menu(p, sizeof p, TL_MENU_CHOOSE, 8, 1, 3);
    check("input_menu", f, framed(f, TL_INPUT, 0, p, n));
    EXPECT(tl_parse_input(p, n, &e) && e.event == TL_MENU_CHOOSE && e.counter == 8 && e.value == 1 && e.menu_id == 3);
    EXPECT(tl_parse_input(p, 2, &e) && e.value == 0 && e.menu_id == 0); /* the 1.0 form */
    EXPECT(!tl_parse_input(p, 1, &e));

    memset(&m, 0, sizeof m);
    m.id = 3;
    m.layout = TL_MENU_LIST;
    m.selected = 1;
    m.flags = TL_MENU_HAS_BACK;
    m.count = 2;
    strcpy(m.title, "Choose a workout");
    strcpy(m.items[0].label, "Climb");
    strcpy(m.items[0].detail, "45 min, steady hill");
    strcpy(m.items[1].label, "Rolling");
    strcpy(m.items[1].detail, "45 min, up and down");
    n = tl_pack_menu(p, sizeof p, &m);
    check("menu", f, framed(f, TL_MENU, 0, p, n));
    EXPECT(tl_parse_menu(p, n, &back) && back.id == 3 && back.layout == TL_MENU_LIST && back.selected == 1 &&
           back.flags == TL_MENU_HAS_BACK && back.count == 2 && strcmp(back.title, "Choose a workout") == 0 &&
           back.action[0] == 0 && strcmp(back.items[1].label, "Rolling") == 0 &&
           strcmp(back.items[1].detail, "45 min, up and down") == 0);
    EXPECT(!tl_parse_menu(p, n - 1, &back));

    memset(&m, 0, sizeof m);
    m.id = 4;
    m.layout = TL_MENU_VALUE;
    m.selected = TL_MENU_NO_SELECTION;
    m.flags = TL_MENU_HAS_BACK;
    m.count = 1;
    strcpy(m.title, "How long?");
    strcpy(m.action, "Next");
    strcpy(m.items[0].label, "45");
    strcpy(m.items[0].detail, "minutes");
    n = tl_pack_menu(p, sizeof p, &m);
    check("menu_value", f, framed(f, TL_MENU, 0, p, n));
    EXPECT(tl_parse_menu(p, n, &back) && strcmp(back.action, "Next") == 0 && strcmp(back.items[0].label, "45") == 0);
    m.count = TL_MAX_MENU_ITEMS + 1;
    EXPECT(tl_pack_menu(p, sizeof p, &m) == 0);
  }
  { /* CHOICE (1.3) */
    tl_input_event e;
    tl_choice c, back;
    n = tl_pack_input_menu(p, sizeof p, TL_CHOICE_PICK, 9, TL_SIDE_LEFT, 7);
    check("input_choice", f, framed(f, TL_INPUT, 0, p, n));
    EXPECT(tl_parse_input(p, n, &e) && e.event == TL_CHOICE_PICK && e.value == TL_SIDE_LEFT && e.menu_id == 7);
    memset(&c, 0, sizeof c);
    c.id = 7;
    c.flags = TL_CHOICE_OPEN;
    c.current = TL_SIDE_RIGHT;
    strcpy(c.title, "Oygarden ahead");
    strcpy(c.left, "Up the quarry road");
    strcpy(c.right, "By the river");
    n = tl_pack_choice(p, sizeof p, &c);
    check("choice", f, framed(f, TL_CHOICE, 0, p, n));
    EXPECT(tl_parse_choice(p, n, &back) && back.id == 7 && back.flags == TL_CHOICE_OPEN &&
           back.current == TL_SIDE_RIGHT && strcmp(back.title, c.title) == 0 && strcmp(back.left, c.left) == 0 &&
           strcmp(back.right, c.right) == 0);
    EXPECT(!tl_parse_choice(p, n - 1, &back));
    memset(&c, 0, sizeof c); /* gone */
    n = tl_pack_choice(p, sizeof p, &c);
    EXPECT(n == 6 && tl_parse_choice(p, n, &back) && back.flags == 0);
  }
  { /* FORM (1.2) */
    static tl_form fo, back;
    memset(&fo, 0, sizeof fo);
    fo.kind = TL_FORM_STRAVA_SIGN_IN;
    fo.count = 4;
    strcpy(fo.fields[0], "4b1c0a7e9d2f3a6b8c5e1d0f7a9b2c4e6d8f0a1b");
    strcpy(fo.fields[1], "192.168.0.14.k3x9");
    strcpy(fo.fields[2], "read,activity:write");
    n = tl_pack_form(p, sizeof p, &fo);
    check("form", f, framed(f, TL_FORM, 0, p, n));
    EXPECT(tl_parse_form(p, n, &back) && back.kind == TL_FORM_STRAVA_SIGN_IN && back.count == 4 &&
           strcmp(back.fields[0], fo.fields[0]) == 0 && strcmp(back.fields[2], "read,activity:write") == 0 &&
           back.fields[3][0] == 0);
    EXPECT(!tl_parse_form(p, n - 1, &back));
    fo.count = TL_MAX_FORM_FIELDS + 1;
    EXPECT(tl_pack_form(p, sizeof p, &fo) == 0);
  }
  { /* discovery datagrams: no frame header */
    tl_probe_reply r;
    n = tl_pack_probe(p, sizeof p);
    check("probe", p, n);
    EXPECT(tl_is_probe(p, n));
    n = tl_pack_probe_reply(p, sizeof p, "Handlebar");
    check("probe_reply", p, n);
    EXPECT(tl_parse_probe_reply(p, n, &r) && r.port == TL_TCP_PORT && strcmp(r.name, "Handlebar") == 0);
    EXPECT(!tl_is_probe(p, n));
  }
  { /* limits */
    uint8_t t, s;
    const uint8_t* payload;
    size_t len;
    static const uint8_t oversize[4] = {0x01, 0x08, TL_NOTIFY, 0}; /* length 2049 */
    EXPECT(tl_next(oversize, sizeof oversize, &t, &s, &payload, &len) == -1);
    EXPECT(tl_frame(f, 8, TL_PING, 0, p, 5) == 0); /* doesn't fit */
    EXPECT(tl_put_string(p, 4, "toolong") == 0);
  }

  printf(failures ? "%d failed\n" : "all passed\n", failures);
  return failures ? 1 : 0;
}
