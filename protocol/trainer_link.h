/* Trainer Link v1.3: the protocol between the game and the handlebar
 * bridge. See SPEC.md. Header-only, C99 and C++17, no allocation, no
 * dependencies beyond the C library. The firmware and the game both
 * include this file; protocol/vectors checks it against the Python one.
 *
 * Every tl_pack_* writes a payload into `out` (of `cap` bytes) and returns
 * its length, or 0 if it doesn't fit. Every tl_parse_* returns 1 if the
 * payload was long enough and well formed, else 0. */
#ifndef TRAINER_LINK_H
#define TRAINER_LINK_H

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef __cplusplus
extern "C" {
#endif

#define TL_MAJOR 1
#define TL_MINOR 3
#define TL_TCP_PORT 36900
#define TL_UDP_PORT 36901
#define TL_HEADER 4
#define TL_MAX_PAYLOAD 2048
#define TL_MAX_STRING 32
#define TL_MAX_CHARS 62
#define TL_MAX_WILL 20
#define TL_MAX_MENU_ITEMS 16
#define TL_MAX_FORM_FIELDS 4
#define TL_MAX_FIELD 255
#define TL_ENTRY_SIZE 33
#define TL_PING_AFTER_MS 1000
#define TL_DEAD_AFTER_MS 4000

enum tl_type {
  TL_HELLO = 0x01,
  TL_HELLO_ACK = 0x02,
  TL_PING = 0x03,
  TL_PONG = 0x04,
  TL_BRIDGE_STATE = 0x10,
  TL_GATT_TABLE = 0x11,
  TL_READ = 0x20,
  TL_WRITE = 0x21,
  TL_SUBSCRIBE = 0x22,
  TL_RESULT = 0x2F,
  TL_NOTIFY = 0x30,
  TL_INPUT = 0x40,
  TL_DISPLAY = 0x41,
  TL_LAST_WILL = 0x42,
  TL_MENU = 0x43, /* since 1.1 */
  TL_FORM = 0x44, /* since 1.2 */
  TL_CHOICE = 0x45 /* since 1.3 */
};

enum tl_state { TL_SCANNING = 0, TL_CONNECTING = 1, TL_DISCOVERING = 2, TL_READY = 3, TL_RELEASED = 4 };

enum tl_status {
  TL_OK = 0,
  TL_NOT_READY = 1,
  TL_BAD_HANDLE = 2,
  TL_BLE_ERROR = 3,
  TL_TIMEOUT = 4,
  TL_NOT_SUPPORTED = 5,
  TL_MALFORMED = 6
};

enum tl_prop {
  TL_PROP_READ = 0x01,
  TL_PROP_WRITE_NR = 0x02,
  TL_PROP_WRITE = 0x04,
  TL_PROP_NOTIFY = 0x08,
  TL_PROP_INDICATE = 0x10
};

enum tl_input {
  TL_SHIFT_UP = 1,
  TL_SHIFT_DOWN = 2,
  TL_PAUSE = 3,
  /* since 1.1: answers to a MENU; they carry a value and the menu's id */
  TL_MENU_BACK = 4,
  TL_MENU_CHOOSE = 5, /* value: item index */
  TL_MENU_ACTION = 6,
  TL_MENU_LESS = 7,
  TL_MENU_MORE = 8,
  TL_MENU_FOCUS = 9, /* value: item index */
  /* since 1.3: the answer to a CHOICE, with the choice's id where the menu's goes */
  TL_CHOICE_PICK = 10 /* value: tl_side */
};
enum tl_side { TL_SIDE_NONE = 0, TL_SIDE_LEFT = 1, TL_SIDE_RIGHT = 2 };
enum tl_choice_flag { TL_CHOICE_OPEN = 0x01 };
enum tl_menu_layout {
  TL_MENU_NONE = 0,
  TL_MENU_LIST = 1,
  TL_MENU_CARDS = 2,
  TL_MENU_VALUE = 3,
  TL_MENU_SUMMARY = 4,
  TL_MENU_GRID = 5
};
enum tl_menu_flag { TL_MENU_HAS_BACK = 0x01 };
#define TL_MENU_NO_SELECTION 0xFF
/* FORM (1.2): what the rider sent from a page the bridge serves */
enum tl_form_kind {
  TL_FORM_STRAVA_APP = 1,    /* fields: client id, client secret */
  TL_FORM_STRAVA_SIGN_IN = 2 /* fields: code, state, scope, error */
};
enum tl_screen { TL_SCREEN_MENU = 0, TL_SCREEN_RIDING = 1, TL_SCREEN_PAUSED = 2, TL_SCREEN_FINISHED = 3 };
enum tl_mode { TL_MODE_HILLS = 0, TL_MODE_ERG = 1, TL_MODE_RESISTANCE = 2 };
enum tl_hello_status { TL_HELLO_OK = 0, TL_HELLO_BAD_MAJOR = 1 };

/* ---- little-endian helpers ---- */

static inline void tl_put16(uint8_t* p, uint16_t v) {
  p[0] = (uint8_t)(v & 0xFF);
  p[1] = (uint8_t)(v >> 8);
}
static inline void tl_put32(uint8_t* p, uint32_t v) {
  tl_put16(p, (uint16_t)(v & 0xFFFF));
  tl_put16(p + 2, (uint16_t)(v >> 16));
}
static inline uint16_t tl_get16(const uint8_t* p) { return (uint16_t)(p[0] | (p[1] << 8)); }
static inline uint32_t tl_get32(const uint8_t* p) { return (uint32_t)tl_get16(p) | ((uint32_t)tl_get16(p + 2) << 16); }

/* A string: u8 length then bytes. Writes at out; returns bytes written, 0
 * if it doesn't fit. Longer than TL_MAX_STRING is cut. */
static inline size_t tl_put_string(uint8_t* out, size_t cap, const char* s) {
  size_t n = s ? strlen(s) : 0;
  if (n > TL_MAX_STRING) n = TL_MAX_STRING;
  if (cap < 1 + n) return 0;
  out[0] = (uint8_t)n;
  if (n) memcpy(out + 1, s, n);
  return 1 + n;
}
/* Reads the string at p[at] into dst (TL_MAX_STRING + 1 bytes), with a
 * terminator. 0 if it runs past the payload. */
static inline int tl_get_string(const uint8_t* p, size_t len, size_t at, char* dst) {
  size_t n;
  if (at >= len) return 0;
  n = p[at];
  if (n > TL_MAX_STRING || at + 1 + n > len) return 0;
  if (n) memcpy(dst, p + at + 1, n);
  dst[n] = 0;
  return 1;
}

/* ---- framing ---- */

/* Writes a whole frame (header and payload) into out. Returns its size, 0
 * if it doesn't fit or the payload is over the limit. payload may be NULL
 * when len is 0. */
static inline size_t tl_frame(uint8_t* out, size_t cap, uint8_t type, uint8_t seq, const uint8_t* payload, size_t len) {
  if (len > TL_MAX_PAYLOAD || cap < TL_HEADER + len) return 0;
  tl_put16(out, (uint16_t)len);
  out[2] = type;
  out[3] = seq;
  if (len) memcpy(out + TL_HEADER, payload, len);
  return TL_HEADER + len;
}

/* Looks for one whole frame at the start of buf. Returns the bytes it
 * takes (header and payload) and fills type, seq, payload and len; 0 if
 * more bytes are needed; -1 if the length is over the limit (close the
 * connection). */
static inline int tl_next(const uint8_t* buf, size_t have, uint8_t* type, uint8_t* seq, const uint8_t** payload,
                          size_t* len) {
  size_t n;
  if (have < TL_HEADER) return 0;
  n = tl_get16(buf);
  if (n > TL_MAX_PAYLOAD) return -1;
  if (have < TL_HEADER + n) return 0;
  *type = buf[2];
  *seq = buf[3];
  *payload = buf + TL_HEADER;
  *len = n;
  return (int)(TL_HEADER + n);
}

/* ---- HELLO, HELLO_ACK ---- */

typedef struct {
  uint8_t major, minor;
  char name[TL_MAX_STRING + 1];
} tl_hello;

static inline size_t tl_pack_hello(uint8_t* out, size_t cap, const char* name) {
  size_t n;
  if (cap < 3) return 0;
  out[0] = TL_MAJOR;
  out[1] = TL_MINOR;
  n = tl_put_string(out + 2, cap - 2, name);
  return n ? 2 + n : 0;
}
static inline int tl_parse_hello(const uint8_t* p, size_t len, tl_hello* h) {
  if (len < 3) return 0;
  h->major = p[0];
  h->minor = p[1];
  return tl_get_string(p, len, 2, h->name);
}

typedef struct {
  uint8_t major, minor, status;
  uint8_t fw[3];
  char name[TL_MAX_STRING + 1];
} tl_hello_ack;

static inline size_t tl_pack_hello_ack(uint8_t* out, size_t cap, uint8_t status, uint8_t fw_major, uint8_t fw_minor,
                                       uint8_t fw_patch, const char* name) {
  size_t n;
  if (cap < 7) return 0;
  out[0] = TL_MAJOR;
  out[1] = TL_MINOR;
  out[2] = status;
  out[3] = fw_major;
  out[4] = fw_minor;
  out[5] = fw_patch;
  n = tl_put_string(out + 6, cap - 6, name);
  return n ? 6 + n : 0;
}
static inline int tl_parse_hello_ack(const uint8_t* p, size_t len, tl_hello_ack* a) {
  if (len < 7) return 0;
  a->major = p[0];
  a->minor = p[1];
  a->status = p[2];
  memcpy(a->fw, p + 3, 3);
  return tl_get_string(p, len, 6, a->name);
}

/* ---- BRIDGE_STATE ---- */

typedef struct {
  uint8_t state;      /* tl_state */
  int8_t rssi;        /* dBm, 0 unknown */
  uint8_t address[6]; /* as written; zeros if none */
  char name[TL_MAX_STRING + 1];
} tl_bridge_state;

static inline size_t tl_pack_bridge_state(uint8_t* out, size_t cap, const tl_bridge_state* s) {
  size_t n;
  if (cap < 9) return 0;
  out[0] = s->state;
  out[1] = (uint8_t)s->rssi;
  memcpy(out + 2, s->address, 6);
  n = tl_put_string(out + 8, cap - 8, s->name);
  return n ? 8 + n : 0;
}
static inline int tl_parse_bridge_state(const uint8_t* p, size_t len, tl_bridge_state* s) {
  if (len < 9) return 0;
  s->state = p[0];
  s->rssi = (int8_t)p[1];
  memcpy(s->address, p + 2, 6);
  return tl_get_string(p, len, 8, s->name);
}

/* ---- GATT_TABLE ---- */

typedef struct {
  uint8_t service[16]; /* in text order */
  uint8_t uuid[16];
  uint8_t props; /* tl_prop bits */
} tl_char;

/* The 128-bit form of a 16-bit Bluetooth UUID, in text order. */
static inline void tl_uuid16(uint16_t short_uuid, uint8_t out[16]) {
  static const uint8_t base[16] = {0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00,
                                   0x80, 0x00, 0x00, 0x80, 0x5F, 0x9B, 0x34, 0xFB};
  memcpy(out, base, 16);
  out[2] = (uint8_t)(short_uuid >> 8);
  out[3] = (uint8_t)(short_uuid & 0xFF);
}
/* The 16-bit form if u is a Bluetooth base UUID, else 0. */
static inline uint16_t tl_uuid_short(const uint8_t u[16]) {
  uint8_t base[16];
  tl_uuid16((uint16_t)((u[2] << 8) | u[3]), base);
  return memcmp(base, u, 16) == 0 ? (uint16_t)((u[2] << 8) | u[3]) : 0;
}

static inline size_t tl_pack_gatt_table(uint8_t* out, size_t cap, const tl_char* chars, size_t count) {
  size_t i;
  if (count > TL_MAX_CHARS || cap < 1 + TL_ENTRY_SIZE * count) return 0;
  out[0] = (uint8_t)count;
  for (i = 0; i < count; i++) {
    uint8_t* e = out + 1 + TL_ENTRY_SIZE * i;
    memcpy(e, chars[i].service, 16);
    memcpy(e + 16, chars[i].uuid, 16);
    e[32] = chars[i].props;
  }
  return 1 + TL_ENTRY_SIZE * count;
}
/* Fills up to max entries; *count is how many the table has. */
static inline int tl_parse_gatt_table(const uint8_t* p, size_t len, tl_char* chars, size_t max, size_t* count) {
  size_t i, n;
  if (len < 1) return 0;
  n = p[0];
  if (n > TL_MAX_CHARS || len < 1 + TL_ENTRY_SIZE * n) return 0;
  *count = n;
  for (i = 0; i < n && i < max; i++) {
    const uint8_t* e = p + 1 + TL_ENTRY_SIZE * i;
    memcpy(chars[i].service, e, 16);
    memcpy(chars[i].uuid, e + 16, 16);
    chars[i].props = e[32];
  }
  return 1;
}

/* ---- READ, WRITE, SUBSCRIBE, RESULT, NOTIFY, LAST_WILL ---- */

static inline size_t tl_pack_read(uint8_t* out, size_t cap, uint8_t handle) {
  if (cap < 1) return 0;
  out[0] = handle;
  return 1;
}
static inline size_t tl_pack_write(uint8_t* out, size_t cap, uint8_t handle, int with_response, const uint8_t* value,
                                   size_t n) {
  if (cap < 2 + n) return 0;
  out[0] = handle;
  out[1] = with_response ? 1 : 0;
  if (n) memcpy(out + 2, value, n);
  return 2 + n;
}
static inline size_t tl_pack_subscribe(uint8_t* out, size_t cap, uint8_t handle, int on) {
  if (cap < 2) return 0;
  out[0] = handle;
  out[1] = on ? 1 : 0;
  return 2;
}
/* RESULT, NOTIFY and LAST_WILL share a shape: one byte, then a value. */
static inline size_t tl_pack_byte_value(uint8_t* out, size_t cap, uint8_t first, const uint8_t* value, size_t n) {
  if (cap < 1 + n) return 0;
  out[0] = first;
  if (n) memcpy(out + 1, value, n);
  return 1 + n;
}
#define tl_pack_result(out, cap, status, value, n) tl_pack_byte_value(out, cap, status, value, n)
#define tl_pack_notify(out, cap, handle, value, n) tl_pack_byte_value(out, cap, handle, value, n)
static inline size_t tl_pack_last_will(uint8_t* out, size_t cap, uint8_t handle, const uint8_t* value, size_t n) {
  return n > TL_MAX_WILL ? 0 : tl_pack_byte_value(out, cap, handle, value, n);
}

/* ---- INPUT ---- */

static inline size_t tl_pack_input(uint8_t* out, size_t cap, uint8_t event, uint8_t counter) {
  if (cap < 2) return 0;
  out[0] = event;
  out[1] = counter;
  return 2;
}

typedef struct {
  uint8_t event;   /* tl_input */
  uint8_t counter;
  uint8_t value;   /* menu events: an item index; a pick: tl_side; else 0 */
  uint8_t menu_id; /* the MENU or CHOICE being answered; else 0 */
} tl_input_event;

/* A menu event (1.1) or a pick (1.3): four bytes. A 1.0 game reads the first two and
 * ignores an event it doesn't know. */
static inline size_t tl_pack_input_menu(uint8_t* out, size_t cap, uint8_t event, uint8_t counter, uint8_t value,
                                        uint8_t menu_id) {
  if (cap < 4) return 0;
  out[0] = event;
  out[1] = counter;
  out[2] = value;
  out[3] = menu_id;
  return 4;
}
/* Either form. value and menu_id are 0 when the payload stops short of them. */
static inline int tl_parse_input(const uint8_t* p, size_t len, tl_input_event* e) {
  if (len < 2) return 0;
  e->event = p[0];
  e->counter = p[1];
  e->value = len > 2 ? p[2] : 0;
  e->menu_id = len > 3 ? p[3] : 0;
  return 1;
}

/* ---- MENU (1.1) ---- */

typedef struct {
  char label[TL_MAX_STRING + 1];
  char detail[TL_MAX_STRING + 1];
} tl_menu_item;

typedef struct {
  uint8_t id;       /* changes with every different menu; echoed in INPUT */
  uint8_t layout;   /* tl_menu_layout */
  uint8_t selected; /* item index, or TL_MENU_NO_SELECTION */
  uint8_t flags;    /* tl_menu_flag bits */
  uint8_t count;    /* 0 to TL_MAX_MENU_ITEMS */
  char title[TL_MAX_STRING + 1];
  char action[TL_MAX_STRING + 1]; /* the button's label; empty for no button */
  tl_menu_item items[TL_MAX_MENU_ITEMS];
} tl_menu;

static inline size_t tl_pack_menu(uint8_t* out, size_t cap, const tl_menu* m) {
  size_t at = 5, n, i;
  if (m->count > TL_MAX_MENU_ITEMS || cap < 5) return 0;
  out[0] = m->id;
  out[1] = m->layout;
  out[2] = m->selected;
  out[3] = m->flags;
  out[4] = m->count;
  if (!(n = tl_put_string(out + at, cap - at, m->title))) return 0;
  at += n;
  if (!(n = tl_put_string(out + at, cap - at, m->action))) return 0;
  at += n;
  for (i = 0; i < m->count; i++) {
    if (!(n = tl_put_string(out + at, cap - at, m->items[i].label))) return 0;
    at += n;
    if (!(n = tl_put_string(out + at, cap - at, m->items[i].detail))) return 0;
    at += n;
  }
  return at;
}
static inline int tl_parse_menu(const uint8_t* p, size_t len, tl_menu* m) {
  size_t at = 5, i;
  if (len < 7 || p[4] > TL_MAX_MENU_ITEMS) return 0;
  m->id = p[0];
  m->layout = p[1];
  m->selected = p[2];
  m->flags = p[3];
  m->count = p[4];
  if (!tl_get_string(p, len, at, m->title)) return 0;
  at += 1 + p[at];
  if (!tl_get_string(p, len, at, m->action)) return 0;
  at += 1 + p[at];
  for (i = 0; i < m->count; i++) {
    if (!tl_get_string(p, len, at, m->items[i].label)) return 0;
    at += 1 + p[at];
    if (!tl_get_string(p, len, at, m->items[i].detail)) return 0;
    at += 1 + p[at];
  }
  return 1;
}

/* ---- FORM (1.2) ---- */

typedef struct {
  uint8_t kind;  /* tl_form_kind */
  uint8_t count; /* 0 to TL_MAX_FORM_FIELDS */
  char fields[TL_MAX_FORM_FIELDS][TL_MAX_FIELD + 1];
} tl_form;

/* A field is a u8 length then that many bytes, up to 255 (not cut to
 * TL_MAX_STRING: a Strava secret or code is 40 characters). One too long
 * doesn't fit: 0. */
static inline size_t tl_pack_form(uint8_t* out, size_t cap, const tl_form* f) {
  size_t at = 2, i, n;
  if (f->count > TL_MAX_FORM_FIELDS || cap < 2) return 0;
  out[0] = f->kind;
  out[1] = f->count;
  for (i = 0; i < f->count; i++) {
    n = strlen(f->fields[i]);
    if (n > TL_MAX_FIELD || cap < at + 1 + n) return 0;
    out[at] = (uint8_t)n;
    memcpy(out + at + 1, f->fields[i], n);
    at += 1 + n;
  }
  return at;
}
static inline int tl_parse_form(const uint8_t* p, size_t len, tl_form* f) {
  size_t at = 2, i, n;
  if (len < 2 || p[1] > TL_MAX_FORM_FIELDS) return 0;
  f->kind = p[0];
  f->count = p[1];
  for (i = 0; i < TL_MAX_FORM_FIELDS; i++) f->fields[i][0] = 0;
  for (i = 0; i < f->count; i++) {
    if (at >= len) return 0;
    n = p[at];
    if (at + 1 + n > len) return 0;
    memcpy(f->fields[i], p + at + 1, n);
    f->fields[i][n] = 0;
    at += 1 + n;
  }
  return 1;
}

/* ---- CHOICE (1.3) ---- */

typedef struct {
  uint8_t id;      /* changes with every different choice; echoed in INPUT */
  uint8_t flags;   /* tl_choice_flag bits; not open: the choice has gone */
  uint8_t current; /* tl_side: the way the rider goes as things stand */
  char title[TL_MAX_STRING + 1];
  char left[TL_MAX_STRING + 1];
  char right[TL_MAX_STRING + 1];
} tl_choice;

static inline size_t tl_pack_choice(uint8_t* out, size_t cap, const tl_choice* c) {
  const char* s[3];
  size_t at = 3, n, i;
  s[0] = c->title;
  s[1] = c->left;
  s[2] = c->right;
  if (cap < 3) return 0;
  out[0] = c->id;
  out[1] = c->flags;
  out[2] = c->current;
  for (i = 0; i < 3; i++) {
    if (!(n = tl_put_string(out + at, cap - at, s[i]))) return 0;
    at += n;
  }
  return at;
}
static inline int tl_parse_choice(const uint8_t* p, size_t len, tl_choice* c) {
  size_t at = 3;
  if (len < 6) return 0;
  c->id = p[0];
  c->flags = p[1];
  c->current = p[2];
  if (!tl_get_string(p, len, at, c->title)) return 0;
  at += 1 + p[at];
  if (!tl_get_string(p, len, at, c->left)) return 0;
  at += 1 + p[at];
  return tl_get_string(p, len, at, c->right);
}

/* ---- DISPLAY ---- */

typedef struct {
  uint8_t screen;       /* tl_screen */
  uint8_t gear;         /* 1..gear_count; 0 gears off */
  uint8_t gear_count;   /* 0 gears off */
  uint8_t mode;         /* tl_mode */
  uint16_t target_watts; /* 0 none */
  int16_t grade_tenths; /* tenths of a percent */
  uint32_t elapsed_s;
  uint32_t distance_m;
} tl_display;

#define TL_DISPLAY_SIZE 16

static inline size_t tl_pack_display(uint8_t* out, size_t cap, const tl_display* d) {
  if (cap < TL_DISPLAY_SIZE) return 0;
  out[0] = d->screen;
  out[1] = d->gear;
  out[2] = d->gear_count;
  out[3] = d->mode;
  tl_put16(out + 4, d->target_watts);
  tl_put16(out + 6, (uint16_t)d->grade_tenths);
  tl_put32(out + 8, d->elapsed_s);
  tl_put32(out + 12, d->distance_m);
  return TL_DISPLAY_SIZE;
}
static inline int tl_parse_display(const uint8_t* p, size_t len, tl_display* d) {
  if (len < TL_DISPLAY_SIZE) return 0;
  d->screen = p[0];
  d->gear = p[1];
  d->gear_count = p[2];
  d->mode = p[3];
  d->target_watts = tl_get16(p + 4);
  d->grade_tenths = (int16_t)tl_get16(p + 6);
  d->elapsed_s = tl_get32(p + 8);
  d->distance_m = tl_get32(p + 12);
  return 1;
}

/* ---- discovery datagrams ---- */

#define TL_PROBE_SIZE 6

static inline size_t tl_pack_probe(uint8_t* out, size_t cap) {
  if (cap < TL_PROBE_SIZE) return 0;
  memcpy(out, "TLNK?", 5);
  out[5] = TL_MAJOR;
  return TL_PROBE_SIZE;
}
static inline int tl_is_probe(const uint8_t* p, size_t len) { return len >= TL_PROBE_SIZE && memcmp(p, "TLNK?", 5) == 0; }

typedef struct {
  uint8_t major, minor;
  uint16_t port;
  char name[TL_MAX_STRING + 1];
} tl_probe_reply;

static inline size_t tl_pack_probe_reply(uint8_t* out, size_t cap, const char* name) {
  size_t n;
  if (cap < 10) return 0;
  memcpy(out, "TLNK!", 5);
  out[5] = TL_MAJOR;
  out[6] = TL_MINOR;
  tl_put16(out + 7, TL_TCP_PORT);
  n = tl_put_string(out + 9, cap - 9, name);
  return n ? 9 + n : 0;
}
static inline int tl_parse_probe_reply(const uint8_t* p, size_t len, tl_probe_reply* r) {
  if (len < 10 || memcmp(p, "TLNK!", 5) != 0) return 0;
  r->major = p[5];
  r->minor = p[6];
  r->port = tl_get16(p + 7);
  return tl_get_string(p, len, 9, r->name);
}

#ifdef __cplusplus
}
#endif
#endif /* TRAINER_LINK_H */
