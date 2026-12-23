# Trainer Link v1.3

Trainer Link is the only interface between the Xbox game and the handlebar
ESP32 (the "bridge"). The bridge holds the smart trainer's one Bluetooth LE
connection and relays its GATT characteristics raw over TCP. It also reports
touch input and shows what the game tells it to.

The constants and the pack and unpack functions are in `trainer_link.h`
(C99, also valid C++17), which the firmware and the game both include.
`vectors/` has one golden frame per message. `tools/trainerlink.py` is the
same protocol in Python, used by the simulators.

A change to anything in this folder needs both workstreams to agree and
bumps the minor version.

## Transport

- TCP. The bridge listens on port **36900**. The game connects out to it
  (an Xbox UWP app cannot be reached from the LAN, and cannot bind ports
  57344 to 65535).
- One client at a time. When a new client connects, the bridge drops the
  old one.
- All multi-byte integers are little-endian.
- UUIDs are 16 bytes in the order they are written as text:
  `00002ad2-0000-1000-8000-00805f9b34fb` starts `00 00 2a d2`. A 16-bit
  UUID is sent as its full Bluetooth base UUID.
- Strings are UTF-8, a `u8` length followed by that many bytes, no
  terminator, at most 32 bytes.

## Discovery

The game finds the bridge in this order:

1. The address it saved last time.
2. A UDP broadcast probe to port **36901**.
3. An address typed in by the rider (the bridge shows its address on its
   screen).

The bridge also advertises mDNS service `_trainerlink._tcp` on port 36900,
for tools on a PC.

Probe datagram (game to broadcast address, port 36901):

| Offset | Size | Field |
| --- | --- | --- |
| 0 | 5 | ASCII `TLNK?` |
| 5 | 1 | protocol major the game speaks |

Reply datagram (bridge to the probe's source address and port):

| Offset | Size | Field |
| --- | --- | --- |
| 0 | 5 | ASCII `TLNK!` |
| 5 | 1 | protocol major |
| 6 | 1 | protocol minor |
| 7 | 2 | TCP port (36900) |
| 9 | 1+n | device name (string) |

The bridge's address is the reply's source address. The bridge answers
every probe, whatever major it carries.

## Framing

Every message is a 4-byte header and a payload:

| Offset | Size | Field | Meaning |
| --- | --- | --- | --- |
| 0 | 2 | `length` | Payload size in bytes, 0 to 2048 |
| 2 | 1 | `type` | Message type |
| 3 | 1 | `seq` | 1 to 255 on a request, echoed by its reply. 0 on unsolicited messages. |

- A receiver skips a message whose `type` it does not know.
- A receiver ignores bytes after the fields it knows in a payload. Later
  minor versions may append fields.
- A `length` above 2048 is a protocol error: close the connection.

## Messages

| Type | Name | Direction | Reply |
| --- | --- | --- | --- |
| 0x01 | HELLO | game to bridge | HELLO_ACK |
| 0x02 | HELLO_ACK | bridge to game | |
| 0x03 | PING | either | PONG |
| 0x04 | PONG | either | |
| 0x10 | BRIDGE_STATE | bridge to game | |
| 0x11 | GATT_TABLE | bridge to game | |
| 0x20 | READ | game to bridge | RESULT |
| 0x21 | WRITE | game to bridge | RESULT |
| 0x22 | SUBSCRIBE | game to bridge | RESULT |
| 0x2F | RESULT | bridge to game | |
| 0x30 | NOTIFY | bridge to game | |
| 0x40 | INPUT | bridge to game | |
| 0x41 | DISPLAY | game to bridge | |
| 0x42 | LAST_WILL | game to bridge | RESULT |
| 0x43 | MENU | game to bridge | |
| 0x44 | FORM | bridge to game | |
| 0x45 | CHOICE | game to bridge | |

### 0x01 HELLO

The first message on a connection. The bridge ignores everything else
until it has had one.

| Offset | Size | Field |
| --- | --- | --- |
| 0 | 1 | protocol major (1) |
| 1 | 1 | protocol minor (0) |
| 2 | 1+n | client name (string), for the bridge's log |

### 0x02 HELLO_ACK

| Offset | Size | Field |
| --- | --- | --- |
| 0 | 1 | protocol major |
| 1 | 1 | protocol minor |
| 2 | 1 | status: 0 ok, 1 major version not supported |
| 3 | 3 | firmware version: major, minor, patch |
| 6 | 1+n | device name (string) |

With status 1 the bridge closes the connection after sending. With status 0
it follows with BRIDGE_STATE, and with GATT_TABLE if the state is ready.

### 0x03 PING, 0x04 PONG

No payload. Either side sends PING when it has sent nothing for 1 second.
PONG echoes the PING's `seq`. A side that has received nothing for 4
seconds closes the connection.

### 0x10 BRIDGE_STATE

Sent after HELLO_ACK and whenever any field's meaning changes (not on every
signal reading).

| Offset | Size | Field |
| --- | --- | --- |
| 0 | 1 | state |
| 1 | 1 | signal strength, dBm as `i8`; 0 if unknown |
| 2 | 6 | trainer address, as written (`AA:BB:..` starts `AA`); zeros if none |
| 8 | 1+n | trainer name (string); empty if none |

| State | Name | Meaning |
| --- | --- | --- |
| 0 | scanning | Looking for the trainer |
| 1 | connecting | Found it, connecting |
| 2 | discovering | Connected, listing its characteristics |
| 3 | ready | GATT_TABLE follows; READ, WRITE and SUBSCRIBE work |
| 4 | released | The rider released the trainer on the bridge; it is not scanning |

Any state other than ready means the trainer is gone: every handle and
subscription is void.

### 0x11 GATT_TABLE

Sent each time the state becomes ready, straight after that BRIDGE_STATE.

| Offset | Size | Field |
| --- | --- | --- |
| 0 | 1 | count, 0 to 62 |
| 1 | 33 × count | entries |

Each entry:

| Offset | Size | Field |
| --- | --- | --- |
| 0 | 16 | service UUID |
| 16 | 16 | characteristic UUID |
| 32 | 1 | properties |

A characteristic's **handle** is its index in this list, from 0. Handles
are only good until the next BRIDGE_STATE.

Properties bits: `0x01` read, `0x02` write without response, `0x04` write,
`0x08` notify, `0x10` indicate.

### 0x20 READ

| Offset | Size | Field |
| --- | --- | --- |
| 0 | 1 | handle |

### 0x21 WRITE

| Offset | Size | Field |
| --- | --- | --- |
| 0 | 1 | handle |
| 1 | 1 | flags: bit 0 set for a write with response |
| 2 | n | value |

With a response, RESULT comes when the trainer has acknowledged. Without,
it comes when the write has been handed to the Bluetooth stack.

### 0x22 SUBSCRIBE

| Offset | Size | Field |
| --- | --- | --- |
| 0 | 1 | handle |
| 1 | 1 | 1 on, 0 off |

Turns on notifications if the characteristic has them, otherwise
indications. The bridge may already be subscribed for its own screen; the
game still has to SUBSCRIBE to be sent NOTIFY for that handle.

### 0x2F RESULT

The reply to READ, WRITE, SUBSCRIBE and LAST_WILL, with the request's `seq`.

| Offset | Size | Field |
| --- | --- | --- |
| 0 | 1 | status |
| 1 | n | value (READ only) |

| Status | Meaning |
| --- | --- |
| 0 | ok |
| 1 | not ready (no trainer) |
| 2 | bad handle |
| 3 | Bluetooth error |
| 4 | timeout |
| 5 | not supported by this characteristic |
| 6 | malformed request |

The bridge runs one Bluetooth operation at a time, in the order requests
arrive, and may queue up to 8. Past that it answers status 4.

### 0x30 NOTIFY

| Offset | Size | Field |
| --- | --- | --- |
| 0 | 1 | handle |
| 1 | n | value |

### 0x40 INPUT

A tap or swipe on the bridge's screen.

| Offset | Size | Field |
| --- | --- | --- |
| 0 | 1 | event |
| 1 | 1 | counter, one more than the last INPUT's, wrapping at 256 |
| 2 | 1 | value (menu events, since 1.1; choice pick, since 1.3) |
| 3 | 1 | the id of the menu or the choice (the same events) |

| Event | Name | Value | Meaning |
| --- | --- | --- | --- |
| 1 | shift up | | |
| 2 | shift down | | |
| 3 | pause | | Pause when riding, resume when paused |
| 4 | menu back | | The Back button |
| 5 | menu choose | item index | An item was tapped (list, grid), or Select pressed on a card |
| 6 | menu action | | The menu's button was pressed |
| 7 | menu less | | The minus button (value layout) |
| 8 | menu more | | The plus button (value layout) |
| 9 | menu focus | item index | The card on show changed (cards layout); the game may follow on the TV |
| 10 | choice pick | 1 left, 2 right | One of the CHOICE's arrows was touched |

Events 1 to 3 are two bytes. Events 4 to 9 (since 1.1) are four, and
answer the MENU whose id they carry: the game ignores one whose menu id is
not the menu it is showing now. The bridge sends menu events only to a
game that has sent it a MENU on this connection.

Event 10 (since 1.3) is four bytes too, and carries the id of the CHOICE
it answers. The game ignores one for a choice that isn't open now. The
bridge sends it only while a choice is open.

The game ignores events it does not know.

### 0x41 DISPLAY

What the game wants on the bridge's screen. Sent after HELLO_ACK and on
change, at most 4 times a second. No reply.

| Offset | Size | Field |
| --- | --- | --- |
| 0 | 1 | screen: 0 menu, 1 riding, 2 paused, 3 finished |
| 1 | 1 | gear, 1 to gear count; 0 when virtual gears are off |
| 2 | 1 | gear count; 0 when virtual gears are off |
| 3 | 1 | mode: 0 hills, 1 ERG, 2 resistance |
| 4 | 2 | target power, W (`u16`); 0 if none |
| 6 | 2 | grade, tenths of a percent (`i16`) |
| 8 | 4 | elapsed time, seconds (`u32`) |
| 12 | 4 | distance, metres (`u32`) |

Watts, cadence and heart rate are not here: the bridge reads them from the
trainer itself.

### 0x42 LAST_WILL

A write the bridge makes for the game if the connection ends without one
being cleared (the game crashed, the Xbox was switched off, Wi-Fi dropped).

| Offset | Size | Field |
| --- | --- | --- |
| 0 | 1 | handle |
| 1 | n | value, at most 20 bytes; empty clears the will |

One will at a time; a new one replaces the old. It is written with
response. It is void when the trainer drops (handles change). A game that
ends a ride normally clears it.

### 0x43 MENU

Since 1.1. What the bridge shows, and lets the rider choose from, while
DISPLAY's screen is menu (0), paused (2) or finished (3). Sent when the
menu or anything in it changes, at most 4 times a second. No reply.

The bridge keeps the last MENU until the connection ends or DISPLAY's
screen becomes riding (1), which clears it. So a pause shows the ride
screen, with its Resume button, unless the game sends a MENU after the
DISPLAY that says paused ("End the ride?", say). While riding, a MENU is
ignored.

| Offset | Size | Field |
| --- | --- | --- |
| 0 | 1 | menu id: any value that differs from the previous menu's. The same menu re-sent with a changed value or selection keeps its id. |
| 1 | 1 | layout |
| 2 | 1 | selected item index; 0xFF for none |
| 3 | 1 | flags: bit 0 set to show a Back button |
| 4 | 1 | count of items, 0 to 16 |
| 5 | 1+n | title (string) |
| | 1+n | action: the button's label (string); empty for no button |
| | | count items, each a label (string) then a detail (string, may be empty) |

| Layout | Name | The bridge shows | It sends |
| --- | --- | --- | --- |
| 0 | none | Nothing to choose: the title as a note in the middle of the screen (such as "Loading..."); with no title, a note that the menu is on the TV | Nothing (back, if flagged) |
| 1 | list | Rows of label and detail, scrolled on the bridge, the selected one marked | choose with the row's index |
| 2 | cards | One item at a time, starting at the selected one, paged on the bridge | focus as the card changes; choose with its index on Select |
| 3 | value | Item 0's label as a big value and its detail as the unit, with minus and plus | less, more; action |
| 4 | summary | Rows of label and detail, not tappable | action |
| 5 | grid | Up to 4 tiles of label and detail | choose with the tile's index |

Any layout may have the action button (when its label is not empty) and
Back (when flagged). In the cards layout the button is always shown and
means choose; its label is the action string, or "Select" if empty.

The strings are for a 320 by 240 screen: about 20 characters of label and
28 of detail fit a row. The bridge cuts what does not fit. A list longer
than 16 is the game's to page (an item such as "More..." works).

The game owns the menu. The bridge draws what MENU says and reports
touches; it does not move the selection itself except to page cards. For
a value, the game changes the number on less or more and sends MENU again.

A bridge that speaks 1.0 skips MENU (an unknown type) and sends no menu
events, so a 1.1 game must stay usable from its gamepad alone.

### 0x44 FORM

Since 1.2. What the rider sent from a web page the bridge serves on the
home network, passed to the game as it came. The bridge sends it only to a
game that has sent HELLO on this connection. No reply: the game shows what
came of it on the TV (and in its next MENU).

| Offset | Size | Field |
| --- | --- | --- |
| 0 | 1 | form |
| 1 | 1 | count of fields, 0 to 4 |
| 2 | | count fields, each a `u8` length then that many bytes of UTF-8 |

Unlike other strings, a field may be up to 255 bytes: a Strava secret or
sign-in code is 40 characters.

| Form | Name | Fields | Meaning |
| --- | --- | --- | --- |
| 1 | Strava app | client id, client secret | The rider's Strava API app, typed into the bridge's setup page. The game keeps it; the bridge does not. |
| 2 | Strava sign-in | code, state, scope, error | Strava's answer to a sign-in the game started, as the browser brought it to the bridge: `code` on success, or `error` (such as `access_denied`). `state` is what the game put in the sign-in address, so the game knows it is the answer to its own question. |

The game ignores a form it does not know, and a sign-in whose state is not
the one it is waiting for.

### 0x45 CHOICE

Since 1.3. Two ways to go, coming up on the ride: a fork in the trail, or
an easier line round an obstacle. The bridge shows a big arrow for each.
Sent when the choice opens, when anything in it changes, and when it has
gone; at most 4 times a second. No reply.

| Offset | Size | Field |
| --- | --- | --- |
| 0 | 1 | choice id: any value that differs from the previous choice's. The same choice re-sent with a new current side keeps its id. |
| 1 | 1 | flags: bit 0 set while the choice is open; clear, and it has gone |
| 2 | 1 | current: the side the rider goes as things stand, 1 left, 2 right, 0 neither |
| 3 | 1+n | title, such as "Log pile ahead" (string) |
| | 1+n | what's to the left (string) |
| | 1+n | what's to the right (string) |

All three strings are there when the choice has gone too; they may be
empty.

The bridge keeps the last CHOICE until one comes that isn't open, the
connection ends, or DISPLAY's screen is anything but riding (1). It
ignores one sent while not riding, so the game sends an open choice again
after the DISPLAY that says it is riding again.

A touch sends INPUT 10; it doesn't change what the bridge shows. The game
takes the way asked for and sends CHOICE again with the new current side.

A bridge older than 1.3 skips CHOICE (an unknown type), so the game must
take the choice from its gamepad or keyboard as well. A game older than
1.3 never sends one, and the bridge then shows the ride as before.

## Rules

1. **The bridge owns the Bluetooth link.** It scans, connects, reconnects
   and remembers the trainer. The game learns of it only through
   BRIDGE_STATE and GATT_TABLE.
2. **The game owns trainer control.** The bridge writes to the trainer only
   to carry out a WRITE or a LAST_WILL.
3. **The bridge reads for its own screen.** It may keep bike data and heart
   rate notifications on for itself. It sends NOTIFY only for handles the
   game has subscribed to on this connection.
4. **Gears are the game's.** A tap sends INPUT. The game changes gear and
   sends DISPLAY. The bridge shows only the gear the game reports.
5. **Menus are the game's.** The bridge shows the MENU it was sent and
   reports what was touched. The game decides what that does and sends the
   next MENU.
6. **Nothing survives a drop.** When the trainer drops, or the TCP
   connection ends, the game's subscriptions are gone. On reconnect the
   game starts from HELLO, or from the new GATT_TABLE.

## A session

```
game                                bridge
 |-- HELLO (1.0, "xbox") ----------->|
 |<-- HELLO_ACK (1.0, ok) -----------|
 |<-- BRIDGE_STATE (ready) ----------|
 |<-- GATT_TABLE --------------------|
 |-- SUBSCRIBE h(2ad9) seq 1 ------->|
 |<-- RESULT ok seq 1 ---------------|
 |-- SUBSCRIBE h(2ad2) seq 2 ------->|
 |<-- RESULT ok seq 2 ---------------|
 |-- WRITE h(2ad9) 00 seq 3 -------->|   request control
 |<-- RESULT ok seq 3 ---------------|
 |<-- NOTIFY h(2ad9) 80 00 01 -------|   the trainer's own answer
 |-- LAST_WILL h(2ad9) 01 seq 4 ---->|   reset if I vanish
 |<-- NOTIFY h(2ad2) ... ------------|   bike data, up to 10 a second
 |<-- INPUT shift up ----------------|
 |-- WRITE h(2ad9) 11 ... ---------->|   new simulation values
 |-- DISPLAY riding, gear 7 of 12 -->|
```

Before the ride, from the handlebars (since 1.1):

```
 |-- DISPLAY menu ------------------>|
 |-- MENU id 3, list, 13 workouts -->|
 |<-- INPUT choose 1, menu 3 --------|   "Rolling" tapped
 |-- MENU id 4, value "45" minutes ->|
 |<-- INPUT more, menu 4 ------------|
 |-- MENU id 4, value "50" minutes ->|   same menu, new value: same id
 |<-- INPUT action, menu 4 ----------|   "Next"
 |-- MENU id 5, summary, "Start" --->|
 |<-- INPUT action, menu 5 ----------|
 |-- DISPLAY riding ---------------->|   the menu is cleared
 |<-- INPUT pause -------------------|
 |-- DISPLAY paused ---------------->|
 |-- MENU id 6, list "End the ride?">|   optional: else the ride screen stays
```

A fork in the trail (since 1.3):

```
 |-- CHOICE id 7, open, right ------>|   going right unless told otherwise
 |<-- INPUT pick left, choice 7 -----|
 |-- CHOICE id 7, open, left ------->|   the left arrow lights up
 |-- CHOICE id 7, gone ------------->|   back to the ride
```

Connecting a profile to Strava (since 1.2): the game shows a QR code of
Strava's sign-in page. Strava sends the phone back to a page that passes
the code on to the bridge's own web page, and the bridge hands it over:

```
 |<-- FORM strava sign-in -----------|   code, state, scope
```

When the trainer sleeps and wakes mid-ride:

```
 |<-- BRIDGE_STATE (scanning) -------|   handles are void
 |<-- BRIDGE_STATE (connecting) -----|
 |<-- BRIDGE_STATE (discovering) ----|
 |<-- BRIDGE_STATE (ready) ----------|
 |<-- GATT_TABLE --------------------|
 |-- SUBSCRIBE ... ----------------->|   and so on, as at the start
```
