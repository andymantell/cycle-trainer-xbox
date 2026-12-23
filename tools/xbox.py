#!/usr/bin/env python3
r"""Test the game on the Dev Mode Xbox from a PC, through the Xbox Device
Portal's REST API (HTTPS :11443, basic auth, self-signed certificate).

    python tools/xbox.py info                    # is the console up, what OS
    python tools/xbox.py status                  # the game's package, and is it running
    python tools/xbox.py install --latest        # the newest CI package from main, if newer
    python tools/xbox.py install --branch claude/x   # or --run 233: a PR's package
    python tools/xbox.py install path\to\x.msix
    python tools/xbox.py launch                  # start the game (no-op if it's running)
    python tools/xbox.py stop
    python tools/xbox.py shot out.png            # a PNG of what the TV shows
    python tools/xbox.py ls [subdir]             # the game's LocalState
    python tools/xbox.py get perf-report.txt [out]   # '-' for stdout
    python tools/xbox.py put local.txt [name]     # into LocalState (overwrites)
    python tools/xbox.py rm name.txt
    python tools/xbox.py pull backup-dir         # all of LocalState (profiles.json too)
    python tools/xbox.py press a down down a     # gamepad buttons, via remote input (see below)
    python tools/xbox.py deploy                  # install --latest, launch, wait, shot
    python tools/xbox.py lock "fjord water shots" / unlock / who
    python tools/xbox.py shoot out.png --view chase --biome fjord --s 110
                                                 # straight into a ride there, a shot, then stop
    python tools/xbox.py shots shots/lineup.txt out-dir [--each "--lineup on"]
                                                 # every picture of a shots file in ONE launch
                                                 # (the game saves them itself: shot_list.h; a clip
                                                 # comes down as one .tar, unpacked here; the console's
                                                 # copies are cleared once they're all checked)
    python tools/xbox.py clear-shots             # LocalState\shots emptied of a shot list's files,
                                                 # by the game in one launch (not a portal call a file)
    python tools/xbox.py sync-assets <src>/game/assets/materials
                                                 # a lean package's materials into LocalState,
                                                 # only the files that changed (xbox_build.py --lean)
    python tools/xbox.py probe out.txt --probe "woods@autumn;summit@alpine" --probe-only baseline
                                                 # a GPU probe run (gpu_probe.h): launch, pull
                                                 # gpu-probe.txt the moment it's finished, stop

The console and its login: XBOX_HOST, XBOX_PORTAL_USER and
XBOX_PORTAL_PASSWORD from the environment, else firmware/include/secrets.h
(git-ignored, the same login the bridge uses). The login is never printed.

The lock: one job on the console at a time. Every command that changes
something (install, launch, stop, shoot, deploy, put, rm, press) takes
LOCK_PATH for its run, and fails if someone else holds it. For a job of
several steps, `lock "what it's for"` holds it until `unlock` (or 30
minutes go by). Who you are: --who or XBOX_WHO, else the user name.

Care: one console, shared by every thread and by Andy's rides. Run status
first, and don't stop, launch or install while he's riding. Versions are
the CI run number (0.1.<run>.0) across all branches, so installing a PR's
build blocks older ones; going back down means an uninstall, which wipes
LocalState (profiles.json): pull it first, and ask before uninstalling.
A shot taken outside the game may show Dev Home, which lists the test
accounts' email addresses: don't share those.

Endpoints, from Microsoft's Device Portal references (core API and the
Xbox pages): /api/os/info, /api/app/packagemanager/{packages,package,state},
/api/taskmanager/app, /api/resourcemanager/processes, /ext/screenshot,
/api/filesystem/apps/{files,file}, /ext/remoteinput (WebSocket). Anything
that changes something needs the CSRF-Token cookie echoed back as the
X-CSRF-Token header, or the portal answers 403.
"""
import argparse
import base64
import http.client
import io
import json
import os
import re
import socket
import ssl
import struct
import subprocess
import sys
import tempfile
import time
import urllib.parse
import uuid

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SECRETS = os.path.join(ROOT, "firmware", "include", "secrets.h")
FAMILY = "CycleTrainerXbox"  # the manifest's Identity Name
APP = "App"
REPO = "andymantell/cycle-trainer-xbox"
DEFAULT_HOST = "192.168.0.35"  # DHCP, not reserved: set XBOX_HOST if it moves


LOCK_PATH = os.environ.get("XBOX_LOCK", os.path.join(os.path.expanduser("~"), ".xbox-lock"))
LOCK_STALE = 30 * 60  # seconds: a lock older than this was forgotten


def read_lock():
    try:
        with open(LOCK_PATH, encoding="utf-8") as f:
            lk = json.load(f)
    except (OSError, ValueError):
        return None
    if time.time() - lk.get("since", 0) > LOCK_STALE:
        return None
    return lk


def take_lock(who, task, held):
    """Takes the lock for who, or exits if someone else has it. True if
    this call took it (so it should give it back when done)."""
    lk = read_lock()
    if lk and lk.get("who") == who:
        if held:  # re-taken: keep it alive
            write_lock(who, task, True)
        return False
    if lk:
        age = int((time.time() - lk["since"]) / 60)
        sys.exit(f"the Xbox is busy: {lk['who']} has had it {age} min for \"{lk.get('task', '')}\" ({LOCK_PATH})")
    write_lock(who, task, held)
    return True


def write_lock(who, task, held):
    with open(LOCK_PATH, "w", encoding="utf-8") as f:
        json.dump({"who": who, "task": task, "since": time.time(), "held": held,
                   "started": time.strftime("%Y-%m-%d %H:%M:%S")}, f)


def give_lock(who):
    lk = read_lock()
    if lk and lk.get("who") == who and not lk.get("held"):
        os.remove(LOCK_PATH)


def secret(name):
    if os.environ.get(name):
        return os.environ[name]
    try:
        text = open(SECRETS, encoding="utf-8").read()
    except OSError:
        sys.exit(f"no {name} in the environment and no {SECRETS}")
    m = re.search(r'#define\s+' + name + r'\s+"([^"]*)"', text)
    if not m:
        sys.exit(f"no {name} in the environment or in secrets.h")
    return m.group(1)


class Portal:
    def __init__(self, host):
        self.host = host
        login = f"{secret('XBOX_PORTAL_USER')}:{secret('XBOX_PORTAL_PASSWORD')}"
        self.auth = "Basic " + base64.b64encode(login.encode()).decode()
        self.ctx = ssl._create_unverified_context()
        self.csrf = None

    def request(self, method, path, body=None, headers=None, timeout=30, ok=(200,)):
        h = {"Authorization": self.auth}
        if method != "GET":
            if self.csrf is None:
                self.request("GET", "/api/os/info")
            h["Cookie"] = f"CSRF-Token={self.csrf}"
            h["X-CSRF-Token"] = self.csrf
        h.update(headers or {})
        c = http.client.HTTPSConnection(self.host, 11443, context=self.ctx, timeout=timeout)
        try:
            c.request(method, path, body=body, headers=h)
            r = c.getresponse()
            data = r.read()
        except (OSError, http.client.HTTPException) as e:
            sys.exit(f"{method} {path.split('?')[0]}: {e} (is the Xbox on, in Dev Mode, at {self.host}?)")
        finally:
            c.close()
        for k, v in r.getheaders():
            if k.lower() == "set-cookie" and v.strip().startswith("CSRF-Token="):
                self.csrf = v.strip()[len("CSRF-Token="):].split(";")[0]
        if ok and r.status not in ok:
            sys.exit(f"{method} {path.split('?')[0]}: HTTP {r.status} {data[:300].decode(errors='replace')}")
        return r.status, data

    def download(self, path, dest, timeout=600):
        """A GET straight to a file, a megabyte at a time (a clip's pack is
        hundreds of MB): the bytes written."""
        c = http.client.HTTPSConnection(self.host, 11443, context=self.ctx, timeout=timeout)
        n = 0
        try:
            c.request("GET", path, headers={"Authorization": self.auth})
            r = c.getresponse()
            if r.status != 200:
                sys.exit(f"GET {path.split('?')[0]}: HTTP {r.status} {r.read()[:300].decode(errors='replace')}")
            with open(dest, "wb") as f:
                while True:
                    b = r.read(1 << 20)
                    if not b:
                        break
                    f.write(b)
                    n += len(b)
        except (OSError, http.client.HTTPException) as e:
            sys.exit(f"GET {path.split('?')[0]}: {e} (is the Xbox on, in Dev Mode, at {self.host}?)")
        finally:
            c.close()
        return n

    def json(self, path):
        _, data = self.request("GET", path)
        return json.loads(data.decode("utf-8", errors="replace"), strict=False)

    def package(self):
        """The game's installed package entry (the newest, if the list has
        more than one: an install while the game was open left the old one
        registered for the signed-in user), or None."""
        found = [p for p in self.json("/api/app/packagemanager/packages")["InstalledPackages"]
                 if p["PackageFullName"].startswith(FAMILY + "_")]
        return max(found, key=lambda p: version_of(p["PackageFullName"])) if found else None

    def packages(self):
        """Every installed version of the game, with who it's registered for."""
        return [(p["PackageFullName"], [u.get("UserDisplayName") for u in p.get("RegisteredUsers", [])])
                for p in self.json("/api/app/packagemanager/packages")["InstalledPackages"]
                if p["PackageFullName"].startswith(FAMILY + "_")]

    def running(self, full_name):
        for p in self.json("/api/resourcemanager/processes").get("Processes", []):
            if p.get("PackageFullName") == full_name:
                return p
        return None


def b64q(s):
    return urllib.parse.quote(base64.b64encode(s.encode()).decode(), safe="")


def multipart(name, data):
    """One file as multipart/form-data (the part named after the file, as the
    portal's own web page sends it): the body and its Content-Type."""
    boundary = uuid.uuid4().hex
    head = (f"--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"; filename=\"{name}\"\r\n"
            "Content-Type: application/octet-stream\r\n\r\n")
    return head.encode() + data + f"\r\n--{boundary}--\r\n".encode(), f"multipart/form-data; boundary={boundary}"


def version_of(full_name):
    return tuple(int(x) for x in full_name.split("_")[1].split("."))


# --- commands ---------------------------------------------------------------

def cmd_info(p, a):
    print(json.dumps(p.json("/api/os/info"), indent=1))


def cmd_status(p, a):
    pkg = p.package()
    if not pkg:
        print("game not installed")
        return
    for name, users in p.packages():
        print(name, "for", ", ".join(users))
    proc = p.running(pkg["PackageFullName"])
    print("running" if proc else "not running", f"(pid {proc['ProcessId']})" if proc else "")


def ci_msix(dest, branch="main", number=None):
    """Downloads a CI game package into dest: run `number` of the game
    workflow, else the newest run on `branch` whose package is built (the
    run as a whole may still be going, or have failed after packaging)."""
    cmd = ["gh", "run", "list", "-R", REPO, "-w", "game", "-L", "40",
           "--json", "databaseId,number,headSha,displayTitle,headBranch"]
    if number is None:
        cmd += ["-b", branch]
    runs = json.loads(subprocess.check_output(cmd))
    if number is not None:
        runs = [r for r in runs if r["number"] == number]
    run = msix = None
    for r in runs:
        arts = json.loads(subprocess.check_output(
            ["gh", "api", f"repos/{REPO}/actions/runs/{r['databaseId']}/artifacts"]))["artifacts"]
        msix = [x for x in arts if x["name"].endswith(".msix") and not x.get("expired")]
        if msix:
            run = r
            break
    if not run:
        sys.exit(f"no packaged game run {'#' + str(number) if number else 'on ' + branch} in the last 40")
    print(f"run {run['number']} ({run['headSha'][:7]} {run['displayTitle'][:60]}): {msix[0]['name']}")
    # The artifact is the .msix itself (upload-artifact archive: false), so
    # take the raw bytes rather than `gh run download`, which expects a zip.
    out = os.path.join(dest, msix[0]["name"])
    for attempt in range(4):
        with open(out, "wb") as f:
            rc = subprocess.call(["gh", "api", f"repos/{REPO}/actions/artifacts/{msix[0]['id']}/zip"], stdout=f)
        if rc == 0 and os.path.getsize(out) == msix[0]["size_in_bytes"]:
            return out
        print(f"download failed (attempt {attempt + 1}), retrying...")
        time.sleep(2 ** attempt * 3)
    sys.exit(f"couldn't download {msix[0]['name']}")


def cmd_install(p, a):
    tmp = None
    if a.msix:
        path = a.msix
    elif a.latest or a.run or a.branch:
        path = ci_msix(tempfile.mkdtemp(prefix="xbox-msix-"), a.branch or "main", a.run)
    else:
        sys.exit("install needs a .msix, --latest, --branch or --run")
    name = os.path.basename(path)
    m = re.match(r"[^_]+_(\d+(?:\.\d+){3})_", name)
    pkg = p.package()
    if pkg and m and not a.force:
        new = tuple(int(x) for x in m.group(1).split("."))
        old = version_of(pkg["PackageFullName"])
        if new <= old:
            print(f"installed {'.'.join(map(str, old))} is not older than {name}: nothing to do (--force to try anyway)")
            return
    data = open(path, "rb").read()
    body, ctype = multipart(name, data)
    print(f"uploading {name} ({len(data) / 1e6:.0f} MB)...")
    p.request("POST", "/api/app/packagemanager/package?package=" + urllib.parse.quote(name),
              body=body, headers={"Content-Type": ctype},
              timeout=900, ok=(200, 202))
    # 204 while it runs; 200 with the result when done.
    for _ in range(600):
        time.sleep(2)
        status, data = p.request("GET", "/api/app/packagemanager/state", ok=None)
        if status == 204:
            continue
        text = data.decode(errors="replace")
        if status == 200:
            try:
                res = json.loads(text)
                if res.get("Success") is False or res.get("Code", 0) not in (0, None):
                    sys.exit(f"install failed: {text}")
            except ValueError:
                pass
            pkg = p.package()
            print("installed", pkg["PackageFullName"] if pkg else "(but the package list doesn't show it?)")
            return
        sys.exit(f"install state HTTP {status}: {text}")
    sys.exit("install still running after 20 minutes")


def need_package(p):
    pkg = p.package()
    if not pkg:
        sys.exit("game not installed (install --latest)")
    return pkg


def cmd_launch(p, a):
    pkg = need_package(p)
    aumid = pkg["PackageRelativeId"]  # CycleTrainerXbox_<hash>!App
    p.request("POST", f"/api/taskmanager/app?appid={b64q(aumid)}&package={b64q(pkg['PackageFullName'])}")
    print("launched", aumid)


def cmd_stop(p, a):
    pkg = need_package(p)
    p.request("DELETE", f"/api/taskmanager/app?package={b64q(pkg['PackageFullName'])}&forcestop=yes", ok=(200, 204))
    for _ in range(30):  # the portal answers before the process has gone
        if not p.running(pkg["PackageFullName"]):
            print("stopped")
            return
        time.sleep(1)
    sys.exit("asked the game to stop, but it's still running after 30 s")


def cmd_shot(p, a):
    _, data = p.request("GET", "/ext/screenshot", timeout=60)
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        sys.exit(f"not a PNG ({len(data)} bytes): {data[:200]!r}")
    out = a.out or time.strftime("xbox-%Y%m%d-%H%M%S.png")
    open(out, "wb").write(data)
    print(f"{out} ({len(data) // 1024} KB)")


def files_query(pkg, path):
    q = {"knownfolderid": "LocalAppData", "packagefullname": pkg["PackageFullName"], "path": "\\LocalState" + (("\\" + path.strip("\\/").replace("/", "\\")) if path else "")}
    return urllib.parse.urlencode(q)


def cmd_ls(p, a):
    pkg = need_package(p)
    items = p.json("/api/filesystem/apps/files?" + files_query(pkg, a.path))["Items"]
    for it in sorted(items, key=lambda i: i["Name"].lower()):
        kind = "<dir>" if int(it.get("Type", 0)) & 16 else f"{it.get('FileSize', 0):>10}"
        print(f"{kind:>10}  {it['Name']}")


def cmd_get(p, a):
    pkg = need_package(p)
    folder, name = os.path.split(a.file.replace("\\", "/"))
    _, data = p.request("GET", "/api/filesystem/apps/file?" + files_query(pkg, folder) + "&filename=" + urllib.parse.quote(name))
    if a.out == "-":
        sys.stdout.write(data.decode("utf-8", errors="replace"))
        return
    out = a.out or name
    open(out, "wb").write(data)
    print(f"{out} ({len(data)} bytes)")


# Remote input: a WebSocket of byte messages. Gamepad buttons are the
# VK_GAMEPAD_* virtual keys sent as keyboard KeyCodes (type 1, code, 1 down
# / 0 up). Tried 2026-12-05: the portal takes them, but the game doesn't
# move, since it reads only Windows.Gaming.Input's Gamepad. They should
# arrive as CoreWindow KeyDown events (VirtualKey::GamepadA and so on), so
# the game would need to read those too before this drives it.
PAD = {"a": 0xC3, "b": 0xC4, "x": 0xC5, "y": 0xC6, "rb": 0xC7, "lb": 0xC8, "lt": 0xC9, "rt": 0xCA,
       "up": 0xCB, "down": 0xCC, "left": 0xCD, "right": 0xCE, "menu": 0xCF, "view": 0xD0}


def ws_open(p):
    if p.csrf is None:
        p.request("GET", "/api/os/info")
    s = p.ctx.wrap_socket(socket.create_connection((p.host, 11443), timeout=10), server_hostname=p.host)
    key = base64.b64encode(os.urandom(16)).decode()
    s.sendall((f"GET /ext/remoteinput HTTP/1.1\r\nHost: {p.host}:11443\r\nUpgrade: websocket\r\n"
               f"Connection: Upgrade\r\nSec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n"
               f"Origin: https://{p.host}:11443\r\nAuthorization: {p.auth}\r\n"
               f"Cookie: CSRF-Token={p.csrf}\r\nX-CSRF-Token: {p.csrf}\r\n\r\n").encode())
    head = b""
    while b"\r\n\r\n" not in head:
        chunk = s.recv(4096)
        if not chunk:
            break
        head += chunk
    if b" 101 " not in head.split(b"\r\n")[0]:
        sys.exit("remote input WebSocket refused: " + head.split(b"\r\n")[0].decode(errors="replace"))
    return s


def ws_send(s, payload):
    mask = os.urandom(4)
    frame = bytes([0x82, 0x80 | len(payload)]) + mask + bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
    s.sendall(frame)


def cmd_press(p, a):
    s = ws_open(p)
    try:
        for name in a.buttons:
            if name not in PAD:
                sys.exit(f"unknown button {name}: one of {', '.join(PAD)}")
            ws_send(s, bytes([1, PAD[name], 1]))
            time.sleep(a.hold)
            ws_send(s, bytes([1, PAD[name], 0]))
            time.sleep(a.gap)
        ws_send(s, bytes([4]))  # clear all
    finally:
        s.close()
    print("pressed", " ".join(a.buttons))


def cmd_put(p, a):
    pkg = need_package(p)
    name = a.name or os.path.basename(a.file)
    data = open(a.file, "rb").read()
    body, ctype = multipart(name, data)
    p.request("POST", "/api/filesystem/apps/file?" + files_query(pkg, "") + "&extract=false", body=body,
              headers={"Content-Type": ctype})
    print(f"put {name} ({len(data)} bytes)")


def cmd_rm(p, a):
    pkg = need_package(p)
    p.request("DELETE", "/api/filesystem/apps/file?" + files_query(pkg, "") + "&filename=" + urllib.parse.quote(a.file))
    print("removed", a.file)


def cmd_pull(p, a):
    pkg = need_package(p)
    os.makedirs(a.dir, exist_ok=True)
    for it in p.json("/api/filesystem/apps/files?" + files_query(pkg, ""))["Items"]:
        if int(it.get("Type", 0)) & 16:
            continue
        _, data = p.request("GET", "/api/filesystem/apps/file?" + files_query(pkg, "") + "&filename=" + urllib.parse.quote(it["Name"]))
        open(os.path.join(a.dir, it["Name"]), "wb").write(data)
        print(f"{it['Name']} ({len(data)} bytes)")


def cmd_shoot(p, a, extra):
    """The game started at a given place (LocalState's launch-args.txt, which
    the game reads and deletes at startup), a screenshot, and the game
    stopped again, so the next launch from the handlebars is a normal one."""
    pkg = need_package(p)
    if p.running(pkg["PackageFullName"]):
        if not a.restart:
            sys.exit("the game is running (Andy may be riding): --restart to stop it first")
        cmd_stop(p, a)
        time.sleep(3)
    text = " ".join(extra) + "\n"
    body, ctype = multipart("launch-args.txt", text.encode())
    p.request("POST", "/api/filesystem/apps/file?" + files_query(pkg, "") + "&extract=false", body=body,
              headers={"Content-Type": ctype})
    print("launch-args.txt:", text.strip())
    cmd_launch(p, a)
    time.sleep(a.wait)
    try:
        cmd_shot(p, a)
    finally:
        if not a.keep:
            cmd_stop(p, a)


def cmd_shots(p, a):
    """Every picture of a shots file (shots/README.md's format) in one run:
    the list goes in as LocalState's shot-list.txt, the game builds each
    stage once, saves each picture into LocalState\\shots itself and closes
    when done (shot_list.h). The pictures come down as they appear."""
    import concurrent.futures
    lines = []
    for line in open(a.list, encoding="utf-8"):
        t = line.strip()
        if t and not t.startswith("#"):
            lines.append(t + (" " + a.each if a.each else ""))
    if not lines:
        sys.exit(f"no shots in {a.list}")
    pkg = need_package(p)
    if p.running(pkg["PackageFullName"]):
        if not a.restart:
            sys.exit("the game is running (Andy may be riding): --restart to stop it first")
        cmd_stop(p, a)
        time.sleep(3)
    os.makedirs(a.out, exist_ok=True)
    # Files already in LocalState\shots must go first: the game only clears
    # them once it has loaded (~30 s in), and a picture of the same name
    # from before would be taken for this run's (seen 544e06b). Each run
    # clears up after itself once its files are checked, so leftovers are
    # another job's that may not have been copied off: only with --clear-old.
    if left := shot_files(p, pkg):
        if not a.clear_old:
            sys.exit(f"LocalState\\shots already holds {len(left)} file(s) from another run, maybe not copied off yet "
                     "(xbox.py get / ls shots): --clear-old to clear them first, or xbox.py clear-shots")
        clear_shots(p, pkg)
    text = "\n".join(lines) + "\n"
    body, ctype = multipart("shot-list.txt", text.encode())
    p.request("POST", "/api/filesystem/apps/file?" + files_query(pkg, "") + "&extract=false", body=body,
              headers={"Content-Type": ctype})
    print(f"shot-list.txt: {len(lines)} pictures")
    t0 = time.time()
    cmd_launch(p, a)
    wanted = {line.split()[0] for line in lines}  # (only this list's pictures, whatever else is there)
    got, first, ended = set(), None, None
    pool = concurrent.futures.ThreadPoolExecutor(4)

    def fetch(name):
        n = p.download("/api/filesystem/apps/file?" + files_query(pkg, "shots") + "&filename=" + urllib.parse.quote(name),
                       os.path.join(a.out, name))
        return name, n

    pending = []
    while True:
        time.sleep(2)
        st, data = p.request("GET", "/api/filesystem/apps/files?" + files_query(pkg, "shots"), ok=None)
        try:  # (no shots folder yet: not 200, or not the listing)
            items = json.loads(data.decode("utf-8", errors="replace"), strict=False).get("Items", []) if st == 200 else []
        except ValueError:
            items = []
        names = [i["Name"] for i in items if not int(i.get("Type", 0)) & 16]
        for n in names:
            stem = os.path.splitext(n)[0]
            # (A clip's frames are <name>-cNNN: shot_list.h --clip.)
            # They're left till the game ends, as it packs them into <name>.tar
            # then (ShotRunner::packClips): one fetch, not hundreds.)
            clip = re.fullmatch(r"(.+)-c\d{3}", stem)
            if n not in got and os.path.splitext(n)[1] in (".jpg", ".png") and stem in wanted and not clip:
                got.add(n)
                pending.append(pool.submit(fetch, n))
                if first is None:
                    first = time.time() - t0
                    print(f"first picture {first:.0f} s after launch")
        alive = p.running(pkg["PackageFullName"])
        if "report.txt" in names and not alive:
            ended = time.time() - t0
            break
        if not alive and time.time() - t0 > 20:
            ended = time.time() - t0
            print("the game closed without a report (see spike.log)")
            break
        if time.time() - t0 > a.timeout:
            print(f"gave up after {a.timeout:.0f} s")
            break
    sizes = {}
    if ended is not None:
        # The clips: one pack each, unpacked here (a build from before the
        # packs, or a pack that failed: its frames one by one).
        for it in shot_files(p, pkg):
            n = it["Name"]
            stem, ext = os.path.splitext(n)
            clip = re.fullmatch(r"(.+)-c\d{3}", stem)
            if n in got or not ((ext == ".tar" and stem in wanted) or (ext in (".jpg", ".png") and clip and clip.group(1) in wanted)):
                continue
            got.add(n)
            pending.append(pool.submit(fetch, n))
    for f in pending:
        n, size = f.result()
        sizes[n] = size
    pool.shutdown()
    frames = 0
    for n in sorted(sizes):
        if n.endswith(".tar"):
            frames += unpack_clip(os.path.join(a.out, n), a.out)
    if frames:
        print(f"{frames} clip frames unpacked from {sum(n.endswith('.tar') for n in sizes)} pack(s)")
    if ended is not None:
        try:
            n, _ = fetch("report.txt")
            report = open(os.path.join(a.out, "report.txt"), encoding="utf-8").read()
            print(report.splitlines()[0] if report else "(empty report)")
            for line in report.splitlines()[2:]:
                f = line.split("\t")
                if len(f) > 2 and f[2] != "yes":
                    print("  not made:", f[0], f[-1])
        except SystemExit as e:
            print("no report:", e)
    total = time.time() - t0
    print(f"{len(got)} files in {a.out}; launch to game closed {ended or 0:.0f} s, to all pulled {total:.0f} s")
    # The console's copies cleared once every one is here whole (its size
    # as the console lists it): a clip run's frames are ~380 MB a 450, and
    # the next install fails without the room.
    if ended is None or a.keep_on_console:
        return
    listed = {it["Name"]: int(it.get("FileSize", -1)) for it in shot_files(p, pkg)}
    short = [n for n in got if n in listed and listed[n] != sizes.get(n)]
    if short:
        print(f"left on the console: {len(short)} file(s) came down a different size ({', '.join(sorted(short)[:5])})")
        return
    t1 = time.time()
    clear_shots(p, pkg)
    print(f"cleared from the console in {time.time() - t1:.0f} s")


def shot_files(p, pkg):
    """The files in LocalState\\shots (not folders), as the portal lists them."""
    st, data = p.request("GET", "/api/filesystem/apps/files?" + files_query(pkg, "shots"), ok=None)
    try:
        items = json.loads(data.decode("utf-8", errors="replace"), strict=False).get("Items", []) if st == 200 else []
    except ValueError:
        items = []
    return [i for i in items if not int(i.get("Type", 0)) & 16]


def unpack_clip(path, out):
    """A clip's pack (ShotRunner::packClips: a plain tar of <name>-cNNN
    frames) into out, the pack then removed: the frames unpacked. Only
    plain files with bare names come out."""
    import tarfile
    n = 0
    with tarfile.open(path) as t:
        for m in t.getmembers():
            if not m.isfile() or os.path.basename(m.name) != m.name or m.name in ("", ".", ".."):
                continue
            with t.extractfile(m) as src, open(os.path.join(out, m.name), "wb") as dst:
                while True:
                    b = src.read(1 << 20)
                    if not b:
                        break
                    dst.write(b)
            n += 1
    os.remove(path)
    return n


def clear_shots(p, pkg):
    """LocalState\\shots emptied of what shot lists leave (pictures, clip
    packs, half-written files, the report) by the game itself: a launch with
    LocalState's clear-shots.txt removes them in one go and closes before
    loading anything (app.cpp; clearShotFiles in shot_list.h), where the
    portal takes ~1.3 s a file. Nothing else in LocalState is touched. A
    build from before that (it leaves the request where it is) gets the
    portal's file-by-file delete of the same kinds of file instead."""
    if p.running(pkg["PackageFullName"]):
        sys.exit("the game is running (Andy may be riding): stop it before clearing its shots")
    body, ctype = multipart("clear-shots.txt", b"clear LocalState\\shots\n")
    p.request("POST", "/api/filesystem/apps/file?" + files_query(pkg, "") + "&extract=false", body=body,
              headers={"Content-Type": ctype})
    aumid = pkg["PackageRelativeId"]
    p.request("POST", f"/api/taskmanager/app?appid={b64q(aumid)}&package={b64q(pkg['PackageFullName'])}")
    t0, taken = time.time(), False
    while time.time() - t0 < 45:
        time.sleep(1)
        if not taken:
            items = p.json("/api/filesystem/apps/files?" + files_query(pkg, ""))["Items"]
            taken = not any(i["Name"] == "clear-shots.txt" for i in items)
        if taken and not p.running(pkg["PackageFullName"]):
            left = shot_files(p, pkg)
            print(f"shots cleared by the game ({len(left)} other file(s) left there)" if left else "shots cleared by the game")
            return True
    # Not taken (an older build), or the game didn't close: stop it, take the
    # request back so the next launch is an ordinary one, and delete through
    # the portal.
    if p.running(pkg["PackageFullName"]):
        p.request("DELETE", f"/api/taskmanager/app?package={b64q(pkg['PackageFullName'])}&forcestop=yes", ok=(200, 204))
        for _ in range(30):
            if not p.running(pkg["PackageFullName"]):
                break
            time.sleep(1)
    p.request("DELETE", "/api/filesystem/apps/file?" + files_query(pkg, "") + "&filename=clear-shots.txt", ok=None)
    old = [it for it in shot_files(p, pkg) if os.path.splitext(it["Name"])[1] in (".jpg", ".png", ".tar", ".part", ".txt")]
    print(f"this build doesn't clear its own shots: deleting {len(old)} file(s) through the portal, 8 at a time")
    # (One at a time is ~1.3 s a file; 8 at once did 1391 in 85 s.)
    import concurrent.futures
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        list(pool.map(lambda it: p.request("DELETE", "/api/filesystem/apps/file?" + files_query(pkg, "shots") + "&filename="
                                           + urllib.parse.quote(it["Name"]), ok=(200, 204)), old))
    return False


def cmd_clear_shots(p, a):
    pkg = need_package(p)
    if not shot_files(p, pkg):
        print("no shots on the console")
        return
    clear_shots(p, pkg)


def cmd_probe(p, a, extra):
    """A GPU probe run (gpu_probe.h): the options go in as launch-args.txt,
    the game is launched, gpu-probe.txt is pulled as soon as the game has
    written it (it does once every place is timed) and the game stopped.
    Checks every few seconds, so no time is lost waiting on a slow poll."""
    if not any(x == "--probe" or x.startswith("--probe=") for x in extra):
        sys.exit("probe needs the game's --probe option (--probe woods, --probe \"woods@autumn;summit@alpine\")")
    pkg = need_package(p)
    if p.running(pkg["PackageFullName"]):
        if not a.restart:
            sys.exit("the game is running (Andy may be riding): --restart to stop it first")
        cmd_stop(p, a)
        time.sleep(3)
    # (Last run's report off first: the game only removes it once loaded.)
    p.request("DELETE", "/api/filesystem/apps/file?" + files_query(pkg, "") + "&filename=gpu-probe.txt", ok=None)
    text = " ".join('"' + x + '"' if " " in x or ";" in x else x for x in extra) + "\n"
    body, ctype = multipart("launch-args.txt", text.encode())
    p.request("POST", "/api/filesystem/apps/file?" + files_query(pkg, "") + "&extract=false", body=body,
              headers={"Content-Type": ctype})
    print("launch-args.txt:", text.strip())
    t0 = time.time()
    cmd_launch(p, a)
    report = None
    try:
        while time.time() - t0 < a.timeout:
            time.sleep(a.poll)
            st, data = p.request("GET", "/api/filesystem/apps/file?" + files_query(pkg, "") + "&filename=gpu-probe.txt",
                                 ok=None, timeout=60)
            if st == 200 and b"GPU probe finished" in data:
                report = data
                break
            if time.time() - t0 > 20 and not p.running(pkg["PackageFullName"]):
                print("the game closed before the probe finished (see spike.log)")
                break
        else:
            print(f"gave up after {a.timeout:.0f} s")
    finally:
        if not a.keep and p.running(pkg["PackageFullName"]):
            cmd_stop(p, a)
    if report is None:
        sys.exit(1)
    open(a.out, "wb").write(report)
    places = re.findall(rb"^place: (.*)$", report, re.M)
    print(f"{a.out}: {len(places)} place(s), launch to report {time.time() - t0:.0f} s")


ASSET_MANIFEST = "dev-assets.txt"  # in LocalState: "name sha1 size" for each file sync-assets sent


def cmd_sync_assets(p, a):
    """A lean test package (xbox_build.py --lean) carries no photo materials;
    the game reads them from LocalState instead (paths.h materialsRoot).
    This sends the ones that differ from what's there (by the manifest it
    leaves beside them), so a build that changed no textures sends nothing.
    An uninstall empties LocalState, and the next sync sends them all."""
    import hashlib
    pkg = need_package(p)
    names = sorted(f for f in os.listdir(a.dir) if f.endswith(".dds") or f == "impostors.json")
    if "impostors.json" not in names:
        sys.exit(f"no impostors.json in {a.dir}: run tools/materials.py first")
    want = {}
    for n in names:
        h = hashlib.sha1()
        with open(os.path.join(a.dir, n), "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        want[n] = h.hexdigest()
    st, data = p.request("GET", "/api/filesystem/apps/file?" + files_query(pkg, "") + "&filename=" + ASSET_MANIFEST, ok=None)
    have = {}
    if st == 200:
        for line in data.decode(errors="replace").splitlines():
            parts = line.split()
            if len(parts) >= 2:
                have[parts[0]] = parts[1]
    send = [n for n in names if have.get(n) != want[n]]
    # (impostors.json last: the game takes LocalState's materials only once it's there.)
    send.sort(key=lambda n: n == "impostors.json")
    t0, total = time.time(), 0
    if send and "impostors.json" not in send:
        send.append("impostors.json")
    if send:
        # The manifest goes first, emptied: a sync cut off half way sends everything again next time.
        body, ctype = multipart(ASSET_MANIFEST, b"")
        p.request("POST", "/api/filesystem/apps/file?" + files_query(pkg, "") + "&extract=false", body=body, headers={"Content-Type": ctype})
        p.request("DELETE", "/api/filesystem/apps/file?" + files_query(pkg, "") + "&filename=impostors.json", ok=None)
    for n in send:
        data = open(os.path.join(a.dir, n), "rb").read()
        body, ctype = multipart(n, data)
        p.request("POST", "/api/filesystem/apps/file?" + files_query(pkg, "") + "&extract=false", body=body,
                  headers={"Content-Type": ctype}, timeout=900)
        total += len(data)
        print(f"  sent {n} ({len(data) / 1e6:.0f} MB)", flush=True)
    if send:
        text = "".join(f"{n} {want[n]} {os.path.getsize(os.path.join(a.dir, n))}\n" for n in names)
        body, ctype = multipart(ASSET_MANIFEST, text.encode())
        p.request("POST", "/api/filesystem/apps/file?" + files_query(pkg, "") + "&extract=false", body=body, headers={"Content-Type": ctype})
    print(f"sync-assets: {len(send)} of {len(names)} files sent ({total / 1e6:.0f} MB) in {time.time() - t0:.0f} s")


def cmd_lock(p, a):
    take_lock(a.who, a.task, True)
    print(f"locked for {a.who}: {a.task}")


def cmd_unlock(p, a):
    lk = read_lock()
    if lk and lk.get("who") != a.who and not a.force:
        sys.exit(f"held by {lk['who']}, not {a.who} (--force to break it)")
    if os.path.exists(LOCK_PATH):
        os.remove(LOCK_PATH)
    print("unlocked")


def cmd_who(p, a):
    lk = read_lock()
    print(f"{lk['who']} since {lk['started']}: {lk.get('task', '')}" if lk else "free")


def cmd_deploy(p, a):
    a.msix, a.force = None, False
    cmd_install(p, a)
    cmd_launch(p, a)
    time.sleep(a.wait)
    a.out = a.shot
    cmd_shot(p, a)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default=os.environ.get("XBOX_HOST", DEFAULT_HOST))
    ap.add_argument("--who", default=os.environ.get("XBOX_WHO") or os.environ.get("USERNAME") or os.environ.get("USER") or "someone")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("info")
    sub.add_parser("status")
    i = sub.add_parser("install")
    i.add_argument("msix", nargs="?")
    i.add_argument("--latest", action="store_true", help="the newest CI package from main")
    i.add_argument("--branch", help="the newest CI package from this branch")
    i.add_argument("--run", type=int, help="the CI package from this run number of the game workflow")
    i.add_argument("--force", action="store_true", help="even if it isn't newer")
    sub.add_parser("launch")
    sub.add_parser("stop")
    s = sub.add_parser("shot")
    s.add_argument("out", nargs="?")
    l = sub.add_parser("ls")
    l.add_argument("path", nargs="?", default="")
    g = sub.add_parser("get")
    g.add_argument("file")
    g.add_argument("out", nargs="?", help="'-' for stdout")
    pr = sub.add_parser("press")
    pr.add_argument("buttons", nargs="+")
    pr.add_argument("--hold", type=float, default=0.12)
    pr.add_argument("--gap", type=float, default=0.4)
    pt = sub.add_parser("put")
    pt.add_argument("file")
    pt.add_argument("name", nargs="?", help="its name in LocalState (default: the file's)")
    rm = sub.add_parser("rm")
    rm.add_argument("file")
    pu = sub.add_parser("pull")
    pu.add_argument("dir", help="copies every file in LocalState here (a backup before an uninstall)")
    sh = sub.add_parser("shoot", help="start the game at a place (the desktop's --view --biome --s ... flags), shot, stop")
    sh.add_argument("out", nargs="?")
    sh.add_argument("--wait", type=float, default=30, help="seconds between launch and the screenshot")
    sh.add_argument("--restart", action="store_true", help="stop the game first if it's running")
    sh.add_argument("--keep", action="store_true", help="leave the game running afterwards")
    ss = sub.add_parser("shots", help="every picture of a shots file in one launch (the game saves them itself)")
    ss.add_argument("list", help="a shots file: a name then the options, a line a picture (shots/README.md)")
    ss.add_argument("out", help="the folder the pictures come down into")
    ss.add_argument("--each", default="", help='options added to every line, with an = (--each="--lineup on")')
    ss.add_argument("--restart", action="store_true", help="stop the game first if it's running")
    ss.add_argument("--timeout", type=float, default=900, help="seconds to wait for the game to finish")
    ss.add_argument("--clear-old", action="store_true", help="clear files another run left in LocalState\\shots first (refused without this)")
    ss.add_argument("--keep-on-console", action="store_true", help="leave the pictures on the console (they're cleared once all are here, by default)")
    sub.add_parser("clear-shots", help="the shot lists' files off the console, by the game in one launch")
    pb = sub.add_parser("probe", help="a GPU probe run: the game's --probe options after the file; pulls gpu-probe.txt as soon as it's done")
    pb.add_argument("out", help="where gpu-probe.txt comes down to")
    pb.add_argument("--restart", action="store_true", help="stop the game first if it's running")
    pb.add_argument("--keep", action="store_true", help="leave the game running afterwards")
    pb.add_argument("--poll", type=float, default=3, help="seconds between looks for the report")
    pb.add_argument("--timeout", type=float, default=1800, help="seconds to wait for the probe to finish")
    sa = sub.add_parser("sync-assets", help="a lean package's materials into LocalState, only what changed")
    sa.add_argument("dir", help="the built materials: <checkout>/game/assets/materials")
    lk = sub.add_parser("lock", help="hold the console for a job of several steps")
    lk.add_argument("task")
    ul = sub.add_parser("unlock")
    ul.add_argument("--force", action="store_true")
    sub.add_parser("who", help="who has the console")
    d = sub.add_parser("deploy")
    d.add_argument("--latest", action="store_true", default=True)
    d.add_argument("--branch")
    d.add_argument("--run", type=int)
    d.add_argument("--wait", type=float, default=20, help="seconds between launch and the screenshot")
    d.add_argument("--shot", default=None)
    a, extra = ap.parse_known_args()
    if extra and a.cmd not in ("shoot", "probe"):
        ap.error("unrecognized arguments: " + " ".join(extra))
    if a.cmd in ("lock", "unlock", "who"):
        return globals()["cmd_" + a.cmd](None, a)
    took = a.cmd in CHANGES and take_lock(a.who, a.cmd + " " + " ".join(sys.argv[2:]), False)
    try:
        if a.cmd in ("shoot", "probe"):
            globals()["cmd_" + a.cmd](Portal(a.host), a, extra)
        else:
            globals()["cmd_" + a.cmd.replace("-", "_")](Portal(a.host), a)
    finally:
        if took:
            give_lock(a.who)


CHANGES = {"install", "launch", "stop", "shoot", "shots", "clear-shots", "probe", "sync-assets", "deploy", "put", "rm", "press"}


if __name__ == "__main__":
    main()
