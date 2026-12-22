#!/usr/bin/env python3
"""Builds game/assets/sounds/*.ogg from free recordings, and its CREDITS.md.

Every recording is CC0 or CC-BY 4.0 (no NC, ND or SA), from OpenGameArt or
Freesound, so it can be bundled in the repo and shipped; CREDITS.md gives
the attribution CC-BY asks for. The tables below say where each file came
from and what was done to it, so anyone can rebuild them or swap a source
out. (Started from the Linux trainer's tools/sounds/build_sounds.py.)

    pip install numpy py7zr
    python3 tools/sounds/build_sounds.py [--cache DIR] [--only NAME]

Needs ffmpeg (with libvorbis) on the PATH. Downloads go to the cache (default
build/sound-sources) so a rebuild doesn't fetch them again. Freesound's
sounds are fetched as the site's own high quality previews (128 kbps MP3 of
the original, no sign-in needed); the licence is the original's.

What it makes, all at the engine's 22 050 Hz (game/core/synth.h):
  bed_<biome>.ogg   a biome's ambience: one to three recordings layered, a
                    45 s stereo loop that crossfades its own end into its
                    start, every bed the same loudness (-24 LUFS). No water
                    in them: water is heard from where it is (place_*).
  place_<kind>.ogg  the place round the rider (game/core/soundscape.h): a
                    brook, a river, a waterfall, surf, a lake's lapping, wind
                    in the trees; 30 s loops at -24 LUFS
  rain_<kind>.ogg   the rain (synth.h Scene::rain): on open ground, on leaves,
                    and the trees dripping after; 45 s loops
  tyre_<kind>.ogg   the tyres on dirt, gravel, through a ford: 20 s loops
  grain_<kind>.ogg, hub_clicks.ogg
                    banks of short grains end to end, each exactly as long
                    as synth.cpp's grainSecs() says: squelches, crackles of
                    leaves, crunches of snow, the freehub's clicks
  gull_*.ogg        gulls to call now and then on the coast
  ui_*, effort_*, stage_done, obstacle   one-shot game cues, peak -3 dBFS

Only what --only names is rebuilt (or everything); CREDITS.md is always
written whole from the tables.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import urllib.parse
import urllib.request
import zipfile

import re

import numpy as np

RATE = 22050
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "game", "assets", "sounds")
OGA = "https://opengameart.org/sites/default/files/"

# Where the recordings come from. `file` is a download; `member` a file inside it.
PACKS = {
    "jc": dict(
        title="Nature Ambient Pack Vol 1", author="JC Sounds", licence="CC-BY 4.0",
        page="https://opengameart.org/content/jc-sounds-nature-ambient-pack-vol-1",
        file=OGA + "nature_ambient_pack_vol_1_-_mp3.7z"),
    "park": dict(
        title="Park ambiences", author="Thimras", licence="CC0",
        page="https://opengameart.org/content/park-ambiences", file=None),
    "crickets": dict(
        title="Crickets Ambient Noise - loopable", author="Wolfgang_", licence="CC0",
        page="https://opengameart.org/content/crickets-ambient-noise-loopable", file=OGA + "crickets_1.mp3"),
    "cicadas": dict(
        title="cicada sounds", author="syncopika", licence="CC0",
        page="https://opengameart.org/content/cicada-sounds", file=OGA + "082526-cicadasounds2_0.ogg"),
    "birds": dict(
        title="Ambient Bird Sounds", author="isaiah658", licence="CC0",
        page="https://opengameart.org/content/ambient-bird-sounds", file=OGA + "birds-isaiah658_0.ogg"),
    "morning": dict(
        title="AMB Morning Sounds (Perfect Loop)", author="Kresiek The Furry", licence="CC0",
        page="https://opengameart.org/content/amb-morning-sounds-perfect-loop", file=OGA + "amb_morning_0.ogg"),
    "vistula": dict(
        title="Sea and river wave sounds", author="RandomMind", licence="CC0",
        page="https://opengameart.org/content/sea-and-river-wave-sounds", file=OGA + "VistulaShort_0.mp3"),
    "traffic": dict(
        title="High traffic road sounds", author="IgnasD", licence="CC0",
        page="https://opengameart.org/content/high-traffic-road-sounds", file=OGA + "gatve%20Varniu_2.ogg"),
    "gulls": dict(
        title="Solo Seagull Sound Effects", author="Rango Mango", licence="CC0",
        page="https://opengameart.org/content/solo-seagull-sound-effects", file=None),
    "kenney": dict(
        title="51 UI sound effects (buttons, switches and clicks)", author="Kenney (www.kenney.nl)", licence="CC0",
        page="https://opengameart.org/content/51-ui-sound-effects-buttons-switches-and-clicks",
        file=OGA + "UI_SFX_Set.zip"),
    "robinlamb": dict(
        title="UI Sound Effects (Button Clicks, User Feedback, Notifications)", author="Robin Lamb", licence="CC0",
        page="https://opengameart.org/content/ui-sound-effects-button-clicks-user-feedback-notifications",
        file=OGA + "ui_wav.zip"),
    "thwack": dict(
        title="Thwack Sounds", author="Jordan Irwin (AntumDeluge)", licence="CC0",
        page="https://opengameart.org/content/thwack-sounds", file=OGA + "thwack-1.0.zip"),
}

# Freesound: id -> (title, author). Each is CC0; fetched as the site's own
# high quality preview (see the top).
FREESOUND = {
    757969: ("Babbling Brook 1 Batford Springs", "OllieUsher1970"),
    660251: ("River flowing.", "Tom_Kaszuba"),
    632107: ("Hidden waterfall.WAV", "BassmanJourney"),
    819351: ("WINDVege_Macclesfield Forest, Morning, Medium Wind, Trees, Recording 4_JW Audio", "JW_Audio"),
    218301: ("Bike tire on dirt road.wav", "SpliceSound"),
    524115: ("bicycle tires on dirt road or gravel", "Garuda1982"),
    342932: ("Wading in Shallow Water.wav", "ryansitz"),
    207142: ("MudSquelch.wav", "ahill86"),
    218305: ("01-20 Footsteps, sneakers on dry leaves.wav", "SpliceSound"),
    432285: ("snow footsteps (outside recording)", "Nimlos"),
    459463: ("Bicycle - rear hub ratchet clicking.wav", "jodybruchon"),
    865323: ("RAINVege_Forest.Drops On Grass,Bushes,Ferns And Leaves.Stable_EM", "newlocknew"),
    870824: ("Rain, Heavy, Falling on Leaves", "CHallSmith"),
    776093: ("AMB-Forest,Rain,Drip-7Nov2021,1945H,Porvoontie,Finland", "soundandmelodies"),
    # The animals' calls (call_*.ogg)
    181088: ("Kraehenruf.mp3", "cfrooos"),
    519591: ("Common Raven - Yellowstone National Park", "Nivatius"),
    194678: ("a buzzard call", "Jaturo"),
    238824: ("Spiekeroog Pheasant Cock 02", "the_very_Real_Horst"),
    689998: ("Pigeon, Flies Away, Flapping Wings", "Kinoton"),
    528250: ("pigeons_fly away_ wing flaps_CsG", "csaszi"),
    825293: ("Haigur-1", "inspire153"),
    875521: ("Macaw Screech", "loganzsound"),
    203593: ("barkingroedeer.wav", "raoul_slayer"),
    386985: ("Guineafowl calls isolated - South Africa", "EpicWizard"),
    751139: ("Blackbird (alarm calls)", "claraluzia"),
    725335: ("Yellow-billed chough", "Sacha.Julien"),
}
for _id, (_t, _a) in FREESOUND.items():
    PACKS["fs%d" % _id] = dict(title=_t, author=_a, licence="CC0", page="https://freesound.org/s/%d/" % _id, file=None,
                               freesound=_id)


def fs(sound_id):
    return ("fs%d" % sound_id, None)


LICENCE_URLS = {
    "CC0": "https://creativecommons.org/publicdomain/zero/1.0/",
    "CC-BY 4.0": "https://creativecommons.org/licenses/by/4.0/",
}


def jc(name):
    return ("jc", "Nature Ambient Pack Vol 1 - mp3/" + name)


def park(name):
    return ("park", OGA + name)


def gull(name):
    return ("gulls", OGA + urllib.parse.quote(name))


FOREST_CLEARING = jc("Forest Enviroments/AMB_Nature Pack Vol 1_Forest Enviroments_Forest Clearing.mp3")
FOREST_DAY = jc("Forest Enviroments/AMB_Nature Pack Vol 1_Forest Enviroments_Forest Day.mp3")
MOUNTAIN_PEAK = jc("Weather/AMB_Nature Pack Vol 1_Weather_Mountain Peak.mp3")
CANOPY = jc("Forest Enviroments/AMB_Nature Pack Vol 1_Forest Enviroments_Rainforest Canopy.mp3")
OCEAN = jc("Water Enviroments/AMB_Nature Pack Vol 1_Water Enviroments_Ocean Waves.mp3")
LAKE = jc("Water Enviroments/AMB_Nature Pack Vol 1_Water Enviroments_Peaceful Lake .mp3")

# A bed's layer: (source, start s, gain dB, high-pass Hz). Layers are each set
# to the same loudness first, so the gains are relative to the first layer.
# No water in any bed: the game plays water from where it is (place_*), so
# a stream is never heard where there is none.
BEDS = {
    "alpine": ([(FOREST_CLEARING, 10, 0, 300),
                (MOUNTAIN_PEAK, 0, -9, 0)],
               "birds in the meadow, a mountain breeze"),
    "autumn": ([(jc("Forest Enviroments/AMB_Nature Pack Vol 1_Forest Enviroments_Autumn Forest.mp3"), 0, 0, 0),
                (FOREST_DAY, 5, -6, 1200)],
               "wind in the autumn leaves, woodland birds"),
    "canyon": ([(MOUNTAIN_PEAK, 0, 0, 0),
                (("crickets", None), 0, -9, 2000)],
               "wind over high rock, crickets"),
    "winter": ([(jc("Weather/AMB_Nature Pack Vol 1_Weather_Winter Wind.mp3"), 0, 0, 0)],
               "a cold winter wind"),
    "coast": ([(park("park_ambience_wind.wav"), 60, 0, 120),
               (("birds", None), 0, -10, 1000)],
              "a sea breeze over the fields, birds (the surf and the gulls are added in the game)"),
    "tuscany": ([(jc("Weather/AMB_Nature Pack Vol 1_Weather_Summer Evening.mp3"), 0, 0, 0),
                 (("cicadas", None), 0, -4, 2500)],
                "a warm summer evening, cicadas"),
    "moor": ([(park("park_ambience_wind.wav"), 20, 0, 120),
              (park("park_ambience_birds.wav"), 60, -8, 1000)],
             "open wind, distant birds"),
    "dunes": ([(park("park_ambience_wind.wav"), 40, 0, 120),
               (FOREST_CLEARING, 30, -7, 1200)],
              "the Schoorl dunes: a sea wind through the pines and over the open dune, birds in the woods"),
    "volcano": ([(FOREST_DAY, 40, 0, 250),
                 (park("park_ambience_wind.wav"), 90, -8, 120),
                 (FOREST_CLEARING, 10, -7, 1200)],
                "Rotorua: wind high in the redwoods, forest birds"),
    "rainforest": ([(CANOPY, 0, 0, 0)],
                   "the rainforest canopy"),
    "savanna": ([(park("park_ambience_wind.wav"), 120, 0, 120),
                 (("crickets", None), 0, -6, 2000),
                 (("birds", None), 0, -8, 1000)],
                "warm wind in dry grass, insects, birds"),
    "fjord": ([(MOUNTAIN_PEAK, 30, 0, 150),
               (FOREST_CLEARING, 40, -8, 1200)],
              "wind down the mountainsides, birds in the birches (the water is added in the game)"),
    "provence": ([(("cicadas", None), 0, 0, 2500),
                  (("morning", None), 0, -8, 600)],
                 "loud cicadas in the heat, birds"),
    "sakura": ([(FOREST_CLEARING, 30, 0, 600),
                (("morning", None), 0, -6, 600)],
               "birds in the blossom (the river is added in the game)"),
    "coastpath": ([(park("park_ambience_wind.wav"), 150, 0, 120),
                   (park("park_ambience_birds.wav"), 30, -12, 1000)],
                  "a sea wind over the cliff tops (the surf, skylarks and choughs are added in the game)"),
    "spring": ([(FOREST_DAY, 20, 0, 250),
                (("morning", None), 0, -4, 600),
                (FOREST_CLEARING, 40, -5, 1200)],
               "a spring wood full of birdsong"),
    "neon": ([(("traffic", None), 0, 0, 0)],
             "city traffic"),
}
BED_SECS, FADE_SECS, BED_LUFS = 45.0, 3.0, -24.0

# Loops: (source, start s, length s, high-pass Hz, notches [Hz], loudness LUFS, what).
LOOPS = {
    "place_brook": ((fs(757969), 2, 34, 120, [], -24), "a brook babbling over stones (Batford Springs, Hertfordshire)"),
    "place_river": ((fs(660251), 2, 34, 60, [], -24), "a river running fast"),
    "place_falls": ((fs(632107), 4, 34, 40, [], -24), "a waterfall into its pool (the Scottish Borders)"),
    "place_surf": ((OCEAN, 0, 34, 40, [], -24), "waves breaking on the shore"),
    "place_lake": ((LAKE, 0, 34, 60, [], -24), "still water lapping at the edge"),
    "place_trees": ((fs(819351), 12, 34, 150, [], -24), "wind through the trees (Macclesfield Forest)"),
    "rain_open": ((fs(865323), 10, 47, 250, [], -24), "steady rain on grass and ferns"),
    "rain_leaves": ((fs(870824), 100, 47, 150, [], -24), "heavy rain falling on leaves"),
    "rain_drips": ((fs(776093), 19, 47, 300, [], -28), "a wet forest dripping (Finland)"),
    "tyre_dirt": ((fs(218301), 2.0, 19, 60, [], -22), "a tyre on a dirt road"),
    "tyre_gravel": ((fs(524115), 2, 34, 60, [7278], -22), "tyres on gravel"),
    "tyre_ford": ((fs(342932), 0, 23, 120, [], -22), "wading through shallow water: a ford's splashing"),
}
LOOP_FADE = 2.0
# Peaks held lower than the rest: the drops nearest the microphone would jump out.
LOOP_CEILING = {"rain_leaves": 0.4, "rain_drips": 0.4}

# Grain banks: (source, grain s, how many, high-pass Hz, what). Each grain
# starts just before an onset found in the recording, the strongest first,
# and is levelled to the others.
GRAINS = {
    "grain_mud": ((fs(207142), 0.36, 16, 60), "squelches in deep mud"),
    "grain_leaves": ((fs(218305), 0.12, 32, 200), "crackles of dry leaves"),
    "grain_snow": ((fs(432285), 0.16, 24, 150), "crunches of snow"),
    "hub_clicks": ((fs(459463), 0.03, 24, 400), "a freehub's pawls clicking, one click each"),
}

# One-shots: (source, start, length, fade out, notes).
SHOTS = {
    "gull_1": ((gull("Seagull Ambient 1.wav"), 0, 0, 0), "a gull"),
    "gull_2": ((gull("Seagull Ambient 3.wav"), 0, 0, 0), "a gull"),
    "gull_3": ((gull("Seagull Ambient 5.wav"), 0, 0, 0), "a gull"),
    "ui_move": ((("kenney", "rollover2.wav"), 0, 0, 0), "menu cursor move"),
    "ui_toggle": ((("kenney", "click2.wav"), 0, 0, 0), "a value changed"),
    "ui_select": ((("kenney", "click3.wav"), 0, 0, 0), "select"),
    "ui_back": ((("kenney", "switch30.wav"), 0, 0, 0), "back"),
    "effort_start": ((("robinlamb", "ui_wav/Ding.wav"), 0, 0, 0), "an effort starts"),
    "effort_end": ((("robinlamb", "ui_wav/ding_deep.wav"), 0, 0, 0), "an effort ends: recover"),
    "stage_done": ((("robinlamb", "ui_wav/chimes.wav"), 0, 0, 0), "on to the next stage"),
}
# The animals the rider sees (game/core/fauna.cpp), each heard from where it
# is: (source, start s, length s, high-pass Hz, what). Mono, levelled to
# CALL_LUFS, faded in and out; the game pans and fades them by distance.
CALLS = {
    "call_crow": ((fs(181088), 11.0, 3.0, 300), "a carrion crow cawing (Germany)"),
    "call_raven": ((fs(519591), 3.8, 3.0, 200), "a common raven croaking (Yellowstone)"),
    "call_buzzard": ((fs(194678), 1.5, 1.6, 500), "a buzzard's mewing call"),
    "call_pheasant": ((fs(238824), 11.6, 1.6, 300), "a cock pheasant's call and wing whirr"),
    "call_wings": ((fs(689998), 0.4, 2.4, 150), "a pigeon clattering up and away"),
    "call_wings2": ((fs(528250), 0.0, 3.4, 150), "pigeons flying off, wing flaps"),
    "call_heron": ((fs(825293), 5.4, 1.4, 200), "a grey heron's harsh call (Estonia)"),
    "call_macaw": ((fs(875521), 0.0, 2.8, 300), "a macaw screeching"),
    "call_roedeer": ((fs(203593), 3.0, 1.4, 300), "a roe deer barking"),
    "call_guineafowl": ((fs(386985), 0.9, 1.3, 300), "helmeted guineafowl's alarm chatter (South Africa)"),
    "call_blackbird": ((fs(751139), 0.0, 2.5, 800), "a blackbird's alarm chinks"),
    "call_chough": ((fs(725335), 0.0, 2.7, 400), "an Alpine (yellow-billed) chough calling"),
}
CALL_LUFS, CALL_FADE = -20.0, 0.08

# Both wheels over a root or a log: two knocks 0.16 s apart, the back one softer.
OBSTACLE = [(("thwack", "PCM/thwack-02.wav"), 0.0, 0), (("thwack", "PCM/thwack-03.wav"), 0.16, -3)]


def run(cmd, **kw):
    return subprocess.run(cmd, check=True, capture_output=True, **kw)


class Sources:
    def __init__(self, cache):
        self.cache = cache
        os.makedirs(cache, exist_ok=True)

    def fetch(self, url):
        path = os.path.join(self.cache, urllib.parse.unquote(url.rsplit("/", 1)[1]))
        if not os.path.exists(path):
            print("  downloading", url)
            req = urllib.request.Request(url, headers={"User-Agent": "trailhead sound build"})
            with urllib.request.urlopen(req, timeout=120) as r, open(path + ".part", "wb") as f:
                shutil.copyfileobj(r, f)
            os.replace(path + ".part", path)
        return path

    def freesound(self, sound_id):
        path = os.path.join(self.cache, "freesound-%d.mp3" % sound_id)
        if not os.path.exists(path):
            req = urllib.request.Request("https://freesound.org/s/%d/" % sound_id,
                                         headers={"User-Agent": "trailhead sound build"})
            with urllib.request.urlopen(req, timeout=60) as r:
                page = r.read().decode("utf-8", "replace")
            m = re.search(r"https://cdn\.freesound\.org/previews/[^\"]*-hq\.mp3", page)
            if not m:
                raise SystemExit("no preview found for freesound %d" % sound_id)
            got = self.fetch(m.group(0))
            os.replace(got, path)
        return path

    def path(self, src):
        pack, member = src
        info = PACKS[pack]
        if info.get("freesound"):  # the preview linked from the sound's page
            return self.freesound(info["freesound"])
        if info["file"] is None:  # a page of single files: member is the URL
            return self.fetch(member)
        got = self.fetch(info["file"])
        if member is None:
            return got
        out = os.path.join(self.cache, pack, member)
        if not os.path.exists(out):
            os.makedirs(os.path.join(self.cache, pack), exist_ok=True)
            if got.endswith(".zip"):
                with zipfile.ZipFile(got) as z:
                    z.extract(member, os.path.join(self.cache, pack))
            else:
                import py7zr
                with py7zr.SevenZipFile(got) as z:
                    z.extract(path=os.path.join(self.cache, pack), targets=[member])
        return out

    def load(self, src, start=0.0, secs=None):
        """Stereo float32 at RATE, shape (n, 2). A mono recording is made
        stereo from itself 7 s apart, so the two sides aren't the same."""
        p = self.path(src)
        cmd = ["ffmpeg", "-nostdin", "-v", "error", "-i", p, "-af", "aresample=resampler=soxr", "-ar", str(RATE), "-f", "f32le", "-"]
        info = json.loads(run(["ffprobe", "-v", "error", "-show_entries", "stream=channels", "-of", "json", p]).stdout)
        ch = info["streams"][0]["channels"]
        raw = np.frombuffer(run(cmd).stdout, dtype=np.float32).reshape(-1, ch)
        if ch == 1:
            m = raw[:, 0]
            off = min(7 * RATE, len(m) // 3)
            x = np.stack([m, np.roll(m, -off)], axis=1)
        else:
            x = raw[:, :2]
        a = int(start * RATE)
        x = x[a:] if secs is None else x[a:a + int(secs * RATE)]
        return np.ascontiguousarray(x, dtype=np.float32)


def highpass_fft(x, hz):
    """A brick-ish high-pass in the frequency domain with a soft shoulder."""
    if hz <= 0:
        return x
    X = np.fft.rfft(x, axis=0)
    f = np.fft.rfftfreq(len(x), 1 / RATE)
    g = np.clip((f - hz * 0.5) / (hz * 0.5), 0, 1) ** 2
    return np.fft.irfft(X * g[:, None], n=len(x), axis=0).astype(np.float32)


def loudness(x):
    """Integrated loudness (LUFS) by ffmpeg's EBU R128 meter."""
    with tempfile.NamedTemporaryFile(suffix=".f32") as t:
        t.write(np.ascontiguousarray(x, dtype=np.float32).tobytes())
        t.flush()
        r = subprocess.run(["ffmpeg", "-nostdin", "-hide_banner", "-nostats", "-f", "f32le", "-ar", str(RATE), "-ac", "2",
                            "-i", t.name, "-af", "ebur128", "-f", "null", "-"], capture_output=True, text=True)
    lines = [l for l in r.stderr.splitlines() if l.strip().startswith("I:")]
    return float(lines[-1].split()[1])


def gain_to(x, lufs):
    return x * np.float32(10 ** ((lufs - loudness(x)) / 20))


def tile(x, n):
    """`x` repeated to n frames, each join crossfaded over a second."""
    if len(x) >= n:
        return x[:n]
    f = min(RATE, len(x) // 4)
    loop = seamless(x, len(x) - f, f / RATE)
    reps = int(np.ceil(n / len(loop)))
    return np.tile(loop, (reps, 1))[:n]


def seamless(x, n, fade):
    """n frames of x that loop: the `fade` seconds after them are crossfaded
    (equal power) over the start, so the end runs on into the start."""
    f = int(fade * RATE)
    assert len(x) >= n + f, "recording too short for the loop"
    out = x[:n].copy()
    t = (np.arange(f, dtype=np.float32) + 0.5) / f
    fin, fout = np.sin(t * np.pi / 2)[:, None], np.cos(t * np.pi / 2)[:, None]
    out[:f] = x[:f] * fin + x[n:n + f] * fout
    return out


def limit(x, ceiling=0.89):
    """Keep peaks under the ceiling with a soft knee, rather than clipping."""
    p = float(np.abs(x).max())
    if p <= ceiling:
        return x
    k = 0.7 * ceiling
    s = np.sign(x)
    a = np.abs(x)
    over = a > k
    a[over] = k + (ceiling - k) * np.tanh((a[over] - k) / (ceiling - k))
    return s * a


def write_ogg(name, x, quality):
    path = os.path.join(OUT, name + ".ogg")
    with tempfile.NamedTemporaryFile(suffix=".f32") as t:
        t.write(np.ascontiguousarray(x, dtype=np.float32).tobytes())
        t.flush()
        run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "f32le", "-ar", str(RATE), "-ac", "2", "-i", t.name,
             "-c:a", "libvorbis", "-q:a", str(quality), "-map_metadata", "-1", path])
    return path



def bandstop_fft(x, hzs, width=60.0):
    """Take out narrow tones (a recorder's whine) in the frequency domain."""
    if not hzs:
        return x
    X = np.fft.rfft(x, axis=0)
    f = np.fft.rfftfreq(len(x), 1 / RATE)
    g = np.ones_like(f)
    for hz in hzs:
        g *= 1 - np.exp(-(((f - hz) / width) ** 2))
    return np.fft.irfft(X * g[:, None], n=len(x), axis=0).astype(np.float32)


def onsets(x, n, gap):
    """The n strongest onsets in x (frames), at least `gap` frames apart."""
    m = np.abs(x).mean(axis=1)
    hop = 64
    env = np.array([m[i:i + hop].mean() for i in range(0, len(m) - hop, hop)])
    rise = np.maximum(0, np.diff(env, prepend=env[0]))
    order = np.argsort(rise)[::-1]
    picked = []
    for k in order:
        at = int(k * hop)
        if all(abs(at - p) >= gap for p in picked):
            picked.append(at)
        if len(picked) >= n:
            break
    return sorted(picked)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default=os.path.join(ROOT, "build", "sound-sources"))
    ap.add_argument("--only", help="build just these (comma separated, e.g. bed_alpine,place_brook)")
    args = ap.parse_args()
    src = Sources(args.cache)
    os.makedirs(OUT, exist_ok=True)
    only = set(args.only.split(",")) if args.only else None
    made = []  # (file, what, [(pack, member)], changes)

    def want(name):
        return only is None or name in only

    n = int(BED_SECS * RATE)
    for biome, (layers, what) in BEDS.items():
        name = "bed_" + biome
        made.append((name + ".ogg", what, [s for s, _, _, _ in layers],
                     "layered (" + "; ".join(f"from {a} s, {d:+d} dB, high-passed {h} Hz" for _, a, d, h in layers) +
                     "), looped (45 s, 3 s crossfade), -24 LUFS, 22.05 kHz"))
        if not want(name):
            continue
        print(name)
        mix = np.zeros((n + int(FADE_SECS * RATE), 2), dtype=np.float32)
        for s, start, db, hp in layers:
            x = src.load(s, start)
            x = tile(x, len(mix))
            x = highpass_fft(x, hp)
            x = gain_to(x, -24.0) * np.float32(10 ** (db / 20))
            mix += x
        bed = seamless(mix, n, FADE_SECS)
        bed = limit(gain_to(bed, BED_LUFS))
        write_ogg(name, bed, 2)

    for name, ((s, start, secs, hp, notches, lufs), what) in LOOPS.items():
        made.append((name + ".ogg", what, [s],
                     f"from {start} s, high-passed {hp} Hz" + (", the recorder's tone at " + ", ".join(f"{h} Hz" for h in notches) + " taken out" if notches else "") +
                     f", looped ({secs - LOOP_FADE:g} s, {LOOP_FADE:g} s crossfade), {lufs} LUFS, 22.05 kHz"))
        if not want(name):
            continue
        print(name)
        x = src.load(s, start, secs)
        x = bandstop_fft(highpass_fft(x, hp), notches)
        x = seamless(x, len(x) - int(LOOP_FADE * RATE), LOOP_FADE)
        x = limit(gain_to(x, lufs), LOOP_CEILING.get(name, 0.89))
        write_ogg(name, x, 2)

    for name, ((s, secs, count, hp), what) in GRAINS.items():
        made.append((name + ".ogg", what, [s],
                     f"high-passed {hp} Hz, the {count} strongest onsets cut {secs * 1000:g} ms long each from 5 ms before, levelled, faded out, end to end, mono, 22.05 kHz"))
        if not want(name):
            continue
        print(name)
        x = highpass_fft(src.load(s), hp)
        x = np.repeat(x[:, :1], 2, axis=1)  # one side: a grain is one moment (load() offsets a mono file's two)
        g = int(round(secs * RATE))
        pre = int(0.005 * RATE)
        bank = []
        for at in onsets(x, count, g + pre):
            a = max(0, at - pre)
            y = x[a:a + g].copy()
            if len(y) < g:
                continue
            fade = np.linspace(1, 0, g // 3, dtype=np.float32)[:, None] ** 2
            y[-len(fade):] *= fade
            y[:16] *= np.linspace(0, 1, 16, dtype=np.float32)[:, None]
            rms = float(np.sqrt((y ** 2).mean())) + 1e-9
            bank.append(y * np.float32(0.12 / rms))
        y = np.concatenate(bank)
        y = limit(y * np.float32(min(1.0, 0.85 / max(1e-6, float(np.abs(y).max())))))
        write_ogg(name, y, 4)
        print(f"  {len(bank)} grains")

    for name, ((s, start, secs, fade), what) in SHOTS.items():
        made.append((name + ".ogg", what, [s], "trimmed, peak -3 dBFS, 22.05 kHz" + (", faded out" if fade else "")))
        if not want(name):
            continue
        print(name)
        x = src.load(s, start, secs or None)
        a = np.abs(x).max(axis=1)
        on = np.where(a > 0.01 * a.max())[0]
        x = x[max(0, on[0] - 32):on[-1] + int(0.05 * RATE)].copy()
        if fade:
            f = int(fade * RATE)
            x[-f:] *= np.linspace(1, 0, f, dtype=np.float32)[:, None] ** 2
        x = x * np.float32(0.707 / np.abs(x).max())
        write_ogg(name, x, 3)

    for name, ((s, start, secs, hp), what) in CALLS.items():
        made.append((name + ".ogg", what, [s], f"from {start} s, {secs} s, high-passed {hp} Hz, mono, faded in and out, {CALL_LUFS:g} LUFS, 22.05 kHz"))
        if not want(name):
            continue
        print(name)
        x = highpass_fft(src.load(s, start, secs), hp)
        x = np.repeat(x.mean(axis=1, keepdims=True), 2, axis=1)
        f = int(CALL_FADE * RATE)
        x[:f] *= np.linspace(0, 1, f, dtype=np.float32)[:, None]
        x[-f:] *= np.linspace(1, 0, f, dtype=np.float32)[:, None] ** 2
        x = limit(gain_to(x, CALL_LUFS))
        write_ogg(name, x, 3)

    made.append(("obstacle.ogg", "both wheels knocking over a root", [s for s, _, _ in OBSTACLE],
                 "two knocks layered 0.16 s apart, peak -3 dBFS, 22.05 kHz"))
    if want("obstacle"):
        print("obstacle")
        parts = [(src.load(s), t, db) for s, t, db in OBSTACLE]
        length = max(int(t * RATE) + len(x) for x, t, _ in parts)
        x = np.zeros((length, 2), dtype=np.float32)
        for p, t, db in parts:
            p = p / np.abs(p).max() * np.float32(10 ** (db / 20))
            x[int(t * RATE):int(t * RATE) + len(p)] += p
        x = x * np.float32(0.707 / np.abs(x).max())
        write_ogg("obstacle", x, 3)

    write_credits(made)


def write_credits(made):
    lines = [
        "# Sound credits",
        "",
        "The game's recorded sounds, and where they came from. Every one is free to",
        "bundle and ship: CC0 (no conditions) or CC-BY 4.0 (credit the author, as",
        "here). None are non-commercial, no-derivatives or share-alike. They were cut,",
        "layered, looped and levelled by `tools/sounds/build_sounds.py`, which",
        "rebuilds them from the sources below. Freesound's are its high quality",
        "previews of the CC0 originals. Anything not listed is made in code",
        "(`game/core/synth.cpp`).",
        "",
        "## Sources",
        "",
        "| Source | Author | Licence |",
        "|---|---|---|",
    ]
    packs = []
    for _, _, used, _ in made:
        for pack, _ in used:
            if pack not in packs:
                packs.append(pack)
    for p in packs:
        i = PACKS[p]
        lines.append(f"| [{i['title']}]({i['page']}) | {i['author']} | [{i['licence']}]({LICENCE_URLS[i['licence']]}) |")
    lines += ["", "## Files", "", "| File | What | From | Changes |", "|---|---|---|---|"]
    for f, what, used, changes in made:
        froms = []
        for pack, member in used:
            info = PACKS[pack]
            if info.get("freesound"):
                m = info["title"]
            else:
                m = member.rsplit("/", 1)[-1] if member else info["file"].rsplit("/", 1)[-1]
            froms.append(f"{info['author']}, {urllib.parse.unquote(m)} ({info['licence']})")
        lines.append(f"| `{f}` | {what} | {'; '.join(froms)} | {changes} |")
    with open(os.path.join(OUT, "CREDITS.md"), "w") as fh:
        fh.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    sys.exit(main())
