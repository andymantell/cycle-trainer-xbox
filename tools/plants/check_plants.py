# check_plants.py - verifies the plant .glb files written by build_plants.py, build_broadleaf.py, build_autumn.py,
# build_more.py, build_japan.py, build_tropic.py, build_wild.py, build_waterside.py, build_last.py, build_provence.py, build_coast.py, build_savanna.py, build_spring.py, build_woodfloor.py, build_lapgear.py, build_rotorua.py, build_schoorl.py, build_oak.py, build_woodtrees.py, build_rotorua_trees.py, build_alpine_trees.py, build_fjord_trees.py, build_lapland_trees.py, build_dunes_trees.py and build_sakura_trees.py, and the houses written by
# tools/buildings/build_buildings.py and build_coast_buildings.py (textured the same way).
#
# Run:  python3 -I tools/plants/check_plants.py
#
# For each model it parses the GLB JSON chunk and checks: one mesh / one primitive, attributes exactly
# POSITION + NORMAL + TEXCOORD_0, triangles within budget, material "plant:<atlas>", no images /
# textures / skins / animations, no node transform, base at y = 0, UVs inside [0,1], unit normals,
# baseColorFactor == mean linear colour of the opaque albedo texels, and that the four 1024x1024
# atlas maps exist. The temperate plants must also keep the size of the plain models they replaced
# (within 15%) and stay at least 3x heavier than their _far twins. Exits non-zero on any failure.
import json
import os
import struct
import sys

import numpy as np
from PIL import Image

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
OUT = os.path.join(ROOT, "game", "assets", "plants")
MODEL_DIR = os.path.join(ROOT, "game", "assets", "models")  # the .glb files go with the other models
TEX = os.path.join(OUT, "textures")
MODELS = {"cactus_0": ("cactus", 500), "cactus_1": ("cactus", 500), "scrub_0": ("scrub", 350),
          "scrub_1": ("scrub", 350), "drygrass_0": ("drygrass", 48), "drygrass_1": ("drygrass", 48),
          "pine_0": ("pine", 900), "pine_1": ("pine", 900), "pine_2": ("pine", 900),
          "flowers_0": ("flowers", 240), "flowers_1": ("flowers", 240), "bush_0": ("bush", 240), "bush_1": ("bush", 240),
          "tuft_0": ("grass", 80), "tuft_1": ("grass", 80), "fern_0": ("fern", 120), "fern_1": ("fern", 120),
          # tools/plants/build_broadleaf.py
          "tree_0": ("broadleaf", 1200), "tree_1": ("broadleaf", 1200), "tree_2": ("broadleaf", 1200),
          "birch_0": ("birch", 1200), "birch_1": ("birch", 1200),
          "birch_2": ("birchgreen", 1200), "birch_3": ("birchgreen", 1200),
          # tools/plants/build_autumn.py
          "autumn_0": ("autumn", 1200), "autumn_1": ("autumn", 1200), "autumn_2": ("autumn", 1200), "autumn_3": ("autumn", 1200),
          "bracken_0": ("wayside", 120), "bracken_1": ("wayside", 120), "lupin_0": ("wayside", 150), "lupin_1": ("wayside", 150),
          # tools/plants/build_more.py
          "sakura_0": ("sakura", 228), "sakura_1": ("sakura", 228), "sakura_2": ("sakura", 228),
          "heather_0": ("heather", 120), "heather_1": ("heather", 120),
          "cypress_0": ("med", 240), "cypress_1": ("med", 240), "olive_0": ("med", 500), "olive_1": ("med", 500),
          "stonepine_0": ("med", 500), "stonepine_1": ("med", 500),
          # tools/plants/build_japan.py
          "bamboo_0": ("japan", 180), "bamboo_1": ("japan", 160),
          "cedar_0": ("japan", 240), "cedar_1": ("japan", 240),
          # tools/plants/build_tropic.py
          "palm_0": ("tropic", 184), "palm_1": ("tropic", 184), "datepalm_0": ("tropic", 210), "datepalm_1": ("tropic", 210),
          "treefern_0": ("tropic", 200), "treefern_1": ("tropic", 200), "junglefern_0": ("tropic", 90), "junglefern_1": ("tropic", 90),
          # tools/plants/build_wild.py
          "acacia_0": ("savanna", 228), "acacia_1": ("savanna", 192), "acacia_2": ("savanna", 228), "baobab": ("savanna", 362),
          "savgrass_0": ("savanna", 42), "savgrass_1": ("savanna", 48),
          "jungle_0": ("jungle", 250), "jungle_1": ("jungle", 250), "jungle_2": ("jungle", 250), "kapok_0": ("jungle", 330), "kapok_1": ("jungle", 330),
          # tools/plants/build_waterside.py
          "reeds_0": ("waterside", 120), "reeds_1": ("waterside", 120), "sedge_0": ("waterside", 80), "sedge_1": ("waterside", 80),
          "cattail_0": ("waterside", 120),
          # tools/plants/build_last.py
          "snowpine_0": ("snowpine", 144), "snowpine_1": ("snowpine", 144), "snowpine_2": ("snowpine", 176),
          "hawthorn_0": ("hedge", 194), "hawthorn_1": ("hedge", 194), "hibiscus_0": ("hedge", 60), "hibiscus_1": ("hedge", 60),
          "marram": ("meadow", 48), "dunegrass_0": ("meadow", 39), "dunegrass_1": ("meadow", 45), "poppy_0": ("meadow", 60), "poppy_1": ("meadow", 60),
          "toadstool": ("meadow", 116),
          # tools/plants/build_provence.py: 6.4 m of a row each
          "lavender": ("provence", 200), "lavender_far": ("provence", 40), "lavender_end": ("provence", 200), "vines": ("provence", 366),
          # tools/plants/build_rainforest.py
          "heliconia_0": ("rainforest", 200), "heliconia_1": ("rainforest", 230), "bigleaf_0": ("rainforest", 220), "bigleaf_1": ("rainforest", 120),
          "seedlings_0": ("rainforest", 60), "rfpalm_0": ("rainforest", 200), "rfpalm_1": ("rainforest", 270), "liana_0": ("rainforest", 620),
          "liana_1": ("rainforest", 620), "rfgiant_0": ("rainforest", 1000),  # (rflog_0/1 lie a little under y = 0: its own check covers them)
          # tools/buildings/build_buildings.py: the houses, an atlas each
          "chalet": ("chalet", 2500), "adobe": ("adobe", 2500), "cabin": ("cabin", 2500), "rondavel": ("rondavel", 2500),
          # ... the stone cottage and its variants, each with a "_mid" twin (their walls run on 0.8 m below y = 0: FOOTED)
          "cottage": ("cottage", 8000), "cottage_spring": ("cottage_spring", 8000), "cottage_white": ("cottage_white", 8000),
          "cottage_mid": ("cottage", 1500), "cottage_spring_mid": ("cottage_spring", 1500), "cottage_white_mid": ("cottage_white", 1500),
          # ... and the four plans of each paint (cottage_<k>: the cottage, a long low one, a pair, a two-storey one), on the paint's atlas
          **{"%s_%d%s" % (p, k, t): (p, 1500 if t else 8000) for p in ("cottage", "cottage_spring", "cottage_white") for k in (1, 2, 3) for t in ("", "_mid")},
          # tools/buildings/build_north.py, build_med.py, build_japan.py: the croft, fjord houses, Tuscan farmhouse, mas and minka (FOOTED)
          "croft": ("croft", 8000), "croft_mid": ("croft", 1500),
          "fjordhouse_0": ("fjordhouse_0", 8000), "fjordhouse_0_mid": ("fjordhouse_0", 1500),
          "fjordhouse_1": ("fjordhouse_1", 8000), "fjordhouse_1_mid": ("fjordhouse_1", 1500),
          "fjordhouse_2": ("fjordhouse_2", 8000), "fjordhouse_2_mid": ("fjordhouse_2", 1500),
          "farmhouse": ("farmhouse", 8000), "farmhouse_mid": ("farmhouse", 1500),
          "mas_0": ("mas_0", 8000), "mas_0_mid": ("mas_0", 1500),
          "mas_1": ("mas_1", 8000), "mas_1_mid": ("mas_1", 1500),
          "minka_0": ("minka_0", 8000), "minka_0_mid": ("minka_0", 1500),
          "minka_1": ("minka_1", 8000), "minka_1_mid": ("minka_1", 1500),
          # ... and their further plans, each on an existing atlas
          **{"%s%s" % (n, t): (a, 1500 if t else 8000) for n, a in (("croft_1", "croft"), ("croft_2", "croft"), ("croft_3", "croft"), ("fjordhouse_3", "fjordhouse_0"),
                                                                    ("farmhouse_1", "farmhouse"), ("farmhouse_2", "farmhouse"), ("farmhouse_3", "farmhouse"),
                                                                    ("mas_2", "mas_0"), ("mas_3", "mas_1"), ("minka_2", "minka_0"), ("minka_3", "minka_1"),
                                                                    ("villa", "villa"), ("villa_1", "villa"), ("villa_2", "villa"), ("dunehouse", "dunehouse"), ("dunehouse_1", "dunehouse"), ("dunehouse_2", "dunehouse")) for t in ("", "_mid")},
          # build_seaside.py, build_shrine.py: the landmarks (no _mid twins but the longhouse's)
          "lighthouse": ("seaside", 8000), **{"beachhut_%d" % k: ("seaside", 1500) for k in range(4)},
          "pagoda": ("shrine", 8000), "temple": ("shrine", 8000), "longhouse": ("longhouse", 8000), "longhouse_mid": ("longhouse", 1500),
          # tools/plants/build_coast.py
          "gorse_0": ("coast", 150), "gorse_1": ("coast", 150), "thrift_0": ("coast", 40), "thrift_1": ("coast", 40),
          # tools/plants/build_savanna.py
          "thornbush_0": ("bushland", 190), "thornbush_1": ("bushland", 190), "whistling_0": ("bushland", 230), "whistling_1": ("bushland", 230),
          "euphorbia_0": ("bushland", 400), "fevertree_0": ("bushland", 520), "redoat_0": ("bushland", 30), "redoat_1": ("bushland", 30),
          "sansevieria_0": ("bushland", 30), "termite_1": ("bushland", 260), "termite_2": ("bushland", 260),
          # tools/plants/build_spring.py
          "spring_0": ("spring", 1200), "spring_1": ("spring", 1200), "spring_2": ("spring", 1200), "spring_3": ("spring", 1200),
          "mayblossom_0": ("spring", 160), "mayblossom_1": ("spring", 160), "bluebell_0": ("spring", 80), "bluebell_1": ("spring", 80),
          "ramsons_0": ("spring", 48), "ramsons_1": ("spring", 48), "cowparsley_0": ("spring", 48), "cowparsley_1": ("spring", 48),
          # tools/plants/build_woodfloor.py: the woodland floor (the litter, branches and logs lie a little under y = 0: SUNK)
          "litter_0": ("woodfloor", 24), "litter_1": ("woodfloor", 24), "litter_2": ("woodfloor", 24), "litter_3": ("woodfloor", 24),
          "litter_4": ("woodfloor", 24), "branch_0": ("woodfloor", 180), "branch_1": ("woodfloor", 180), "branch_2": ("woodfloor", 180),
          "deadlog_0": ("woodfloor", 480), "deadlog_1": ("woodfloor", 480), "malefern_0": ("woodfloor", 200), "malefern_1": ("woodfloor", 200),
          "fungi_0": ("woodfloor", 100),
          # (and its stump, sawn log and the trail's roots and log pile, likewise SUNK)
          "stump": ("woodfloor", 400), "log": ("woodfloor", 500), "obst_roots": ("woodfloor", 1500), "obst_logs": ("woodfloor", 1500),
          # tools/plants/build_deadwood.py: fallen trunks and an old stump from scans (their full detail is in .patches files)
          "fallen_0": ("deadwood", 2600), "fallen_1": ("deadwood2", 2600), "oldstump_0": ("deadwood2", 2600),
          "trailroots_0": ("deadwood3", 2600),
          # tools/plants/build_boles.py: the trees' lower trunks (their full detail is in .patches files; their v lies an atlas higher)
          **{"%sbole_%d" % (sp, k): (sp, 2600) for sp in ("oak", "oakau", "beech", "beechau", "hornbeam", "hornbeamau", "maple", "mapleau", "sequoia", "radiata", "spruce", "larch", "sugi",
                                                          "nordpine", "corsican", "olivetree", "ccypress", "umbrella", "yoshino", "tortilis", "osteo", "edulis") for k in range(3)},
          **{n: (n.split("bole")[0], 2600) for n in ("gavilanbole_0", "gavilanbole_1", "virolabole_0", "ceibabole_0", "ceibabole_1", "almendrobole_0")},
          **{"dunescotsbole_%d" % k: ("nordpine", 2600) for k in range(3)},
          # tools/plants/build_lapgear.py: what stands along the Lapland trails (one opaque atlas; far twins checked by its own check)
          "laavu_0": ("lapgear", 3000), "trailpole_0": ("lapgear", 48), "trailsign_0": ("lapgear", 170),
          "woodpile_0": ("lapgear", 320),
          # tools/plants/build_lapland.py: the Winter stage as Finnish Lapland
          "lapspruce_0": ("lapland", 200), "lapspruce_1": ("lapland", 260), "lapspruce_2": ("lapland", 320),
          "tykky_0": ("lapland", 280), "tykky_1": ("lapland", 420), "tykky_2": ("lapland", 440),
          "lappine_0": ("lapland", 620), "lappine_1": ("lapland", 700), "fellbirch_0": ("lapland", 900), "fellbirch_1": ("lapland", 1200),
          "kelo_0": ("lapland", 420), "twigs_0": ("lapland", 28), "twigs_1": ("lapland", 32), "buried_0": ("lapland", 130), "buried_1": ("lapland", 130),
          # tools/plants/build_rotorua.py: the Volcano stage as Rotorua (the Redwoods and the geothermal ground beside them)
          "redwood_0": ("rotorua", 1400), "redwood_1": ("rotorua", 1400), "redwood_2": ("rotorua", 1400),
          "radpine_0": ("rotorua", 1000), "radpine_1": ("rotorua", 1000), "ponga_0": ("rotorua", 450), "ponga_1": ("rotorua", 450),
          "wheki_0": ("rotorua", 450), "mamaku_0": ("rotorua", 500), "kanuka_0": ("rotorua", 900), "kanuka_1": ("rotorua", 900),
          "geokanuka_0": ("rotorua", 260), "geokanuka_1": ("rotorua", 260), "crownfern_0": ("rotorua", 140), "crownfern_1": ("rotorua", 140),
          "tanglefern_0": ("rotorua", 160), "mudpot_0": ("rotorua", 300), "mudpot_1": ("rotorua", 300),
          # tools/plants/build_schoorl.py: the Dunes stage as the Schoorlse Duinen (pine woods, heath, scrub, blowouts)
          "blackpine_0": ("schoorl", 1400), "blackpine_1": ("schoorl", 1400), "blackpine_2": ("schoorl", 1400),
          "scotspine_0": ("schoorl", 900), "scotspine_1": ("schoorl", 900), "deadpine_0": ("schoorl", 420), "deadpine_1": ("schoorl", 420),
          "youngpine_0": ("schoorl", 160), "youngpine_1": ("schoorl", 160), "seabuckthorn_0": ("schoorl", 300), "seabuckthorn_1": ("schoorl", 300),
          "creepwillow_0": ("schoorl", 140), "crowberry_0": ("schoorl", 140), "crowberry_1": ("schoorl", 140),
          "rootplate_0": ("schoorl", 450), "rootplate_1": ("schoorl", 450),
          # tools/buildings/build_coast_buildings.py: the Cornish engine house and hedge, one atlas between them
          "enginehouse": ("cornish", 2500), "cornish_hedge": ("cornish", 260),
          # tools/plants/build_oak.py: woodland oaks at their real size (19-21 m), each with a _mid and a _far twin
          "oak_0": ("oak", 4500), "oak_1": ("oak", 4500), "oak_2": ("oak", 4500),
          "oak_0_mid": ("oak", 1200), "oak_1_mid": ("oak", 1200), "oak_2_mid": ("oak", 1200),
          "oak_0_far": ("oak", 150), "oak_1_far": ("oak", 150), "oak_2_far": ("oak", 150)}
# tools/plants/build_woodtrees.py: beech, hornbeam, field maple and silver birch at their real size, as the oaks
MODELS.update({"%s_%d%s" % (sp, i, suf): (sp, lim) for sp in ("beech", "hornbeam", "maple", "silverbirch") for i in range(3)
               for suf, lim in (("", 4500), ("_mid", 1200), ("_far", 150))})
# tools/plants/build_rotorua_trees.py: Rotorua's coast redwood, radiata pine and kanuka at their real size, as the oaks
MODELS.update({"%s_%d%s" % (sp, i, suf): (sp, lim) for sp in ("sequoia", "radiata", "kunzea") for i in range(3)
               for suf, lim in (("", 4500), ("_mid", 1200), ("_far", 150))})
# tools/plants/build_alpine_trees.py: the Alpine stage's Norway spruce, European larch and arolla pine at their real size, as the oaks
MODELS.update({"%s_%d%s" % (sp, i, suf): (sp, lim) for sp in ("spruce", "larch", "arolla") for i in range(3)
               for suf, lim in (("", 4500), ("_mid", 1200), ("_far", 150))})
# tools/plants/build_fjord_trees.py: the Fjords stage's downy birch, Scots pine and rowan at their real size, as the oaks
MODELS.update({"%s_%d%s" % (sp, i, suf): (sp, lim) for sp in ("downybirch", "nordpine", "rowan") for i in range(3)
               for suf, lim in (("", 4500), ("_mid", 1200), ("_far", 150))})
# tools/plants/build_lapland_trees.py: the Lapland stage's spruce in snow, Scots pine in winter and mountain birch at their real size, as the oaks
MODELS.update({"%s_%d%s" % (sp, i, suf): (sp, lim) for sp, n in (("snowspruce", 3), ("snowscots", 3), ("mtnbirch", 2)) for i in range(n)
               for suf, lim in (("", 4500), ("_mid", 1200), ("_far", 150))})
# tools/plants/build_dunes_trees.py: the Dunes stage's black pine and Scots pine (in the Fjords' nordpine atlas) at their real size, as the oaks
MODELS.update({"%s_%d%s" % (sp, i, suf): (atlas, lim) for sp, atlas in (("corsican", "corsican"), ("dunescots", "nordpine")) for i in range(3)
               for suf, lim in (("", 4500), ("_mid", 1200), ("_far", 150))})
# tools/plants/build_sakura_trees.py: the Cherry blossom valley's Somei-yoshino cherry in bloom and sugi at their real size, as the oaks
MODELS.update({"%s_%d%s" % (sp, i, suf): (sp, lim) for sp in ("yoshino", "sugi") for i in range(3)
               for suf, lim in (("", 4500), ("_mid", 1200), ("_far", 150))})
# tools/plants/build_med_trees.py: Tuscany's and Provence's Italian cypress and stone pine at their real size, as the oaks; the olive
# of the groves' rows in fewer triangles
MODELS.update({"%s_%d%s" % (sp, i, suf): (sp, lim) for sp in ("ccypress", "umbrella") for i in range(3)
               for suf, lim in (("", 4500), ("_mid", 1200), ("_far", 150))})
MODELS.update({"olivetree_%d%s" % (i, suf): ("olivetree", lim) for i in range(3) for suf, lim in (("", 3000), ("_mid", 800), ("_far", 100))})
# tools/plants/build_savanna_trees.py: the Savanna's umbrella thorn and fever tree at their real size, as the oaks
MODELS.update({"%s_%d%s" % (sp, i, suf): (sp, lim) for sp in ("tortilis", "yfever") for i in range(3)
               for suf, lim in (("", 4500), ("_mid", 1200), ("_far", 150))})
# tools/plants/build_canyon_trees.py: the Red rock canyon's Utah juniper and two-needle pinyon at their real size, as the oaks
MODELS.update({"%s_%d%s" % (sp, i, suf): (sp, lim) for sp in ("osteo", "edulis") for i in range(3)
               for suf, lim in (("", 4500), ("_mid", 1200), ("_far", 150))})
# tools/plants/build_hawthorn_trees.py: the British stages' common hawthorn at its real size (four habits), as the oaks
MODELS.update({"thorn_%d%s" % (i, suf): ("thorn", lim) for i in range(4)
               for suf, lim in (("", 4500), ("_mid", 1200), ("_far", 150))})
# ... and all five in autumn (build_oak.py autumn, build_woodtrees.py autumn): the same skeletons, an autumn atlas each
MODELS.update({"%s_%d%s" % (sp, i, suf): (sp, lim) for sp in ("oakau", "beechau", "hornbeamau", "mapleau", "silverbirchau") for i in range(3)
               for suf, lim in (("", 4500), ("_mid", 1200), ("_far", 150))})
# tools/plants/build_rftrees.py: the Rainforest's trees at their real size (gavilan, virola, kapok, almendro)
MODELS.update({"%s%s" % (n, suf): (n.rsplit("_", 1)[0], lim[n.startswith(("ceiba", "almendro"))])
               for n in ("gavilan_0", "gavilan_1", "virola_0", "ceiba_0", "ceiba_1", "almendro_0")
               for suf, lim in (("", (5000, 6500)), ("_mid", (1200, 1400)), ("_far", (150, 170)))})
# Extents (x, y, z) of the plain models the temperate plants replaced: the new ones stay within 15%.
OLD_SIZE = {"pine_0": (4.56, 6.16, 4.52), "pine_1": (4.30, 6.94, 4.29), "pine_2": (3.61, 8.17, 3.71),
            "flowers_0": (1.21, 0.42, 1.28), "flowers_1": (1.22, 0.42, 1.36), "bush_0": (1.56, 0.86, 1.41),
            "bush_1": (1.05, 0.86, 1.37), "tuft_0": (0.32, 0.49, 0.39), "tuft_1": (0.24, 0.46, 0.25),
            "fern_0": (1.05, 0.43, 0.90), "fern_1": (0.82, 0.48, 0.82),
            "heather_0": (2.08, 0.61, 1.81), "heather_1": (1.96, 0.65, 2.01),
            "bamboo_0": (3.41, 6.66, 3.70), "bamboo_1": (3.29, 6.27, 3.64),
            "cedar_0": (4.01, 14.26, 3.80), "cedar_1": (3.61, 11.41, 3.42),
            "palm_0": (4.58, 6.76, 4.96), "palm_1": (4.41, 6.76, 4.86), "datepalm_0": (5.25, 8.09, 5.37), "datepalm_1": (5.06, 6.89, 5.20),
            "treefern_0": (5.62, 4.20, 5.76), "treefern_1": (5.71, 3.30, 6.28), "junglefern_0": (2.70, 0.66, 2.67), "junglefern_1": (2.42, 0.74, 2.40),
            "acacia_0": (8.64, 5.82, 7.49), "acacia_1": (9.42, 6.62, 6.75), "acacia_2": (7.47, 4.97, 6.86), "baobab": (8.18, 9.23, 8.78),
            "savgrass_0": (0.85, 1.20, 0.80), "savgrass_1": (1.36, 1.21, 0.77),
            "jungle_0": (6.27, 9.96, 5.97), "jungle_1": (7.33, 11.35, 7.59), "jungle_2": (6.20, 8.45, 5.69),
            "kapok_0": (10.64, 16.64, 10.32), "kapok_1": (10.64, 14.28, 9.48),
            "snowpine_0": (4.43, 5.70, 4.39), "snowpine_1": (3.66, 6.39, 3.78), "snowpine_2": (2.70, 7.60, 2.57),
            "hawthorn_0": (3.09, 2.55, 1.76), "hawthorn_1": (3.46, 2.58, 1.86), "hibiscus_0": (1.41, 0.91, 0.96), "hibiscus_1": (1.51, 0.90, 1.13),
            "marram": (1.09, 0.92, 0.86), "dunegrass_0": (0.98, 1.03, 0.95), "dunegrass_1": (1.13, 1.01, 0.92),
            "poppy_0": (0.82, 0.78, 0.70), "poppy_1": (0.72, 0.76, 0.84), "toadstool": (0.59, 0.34, 0.47)}
SUNK = ("litter_", "branch_", "deadlog_", "stump", "log", "obst_roots", "obst_logs",  # what lies on the ground: its underside up to 12 cm under y = 0
        "jungle_", "kapok_", "rfgiant_")  # (and the rainforest trees' solid buttresses: build_wild.BUTT_SINK)
FOOTED = {"cottage": 0.8, "croft": 0.8, "fjordhouse_0": 0.8, "fjordhouse_1": 0.8, "fjordhouse_2": 0.8, "farmhouse": 0.8, "mas_0": 0.8, "mas_1": 0.8, "minka_0": 0.8, "minka_1": 0.8, "fjordhouse_3": 0.8, "mas_2": 0.8, "mas_3": 0.8, "minka_2": 0.8, "minka_3": 0.8, "villa": 0.8, "dunehouse": 0.8, "lighthouse": 0.8, "beachhut_": 0.8, "pagoda": 0.8, "temple": 0.8, "longhouse": 0.8}  # a house that stands on slopes: its walls run on this far below y = 0, as a footing
CTYPE = {5126: np.float32, 5123: np.uint16, 5125: np.uint32, 5121: np.uint8}
NCOMP = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}


def load(path):
    d = open(path, "rb").read()
    assert d[:4] == b"glTF"
    n = struct.unpack_from("<I", d, 12)[0]
    j = json.loads(d[20:20 + n])
    off = 20 + n
    m = struct.unpack_from("<I", d, off)[0]
    return j, d[off + 8:off + 8 + m]


def acc(j, b, i):
    a = j["accessors"][i]
    bv = j["bufferViews"][a["bufferView"]]
    assert "byteStride" not in bv
    o = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
    k = NCOMP[a["type"]]
    return np.frombuffer(b, CTYPE[a["componentType"]], a["count"] * k, o).reshape(a["count"], k)


def mean_linear(atlas):
    alb = np.asarray(Image.open(os.path.join(TEX, atlas + "_albedo.jpg")).convert("RGB"), np.float64) / 255
    mask = np.asarray(Image.open(os.path.join(TEX, atlas + "_mask.png")).convert("L")) >= 128
    lin = np.where(alb <= 0.04045, alb / 12.92, ((alb + 0.055) / 1.055) ** 2.4)
    return lin[mask].mean(axis=0)


def main():
    bad = []

    def check(ok, what):
        if not ok:
            bad.append(what)
            print("   FAIL:", what)

    for atlas in sorted({a for a, _ in MODELS.values()}):
        for suf in ("_albedo.jpg", "_normal.png", "_rough.jpg", "_mask.png"):
            p = os.path.join(TEX, atlas + suf)
            check(os.path.exists(p) and Image.open(p).size == (1024, 1024), "texture " + atlas + suf)
        a = np.asarray(Image.open(os.path.join(TEX, atlas + "_albedo.jpg")).convert("RGB"))
        m = np.asarray(Image.open(os.path.join(TEX, atlas + "_mask.png")).convert("L")) >= 128
        px = a[m]
        print("%-9s opaque %5.1f%%  albedo sRGB mean %s  5%%..95%% %s..%s" % (
            atlas, 100 * m.mean(), px.mean(0).round().astype(int), np.percentile(px, 5, 0).astype(int),
            np.percentile(px, 95, 0).astype(int)))
    for name, (atlas, limit) in MODELS.items():
        j, b = load(os.path.join(MODEL_DIR, name + ".glb"))
        print(name)
        check(len(j["meshes"]) == 1 and len(j["meshes"][0]["primitives"]) == 1, "one mesh, one primitive")
        check(len(j["nodes"]) == 1 and not any(k in j["nodes"][0] for k in ("translation", "rotation", "scale", "matrix")),
              "single node without transform")
        for k in ("images", "textures", "samplers", "skins", "animations"):
            check(not j.get(k), "no " + k)
        pr = j["meshes"][0]["primitives"][0]
        check(sorted(pr["attributes"]) == ["NORMAL", "POSITION", "TEXCOORD_0"], "attributes %s" % sorted(pr["attributes"]))
        check(pr.get("mode", 4) == 4, "triangle list")
        pos, nrm, uv = (acc(j, b, pr["attributes"][k]) for k in ("POSITION", "NORMAL", "TEXCOORD_0"))
        idx = acc(j, b, pr["indices"]).ravel() if "indices" in pr else np.arange(len(pos))
        tris = len(idx) // 3
        check(tris <= limit, "triangles %d <= %d" % (tris, limit))
        check(len(j["materials"]) == 1 and j["materials"][0]["name"] == "plant:" + atlas, "material name")
        pbr = j["materials"][0].get("pbrMetallicRoughness", {})
        bcf = np.array(pbr.get("baseColorFactor", [1, 1, 1, 1]))
        want = mean_linear(atlas)
        check(np.abs(bcf[:3] - want).max() < 2e-3 and bcf[3] == 1, "baseColorFactor %s vs %s" % (bcf, want))
        check("baseColorTexture" not in pbr, "no texture reference")
        if name.startswith(tuple(FOOTED)):
            foot = [d for k, d in FOOTED.items() if name.startswith(k)][0]
            check(abs(pos[:, 1].min() + foot) < 1e-4, "footing down to y=%g (min y %g)" % (-foot, pos[:, 1].min()))
        elif name.startswith(("fallen_", "oldstump_", "trailroots_")):  # (scans: a limb or the litter's edge under the ground)
            check(-0.34 < pos[:, 1].min() < 0, "underside under y=0 (min y %g)" % pos[:, 1].min())
        elif "bole_" in name:  # (on down into ground that may slope)
            check(-1.3 < pos[:, 1].min() < -1.2, "1.25 m under y=0 (min y %g)" % pos[:, 1].min())
        elif name.startswith(SUNK):
            check(-0.12 < pos[:, 1].min() < 0, "underside a little under y=0 (min y %g)" % pos[:, 1].min())
        else:
            check(abs(pos[:, 1].min()) < 1e-4, "base at y=0 (min y %g)" % pos[:, 1].min())
        if name in OLD_SIZE:
            ratio = (pos.max(0) - pos.min(0)) / np.array(OLD_SIZE[name])
            check(np.abs(ratio - 1).max() <= 0.15, "size within 15%% of the old model (ratios %s)" % ratio.round(3))
            far = os.path.join(MODEL_DIR, name + "_far.glb")
            if os.path.exists(far):  # models_test: a far twin is at least 3x lighter (not edited here)
                fj, _ = load(far)
                ft = sum(fj["accessors"][q["indices"]]["count"] // 3 for m in fj["meshes"] for q in m["primitives"])
                check(ft * 3 <= tris, "far twin %d triangles vs %d" % (ft, tris))
        if "bole_" in name:
            uv = uv + [0, 1]  # (its v lies an atlas higher: build_boles.py)
        check(uv.min() >= 0 and uv.max() <= 1, "uv range %g..%g" % (uv.min(), uv.max()))
        check(np.abs(np.linalg.norm(nrm, axis=1) - 1).max() < 1e-3, "unit normals")
        t = pos[idx.reshape(-1, 3)]
        gn = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        check((np.linalg.norm(gn, axis=1) > 1e-10).all(), "no degenerate triangles")
        if atlas == "cactus":  # closed surface: vertex normals must agree with the winding
            vn = nrm[idx.reshape(-1, 3)].sum(1)
            check(((gn * vn).sum(1) > 0).all(), "normals agree with winding")
        print("   tris %d  verts %d  indexed %s  min %s  max %s" % (
            tris, len(pos), "indices" in pr, pos.min(0).round(3).tolist(), pos.max(0).round(3).tolist()))
        print("   material %s  baseColorFactor %s" % (j["materials"][0]["name"], np.round(bcf, 4).tolist()))
    print("FAILED: %d" % len(bad) if bad else "all checks passed")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
