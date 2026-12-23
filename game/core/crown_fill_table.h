// Made by tools/plants/crown_fill.cpp: don't edit by hand.
// How much each tree's twins' leaf cards grow (core/crown_fill.h).
#pragma once

struct CrownFill {
  const char* model;
  float mid, far_;  // ("far" is a macro on Windows)
};

constexpr CrownFill kCrownFill[] = {
    {"almendro_0", 1.39f, 1.16f},  // covered 82% and 88% of the full model's
    {"arolla_0", 1.54f, 1.45f},  // covered 76% and 70% of the full model's
    {"arolla_1", 1.60f, 1.35f},  // covered 69% and 74% of the full model's
    {"arolla_2", 1.06f, 1.13f},  // covered 96% and 89% of the full model's
    {"beech_0", 1.42f, 1.37f},  // covered 81% and 75% of the full model's
    {"beech_1", 1.42f, 1.36f},  // covered 79% and 74% of the full model's
    {"beech_2", 1.54f, 1.25f},  // covered 78% and 82% of the full model's
    {"beechau_0", 1.37f, 1.27f},  // covered 82% and 80% of the full model's
    {"beechau_1", 1.42f, 1.30f},  // covered 77% and 76% of the full model's
    {"beechau_2", 1.53f, 1.17f},  // covered 78% and 86% of the full model's
    {"ccypress_0", 0.91f, 0.88f},  // covered 108% and 114% of the full model's
    {"ccypress_1", 0.93f, 0.89f},  // covered 106% and 113% of the full model's
    {"ccypress_2", 0.92f, 0.89f},  // covered 106% and 111% of the full model's
    {"ceiba_0", 1.49f, 1.23f},  // covered 79% and 85% of the full model's
    {"ceiba_1", 1.55f, 1.31f},  // covered 77% and 79% of the full model's
    {"corsican_0", 1.17f, 1.19f},  // covered 90% and 82% of the full model's
    {"corsican_1", 1.08f, 1.18f},  // covered 95% and 84% of the full model's
    {"corsican_2", 1.08f, 1.02f},  // covered 94% and 97% of the full model's
    {"downybirch_0", 1.29f, 1.49f},  // covered 79% and 65% of the full model's
    {"downybirch_1", 1.46f, 1.60f},  // covered 73% and 54% of the full model's
    {"downybirch_2", 1.18f, 1.29f},  // covered 86% and 75% of the full model's
    {"dunescots_0", 1.03f, 0.91f},  // covered 97% and 112% of the full model's
    {"dunescots_1", 1.07f, 1.12f},  // covered 95% and 87% of the full model's
    {"dunescots_2", 1.09f, 1.05f},  // covered 95% and 94% of the full model's
    {"edulis_0", 0.85f, 0.85f},  // covered 116% and 118% of the full model's
    {"edulis_1", 0.85f, 0.85f},  // covered 121% and 121% of the full model's
    {"edulis_2", 0.85f, 0.89f},  // covered 113% and 112% of the full model's
    {"gavilan_0", 1.60f, 1.33f},  // covered 72% and 76% of the full model's
    {"gavilan_1", 1.60f, 1.33f},  // covered 68% and 77% of the full model's
    {"hornbeam_0", 1.58f, 1.37f},  // covered 75% and 74% of the full model's
    {"hornbeam_1", 1.56f, 1.21f},  // covered 74% and 85% of the full model's
    {"hornbeam_2", 1.58f, 1.44f},  // covered 77% and 72% of the full model's
    {"hornbeamau_0", 1.53f, 1.34f},  // covered 76% and 75% of the full model's
    {"hornbeamau_1", 1.59f, 1.15f},  // covered 73% and 88% of the full model's
    {"hornbeamau_2", 1.60f, 1.48f},  // covered 75% and 70% of the full model's
    {"kunzea_0", 1.01f, 1.19f},  // covered 99% and 81% of the full model's
    {"kunzea_1", 1.02f, 1.13f},  // covered 99% and 88% of the full model's
    {"kunzea_2", 1.37f, 0.99f},  // covered 75% and 101% of the full model's
    {"larch_0", 1.16f, 0.95f},  // covered 83% and 107% of the full model's
    {"larch_1", 1.16f, 0.87f},  // covered 83% and 119% of the full model's
    {"larch_2", 1.09f, 0.88f},  // covered 91% and 116% of the full model's
    {"maple_0", 1.16f, 1.13f},  // covered 89% and 91% of the full model's
    {"maple_1", 1.19f, 1.12f},  // covered 86% and 90% of the full model's
    {"maple_2", 1.16f, 1.08f},  // covered 88% and 93% of the full model's
    {"mapleau_0", 1.20f, 1.06f},  // covered 87% and 95% of the full model's
    {"mapleau_1", 1.14f, 1.02f},  // covered 89% and 98% of the full model's
    {"mapleau_2", 1.15f, 1.02f},  // covered 89% and 98% of the full model's
    {"nordpine_0", 1.16f, 1.13f},  // covered 90% and 86% of the full model's
    {"nordpine_1", 1.00f, 0.98f},  // covered 100% and 103% of the full model's
    {"nordpine_2", 1.12f, 0.96f},  // covered 92% and 105% of the full model's
    {"oak_0", 1.46f, 1.47f},  // covered 79% and 67% of the full model's
    {"oak_1", 1.51f, 1.45f},  // covered 75% and 67% of the full model's
    {"oak_2", 1.44f, 1.37f},  // covered 78% and 72% of the full model's
    {"oakau_0", 1.49f, 1.39f},  // covered 77% and 71% of the full model's
    {"oakau_1", 1.45f, 1.36f},  // covered 77% and 71% of the full model's
    {"oakau_2", 1.44f, 1.27f},  // covered 78% and 78% of the full model's
    {"olivetree_0", 1.10f, 1.08f},  // covered 94% and 89% of the full model's
    {"olivetree_1", 1.00f, 1.02f},  // covered 100% and 98% of the full model's
    {"olivetree_2", 1.17f, 1.04f},  // covered 92% and 95% of the full model's
    {"osteo_0", 0.85f, 0.88f},  // covered 115% and 113% of the full model's
    {"osteo_1", 0.85f, 0.85f},  // covered 113% and 117% of the full model's
    {"osteo_2", 0.85f, 0.89f},  // covered 110% and 110% of the full model's
    {"radiata_0", 1.04f, 0.97f},  // covered 97% and 103% of the full model's
    {"radiata_1", 1.03f, 1.03f},  // covered 98% and 96% of the full model's
    {"radiata_2", 1.06f, 0.96f},  // covered 96% and 105% of the full model's
    {"rowan_0", 1.52f, 1.60f},  // covered 70% and 59% of the full model's
    {"rowan_1", 1.54f, 1.60f},  // covered 70% and 60% of the full model's
    {"rowan_2", 1.46f, 1.60f},  // covered 74% and 60% of the full model's
    {"sequoia_0", 1.06f, 1.42f},  // covered 97% and 69% of the full model's
    {"sequoia_1", 1.06f, 1.54f},  // covered 97% and 63% of the full model's
    {"sequoia_2", 1.05f, 1.44f},  // covered 97% and 68% of the full model's
    {"silverbirch_0", 1.40f, 1.60f},  // covered 74% and 56% of the full model's
    {"silverbirch_1", 1.52f, 1.60f},  // covered 71% and 55% of the full model's
    {"silverbirch_2", 1.46f, 1.60f},  // covered 69% and 52% of the full model's
    {"silverbirchau_0", 1.43f, 1.60f},  // covered 70% and 53% of the full model's
    {"silverbirchau_1", 1.42f, 1.60f},  // covered 74% and 56% of the full model's
    {"silverbirchau_2", 1.43f, 1.60f},  // covered 69% and 46% of the full model's
    {"snowscots_0", 0.85f, 0.95f},  // covered 113% and 106% of the full model's
    {"snowscots_1", 0.85f, 0.94f},  // covered 112% and 107% of the full model's
    {"snowscots_2", 0.87f, 0.88f},  // covered 110% and 116% of the full model's
    {"snowspruce_0", 1.14f, 0.85f},  // covered 92% and 121% of the full model's
    {"snowspruce_1", 1.19f, 0.90f},  // covered 90% and 113% of the full model's
    {"snowspruce_2", 1.13f, 0.86f},  // covered 93% and 120% of the full model's
    {"spruce_0", 1.25f, 1.25f},  // covered 86% and 77% of the full model's
    {"spruce_1", 1.15f, 1.15f},  // covered 91% and 84% of the full model's
    {"spruce_2", 1.21f, 1.16f},  // covered 88% and 83% of the full model's
    {"sugi_0", 1.25f, 1.30f},  // covered 87% and 74% of the full model's
    {"sugi_1", 1.25f, 1.29f},  // covered 87% and 76% of the full model's
    {"sugi_2", 1.03f, 1.10f},  // covered 98% and 90% of the full model's
    {"thorn_0", 1.00f, 1.05f},  // covered 100% and 94% of the full model's
    {"thorn_1", 0.85f, 0.91f},  // covered 118% and 111% of the full model's
    {"thorn_2", 1.02f, 1.17f},  // covered 99% and 84% of the full model's
    {"thorn_3", 1.12f, 1.26f},  // covered 94% and 78% of the full model's
    {"tortilis_0", 1.08f, 1.07f},  // covered 95% and 92% of the full model's
    {"tortilis_1", 1.06f, 1.13f},  // covered 97% and 88% of the full model's
    {"tortilis_2", 0.99f, 0.92f},  // covered 100% and 107% of the full model's
    {"umbrella_0", 1.09f, 1.09f},  // covered 96% and 90% of the full model's
    {"umbrella_1", 1.13f, 1.05f},  // covered 94% and 94% of the full model's
    {"umbrella_2", 1.09f, 1.08f},  // covered 95% and 91% of the full model's
    {"virola_0", 1.18f, 1.59f},  // covered 88% and 61% of the full model's
    {"yfever_0", 1.42f, 1.29f},  // covered 74% and 73% of the full model's
    {"yfever_1", 0.92f, 1.01f},  // covered 107% and 99% of the full model's
    {"yfever_2", 0.99f, 1.09f},  // covered 101% and 91% of the full model's
    {"yoshino_0", 1.56f, 1.25f},  // covered 77% and 79% of the full model's
    {"yoshino_1", 1.52f, 1.27f},  // covered 79% and 80% of the full model's
    {"yoshino_2", 1.55f, 1.37f},  // covered 81% and 75% of the full model's
};
