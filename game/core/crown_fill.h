// Distant trees as full as near ones. A tree's "_mid" and "_far" twins have
// a tenth and a thirtieth of its leaf cards, and most let more sky through
// than the full model does and stand a metre or two narrower: a birch's far
// twin covered half of what the birch itself does, so the woods thinned out
// a few dozen metres from the rider. Each twin's cards are therefore grown
// until it covers as much of the picture as the full model, by a share
// measured for each model (tools/plants/crown_fill.cpp writes the table).
#pragma once
#include <string>

#include "meshes.h"

// How much the leaf cards of a model's twin are grown (1: as they are).
// model: the full model's name; level: 1 its "_mid", 2 its "_far".
float crownFill(const std::string& model, int level);
// The model with each leaf card k times its size about its own middle; the
// bark as it was.
Soup fillCrown(const Soup& tree, float k);

// Off for an A/B (--crowns thin: a stage option, the models are made so when
// they go to the GPU).
extern bool gCrownFill;
