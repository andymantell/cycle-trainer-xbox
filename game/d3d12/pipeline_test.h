// Which shapes of compute shader this GPU's driver can make a pipeline of
// (--pipeline-test N). The Xbox One X lost its device making the grass's
// sorting pipeline (0x887a0020, PR 317), though fxc and WARP had nothing
// against it: raw buffers, buffers named by address in the root signature
// and atomics were all new to the game with it.
#pragma once
#include <functional>
#include <string>

// Each shape from the `from`th on, on a device of its own, one log line
// each: before it is tried, and what came of it. A lost device can't always
// be replaced within a run: then it says which to start again from.
void pipelineTest(int from, bool warp, const std::function<void(const std::string&)>& log);
