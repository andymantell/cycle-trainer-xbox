// Local exposure: as an eye does, the dark woods lifted and the bright sky
// brought down each on its own, where one exposure for the whole picture
// must give up one or the other. How bright each part of the picture is
// comes from a bilateral grid (Chen, Paris and Durand, "Real-time
// edge-aware image processing with the bilateral grid", SIGGRAPH 2007): the
// screen in 64 x 36 cells, each with 16 bins a stop of light wide. A pixel
// reads the bins near its own brightness, so sky between leaves is judged
// with the sky, the leaves with the leaves, and no halo runs along the edge.
//   local_grid_cs: fills it, from the bloom's second level (a quarter size)
//   local_blur_cs: smooths it, across, then down and between the bins
//   composite_cs: reads it (localStops)
// The grid is one 2D texture, its slices side by side, x: the sum of the
// samples' log2 brightness, y: how many (over 64). One slice more holds each
// cell's plain sum over all the bins: the brightness of the
// neighbourhood, some of which is mixed in to keep the leaves' and the
// grass's own light and shade, which the bins alone would flatten.
#ifndef LOCAL_EXPOSURE_HLSLI
#define LOCAL_EXPOSURE_HLSLI

static const int kLocalW = 64, kLocalH = 36, kLocalBins = 16;  // (renderer.cpp kLocalW.. match)
static const float kLocalFrom = -9.0;  // the first bin's lower edge, log2 of the light
static const float kLocalWide = 0.35;  // how much of the neighbourhood's brightness is mixed in

float localLog(float3 c) { return log2(max(dot(c, float3(0.2126, 0.7152, 0.0722)), 1e-4)); }
// A brightness's place among the bins: 0 the first's centre.
float localBin(float lg) { return clamp(lg - kLocalFrom - 0.5, 0.0, float(kLocalBins) - 1.001); }

// How many stops up (or down) a part e stops from mid grey goes. Only the
// extremes: nothing till kLocalUpFrom below or kLocalDownFrom above, then a
// share of the rest of the way back, never more than a limit. (Reaching
// nearer mid grey, half a stop either way, showed more in the shade but took
// the picture's punch with it: Andy, 81821b3.)
static const float kLocalUpFrom = 2.0, kLocalUp = 0.5, kLocalUpMost = 0.75;
static const float kLocalDownFrom = 1.25, kLocalDown = 0.6, kLocalDownMost = 1.2;
// And how much the pixel's own difference from its part, own stops, is
// drawn out, to give back the light and shade the above takes.
static const float kLocalDetail = 0.15;
float localGain(float e, float own) {
  return kLocalUpMost * tanh(max(-e - kLocalUpFrom, 0.0) * kLocalUp / kLocalUpMost) -
         kLocalDownMost * tanh(max(e - kLocalDownFrom, 0.0) * kLocalDown / kLocalDownMost) +
         kLocalDetail * clamp(own, -1.0, 1.0);
}
#endif
