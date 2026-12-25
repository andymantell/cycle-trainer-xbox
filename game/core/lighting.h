// Switches for the lit pass's ways of lighting that can be turned back to
// how they were, to compare them (stage_demo --contact, --tone; the GPU
// probe), and the tone curves on the CPU.
#pragma once

// Contact shadows (d3d12/contact_cs.hlsl): the short shadows where things
// meet the ground and each other, which the sun's shadow maps are too
// coarse to draw, marched through the depth pre-pass towards the sun. On
// by default; --contact off: as before.
extern bool gContactShadows;

// The filmic tone curve (d3d12/tone.hlsli): a toe that deepens the shade,
// mid grey where it was. On by default; --tone old: the curve as before.
extern bool gToneFilm;

// The far land's cover (d3d12/farcover.hlsli): woods drawn as crowns,
// fields with walls and hedges, bracken and heather in patches, scree,
// past ~150 m where the land is otherwise its vertex colour alone. On by
// default; --farcover off: as before.
extern bool gFarCover;

// Levels of detail cross-fade (core/view.h kLodBand, world.hlsli lodCut)
// rather than switching in one frame. On by default; --lod-fade off: as
// before.
extern bool gLodFade;
// Which parts cross-fade (the GPU probe times each): kFadeTiles the
// scenery tiles into their far layers, kFadeTreeEdge the instanced trees
// into their impostors, kFadeTreeLevels the trees' own levels,
// kFadeDetail the floor detail's levels, kFadeShadows the tiles in the
// shadow maps. All by default.
enum LodFadePart { kFadeTiles = 1, kFadeTreeEdge = 2, kFadeTreeLevels = 4, kFadeDetail = 8, kFadeShadows = 16, kFadeAll = 31 };
extern int gLodFadeParts;

// The sun's shadows reach further (the far map over more of the land) and
// fade out at its edge rather than stopping at a line; the near maps are
// kept only while they still hold the view's slice, and the maps' seams
// blend frame by frame. On by default; --shadow-fade off: as before.
extern bool gShadowFade;
// Shadows that hold still: the maps' grids laid from a point close by, not
// the world's origin (cascades.h), and a tree's shadow cast by its mid twin
// from the first, not swapped for it as the rider comes near (detail.cpp);
// and no stand-ins cross-fading in (stage_draw.cpp).
// On by default; --shadow-steady off: as before.
extern bool gShadowSteady;
// Shadows that soften with distance (world_ps softLit): crisp where what
// casts them stands close, wide-edged from high branches, as the sun's own
// width makes them. The sun's size, 1 the real one; 0 (--soft-shadows off):
// every edge the same, as before. --soft-shadows N: N times as wide.
extern float gSoftShadows;
// Sunbeams through gaps in the clouds (shafts_ps cloudBeams): the kilometres
// of hazy air under the clouds lit where the sun gets through them, darker
// where it doesn't. Their strength, 1 as made; 0 (--cloud-beams off): that air
// evenly lit, as before.
extern float gCloudBeams;
// Rough surfaces lit as rough (world_ps roughLay): earth, rock and moss
// throw light back the way it came, so they are flatter with the sun behind
// the rider and darker against it; and moss's fibres catch light at its
// edges. How rough, 1 as made; 0 (--rough-light off): all evenly matt, as before.
extern float gRoughLight;
// The sun through ripples (water_ps bedLight): drawn together into a net of
// bright lines that slides over the bed of shallow water. Its strength, 1
// as made; 0 (--bed-light off): the bed evenly lit, as before.
extern float gBedLight;
// Snow's sparkle (world_ps snowGlints): single crystals that catch the sun,
// a few at a time, changing as the eye moves. Its strength, 1 as made; 0
// (--snow-sparkle off): none, as before.
extern float gSnowSparkle;
// Moss that stands up off the stones near the camera (moss_vs, moss_ps):
// drawn in shells, so its strands and cushions show at a stone's edge. How
// tall, 1 as made; 0 (--moss-shells off): flat on the stone, as before.
extern float gMossShells;
// The woodland floor (world_ps floorCover; GroundLook floorA): leaf litter
// and needles laid over the land under the canopy. On by default; --floor
// off: as before.
extern bool gForestFloor;
// Open water (water_ps; GroundLook waterChop): lakes and the sea ruffled
// by wind waves, their reflections soft, not a mirror. On by default;
// --water-chop off: as before.
extern bool gWaterChop;
// The sea and the lakes as real water (d3d12/open_water.hlsli): waves of
// many sizes, softer mirrors where they're rough, surf along the shores.
// On by default; --water old: as before (the chop above).
extern bool gRealWater;
// Crags and scree on the far steep ground (farcover.hlsli; GroundLook
// farCrags). On by default; --crags off: as before.
extern bool gFarCrags;

// The shade lit by the sky as it is drawn (core/skylight.h), rather than by
// each biome's hand-set sky colour. On by default; --sky-light off: as before.
extern bool gSkyLight;
// Sunlight through leaves as strong as real ones let it (world_ps
// leafThrough), glowing on through the foliage behind, and the sky's light
// through them too. On by default; --leaf-light off: as before.
extern bool gLeafLight;
// Wet rock, mud and tarmac mirror what stands round them (reflect_ps
// mirroredWet), not the sky alone. On by default; --wet-mirror off: as before.
extern bool gWetMirrors;
// The weather and the sun move on along a stage (weather.h momentAlong).
// On by default; --light-moves off: held at its most typical, as before.
extern bool gLightMoves;
// Showers come over the land as a front seen from afar, with a rainbow where
// the sun is on the rain (weather.h Front). 0: the whole sky changing at
// once, as before (--fronts off); 1 on; 2, 3: always from ahead, or from
// behind, to look at (--fronts ahead|behind).
extern int gWeatherFronts;

// The share of the biomes' own hand-set shade light used by day: at their
// full strength the shade was half as bright as the sunlit side, and the
// land looked flat (a clear sky's is nearer a quarter to a fifth).
constexpr float kDayAmbient = 0.75f;

namespace tone {
// The curves as tone.hlsli has them, one channel: linear HDR in, display
// linear out (before the 1/2.2), and back.
float old(float c);
float oldInverse(float y);
float film(float c);  // with kFilmGain
float filmInverse(float y);
// A colour channel given as it should look (sRGB 0..255) back to the light
// that shows as it, by the curve in use (gToneFilm).
float untone(unsigned char c);
}  // namespace tone
