#include "renderer.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

#include "camera.h"
#include "cascades.h"
#include "draw2d.h"
#include "detail.h"
#include "grass.h"
#include "lighting.h"
#include "trail_wear.h"
#include "atmosphere.h"
#include "bark.h"
#include "leaf_sprays.h"
#include "material.h"
#include "load_log.h"
#include "paths.h"
#include "stage_draw.h"
#include "stream_sim.h"
#include "threads.h"
#include "view.h"
#include "weather.h"

// Compiled by fxc at build time (CMake: VS_SHADER_* properties).
#include "blur_cs.h"
#include "bloom_down_cs.h"
#include "bloom_up_cs.h"
#include "exposure_cs.h"
#include "ao_cs.h"
#include "ao_blur_cs.h"
#include "gi_cs.h"
#include "gi_blur_cs.h"
#include "contact_cs.h"
#include "cull_clusters_cs.h"
#include "cull_meshes_cs.h"
#include "cull_instances_cs.h"
#include "cull_patches_cs.h"
#include "pyramid_cs.h"
#include "grass_cull_cs.h"
#include "canopy_cs.h"
#include "ground_ps.h"
#include "sky_columns_cs.h"
#include "sky_sun_cs.h"
#include "sky_trace_cs.h"
#include "canopy_vs.h"
#include "canopy_detail_vs.h"
#include "canopy_ps.h"
#include "resolve_cs.h"
#include "upscale_cs.h"
#include "mblur_cs.h"
#include "composite_cs.h"
#include "depth_ps.h"
#include "prepass_ps.h"
#include "prepass_vs.h"
#include "prepass_morph_vs.h"
#include "world_morph_vs.h"
#include "depth_morph_vs.h"
#include "detail_prepass_vs.h"
#include "depth_vs.h"
#include "depth_solid_vs.h"
#include "depth_lin_ps.h"
#include "post_vs.h"
#include "sky_lut_ps.h"
#include "sky_ps.h"
#include "shafts_ps.h"
#include "froxel_ps.h"
#include "froxel_cs.h"
#include "reflect_ps.h"
#include "sky_vs.h"
#include "ui_ps.h"
#include "ui_vs.h"
#include "world_ps.h"
#include "water_ps.h"
#include "world_vs.h"
#include "world_imp_ps.h"
#include "world_imp_vs.h"
#include "grass_vs.h"
#include "grass2_vs.h"
#include "grass_ps.h"
#include "detail_vs.h"
#include "plant_ps.h"
#include "detail_depth_vs.h"
#include "particle_ps.h"
#include "particle_vs.h"
#include "cloud_noise_cs.h"
#include "cloud_map_cs.h"
#include "clouds_cs.h"
#include "clouds_tc_cs.h"

namespace {

Renderer* gRenderer = nullptr;

// Descriptor slots.
constexpr int kBloomLevels = Renderer::kBloomLevels;
// (The passes after the scene are compute passes: their targets have no
// render target views, and their views are written per frame, Renderer::compute.)
enum Rtv {
  kRtvScene, kRtvMsaa, kRtvSkyLut,
  kRtvAux, kRtvAuxMsaa,  // the world's second target (ambient light, distance)
  kRtvVel, kRtvVelMsaa,  // the world's third target: motion
  kRtvShafts,            // the light shafts (half size)
  kRtvFroxel,            // the volumetric fog's cells (froxel_ps)
  kRtvCanopy,            // the canopy map's colour
  kRtvOverlay,           // the 2D's, one per frame slot
  kRtvGround = kRtvOverlay + Renderer::kFrames,  // the kept ground's three arrays, a map each
  kRtvCount = kRtvGround + 3 * kGroundRings
};
// The shadow texture's slices: the cascades, then the rider's own map.
constexpr int kRiderMap = kCascades, kShadowSlices = kCascades + 1;
enum Dsv { kDsvShadow, kDsvDepth = kDsvShadow + kShadowSlices, kDsvCanopy, kDsvCanopyLow, kDsvSkyLand, kDsvGround, kDsvCount };
// Shader-visible: the shadow maps, the three material arrays and the
// sky-view table (world; the table is also the sky's first texture, then
// the volumetric clouds' two pictures and a spare); the 2D's atlas. Every table is kTable wide (the post
// root signature's), so a few spare slots end it.
constexpr int kTable = 4;
constexpr int kPlantTextures = 3;  // albedo, normal, surface
constexpr int kImpostorTextures = 2;  // the far trees' impostors: albedo, normal (after the plants' in their table)
enum Srv {
  kSrvShadow, kSrvAlbedo, kSrvNormal, kSrvSurface, kSrvSkyLut, kSrvSpare, kSrvSpare2, kSrvSpare3, kSrvSpare4,
  kSrvAtlas, kSrvPictures,
  kSrvPlant,  // the plant arrays (t5..t7) and the impostors' (t10, t11): the world's second table
  kSrvImpostor = kSrvPlant + kPlantTextures,
  kSrvWater = kSrvImpostor + kImpostorTextures,  // the scene and aux under the water (t8, t9): its third
  // The aux target (distance) for the light shafts (t8; t9 the same): in place of the water's table.
  kSrvShafts = kSrvWater + 2,
  // The canopy map, blurred (t12, t13: in the world's first table, after a gap).
  kSrvCanopy = kSrvShafts + 2,
  // The volumetric clouds' weather map (t14: in the world's first table, for their shadows).
  kSrvCloudMap = kSrvCanopy + 2,
  // The contact shadows (t15: in the world's first table), at the 3D picture's size.
  kSrvContact = kSrvCloudMap + 1,
  // The sky as each point round the rider sees it (sky_ambient.hlsli): the grid's two (t16, t17), the
  // land under it (t18) and the stage's land alone (t19), in the world's first table.
  kSrvSkyField = kSrvContact + 1,
  // The kept ground (t20 to t22: ground_cache.hlsli), in the world's first table.
  kSrvGround = kSrvSkyField + 4,
  kSrvPyramid = kSrvGround + 3,  // the depth pyramid (cull_*_cs, a table of its own)
  kSrvCount = kSrvPyramid + 1
};

constexpr UINT kDrawConstants = 40;  // world.hlsli's Draw: model, flags, last frame's model, the LOD cross-fade
constexpr UINT kLodConstant = 36;    // (where the cross-fade starts in them)
// position, colour (RGBA8), normal, material (RGBA8 uint: x), texture coordinates (two halves)
constexpr UINT kVertexBytes = 36;
// The world's vertex layout: the scene's and the shadow maps'.
constexpr D3D12_INPUT_ELEMENT_DESC kWorldLayout[] = {
    {"POSITION", 0, DXGI_FORMAT_R32G32B32_FLOAT, 0, 0, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0},
    {"COLOR", 0, DXGI_FORMAT_R8G8B8A8_UNORM, 0, 12, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0},
    {"NORMAL", 0, DXGI_FORMAT_R32G32B32_FLOAT, 0, 16, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0},
    {"MATERIAL", 0, DXGI_FORMAT_R8G8B8A8_UINT, 0, 28, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0},
    {"TEXCOORD", 0, DXGI_FORMAT_R16G16_FLOAT, 0, 32, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0},
};
constexpr UINT kWorldLayoutCount = UINT(sizeof kWorldLayout / sizeof kWorldLayout[0]);
// An animal between its poses (world.hlsli MORPH): the first pose's vertices,
// and from up to three more, in the same order, where each is and faces.
constexpr D3D12_INPUT_ELEMENT_DESC kMorphLayout[] = {
    {"POSITION", 0, DXGI_FORMAT_R32G32B32_FLOAT, 0, 0, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0},
    {"COLOR", 0, DXGI_FORMAT_R8G8B8A8_UNORM, 0, 12, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0},
    {"NORMAL", 0, DXGI_FORMAT_R32G32B32_FLOAT, 0, 16, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0},
    {"MATERIAL", 0, DXGI_FORMAT_R8G8B8A8_UINT, 0, 28, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0},
    {"TEXCOORD", 0, DXGI_FORMAT_R16G16_FLOAT, 0, 32, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0},
    {"POSITION", 1, DXGI_FORMAT_R32G32B32_FLOAT, 1, 0, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0},
    {"NORMAL", 1, DXGI_FORMAT_R32G32B32_FLOAT, 1, 16, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0},
    {"POSITION", 2, DXGI_FORMAT_R32G32B32_FLOAT, 2, 0, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0},
    {"NORMAL", 2, DXGI_FORMAT_R32G32B32_FLOAT, 2, 16, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0},
    {"POSITION", 3, DXGI_FORMAT_R32G32B32_FLOAT, 3, 0, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0},
    {"NORMAL", 3, DXGI_FORMAT_R32G32B32_FLOAT, 3, 16, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0},
};
constexpr UINT kMorphLayoutCount = UINT(sizeof kMorphLayout / sizeof kMorphLayout[0]);
// The grass (grass_vs.hlsl): the clump's blade vertices in the world's
// layout, and a second stream in the same layout, a vertex per instance.
constexpr D3D12_INPUT_ELEMENT_DESC kGrassLayout[] = {
    {"POSITION", 0, DXGI_FORMAT_R32G32B32_FLOAT, 0, 0, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0},
    {"COLOR", 0, DXGI_FORMAT_R8G8B8A8_UNORM, 0, 12, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0},
    {"NORMAL", 0, DXGI_FORMAT_R32G32B32_FLOAT, 0, 16, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0},
    {"MATERIAL", 0, DXGI_FORMAT_R8G8B8A8_UINT, 0, 28, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0},
    {"TEXCOORD", 0, DXGI_FORMAT_R16G16_FLOAT, 0, 32, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0},
    {"POSITION", 1, DXGI_FORMAT_R32G32B32_FLOAT, 1, 0, D3D12_INPUT_CLASSIFICATION_PER_INSTANCE_DATA, 1},
    {"COLOR", 1, DXGI_FORMAT_R8G8B8A8_UNORM, 1, 12, D3D12_INPUT_CLASSIFICATION_PER_INSTANCE_DATA, 1},
    {"NORMAL", 1, DXGI_FORMAT_R32G32B32_FLOAT, 1, 16, D3D12_INPUT_CLASSIFICATION_PER_INSTANCE_DATA, 1},
    {"MATERIAL", 1, DXGI_FORMAT_R8G8B8A8_UINT, 1, 28, D3D12_INPUT_CLASSIFICATION_PER_INSTANCE_DATA, 1},
    {"TEXCOORD", 1, DXGI_FORMAT_R16G16_FLOAT, 1, 32, D3D12_INPUT_CLASSIFICATION_PER_INSTANCE_DATA, 1},
};
constexpr UINT kGrassLayoutCount = UINT(sizeof kGrassLayout / sizeof kGrassLayout[0]);

// The particles (particle_vs): one instance each, no vertex buffer for the square.
constexpr D3D12_INPUT_ELEMENT_DESC kParticleLayout[] = {
    {"POSITION", 0, DXGI_FORMAT_R32G32B32A32_FLOAT, 0, 0, D3D12_INPUT_CLASSIFICATION_PER_INSTANCE_DATA, 1},
    {"COLOR", 0, DXGI_FORMAT_R32G32B32A32_FLOAT, 0, 16, D3D12_INPUT_CLASSIFICATION_PER_INSTANCE_DATA, 1},
    {"TEXCOORD", 0, DXGI_FORMAT_R32G32B32A32_FLOAT, 0, 32, D3D12_INPUT_CLASSIFICATION_PER_INSTANCE_DATA, 1},
};
static_assert(sizeof(ParticleInstance) == 48, "kParticleLayout's stride");
constexpr int kMaxParticles = 3000;  // (Particles::kMax)
// Room for the worked-out streams' surface (core/stream_sim.h): a river's worth; a stream is some 10,000 vertices.
constexpr size_t kStreamVerts = 48000, kStreamIndices = kStreamVerts * 6;
static_assert(sizeof(StreamVertex) == kVertexBytes, "kWorldLayout's stride");

// A float as a half (IEEE binary16), rounded to nearest; for texture
// coordinates, so no NaNs to care about.
uint16_t toHalf(float f) {
  uint32_t x;
  std::memcpy(&x, &f, 4);
  const uint32_t sign = (x >> 16) & 0x8000u;
  int e = int((x >> 23) & 0xff) - 127 + 15;
  uint32_t m = x & 0x7fffffu;
  if (e >= 31) return uint16_t(sign | 0x7c00u);  // too big: infinity
  if (e <= 0) {  // tiny: a subnormal half, or zero
    if (e < -10) return uint16_t(sign);
    m |= 0x800000u;
    const int shift = 14 - e;
    uint32_t h = m >> shift;
    if ((m >> (shift - 1)) & 1u) h++;
    return uint16_t(sign | h);
  }
  uint32_t h = sign | uint32_t(e) << 10 | m >> 13;
  if (m & 0x1000u) h++;  // round (a carry into the exponent is still right)
  return uint16_t(h);
}
// The full-screen and compute passes' constants (post.hlsli: a..f, xa..xd).
// No more than this: at 48 the Xbox's driver dies making the first pipeline
// (e7cf9df; the build server's WARP doesn't mind). Pack them (twoHalves).
constexpr int kPostK = 40;
uint32_t twoHalves(float a, float b) { return uint32_t(toHalf(a)) | uint32_t(toHalf(b)) << 16; }
constexpr int kBarkSlots = 128;  // (world.hlsli kBarkSlots) at least core/bark.h's strips
static_assert(kBarkStripCount <= kBarkSlots && kBarkSlots <= 255, "more bark strips than the frame holds");
// (Up to 240 plant atlases: a vertex's material is a byte, the atlases
// from kPlantMaterial (8) up to under kImpostorMaterial (250).)
static_assert(kPlantLayers <= 240, "16 bits of bark index per plant atlas (barkIndex)");
constexpr UINT kCbSlot = 6912;     // per pass, 256-byte aligned (the frame constants are about 6 KB, more than half of it the bark strips)
constexpr int kPassSlots = kCascades + 3 + kGroundRings;  // per frame: each cascade's shadow pass, the scene, the rider's map, the canopy map, the kept ground's
constexpr int kCanopySlot = kCascades + 2, kGroundSlot = kCascades + 3;
constexpr DXGI_FORMAT kColour = DXGI_FORMAT_R8G8B8A8_UNORM;     // the output, after tone mapping
// The kept ground's three (ground_cache.hlsli): 10 bytes a texel.
constexpr DXGI_FORMAT kGroundFormat[3] = {DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_R8G8_UNORM};
constexpr DXGI_FORMAT kHdr = DXGI_FORMAT_R16G16B16A16_FLOAT;   // the 3D, linear light
constexpr int kSkyLutW = 192, kSkyLutH = 108;  // the sky-view table (atmosphere.hlsli)
// The bloom's levels: 16-bit, since a compute pass writes them (typed
// stores to R11G11B10 aren't sure to be there on every card).
constexpr DXGI_FORMAT kBloom = DXGI_FORMAT_R16G16B16A16_FLOAT;
// A compute pass's table: 8 textures in, then 2 out (post_cs.hlsli).
constexpr int kComputeIn = 9, kComputeOut = 2, kComputeTable = kComputeIn + kComputeOut;
const D3D12_RESOURCE_STATES kRest = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;  // the compute passes' inputs between passes
// Read by both pixel shaders and compute passes (on the main queue).
const D3D12_RESOURCE_STATES kAllRead =
    D3D12_RESOURCE_STATES(D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
// The volumetric clouds' baked noise and weather map, texels a side.
constexpr int kCloudMapTexels = 512, kCloudShapeTexels = 128, kCloudDetailTexels = 32;
constexpr DXGI_FORMAT kExposure = DXGI_FORMAT_R32_FLOAT;     // one texel
// The look's constants (R3): bloom, and the exposure's aim (exposure_cs).
constexpr float kBloomAmount = 0.06f;  // how much of the glow is mixed into the scene
constexpr float kBloomScatter = 0.7f;  // per level up: how much of the wider glow is kept
constexpr float kExposureKey = 0.18f;  // mid grey
constexpr float kExposurePower = 0.6f; // how far towards it (1: all the way)
constexpr float kExposureMin = 0.5f, kExposureMaxDay = 2.0f, kExposureMaxNight = 1.4f;
constexpr float kExposureSpeed = 1.5f; // per second, in stops' terms
// Ambient occlusion (ao_cs): its reach, where it fades out, and its strength.
constexpr float kAoRadius = 1.6f;      // metres
constexpr float kAoFadeFrom = 120.0f, kAoFadeTo = 220.0f;  // metres from the camera
constexpr float kAoPower = 1.5f;
constexpr DXGI_FORMAT kAo = DXGI_FORMAT_R16G16_FLOAT;  // visibility, distance
// Bounced light (gi_cs, quarter size): how far across the screen it looks
// for what the light bounces off (m), how thick it takes each thing it
// finds to be (m, more further off), how strong the bounce is (1: as it
// would be; a little more stands in for the second bounce, which isn't
// worked out), and where it fades back to the plain shade light.
constexpr float kGiRadius = 10.0f, kGiThickness = 0.8f, kGiStrength = 1.25f;
constexpr float kGiFadeFrom = 90.0f, kGiFadeTo = 160.0f;
constexpr DXGI_FORMAT kGi = DXGI_FORMAT_R16G16B16A16_FLOAT;  // bounce (rgb, of the shade light), visibility
constexpr DXGI_FORMAT kGiDist = DXGI_FORMAT_R16_FLOAT;      // its distances
// The canopy map: what stands round the rider seen from straight above
// (canopy_vs/ps), kCanopySpan metres square at kCanopyTexels, centred on
// the camera's target snapped to kCanopySnap metres (so it holds still as
// the rider goes, and is drawn again only when the snap moves, or every
// kCanopyEvery frames). Its top kCanopyAbove metres over that target,
// kCanopyFar deep. canopy_cs blurs it to kCanopyBlurTexels over a disc of
// kCanopyRadius metres: about how wide a patch of canopy shades a point
// under it from the sky. kCanopyStrength: how much of the sky it hides.
constexpr int kCanopyTexels = 512, kCanopyBlurTexels = 128, kCanopyEvery = 120;
constexpr float kCanopySpan = 112.0f, kCanopySnap = 8.0f, kCanopyAbove = 70.0f, kCanopyNear = 1.0f, kCanopyFar = 180.0f;
constexpr float kCanopyRadius = 7.0f, kCanopyStrength = 0.85f;
// The sky each point round the rider sees (sky_field.hlsli): a grid over
// the canopy map's ground, kSkyGrid points a side (2 m apart, so the map's
// snap moves it by whole points) in kSkyLayers from the land up to kSkyTop
// metres; what stands there as columns, kSkyColumns a side.
constexpr int kSkyGrid = 56, kSkyLayers = 14, kSkyColumns = 128;  // (sky_field.hlsli, sky_trace_cs: the same numbers)
static_assert(kCanopyTexels % kSkyColumns == 0, "whole texels to a column");
static_assert(kCanopyFar - kCanopyNear == 179.0f, "sky_field.hlsli kSkyDepth");
// All of it at once took about 9 ms of one frame on the Xbox (so 30 ms
// frames, 2026-12-25), so it goes over the frames after the canopy map's:
// the undersides, the land, the columns with the sun on them, then the
// grid, kSkyRows rows of points a frame.
// Moved on with the rider, only the kSkyFresh points nearest the side that
// is new (which hardly saw past the map's edge last time) and the new ones
// are traced; the rest are the same points as before.
constexpr int kSkyRows = 8, kSkyFresh = 12;
static_assert(kSkyGrid % kSkyRows == 0, "whole groups of rows");
constexpr float kSkyBehind = 24.0f;  // the grid in use further off than this (m): at once after all
constexpr float kFarAux = 65000.0f;
// Motion blur (mblur_cs): a 108 degree shutter (open 0.3 of the frame), the
// longest streak (pixels at 1080p) and the samples along it.
constexpr float kShutter = 0.3f, kBlurLongest = 24.0f;  // (0.5 and 40 smeared the near ground in the chase view: Xbox 865a8a0)
constexpr int kBlurSamples = 16;  // (the most: one every 1.5 pixels)
// The light shafts (shafts_ps): how far out each ray is marched (m), the
// haze's density (per metre, times Light::haze; more with the sun low,
// below 20 deg: the dust and damp of a morning or evening), and their strength.
// The volumetric fog's grid (froxel.hlsli: the same numbers) and how far
// out it reaches; past it world_ps works the mist out per pixel as before.
constexpr int kFroxW = 240, kFroxH = 135, kFroxD = 64;  // (160 x 90 lost the alpine beams' edges: Xbox 105f5e1)
// How much of each frame's cells goes into the fog (froxel_cs; the rest is
// last frame's): one shadow read per cell at a depth that moves each frame
// flickered under leaves.
constexpr float kFroxShare = 0.12f;
constexpr float kFroxReach = 200.0f;
constexpr float kShaftReach = 150.0f, kShaftHaze = 0.00012f, kShaftLowHaze = 0.0003f, kShaftStrength = 2.0f;    // the aux target's distance where there's only sky
// The beams' strength by the sun's height (its direction's y): eased off as
// it nears the horizon. Only the nearest 150-200 m of air is lit here, and
// with the sun behind a fell, that near air's shadow edge drew a hard line
// across the whole sky (desktop picture 11d40bf, the moor at 5 degrees); in
// life the kilometres of lit air beyond wash it out.
float shaftStrength(float sunY) { return kShaftStrength * (0.25f + 0.75f * std::clamp((sunY - 0.06f) / 0.1f, 0.0f, 1.0f)); }
constexpr DXGI_FORMAT kVel = DXGI_FORMAT_R16G16_FLOAT;  // motion, uv per frame
// Temporal antialiasing: how much of each new frame goes in (the rest is
// the history), the sharpening the composite adds back, and how far the
// camera may jump before the history is thrown away.
constexpr float kTaaWeight = 0.1f;
constexpr float kTaaSharpen = 0.15f;
// The upscaler averages more samples a pixel, so it is softer at 100% than
// the plain antialiasing was; in the simulation (see below) this much more
// brought it nearest the perfect picture, and shimmered no more in motion.
constexpr float kUpSharpen = 0.25f;
// Temporal upscaling (upscale_cs): the new frame's weight for what holds
// still on the screen and for what moves (half a pixel a frame or more),
// and how wide the clip's box is for each (standard deviations). Chosen in
// a simulation of the pass over game pictures, zooming, creeping and
// still: at 70% it came within 1 dB of the old antialiasing at 100%, and
// shimmered less.
constexpr float kUpStill = 0.1f, kUpMoving = 0.2f, kUpClipStill = 2.0f, kUpClipMoving = 1.4f;
constexpr float kGrade = 0.12f;  // how far shadows and highlights lean to the sky's and sun's colours
constexpr float kTaaCut = 30.0f;  // metres
// Contact shadows (contact_cs): the ray towards the sun is this long per
// metre from the camera, at least and at most (m); how thick what it
// passes behind is taken to be, of its length; and where they fade out
// (m from the camera; past that the shadow maps' own detail is enough).
constexpr float kContactPerMetre = 0.03f, kContactLeast = 0.12f, kContactMost = 1.5f, kContactThickness = 0.8f;
constexpr float kContactFadeFrom = 50.0f, kContactFadeTo = 90.0f;
constexpr int kTaaSamples = 8;    // the jitter's cycle
float halton(int i, int base) {
  float f = 1, r = 0;
  for (; i > 0; i /= base) {
    f /= float(base);
    r += f * float(i % base);
  }
  return r;
}

std::string hr(const char* what, HRESULT h) {
  char b[160];
  std::snprintf(b, sizeof b, "%s failed (0x%08lx)", what, static_cast<unsigned long>(h));
  return b;
}

std::string narrow(const wchar_t* w) {
  std::string s;
  for (; *w; w++) s += *w < 128 ? char(*w) : '?';
  return s;
}

#define TRY(call, what)              \
  do {                               \
    HRESULT h_ = (call);             \
    if (FAILED(h_)) {                \
      if (err) *err = hr(what, h_);  \
      return false;                  \
    }                                \
  } while (0)

// OpenGL clip space (z -1..1) to Direct3D's (z 0..1), applied after.
Matrix zToD3d() {
  Matrix m = MatrixIdentity();
  m.m10 = 0.5f;
  m.m14 = 0.5f;
  return m;
}

// What world.hlsli's Frame holds, in the same order.
struct FrameCb {
  Matrix viewProj;
  Matrix cascadeVP[kCascades + 1];  // each shadow map's view (D3D clip space), then the rider's
  float cascadeBias[4];         // one metre in each map's depth
  float cascadeTexel[4];        // each map's texel in metres; 0: not in use
  float sunDir[3], time;
  float sunColor[3], shadowTexel;
  float skyColor[3], meanOff;
  float groundColor[3], glow;
  float fogColor[3], fogStart;
  float camPos[3], fogEnd;
  float horizon[4];
  float invRes[2];   // 1 / the scene target's size (world_ps's motion from SV_Position)
  float pcfLite, cloudOff;
  float tiles[8];    // 1 / each Material slot's photo's tile size, metres (world.hlsli: matScale)
  float materials;   // 1 once the material arrays are loaded
  float sunAz;       // the sun's bearing, atan2(z, x), for the sky table
  float night;       // 1: the biome's own sky colours, no table
  float plants;      // 1 once the plant arrays are loaded
  float skyScale[3]; // the table's radiance to this biome's sky
  float varnish;     // desert varnish down steep rock, 0..1 (Light::varnish)
  Matrix prevViewProj;  // the camera's last frame (no jitter), for motion
  float jitter[2];      // this frame's sub-pixel offset, clip space
  float prevTime;
  float riderUv;       // the part of its slice the rider's map fills (0..1 of the width)
  float weather[4];    // cloud, wet, rain, mist (Light; world.hlsli)
  float mistAt[4];     // the mist's floor (world y), its depth (m)
  float wake[kWakePoints][4];  // the bike and the line behind it (FrameView::wake)
  // Per Material slot, its photos (world.hlsli slotA, slotB; Light::ground).
  float slotA[7][4];   // layer, patches' layer (-1 none), how much they cover, 1 / their size (metres)
  float slotB[7][4];   // key, patches' key, 1 / the patches' tile size, -
  float canopyAt[4];   // the canopy map's corner (x, z), 1 / its span, strength (0 off)
  float mirrors[4];    // x 1: reflections (Renderer::reflections; world.hlsli); y open water's chop (lighting.h gWaterChop); z wet ground mirrors too (gWetMirrors); w 1: real open water (gRealWater)
  float cloudLook0[4]; // the volumetric clouds (core/weather.h CloudLook; x 0: the old clouds)
  float cloudLook1[4];
  float rocks[4];      // the boulders' moss cover, lichen, the moss photo's layer, on (GroundLook; world.hlsli)
  float mossCol[4];    // the moss's colour (rgb), how far it keys the photo
  float grassLook[4];  // the sward (world.hlsli): on, the leaves' reach, how dark under them, the sheen past them
  float grassTip[4];   // the tips' colour, times the land's
  // The trees' bark strips (core/bark.h; world.hlsli bark, barkIndex).
  float bark[kBarkSlots][2][4];
  uint32_t barkIndex[120];  // 16 bits per plant atlas: first strip | count << 8 (world.hlsli barkIndex[30])
  uint32_t plantSlots[64];  // 8 bits per plant atlas: its slot in the plant arrays (the plant pool; world.hlsli plantSlots[16])
  float trailLook[4];   // a trail's bare earth (rgb, sRGB), its slot (Dirt: 4) (world.hlsli trailLook)
  float lightLook[4];   // x 1: the contact shadows (t15) are drawn this frame; y 1: the filmic tone curve; z 1: shadows fade; w their dither's turn (world.hlsli lightLook)
  float farLook[4];     // the far land's cover (farcover.hlsli): fields, patches, lone trees, on (GroundLook)
  float farColA[4];     // its patches' colours (linear)
  float farColB[4];
  float trailShape[4];  // the trail's width, swell, braid, on (GroundLook; world.hlsli trailShape)
  float trailSurf[4];   // its stones, leaves, packed middle
  float trailWorn[4];   // its packed middle's colour (sRGB)
  float floorLook[4];   // the woodland floor: its layer, the patches' layer, how much, on (GroundLook; world.hlsli floorLook)
  float floorTile[4];   // 1 / their tiles, the key, the patches' scale
  float fogVol[4];      // x the volumetric fog's reach (m), 0 off (world.hlsli fogVol)
  float skySide[4];     // how much more of the sky's light the sun's side gives (core/skylight.h); w 1: sunlight through the leaves (gLeafLight)
  float riderLayers[4]; // the rider's and the bike's plant layers: rider, bike, rider2, bike2 (world.hlsli riderLayers)
  float riderLook[4];   // x 1: cloth, gloss and metal on them (Renderer::riderLook); y the nap's sheen, z how far gloss mirrors the sky
  float riderMud[4];    // the mud on them: its colour, how much (FrameView::riderMud; world.hlsli)
  float riderMudLook[4];  // its sheen, its edges' softness, how far it hides them (FrameView::riderMudLook)
  float cloudFront[4];  // a front: the way it travels (x, z), its leading edge along that, its depth, 0 none (world.hlsli; core/weather.h Front)
  float cloudStorm[4];  // its cloud: cover, base, top, extinction
  float frontRain[4];   // the rain under it
  float upscale[4];       // x the 3D picture's size over the output's while upscaled (world.hlsli upscale), else 1
  float windNow[4];     // the one wind (core/wind.h; wind.hlsli): its way (x, z), speed, gustiness
  float windSpot[4];    // the first of the points its shelter is known at (x, z), 1 / how far apart they are, on
  float windTops[WindMap::kPoints][WindMap::kPoints], windNear[WindMap::kPoints][WindMap::kPoints];  // how much of it gets there: at the tree tops, near the ground
  float skyField[4];    // the shade by the sky each place sees (sky_ambient.hlsli): the grid's corner (x, z), y the land map's top, w on
  float skyWide[4];     // the stage's land (core/sky_map.h) in t19: its corner (x, z), 1 / its spans
  float groundAt[4];    // the kept ground (ground_cache.hlsli): its finest texel; while a map is drawn, how far off it is looked at from; -; on
  float groundRing[kGroundRings][4];  // the ground each of its maps holds: least x, z, most x, z
};
static_assert(sizeof(FrameCb) <= kCbSlot, "frame constants outgrew their slot");
static_assert(offsetof(FrameCb, wake) % 16 == 0, "the wake starts a register, as in world.hlsli");
static_assert(offsetof(FrameCb, bark) % 16 == 0, "the bark starts a register, as in world.hlsli");

void put3(float* d, Vector3 v) { d[0] = v.x, d[1] = v.y, d[2] = v.z; }
void putRgb(float* d, Color c) { d[0] = c.r / 255.0f, d[1] = c.g / 255.0f, d[2] = c.b / 255.0f; }

D3D12_SHADER_BYTECODE code(const void* p, size_t n) { return {p, n}; }

// The rider's own shadow map: a box round them, seen from the sun, drawn
// into the first `texels` square of its slice (texels about half the near
// map's, so its shadow is as soft as the rest). The near maps leave the
// rider out, so they can be kept from frame to frame while the rider moves.
struct RiderMap {
  Matrix viewProj = MatrixIdentity();
  float bias = 0, texel = 0;  // texel 0: no map this frame
  int texels = 0;
};

RiderMap riderMapFor(Vector3 dir, Vector3 centre, float radius, float nearTexel, int size) {
  RiderMap out;
  const float span = 2 * radius;
  out.texels = std::clamp(int(std::ceil(span / std::max(nearTexel * 0.5f, 1e-3f))), 64, size);
  out.texel = span / float(out.texels);
  const float back = 300;  // and as far again behind: the ground its shadow falls on
  Camera3D sun{};
  sun.target = centre;
  sun.position = Vector3Add(centre, Vector3Scale(dir, back));
  sun.up = {0, 1, 0};
  sun.fovy = span;
  sun.projection = CAMERA_ORTHOGRAPHIC;
  const double depthFar = back * 2.2;
  out.viewProj = MatrixMultiply(viewMatrix(sun), projectionMatrix(sun, 1, 1, depthFar));
  out.bias = float(1.0 / depthFar);
  return out;
}

// The kept ground's view (planGround). Straight down on the ground round (x, z), halfX by halfZ metres either
// way (x to the right, z down the picture), 1 km up and down from y. GL's
// clip space, as the other views. (Written out: a camera's own matrices
// lose a texel's worth of a far-off place's digits.)
Matrix groundView(float x, float y, float z, float halfX, float halfZ) {
  constexpr float kUp = 1000;
  Matrix m{};
  m.m0 = 1 / halfX, m.m12 = float(-double(x) / halfX);
  m.m9 = -1 / halfZ, m.m13 = float(double(z) / halfZ);
  m.m6 = -1 / kUp, m.m14 = y / kUp;
  m.m15 = 1;
  return m;
}

}  // namespace

// --- what drawStage draws into ---------------------------------------------

class Renderer::Sink : public SceneSink {
 public:
  // motion: record each draw's model for next frame's, and give the
  // shader last frame's (the scene pass).
  Sink(Renderer& r, bool motion = false) : r_(r), motion_(motion) {}
  bool canopy = false;  // drawing the canopy map (a shadow pass, without the land)
  bool canopyLow = false;  // the same, for the lowest surfaces (Renderer::skyField)
  bool landOnly = false;  // drawing the land alone from straight above, depth only (Renderer::skyField)
  Renderer::HeldMap* hold = nullptr;  // a shadow map's draws kept here, not drawn (Renderer::cullDraws)
  void draw(const Mesh& mesh, const Matrix& model) override {
    if (!mesh.gpu) return;
    D3D12_VERTEX_BUFFER_VIEW view;
    D3D12_INDEX_BUFFER_VIEW index;
    UINT count;
    {
      std::lock_guard<std::mutex> l(r_.meshM_);
      auto it = r_.meshes_.find(mesh.gpu);
      if (it == r_.meshes_.end()) return;
      view = it->second.view;
      index = it->second.index;
      count = it->second.count;
      clusters_ = it->second.clusters;
      fine_ = it->second.fine;
      // (Small ones aren't worth it; nor is what flows, or stands in for a tree.)
      if (!fine_ && !it->second.fineAsked && clusters_.count >= kFineClusters && !canopy && (motion_ || hold) && water_ <= 0.5f && !impostor_ &&
          ghost_ <= 0 && r_.meshPatching()) {
        it->second.fineAsked = true;
        r_.askMeshPatches(mesh.gpu, smooth_ > 0.5f || solid_, rider_);
      }
    }
    // The far trees' impostors wait for their own pipeline, after the rest
    // of the world (so the land's depth already hides what it covers).
    if (motion_ && impostor_ && !r_.impostorPso_.empty()) {
      r_.impostorDraws_.push_back({view, count, model, index, {lod_[0], lod_[1], lod_[2], lod_[3]}});
      return;
    }
    // The water waits for its own pass, after everything it shows (water_ps).
    if (motion_ && water_ > 0.5f && r_.waterPso_) {
      r_.waterDraws_.push_back({view, count, model, index, {}});
      return;
    }
    // The canopy map: only what stands on the land (its own pipeline, set
    // before: the land has no tops to hide the sky).
    if (landOnly) {
      if (!solid_) return;
    } else if (canopy) {
      if (solid_) return;
    } else if (!motion_) {
      // The shadow maps: what has no cut-outs goes without a pixel shader.
      const bool solid = solid_ && !impostor_ && r_.shadowSolidLand;
      if (hold) {
        solidNow_ = solid;  // (send notes it)
      } else if (solid != solidNow_) {
        solidNow_ = solid;
        r_.list_->SetPipelineState(solid ? r_.depthSolidPso_.Get() : r_.shadowCutoutPso());
      }
    }
    send(mesh.gpu, view, index, count, model, nullptr, 0);
  }
  // An animal between its poses: its own pipelines, the shadow maps' ones
  // for the end of the map (finish). (Not into the canopy map: that wants
  // what's overhead.)
  void drawMorph(const Mesh& set, const PoseMix& mix, const Matrix& model) override {
    if (!set.gpu || canopy) return;
    if (motion_ ? r_.morphPso_.empty() : !r_.morphDepthPso_) return;
    D3D12_VERTEX_BUFFER_VIEW at[4];
    D3D12_INDEX_BUFFER_VIEW index;
    UINT count;
    {
      std::lock_guard<std::mutex> l(r_.meshM_);
      auto it = r_.meshes_.find(set.gpu);
      if (it == r_.meshes_.end()) return;
      const Renderer::GpuMesh& g = it->second;
      for (int i = 0; i < 4; i++) {
        if (mix.pose[i] < 0 || UINT(mix.pose[i]) >= g.poses) return;
        at[i] = g.view;
        at[i].BufferLocation += UINT64(mix.pose[i]) * g.view.SizeInBytes;
      }
      index = g.index;
      count = g.count;
    }
    clusters_ = {}, fine_ = nullptr;
    // The others' weights in the draw's one spare number, ten bits each
    // (world.hlsli morphed; its top bits stay clear, so it's a finite float).
    uint32_t bits = 0;
    for (int i = 1; i < 4; i++) bits |= uint32_t(std::clamp(mix.w[i], 0.0f, 1.0f) * 1023 + 0.5f) << (10 * (i - 1));
    if (mix.wheel) bits = mix.wheel;  // (bit 30 tells it from those)
    if (motion_) send(set.gpu, at[0], index, count, model, at + 1, bits);
    else animals_.push_back({set.gpu, {at[0], at[1], at[2], at[3]}, index, count, model, bits});
  }

 private:
  void send(unsigned gpu, const D3D12_VERTEX_BUFFER_VIEW& view, const D3D12_INDEX_BUFFER_VIEW& index, UINT count,
            const Matrix& model, const D3D12_VERTEX_BUFFER_VIEW* more, uint32_t mix) {
    float k[kDrawConstants];
    std::memcpy(k, &model, sizeof(Matrix));
    k[16] = water_, k[17] = smooth_, k[18] = ghost_;
    std::memcpy(k + 19, &mix, sizeof mix);
    Matrix prev = model;
    if (motion_) {
      // Last frame's model: the same mesh's same-numbered draw, unless that
      // is somewhere else entirely (the instances changed order).
      std::vector<Matrix>& now = r_.models_[r_.modelsNow_][gpu];
      const size_t n = now.size();
      now.push_back(model);
      auto it = r_.models_[1 - r_.modelsNow_].find(gpu);
      if (it != r_.models_[1 - r_.modelsNow_].end() && n < it->second.size()) {
        const Matrix& p = it->second[n];
        const float dx = p.m12 - model.m12, dy = p.m13 - model.m13, dz = p.m14 - model.m14;
        if (dx * dx + dy * dy + dz * dz < 9.0f) prev = p;
      }
    }
    std::memcpy(k + 20, &prev, sizeof(Matrix));
    std::memcpy(k + kLodConstant, lod_, sizeof lod_);
    if (motion_ || hold) {  // (drawn after, the scene's twice: Renderer::frame)
      static_assert(sizeof(Renderer::SceneDraw::k) == sizeof k, "SceneDraw holds a draw's constants");
      Renderer::SceneDraw sd{view, index, count, {}, ghost_ > 0};
      std::memcpy(sd.k, k, sizeof k);
      if (more) sd.morph = true, std::copy(more, more + 3, sd.more), sd.ghost = false;
      // (The clusters' balls are the world's: only for what is drawn where it was built.)
      static const Matrix kHere = MatrixIdentity();
      if (!more && ghost_ <= 0 && std::memcmp(&model, &kHere, sizeof kHere) == 0) sd.clusters = clusters_;
      if (!more && ghost_ <= 0) sd.fine = fine_;
      if (hold) {
        sd.solid = solidNow_ && !more;
        hold->draws.push_back(sd);
        r_.counting_.shadowDraws++, r_.counting_.shadowTris += count / 3;
        return;
      }
      r_.sceneDraws_.push_back(sd);
      r_.counting_.sceneDraws++, r_.counting_.sceneTris += count / 3;
      return;
    }
    r_.list_->SetGraphicsRoot32BitConstants(1, kDrawConstants, k, 0);
    r_.list_->IASetVertexBuffers(0, 1, &view);
    if (more) r_.list_->IASetVertexBuffers(1, 3, more);
    r_.list_->IASetIndexBuffer(&index);
    r_.list_->DrawIndexedInstanced(count, 1, 0, 0, 0);
    r_.drew(canopy ? "canopy draws" : "shadow draws");
    int& draws = motion_ ? r_.counting_.sceneDraws : r_.counting_.shadowDraws;
    long& tris = motion_ ? r_.counting_.sceneTris : r_.counting_.shadowTris;
    draws++, tris += count / 3;
  }

 public:
  void setWater(bool on) override { water_ = on ? 1.0f : 0.0f; }
  void setSmooth(bool on) override { smooth_ = on ? 1.0f : 0.0f; }
  void setGhost(float alpha) override { ghost_ = alpha; }
  void setImpostor(bool on) override { impostor_ = on; }
  void setSolid(bool on) override { solid_ = on; }
  void setRider(bool on) override { rider_ = on; }
  void setDetailPrepass(bool on) override { detailPre_ = on; }
  void setLodFade(float in, float out, float band) override {
    // (Not into the canopy map: it is blurred, and wants what's overhead whole.)
    const bool on = band > 0 && !canopy && gLodFade;
    lod_[0] = on ? in : 0, lod_[1] = on ? out : 0, lod_[2] = on ? band * 0.5f : 0;
    lod_[3] = float(r_.taaFrame_ & 63);
  }
  // The grass waits for its own pipeline, after the rest of the world (so
  // the land and what stands on it already hide what they cover).
  void drawGrass(const Mesh& clump, const Mesh& inst, int count) override {
    if (!motion_ || !clump.gpu || !inst.gpu || r_.grassPso_.empty()) return;
    std::lock_guard<std::mutex> l(r_.meshM_);
    auto a = r_.meshes_.find(clump.gpu), b = r_.meshes_.find(inst.gpu);
    if (a == r_.meshes_.end() || b == r_.meshes_.end()) return;
    // (A vertex per instance in the second: how many it holds.)
    const UINT n = count >= 0 ? std::min(UINT(count), UINT(b->second.verts)) : UINT(b->second.verts);
    if (n == 0) return;
    r_.grassDraws_.push_back({{a->second.view, b->second.view}, a->second.count, n, a->second.index});
  }
  // The sward's squares: sorted by the graphics card before the scene
  // (sortSward), drawn where the grass is.
  bool drawSward(const Mesh* levels, int n, const Mesh& inst, int count, float dist) override {
    if (!motion_ || n != kSwardLists || !r_.swardCullPso_ || !r_.swardLists_ || r_.swardPso_.empty()) return false;
    std::lock_guard<std::mutex> l(r_.meshM_);
    auto it = r_.meshes_.find(inst.gpu);
    if (it == r_.meshes_.end()) return false;
    if (r_.swardSquares_.empty())
      for (int i = 0; i < n; i++) {
        auto m = r_.meshes_.find(levels[i].gpu);
        if (m == r_.meshes_.end()) return false;
        r_.swardMesh_[i].view = m->second.view, r_.swardMesh_[i].index = m->second.index, r_.swardMesh_[i].count = m->second.count;
      }
    const UINT k = std::min(UINT(std::max(count, 0)), UINT(it->second.verts));
    if (k > 0) r_.swardSquares_.push_back({it->second.view.BufferLocation, k, dist});
    return true;
  }
  // Incidental detail and trees: the scene pass's wait, after the grass; the
  // shadow maps' and the canopy map's for the end of the map (finish).
  void drawDetail(const Mesh& model, const Mesh& inst, int first, int count) override {
    if (!model.gpu || !inst.gpu || count <= 0) return;
    if (landOnly || (canopy && !(canopyLow ? r_.canopyLowDetailPso_ : r_.canopyDetailPso_))) return;
    Renderer::DetailDraw dd;
    {
      std::lock_guard<std::mutex> l(r_.meshM_);
      auto a = r_.meshes_.find(model.gpu), b = r_.meshes_.find(inst.gpu);
      if (a == r_.meshes_.end() || b == r_.meshes_.end()) return;
      dd = {{a->second.view, b->second.view}, a->second.count, UINT(first), UINT(count), a->second.index,
            {lod_[0], lod_[1], lod_[2], lod_[3]}, detailPre_, a->second.ball};
      dd.plants = a->second.plants;
    }
    if (motion_) {
      if (!r_.detailPso_.empty()) r_.detailDraws_.push_back(dd);
      return;
    }
    if (canopy || r_.detailDepthPso_) instanced_.push_back(dd);
  }
  // Models in patches (patches.h): chosen on the GPU with the rest of the
  // pass's culling (Renderer::cullPatches), so only where that is.
  bool takesPatches() const override { return !canopy && (motion_ || hold) && r_.patching(); }
  void drawPatches(const Mesh& model, const Mesh& inst, int first, int count, const Vector4* at) override {
    if (!model.gpu || !inst.gpu || count <= 0 || !takesPatches()) return;
    Renderer::DetailDraw dd;
    {
      std::lock_guard<std::mutex> l(r_.meshM_);
      auto a = r_.meshes_.find(model.gpu), b = r_.meshes_.find(inst.gpu);
      if (a == r_.meshes_.end() || b == r_.meshes_.end() || !a->second.patches) return;
      dd = {{a->second.view, b->second.view}, a->second.count, UINT(first), UINT(count), a->second.index,
            {lod_[0], lod_[1], lod_[2], lod_[3]}, detailPre_, a->second.ball};
      dd.patches = a->second.patches, dd.patchesAt = a->second.patchesAt, dd.at = at, dd.plants = a->second.plants;
    }
    if (!motion_) instanced_.push_back(dd);
    else if (!r_.detailPso_.empty()) r_.detailDraws_.push_back(dd);
  }
  // Ends a shadow map or the canopy map: its animals (drawMorph), then its
  // instanced draws, each all under one pipeline. (Drawn as they came, with the pipeline changed and changed
  // back round each, the Xbox now and then drew nothing at all for one, or
  // for dozens: whole trees' shadows flickered.)
  void finish() {
    if (hold) {
      for (const Animal& a : animals_) send(a.gpu, a.at[0], a.index, a.count, a.model, a.at + 1, a.mix);
      animals_.clear();
      for (const Renderer::DetailDraw& dd : instanced_) r_.counting_.shadowDraws++, r_.counting_.shadowTris += dd.patches ? 0 : long(dd.indices / 3) * long(dd.count);
      hold->detail.swap(instanced_);
      instanced_.clear();
      return;
    }
    if (!animals_.empty()) r_.list_->SetPipelineState(r_.morphDepthPso_.Get());
    for (const Animal& a : animals_) send(a.gpu, a.at[0], a.index, a.count, a.model, a.at + 1, a.mix);
    animals_.clear();
    if (instanced_.empty()) return;
    r_.list_->SetPipelineState(canopyLow ? r_.canopyLowDetailPso_.Get() : canopy ? r_.canopyDetailPso_.Get() : r_.detailDepthPso_.Get());
    for (const Renderer::DetailDraw& dd : instanced_) {
      detailConstants(r_.list_.Get(), canopy ? nullptr : dd.lod);
      r_.list_->IASetVertexBuffers(0, 2, dd.views);
      r_.list_->IASetIndexBuffer(&dd.index);
      r_.list_->DrawIndexedInstanced(dd.indices, dd.count, 0, 0, dd.first);
      r_.drew(canopy ? "canopy trees" : "shadow detail");
      if (!canopy) r_.counting_.shadowDraws++, r_.counting_.shadowTris += long(dd.indices / 3) * long(dd.count);
    }
    instanced_.clear();
  }
  // The shadow maps' and the canopy map's for an instanced draw; lod: its cross-fade, if any.
  static void detailConstants(ID3D12GraphicsCommandList* l, const float* lod) {
    float k[kDrawConstants] = {};
    const Matrix id = MatrixIdentity();
    std::memcpy(k, &id, sizeof(Matrix));
    k[19] = gDetailReach;
    std::memcpy(k + 20, &id, sizeof(Matrix));
    if (lod) std::memcpy(k + kLodConstant, lod, 4 * sizeof(float));
    l->SetGraphicsRoot32BitConstants(1, kDrawConstants, k, 0);
  }

 private:
  Renderer::Clusters clusters_;  // of the mesh being sent
  std::shared_ptr<const Renderer::FinePatches> fine_;
  static constexpr UINT kFineClusters = 4;
  bool rider_ = false;
  struct Animal {
    unsigned gpu;
    D3D12_VERTEX_BUFFER_VIEW at[4];
    D3D12_INDEX_BUFFER_VIEW index;
    UINT count;
    Matrix model;
    uint32_t mix;
  };
  Renderer& r_;
  std::vector<Animal> animals_;  // finish()'s
  std::vector<Renderer::DetailDraw> instanced_;  // finish()'s
  bool impostor_ = false;
  bool solid_ = false, solidNow_ = false;  // asked for; the shadow pipeline now set (a new Sink: the cut-outs')
  bool detailPre_ = false;  // instanced draws through the depth pre-pass too (setDetailPrepass)
  bool motion_;
  float water_ = 0, smooth_ = 0, ghost_ = 0;
  float lod_[4] = {};  // setLodFade's, as world.hlsli lodFade has it
};

// --- set-up -------------------------------------------------------------------

Renderer::Renderer() = default;

Renderer::~Renderer() {
  stopLoading_ = pipes_.stop = true;
  if (pipelineJob_.valid()) pipelineJob_.wait();
  if (materialJob_.valid()) materialJob_.wait();
  waitPhotos();
  if (blockJob_.valid()) blockJob_.wait();
  finishShots();
  {
    std::lock_guard<std::mutex> l(patchM_);
    patchStop_ = true;
  }
  patchCv_.notify_all();
  for (std::thread& t : patchers_) t.join();
  if (gRenderer == this) {
    setMeshBackend(nullptr);
    gRenderer = nullptr;
  }
  if (device_) waitIdle();
  if (releaser_.joinable()) {
    {
      std::lock_guard<std::mutex> l(relM_);
      relStop_ = true;
    }
    relCv_.notify_one();
    releaser_.join();
  }
  if (fenceEvent_) CloseHandle(fenceEvent_);
}

bool Renderer::init(bool warp, std::string* err) {
  TRY(CreateDXGIFactory2(0, IID_PPV_ARGS(&factory_)), "CreateDXGIFactory2");
  Com<IDXGIAdapter1> adapter;
  if (!warp) {
    // The first hardware adapter that makes a feature level 11.0 device.
    for (UINT i = 0; factory_->EnumAdapters1(i, &adapter) != DXGI_ERROR_NOT_FOUND; i++, adapter.Reset()) {
      DXGI_ADAPTER_DESC1 d;
      adapter->GetDesc1(&d);
      if (d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) continue;
      if (SUCCEEDED(D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&device_)))) {
        adapter_ = narrow(d.Description);
        break;
      }
    }
  }
  if (!device_) {
    Com<IDXGIAdapter> w;
    TRY(factory_->EnumWarpAdapter(IID_PPV_ARGS(&w)), "EnumWarpAdapter");
    TRY(D3D12CreateDevice(w.Get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&device_)), "D3D12CreateDevice (WARP)");
    DXGI_ADAPTER_DESC d;
    w->GetDesc(&d);
    adapter_ = narrow(d.Description);
    warp_ = true;
  }

  D3D12_COMMAND_QUEUE_DESC qd{};
  qd.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
  TRY(device_->CreateCommandQueue(&qd, IID_PPV_ARGS(&queue_)), "CreateCommandQueue");
  for (auto& a : alloc_)
    TRY(device_->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&a)), "CreateCommandAllocator");
  TRY(device_->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, alloc_[0].Get(), nullptr, IID_PPV_ARGS(&list_)),
      "CreateCommandList");
  list_->Close();
  TRY(device_->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence_)), "CreateFence");
  fenceEvent_ = CreateEventEx(nullptr, nullptr, 0, EVENT_ALL_ACCESS);
  // The compute queue, for the passes after the scene: the GPU runs its
  // work alongside the main queue's (the Xbox's GPU shows 8 engines, and
  // the shadow maps leave most of its ALUs idle). Its list is a compute
  // list; with asyncCompute off the same passes go in the main list.
  {
    D3D12_COMMAND_QUEUE_DESC cd{};
    cd.Type = D3D12_COMMAND_LIST_TYPE_COMPUTE;
    TRY(device_->CreateCommandQueue(&cd, IID_PPV_ARGS(&computeQueue_)), "CreateCommandQueue (compute)");
    for (auto& a : computeAlloc_)
      TRY(device_->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COMPUTE, IID_PPV_ARGS(&a)),
          "CreateCommandAllocator (compute)");
    TRY(device_->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COMPUTE, computeAlloc_[0].Get(), nullptr,
                                   IID_PPV_ARGS(&computeList_)),
        "CreateCommandList (compute)");
    computeList_->Close();
    TRY(device_->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&computeFence_)), "CreateFence (compute)");
  }
  // The present queue: the swap chain's, so that a frame is presented as
  // soon as its composite is done without the main queue (already on the
  // next frame) waiting for it. High priority: its work is a copy.
  {
    D3D12_COMMAND_QUEUE_DESC pd{};
    pd.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
    pd.Priority = D3D12_COMMAND_QUEUE_PRIORITY_HIGH;
    if (FAILED(device_->CreateCommandQueue(&pd, IID_PPV_ARGS(&presentQueue_)))) {
      pd.Priority = D3D12_COMMAND_QUEUE_PRIORITY_NORMAL;
      TRY(device_->CreateCommandQueue(&pd, IID_PPV_ARGS(&presentQueue_)), "CreateCommandQueue (present)");
    }
    for (auto& a : presentAlloc_)
      TRY(device_->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&a)),
          "CreateCommandAllocator (present)");
    TRY(device_->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, presentAlloc_[0].Get(), nullptr,
                                   IID_PPV_ARGS(&presentList_)),
        "CreateCommandList (present)");
    presentList_->Close();
    TRY(device_->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&presentFence_)), "CreateFence (present)");
  }

  auto heap = [&](D3D12_DESCRIPTOR_HEAP_TYPE t, UINT n, bool visible, Com<ID3D12DescriptorHeap>& out) {
    D3D12_DESCRIPTOR_HEAP_DESC d{};
    d.Type = t;
    d.NumDescriptors = n;
    d.Flags = visible ? D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE : D3D12_DESCRIPTOR_HEAP_FLAG_NONE;
    return device_->CreateDescriptorHeap(&d, IID_PPV_ARGS(&out));
  };
  TRY(heap(D3D12_DESCRIPTOR_HEAP_TYPE_RTV, kRtvCount, false, rtvHeap_), "RTV heap");
  TRY(heap(D3D12_DESCRIPTOR_HEAP_TYPE_DSV, kDsvCount, false, dsvHeap_), "DSV heap");
  TRY(heap(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, kSrvCount * kSrvSets + kRing * kFrames, true, srvHeap_), "SRV heap");
  rtvStep_ = device_->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
  dsvStep_ = device_->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_DSV);
  srvStep_ = device_->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
  // Every slot an empty 2D view to start, so every table is whole.
  for (int i = 0; i < kSrvCount; i++) {
    D3D12_SHADER_RESOURCE_VIEW_DESC sv{};
    sv.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    sv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
    sv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    sv.Texture2D.MipLevels = 1;
    srvAll(i, nullptr, &sv);
  }

  // The frame constants, mapped for good.
  D3D12_HEAP_PROPERTIES up{};
  up.Type = D3D12_HEAP_TYPE_UPLOAD;
  D3D12_RESOURCE_DESC bd{};
  bd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
  bd.Width = kCbSlot * kPassSlots * kFrames;
  bd.Height = bd.DepthOrArraySize = bd.MipLevels = 1;
  bd.SampleDesc.Count = 1;
  bd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
  TRY(device_->CreateCommittedResource(&up, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_GENERIC_READ, nullptr,
                                       IID_PPV_ARGS(&frameCb_)),
      "frame constants");
  D3D12_RANGE none{0, 0};
  TRY(frameCb_->Map(0, &none, reinterpret_cast<void**>(&frameCbData_)), "Map (frame constants)");

  // The GPU's clock, read at the start and after each pass. Timing is a
  // nicety: if any of it fails the game draws on untimed.
  {
    D3D12_QUERY_HEAP_DESC qh{};
    qh.Type = D3D12_QUERY_HEAP_TYPE_TIMESTAMP;
    qh.Count = kStamps * kFrames;
    D3D12_HEAP_PROPERTIES rb{};
    rb.Type = D3D12_HEAP_TYPE_READBACK;
    D3D12_RESOURCE_DESC sd = bd;
    sd.Width = sizeof(uint64_t) * kStamps * kFrames;
    if (FAILED(queue_->GetTimestampFrequency(&stampHz_)) || stampHz_ == 0 ||
        FAILED(device_->CreateQueryHeap(&qh, IID_PPV_ARGS(&stamps_))) ||
        FAILED(device_->CreateCommittedResource(&rb, D3D12_HEAP_FLAG_NONE, &sd, D3D12_RESOURCE_STATE_COPY_DEST,
                                                nullptr, IID_PPV_ARGS(&stampsBack_)))) {
      stamps_.Reset();
      stampsBack_.Reset();
    }
  }

  {
    D3D12_HEAP_PROPERTIES rb{};
    rb.Type = D3D12_HEAP_TYPE_READBACK;
    D3D12_RESOURCE_DESC md = bd;
    md.Width = 256;
    void* at = nullptr;
    if (SUCCEEDED(device_->CreateCommittedResource(&rb, D3D12_HEAP_FLAG_NONE, &md, D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                                   IID_PPV_ARGS(&marks_))) &&
        SUCCEEDED(marks_->Map(0, nullptr, &at)))
      marksRead_ = static_cast<const volatile uint32_t*>(at);  // (kept mapped)
    else
      marks_.Reset();
  }

  loadMark("D3D12 device");
  {
    // What this GPU says it can do: the Xbox's documentation leaves some of it out.
    D3D12_FEATURE_DATA_D3D12_OPTIONS o{};
    D3D12_FEATURE_DATA_D3D12_OPTIONS1 o1{};
    std::string can = "GPU features:";
    if (SUCCEEDED(device_->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, &o, sizeof o)))
      can += " binding tier " + std::to_string(int(o.ResourceBindingTier)) + ", tiled tier " + std::to_string(int(o.TiledResourcesTier)) +
             ", conservative tier " + std::to_string(int(o.ConservativeRasterizationTier)) + ", typed UAV loads " + (o.TypedUAVLoadAdditionalFormats ? "yes" : "no");
    if (SUCCEEDED(device_->CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS1, &o1, sizeof o1)))
      can += std::string(", wave ops ") + (o1.WaveOps ? "yes" : "no") + " (lanes " + std::to_string(o1.WaveLaneCountMin) + "-" + std::to_string(o1.WaveLaneCountMax) + ")";
    else
      can += ", wave ops not known to it";
    // (It answers with the highest it has up to the one asked about, and refuses ones it hasn't heard of.)
    for (const int ask : {0x66, 0x65, 0x64, 0x62, 0x60, 0x51}) {
      D3D12_FEATURE_DATA_SHADER_MODEL sm{D3D_SHADER_MODEL(ask)};
      if (FAILED(device_->CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &sm, sizeof sm))) continue;
      can += ", shader model " + std::to_string(int(sm.HighestShaderModel) >> 4) + "." + std::to_string(int(sm.HighestShaderModel) & 15);
      break;
    }
    loadMark(can);
  }
  pipes_.open(device_.Get());
  if (!makePipelines(err) || !makeShadow(shadowSize_, err)) return false;
  // (Read by pixel shaders and the clouds' march, a compute pass.)
  if (!(skyLut_ = texture(kSkyLutW, kSkyLutH, kHdr, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, kAllRead, 1, nullptr, err,
                          "sky table")))
    return false;
  if (!makeClouds(err) || !makeSward(err)) return false;
  makeCull();
  if (!cullMade_) loadMark("GPU culling: couldn't make its buffers; everything drawn as before");
  // The volumetric fog's grid: one size whatever the resolution.
  if (!(froxIn_ = texture(kFroxW, kFroxH * kFroxD, kHdr, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, kRest, 1, nullptr, err,
                          "volumetric fog cells")))
    return false;
  if (!(froxSum_ = texture(kFroxW, kFroxH * kFroxD, kHdr, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, kRest, 1, nullptr, err,
                           "volumetric fog sums")))
    return false;
  for (auto& h : froxHist_)
    if (!(h = texture(kFroxW, kFroxH * kFroxD, kHdr, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, kRest, 1, nullptr, err,
                      "volumetric fog history")))
      return false;
  device_->CreateRenderTargetView(froxIn_.Get(), nullptr, rtv(kRtvFroxel));
  device_->CreateRenderTargetView(skyLut_.Get(), nullptr, rtv(kRtvSkyLut));
  {
    srvAll(kSrvSkyLut, skyLut_.Get(), nullptr);
  }
  // The photo materials, if they have been built (tools/materials.py);
  // without them the world draws in its plain colours.
  std::string matErr;
  loadMark("D3D12 device and first targets");
  loadMaterials(materialsRoot(), &matErr);  // (finished later when deferMaterials)

  if (!makeArena(err)) return false;
  gRenderer = this;
  static const MeshBackend backend{&Renderer::uploadMesh, &Renderer::unloadMesh, &Renderer::reserveMesh,
                                   &Renderer::appendMesh, &Renderer::flushMeshes, &Renderer::settleMeshes,
                                   &Renderer::uploadMorph, &Renderer::uploadPatches, &Renderer::wantGround};
  setMeshBackend(&backend);
  return true;
}

// The root signatures, and the 2D's pipeline (all the title card and the
// first ride screen need); the rest are asked for here and made by
// pipelineJob_, on a thread of its own (pipelines.h), till finishPipelines.
bool Renderer::makePipelines(std::string* err) {
  auto serialize = [&](const D3D12_ROOT_SIGNATURE_DESC& rs, Com<ID3D12RootSignature>& out) {
    Com<ID3DBlob> blob, errors;
    HRESULT h = D3D12SerializeRootSignature(&rs, D3D_ROOT_SIGNATURE_VERSION_1, &blob, &errors);
    if (FAILED(h)) return h;
    return device_->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(), IID_PPV_ARGS(&out));
  };
  auto sampler = [](D3D12_FILTER f, UINT reg) {
    D3D12_STATIC_SAMPLER_DESC s{};
    s.Filter = f;
    s.AddressU = s.AddressV = s.AddressW = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
    s.MaxLOD = D3D12_FLOAT32_MAX;
    s.ShaderRegister = reg;
    s.ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
    return s;
  };

  // The world: frame constants, per-draw constants, the shadow map and the
  // material arrays and the sky table (t0..t4).
  {
    // (And the canopy map, t12 t13, and the clouds' weather map, t14,
    // further along the heap.)
    // (And the contact shadows, t15.)
    // (And the sky each place sees, t16 to t19, and the kept ground, t20 to t22.)
    D3D12_DESCRIPTOR_RANGE range[6] = {{D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 5, 0, 0, 0},
                                       {D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 2, 12, 0, UINT(kSrvCanopy - kSrvShadow)},
                                       {D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 14, 0, UINT(kSrvCloudMap - kSrvShadow)},
                                       {D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 15, 0, UINT(kSrvContact - kSrvShadow)},
                                       {D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 4, 16, 0, UINT(kSrvSkyField - kSrvShadow)},
                                       {D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 3, 20, 0, UINT(kSrvGround - kSrvShadow)}};
    // The plants' arrays on their own (t5..t7), for the shadow maps too.
    // And the far trees' impostors (t10, t11) next to them in the heap.
    D3D12_DESCRIPTOR_RANGE plantRange[2] = {{D3D12_DESCRIPTOR_RANGE_TYPE_SRV, UINT(kPlantTextures), 5, 0, 0},
                                            {D3D12_DESCRIPTOR_RANGE_TYPE_SRV, UINT(kImpostorTextures), 10, 0, UINT(kPlantTextures)}};
    // What's under the water (t8, t9): the water pass's.
    D3D12_DESCRIPTOR_RANGE waterRange{D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 2, 8, 0, 0};
    D3D12_ROOT_PARAMETER p[5]{};
    p[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
    p[0].Descriptor.ShaderRegister = 0;
    p[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    p[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    p[1].Constants.ShaderRegister = 1;
    p[1].Constants.Num32BitValues = kDrawConstants;
    p[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    p[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    p[2].DescriptorTable.NumDescriptorRanges = 6;
    p[2].DescriptorTable.pDescriptorRanges = range;
    p[2].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
    p[3].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    p[3].DescriptorTable.NumDescriptorRanges = 2;
    p[3].DescriptorTable.pDescriptorRanges = plantRange;
    p[3].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
    p[4].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    p[4].DescriptorTable.NumDescriptorRanges = 1;
    p[4].DescriptorTable.pDescriptorRanges = &waterRange;
    p[4].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
    // (s3: the shadow maps' cut-outs, one bilinear read: depth_lin_ps.)
    D3D12_STATIC_SAMPLER_DESC s[4] = {sampler(D3D12_FILTER_MIN_MAG_MIP_POINT, 1),
                                      sampler(D3D12_FILTER_ANISOTROPIC, 0),
                                      sampler(D3D12_FILTER_COMPARISON_MIN_MAG_LINEAR_MIP_POINT, 2),
                                      sampler(D3D12_FILTER_MIN_MAG_LINEAR_MIP_POINT, 3)};
    s[3].AddressU = s[3].AddressV = s[3].AddressW = D3D12_TEXTURE_ADDRESS_MODE_WRAP;
    s[1].AddressU = s[1].AddressV = s[1].AddressW = D3D12_TEXTURE_ADDRESS_MODE_WRAP;
    s[1].MaxAnisotropy = 8;
    s[2].ComparisonFunc = D3D12_COMPARISON_FUNC_LESS_EQUAL;  // lit where the map's depth is behind
    D3D12_ROOT_SIGNATURE_DESC rs{5, p, 4, s, D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT};
    TRY(serialize(rs, worldSig_), "world root signature");
  }
  // The full-screen passes: up to kPostK constants and four textures.
  {
    D3D12_DESCRIPTOR_RANGE range{D3D12_DESCRIPTOR_RANGE_TYPE_SRV, kTable, 0, 0, 0};
    D3D12_ROOT_PARAMETER p[2]{};
    p[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    p[0].Constants.ShaderRegister = 0;
    p[0].Constants.Num32BitValues = kPostK;
    p[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    p[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    p[1].DescriptorTable.NumDescriptorRanges = 1;
    p[1].DescriptorTable.pDescriptorRanges = &range;
    p[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
    D3D12_STATIC_SAMPLER_DESC s = sampler(D3D12_FILTER_MIN_MAG_MIP_LINEAR, 0);
    // Input layouts for the 2D's vertices; the full-screen passes have none.
    D3D12_ROOT_SIGNATURE_DESC rs{2, p, 1, &s, D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT};
    TRY(serialize(rs, postSig_), "post root signature");
  }
  // The compute passes: kPostK constants, 8 textures in and 2 out (post_cs.hlsli).
  {
    D3D12_DESCRIPTOR_RANGE in{D3D12_DESCRIPTOR_RANGE_TYPE_SRV, UINT(kComputeIn), 0, 0, 0};
    D3D12_DESCRIPTOR_RANGE out{D3D12_DESCRIPTOR_RANGE_TYPE_UAV, UINT(kComputeOut), 0, 0, 0};
    D3D12_ROOT_PARAMETER p[3]{};
    p[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    p[0].Constants.ShaderRegister = 0;
    p[0].Constants.Num32BitValues = kPostK;
    p[0].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    p[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    p[1].DescriptorTable.NumDescriptorRanges = 1;
    p[1].DescriptorTable.pDescriptorRanges = &in;
    p[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    p[2].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    p[2].DescriptorTable.NumDescriptorRanges = 1;
    p[2].DescriptorTable.pDescriptorRanges = &out;
    p[2].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    // (s1, wrapping: the clouds' noise, which tiles.)
    D3D12_STATIC_SAMPLER_DESC s[2] = {sampler(D3D12_FILTER_MIN_MAG_MIP_LINEAR, 0), sampler(D3D12_FILTER_MIN_MAG_MIP_LINEAR, 1)};
    s[0].ShaderVisibility = s[1].ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    s[1].AddressU = s[1].AddressV = s[1].AddressW = D3D12_TEXTURE_ADDRESS_MODE_WRAP;
    D3D12_ROOT_SIGNATURE_DESC rs{3, p, 2, s, D3D12_ROOT_SIGNATURE_FLAG_NONE};
    TRY(serialize(rs, computeSig_), "compute root signature");
  }
  // What a pass can't see left out (cull_instances_cs, cull_clusters_cs):
  // the view, a run's constants, and buffers named by address.
  {
    D3D12_DESCRIPTOR_RANGE pyramid{D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 2, 0, 0};
    D3D12_ROOT_PARAMETER p[8]{};
    p[7].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;  // (cull_patches_cs: the instances)
    p[7].Descriptor.ShaderRegister = 3;
    p[6].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    p[6].DescriptorTable = {1, &pyramid};
    p[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
    p[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    p[1].Constants.ShaderRegister = 1;
    p[1].Constants.Num32BitValues = 5;
    p[2].ParameterType = p[3].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
    p[3].Descriptor.ShaderRegister = 1;
    p[4].ParameterType = p[5].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
    p[5].Descriptor.ShaderRegister = 1;
    for (auto& q : p) q.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    D3D12_ROOT_SIGNATURE_DESC rs{8, p, 0, nullptr, D3D12_ROOT_SIGNATURE_FLAG_NONE};
    TRY(serialize(rs, cullSig_), "culling root signature");
  }
  // The sward's sorting (grass_cull_cs): its constants, a square's clumps, the
  // lists and their draws, all buffers named by address.
  {
    D3D12_ROOT_PARAMETER p[4]{};
    // (Its constants in a buffer: with them in the root signature the Xbox's
    // driver fails making the pipeline, and the game goes with it.)
    p[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
    p[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
    p[2].ParameterType = p[3].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
    p[3].Descriptor.ShaderRegister = 1;
    for (auto& q : p) q.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    D3D12_ROOT_SIGNATURE_DESC rs{4, p, 0, nullptr, D3D12_ROOT_SIGNATURE_FLAG_NONE};
    TRY(serialize(rs, swardSig_), "grass sorting root signature");
  }
  // The 2D, blended into its overlay (from clear: premultiplied, for the composite).
  {
    static const D3D12_INPUT_ELEMENT_DESC uiLayout[] = {
        {"POSITION", 0, DXGI_FORMAT_R32G32_FLOAT, 0, 0, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0},
        {"TEXCOORD", 0, DXGI_FORMAT_R32G32_FLOAT, 0, 8, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0},
        {"COLOR", 0, DXGI_FORMAT_R8G8B8A8_UNORM, 0, 16, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0},
    };
    static_assert(sizeof(Vertex2D) == 20, "the 2D's vertex layout changed");
    D3D12_GRAPHICS_PIPELINE_STATE_DESC p{};
    p.pRootSignature = postSig_.Get();
    p.VS = code(g_ui_vs, sizeof g_ui_vs);
    p.PS = code(g_ui_ps, sizeof g_ui_ps);
    p.InputLayout = {uiLayout, 3};
    D3D12_RENDER_TARGET_BLEND_DESC& b = p.BlendState.RenderTarget[0];
    b.BlendEnable = TRUE;
    b.SrcBlend = D3D12_BLEND_SRC_ALPHA;
    b.DestBlend = D3D12_BLEND_INV_SRC_ALPHA;
    b.BlendOp = D3D12_BLEND_OP_ADD;
    b.SrcBlendAlpha = D3D12_BLEND_ONE;
    b.DestBlendAlpha = D3D12_BLEND_INV_SRC_ALPHA;
    b.BlendOpAlpha = D3D12_BLEND_OP_ADD;
    b.LogicOp = D3D12_LOGIC_OP_NOOP;
    b.RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
    p.SampleMask = 0xFFFFFFFF;
    p.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
    p.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
    p.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
    p.NumRenderTargets = 1;
    p.RTVFormats[0] = kColour;
    p.SampleDesc.Count = 1;
    pipes_.add(p, &uiPso_, "2D pipeline");
    if (!pipes_.run(err)) return false;
    loadMark("the 2D's pipeline");
  }
  auto computePso = [&](const void* cs, size_t n, Com<ID3D12PipelineState>& out, const char* what) {
    D3D12_COMPUTE_PIPELINE_STATE_DESC c{};
    c.pRootSignature = computeSig_.Get();
    c.CS = code(cs, n);
    pipes_.add(c, &out, what);
  };
  computePso(g_ao_cs, sizeof g_ao_cs, aoPso_, "occlusion pipeline");
  computePso(g_ao_blur_cs, sizeof g_ao_blur_cs, aoBlurPso_, "occlusion pipeline");
  computePso(g_gi_cs, sizeof g_gi_cs, giPso_, "bounced light pipeline");
  computePso(g_gi_blur_cs, sizeof g_gi_blur_cs, giBlurPso_, "bounced light pipeline");
  {
    D3D12_COMPUTE_PIPELINE_STATE_DESC c{};
    c.pRootSignature = swardSig_.Get();
    c.CS = code(g_grass_cull_cs, sizeof g_grass_cull_cs);
    pipes_.add(c, &swardCullPso_, "grass sorting pipeline", false);
  }
  computePso(g_contact_cs, sizeof g_contact_cs, contactPso_, "contact shadows pipeline");
  // (Without them everything is drawn, as it was.)
  {
    D3D12_COMPUTE_PIPELINE_STATE_DESC c{};
    c.pRootSignature = cullSig_.Get();
    c.CS = code(g_cull_instances_cs, sizeof g_cull_instances_cs);
    pipes_.add(c, &cullInstancesPso_, "culling pipeline (instances)", false);
    c.CS = code(g_cull_clusters_cs, sizeof g_cull_clusters_cs);
    pipes_.add(c, &cullClustersPso_, "culling pipeline (clusters)", false);
    c.CS = code(g_cull_patches_cs, sizeof g_cull_patches_cs);
    pipes_.add(c, &cullPatchesPso_, "culling pipeline (patches)", false);
    c.CS = code(g_cull_meshes_cs, sizeof g_cull_meshes_cs);
    pipes_.add(c, &cullMeshesPso_, "culling pipeline (meshes in patches)", false);
    c.pRootSignature = computeSig_.Get();
    c.CS = code(g_pyramid_cs, sizeof g_pyramid_cs);
    pipes_.add(c, &pyramidPso_, "depth pyramid pipeline", false);
  }
  computePso(g_cloud_noise_cs, sizeof g_cloud_noise_cs, cloudNoisePso_, "clouds pipeline");
  computePso(g_cloud_map_cs, sizeof g_cloud_map_cs, cloudMapPso_, "clouds pipeline");
  computePso(g_clouds_cs, sizeof g_clouds_cs, cloudsPso_, "clouds pipeline");
  computePso(g_clouds_tc_cs, sizeof g_clouds_tc_cs, cloudsTcPso_, "clouds pipeline");
  computePso(g_canopy_cs, sizeof g_canopy_cs, canopyBlurPso_, "canopy pipeline");
  computePso(g_sky_columns_cs, sizeof g_sky_columns_cs, skyColumnsPso_, "sky field pipeline");
  computePso(g_sky_sun_cs, sizeof g_sky_sun_cs, skySunPso_, "sky field pipeline");
  computePso(g_sky_trace_cs, sizeof g_sky_trace_cs, skyTracePso_, "sky field pipeline");
  computePso(g_resolve_cs, sizeof g_resolve_cs, resolvePso_, "resolve pipeline");
  computePso(g_upscale_cs, sizeof g_upscale_cs, upscalePso_, "upscaling pipeline");
  computePso(g_mblur_cs, sizeof g_mblur_cs, mblurPso_, "motion blur pipeline");
  computePso(g_froxel_cs, sizeof g_froxel_cs, froxelSumPso_, "volumetric fog pipeline");
  computePso(g_bloom_down_cs, sizeof g_bloom_down_cs, bloomDownPso_, "bloom pipeline");
  computePso(g_bloom_up_cs, sizeof g_bloom_up_cs, bloomUpPso_, "bloom pipeline");
  computePso(g_exposure_cs, sizeof g_exposure_cs, exposurePso_, "exposure pipeline");
  computePso(g_blur_cs, sizeof g_blur_cs, blurPso_, "blur pipeline");
  computePso(g_composite_cs, sizeof g_composite_cs, compPso_, "composite pipeline");

  // The shadow map: depth only, the world's vertices.
  D3D12_GRAPHICS_PIPELINE_STATE_DESC d{};
  d.pRootSignature = worldSig_.Get();
  d.VS = code(g_depth_vs, sizeof g_depth_vs);
  d.PS = code(g_depth_ps, sizeof g_depth_ps);  // (the plants' cut-outs)
  d.InputLayout = {kWorldLayout, kWorldLayoutCount};
  d.SampleMask = 0xFFFFFFFF;
  d.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
  d.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
  d.RasterizerState.DepthClipEnable = TRUE;
  d.DepthStencilState.DepthEnable = TRUE;
  d.DepthStencilState.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ALL;
  d.DepthStencilState.DepthFunc = D3D12_COMPARISON_FUNC_LESS_EQUAL;
  d.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
  d.NumRenderTargets = 0;
  d.DSVFormat = DXGI_FORMAT_D32_FLOAT;
  d.SampleDesc.Count = 1;
  pipes_.add(d, &depthPso_, "shadow pipeline");
  // The same with the cut-outs read plainly, and for what has none (the
  // land): the position alone and no pixel shader.
  d.PS = code(g_depth_lin_ps, sizeof g_depth_lin_ps);
  pipes_.add(d, &depthLinPso_, "shadow pipeline (linear cut-outs)");
  // What is between poses (an animal: SceneSink::drawMorph).
  {
    D3D12_GRAPHICS_PIPELINE_STATE_DESC dm = d;
    dm.VS = code(g_depth_morph_vs, sizeof g_depth_morph_vs);
    dm.InputLayout = {kMorphLayout, kMorphLayoutCount};
    pipes_.add(dm, &morphDepthPso_, "shadow pipeline (animals)", false);
  }
  d.VS = code(g_depth_solid_vs, sizeof g_depth_solid_vs);
  d.PS = {};
  pipes_.add(d, &depthSolidPso_, "shadow pipeline (solid)");
  // Incidental detail's (core/detail.h): its own vertex shader, two
  // streams, the cut-outs read plainly.
  {
    D3D12_GRAPHICS_PIPELINE_STATE_DESC dd = d;
    dd.VS = code(g_detail_depth_vs, sizeof g_detail_depth_vs);
    dd.PS = code(g_depth_lin_ps, sizeof g_depth_lin_ps);
    dd.InputLayout = {kGrassLayout, kGrassLayoutCount};
    pipes_.add(dd, &detailDepthPso_, "incidental detail's shadow pipeline", false);
  }
  // The canopy map: the shadow maps' way, with the colour as well.
  d.VS = code(g_canopy_vs, sizeof g_canopy_vs);
  d.PS = code(g_canopy_ps, sizeof g_canopy_ps);
  d.NumRenderTargets = 1;
  d.RTVFormats[0] = kColour;
  d.BlendState.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
  pipes_.add(d, &canopyPso_, "canopy pipeline");
  // The same for the trees drawn instanced (Scenery::treeLayer): two streams.
  {
    D3D12_GRAPHICS_PIPELINE_STATE_DESC dc = d;
    dc.VS = code(g_canopy_detail_vs, sizeof g_canopy_detail_vs);
    dc.InputLayout = {kGrassLayout, kGrassLayoutCount};
    pipes_.add(dc, &canopyDetailPso_, "canopy pipeline (trees)", false);
    // And both again for the lowest surfaces (the sky field's columns): the
    // same view, the furthest from above kept, depth alone.
    D3D12_GRAPHICS_PIPELINE_STATE_DESC lo = d;
    lo.PS = code(g_depth_lin_ps, sizeof g_depth_lin_ps);
    lo.NumRenderTargets = 0;
    lo.RTVFormats[0] = DXGI_FORMAT_UNKNOWN;
    lo.DepthStencilState.DepthFunc = D3D12_COMPARISON_FUNC_GREATER_EQUAL;
    lo.VS = code(g_depth_vs, sizeof g_depth_vs);
    pipes_.add(lo, &canopyLowPso_, "sky field pipeline (undersides)", false);
    lo.VS = code(g_detail_depth_vs, sizeof g_detail_depth_vs);
    lo.InputLayout = {kGrassLayout, kGrassLayoutCount};
    pipes_.add(lo, &canopyLowDetailPso_, "sky field pipeline (trees' undersides)", false);
  }
  // The kept ground: the land in what it is made of, from straight above.
  {
    D3D12_GRAPHICS_PIPELINE_STATE_DESC gd = d;
    gd.VS = code(g_world_vs, sizeof g_world_vs);
    gd.PS = code(g_ground_ps, sizeof g_ground_ps);
    gd.InputLayout = {kWorldLayout, kWorldLayoutCount};
    gd.NumRenderTargets = 3;
    for (int i = 0; i < 3; i++) gd.RTVFormats[i] = kGroundFormat[i];
    gd.BlendState.IndependentBlendEnable = FALSE;
    gd.BlendState.RenderTarget[0].BlendEnable = FALSE;
    gd.BlendState.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
    gd.DepthStencilState.DepthFunc = D3D12_COMPARISON_FUNC_LESS_EQUAL;
    gd.RasterizerState.DepthBias = 0, gd.RasterizerState.SlopeScaledDepthBias = 0;
    pipes_.add(gd, &groundPso_, "kept ground pipeline", false);
  }
  d.NumRenderTargets = 0;
  d.RTVFormats[0] = DXGI_FORMAT_UNKNOWN;

  // The water: the world's vertices, written straight over the scene and
  // the aux target (the shader works out what's in front of it from the
  // aux target's distances, so it needs no depth buffer).
  {
    D3D12_GRAPHICS_PIPELINE_STATE_DESC w{};
    w.pRootSignature = worldSig_.Get();
    w.VS = code(g_world_vs, sizeof g_world_vs);
    w.PS = code(g_water_ps, sizeof g_water_ps);
    w.InputLayout = {kWorldLayout, kWorldLayoutCount};
    // Blended by the shader's alpha: 1 for water (it covers what's there),
    // less for a waterfall's spray, a veil over the water and land behind
    // it, whichever of them was drawn first. (No depth buffer here, so
    // spray mustn't simply overwrite: drawn after a curtain, it would wipe
    // it out.) The aux target keeps the nearest distance and the least
    // ambient light.
    w.BlendState.IndependentBlendEnable = TRUE;
    {
      D3D12_RENDER_TARGET_BLEND_DESC& b = w.BlendState.RenderTarget[0];
      b.BlendEnable = TRUE;
      b.SrcBlend = D3D12_BLEND_SRC_ALPHA, b.DestBlend = D3D12_BLEND_INV_SRC_ALPHA, b.BlendOp = D3D12_BLEND_OP_ADD;
      b.SrcBlendAlpha = D3D12_BLEND_ZERO, b.DestBlendAlpha = D3D12_BLEND_ONE, b.BlendOpAlpha = D3D12_BLEND_OP_ADD;
      b.LogicOp = D3D12_LOGIC_OP_NOOP;
      b.RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
    }
    {
      D3D12_RENDER_TARGET_BLEND_DESC& b = w.BlendState.RenderTarget[1];
      b.BlendEnable = TRUE;
      b.SrcBlend = D3D12_BLEND_ONE, b.DestBlend = D3D12_BLEND_ONE, b.BlendOp = D3D12_BLEND_OP_MIN;
      b.SrcBlendAlpha = D3D12_BLEND_ONE, b.DestBlendAlpha = D3D12_BLEND_ONE, b.BlendOpAlpha = D3D12_BLEND_OP_MIN;
      b.LogicOp = D3D12_LOGIC_OP_NOOP;
      b.RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
    }
    w.SampleMask = 0xFFFFFFFF;
    w.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
    w.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
    w.RasterizerState.DepthClipEnable = TRUE;
    w.DepthStencilState.DepthEnable = FALSE;
    w.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
    w.NumRenderTargets = 2;
    w.RTVFormats[0] = kHdr;
    w.RTVFormats[1] = kHdr;
    w.SampleDesc.Count = 1;
    pipes_.add(w, &waterPso_, "water pipeline");
  }

  // The particles: after the water, over the scene (single sampled, so not
  // with multisampling), blended premultiplied; depth tested, not written.
  {
    D3D12_GRAPHICS_PIPELINE_STATE_DESC p{};
    p.pRootSignature = worldSig_.Get();
    p.VS = code(g_particle_vs, sizeof g_particle_vs);
    p.PS = code(g_particle_ps, sizeof g_particle_ps);
    p.InputLayout = {kParticleLayout, UINT(sizeof kParticleLayout / sizeof kParticleLayout[0])};
    D3D12_RENDER_TARGET_BLEND_DESC& b = p.BlendState.RenderTarget[0];
    b.BlendEnable = TRUE;
    b.SrcBlend = D3D12_BLEND_ONE, b.DestBlend = D3D12_BLEND_INV_SRC_ALPHA, b.BlendOp = D3D12_BLEND_OP_ADD;
    b.SrcBlendAlpha = D3D12_BLEND_ZERO, b.DestBlendAlpha = D3D12_BLEND_ONE, b.BlendOpAlpha = D3D12_BLEND_OP_ADD;
    b.LogicOp = D3D12_LOGIC_OP_NOOP;
    b.RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
    p.SampleMask = 0xFFFFFFFF;
    p.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
    p.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
    p.RasterizerState.DepthClipEnable = TRUE;
    p.DepthStencilState.DepthEnable = TRUE;
    p.DepthStencilState.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ZERO;
    p.DepthStencilState.DepthFunc = D3D12_COMPARISON_FUNC_LESS_EQUAL;
    p.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
    p.NumRenderTargets = 1;
    p.RTVFormats[0] = kHdr;
    p.DSVFormat = DXGI_FORMAT_D32_FLOAT;
    p.SampleDesc.Count = 1;
    // (Without it the game still runs: no particles.)
    pipes_.add(p, &particlePso_, "particles pipeline", false);
  }

  // Full-screen passes into single-sampled targets (the sky's table).
  auto post = [&](const void* ps, size_t n, DXGI_FORMAT format, Com<ID3D12PipelineState>& out, const char* what) {
    D3D12_GRAPHICS_PIPELINE_STATE_DESC p{};
    p.pRootSignature = postSig_.Get();
    p.VS = code(g_post_vs, sizeof g_post_vs);
    p.PS = code(ps, n);
    p.BlendState.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
    p.SampleMask = 0xFFFFFFFF;
    p.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
    p.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
    p.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
    p.NumRenderTargets = 1;
    p.RTVFormats[0] = format;
    p.SampleDesc.Count = 1;
    pipes_.add(p, &out, what);
  };
  post(g_sky_lut_ps, sizeof g_sky_lut_ps, kHdr, skyLutPso_, "sky table pipeline");
  // The light shafts: full screen, but with the world's root signature
  // (its constants and the shadow maps).
  {
    D3D12_GRAPHICS_PIPELINE_STATE_DESC p{};
    p.pRootSignature = worldSig_.Get();
    p.VS = code(g_post_vs, sizeof g_post_vs);
    p.PS = code(g_shafts_ps, sizeof g_shafts_ps);
    p.BlendState.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
    p.SampleMask = 0xFFFFFFFF;
    p.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
    p.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
    p.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
    p.NumRenderTargets = 1;
    p.RTVFormats[0] = kHdr;
    p.SampleDesc.Count = 1;
    pipes_.add(p, &shaftsPso_, "light shafts pipeline");
    // The volumetric fog's cells: the same, into its grid.
    p.PS = code(g_froxel_ps, sizeof g_froxel_ps);
    pipes_.add(p, &froxelPso_, "volumetric fog pipeline");
  }
  // The rain's puddles' reflections (reflect_ps): the same way, added to
  // the scene's light (its alpha, which marks the puddles, left alone).
  {
    D3D12_GRAPHICS_PIPELINE_STATE_DESC p{};
    p.pRootSignature = worldSig_.Get();
    p.VS = code(g_post_vs, sizeof g_post_vs);
    p.PS = code(g_reflect_ps, sizeof g_reflect_ps);
    D3D12_RENDER_TARGET_BLEND_DESC& b = p.BlendState.RenderTarget[0];
    b.BlendEnable = TRUE;
    b.SrcBlend = D3D12_BLEND_ONE, b.DestBlend = D3D12_BLEND_ONE, b.BlendOp = D3D12_BLEND_OP_ADD;
    b.SrcBlendAlpha = D3D12_BLEND_ZERO, b.DestBlendAlpha = D3D12_BLEND_ONE, b.BlendOpAlpha = D3D12_BLEND_OP_ADD;
    b.LogicOp = D3D12_LOGIC_OP_NOOP;
    b.RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_RED | D3D12_COLOR_WRITE_ENABLE_GREEN | D3D12_COLOR_WRITE_ENABLE_BLUE;
    p.SampleMask = 0xFFFFFFFF;
    p.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
    p.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
    p.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
    p.NumRenderTargets = 1;
    p.RTVFormats[0] = kHdr;
    p.SampleDesc.Count = 1;
    pipes_.add(p, &reflectPso_, "reflections pipeline");
  }
  addWorldPipelines(1);
  return deferPipelines || finishPipelines(err);
}

void Renderer::startPipelines() {
  if (pipelinesAsked_) return;
  pipelinesAsked_ = true;
  pipelineJob_ = std::async(std::launch::async, [this] { return pipes_.run(&pipelineErr_); });
}

void Renderer::startLoading() {
  startPipelines();
  startMaterials();
}

bool Renderer::finishPipelines(std::string* err) {
  startPipelines();
  if (pipelineJob_.valid()) {
    pipelinesMade_ = pipelineJob_.get();
    tidyWorldPipelines();
    loadMark("graphics pipelines: " + pipes_.note() + "; waited");
  }
  if (!pipelinesMade_ && err) *err = pipelineErr_;
  return pipelinesMade_;
}

// The ones that couldn't be made taken out of the lists by sample count
// (what isn't there isn't drawn with), and with either half of a depth
// pre-pass missing, the other half.
void Renderer::tidyWorldPipelines() {
  auto drop = [](std::map<int, Com<ID3D12PipelineState>>& m) {
    for (auto it = m.begin(); it != m.end();) it = it->second ? std::next(it) : m.erase(it);
  };
  auto pair = [](std::map<int, Com<ID3D12PipelineState>>& a, std::map<int, Com<ID3D12PipelineState>>& b) {
    for (auto it = a.begin(); it != a.end();) it = b.count(it->first) ? std::next(it) : a.erase(it);
    for (auto it = b.begin(); it != b.end();) it = a.count(it->first) ? std::next(it) : b.erase(it);
  };
  for (auto* m : {&worldPso_, &worldOpaquePso_, &prepassPso_, &worldEqPso_, &impostorPso_, &grassPso_, &swardPso_, &detailPso_,
                  &detailPrepassPso_, &detailEqPso_, &morphPso_, &morphPrepassPso_, &morphEqPso_})
    drop(*m);
  pair(prepassPso_, worldEqPso_);
  pair(detailPrepassPso_, detailEqPso_);
  pair(morphPrepassPso_, morphEqPso_);
}

// The world, and the sky behind it, for a target with this many samples.
Microsoft::WRL::ComPtr<ID3D12PipelineState> Renderer::worldPipeline(int samples, std::string* err) {
  samples = std::max(samples, 1);
  if (!finishPipelines(err)) return nullptr;
  auto it = worldPso_.find(samples);
  if (it != worldPso_.end()) return it->second;
  addWorldPipelines(samples);
  const bool ok = pipes_.run(err);
  tidyWorldPipelines();
  if (ok) return worldPso_[samples];
  worldPso_.erase(samples), worldPso_.erase(-samples);
  return nullptr;
}

void Renderer::addWorldPipelines(int samples) {
  D3D12_GRAPHICS_PIPELINE_STATE_DESC d{};
  d.pRootSignature = worldSig_.Get();
  d.VS = code(g_world_vs, sizeof g_world_vs);
  d.PS = code(g_world_ps, sizeof g_world_ps);
  d.InputLayout = {kWorldLayout, kWorldLayoutCount};
  // Alpha blending, as raylib had on: only the ghost is see-through.
  D3D12_RENDER_TARGET_BLEND_DESC& b = d.BlendState.RenderTarget[0];
  b.BlendEnable = TRUE;
  b.SrcBlend = D3D12_BLEND_SRC_ALPHA;
  b.DestBlend = D3D12_BLEND_INV_SRC_ALPHA;
  b.BlendOp = D3D12_BLEND_OP_ADD;
  b.SrcBlendAlpha = D3D12_BLEND_ONE;
  b.DestBlendAlpha = D3D12_BLEND_INV_SRC_ALPHA;
  b.BlendOpAlpha = D3D12_BLEND_OP_ADD;
  b.LogicOp = D3D12_LOGIC_OP_NOOP;
  b.RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
  // The aux target (ambient light, distance) is written as it is.
  d.BlendState.IndependentBlendEnable = TRUE;
  d.BlendState.RenderTarget[1].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
  d.BlendState.RenderTarget[2].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;  // and the motion
  d.SampleMask = 0xFFFFFFFF;
  d.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
  d.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
  d.RasterizerState.DepthClipEnable = TRUE;
  d.RasterizerState.MultisampleEnable = samples > 1;
  d.DepthStencilState.DepthEnable = TRUE;
  d.DepthStencilState.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ALL;
  d.DepthStencilState.DepthFunc = D3D12_COMPARISON_FUNC_LESS_EQUAL;
  d.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
  d.NumRenderTargets = 3;
  d.RTVFormats[0] = d.RTVFormats[1] = kHdr;
  d.RTVFormats[2] = kVel;
  d.DSVFormat = DXGI_FORMAT_D32_FLOAT;
  d.SampleDesc.Count = UINT(samples);
  pipes_.add(d, &worldPso_[samples], "world pipeline");
  // Everything after this one is opaque (world_ps's alpha is 1 but for the
  // ghost, which keeps worldPso_): no blending, so the colour target is
  // written, not read and written.
  d.BlendState.RenderTarget[0].BlendEnable = FALSE;
  pipes_.add(d, &worldOpaquePso_[samples], "world pipeline (opaque)", false);
  // The depth pre-pass: the same vertices through the same position maths
  // (worldClip, so the same depths to the bit) in a vertex shader that
  // hands on only what the cut-out needs; no colour; leaves cut out as
  // world_ps does.
  {
    D3D12_GRAPHICS_PIPELINE_STATE_DESC p = d;
    p.VS = code(g_prepass_vs, sizeof g_prepass_vs);
    p.PS = code(g_prepass_ps, sizeof g_prepass_ps);
    p.BlendState = D3D12_BLEND_DESC{};
    p.NumRenderTargets = 0;
    p.RTVFormats[0] = p.RTVFormats[1] = p.RTVFormats[2] = DXGI_FORMAT_UNKNOWN;
    pipes_.add(p, &prepassPso_[samples], "depth pre-pass pipeline", false);
    // Then the lit pass over it: depth tested, not written, so the
    // hardware tests before world_ps runs even though it can discard.
    D3D12_GRAPHICS_PIPELINE_STATE_DESC e = d;
    e.DepthStencilState.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ZERO;
    // Equal: only the surface the pre-pass kept is shaded. (Less-equal
    // would also shade every cut-out leaf card in front of it, up to its
    // discard: dense woods, Xbox 0.1.399, scene +1.8 ms with the pre-pass.)
    e.DepthStencilState.DepthFunc = D3D12_COMPARISON_FUNC_EQUAL;
    pipes_.add(e, &worldEqPso_[samples], "world pipeline (after the pre-pass)", false);
    // What is between poses: all three again with its own vertex shaders.
    D3D12_GRAPHICS_PIPELINE_STATE_DESC m = d;
    m.VS = e.VS = code(g_world_morph_vs, sizeof g_world_morph_vs);
    p.VS = code(g_prepass_morph_vs, sizeof g_prepass_morph_vs);
    m.InputLayout = e.InputLayout = p.InputLayout = {kMorphLayout, kMorphLayoutCount};
    pipes_.add(m, &morphPso_[samples], "animals pipeline", false);
    pipes_.add(p, &morphPrepassPso_[samples], "animals' depth pre-pass pipeline", false);
    pipes_.add(e, &morphEqPso_[samples], "animals pipeline (after the pre-pass)", false);
  }
  // The far trees' impostors: the same, with their own shaders.
  d.VS = code(g_world_imp_vs, sizeof g_world_imp_vs);
  d.PS = code(g_world_imp_ps, sizeof g_world_imp_ps);
  pipes_.add(d, &impostorPso_[samples], "impostors pipeline", false);
  // The grass: the world's pixel shader, its own vertex shader and two streams.
  {
    D3D12_GRAPHICS_PIPELINE_STATE_DESC gd = d;
    gd.VS = code(g_grass_vs, sizeof g_grass_vs);
    gd.PS = code(g_world_ps, sizeof g_world_ps);
    gd.InputLayout = {kGrassLayout, kGrassLayoutCount};
    pipes_.add(gd, &grassPso_[samples], "old grass pipeline", false);
    // The sward (core/grass.h gGrassNew): its own vertex and pixel shaders.
    {
      D3D12_GRAPHICS_PIPELINE_STATE_DESC sd = gd;
      sd.VS = code(g_grass2_vs, sizeof g_grass2_vs);
      sd.PS = code(g_grass_ps, sizeof g_grass_ps);
      pipes_.add(sd, &swardPso_[samples], "grass pipeline", false);
    }
    // Incidental detail (core/detail.h): the same, its own vertex shader.
    gd.VS = code(g_detail_vs, sizeof g_detail_vs);
    pipes_.add(gd, &detailPso_[samples], "incidental detail pipeline", false);
    // And its depth pre-pass, then the lit pass depth-equal over it, as the
    // world's (prepassPso_, worldEqPso_): the trees' stacked leaf cards are
    // shaded once per pixel, not once per card.
    D3D12_GRAPHICS_PIPELINE_STATE_DESC dp = gd;
    dp.VS = code(g_detail_prepass_vs, sizeof g_detail_prepass_vs);
    dp.PS = code(g_prepass_ps, sizeof g_prepass_ps);
    dp.BlendState = D3D12_BLEND_DESC{};
    dp.NumRenderTargets = 0;
    for (auto& f : dp.RTVFormats) f = DXGI_FORMAT_UNKNOWN;
    D3D12_GRAPHICS_PIPELINE_STATE_DESC de = gd;
    de.DepthStencilState.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ZERO;
    de.DepthStencilState.DepthFunc = D3D12_COMPARISON_FUNC_EQUAL;
    pipes_.add(dp, &detailPrepassPso_[samples], "incidental detail's pre-pass pipeline", false);
    pipes_.add(de, &detailEqPso_[samples], "incidental detail pipeline (after the pre-pass)", false);
    // The plants among it: their own pixel shader, over the pre-pass or not (the small ones).
    gd.PS = de.PS = code(g_plant_ps, sizeof g_plant_ps);
    pipes_.add(gd, &plantPso_[samples], "plants pipeline", false);
    pipes_.add(de, &plantEqPso_[samples], "plants pipeline (after the pre-pass)", false);
  }

  // The sky, into the same target after the world, only where the world
  // isn't (at the far plane, depth tested, not written).
  D3D12_GRAPHICS_PIPELINE_STATE_DESC s{};
  s.pRootSignature = postSig_.Get();
  s.VS = code(g_sky_vs, sizeof g_sky_vs);
  s.DepthStencilState.DepthEnable = TRUE;
  s.DepthStencilState.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ZERO;
  s.DepthStencilState.DepthFunc = D3D12_COMPARISON_FUNC_LESS_EQUAL;
  s.PS = code(g_sky_ps, sizeof g_sky_ps);
  s.BlendState.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
  s.SampleMask = 0xFFFFFFFF;
  s.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
  s.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
  s.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
  // (The aux target is left as cleared: no ambient light, far away.)
  s.BlendState.IndependentBlendEnable = TRUE;
  s.BlendState.RenderTarget[1].RenderTargetWriteMask = 0;
  s.BlendState.RenderTarget[2].RenderTargetWriteMask = 0;
  s.NumRenderTargets = 3;
  s.RTVFormats[0] = s.RTVFormats[1] = kHdr;
  s.RTVFormats[2] = kVel;
  s.DSVFormat = DXGI_FORMAT_D32_FLOAT;
  s.SampleDesc.Count = UINT(samples);
  pipes_.add(s, &worldPso_[-samples], "sky pipeline");  // (the sky's, filed under the negative count)
}

Microsoft::WRL::ComPtr<ID3D12Resource> Renderer::texture(int w, int h, DXGI_FORMAT f, D3D12_RESOURCE_FLAGS flags,
                                                        D3D12_RESOURCE_STATES state, int samples,
                                                        const D3D12_CLEAR_VALUE* clear, std::string* err,
                                                        const char* what) {
  D3D12_HEAP_PROPERTIES heap{};
  heap.Type = D3D12_HEAP_TYPE_DEFAULT;
  D3D12_RESOURCE_DESC rd{};
  rd.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
  rd.Width = UINT64(std::max(w, 1));
  rd.Height = UINT(std::max(h, 1));
  rd.DepthOrArraySize = 1;
  rd.MipLevels = 1;
  rd.Format = f;
  rd.SampleDesc.Count = UINT(std::max(samples, 1));
  rd.Flags = flags;
  Com<ID3D12Resource> r;
  HRESULT hres = device_->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &rd, state, clear, IID_PPV_ARGS(&r));
  if (FAILED(hres)) {
    if (err) *err = hr(what, hres);
    return nullptr;
  }
  return r;
}

// --- the photo materials -------------------------------------------------------

namespace {
struct DdsInfo {
  int w = 0, h = 0, mips = 0, layers = 0;
  DXGI_FORMAT format = DXGI_FORMAT_UNKNOWN;
  size_t data = 0;  // where the pixels start
};
// The DDS files tools/materials.py writes: a DX10 header, block-compressed,
// a whole mip chain per array slice.
bool parseDds(const std::vector<uint8_t>& f, DdsInfo& d) {
  auto u32 = [&](size_t at) {
    uint32_t v;
    std::memcpy(&v, &f[at], 4);
    return v;
  };
  if (f.size() < 148 || std::memcmp(f.data(), "DDS ", 4) != 0 || std::memcmp(&f[84], "DX10", 4) != 0) return false;
  d.h = int(u32(12));
  d.w = int(u32(16));
  d.mips = std::max(1, int(u32(28)));
  d.format = DXGI_FORMAT(u32(128));
  d.layers = int(u32(140));
  d.data = 148;
  return d.w > 0 && d.h > 0 && d.layers > 0 &&
         (d.format == DXGI_FORMAT_BC1_UNORM || d.format == DXGI_FORMAT_BC1_UNORM_SRGB || d.format == DXGI_FORMAT_BC5_UNORM ||
          d.format == DXGI_FORMAT_BC3_UNORM || d.format == DXGI_FORMAT_BC3_UNORM_SRGB);
}
}  // namespace

// --- the photo pool ------------------------------------------------------------
// The ground and bark photos (core/material.h's library) as slots of the
// material arrays, as the plant atlases are below: a stage lays its ground
// with 7 to 11 of the 41 (2026-12-23) and its trees wear 1 to 7 of the
// barks, and all of them held all the time was 11.2 MB of the GPU's memory
// each, which also meant every new photo cost every stage. What is needed:
// the ground drawn now, the ground of the stage going up (wantGround) and
// the barks of the plant atlases in use. One not in is read from its place
// in the arrays' files by a job of its own, through a small upload buffer
// and a list of its own, so no frame waits for it or carries its copy; the
// frame constants name the slots, so the shaders know nothing of it.
struct PhotoPool {
  int slots = 0;
  std::string path[3];
  DdsInfo info[3];
  size_t sliceBytes[3] = {};
  std::mutex m;                // all the rest (taken before the plant pool's m, never after)
  std::vector<int> now, next;  // the ground drawn, and the next stage's
  std::vector<int> order;      // what is needed, in the order to read it in
  std::vector<int> slotOf;     // per layer: its slot once in, else -1
  std::vector<uint8_t> bad;    // per layer: it wouldn't read (not tried again)
  std::vector<int> layerIn;    // per slot: its layer, or the one being read into it; -1 none
  std::vector<uint64_t> used;  // per slot: the last frame that could have drawn with it
  uint64_t frame = 0;
  bool busy = false;           // a job is reading
  std::future<void> job;
  int held = 0, peak = 0;
  bool full = false;           // (said once)

  bool needed(int layer) const { return std::find(order.begin(), order.end(), layer) != order.end(); }
  // The next one to read, and where: a free slot, else the longest unused
  // of those whose photo no frame needs now nor is being recorded with.
  bool pick(int& layer, int& slot) const {
    layer = slot = -1;
    for (int l : order)
      if (slotOf[size_t(l)] < 0 && !bad[size_t(l)]) {
        layer = l;
        break;
      }
    if (layer < 0) return false;
    uint64_t oldest = UINT64_MAX;
    for (int s = 0; s < slots; s++) {
      const int in = layerIn[size_t(s)];
      if (in < 0) {
        slot = s;
        break;
      }
      if (!needed(in) && slotOf[size_t(in)] == s && used[size_t(s)] < frame && used[size_t(s)] < oldest) oldest = used[size_t(s)], slot = s;
    }
    return slot >= 0;
  }
};

// --- the plant pool ------------------------------------------------------------
// The plant atlases as slots of three arrays (albedo, normal, surface), held
// only while a mesh on the GPU uses them: a stage uses 9 to 20 of the 130 or
// so (2026-12-22), and every one held all the time was 3.3 MB of the GPU's
// memory each. An atlas a mesh uses is read from its place in plants_*.dds
// (a whole mip chain per slice) on a thread of its own into an upload
// buffer, copied into a free slot at the start of a frame, and from that
// frame on the frame constants' table (FrameCb::plantSlots) sends the
// shaders to it. Slot 0 is blank (all zero: no alpha, so nothing drawn), for
// an atlas not in yet. A slot whose atlas no mesh uses any more is taken
// for the next one needed, the longest unused first.
constexpr size_t kPlantReadsAtOnce = 4;
struct PlantPool {
  int slots = 0;
  std::string path[3];
  DdsInfo info[3];
  size_t sliceBytes[3] = {};  // one atlas's mip chain in each file
  Microsoft::WRL::ComPtr<ID3D12Resource> tex[3];
  std::mutex run;             // all the rest: the main thread's frames and a loader's settle
  std::mutex m;               // refs and want (the meshes' threads; taken inside run)
  std::vector<int> refs;      // per atlas: meshes on the GPU using it
  std::vector<uint8_t> want;  // per atlas: used, not in nor on its way
  // Under run:
  std::vector<int> slotOf;    // per atlas: its slot once copied in, else 0
  std::vector<int> atlasIn;   // per slot: its atlas, -1 none (slot 0: the blank)
  std::vector<uint64_t> used; // per slot: the frame its atlas last had a reference
  std::vector<uint8_t> coming;  // per atlas: being read
  struct Read {
    int atlas = 0, slot = 0;
    Microsoft::WRL::ComPtr<ID3D12Resource> upload[3];
    std::vector<D3D12_PLACED_SUBRESOURCE_FOOTPRINT> fp[3];
    std::shared_future<bool> done;
  };
  std::vector<std::unique_ptr<Read>> reads, ready;
  uint64_t frame = 0;
  int peak = 0;               // most atlases held at once
  bool full = false;          // (said once)
};

bool Renderer::openPlantPool(const std::string& dir, std::string* err) {
  auto p = std::make_unique<PlantPool>();
  static const char* const kFiles[3] = {"plants_albedo.dds", "plants_normal.dds", "plants_surface.dds"};
  for (int k = 0; k < 3; k++) {
    p->path[k] = dir + "/" + kFiles[k];
    std::vector<uint8_t> head(148);
    FILE* fp = std::fopen(p->path[k].c_str(), "rb");
    if (!fp) return err && (*err = "no " + p->path[k]).size() && false;
    head.resize(std::fread(head.data(), 1, head.size(), fp));
    std::fclose(fp);
    DdsInfo& d = p->info[k];
    if (!parseDds(head, d)) return err && (*err = p->path[k] + " isn't a DDS array this can read").size() && false;
    const bool wide = d.format == DXGI_FORMAT_BC5_UNORM || d.format == DXGI_FORMAT_BC3_UNORM || d.format == DXGI_FORMAT_BC3_UNORM_SRGB;
    size_t bytes = 0;
    for (int mip = 0; mip < d.mips; mip++)
      bytes += size_t(std::max(1, (std::max(1, d.w >> mip) + 3) / 4)) * size_t(std::max(1, (std::max(1, d.h >> mip) + 3) / 4)) * (wide ? 16 : 8);
    p->sliceBytes[k] = bytes;
    if (d.layers != p->info[0].layers) return err && (*err = "the plant arrays hold different numbers of atlases").size() && false;
  }
  const int atlases = p->info[0].layers;
  p->slots = std::min(plantPoolSlots, atlases + 1);
  if (p->slots < 2) return err && (*err = "no room for the plant pool").size() && false;
  for (int k = 0; k < 3; k++) {
    const DdsInfo& d = p->info[k];
    D3D12_HEAP_PROPERTIES heap{};
    heap.Type = D3D12_HEAP_TYPE_DEFAULT;
    D3D12_RESOURCE_DESC rd{};
    rd.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    rd.Width = UINT64(d.w);
    rd.Height = UINT(d.h);
    rd.DepthOrArraySize = UINT16(p->slots);
    rd.MipLevels = UINT16(d.mips);
    rd.Format = d.format;
    rd.SampleDesc.Count = 1;
    // (A committed resource starts zeroed: slot 0, the blank, stays so.)
    if (FAILED(device_->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, nullptr,
                                                IID_PPV_ARGS(&p->tex[k]))))
      return err && (*err = "plant pool texture").size() && false;
    D3D12_SHADER_RESOURCE_VIEW_DESC sv{};
    sv.Format = d.format;
    sv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DARRAY;
    sv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    sv.Texture2DArray.MipLevels = UINT(d.mips);
    sv.Texture2DArray.ArraySize = UINT(p->slots);
    srvAll(kSrvPlant + k, p->tex[k].Get(), &sv);
  }
  p->refs.assign(size_t(atlases), 0);
  p->want.assign(size_t(atlases), 0);
  p->slotOf.assign(size_t(atlases), 0);
  p->coming.assign(size_t(atlases), 0);
  p->atlasIn.assign(size_t(p->slots), -1);
  p->used.assign(size_t(p->slots), 0);
  plantAlbedo_ = p->tex[0], plantNormal_ = p->tex[1], plantSurface_ = p->tex[2];
  loadMark("plant pool: " + std::to_string(p->slots - 1) + " slots for " + std::to_string(atlases) + " atlases");
  pool_ = std::move(p);
  return true;
}

void Renderer::notePlants(const Mesh& m, std::vector<uint8_t>& atlases) {
  if (!pool_ || !m.materials || !m.materialBytes) return;
  PlantPool& p = *pool_;
  const int n = int(p.refs.size());
  uint64_t seen[4] = {};
  for (int i = 0; i < m.vertexCount; i++) {
    const int a = int(m.materials[i]) - kPlantMaterial;
    if (a < 0 || a >= n || a >= 256) continue;
    if (seen[a >> 6] & (1ull << (a & 63))) continue;
    seen[a >> 6] |= 1ull << (a & 63);
    if (std::find(atlases.begin(), atlases.end(), uint8_t(a)) != atlases.end()) continue;
    atlases.push_back(uint8_t(a));
    std::lock_guard<std::mutex> l(p.m);
    if (p.refs[size_t(a)]++ == 0) p.want[size_t(a)] = 1;
  }
}

void Renderer::dropPlants(const std::vector<uint8_t>& atlases) {
  if (!pool_ || atlases.empty()) return;
  std::lock_guard<std::mutex> l(pool_->m);
  for (uint8_t a : atlases)
    if (size_t(a) < pool_->refs.size() && pool_->refs[a] > 0) pool_->refs[a]--;
}

bool Renderer::servicePlants(bool tick, uint32_t* table) {
  if (!pool_) return true;
  PlantPool& p = *pool_;
  std::lock_guard<std::mutex> run(p.run);
  if (tick) p.frame++;
  std::vector<int> start;
  {
    std::lock_guard<std::mutex> l(p.m);
    for (size_t a = 0; a < p.want.size(); a++) {
      if (p.refs[a] > 0 && p.slotOf[a]) p.used[size_t(p.slotOf[a])] = p.frame;
      if (!p.want[a]) continue;
      p.want[a] = 0;
      if (p.refs[a] > 0 && !p.slotOf[a] && !p.coming[a]) start.push_back(int(a));
    }
  }
  int held = 0;
  for (int s = 1; s < p.slots; s++) held += p.atlasIn[size_t(s)] >= 0;
  for (int a : start) {
    // A few read at once (each holds its upload buffers, 3.3 MB, till copied):
    // the rest again next frame.
    if (p.reads.size() >= kPlantReadsAtOnce) {
      std::lock_guard<std::mutex> l(p.m);
      p.want[size_t(a)] = 1;
      continue;
    }
    // A free slot, else the one longest unused whose atlas nothing uses now.
    int slot = 0;
    uint64_t oldest = UINT64_MAX;
    for (int s = 1; s < p.slots && slot == 0; s++)
      if (p.atlasIn[size_t(s)] < 0) slot = s;
    if (!slot) {
      std::lock_guard<std::mutex> l(p.m);
      for (int s = 1; s < p.slots; s++) {
        const int b = p.atlasIn[size_t(s)];
        if (b >= 0 && !p.coming[size_t(b)] && p.refs[size_t(b)] == 0 && p.used[size_t(s)] < oldest) oldest = p.used[size_t(s)], slot = s;
      }
    }
    if (!slot) {
      std::lock_guard<std::mutex> l(p.m);
      p.want[size_t(a)] = 1;  // (again next frame: a slot may come free)
      if (!p.full) loadMark("plant pool: all " + std::to_string(p.slots - 1) + " slots in use"), p.full = true;
      continue;
    }
    const int old = p.atlasIn[size_t(slot)];
    if (old >= 0) p.slotOf[size_t(old)] = 0;
    else held++;
    p.atlasIn[size_t(slot)] = a;
    p.coming[size_t(a)] = 1;
    auto r = std::make_unique<PlantPool::Read>();
    r->atlas = a, r->slot = slot;
    PlantPool::Read* rp = r.get();
    r->done = std::async(std::launch::async, [this, rp] {
      PlantPool& q = *pool_;
      for (int k = 0; k < 3; k++) {
        const DdsInfo& d = q.info[k];
        D3D12_RESOURCE_DESC rd = q.tex[k]->GetDesc();
        rd.DepthOrArraySize = 1;
        const UINT subs = UINT(d.mips);
        rp->fp[k].resize(subs);
        std::vector<UINT> rows(subs);
        std::vector<UINT64> rowBytes(subs);
        UINT64 total = 0;
        device_->GetCopyableFootprints(&rd, 0, subs, 0, rp->fp[k].data(), rows.data(), rowBytes.data(), &total);
        D3D12_HEAP_PROPERTIES up{};
        up.Type = D3D12_HEAP_TYPE_UPLOAD;
        D3D12_RESOURCE_DESC bd{};
        bd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        bd.Width = total;
        bd.Height = bd.DepthOrArraySize = bd.MipLevels = 1;
        bd.SampleDesc.Count = 1;
        bd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        if (FAILED(device_->CreateCommittedResource(&up, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_GENERIC_READ, nullptr,
                                                    IID_PPV_ARGS(&rp->upload[k]))))
          return false;
        std::vector<uint8_t> f(q.sliceBytes[k]);
        FILE* fp = std::fopen(q.path[k].c_str(), "rb");
        if (!fp) return false;
        const bool at = std::fseek(fp, long(d.data + size_t(rp->atlas) * q.sliceBytes[k]), SEEK_SET) == 0;
        const size_t got = at ? std::fread(f.data(), 1, f.size(), fp) : 0;
        std::fclose(fp);
        if (got != f.size()) return false;
        uint8_t* dst = nullptr;
        D3D12_RANGE none{0, 0};
        if (FAILED(rp->upload[k]->Map(0, &none, reinterpret_cast<void**>(&dst)))) return false;
        size_t from = 0;
        for (UINT i = 0; i < subs; i++) {
          const size_t srcRow = size_t(rowBytes[i]);
          for (UINT y = 0; y < rows[i]; y++)
            std::memcpy(dst + rp->fp[k][i].Offset + size_t(y) * rp->fp[k][i].Footprint.RowPitch, &f[from + size_t(y) * srcRow], srcRow);
          from += srcRow * rows[i];
        }
        rp->upload[k]->Unmap(0, nullptr);
      }
      return true;
    });
    p.reads.push_back(std::move(r));
  }
  if (held > p.peak && held / 10 > p.peak / 10) loadMark("plant pool: " + std::to_string(held) + " atlases held of " + std::to_string(p.slots - 1));
  p.peak = std::max(p.peak, held);
  // Those read: copied in at the start of this frame, and drawn from in it.
  for (size_t i = 0; i < p.reads.size();) {
    PlantPool::Read& r = *p.reads[i];
    if (r.done.wait_for(std::chrono::seconds(0)) != std::future_status::ready) {
      i++;
      continue;
    }
    p.coming[size_t(r.atlas)] = 0;
    if (r.done.get()) {
      p.slotOf[size_t(r.atlas)] = r.slot;
      p.used[size_t(r.slot)] = p.frame;
      p.ready.push_back(std::move(p.reads[i]));
    } else {
      p.atlasIn[size_t(r.slot)] = -1;
      loadMark("plant pool: atlas " + std::to_string(r.atlas) + " didn't read");
    }
    p.reads.erase(p.reads.begin() + std::ptrdiff_t(i));
  }
  if (table)
    for (size_t a = 0; a < p.slotOf.size() && a < 256; a++) table[a / 4] |= (uint32_t(p.slotOf[a]) & 255u) << ((a % 4) * 8);
  // Settled: every atlas a mesh uses is in (or copied in at the next frame's start).
  if (!p.reads.empty()) return false;
  std::lock_guard<std::mutex> l(p.m);
  for (size_t a = 0; a < p.refs.size(); a++)
    if (p.refs[a] > 0 && !p.slotOf[a] && !p.full) return false;  // (full: no more to come)
  return true;
}

void Renderer::copyPlants() {
  if (!pool_) return;
  PlantPool& p = *pool_;
  std::lock_guard<std::mutex> run(p.run);
  if (p.ready.empty()) return;
  std::vector<D3D12_RESOURCE_BARRIER> to, back;
  for (auto& r : p.ready)
    for (int k = 0; k < 3; k++)
      for (int mip = 0; mip < p.info[k].mips; mip++) {
        D3D12_RESOURCE_BARRIER b{};
        b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        b.Transition.pResource = p.tex[k].Get();
        b.Transition.Subresource = UINT(mip + r->slot * p.info[k].mips);
        b.Transition.StateBefore = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
        b.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_DEST;
        to.push_back(b);
        std::swap(b.Transition.StateBefore, b.Transition.StateAfter);
        back.push_back(b);
      }
  list_->ResourceBarrier(UINT(to.size()), to.data());
  for (auto& r : p.ready)
    for (int k = 0; k < 3; k++)
      for (int mip = 0; mip < p.info[k].mips; mip++) {
        D3D12_TEXTURE_COPY_LOCATION dst{}, src{};
        dst.pResource = p.tex[k].Get();
        dst.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        dst.SubresourceIndex = UINT(mip + r->slot * p.info[k].mips);
        src.pResource = r->upload[k].Get();
        src.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
        src.PlacedFootprint = r->fp[k][size_t(mip)];
        list_->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
      }
  list_->ResourceBarrier(UINT(back.size()), back.data());
  // The upload buffers go once this frame is done with them.
  {
    std::lock_guard<std::mutex> l(meshM_);
    for (auto& r : p.ready)
      for (int k = 0; k < 3; k++) dead_.push_back({std::move(r->upload[k]), kPendingFence, 0, nullptr, 0, 0});
  }
  p.ready.clear();
}

// After a load's uploads: whether the plant atlases its meshes use are in
// (copied at the start of the next frame, before anything is drawn with
// them). With wait, reads them in first (a loader's thread, or the first
// load); without, starts their reads and says (a frame's slice of a load
// on the main thread, which carries on next frame until they are in).
bool Renderer::settleMeshes(bool wait) {
  Renderer* r = gRenderer;
  if (r) r->markStage_ = true;  // (firstFrames counts from the next frame)
  if (!r || !r->pool_) return true;
  bool plants = false;
  for (int tries = 0; tries < 10000 && !plants; tries++) {
    plants = r->servicePlants(false, nullptr);
    if (plants || !wait) break;
    std::shared_future<bool> next;
    {
      std::lock_guard<std::mutex> run(r->pool_->run);
      if (!r->pool_->reads.empty()) next = r->pool_->reads.front()->done;
    }
    if (next.valid()) next.wait();
    else std::this_thread::sleep_for(std::chrono::milliseconds(2));  // (all slots held: a frame frees one)
  }
  // And the photos its ground and its trees' bark are drawn with.
  if (!r->photos_) return plants;
  bool photos = r->servicePhotos(nullptr, nullptr);
  const auto from = std::chrono::steady_clock::now();
  while (wait && !photos && !r->stopLoading_ && std::chrono::steady_clock::now() - from < std::chrono::seconds(30)) {
    std::this_thread::sleep_for(std::chrono::milliseconds(3));
    photos = r->servicePhotos(nullptr, nullptr);
  }
  return plants && photos;
}

namespace {
// The arrays, in the order the job prepares them.
enum { kPlantA, kPlantN, kPlantS, kImpA, kImpN, kMatA, kMatN, kMatS, kArrays };
const char* const kArrayFiles[kArrays] = {"plants_albedo.dds", "plants_normal.dds", "plants_surface.dds", "impostor_albedo.dds",
                                          "impostor_normal.dds", "albedo.dds", "normal.dds", "surface.dds"};
}  // namespace

// What the texture job sends arrays through: one upload buffer and a list
// of its own, so nothing here touches a frame's.
struct Renderer::TextureStream {
  static constexpr UINT64 kBytes = 32u << 20;
  static constexpr UINT64 kPhotoBytes = 8u << 20;  // (one picture of a photo at a time: 5.6 MB the largest)
  Com<ID3D12CommandAllocator> alloc;
  Com<ID3D12GraphicsCommandList> list;
  Com<ID3D12Fence> fence;
  Com<ID3D12Resource> buffer;
  uint8_t* at = nullptr;  // the buffer's bytes
  UINT64 size = 0, used = 0;
  uint64_t value = 0;
  std::vector<uint8_t> read;
  double bytes = 0;  // read so far
};

bool Renderer::openStream(TextureStream& s, UINT64 bytes, std::string* err) {
  TRY(device_->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&s.alloc)), "CreateCommandAllocator (textures)");
  TRY(device_->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, s.alloc.Get(), nullptr, IID_PPV_ARGS(&s.list)),
      "CreateCommandList (textures)");
  TRY(device_->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&s.fence)), "CreateFence (textures)");
  D3D12_HEAP_PROPERTIES up{};
  up.Type = D3D12_HEAP_TYPE_UPLOAD;
  D3D12_RESOURCE_DESC bd{};
  bd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
  bd.Width = s.size = bytes;
  bd.Height = bd.DepthOrArraySize = bd.MipLevels = 1;
  bd.SampleDesc.Count = 1;
  bd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
  TRY(device_->CreateCommittedResource(&up, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_GENERIC_READ, nullptr,
                                       IID_PPV_ARGS(&s.buffer)),
      "textures' upload buffer");
  D3D12_RANGE none{0, 0};
  TRY(s.buffer->Map(0, &none, reinterpret_cast<void**>(&s.at)), "Map (textures' upload buffer)");
  return true;
}

// The copies recorded so far, done, and the buffer free again.
bool Renderer::flushStream(TextureStream& s, std::string* err) {
  TRY(s.list->Close(), "CommandList::Close (textures)");
  ID3D12CommandList* l[] = {s.list.Get()};
  queue_->ExecuteCommandLists(1, l);  // (a queue takes work from any thread)
  TRY(queue_->Signal(s.fence.Get(), ++s.value), "Signal (textures)");
  TRY(s.fence->SetEventOnCompletion(s.value, nullptr), "waiting for the textures");  // (no event: returns once it's reached)
  TRY(s.alloc->Reset(), "CommandAllocator::Reset (textures)");
  TRY(s.list->Reset(s.alloc.Get(), nullptr), "CommandList::Reset (textures)");
  s.used = 0;
  return true;
}

// A DDS array from its file to the GPU, a buffer's worth at a time (the
// texture job's thread): never the whole of it held twice, which on the
// Xbox took the first stage's memory (PR 292).
bool Renderer::streamArray(const std::string& path, PendingArray& p, TextureStream& s) {
  p.ok = false;
  struct File {
    FILE* f;
    ~File() {
      if (f) std::fclose(f);
    }
  } file{std::fopen(path.c_str(), "rb")};
  if (!file.f) {
    p.err = "no " + path;
    return false;
  }
  std::setvbuf(file.f, nullptr, _IOFBF, 1 << 20);  // (the small mips' many little rows)
  std::vector<uint8_t> head(148);
  DdsInfo d;
  if (std::fread(head.data(), 1, head.size(), file.f) != head.size() || !parseDds(head, d)) {
    p.err = path + " isn't a DDS array this can read";
    return false;
  }
  const bool wide = d.format == DXGI_FORMAT_BC5_UNORM || d.format == DXGI_FORMAT_BC3_UNORM ||
                    d.format == DXGI_FORMAT_BC3_UNORM_SRGB;
  const UINT blockBytes = wide ? 16 : 8;
  D3D12_HEAP_PROPERTIES heap{};
  heap.Type = D3D12_HEAP_TYPE_DEFAULT;
  D3D12_RESOURCE_DESC rd{};
  rd.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
  rd.Width = UINT64(d.w);
  rd.Height = UINT(d.h);
  rd.DepthOrArraySize = UINT16(d.layers);
  rd.MipLevels = UINT16(d.mips);
  rd.Format = d.format;
  rd.SampleDesc.Count = 1;
  if (FAILED(device_->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                              IID_PPV_ARGS(&p.tex)))) {
    p.err = "material texture";
    return false;
  }
  const UINT subs = UINT(d.mips * d.layers);
  std::vector<D3D12_PLACED_SUBRESOURCE_FOOTPRINT> fp(subs);
  device_->GetCopyableFootprints(&rd, 0, subs, 0, fp.data(), nullptr, nullptr, nullptr);
  for (UINT i = 0; i < subs; i++) {
    if (stopLoading_) {
      p.err = "stopped";
      return false;
    }
    const int mip = int(i) % d.mips;
    const UINT bw = UINT(std::max(1, (std::max(1, d.w >> mip) + 3) / 4)), bh = UINT(std::max(1, (std::max(1, d.h >> mip) + 3) / 4));
    const size_t srcRow = size_t(bw) * blockBytes, pitch = fp[i].Footprint.RowPitch;
    const UINT64 need = UINT64(pitch) * bh;
    UINT64 at = (s.used + D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT - 1) / D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT *
                D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT;
    if (at + need > s.size) {
      if (need > s.size) {
        p.err = path + ": a picture too big for the upload buffer";
        return false;
      }
      if (!flushStream(s, &p.err)) return false;
      at = 0;
    }
    s.read.resize(srcRow * bh);
    if (std::fread(s.read.data(), 1, s.read.size(), file.f) != s.read.size()) {
      p.err = path + " is cut short";
      return false;
    }
    s.bytes += double(s.read.size());
    for (UINT y = 0; y < bh; y++) std::memcpy(s.at + at + size_t(y) * pitch, &s.read[size_t(y) * srcRow], srcRow);
    D3D12_TEXTURE_COPY_LOCATION to{}, from{};
    to.pResource = p.tex.Get();
    to.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
    to.SubresourceIndex = i;
    from.pResource = s.buffer.Get();
    from.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
    from.PlacedFootprint = fp[i];
    from.PlacedFootprint.Offset = at;
    s.list->CopyTextureRegion(&to, 0, 0, 0, &from, nullptr);
    s.used = at + need;
  }
  barrier(s.list.Get(), p.tex.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
  if (!flushStream(s, &p.err)) return false;
  p.format = d.format, p.mips = d.mips, p.layers = d.layers;
  p.ok = true;
  return true;
}

bool Renderer::openPhotoPool(const std::string& dir, std::string* err) {
  auto p = std::make_unique<PhotoPool>();
  Com<ID3D12Resource> tex[3];
  for (int k = 0; k < 3; k++) {
    p->path[k] = dir + "/" + kArrayFiles[kMatA + k];
    std::vector<uint8_t> head(148);
    FILE* fp = std::fopen(p->path[k].c_str(), "rb");
    if (!fp) return err && (*err = "no " + p->path[k]).size() && false;
    head.resize(std::fread(head.data(), 1, head.size(), fp));
    std::fclose(fp);
    DdsInfo& d = p->info[k];
    if (!parseDds(head, d)) return err && (*err = p->path[k] + " isn't a DDS array this can read").size() && false;
    if (d.layers != p->info[0].layers) return err && (*err = "the material arrays hold different numbers of photos").size() && false;
    const bool wide = d.format == DXGI_FORMAT_BC5_UNORM || d.format == DXGI_FORMAT_BC3_UNORM || d.format == DXGI_FORMAT_BC3_UNORM_SRGB;
    for (int mip = 0; mip < d.mips; mip++)
      p->sliceBytes[k] += size_t(std::max(1, (std::max(1, d.w >> mip) + 3) / 4)) * size_t(std::max(1, (std::max(1, d.h >> mip) + 3) / 4)) * (wide ? 16 : 8);
  }
  p->slots = std::min(photoPoolSlots, p->info[0].layers);
  for (int k = 0; k < 3; k++) {
    const DdsInfo& d = p->info[k];
    D3D12_HEAP_PROPERTIES heap{};
    heap.Type = D3D12_HEAP_TYPE_DEFAULT;
    D3D12_RESOURCE_DESC rd{};
    rd.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    rd.Width = UINT64(d.w);
    rd.Height = UINT(d.h);
    rd.DepthOrArraySize = UINT16(p->slots);
    rd.MipLevels = UINT16(d.mips);
    rd.Format = d.format;
    rd.SampleDesc.Count = 1;
    if (FAILED(device_->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, nullptr,
                                                IID_PPV_ARGS(&tex[k]))))
      return err && (*err = "photo pool texture").size() && false;
  }
  for (int k = 0; k < 3; k++) {
    PendingArray a;
    a.tex = tex[k], a.format = p->info[k].format, a.mips = p->info[k].mips, a.layers = p->slots;
    viewArray(a, k == 0 ? matAlbedo_ : k == 1 ? matNormal_ : matSurface_, kSrvAlbedo + k);
  }
  p->slotOf.assign(size_t(std::max(p->info[0].layers, kMaterialLibraryLayers)), -1);
  p->bad.assign(p->slotOf.size(), 0);
  for (size_t l = size_t(p->info[0].layers); l < p->bad.size(); l++) p->bad[l] = 1;  // (an older build's arrays: not there)
  p->layerIn.assign(size_t(p->slots), -1);
  p->used.assign(size_t(p->slots), 0);
  loadMark("photo pool: " + std::to_string(p->slots) + " slots for " + std::to_string(p->info[0].layers) + " photos");
  photos_ = std::move(p);
  return true;
}

void Renderer::wantGround(const int* layers, int count) {
  Renderer* r = gRenderer;
  if (!r || !r->photos_) return;
  {
    std::lock_guard<std::mutex> l(r->photos_->m);
    r->photos_->next.assign(layers, layers + count);
  }
  r->servicePhotos(nullptr, nullptr);  // (started now: the stage's meshes go up while it reads)
}

bool Renderer::servicePhotos(const std::vector<int>* now, int* at) {
  PhotoPool& p = *photos_;
  std::lock_guard<std::mutex> l(p.m);
  if (now) p.now = *now, p.frame++;
  p.order.clear();
  auto need = [&](int layer) {
    if (layer >= 0 && size_t(layer) < p.slotOf.size() && !p.needed(layer)) p.order.push_back(layer);
  };
  need(int(Material::Ground) - 1);  // (what stands in for any other)
  for (int g : p.now) need(g);
  for (int g : p.next) need(g);
  if (pool_) {
    std::lock_guard<std::mutex> pl(pool_->m);
    for (const BarkStrip& b : kBarkStrips) {
      const int a = plantAtlas(b.atlas);
      if (a >= 0 && size_t(a) < pool_->refs.size() && pool_->refs[size_t(a)] > 0) need(materialLayer(b.layer));
    }
  }
  bool all = true;
  for (int layer : p.order) {
    const int s = p.slotOf[size_t(layer)];
    if (s >= 0) p.used[size_t(s)] = p.frame;
    else if (!p.bad[size_t(layer)]) all = false;
  }
  if (at)
    for (int i = 0; i < kMaterialLibraryLayers; i++) at[i] = p.slotOf[size_t(i)];
  if (all || p.busy) return all;
  int layer = -1, slot = -1;
  if (!p.pick(layer, slot)) {  // (no slot free: the rest come in once the stage behind has gone)
    if (!p.full) loadMark("photo pool: all " + std::to_string(p.slots) + " slots in use"), p.full = true;
    return true;
  }
  p.busy = true;
  p.job = std::async(std::launch::async, [this] { readPhotos(); });
  return false;
}

void Renderer::waitPhotos() {
  if (photos_ && photos_->job.valid()) photos_->job.wait();
}

// One after another, till all that is needed is in: a single reader, since
// the console's disk is a hard disk.
void Renderer::readPhotos() {
  PhotoPool& p = *photos_;
  const auto from = std::chrono::steady_clock::now();
  TextureStream s;
  std::string err;
  const bool ok = openStream(s, TextureStream::kPhotoBytes, &err);
  int n = 0;
  for (;;) {
    int layer = -1, slot = -1;
    {
      std::lock_guard<std::mutex> l(p.m);
      if (!ok)
        for (int o : p.order) p.bad[size_t(o)] = p.slotOf[size_t(o)] < 0;  // (not tried again every frame)
      if (!ok || stopLoading_ || !p.pick(layer, slot)) {
        p.busy = false;
        break;
      }
      const int old = p.layerIn[size_t(slot)];
      if (old >= 0) p.slotOf[size_t(old)] = -1;
      else p.held++;
      p.layerIn[size_t(slot)] = layer;
    }
    const bool in = readPhoto(layer, slot, s);
    std::lock_guard<std::mutex> l(p.m);
    if (in) {
      p.slotOf[size_t(layer)] = slot, p.used[size_t(slot)] = p.frame;
      n++;
    } else {
      p.layerIn[size_t(slot)] = -1, p.held--;
      p.bad[size_t(layer)] = 1;
      loadMark(std::string("photo pool: ") + kMaterialLibrary[layer].name + " didn't read");
    }
    p.peak = std::max(p.peak, p.held);
  }
  if (!ok) loadMark("photo pool: " + err);
  if (n > 0) {
    char b[96];
    const double took = std::chrono::duration<double>(std::chrono::steady_clock::now() - from).count();
    std::snprintf(b, sizeof b, "photo pool: %d read, %.0f MB in %.1f s", n, s.bytes / 1048576.0, took);
    loadMark(b);
  }
}

// One photo's three pictures into its slot: read, copied and the GPU done
// with it. (No frame reads that slot meanwhile: PhotoPool::pick.)
bool Renderer::readPhoto(int layer, int slot, TextureStream& s) {
  PhotoPool& p = *photos_;
  std::string err;
  std::vector<uint8_t> f;
  ID3D12Resource* const tex[3] = {matAlbedo_.Get(), matNormal_.Get(), matSurface_.Get()};
  for (int k = 0; k < 3; k++) {
    if (stopLoading_) return false;
    const DdsInfo& d = p.info[k];
    f.resize(p.sliceBytes[k]);
    FILE* fp = std::fopen(p.path[k].c_str(), "rb");
    if (!fp) return false;
    const bool there = std::fseek(fp, long(d.data + size_t(layer) * p.sliceBytes[k]), SEEK_SET) == 0;
    const size_t got = there ? std::fread(f.data(), 1, f.size(), fp) : 0;
    std::fclose(fp);
    if (got != f.size()) return false;
    s.bytes += double(got);
    D3D12_RESOURCE_DESC rd = tex[k]->GetDesc();
    rd.DepthOrArraySize = 1;
    const UINT subs = UINT(d.mips);
    std::vector<D3D12_PLACED_SUBRESOURCE_FOOTPRINT> fp3(subs);
    std::vector<UINT> rows(subs);
    std::vector<UINT64> rowBytes(subs);
    UINT64 total = 0;
    device_->GetCopyableFootprints(&rd, 0, subs, 0, fp3.data(), rows.data(), rowBytes.data(), &total);
    if (total > s.size) return false;
    std::vector<D3D12_RESOURCE_BARRIER> to(subs), back(subs);
    for (UINT i = 0; i < subs; i++) {
      to[i].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
      to[i].Transition.pResource = tex[k];
      to[i].Transition.Subresource = i + UINT(slot) * subs;
      to[i].Transition.StateBefore = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
      to[i].Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_DEST;
      back[i] = to[i];
      std::swap(back[i].Transition.StateBefore, back[i].Transition.StateAfter);
    }
    s.list->ResourceBarrier(subs, to.data());
    size_t from = 0;
    for (UINT i = 0; i < subs; i++) {
      const size_t srcRow = size_t(rowBytes[i]);
      for (UINT y = 0; y < rows[i]; y++)
        std::memcpy(s.at + fp3[i].Offset + size_t(y) * fp3[i].Footprint.RowPitch, &f[from + size_t(y) * srcRow], srcRow);
      from += srcRow * rows[i];
      D3D12_TEXTURE_COPY_LOCATION dst{}, src{};
      dst.pResource = tex[k];
      dst.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
      dst.SubresourceIndex = i + UINT(slot) * subs;
      src.pResource = s.buffer.Get();
      src.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
      src.PlacedFootprint = fp3[i];
      s.list->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
    }
    s.list->ResourceBarrier(subs, back.data());
    if (!flushStream(s, &err)) {
      loadMark("photo pool: " + err);
      return false;
    }
  }
  return true;
}

// The texture job: the arrays one after another. One reader, since the
// console's disk is a hard disk: eight files at once had it seeking between
// them, and everything else the load read waited behind them.
void Renderer::streamMaterials(const std::string& dir) {
  const auto from = std::chrono::steady_clock::now();
  TextureStream s;
  std::string err;
  const bool ok = openStream(s, TextureStream::kBytes, &err);
  for (int k = 0; k < kArrays; k++) {
    if (pool_ && k >= kPlantA && k <= kPlantS) continue;  // (read an atlas at a time, as the meshes use them)
    if (photos_ && k >= kMatA && k <= kMatS) continue;  // (and these a photo at a time, as the stages do)
    PendingArray& p = pending_[size_t(k)];
    if (!ok) p.err = err;
    else if (!streamArray(dir + "/" + kArrayFiles[k], p, s)) p.tex.Reset();
  }
  const double took = std::chrono::duration<double>(std::chrono::steady_clock::now() - from).count();
  char b[96];
  std::snprintf(b, sizeof b, "%.0f MB in %.1f s, %.0f MB/s", s.bytes / 1048576.0, took, s.bytes / 1048576.0 / std::max(took, 1e-3));
  materialRead_ = b;
}

void Renderer::viewArray(const PendingArray& p, Com<ID3D12Resource>& out, int srvSlot) {
  D3D12_SHADER_RESOURCE_VIEW_DESC sv{};
  sv.Format = p.format;
  sv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DARRAY;
  sv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
  sv.Texture2DArray.MipLevels = UINT(p.mips);
  sv.Texture2DArray.ArraySize = UINT(p.layers);
  srvAll(srvSlot, p.tex.Get(), &sv);
  out = p.tex;
}

bool Renderer::loadMaterials(const std::string& dir, std::string* err) {
  // Empty views first, so the world's table is whole without them.
  for (int slot : {kSrvAlbedo, kSrvNormal, kSrvSurface}) {
    D3D12_SHADER_RESOURCE_VIEW_DESC sv{};
    sv.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    sv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DARRAY;
    sv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    sv.Texture2DArray.MipLevels = 1;
    sv.Texture2DArray.ArraySize = 1;
    srvAll(slot, nullptr, &sv);
  }
  for (int i = 0; i < kPlantTextures + kImpostorTextures; i++) {
    D3D12_SHADER_RESOURCE_VIEW_DESC sv{};
    sv.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    sv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DARRAY;
    sv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    sv.Texture2DArray.MipLevels = 1;
    sv.Texture2DArray.ArraySize = 1;
    srvAll(kSrvPlant + i, nullptr, &sv);
  }
  // Read and set out on their own threads (the files are the slow part:
  // 7 s of the Xbox's load), while the game builds its first stage.
  // The plants' atlases as a pool, read in as the meshes use them (else whole, as before).
  if (plantPoolSlots > 0) {
    std::string poolErr;
    if (!openPlantPool(dir, &poolErr)) loadMark("no plant pool (" + poolErr + "): every plant atlas held");
  }
  if (photoPoolSlots > 0 && pool_) {
    std::string poolErr;
    if (!openPhotoPool(dir, &poolErr)) loadMark("no photo pool (" + poolErr + "): every photo held");
  }
  materialDir_ = dir;
  materialNote_ = "materials not loaded yet";
  if (!deferMaterials) return finishMaterials(err);
  return true;
}

// Read on a thread of its own while the game goes on: a gigabyte, the
// longest read of the load.
void Renderer::startMaterials() {
  if (materialsAsked_) return;
  materialsAsked_ = true;
  pending_.assign(kArrays, PendingArray{});
  materialNote_ = "materials loading";
  materialJob_ = std::async(std::launch::async, [this] { streamMaterials(materialDir_); });
}

bool Renderer::finishMaterials(std::string* err) {
  startMaterials();
  if (!materialJob_.valid()) return materialsLoaded_;
  materialJob_.get();
  waitIdle();  // (their slots' empty views may be in use)
  auto ok = [&](int a, int b) {
    for (int k = a; k < b; k++)
      if (!pending_[size_t(k)].ok) return false;
    return true;
  };
  // (Each group whole or not at all, as the arrays were loaded before.)
  plantsLoaded_ = pool_ ? true : ok(kPlantA, kPlantS + 1);
  if (plantsLoaded_ && !pool_)
    for (int k = 0; k < 3; k++) viewArray(pending_[size_t(kPlantA + k)], k == 0 ? plantAlbedo_ : k == 1 ? plantNormal_ : plantSurface_, kSrvPlant + k);
  // The far trees' impostors (tools/impostors.py); the scenery draws them
  // only where it found them too (core/meshes.cpp), else its old stand-ins.
  impostorsLoaded_ = ok(kImpA, kImpN + 1);
  if (impostorsLoaded_) {
    viewArray(pending_[kImpA], impAlbedo_, kSrvImpostor);
    viewArray(pending_[kImpN], impNormal_, kSrvImpostor + 1);
  }
  materialsLoaded_ = photos_ ? true : ok(kMatA, kMatS + 1);
  if (materialsLoaded_ && !photos_) {
    viewArray(pending_[kMatA], matAlbedo_, kSrvAlbedo);
    viewArray(pending_[kMatN], matNormal_, kSrvNormal);
    viewArray(pending_[kMatS], matSurface_, kSrvSurface);
  }
  // (An older build's arrays hold only the shared seven: the biomes then keep those.)
  matLayers_ = materialsLoaded_ ? std::min({int(matAlbedo_->GetDesc().DepthOrArraySize), int(matNormal_->GetDesc().DepthOrArraySize),
                                            int(matSurface_->GetDesc().DepthOrArraySize), kMaterialLibraryLayers})
                                : 0;
  if (materialsLoaded_) {
    materialNote_ = "materials loaded";
  } else {
    for (int k = kMatA; k <= kMatS; k++)
      if (!pending_[size_t(k)].ok) {
        materialNote_ = "no materials: " + pending_[size_t(k)].err;
        if (err) *err = pending_[size_t(k)].err;
        break;
      }
  }
  pending_.clear();
  loadMark("material textures in place (" + materialRead_ + "); waited");
  return materialsLoaded_;
}

bool Renderer::makeShadow(int size, std::string* err) {
  waitIdle();
  farShadowValid_ = nearShadowValid_ = false;
  // One depth texture with a slice per cascade.
  D3D12_CLEAR_VALUE cv{};
  cv.Format = DXGI_FORMAT_D32_FLOAT;
  cv.DepthStencil.Depth = 1;
  D3D12_HEAP_PROPERTIES heap{};
  heap.Type = D3D12_HEAP_TYPE_DEFAULT;
  D3D12_RESOURCE_DESC rd{};
  rd.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
  rd.Width = UINT64(size);
  rd.Height = UINT(size);
  rd.DepthOrArraySize = kShadowSlices;
  rd.MipLevels = 1;
  rd.Format = DXGI_FORMAT_R32_TYPELESS;
  rd.SampleDesc.Count = 1;
  rd.Flags = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
  Com<ID3D12Resource> t;
  TRY(device_->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, &cv,
                                       IID_PPV_ARGS(&t)),
      "shadow maps");
  shadow_ = t;
  shadowSize_ = size;
  for (int i = 0; i < kShadowSlices; i++) {
    D3D12_DEPTH_STENCIL_VIEW_DESC dv{};
    dv.Format = DXGI_FORMAT_D32_FLOAT;
    dv.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE2DARRAY;
    dv.Texture2DArray.FirstArraySlice = UINT(i);
    dv.Texture2DArray.ArraySize = 1;
    device_->CreateDepthStencilView(shadow_.Get(), &dv, dsv(kDsvShadow + i));
  }
  D3D12_SHADER_RESOURCE_VIEW_DESC sv{};
  sv.Format = DXGI_FORMAT_R32_FLOAT;
  sv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2DARRAY;
  sv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
  sv.Texture2DArray.MipLevels = 1;
  sv.Texture2DArray.ArraySize = kShadowSlices;
  srvAll(kSrvShadow, shadow_.Get(), &sv);
  return makeCanopy(err);
}

bool Renderer::makeCanopy(std::string* err) {
  if (canopyDepth_) return true;
  canopyValid_ = false;
  D3D12_CLEAR_VALUE cv{};
  cv.Format = DXGI_FORMAT_D32_FLOAT;
  cv.DepthStencil.Depth = 1;
  D3D12_HEAP_PROPERTIES heap{};
  heap.Type = D3D12_HEAP_TYPE_DEFAULT;
  D3D12_RESOURCE_DESC rd{};
  rd.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
  rd.Width = UINT64(kCanopyTexels);
  rd.Height = UINT(kCanopyTexels);
  rd.DepthOrArraySize = 1;
  rd.MipLevels = 1;
  rd.Format = DXGI_FORMAT_R32_TYPELESS;
  rd.SampleDesc.Count = 1;
  rd.Flags = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
  TRY(device_->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &rd, kRest, &cv, IID_PPV_ARGS(&canopyDepth_)),
      "canopy map");
  D3D12_DEPTH_STENCIL_VIEW_DESC dv{};
  dv.Format = DXGI_FORMAT_D32_FLOAT;
  dv.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE2D;
  device_->CreateDepthStencilView(canopyDepth_.Get(), &dv, dsv(kDsvCanopy));
  const auto rt = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, uav = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
  const auto psr = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
  if (!(canopyCol_ = texture(kCanopyTexels, kCanopyTexels, kColour, rt, kRest, 1, nullptr, err, "canopy map"))) return false;
  device_->CreateRenderTargetView(canopyCol_.Get(), nullptr, rtv(kRtvCanopy));
  if (!(canopyBlur_ = texture(kCanopyBlurTexels, kCanopyBlurTexels, kGi, uav, psr, 1, nullptr, err, "canopy map"))) return false;
  if (!(canopyTop_ = texture(kCanopyBlurTexels, kCanopyBlurTexels, DXGI_FORMAT_R32_FLOAT, uav, psr, 1, nullptr, err,
                             "canopy map")))
    return false;
  srvAll(kSrvCanopy, canopyBlur_.Get(), nullptr);
  srvAll(kSrvCanopy + 1, canopyTop_.Get(), nullptr);
  return makeSkyField(err);
}

bool Renderer::makeSkyField(std::string* err) {
  D3D12_HEAP_PROPERTIES heap{};
  heap.Type = D3D12_HEAP_TYPE_DEFAULT;
  D3D12_DEPTH_STENCIL_VIEW_DESC dv{};
  dv.Format = DXGI_FORMAT_D32_FLOAT;
  dv.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE2D;
  D3D12_CLEAR_VALUE cv{};
  cv.Format = DXGI_FORMAT_D32_FLOAT;
  const auto ds = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, uav = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
  cv.DepthStencil.Depth = 0;
  if (!(canopyLow_ = texture(kCanopyTexels, kCanopyTexels, DXGI_FORMAT_R32_TYPELESS, ds, kRest, 1, &cv, err, "sky field"))) return false;
  device_->CreateDepthStencilView(canopyLow_.Get(), &dv, dsv(kDsvCanopyLow));
  cv.DepthStencil.Depth = 1;
  if (!(skyLand_ = texture(kSkyColumns, kSkyColumns, DXGI_FORMAT_R32_TYPELESS, ds, kRest, 1, &cv, err, "sky field"))) return false;
  device_->CreateDepthStencilView(skyLand_.Get(), &dv, dsv(kDsvSkyLand));
  if (!(skyColumns_ = texture(kSkyColumns, kSkyColumns, kHdr, uav, kRest, 1, nullptr, err, "sky field"))) return false;
  if (!(skyColour_ = texture(kSkyColumns, kSkyColumns, kHdr, uav, kRest, 1, nullptr, err, "sky field"))) return false;
  if (!(skySun_ = texture(kSkyColumns, kSkyColumns, kHdr, uav, kRest, 1, nullptr, err, "sky field"))) return false;
  if (!(skyLandNow_ = texture(kSkyColumns, kSkyColumns, DXGI_FORMAT_R32_FLOAT, D3D12_RESOURCE_FLAG_NONE, kAllRead, 1, nullptr, err, "sky field"))) return false;
  for (int i = 0; i < 4; i++) {
    const bool next = i >= 2;
    D3D12_RESOURCE_DESC rd{};
    rd.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE3D;
    rd.Width = UINT64(kSkyGrid);
    rd.Height = UINT(kSkyGrid);
    rd.DepthOrArraySize = UINT16(kSkyLayers);
    rd.MipLevels = 1;
    rd.Format = kHdr;
    rd.SampleDesc.Count = 1;
    rd.Flags = next ? uav : D3D12_RESOURCE_FLAG_NONE;
    TRY(device_->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &rd, next ? kRest : kAllRead, nullptr,
                                         IID_PPV_ARGS(&(next ? skyNext_[i - 2] : skyGrid_[i]))), "sky field");
  }
  if (!(skyWideLand_ = texture(SkyMap::kLand, SkyMap::kLand, DXGI_FORMAT_R32_FLOAT, D3D12_RESOURCE_FLAG_NONE, kAllRead, 1, nullptr, err, "sky field"))) return false;
  if (!(skyWide_ = texture(SkyMap::kSky, SkyMap::kSky, kHdr, D3D12_RESOURCE_FLAG_NONE, kAllRead, 1, nullptr, err, "sky field"))) return false;
  D3D12_SHADER_RESOURCE_VIEW_DESC sv{};
  sv.Format = DXGI_FORMAT_R32_FLOAT;
  sv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
  sv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
  sv.Texture2D.MipLevels = 1;
  srvAll(kSrvSkyField, skyGrid_[0].Get(), nullptr);
  srvAll(kSrvSkyField + 1, skyGrid_[1].Get(), nullptr);
  srvAll(kSrvSkyField + 2, skyLandNow_.Get(), &sv);
  srvAll(kSrvSkyField + 3, skyWide_.Get(), nullptr);
  skyFieldValid_ = false;
  skyWideOf_ = nullptr;
  return true;
}

// A stage's land for the sky field (core/sky_map.h) to the GPU, when the
// stage is another: recorded into this frame's list.
bool Renderer::uploadSkyMap(const SkyMap& m, std::string* err) {
  ID3D12Resource* to[2] = {skyWideLand_.Get(), skyWide_.Get()};
  D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp[2]{};
  UINT64 total = 0;
  for (int i = 0; i < 2; i++) {
    const D3D12_RESOURCE_DESC rd = to[i]->GetDesc();
    const UINT64 from = (total + D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT - 1) / D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT * D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT;
    UINT64 bytes = 0;
    device_->GetCopyableFootprints(&rd, 0, 1, from, &fp[i], nullptr, nullptr, &bytes);
    total = from + bytes;
  }
  D3D12_HEAP_PROPERTIES up{};
  up.Type = D3D12_HEAP_TYPE_UPLOAD;
  D3D12_RESOURCE_DESC bd{};
  bd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
  bd.Width = total;
  bd.Height = bd.DepthOrArraySize = bd.MipLevels = 1;
  bd.SampleDesc.Count = 1;
  bd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
  Com<ID3D12Resource> buffer;
  TRY(device_->CreateCommittedResource(&up, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&buffer)),
      "sky field upload");
  uint8_t* dst = nullptr;
  D3D12_RANGE none{0, 0};
  TRY(buffer->Map(0, &none, reinterpret_cast<void**>(&dst)), "Map (sky field)");
  for (int y = 0; y < SkyMap::kLand; y++)
    std::memcpy(dst + fp[0].Offset + size_t(y) * fp[0].Footprint.RowPitch, &m.land[size_t(y) * SkyMap::kLand], SkyMap::kLand * sizeof(float));
  for (int y = 0; y < SkyMap::kSky; y++) {
    uint16_t row[SkyMap::kSky * 4];
    for (int x = 0; x < SkyMap::kSky; x++) {
      const Vector4& s = m.sky[size_t(y) * SkyMap::kSky + size_t(x)];
      row[x * 4] = toHalf(s.x), row[x * 4 + 1] = toHalf(s.y), row[x * 4 + 2] = toHalf(s.z), row[x * 4 + 3] = toHalf(s.w);
    }
    std::memcpy(dst + fp[1].Offset + size_t(y) * fp[1].Footprint.RowPitch, row, sizeof row);
  }
  buffer->Unmap(0, nullptr);
  for (int i = 0; i < 2; i++) {
    transition(to[i], kAllRead, D3D12_RESOURCE_STATE_COPY_DEST);
    D3D12_TEXTURE_COPY_LOCATION a{}, b{};
    a.pResource = to[i];
    a.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
    b.pResource = buffer.Get();
    b.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
    b.PlacedFootprint = fp[i];
    list_->CopyTextureRegion(&a, 0, 0, 0, &b, nullptr);
    transition(to[i], D3D12_RESOURCE_STATE_COPY_DEST, kAllRead);
  }
  dead_.push_back({std::move(buffer), kPendingFence, 0, nullptr, 0, 0});
  return true;
}

// The volumetric clouds' noise and weather map: made here, baked by
// compute at the first frame (cloud_noise_cs, cloud_map_cs).
bool Renderer::makeClouds(std::string* err) {
  D3D12_HEAP_PROPERTIES heap{};
  heap.Type = D3D12_HEAP_TYPE_DEFAULT;
  auto vol = [&](int n, Com<ID3D12Resource>& out) {
    D3D12_RESOURCE_DESC rd{};
    rd.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE3D;
    rd.Width = UINT64(n);
    rd.Height = UINT(n);
    rd.DepthOrArraySize = UINT16(n);
    rd.MipLevels = 1;
    rd.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    rd.SampleDesc.Count = 1;
    rd.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    return device_->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                                            nullptr, IID_PPV_ARGS(&out));
  };
  TRY(vol(kCloudShapeTexels, cloudShape_), "clouds' shape noise");
  TRY(vol(kCloudDetailTexels, cloudDetail_), "clouds' detail noise");
  if (!(cloudMap_ = texture(kCloudMapTexels, kCloudMapTexels, DXGI_FORMAT_R8G8B8A8_UNORM,
                            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, 1, nullptr,
                            err, "clouds' weather map")))
    return false;
  srvAll(kSrvCloudMap, cloudMap_.Get(), nullptr);
  cloudBaked_ = false;
  return true;
}

// What sorting the sward takes (grass_cull_cs). A graphics card or driver
// that won't do some of it draws the grass a square at a time.
static_assert(kSwardLevels == 7 && kSwardLiteLevel == 3 && kSwardFarLevel == 6 && kFineLevels == 3, "the levels, as grass_cull_cs has them");
// How many clumps each list holds: all round the camera there are about 750
// within 6 m, 500 in each of the next two rings, 2,500 to 3,000 in each of
// the lite ones and, ahead, 15,000 far ones.
constexpr UINT kSwardRoom[3] = {2048, 8192, 40960};
constexpr UINT kFineRoom = 8192;  // (and the finer leaves': about 1,000, 2,000 and 5,300 all round)
constexpr UINT kSwardArgsBytes = UINT(sizeof(D3D12_DRAW_INDEXED_ARGUMENTS)) * kSwardMeshes;
constexpr UINT kSwardConstants = 36;
// Each frame's upload: the draws as they start, then each square's constants.
constexpr UINT kSwardSquares = 512;  // (at 80 m there are about 180 squares all round)
constexpr UINT kSwardCb = 256;
static_assert(kSwardArgsBytes <= kSwardCb && kSwardConstants * 4 <= kSwardCb, "each in its 256 bytes");
UINT swardFirst(int level) {
  if (level > kSwardFarLevel) return swardFirst(kSwardFarLevel) + kSwardRoom[2] + UINT(level - kSwardLevels) * kFineRoom;
  return UINT(std::min(level, kSwardLiteLevel)) * kSwardRoom[0] + UINT(std::max(level - kSwardLiteLevel, 0)) * kSwardRoom[1];
}

bool Renderer::makeSward(std::string*) {
  static_assert(kSwardLists == kSwardMeshes, "a list a level");
  auto buffer = [&](D3D12_HEAP_TYPE heap, UINT64 bytes, D3D12_RESOURCE_FLAGS flags, D3D12_RESOURCE_STATES state) {
    D3D12_HEAP_PROPERTIES hp{};
    hp.Type = heap;
    D3D12_RESOURCE_DESC bd{};
    bd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    bd.Width = bytes;
    bd.Height = bd.DepthOrArraySize = bd.MipLevels = 1;
    bd.SampleDesc.Count = 1;
    bd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    bd.Flags = flags;
    Com<ID3D12Resource> r;
    if (FAILED(device_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &bd, state, nullptr, IID_PPV_ARGS(&r)))) r.Reset();
    return r;
  };
  D3D12_INDIRECT_ARGUMENT_DESC arg{};
  arg.Type = D3D12_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED;
  D3D12_COMMAND_SIGNATURE_DESC cs{};
  cs.ByteStride = UINT(sizeof(D3D12_DRAW_INDEXED_ARGUMENTS));
  cs.NumArgumentDescs = 1;
  cs.pArgumentDescs = &arg;
  if (FAILED(device_->CreateCommandSignature(&cs, nullptr, IID_PPV_ARGS(&swardDraw_)))) return true;
  const auto uav = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
  bool ok = bool(swardArgs_ = buffer(D3D12_HEAP_TYPE_DEFAULT, kSwardArgsBytes, uav, D3D12_RESOURCE_STATE_COMMON));
  ok = ok && (swardBack_ = buffer(D3D12_HEAP_TYPE_READBACK, UINT64(kSwardArgsBytes) * kFrames, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST));
  for (auto& s : swardStart_)
    ok = ok && (s = buffer(D3D12_HEAP_TYPE_UPLOAD, UINT64(kSwardCb) * (1 + kSwardSquares), D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ));
  // (Last: with them there is all of it, Sink::drawSward.)
  if (ok) swardLists_ = buffer(D3D12_HEAP_TYPE_DEFAULT, UINT64(swardFirst(kSwardMeshes)) * kVertexBytes, uav, D3D12_RESOURCE_STATE_COMMON);
  return true;
}

// The squares the scene collected, sorted into the levels' lists: on the
// main list, before anything of the scene is drawn. The lists are waited
// for only when the grass is drawn (drawSwardLists), the whole world later.
void Renderer::sortSward(const Matrix& viewProj, Vector3 eye, int slot) {
  if (swardSquares_.empty()) return;
  // Nearest first: a list is roughly in the order its clumps were sorted
  // in, so near leaves hide those behind them before they are shaded.
  std::sort(swardSquares_.begin(), swardSquares_.end(), [](const SwardSquare& a, const SwardSquare& b) { return a.dist < b.dist; });
  if (swardSquares_.size() > kSwardSquares) swardSquares_.resize(kSwardSquares);
  D3D12_DRAW_INDEXED_ARGUMENTS start[kSwardMeshes]{};
  for (int i = 0; i < kSwardMeshes; i++) start[i].IndexCountPerInstance = swardMesh_[i].count, start[i].StartInstanceLocation = swardFirst(i);
  void* at = nullptr;
  D3D12_RANGE none{0, 0};
  if (FAILED(swardStart_[slot]->Map(0, &none, &at))) {
    swardSquares_.clear();
    return;
  }
  std::memcpy(at, start, sizeof start);
  // (Buffers are back in the common state at the start of every list.)
  transition(swardArgs_.Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST);
  list_->CopyBufferRegion(swardArgs_.Get(), 0, swardStart_[slot].Get(), 0, kSwardArgsBytes);
  transition(swardArgs_.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
  transition(swardLists_.Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
  float k[kSwardConstants] = {};
  // The view's sides: w + x, w - x, w + y, w - y of the clip position.
  for (int p = 0; p < 4; p++) {
    const float s = p % 2 ? -1.0f : 1.0f;
    const Matrix& m = viewProj;
    float q[4] = {m.m3 + s * (p < 2 ? m.m0 : m.m1), m.m7 + s * (p < 2 ? m.m4 : m.m5), m.m11 + s * (p < 2 ? m.m8 : m.m9),
                  m.m15 + s * (p < 2 ? m.m12 : m.m13)};
    const float len = std::max(std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2]), 1e-6f);
    for (int i = 0; i < 4; i++) k[p * 4 + i] = q[i] / len;
  }
  put3(k + 16, eye);
  k[19] = gGrassReach;
  std::memcpy(k + 21, kSwardRoom, sizeof kSwardRoom);
  for (int i = 0; i + 1 < kSwardLevels; i++) k[24 + i] = kSwardEnds[i];
  for (int i = 0; i < kFineLevels; i++) k[32 + i] = gGrassFine ? kFineEnds[i] : 0.0f;
  std::memcpy(k + 35, &kFineRoom, sizeof kFineRoom);
  list_->SetPipelineState(swardCullPso_.Get());
  list_->SetComputeRootSignature(swardSig_.Get());
  list_->SetComputeRootUnorderedAccessView(2, swardLists_->GetGPUVirtualAddress());
  list_->SetComputeRootUnorderedAccessView(3, swardArgs_->GetGPUVirtualAddress());
  UINT64 cb = kSwardCb;
  for (const SwardSquare& s : swardSquares_) {
    std::memcpy(k + 20, &s.count, sizeof s.count);
    std::memcpy(static_cast<uint8_t*>(at) + cb, k, sizeof k);
    list_->SetComputeRootConstantBufferView(0, swardStart_[slot]->GetGPUVirtualAddress() + cb);
    list_->SetComputeRootShaderResourceView(1, s.at);
    list_->Dispatch((s.count + 63) / 64, 1, 1);
    cb += kSwardCb;
  }
  swardStart_[slot]->Unmap(0, nullptr);
  mark(list_.Get(), "grass sorted");
}

// The lists, with the sward's pipeline and constants set.
void Renderer::drawSwardLists(int slot) {
  if (swardSquares_.empty()) return;
  const auto uav = D3D12_RESOURCE_STATE_UNORDERED_ACCESS, vb = D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER;
  const auto read = D3D12_RESOURCE_STATES(D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT | D3D12_RESOURCE_STATE_COPY_SOURCE);
  transition(swardLists_.Get(), uav, vb);
  transition(swardArgs_.Get(), uav, read);
  const D3D12_VERTEX_BUFFER_VIEW lists{swardLists_->GetGPUVirtualAddress(), swardFirst(kSwardMeshes) * kVertexBytes, kVertexBytes};
  for (int i = 0; i < kSwardMeshes; i++) {
    if (i >= kSwardLevels && !gGrassFine) break;
    const D3D12_VERTEX_BUFFER_VIEW views[2] = {swardMesh_[i].view, lists};
    list_->IASetVertexBuffers(0, 2, views);
    list_->IASetIndexBuffer(&swardMesh_[i].index);
    list_->ExecuteIndirect(swardDraw_.Get(), 1, swardArgs_.Get(), UINT64(i) * sizeof(D3D12_DRAW_INDEXED_ARGUMENTS), nullptr, 0);
    drew("grass draws");
    counting_.sceneDraws++;
  }
  counting_.sceneTris += swardTris_;  // (as last read back)
  list_->CopyBufferRegion(swardBack_.Get(), UINT64(kSwardArgsBytes) * UINT64(slot), swardArgs_.Get(), 0, kSwardArgsBytes);
  swardPending_[slot] = true;
  swardSquares_.clear();
}

// --- leaving out what can't be seen (core/geo_cull.h) -------------------------

namespace {
// What a set holds. Of four heavy stops counted (2026-12-23, offline), the
// most instances were the woods' scene's 5,500 and the moor's three shadow
// maps' 9,900 together; no scene had more than 2.5M triangles, instanced ones
// and all. What doesn't fit is drawn as it came.
constexpr UINT kCullInstances0 = 32768;
constexpr UINT kCullIndexBytes = 8u << 20;  // 16-bit: 1.4M triangles
constexpr UINT kCullPatchBytes = 16u << 20;  // of the models in patches: 2.8M triangles, of which most are only room (cullPatches)
constexpr UINT kCullMostDraws = 4096;
constexpr UINT kCullWorkBytes = 768u << 10;
constexpr UINT kDrawArgs = UINT(sizeof(D3D12_DRAW_INDEXED_ARGUMENTS));
constexpr UINT kSlice = 64;  // (cull_instances_cs: a group's instances)
}  // namespace

// (Anything it can't make: everything is drawn, as it was.)
void Renderer::makeCull() {
  auto buffer = [&](D3D12_HEAP_TYPE heap, UINT64 bytes, D3D12_RESOURCE_FLAGS flags, D3D12_RESOURCE_STATES state) {
    D3D12_HEAP_PROPERTIES hp{};
    hp.Type = heap;
    D3D12_RESOURCE_DESC bd{};
    bd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    bd.Width = bytes;
    bd.Height = bd.DepthOrArraySize = bd.MipLevels = 1;
    bd.SampleDesc.Count = 1;
    bd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    bd.Flags = flags;
    Com<ID3D12Resource> r;
    if (FAILED(device_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &bd, state, nullptr, IID_PPV_ARGS(&r)))) r.Reset();
    return r;
  };
  D3D12_INDIRECT_ARGUMENT_DESC arg{};
  arg.Type = D3D12_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED;
  D3D12_COMMAND_SIGNATURE_DESC cs{};
  cs.ByteStride = kDrawArgs;
  cs.NumArgumentDescs = 1;
  cs.pArgumentDescs = &arg;
  if (FAILED(device_->CreateCommandSignature(&cs, nullptr, IID_PPV_ARGS(&countedDraw_)))) return;
  const auto uav = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
  const auto common = D3D12_RESOURCE_STATE_COMMON;
  for (CullSet& c : cullSets_) {
    c.lists = buffer(D3D12_HEAP_TYPE_DEFAULT, UINT64(kCullInstances0) * kVertexBytes, uav, common);
    c.indices = buffer(D3D12_HEAP_TYPE_DEFAULT, kCullIndexBytes, uav, common);
    c.args = buffer(D3D12_HEAP_TYPE_DEFAULT, UINT64(kCullMostDraws) * kDrawArgs, uav, common);
    c.back = buffer(D3D12_HEAP_TYPE_READBACK, UINT64(kCullMostDraws) * kDrawArgs * kFrames, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
    c.patchIndices = buffer(D3D12_HEAP_TYPE_DEFAULT, kCullPatchBytes, uav, common);
    if (!c.lists || !c.indices || !c.patchIndices || !c.args || !c.back) return;
    for (int i = 0; i < kFrames; i++) {
      c.work[i] = buffer(D3D12_HEAP_TYPE_UPLOAD, kCullWorkBytes, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ);
      D3D12_RANGE none{0, 0};
      if (!c.work[i] || FAILED(c.work[i]->Map(0, &none, reinterpret_cast<void**>(&c.mapped[i])))) return;
    }
  }
  if ((pyramid_ = texture(kPyramidTexW, kPyramidTexH, DXGI_FORMAT_R32_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, kRest, 1, nullptr, nullptr,
                          "depth pyramid")))
    srvAll(kSrvPyramid, pyramid_.Get(), nullptr);
  // (Without it, meshes already in the GPU's own memory stay whole.)
  meshBack_ = buffer(D3D12_HEAP_TYPE_READBACK, kBackBytes, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
  void* back = nullptr;
  if (meshBack_ && SUCCEEDED(meshBack_->Map(0, nullptr, &back))) backMapped_ = static_cast<const uint8_t*>(back);
  else meshBack_.Reset();
  cullMade_ = true;
}

void Renderer::cullBegin(CullSet& c) {
  c.listTop = c.indexTop = c.patchTop = 0;
  c.asked = c.whole = 0;
  c.workTop = kCullMostDraws * kDrawArgs;  // (the draws as they start come first)
  c.draws.clear();
  c.runs.clear();
}

D3D12_GPU_VIRTUAL_ADDRESS Renderer::cullView(CullSet& c, int slot, const CullView& v) {
  const UINT at = (c.workTop + 255u) & ~255u;
  std::memcpy(c.mapped[slot] + at, &v, sizeof v);
  c.workTop = at + UINT(sizeof v);
  return c.work[slot]->GetGPUVirtualAddress() + at;
}

// A mesh in patches (cull_meshes_cs), with room for every patch it might want
// at its distance. False: no room, so it is to be drawn as if it had none.
bool Renderer::cullMesh(CullSet& c, int slot, D3D12_GPU_VIRTUAL_ADDRESS view, const CullView& v, const PatchView& pv, SceneDraw& d) {
  constexpr UINT kPatchIndexBytes = UINT(kPatchCorners) * 2, kRecordBytes = 64;
  const MeshPatches& m = d.fine->made;
  Matrix at;
  std::memcpy(&at, d.k, sizeof at);
  const float size = Vector3Length({at.m0, at.m1, at.m2});
  const Vector3 centre = Vector3Transform(m.round.c, at);
  const UINT n = UINT(meshPatchesWanted(pv, m, Vector3Distance(centre, {v.eye[0], v.eye[1], v.eye[2]}), size));
  const UINT bytes = n * kPatchIndexBytes, record = (c.workTop + 15u) & ~15u;
  if (n == 0 || c.indexTop + bytes > kCullIndexBytes || c.draws.size() >= kCullMostDraws || record + kRecordBytes > kCullWorkBytes - 2048) return false;
  uint8_t* work = c.mapped[slot] + record;
  std::memcpy(work, &at, 48);  // (a Matrix lies in memory row by row)
  const float how[2] = {pv.scale, size};
  const UINT flat[2] = {pv.flat ? 1u : 0u, 0};
  std::memcpy(work + 48, how, sizeof how), std::memcpy(work + 56, flat, sizeof flat);
  c.workTop = record + kRecordBytes;
  d.args = UINT(c.draws.size()) * kDrawArgs;
  c.draws.push_back({0, 1, 0, 0, 0});
  c.runs.push_back({CullSet::Run::Meshes, view, d.fine->at, {record, d.fine->patchesAt, n, c.indexTop, d.args}, (n + 63) / 64});
  d.index = {c.indices->GetGPUVirtualAddress() + c.indexTop, bytes, DXGI_FORMAT_R16_UINT};
  c.indexTop += bytes;
  return true;
}

long Renderer::cullDraws(CullSet& c, int slot, D3D12_GPU_VIRTUAL_ADDRESS view, const CullView& v, const PatchView& pv, std::vector<SceneDraw>& draws) {
  long tris = 0, all = 0;
  const bool fine = meshPatching();
  for (SceneDraw& d : draws) {
    all += d.count / 3;
    if (fine && d.fine && cullMesh(c, slot, view, v, pv, d)) {
      tris += d.count / 3;
      continue;
    }
    if (!(gGeoCull & kCullClusters)) continue;
    const Clusters& cl = d.clusters;
    const UINT bytes = cl.count * UINT(kClusterCorners) * 2;
    if (cl.count == 0 || c.indexTop + bytes > kCullIndexBytes || c.draws.size() >= kCullMostDraws) continue;
    d.args = UINT(c.draws.size()) * kDrawArgs;
    c.draws.push_back({0, 1, 0, 0, 0});
    c.runs.push_back({CullSet::Run::Clusters, view, cl.at, {cl.indexAt, cl.ballsAt, cl.count, c.indexTop, d.args}, (cl.count + 63) / 64});
    d.index = {c.indices->GetGPUVirtualAddress() + c.indexTop, bytes, DXGI_FORMAT_R16_UINT};
    c.indexTop += bytes;
    tris += d.count / 3;
  }
  c.asked += tris;
  c.whole += all - tris;
  return tris;
}

long Renderer::cullDetail(CullSet& c, int slot, D3D12_GPU_VIRTUAL_ADDRESS view, const CullView& v, const PatchView& pv, std::vector<DetailDraw>& draws) {
  std::vector<DetailDraw> patched;
  for (const DetailDraw& d : draws)
    if (d.patches) patched.push_back(d);
  if (patched.empty()) return cullInstances(c, slot, view, draws);
  draws.erase(std::remove_if(draws.begin(), draws.end(), [](const DetailDraw& d) { return d.patches != nullptr; }), draws.end());
  const long tris = cullPatches(c, slot, view, v, pv, patched) + cullInstances(c, slot, view, draws);
  draws.insert(draws.end(), patched.begin(), patched.end());
  return tris;
}

// The models in patches (cull_patches_cs): each instance in view a draw of
// its own, with room in patchIndices for every patch it might want at its
// distance (patchesWanted: some twice what it gets). Returns 0: what the
// draws came as is no number of triangles.
long Renderer::cullPatches(CullSet& c, int slot, D3D12_GPU_VIRTUAL_ADDRESS view, const CullView& v, const PatchView& pv, std::vector<DetailDraw>& draws) {
  constexpr UINT kPatchIndexBytes = UINT(kPatchCorners) * 2, kRecordBytes = 32, kSliceBytes = 16;
  uint8_t* work = c.mapped[slot];
  const Vector3 eye{v.eye[0], v.eye[1], v.eye[2]};
  // In view, and not wholly the next level's (world.hlsli lodOut, measured across the ground).
  auto drawn = [&](const DetailDraw& d, Vector3 at, float size) {
    if (d.lod[1] < 0 && d.lod[2] > 0 && std::hypot(at.x - eye.x, at.z - eye.z) > -d.lod[1] * (1 + d.lod[2])) return false;
    return ballKept(v, at, d.patches->reach * size);
  };
  // Among many great trees all of it may not fit: then all are drawn a little coarser alike, rather than the last ones not at all.
  PatchView all = pv;
  for (int tries = 0; tries < 24; tries++) {
    UINT64 room = 0;
    for (const DetailDraw& d : draws)
      for (UINT i = 0; i < d.count; i++) {
        const Vector3 at{d.at[i].x, d.at[i].y, d.at[i].z};
        if (drawn(d, at, d.at[i].w)) room += UINT64(std::max(patchesWanted(all, d.patches->patches, d.patches->reach, Vector3Distance(at, eye), d.at[i].w), 1)) * kPatchIndexBytes;
      }
    if (c.patchTop + room <= kCullPatchBytes) break;
    all.scale *= 0.85f;
  }
  std::vector<DetailDraw> out;
  std::vector<UINT> records;  // each instance's place in `work`, and how many patches it may want
  UINT slices = 0;            // the slices of these still to be written
  for (const DetailDraw& d : draws) {
    DetailDraw g = d;
    g.args = UINT(c.draws.size()) * kDrawArgs, g.draws = 0;
    records.clear(), slices = 0;
    c.workTop = (c.workTop + 15u) & ~15u;
    for (UINT i = 0; i < d.count; i++) {
      const Vector3 at{d.at[i].x, d.at[i].y, d.at[i].z};
      const float size = d.at[i].w;
      if (!drawn(d, at, size)) continue;
      PatchView want = all;
      UINT n = 0;
      const float far0 = Vector3Distance(at, eye);
      for (;; want.scale *= 0.5f) {
        n = UINT(patchesWanted(want, d.patches->patches, d.patches->reach, far0, size));
        if (n <= 1 || c.patchTop + n * kPatchIndexBytes <= kCullPatchBytes) break;
      }
      n = std::max(n, 1u);
      if (c.patchTop + n * kPatchIndexBytes > kCullPatchBytes || c.draws.size() >= kCullMostDraws ||
          c.workTop + kRecordBytes + (slices + n / kSlice + 1) * kSliceBytes > kCullWorkBytes - 2048) {
        if (!cullFull_) loadMark("GPU culling: no room for all the boulders' patches"), cullFull_ = true;
        break;
      }
      const UINT args = UINT(c.draws.size()) * kDrawArgs;
      const UINT r[4] = {(d.first + i) * kVertexBytes, c.patchTop, args, want.flat ? 1u : 0u};
      std::memcpy(work + c.workTop, r, sizeof r);
      std::memcpy(work + c.workTop + 16, &want.scale, 4);
      records.push_back(c.workTop), records.push_back(n);
      slices += (n + kSlice - 1) / kSlice;
      c.workTop += kRecordBytes;
      c.draws.push_back({0, 1, c.patchTop / 2, 0, d.first + i});
      c.patchTop += n * kPatchIndexBytes;
      g.draws++;
    }
    if (g.draws == 0) continue;
    const UINT from = c.workTop;
    for (size_t i = 0; i < records.size(); i += 2)
      for (UINT k = 0; k < records[i + 1]; k += kSlice) {
        const UINT s[4] = {records[i], k, std::min(kSlice, records[i + 1] - k), 0};
        std::memcpy(work + c.workTop, s, sizeof s);
        c.workTop += kSliceBytes;
      }
    const D3D12_GPU_VIRTUAL_ADDRESS mesh = d.views[0].BufferLocation;
    c.runs.push_back({CullSet::Run::Patches, view, mesh, {from, d.patchesAt, UINT(d.index.BufferLocation - mesh), 0, 0}, (c.workTop - from) / kSliceBytes,
                      d.views[1].BufferLocation});
    g.index = {c.patchIndices->GetGPUVirtualAddress(), kCullPatchBytes, DXGI_FORMAT_R16_UINT};
    out.push_back(g);
  }
  draws.swap(out);
  return 0;
}

long Renderer::cullInstances(CullSet& c, int slot, D3D12_GPU_VIRTUAL_ADDRESS view, std::vector<DetailDraw>& draws) {
  if (!(gGeoCull & kCullInstances) || draws.empty()) return 0;
  // One draw for each model at each level (and the same cross-fade), its
  // instances from however many squares.
  struct Whole {
    DetailDraw d;
    UINT count = 0, at = 0;  // its instances; its place in `work`
  };
  std::vector<Whole> wholes;
  std::vector<UINT> of(draws.size());
  auto same = [](const DetailDraw& a, const DetailDraw& b) {
    return a.views[0].BufferLocation == b.views[0].BufferLocation && a.pre == b.pre && std::memcmp(a.lod, b.lod, sizeof a.lod) == 0;
  };
  std::unordered_multimap<UINT64, UINT> byModel;
  UINT all = 0, slices = 0;
  for (size_t i = 0; i < draws.size(); i++) {
    const DetailDraw& d = draws[i];
    UINT w = ~0u;
    const auto [from, to] = byModel.equal_range(d.views[0].BufferLocation);
    for (auto it = from; it != to; ++it)
      if (same(wholes[it->second].d, d)) w = it->second;
    if (w == ~0u) {
      w = UINT(wholes.size());
      wholes.push_back({d});
      byModel.emplace(d.views[0].BufferLocation, w);
    }
    of[i] = w;
    wholes[w].count += d.count;
    all += d.count, slices += (d.count + kSlice - 1) / kSlice;
  }
  constexpr UINT kSliceBytes = 16, kWholeBytes = 48;
  if (c.listTop + all > kCullInstances0 || c.draws.size() + wholes.size() > kCullMostDraws ||
      c.workTop + 16 + slices * kSliceBytes + UINT(wholes.size()) * kWholeBytes > kCullWorkBytes - 2048) {  // (room for the next maps' views)
    if (!cullFull_) loadMark("GPU culling: no room for " + std::to_string(all) + " instances, drawn as before"), cullFull_ = true;
    return 0;
  }
  long tris = 0;
  uint8_t* work = c.mapped[slot];
  c.workTop = (c.workTop + 15u) & ~15u;
  const D3D12_VERTEX_BUFFER_VIEW lists{c.lists->GetGPUVirtualAddress(), kCullInstances0 * kVertexBytes, kVertexBytes};
  for (Whole& w : wholes) {
    w.at = c.workTop, c.workTop += kWholeBytes;
    w.d.args = UINT(c.draws.size()) * kDrawArgs;
    c.draws.push_back({w.d.indices, 0, 0, 0, c.listTop});
    const UINT where[4] = {c.listTop, w.d.args, 0, 0};
    std::memcpy(work + w.at, &w.d.ball, 16);
    std::memcpy(work + w.at + 16, where, 16);
    std::memcpy(work + w.at + 32, w.d.lod, 16);
    c.listTop += w.count;
    tris += long(w.d.indices / 3) * long(w.count);
    w.d.views[1] = lists;
  }
  // The runs of instances, a dispatch for each buffer they are in.
  std::vector<UINT64> buffers;
  for (const DetailDraw& d : draws)
    if (std::find(buffers.begin(), buffers.end(), d.views[1].BufferLocation) == buffers.end()) buffers.push_back(d.views[1].BufferLocation);
  for (const UINT64 b : buffers) {
    const UINT from = c.workTop;
    for (size_t i = 0; i < draws.size(); i++) {
      const DetailDraw& d = draws[i];
      if (d.views[1].BufferLocation != b) continue;
      for (UINT k = 0; k < d.count; k += kSlice) {
        const UINT s[4] = {d.first + k, std::min(kSlice, d.count - k), wholes[of[i]].at, 0};
        std::memcpy(work + c.workTop, s, sizeof s);
        c.workTop += kSliceBytes;
      }
    }
    c.runs.push_back({CullSet::Run::Instances, view, b, {from, 0, 0, 0, 0}, (c.workTop - from) / kSliceBytes});
  }
  draws.clear();
  for (const Whole& w : wholes) draws.push_back(w.d);
  c.asked += tris;
  return tris;
}

void Renderer::cullRun(CullSet& c, int slot) {
  if (c.draws.empty()) return;
  const UINT bytes = UINT(c.draws.size()) * kDrawArgs;
  std::memcpy(c.mapped[slot], c.draws.data(), bytes);
  // (Buffers are back in the common state at the start of every list.)
  const auto common = D3D12_RESOURCE_STATE_COMMON, uav = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
  transition(c.args.Get(), common, D3D12_RESOURCE_STATE_COPY_DEST);
  list_->CopyBufferRegion(c.args.Get(), 0, c.work[slot].Get(), 0, bytes);
  transition(c.args.Get(), D3D12_RESOURCE_STATE_COPY_DEST, uav);
  transition(c.lists.Get(), common, uav);
  transition(c.indices.Get(), common, uav);
  if (c.patchTop > 0) transition(c.patchIndices.Get(), common, uav);
  list_->SetComputeRootSignature(cullSig_.Get());
  list_->SetComputeRootShaderResourceView(3, c.work[slot]->GetGPUVirtualAddress());
  list_->SetComputeRootUnorderedAccessView(5, c.args->GetGPUVirtualAddress());
  list_->SetComputeRootDescriptorTable(6, srv(kSrvPyramid));
  // (The runs may overlap: they only add to the counts, and each writes only
  // the places it was given. One pipeline after the other, not turn about.)
  using Run = CullSet::Run;
  for (const Run::Kind kind : {Run::Instances, Run::Clusters, Run::Meshes, Run::Patches}) {
    bool set = false;
    for (const CullSet::Run& r : c.runs) {
      if (r.kind != kind || r.groups == 0) continue;
      if (!set) {
        list_->SetPipelineState(kind == Run::Patches ? cullPatchesPso_.Get() : kind == Run::Meshes ? cullMeshesPso_.Get() : kind == Run::Clusters ? cullClustersPso_.Get() : cullInstancesPso_.Get());
        list_->SetComputeRootUnorderedAccessView(4, (kind == Run::Patches ? c.patchIndices : kind == Run::Clusters || kind == Run::Meshes ? c.indices : c.lists)->GetGPUVirtualAddress());
        set = true;
      }
      list_->SetComputeRootConstantBufferView(0, r.view);
      list_->SetComputeRoot32BitConstants(1, 5, r.k, 0);
      list_->SetComputeRootShaderResourceView(2, r.from);
      if (r.instances) list_->SetComputeRootShaderResourceView(7, r.instances);
      list_->Dispatch(r.groups, 1, 1);
    }
  }
  transition(c.lists.Get(), uav, D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER);
  transition(c.indices.Get(), uav, D3D12_RESOURCE_STATE_INDEX_BUFFER);
  if (c.patchTop > 0) transition(c.patchIndices.Get(), uav, D3D12_RESOURCE_STATE_INDEX_BUFFER);
  transition(c.args.Get(), uav, D3D12_RESOURCE_STATES(D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT | D3D12_RESOURCE_STATE_COPY_SOURCE));
  list_->CopyBufferRegion(c.back.Get(), UINT64(kCullMostDraws) * kDrawArgs * UINT64(slot), c.args.Get(), 0, bytes);
  c.pending[slot] = UINT(c.draws.size());
}

void Renderer::drawCounted(const CullSet& c, UINT args, UINT draws) {
  list_->ExecuteIndirect(countedDraw_.Get(), draws, c.args.Get(), args, nullptr, 0);
}

std::string Renderer::cullLine() {
  if (!culling()) return gGeoCull ? "GPU culling: not to be had" : "GPU culling: off";
  waitIdle();
  for (int i = 0; i < kFrames; i++) readCull((slot_ + i) % kFrames);  // (the oldest first)
  static const char* const kSets[] = {"shadow maps", "scene", "lit pass, once what is hidden is known"};
  std::string o = "GPU culling, triangles drawn of those asked for:";
  for (int i = 0; i < 3; i++) o += std::string(i ? "; " : " ") + kSets[i] + " " + std::to_string(cullSets_[i].tris) + " of " + std::to_string(cullSets_[i].asked) + ", and " + std::to_string(cullSets_[i].whole) + " in meshes drawn whole";
  return o;
}

// What that slot's last frame drew, as the GPU counted it.
void Renderer::readCull(int slot) {
  for (CullSet& c : cullSets_) {
    const UINT n = c.pending[slot];
    if (n == 0) continue;
    c.pending[slot] = 0;
    const size_t from = size_t(kCullMostDraws) * kDrawArgs * size_t(slot);
    D3D12_RANGE range{from, from + size_t(n) * kDrawArgs}, none{0, 0};
    void* at = nullptr;
    if (FAILED(c.back->Map(0, &range, &at))) continue;
    const auto* a = reinterpret_cast<const D3D12_DRAW_INDEXED_ARGUMENTS*>(static_cast<const uint8_t*>(at) + from);
    c.tris = 0;
    for (UINT i = 0; i < n; i++) c.tris += long(a[i].IndexCountPerInstance / 3) * long(a[i].InstanceCount);
    c.back->Unmap(0, &none);
  }
}

bool Renderer::makeTargets(std::string* err) {
  w_ = std::max(2, int(float(outW_) * scale_ + 0.5f));
  h_ = std::max(2, int(float(outH_) * scale_ + 0.5f));
  // Antialiasing the card can do at this size, or none.
  samples_ = 0;
  if (samplesWanted_ > 1 && !taa_) {  // (temporal antialiasing does instead)
    D3D12_FEATURE_DATA_MULTISAMPLE_QUALITY_LEVELS q{};
    q.Format = kHdr;
    q.SampleCount = UINT(samplesWanted_);
    if (SUCCEEDED(device_->CheckFeatureSupport(D3D12_FEATURE_MULTISAMPLE_QUALITY_LEVELS, &q, sizeof q)) &&
        q.NumQualityLevels > 0 && worldPipeline(samplesWanted_, nullptr))
      samples_ = samplesWanted_;
  }
  const auto rt = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
  const auto uav = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
  const auto psr = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
  // The output and the exposure texels don't change with the 3D picture's
  // scale: made again only for a new output size.
  const bool newOutput = !output_[0] || outMadeW_ != outW_ || outMadeH_ != outH_;
  ScaledTargets* have = nullptr;
  if (!newOutput)
    for (ScaledTargets& st : scaled_)
      if (st.w == w_ && st.h == h_ && st.samples == samples_) have = &st;
  // A step to targets already made needs no wait: they stay alive, and their
  // views go in the next set of slots, which no frame still in flight reads
  // (draining the GPU here cost two vblanks at every dynamic resolution step,
  // the 47 ms frames 2 s apart in the 0.1.274 tour report). New targets, or a
  // new output, still wait for the GPU first. (The compute passes' views
  // are written per frame, so need no set.)
  int set = srvSet_;
  if (have) {
    set = (srvSet_ + 1) % kSrvSets;
    if (srvSetFence_[set]) waitOn(presentFence_.Get(), srvSetFence_[set]);
  } else {
    waitIdle();
  }
  if (newOutput) {
    scaled_.clear();  // (every size below follows the output's)
    post_.clear();
    // The output: the composite writes it (compute), the present queue
    // copies it to the swap chain. The 2D's overlay: drawn on the main queue,
    // read by the composite.
    for (int i = 0; i < kFrames; i++) {
      if (!(output_[i] = texture(outW_, outH_, kColour, uav, D3D12_RESOURCE_STATE_COPY_SOURCE, 1, nullptr, err, "output")))
        return false;
      if (!(overlay_[i] = texture(outW_, outH_, kColour, rt, kRest, 1, nullptr, err, "2D overlay"))) return false;
      device_->CreateRenderTargetView(overlay_[i].Get(), nullptr, rtv(kRtvOverlay + i));
    }
    outMadeW_ = outW_, outMadeH_ = outH_;
    // The volumetric clouds' pictures, at half the output's size (not the
    // dynamic resolution's: the sky samples them across its whole view),
    // and the quarter marched each frame. The sky reads them as its t1, t2.
    const int cw = (outW_ + 1) / 2, ch = (outH_ + 1) / 2;
    if (!(cloudFresh_ = texture((cw + 1) / 2, (ch + 1) / 2, kHdr, uav, kRest, 1, nullptr, err, "clouds' march")))
      return false;
    for (int i = 0; i < 2; i++) {
      if (!(cloudPic_[i] = texture(cw, ch, kHdr, uav, kAllRead, 1, nullptr, err, "clouds' picture"))) return false;
      srvAll(kSrvSpare + i, cloudPic_[i].Get(), nullptr);
    }
    cloudValid_ = false;
  }
  // The targets at the 3D picture's size: kept once made, by size and
  // samples, so the dynamic resolution's steps back and forth reuse them
  // (making them anew took 100-190 ms on the Xbox: a hitch every 2 s in a
  // heavy stretch, Scenery tour 2026-12-05). Between passes each rests in
  // kRest: the state both queues can use (the compute queue can't take
  // a texture to or from a render target or a pixel shader's).
  if (have) {
    scene_ = have->scene, depth_ = have->depth;
    msaa_ = have->msaa, auxMsaa_ = have->auxMsaa, velMsaa_ = have->velMsaa, vel_ = have->vel;
    shafts_ = have->shafts;
    aux_ = have->aux, sceneBelow_ = have->sceneBelow, auxBelow_ = have->auxBelow, ao_ = have->ao, aoBlur_ = have->aoBlur;
    gi_ = have->gi, giDist_ = have->giDist, giBlur_ = have->giBlur;
    contact_ = have->contact;
  } else {
    D3D12_CLEAR_VALUE dc{};
    dc.Format = DXGI_FORMAT_D32_FLOAT;
    dc.DepthStencil.Depth = 1;
    if (!(scene_ = texture(w_, h_, kHdr, rt, kRest, 1, nullptr, err, "scene target"))) return false;
    // (Typeless, so the contact shadows can read it: R32_FLOAT, compute()'s.)
    if (!(depth_ = texture(w_, h_, DXGI_FORMAT_R32_TYPELESS, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
                           D3D12_RESOURCE_STATE_DEPTH_WRITE, std::max(samples_, 1), &dc, err, "depth buffer")))
      return false;
    msaa_.Reset();
    auxMsaa_.Reset();
    velMsaa_.Reset();
    if (samples_ > 1 &&
        !(msaa_ = texture(w_, h_, kHdr, rt, D3D12_RESOURCE_STATE_RENDER_TARGET, samples_, nullptr, err, "MSAA target")))
      return false;
    if (samples_ > 1 && !(auxMsaa_ = texture(w_, h_, kHdr, rt, D3D12_RESOURCE_STATE_RENDER_TARGET, samples_, nullptr,
                                             err, "MSAA target")))
      return false;
    if (samples_ > 1 && !(velMsaa_ = texture(w_, h_, kVel, rt, D3D12_RESOURCE_STATE_RENDER_TARGET, samples_, nullptr,
                                             err, "MSAA target")))
      return false;
    if (!(vel_ = texture(w_, h_, kVel, rt, kRest, 1, nullptr, err, "motion target"))) return false;
    const int aoW = std::max(1, w_ / 2), aoH = std::max(1, h_ / 2);
    if (!(aux_ = texture(w_, h_, kHdr, rt, kRest, 1, nullptr, err, "aux target"))) return false;
    if (!(sceneBelow_ = texture(w_, h_, kHdr, D3D12_RESOURCE_FLAG_NONE, psr, 1, nullptr, err, "water's copy"))) return false;
    if (!(auxBelow_ = texture(w_, h_, kHdr, D3D12_RESOURCE_FLAG_NONE, psr, 1, nullptr, err, "water's copy"))) return false;
    if (!(ao_ = texture(aoW, aoH, kAo, uav, kRest, 1, nullptr, err, "occlusion target"))) return false;
    if (!(aoBlur_ = texture(aoW, aoH, kAo, uav, kRest, 1, nullptr, err, "occlusion target"))) return false;
    const int giW = std::max(1, w_ / 4), giH = std::max(1, h_ / 4);
    if (!(gi_ = texture(giW, giH, kGi, uav, kRest, 1, nullptr, err, "bounced light target"))) return false;
    if (!(giBlur_ = texture(giW, giH, kGi, uav, kRest, 1, nullptr, err, "bounced light target"))) return false;
    if (!(giDist_ = texture(giW, giH, kGiDist, uav, kRest, 1, nullptr, err, "bounced light target"))) return false;
    if (!(shafts_ = texture(aoW, aoH, kHdr, rt, kRest, 1, nullptr, err, "light shafts target"))) return false;
    if (!(contact_ = texture(w_, h_, DXGI_FORMAT_R8_UNORM, uav, kAllRead, 1, nullptr, err, "contact shadows target")))
      return false;
    ScaledTargets st;
    st.w = w_, st.h = h_, st.samples = samples_;
    st.scene = scene_, st.depth = depth_;
    st.msaa = msaa_, st.auxMsaa = auxMsaa_, st.velMsaa = velMsaa_, st.vel = vel_;
    st.shafts = shafts_;
    st.aux = aux_, st.sceneBelow = sceneBelow_, st.auxBelow = auxBelow_, st.ao = ao_, st.aoBlur = aoBlur_;
    st.gi = gi_, st.giDist = giDist_, st.giBlur = giBlur_, st.contact = contact_;
    scaled_.push_back(st);
  }
  // And those from the resolve on, at the size it leaves the picture in:
  // the output's with temporal upscaling, so one set does for every 3D
  // size and a step from one to another keeps the history; else the 3D
  // picture's. Kept by size too.
  const int pw = upscaling() ? outW_ : w_, ph = upscaling() ? outH_ : h_;
  PostTargets* had = nullptr;
  for (PostTargets& pt : post_)
    if (pt.w == pw && pt.h == ph) had = &pt;
  if (!had) {
    PostTargets pt;
    pt.w = pw, pt.h = ph;
    for (int i = 0; i < 2; i++)
      if (!(pt.history[i] = texture(pw, ph, kHdr, uav, kRest, 1, nullptr, err, "history"))) return false;
    if (!(pt.blurred = texture(pw, ph, kHdr, uav, kRest, 1, nullptr, err, "motion blur target"))) return false;
    if (!(pt.halfA = texture(pw / 2, ph / 2, kHdr, uav, kRest, 1, nullptr, err, "blur target"))) return false;
    if (!(pt.halfB = texture(pw / 2, ph / 2, kHdr, uav, kRest, 1, nullptr, err, "blur target"))) return false;
    for (int i = 0; i < kBloomLevels; i++) {
      const int bw = std::max(1, pw >> (i + 1)), bh = std::max(1, ph >> (i + 1));
      if (!(pt.bloom[i] = texture(bw, bh, kBloom, uav, kRest, 1, nullptr, err, "bloom target"))) return false;
      if (i < kBloomLevels - 1 && !(pt.bloomUp[i] = texture(bw, bh, kBloom, uav, kRest, 1, nullptr, err, "bloom target")))
        return false;
    }
    post_.push_back(pt);
    had = &post_.back();
  }
  // (Another set's history is of another size, or long out of date.)
  if (history_[0].Get() != had->history[0].Get()) taaFresh_ = true;
  history_[0] = had->history[0], history_[1] = had->history[1], blurred_ = had->blurred;
  halfA_ = had->halfA, halfB_ = had->halfB;
  for (int i = 0; i < kBloomLevels; i++) bloom_[i] = had->bloom[i];
  for (int i = 0; i < kBloomLevels - 1; i++) bloomUp_[i] = had->bloomUp[i];
  postW_ = pw, postH_ = ph;

  device_->CreateRenderTargetView(scene_.Get(), nullptr, rtv(kRtvScene));
  if (msaa_) device_->CreateRenderTargetView(msaa_.Get(), nullptr, rtv(kRtvMsaa));
  if (auxMsaa_) device_->CreateRenderTargetView(auxMsaa_.Get(), nullptr, rtv(kRtvAuxMsaa));
  device_->CreateRenderTargetView(aux_.Get(), nullptr, rtv(kRtvAux));
  if (velMsaa_) device_->CreateRenderTargetView(velMsaa_.Get(), nullptr, rtv(kRtvVelMsaa));
  device_->CreateRenderTargetView(vel_.Get(), nullptr, rtv(kRtvVel));
  {
    D3D12_DEPTH_STENCIL_VIEW_DESC dv{};
    dv.Format = DXGI_FORMAT_D32_FLOAT;
    dv.ViewDimension = samples_ > 1 ? D3D12_DSV_DIMENSION_TEXTURE2DMS : D3D12_DSV_DIMENSION_TEXTURE2D;
    device_->CreateDepthStencilView(depth_.Get(), &dv, dsv(kDsvDepth));
  }
  auto view = [&](ID3D12Resource* r, int slot) {
    device_->CreateShaderResourceView(r, nullptr, srvCpu(slot, set));
  };
  view(sceneBelow_.Get(), kSrvWater);
  view(auxBelow_.Get(), kSrvWater + 1);
  view(aux_.Get(), kSrvShafts);
  view(aux_.Get(), kSrvShafts + 1);
  view(contact_.Get(), kSrvContact);
  device_->CreateRenderTargetView(shafts_.Get(), nullptr, rtv(kRtvShafts));

  // The exposure's two texels.
  for (int i = 0; i < 2; i++)
    if (newOutput && !(exposure_[i] = texture(1, 1, kExposure, uav, kRest, 1, nullptr, err, "exposure"))) return false;
  srvSet_ = set;  // (frames from here on read the new views)
  // (A change of scale keeps the eye's adaptation: only a new exposure starts afresh.)
  if (newOutput) exposureFresh_ = true;
  if (!newOutput && readback_) return true;

  // Room to read the output back for a shot.
  D3D12_RESOURCE_DESC od = output_[0]->GetDesc();
  UINT64 total = 0;
  device_->GetCopyableFootprints(&od, 0, 1, 0, nullptr, nullptr, nullptr, &total);
  D3D12_HEAP_PROPERTIES rb{};
  rb.Type = D3D12_HEAP_TYPE_READBACK;
  D3D12_RESOURCE_DESC bd{};
  bd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
  bd.Width = total;
  bd.Height = bd.DepthOrArraySize = bd.MipLevels = 1;
  bd.SampleDesc.Count = 1;
  bd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
  readback_.Reset();
  TRY(device_->CreateCommittedResource(&rb, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                       IID_PPV_ARGS(&readback_)),
      "readback buffer");
  return true;
}

static DXGI_SWAP_CHAIN_DESC1 swapDesc(int w, int h) {
  DXGI_SWAP_CHAIN_DESC1 d{};
  d.Width = UINT(w);
  d.Height = UINT(h);
  d.Format = kColour;
  d.SampleDesc.Count = 1;
  d.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
  d.BufferCount = 3;  // (as many as frames in flight)
  d.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
  d.Scaling = DXGI_SCALING_STRETCH;
  return d;
}

bool Renderer::attachHwnd(HWND hwnd, int w, int h, std::string* err) {
  DXGI_SWAP_CHAIN_DESC1 d = swapDesc(w, h);
  Com<IDXGISwapChain1> sc;
  TRY(factory_->CreateSwapChainForHwnd(presentQueue_.Get(), hwnd, &d, nullptr, nullptr, &sc), "CreateSwapChainForHwnd");
  TRY(sc.As(&swap_), "IDXGISwapChain3");
  outW_ = outH_ = 0;
  return resize(w, h, err);
}

bool Renderer::attachCoreWindow(IUnknown* window, int w, int h, std::string* err) {
  DXGI_SWAP_CHAIN_DESC1 d = swapDesc(w, h);
  Com<IDXGISwapChain1> sc;
  TRY(factory_->CreateSwapChainForCoreWindow(presentQueue_.Get(), window, &d, nullptr, &sc), "CreateSwapChainForCoreWindow");
  TRY(sc.As(&swap_), "IDXGISwapChain3");
  outW_ = outH_ = 0;
  return resize(w, h, err);
}

bool Renderer::resize(int w, int h, std::string* err) {
  if (w <= 0 || h <= 0) return true;
  if (w == outW_ && h == outH_ && output_[0]) return true;
  waitIdle();
  if (swap_) {
    DXGI_SWAP_CHAIN_DESC1 d;
    swap_->GetDesc1(&d);
    if (int(d.Width) != w || int(d.Height) != h)
      TRY(swap_->ResizeBuffers(0, UINT(w), UINT(h), DXGI_FORMAT_UNKNOWN, 0), "ResizeBuffers");
  }
  outW_ = w;
  outH_ = h;
  return makeTargets(err);
}

bool Renderer::setQuality(int shadowMap, float scale, int msaa, std::string* err) {
  if (shadowMap != shadowSize_ && !makeShadow(shadowMap, err)) return false;
  if (scale != scale_ || msaa != samplesWanted_) {
    scale_ = scale;
    samplesWanted_ = msaa;
    if (outW_ > 0) return makeTargets(err);
  }
  return true;
}

// --- meshes -------------------------------------------------------------------

namespace {
// Vertex i of m as the GPU reads it (kVertexBytes at p).
void packVertex(const Mesh& m, UINT i, uint8_t* p) {
  static const float up3[3] = {0, 1, 0};
  static const uint8_t white[4] = {255, 255, 255, 255};
  std::memcpy(p, m.vertices + 3 * i, 12);
  std::memcpy(p + 12, m.colors ? m.colors + 4 * i : white, 4);
  std::memcpy(p + 16, m.normals ? m.normals + 3 * i : up3, 12);
  const uint16_t bl = m.blends ? m.blends[i] : uint16_t(0);
  const uint8_t mat4[4] = {m.materials ? m.materials[i] : uint8_t(0), uint8_t(bl & 0xff), uint8_t(bl >> 8), 0};
  std::memcpy(p + 28, mat4, 4);
  const uint16_t uv[2] = {m.texcoords ? toHalf(m.texcoords[2 * i]) : uint16_t(0),
                          m.texcoords ? toHalf(m.texcoords[2 * i + 1]) : uint16_t(0)};
  std::memcpy(p + 32, uv, 4);
}
}  // namespace

bool Renderer::makeArena(std::string* err) {
  D3D12_HEAP_PROPERTIES up{};
  up.Type = D3D12_HEAP_TYPE_UPLOAD;
  D3D12_RESOURCE_DESC bd{};
  bd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
  bd.Width = kArenaSize;
  bd.Height = bd.DepthOrArraySize = bd.MipLevels = 1;
  bd.SampleDesc.Count = 1;
  bd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
  TRY(device_->CreateCommittedResource(&up, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_GENERIC_READ, nullptr,
                                       IID_PPV_ARGS(&arena_)),
      "CreateCommittedResource (mesh arena)");
  D3D12_RANGE none{0, 0};
  TRY(arena_->Map(0, &none, reinterpret_cast<void**>(&arenaMapped_)), "Map (mesh arena)");
  arenaTop_ = 0;
  return true;
}

unsigned Renderer::reserveMesh(int capacity) {
  Renderer* r = gRenderer;
  if (!r || capacity <= 0 || capacity > 0xFFFF) return 0;
  const UINT room = UINT(capacity);
  const UINT vbBytes = room * kVertexBytes, ibBytes = room * 2;
  const UINT bytes = (vbBytes + ibBytes + kArenaStep - 1) / kArenaStep * kArenaStep;
  GpuMesh g;
  g.room = room;
  {
    std::lock_guard<std::mutex> l(r->meshM_);
    if (r->arenaMapped_) {
      auto& free = r->arenaFree_[bytes];
      if (!free.empty()) {
        g.arenaOff = free.back(), g.arenaBytes = bytes;
        free.pop_back();
      } else if (r->arenaTop_ + bytes <= kArenaSize) {
        g.arenaOff = r->arenaTop_, g.arenaBytes = bytes;
        r->arenaTop_ += bytes;
      }
    }
    if (g.arenaBytes) g.vb = r->arena_, g.mapped = r->arenaMapped_ + g.arenaOff;
  }
  if (!g.arenaBytes) {
    // (The arena full: a buffer of its own, as before it. Not expected.)
    D3D12_HEAP_PROPERTIES up{};
    up.Type = D3D12_HEAP_TYPE_UPLOAD;
    D3D12_RESOURCE_DESC bd{};
    bd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    bd.Width = bytes;
    bd.Height = bd.DepthOrArraySize = bd.MipLevels = 1;
    bd.SampleDesc.Count = 1;
    bd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    if (FAILED(r->device_->CreateCommittedResource(&up, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_GENERIC_READ,
                                                   nullptr, IID_PPV_ARGS(&g.vb))))
      return 0;
    D3D12_RANGE none{0, 0};
    if (FAILED(g.vb->Map(0, &none, reinterpret_cast<void**>(&g.mapped)))) return 0;
  }
  // The indices are 0, 1, 2, ... for every vertex it will ever hold,
  // written now: drawing the first n of them draws the first n vertices.
  uint16_t* ix = reinterpret_cast<uint16_t*>(g.mapped + vbBytes);
  for (UINT i = 0; i < room; i++) ix[i] = uint16_t(i);
  g.view.BufferLocation = g.vb->GetGPUVirtualAddress() + g.arenaOff;
  g.view.SizeInBytes = vbBytes;
  g.view.StrideInBytes = kVertexBytes;
  g.index.BufferLocation = g.view.BufferLocation + vbBytes;
  g.index.SizeInBytes = ibBytes;
  g.index.Format = DXGI_FORMAT_R16_UINT;
  g.count = g.verts = 0;
  g.bytes = bytes;
  std::lock_guard<std::mutex> l(r->meshM_);
  unsigned id = r->nextMesh_++;
  r->meshes_[id] = std::move(g);
  r->meshBytes_ += long(bytes);
  return id;
}

void Renderer::appendMesh(unsigned handle, const Mesh& part, int at) {
  Renderer* r = gRenderer;
  if (!r || part.vertexCount <= 0 || !part.vertices || at < 0) return;
  using clk = std::chrono::steady_clock;
  const auto t0 = clk::now();
  uint8_t* to = nullptr;
  {
    std::lock_guard<std::mutex> l(r->meshM_);
    auto it = r->meshes_.find(handle);
    if (it == r->meshes_.end() || !it->second.room) return;
    if (UINT(at) + UINT(part.vertexCount) > it->second.room) return;
    to = it->second.mapped + size_t(at) * kVertexBytes;
  }
  // After the vertices already there, which frames in flight may be
  // drawing: those bytes are never written again.
  for (UINT i = 0; i < UINT(part.vertexCount); i++) {
    alignas(4) uint8_t v[kVertexBytes];
    packVertex(part, i, v);
    std::memcpy(to + size_t(i) * kVertexBytes, v, kVertexBytes);
  }
  {
    std::lock_guard<std::mutex> l(r->meshM_);
    auto it = r->meshes_.find(handle);
    if (it != r->meshes_.end()) {
      it->second.count = it->second.verts = UINT(at + part.vertexCount);
      r->notePlants(part, it->second.atlases);
    }
  }
  noteUploadParts(std::chrono::duration<float, std::milli>(clk::now() - t0).count(), 0);
}

unsigned Renderer::uploadMesh(const Mesh& m) {
  Renderer* r = gRenderer;
  if (!r || m.vertexCount <= 0 || !m.vertices) return 0;
  const UINT n = UINT(m.vertexCount);
  using clk = std::chrono::steady_clock;
  const auto t0 = clk::now();
  // The vertices as the GPU reads them, each kept once, and every corner's
  // index. Sameness is found through a small table by the vertex's hash,
  // each slot remembering the last vertex that fell in it: quick (meshes
  // go up while the game is drawn), and since a triangle's neighbours
  // come soon after it in a soup, it finds nearly all there are (Autumn
  // woods: 2.20x fewer vertices against 2.18x with every one compared).
  constexpr UINT kWeldSlots = 16384;  // a power of two
  thread_local std::vector<uint8_t> packed;
  thread_local std::vector<uint32_t> corner;
  thread_local std::vector<int32_t> slots;
  packed.resize(size_t(n) * kVertexBytes);
  corner.resize(n);
  const bool weld = r->weldMeshes && m.weld;
  if (weld) slots.assign(kWeldSlots, -1);
  UINT unique = 0;
  for (UINT i = 0; i < n; i++) {
    uint32_t v[kVertexBytes / 4];  // (whole words: hashed as such)
    uint8_t* p = reinterpret_cast<uint8_t*>(v);
    packVertex(m, i, p);
    if (weld) {
      uint64_t h = 0x9E3779B97F4A7C15ull;
      for (uint32_t w : v) h = (h ^ w) * 0xFF51AFD7ED558CCDull, h ^= h >> 29;
      int32_t& slot = slots[size_t(h & (kWeldSlots - 1))];
      if (slot >= 0 && std::memcmp(&packed[size_t(slot) * kVertexBytes], p, kVertexBytes) == 0) {
        corner[i] = uint32_t(slot);
        continue;
      }
      slot = int32_t(unique);
    }
    std::memcpy(&packed[size_t(unique) * kVertexBytes], p, kVertexBytes);
    corner[i] = unique++;
  }
  noteUploadParts(std::chrono::duration<float, std::milli>(clk::now() - t0).count(), 0);
  return r->keepMesh(m, packed.data(), unique, 1, corner.data(), n);
}

// Each corner's vertex in every pose together, kept once if no pose tells it
// from another; then the buffer holds pose after pose of those, all in one
// order, and the indices once.
unsigned Renderer::uploadMorph(const Mesh* frames, int count, const uint32_t* given, int givens) {
  Renderer* r = gRenderer;
  if (!r || !frames || count <= 0 || frames[0].vertexCount <= 0) return 0;
  const UINT n = UINT(frames[0].vertexCount), poses = UINT(count);
  using clk = std::chrono::steady_clock;
  const auto t0 = clk::now();
  if (given && givens > 0) {
    // Its own corners, the vertices as they are (core/rl.h UploadMorph).
    thread_local std::vector<uint8_t> all;
    all.resize(size_t(poses) * n * kVertexBytes);
    for (UINT f = 0; f < poses; f++)
      for (UINT i = 0; i < n; i++) packVertex(frames[f], i, &all[(size_t(f) * n + i) * kVertexBytes]);
    noteUploadParts(std::chrono::duration<float, std::milli>(clk::now() - t0).count(), 0);
    return r->keepMesh(frames[0], all.data(), n, poses, given, UINT(givens), nullptr, true);
  }
  const size_t each = size_t(poses) * kVertexBytes;  // one corner, all its poses
  std::vector<uint32_t> v(each / 4);
  std::vector<uint8_t> kept;
  std::vector<uint32_t> corner(n);
  std::unordered_multimap<uint64_t, uint32_t> seen;
  UINT unique = 0;
  for (UINT i = 0; i < n; i++) {
    for (UINT f = 0; f < poses; f++) packVertex(frames[f], i, reinterpret_cast<uint8_t*>(v.data()) + size_t(f) * kVertexBytes);
    uint64_t h = 0x9E3779B97F4A7C15ull;
    for (uint32_t w : v) h = (h ^ w) * 0xFF51AFD7ED558CCDull, h ^= h >> 29;
    bool found = false;
    for (auto [it, end] = seen.equal_range(h); it != end && !found; ++it)
      if (std::memcmp(&kept[size_t(it->second) * each], v.data(), each) == 0) corner[i] = it->second, found = true;
    if (found) continue;
    kept.insert(kept.end(), reinterpret_cast<const uint8_t*>(v.data()), reinterpret_cast<const uint8_t*>(v.data()) + each);
    seen.emplace(h, unique);
    corner[i] = unique++;
  }
  std::vector<uint8_t> packed(kept.size());
  for (UINT i = 0; i < unique; i++)
    for (UINT f = 0; f < poses; f++)
      std::memcpy(&packed[(size_t(f) * unique + i) * kVertexBytes], &kept[size_t(i) * each + size_t(f) * kVertexBytes], kVertexBytes);
  noteUploadParts(std::chrono::duration<float, std::milli>(clk::now() - t0).count(), 0);
  return r->keepMesh(frames[0], packed.data(), unique, poses, corner.data(), n);
}

unsigned Renderer::uploadPatches(const Mesh& m, const PatchModel& model) {
  Renderer* r = gRenderer;
  if (!r || m.vertexCount <= 0 || m.vertexCount > 0xFFFF) return 0;
  const UINT n = UINT(m.vertexCount);
  std::vector<uint8_t> packed(size_t(n) * kVertexBytes);
  for (UINT i = 0; i < n; i++) packVertex(m, i, &packed[size_t(i) * kVertexBytes]);
  const std::vector<uint32_t> corner(model.index.begin(), model.index.end());
  return r->keepMesh(m, packed.data(), n, 1, corner.data(), UINT(corner.size()), &model);
}

// Of m (its materials: the plant atlases it needs), `poses` runs of `unique` packed vertices, and the n corners' indices, into a buffer of their own.
unsigned Renderer::keepMesh(const Mesh& m, const uint8_t* packed, UINT unique, UINT poses, const uint32_t* corner, UINT n, const PatchModel* patches, bool inArena) {
  Renderer* r = this;
  using clk = std::chrono::steady_clock;
  const auto t1 = clk::now();
  // One buffer: the vertices, then the indices (16-bit where they fit).
  const bool wide = unique > 0xFFFF;
  const UINT vbBytes = unique * poses * kVertexBytes;  // (a multiple of four)
  // Its clusters (core/geo_cull.h): a ball each, after the indices, which
  // are filled up to whole clusters (with triangles of no size). Not for the
  // far trees' impostors, whose corners the vertex shader moves out, nor for
  // instance streams and sets of poses.
  std::vector<CullBall> balls;
  const bool model = m.weld && m.materialBytes && poses == 1;
  if (model && !patches && !wide && n > UINT(kClusterCorners) &&
      !(m.materials && std::memchr(m.materials, int(kImpostorMaterial), size_t(m.vertexCount))))
    balls = clusterBalls(packed, kVertexBytes, corner, n);
  const UINT filled = balls.empty() ? n : UINT(balls.size()) * UINT(kClusterCorners);
  const UINT ibBytes = filled * (wide ? 4u : 2u);
  const UINT ballsAt = (vbBytes + ibBytes + 15u) & ~15u;
  // (Of a model in patches, those instead.)
  const UINT bytes = patches ? ballsAt + UINT(patches->patches.size() * sizeof(Patch)) : balls.empty() ? vbBytes + ibBytes : ballsAt + UINT(balls.size() * sizeof(CullBall));
  D3D12_HEAP_PROPERTIES up{};
  up.Type = D3D12_HEAP_TYPE_UPLOAD;
  D3D12_RESOURCE_DESC bd{};
  bd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
  bd.Width = bytes;
  bd.Height = bd.DepthOrArraySize = bd.MipLevels = 1;
  bd.SampleDesc.Count = 1;
  bd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
  GpuMesh g;
  // Made while the game is drawn, over and over (the ruts' lengths): a
  // piece of the arena (as reserveMesh's), which costs nothing to have.
  if (inArena) {
    const UINT want = (bytes + kSpareStep - 1) / kSpareStep * kSpareStep;
    std::lock_guard<std::mutex> l(r->meshM_);
    if (r->arenaMapped_) {
      auto& free = r->arenaFree_[want];
      if (!free.empty()) {
        g.arenaOff = free.back(), g.arenaBytes = want;
        free.pop_back();
      } else if (r->arenaTop_ + want <= kArenaSize) {
        g.arenaOff = r->arenaTop_, g.arenaBytes = want;
        r->arenaTop_ += want;
      }
    }
    if (g.arenaBytes) g.vb = r->arena_, g.mapped = r->arenaMapped_ + g.arenaOff;
  }
  // Small ones in a whole number of 64 KB steps, from the spares if there
  // is one that size (see spares_).
  if (!g.vb && bytes <= kSpareMax) {
    g.spare = (bytes + kSpareStep - 1) / kSpareStep * kSpareStep;
    bd.Width = g.spare;
    std::lock_guard<std::mutex> l(r->meshM_);
    auto& pool = r->spares_[g.spare / kSpareStep - 1];
    // The spares are for the game's own thread, which mustn't wait on a
    // new buffer; the next stage's builder (a lowered thread) can afford
    // to, and took them all while it built (the 422b9d7 tour: "next stage
    // building 100%" wherever the main thread's buffers were slow). Its
    // buffers still go to the spares when they are freed.
    if (!pool.empty() && !thisThreadLowered()) {
      g.vb = std::move(pool.back().r);
      g.mapped = pool.back().mapped;
      pool.pop_back();
    }
  }
  // An upload-heap buffer, which the GPU can read in place at once; if the
  // mesh lasts, moveMeshes copies it into the GPU's own memory.
  if (!g.vb) {
    const HRESULT made = r->device_->CreateCommittedResource(&up, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_GENERIC_READ,
                                                             nullptr, IID_PPV_ARGS(&g.vb));
    if (FAILED(made)) return meshFailed(made, bytes);
  }
  uint8_t* p = g.mapped;
  D3D12_RANGE none{0, 0};
  if (!p) {
    const HRESULT mapped = g.vb->Map(0, &none, reinterpret_cast<void**>(&p));
    if (FAILED(mapped)) return meshFailed(mapped, bytes);
  }
  std::memcpy(p, packed, vbBytes);
  if (wide) {
    std::memcpy(p + vbBytes, corner, ibBytes);
  } else {
    uint16_t* to = reinterpret_cast<uint16_t*>(p + vbBytes);
    for (UINT i = 0; i < n; i++) to[i] = uint16_t(corner[i]);
    for (UINT i = n; i < filled; i++) to[i] = uint16_t(corner[n - 1]);
  }
  static_assert(sizeof(CullBall) == 16, "as cull_clusters_cs reads it");
  if (!balls.empty()) std::memcpy(p + ballsAt, balls.data(), balls.size() * sizeof(CullBall));
  if (patches) std::memcpy(p + ballsAt, patches->patches.data(), patches->patches.size() * sizeof(Patch)), g.patches = patches, g.patchesAt = ballsAt;
  // (Spares stay mapped: an upload buffer may, and the next use skips it.)
  if (g.spare) g.mapped = p;
  else if (!g.arenaBytes) g.vb->Unmap(0, nullptr);
  noteUploadParts(0, std::chrono::duration<float, std::milli>(clk::now() - t1).count());
  g.view.BufferLocation = g.vb->GetGPUVirtualAddress() + g.arenaOff;
  g.view.SizeInBytes = unique * kVertexBytes;  // (a set of poses: the first)
  g.view.StrideInBytes = kVertexBytes;
  g.index.BufferLocation = g.view.BufferLocation + vbBytes;
  g.index.SizeInBytes = ibBytes;
  g.index.Format = wide ? DXGI_FORMAT_R32_UINT : DXGI_FORMAT_R16_UINT;
  g.count = n;
  g.verts = unique;
  g.poses = poses > 1 ? poses : 0;
  if (model) g.ball = ballRound(packed, kVertexBytes, nullptr, unique);
  if (!balls.empty()) g.clusters = {g.view.BufferLocation, vbBytes, ballsAt, UINT(balls.size())};
  g.bytes = bytes;
  const bool lasts = !g.arenaBytes;  // (a piece of the arena: its buffer is shared, and it is soon gone)
  r->notePlants(m, g.atlases);
  // (Most meshes say no materials at all, and some keep other bytes there.)
  if (model && m.materials && m.materialBytes) {
    g.plants = m.vertexCount > 0;
    for (int i = 0; i < m.vertexCount && g.plants; i++) g.plants = m.materials[i] >= kPlantMaterial && m.materials[i] < kImpostorMaterial;
  }
  std::lock_guard<std::mutex> l(r->meshM_);
  unsigned id = r->nextMesh_++;
  r->meshes_[id] = std::move(g);
  r->meshBytes_ += long(bytes);
  if (r->moveMeshesIn && lasts) r->movers_.push_back({id, r->moveFrame_ + kMoveAfter});
  return id;
}

// A piece of a block with room for it, the first that fits.
bool Renderer::takeBlock(UINT bytes, int* block, UINT* off) {
  for (size_t b = 0; b < blocks_.size(); b++) {
    Block& k = blocks_[b];
    if (!k.r || k.size - k.used < bytes) continue;
    for (auto it = k.free.begin(); it != k.free.end(); ++it) {
      if (it->second < bytes) continue;
      *block = int(b), *off = it->first;
      const UINT left = it->second - bytes, at = it->first + bytes;
      k.free.erase(it);
      if (left) k.free[at] = left;
      k.used += bytes;
      return true;
    }
  }
  return false;
}

// Back to its block, joined to the free pieces either side. A block left
// empty is let go (into gone) if another is empty too.
void Renderer::giveBlock(int block, UINT off, UINT bytes, std::vector<Com<ID3D12Resource>>& gone) {
  Block& k = blocks_[size_t(block)];
  k.used -= bytes;
  auto next = k.free.lower_bound(off);
  if (next != k.free.end() && off + bytes == next->first) bytes += next->second, next = k.free.erase(next);
  if (next != k.free.begin()) {
    auto prev = std::prev(next);
    if (prev->first + prev->second == off) {
      prev->second += bytes;
      bytes = 0;
    }
  }
  if (bytes) k.free[off] = bytes;
  if (k.used) return;
  int empty = 0;
  for (const Block& b : blocks_) empty += b.r && !b.used;
  if (empty > 1 || k.size > kBlockSize) gone.push_back(std::move(k.r)), k = Block{};
}

// At the start of a frame, before anything draws: the meshes due to move
// into the GPU's own memory are copied there by this frame's list, which
// then draws them from it; their upload buffers go once it is done.
void Renderer::moveMeshes() {
  if (blockJob_.valid() && blockJob_.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
    Com<ID3D12Resource> made = blockJob_.get();
    std::lock_guard<std::mutex> l(meshM_);
    if (made) {
      Block b;
      b.r = std::move(made), b.size = blockAsked_;
      b.free[0] = b.size;
      auto at = std::find_if(blocks_.begin(), blocks_.end(), [](const Block& k) { return !k.r; });
      if (at == blocks_.end()) blocks_.push_back(std::move(b));
      else *at = std::move(b);
    } else {
      blocksFull_ = true;
    }
  }
  struct Copy {
    ID3D12Resource *to, *from;
    UINT off, bytes;
  };
  std::vector<Copy> copies;
  UINT want = 0;
  {
    std::lock_guard<std::mutex> l(meshM_);
    moveFrame_++;
    if (blocksFull_ || !moveMeshesIn) movers_.clear(), fineMovers_.clear();
    UINT total = 0;
    while (!movers_.empty() && movers_.front().after <= moveFrame_ && total < kMoveBytes && copies.size() < size_t(kMoveCount)) {
      auto it = meshes_.find(movers_.front().mesh);
      if (it == meshes_.end()) {  // (unloaded meanwhile)
        movers_.pop_front();
        continue;
      }
      GpuMesh& g = it->second;
      const UINT bytes = (g.bytes + kBlockAlign - 1) / kBlockAlign * kBlockAlign;
      int block;
      UINT off;
      if (!takeBlock(bytes, &block, &off)) {
        want = std::max(bytes, UINT(kBlockSize));
        break;
      }
      ID3D12Resource* to = blocks_[size_t(block)].r.Get();
      copies.push_back({to, g.vb.Get(), off, g.bytes});
      total += g.bytes;
      dead_.push_back({std::move(g.vb), kPendingFence, g.spare, g.mapped});
      g.vb = to;
      g.spare = 0, g.mapped = nullptr;
      g.block = block, g.blockOff = off, g.blockBytes = bytes;
      const UINT64 indices = g.index.BufferLocation - g.view.BufferLocation;
      g.view.BufferLocation = to->GetGPUVirtualAddress() + off;
      g.index.BufferLocation = g.view.BufferLocation + indices;
      if (g.clusters.count) g.clusters.at = g.view.BufferLocation;
      movers_.pop_front();
    }
    // Meshes' patches, new since the last frame, the same way.
    while (!fineMovers_.empty() && !want && total < kMoveBytes && copies.size() < size_t(kMoveCount)) {
      auto it = meshes_.find(fineMovers_.front());
      if (it == meshes_.end() || !it->second.fine || it->second.fine->block >= 0) {
        fineMovers_.pop_front();
        continue;
      }
      auto f = std::make_shared<FinePatches>(*it->second.fine);
      f->blockBytes = (f->bytes + kBlockAlign - 1) / kBlockAlign * kBlockAlign;
      if (!takeBlock(f->blockBytes, &f->block, &f->blockOff)) {
        want = std::max(f->blockBytes, UINT(kBlockSize));
        break;
      }
      ID3D12Resource* to = blocks_[size_t(f->block)].r.Get();
      copies.push_back({to, f->buffer.Get(), f->blockOff, f->bytes});
      total += f->bytes;
      dead_.push_back({std::move(f->buffer), kPendingFence});
      f->buffer = to;
      f->at = to->GetGPUVirtualAddress() + f->blockOff;
      it->second.fine = std::move(f);
      fineMovers_.pop_front();
    }
  }
  if (want && !blockJob_.valid() && moveFrame_ >= blockAskFrom_) {
    blockAskFrom_ = moveFrame_ + 30;  // (asking the budget isn't free)
    // Room for it in the budget, with some to spare for what loads next;
    // else they wait where they are, still drawn.
    float used = 0, budget = 0;
    if (!videoMemory(&used, &budget) || used + float(want >> 20) + 200 < budget) {
      blockAsked_ = want;
      blockJob_ = std::async(std::launch::async, [this, want] {
        D3D12_HEAP_PROPERTIES hp{};
        hp.Type = D3D12_HEAP_TYPE_DEFAULT;
        D3D12_RESOURCE_DESC bd{};
        bd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        bd.Width = want;
        bd.Height = bd.DepthOrArraySize = bd.MipLevels = 1;
        bd.SampleDesc.Count = 1;
        bd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        Com<ID3D12Resource> r;
        if (FAILED(device_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_COMMON, nullptr, IID_PPV_ARGS(&r))))
          r.Reset();
        return r;
      });
    }
  }
  if (copies.empty()) return;
  // (A buffer is in no state between lists, and takes the copy's by itself.)
  std::vector<D3D12_RESOURCE_BARRIER> read;
  for (const Copy& c : copies) {
    list_->CopyBufferRegion(c.to, c.off, c.from, 0, c.bytes);
    if (std::any_of(read.begin(), read.end(), [&](const D3D12_RESOURCE_BARRIER& b) { return b.Transition.pResource == c.to; })) continue;
    D3D12_RESOURCE_BARRIER b{};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b.Transition.pResource = c.to;
    b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    b.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_DEST;
    b.Transition.StateAfter = D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER | D3D12_RESOURCE_STATE_INDEX_BUFFER |
                              D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_COPY_SOURCE;
    read.push_back(b);
  }
  list_->ResourceBarrier(UINT(read.size()), read.data());
}

std::string Renderer::meshHeapLine() const {
  std::lock_guard<std::mutex> l(meshM_);
  long in = 0, held = 0;
  for (const Block& b : blocks_) in += long(b.used), held += long(b.r ? b.size : 0);
  char s[200];
  std::snprintf(s, sizeof s, "meshes %.0f MB, %.0f MB of them in the GPU's own memory (%.0f MB held), %d waiting%s", double(meshBytes_) / 1048576.0,
                double(in) / 1048576.0, double(held) / 1048576.0, int(movers_.size()), blocksFull_ ? "; no memory for more" : "");
  return s;
}

void Renderer::unloadMesh(unsigned handle) {
  Renderer* r = gRenderer;
  if (!r) return;
  std::lock_guard<std::mutex> l(r->meshM_);
  auto it = r->meshes_.find(handle);
  if (it == r->meshes_.end()) return;
  r->meshBytes_ -= long(it->second.bytes);
  r->dropPlants(it->second.atlases);
  // A frame in flight, or the one being recorded, may still read it.
  // Released after the next frame submitted, which is when that is known.
  r->dead_.push_back({std::move(it->second.vb), kPendingFence, it->second.spare, it->second.mapped,
                      it->second.arenaOff, it->second.arenaBytes, it->second.block, it->second.blockOff, it->second.blockBytes});
  if (it->second.fine) {
    const FinePatches& f = *it->second.fine;
    r->meshBytes_ -= long(f.bytes);
    r->dead_.push_back({f.buffer, kPendingFence, 0, nullptr, 0, 0, f.block, f.blockOff, f.blockBytes});
  }
  r->meshes_.erase(it);
}

void Renderer::askMeshPatches(unsigned mesh, bool land, bool close) {
  std::lock_guard<std::mutex> l(patchM_);
  if (patchStop_) return;
  patchAsks_.push_back({mesh, land, close, nullptr});
  // (Two: a stage's worth in view takes a core a few seconds, and the
  // console's others have the stage ahead to build.)
  while (patchers_.size() < 2) patchers_.emplace_back([this] { patchWork(); });
  patchCv_.notify_one();
}

void Renderer::patchWork() {
  lowerThisThread();
  std::unique_lock<std::mutex> l(patchM_);
  for (;;) {
    patchCv_.wait(l, [&] { return patchStop_ || !patchAsks_.empty(); });
    if (patchStop_) return;
    const PatchAsk a = patchAsks_.front();
    patchAsks_.pop_front();
    patchBusy_++;
    l.unlock();
    makeMeshPatches(a);
    l.lock();
    if (--patchBusy_ == 0 && patchAsks_.empty()) patchDone_.notify_all();
  }
}

void Renderer::waitMeshPatches() {
  std::unique_lock<std::mutex> l(patchM_);
  patchDone_.wait(l, [&] { return patchStop_ || (patchBusy_ == 0 && patchAsks_.empty()); });
}

// After moveMeshes, in the frame's list: meshes wanted in patches that are in
// the GPU's own memory, which the CPU can't read, are copied back, as many at
// a time as the buffer holds.
void Renderer::readMeshes() {
  std::deque<PatchAsk> asks;
  {
    std::lock_guard<std::mutex> l(patchM_);
    if (!back_.empty() || backLeft_ > 0) return;
    asks.swap(patchReads_);
  }
  if (asks.empty()) return;
  std::vector<PatchAsk> copied;
  {
    std::lock_guard<std::mutex> l(meshM_);
    UINT at = 0;
    for (; !asks.empty(); asks.pop_front()) {
      PatchAsk a = asks.front();
      auto it = meshes_.find(a.mesh);
      if (it == meshes_.end()) continue;
      const GpuMesh& g = it->second;
      const UINT bytes = g.verts * kVertexBytes + g.count * 2;
      if (bytes > kBackBytes) continue;  // (it stays whole; none is known to be so big)
      if (at + bytes > kBackBytes) break;
      list_->CopyBufferRegion(meshBack_.Get(), at, g.vb.Get(), g.blockOff, bytes);
      a.from = backMapped_ + at;
      copied.push_back(a);
      at = (at + bytes + 15u) & ~15u;
    }
  }
  std::lock_guard<std::mutex> l(patchM_);
  back_ = std::move(copied);
  patchReads_.insert(patchReads_.begin(), asks.begin(), asks.end());
  if (!back_.empty()) backFence_ = kPendingFence;
}

// What readMeshes copied, once the GPU has: over to the patchers. (wait: for
// the GPU too, if that frame has been handed to it.)
void Renderer::takeMeshReads(bool wait) {
  std::lock_guard<std::mutex> l(patchM_);
  if (back_.empty() || backFence_ == kPendingFence) return;
  if (wait) waitFor(backFence_);
  if (fence_->GetCompletedValue() < backFence_) return;
  backLeft_ = int(back_.size());
  patchAsks_.insert(patchAsks_.begin(), back_.begin(), back_.end());
  back_.clear();
  patchCv_.notify_all();
}

void Renderer::makeMeshPatches(const PatchAsk& a) {
  Com<ID3D12Resource> vb;
  UINT verts = 0, corners = 0;
  bool moved = false;
  {
    std::lock_guard<std::mutex> l(meshM_);
    auto it = meshes_.find(a.mesh);
    if (it != meshes_.end() && it->second.index.Format == DXGI_FORMAT_R16_UINT)
      vb = it->second.vb, verts = it->second.verts, corners = it->second.count, moved = it->second.block >= 0;
  }
  if (moved && !a.from) {
    std::lock_guard<std::mutex> l(patchM_);
    if (meshBack_) patchReads_.push_back(a);
    return;
  }
  // Its vertices and indices: as readMeshes copied them, or read from the
  // upload buffer the GPU draws. (The mesh may be unloaded or moved while
  // they are, and its buffer another mesh's by the end: then what was read is
  // thrown away.)
  const size_t vertexBytes = size_t(verts) * kVertexBytes;
  std::vector<uint8_t> v(vertexBytes);
  std::vector<uint16_t> ix(corners);
  const D3D12_RANGE none{0, 0};
  uint8_t* p = nullptr;
  if (a.from) {
    if (vb) {
      std::memcpy(v.data(), a.from, vertexBytes);
      std::memcpy(ix.data(), a.from + vertexBytes, size_t(corners) * 2);
    }
    std::lock_guard<std::mutex> l(patchM_);
    backLeft_--;  // (all of them had: the buffer is free for more)
    if (!vb) return;
  } else {
    const D3D12_RANGE all{0, vertexBytes + size_t(corners) * 2};
    if (!vb || FAILED(vb->Map(0, &all, reinterpret_cast<void**>(&p)))) return;
    std::memcpy(v.data(), p, vertexBytes);
    std::memcpy(ix.data(), p + vertexBytes, size_t(corners) * 2);
    vb->Unmap(0, &none);
    bool gone = false;
    {
      std::lock_guard<std::mutex> l(meshM_);
      auto it = meshes_.find(a.mesh);
      if (it == meshes_.end()) return;
      gone = it->second.vb != vb;
    }
    if (gone) {
      std::lock_guard<std::mutex> l(patchM_);
      if (meshBack_) patchReads_.push_back(a);
      return;
    }
  }
  for (uint16_t i : ix)
    if (i >= verts) return;
  static_assert(kVertexBytes == kPackedVertex, "as buildMeshPatches reads it");
  auto fine = std::make_shared<FinePatches>();
  fine->made = buildMeshPatches(v.data(), verts, ix.data(), corners, a.land, a.close);
  MeshPatches& m = fine->made;
  if (m.patches.empty()) return;
  const size_t indexBytes = m.index.size() * 2, bytes = indexBytes + m.patches.size() * sizeof(Patch);
  D3D12_HEAP_PROPERTIES up{};
  up.Type = D3D12_HEAP_TYPE_UPLOAD;
  D3D12_RESOURCE_DESC bd{};
  bd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
  bd.Width = bytes;
  bd.Height = bd.DepthOrArraySize = bd.MipLevels = 1;
  bd.SampleDesc.Count = 1;
  bd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
  if (FAILED(device_->CreateCommittedResource(&up, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_GENERIC_READ, nullptr, IID_PPV_ARGS(&fine->buffer)))) return;
  if (FAILED(fine->buffer->Map(0, &none, reinterpret_cast<void**>(&p)))) return;
  std::memcpy(p, m.index.data(), indexBytes);
  std::memcpy(p + indexBytes, m.patches.data(), m.patches.size() * sizeof(Patch));
  fine->buffer->Unmap(0, nullptr);
  fine->at = fine->buffer->GetGPUVirtualAddress();
  fine->patchesAt = UINT(indexBytes), fine->bytes = UINT(bytes);
  m.index = {}, m.patches = {};
  std::lock_guard<std::mutex> l(meshM_);
  auto it = meshes_.find(a.mesh);
  if (it == meshes_.end()) return;
  it->second.fine = std::move(fine);
  if (moveMeshesIn) fineMovers_.push_back(a.mesh);
  meshBytes_ += long(bytes);
}

void Renderer::flushMeshes() {
  if (gRenderer) gRenderer->waitIdle();
}

unsigned Renderer::meshFailed(HRESULT h, UINT bytes) {
  Renderer* r = gRenderer;
  float used = 0, budget = 0;
  r->videoMemory(&used, &budget);
  std::lock_guard<std::mutex> l(r->meshM_);
  if (r->meshFails_++ == 0) r->meshFailWhy_ = h, r->meshFailUsed_ = used, r->meshFailBudget_ = budget;
  r->meshFailBytes_ += long(bytes);
  return 0;
}

std::string Renderer::meshTrouble() const {
  std::lock_guard<std::mutex> l(meshM_);
  if (!meshFails_) return "";
  char b[200];
  std::snprintf(b, sizeof b, "%d meshes (%.0f MB) got no memory on the GPU, so aren't drawn: 0x%08lx, at %.0f of %.0f MB", meshFails_,
                double(meshFailBytes_) / 1048576.0, static_cast<unsigned long>(meshFailWhy_), double(meshFailUsed_), double(meshFailBudget_));
  return b;
}

long Renderer::meshBytes() const {
  std::lock_guard<std::mutex> l(meshM_);
  return meshBytes_;
}

// --- a frame -------------------------------------------------------------------

D3D12_CPU_DESCRIPTOR_HANDLE Renderer::rtv(int i) const {
  D3D12_CPU_DESCRIPTOR_HANDLE h = rtvHeap_->GetCPUDescriptorHandleForHeapStart();
  h.ptr += SIZE_T(i) * rtvStep_;
  return h;
}
D3D12_CPU_DESCRIPTOR_HANDLE Renderer::dsv(int i) const {
  D3D12_CPU_DESCRIPTOR_HANDLE h = dsvHeap_->GetCPUDescriptorHandleForHeapStart();
  h.ptr += SIZE_T(i) * dsvStep_;
  return h;
}
D3D12_GPU_DESCRIPTOR_HANDLE Renderer::srv(int i) const {
  D3D12_GPU_DESCRIPTOR_HANDLE h = srvHeap_->GetGPUDescriptorHandleForHeapStart();
  h.ptr += UINT64(srvSet_ * kSrvCount + i) * srvStep_;
  return h;
}
D3D12_CPU_DESCRIPTOR_HANDLE Renderer::srvCpu(int i, int set) const {
  D3D12_CPU_DESCRIPTOR_HANDLE h = srvHeap_->GetCPUDescriptorHandleForHeapStart();
  h.ptr += SIZE_T(set * kSrvCount + i) * srvStep_;
  return h;
}
void Renderer::srvAll(int i, ID3D12Resource* r, const D3D12_SHADER_RESOURCE_VIEW_DESC* d) {
  for (int set = 0; set < kSrvSets; set++) device_->CreateShaderResourceView(r, d, srvCpu(i, set));
}

void Renderer::barrier(ID3D12GraphicsCommandList* l, ID3D12Resource* r, D3D12_RESOURCE_STATES from,
                       D3D12_RESOURCE_STATES to) {
  D3D12_RESOURCE_BARRIER b{};
  b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
  b.Transition.pResource = r;
  b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
  b.Transition.StateBefore = from;
  b.Transition.StateAfter = to;
  l->ResourceBarrier(1, &b);
}
void Renderer::transition(ID3D12Resource* r, D3D12_RESOURCE_STATES from, D3D12_RESOURCE_STATES to) {
  barrier(list_.Get(), r, from, to);
}

void Renderer::waitOn(ID3D12Fence* f, uint64_t value) {
  if (f->GetCompletedValue() < value) {
    f->SetEventOnCompletion(value, fenceEvent_);
    WaitForSingleObjectEx(fenceEvent_, INFINITE, FALSE);
  }
}
void Renderer::waitFor(uint64_t value) { waitOn(fence_.Get(), value); }

void Renderer::nextMarks() {
  markFrame_++, markAt_ = 0, drewAt_ = 0;
  if (markStage_.exchange(false)) markFrom_ = markFrame_;
}

void Renderer::mark(ID3D12GraphicsCommandList* l, const char* what) {
  if (gpuMarks < 1 || !marksRead_ || markAt_ + 1 >= kMarks) return;
  Com<ID3D12GraphicsCommandList2> l2;
  if (FAILED(l->QueryInterface(IID_PPV_ARGS(&l2)))) return;
  const int queue = l == computeList_.Get() ? 1 : l == presentList_.Get() ? 2 : 0;
  markName_[markFrame_ % kMarkFrames][++markAt_] = what;
  const uint32_t v = markFrame_ * 1000 + markAt_;
  markLast_[queue] = v;
  D3D12_WRITEBUFFERIMMEDIATE_PARAMETER p{marks_->GetGPUVirtualAddress() + UINT64(queue) * 4, v};
  const D3D12_WRITEBUFFERIMMEDIATE_MODE after = D3D12_WRITEBUFFERIMMEDIATE_MODE_MARKER_OUT;
  l2->WriteBufferImmediate(1, &p, &after);
}

std::string Renderer::marksLine() const {
  if (gpuMarks < 1 || !marksRead_) return "no marks";
  std::string s;
  const char* queues[] = {"main", "compute", "present"};
  auto name = [&](uint32_t v) {
    const char* n = v / 1000 + kMarkFrames > markFrame_ && v % 1000 < uint32_t(kMarks) ? markName_[(v / 1000) % kMarkFrames][v % 1000] : nullptr;
    return std::to_string(v / 1000) + "." + std::to_string(v % 1000) + " (" + (n ? n : "-") + ")";
  };
  for (int q = 0; q < 3; q++) {
    const uint32_t v = marksRead_[q];
    s += std::string(q ? "; " : "") + queues[q] + " did " + name(v) + (v == markLast_[q] ? ", all it was given" : ", then not " + name(v + 1) + "; it was given up to " + name(markLast_[q]));
  }
  return s;
}

std::string Renderer::firstFrames() {
  if (gpuMarks < 2 || markFrame_ - markFrom_ > 40) return "";
  return "frame " + std::to_string(markFrame_) + " sent, waited " + std::to_string(int(lastWaitMs_)) + " ms: " + marksLine();
}

std::string Renderer::lost() const {
  if (!device_ || SUCCEEDED(device_->GetDeviceRemovedReason())) return "";
  float used = 0, budget = 0;
  videoMemory(&used, &budget);
  const std::string meshes = meshTrouble();
  return hr("the GPU went", device_->GetDeviceRemovedReason()) + "; GPU memory " + std::to_string(int(used)) + " of " + std::to_string(int(budget)) + " MB; " +
         std::to_string(meshBytes() / 1048576) + " MB of vertices; " + (meshes.empty() ? "every mesh has its memory" : meshes) + "; " + marksLine();
}

void Renderer::compute(ID3D12GraphicsCommandList* l, ID3D12PipelineState* pso, std::initializer_list<ID3D12Resource*> in,
                       std::initializer_list<ID3D12Resource*> out, const float* k, int w, int h, int gx, int gy, int gz) {
  // This pass's table: the next kComputeTable slots of this frame's part
  // of the ring (after the sets). Slots left empty get empty views.
  if (ringAt_ + kComputeTable > kRing) ringAt_ = 0;  // (more passes than the ring holds: not with these)
  const int first = kSrvCount * kSrvSets + slot_ * kRing + ringAt_;
  ringAt_ += kComputeTable;
  D3D12_CPU_DESCRIPTOR_HANDLE cpu = srvHeap_->GetCPUDescriptorHandleForHeapStart();
  cpu.ptr += SIZE_T(first) * srvStep_;
  D3D12_GPU_DESCRIPTOR_HANDLE gpu = srvHeap_->GetGPUDescriptorHandleForHeapStart();
  gpu.ptr += UINT64(first) * srvStep_;
  auto at = [&](int i) {
    D3D12_CPU_DESCRIPTOR_HANDLE h = cpu;
    h.ptr += SIZE_T(i) * srvStep_;
    return h;
  };
  int i = 0;
  for (ID3D12Resource* r : in) {
    // (A depth buffer, R32_TYPELESS, is read as R32_FLOAT: the canopy map's.)
    const D3D12_RESOURCE_DESC rd = r->GetDesc();
    if (rd.Format == DXGI_FORMAT_R32_TYPELESS) {
      D3D12_SHADER_RESOURCE_VIEW_DESC sv{};
      sv.Format = DXGI_FORMAT_R32_FLOAT;
      sv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
      sv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
      sv.Texture2D.MipLevels = 1;
      device_->CreateShaderResourceView(r, &sv, at(i++));
    } else {
      device_->CreateShaderResourceView(r, nullptr, at(i++));
    }
  }
  for (; i < kComputeIn; i++) {
    D3D12_SHADER_RESOURCE_VIEW_DESC sv{};
    sv.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    sv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
    sv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    sv.Texture2D.MipLevels = 1;
    device_->CreateShaderResourceView(nullptr, &sv, at(i));
  }
  for (ID3D12Resource* r : out) device_->CreateUnorderedAccessView(r, nullptr, nullptr, at(i++));
  for (; i < kComputeTable; i++) {
    D3D12_UNORDERED_ACCESS_VIEW_DESC uv{};
    uv.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    uv.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
    device_->CreateUnorderedAccessView(nullptr, nullptr, &uv, at(i));
  }
  D3D12_GPU_DESCRIPTOR_HANDLE outs = gpu;
  outs.ptr += UINT64(kComputeIn) * srvStep_;
  l->SetPipelineState(pso);
  l->SetComputeRootSignature(computeSig_.Get());
  l->SetComputeRoot32BitConstants(0, kPostK, k, 0);
  l->SetComputeRootDescriptorTable(1, gpu);
  l->SetComputeRootDescriptorTable(2, outs);
  if (gx <= 0) gx = (w + 7) / 8, gy = (h + 7) / 8;
  l->Dispatch(UINT(std::max(gx, 1)), UINT(std::max(gy, 1)), UINT(gz));
  mark(l, "a compute pass");
}

void Renderer::releaseDead(bool idle) {
  const uint64_t done = fence_->GetCompletedValue();
  std::vector<Com<ID3D12Resource>> batch;
  {
    std::lock_guard<std::mutex> l(meshM_);
    auto keep = std::stable_partition(dead_.begin(), dead_.end(), [&](const Dead& d) {
      return !(d.after == kPendingFence ? idle : d.after <= done);
    });
    for (auto it = keep; it != dead_.end(); ++it) {
      // A piece of the arena: free for the next of its size (and the
      // arena's own reference dropped, which frees nothing).
      if (it->arenaBytes) {
        arenaFree_[it->arenaBytes].push_back(it->arenaOff);
        it->r.Reset();
        continue;
      }
      if (it->block >= 0) {
        it->r.Reset();
        giveBlock(it->block, it->blockOff, it->blockBytes, batch);
        continue;
      }
      // Kept for the next mesh its size, unless there are enough of those.
      if (it->spare && !idle) {
        auto& pool = spares_[it->spare / kSpareStep - 1];
        if (pool.size() < kSparesEach) {
          pool.push_back({std::move(it->r), it->mapped});
          continue;
        }
      }
      batch.push_back(std::move(it->r));
    }
    dead_.erase(keep, dead_.end());
  }
  // All of them to the releaser, and here and now only when idle
  // (suspending, closing): freeing a buffer is a call into the OS memory
  // manager, which can wait behind other GPU memory work (the next stage's
  // building) just as making one did (PR 237).
  if (!idle && !batch.empty()) releaseLater(std::move(batch));
}

void Renderer::releaseLater(std::vector<Com<ID3D12Resource>>&& batch) {
  {
    std::lock_guard<std::mutex> l(relM_);
    for (auto& r : batch) toRelease_.push_back(std::move(r));
  }
  batch.clear();
  if (!releaser_.joinable())
    releaser_ = std::thread([this] {
      std::unique_lock<std::mutex> l(relM_);
      for (;;) {
        relCv_.wait(l, [this] { return relStop_ || !toRelease_.empty(); });
        if (toRelease_.empty() && relStop_) return;
        std::vector<Com<ID3D12Resource>> now;
        now.swap(toRelease_);
        l.unlock();
        now.clear();  // the releases, off the render thread
        l.lock();
      }
    });
  relCv_.notify_one();
}

// Every frame in flight finished, on every queue.
void Renderer::waitIdle() {
  if (!queue_ || !fence_) return;
  const uint64_t v = ++fenceValue_;
  queue_->Signal(fence_.Get(), v);
  if (computeQueue_) computeQueue_->Signal(computeFence_.Get(), ++computeValue_);
  if (presentQueue_) presentQueue_->Signal(presentFence_.Get(), ++presentValue_);
  waitFor(v);
  if (computeQueue_) waitOn(computeFence_.Get(), computeValue_);
  if (presentQueue_) waitOn(presentFence_.Get(), presentValue_);
  // While a frame is being recorded it may draw what was unloaded meanwhile.
  releaseDead(!recording_);
  for (int i = 0; i < kFrames; i++) readStamps(i);
}

void Renderer::suspend() {
  if (!device_) return;
  waitIdle();
  // IDXGIDevice3::Trim is documented for Direct3D 10 and 11 devices; a
  // D3D12 device may not have it, in which case there is nothing to ask.
  Com<IDXGIDevice3> dxgi;
  if (SUCCEEDED(device_.As(&dxgi))) dxgi->Trim();
}

// A finished frame's timestamps into the running average.
void Renderer::readStamps(int slot) {
  if (!stampsPending_[slot] || !stampsBack_) return;
  stampsPending_[slot] = false;
  uint64_t* t = nullptr;
  D3D12_RANGE range{sizeof(uint64_t) * kStamps * slot, sizeof(uint64_t) * kStamps * (slot + 1)};
  if (FAILED(stampsBack_->Map(0, &range, reinterpret_cast<void**>(&t)))) return;
  const uint64_t* s = t + kStamps * slot;
  auto ms = [&](int a, int b) { return s[b] > s[a] ? float(double(s[b] - s[a]) * 1000.0 / double(stampHz_)) : 0.0f; };
  // Shadow, scene, the resolve (AO+TAA), bloom+blur, composite, 2D; the
  // total: the main queue's span (its wait for the last frame's resolve
  // included) and the present queue's copy, plus, when the compute passes
  // ran on the main queue, theirs.
  float total = ms(0, 4) + ms(9, 10);
  if (!stampsAsync_[slot]) total += ms(5, 8);
  const float now[7] = {ms(0, 1), ms(2, 3), ms(5, 6), ms(6, 7), ms(7, 8), ms(3, 4), total};
  const float waited = ms(1, 2);
  const float ground = ms(11, 12);
  groundMs_ += ground, groundWorst_ = std::max(groundWorst_, ground), groundFrames_++;
  D3D12_RANGE none{0, 0};
  stampsBack_->Unmap(0, &none);
  // An average over about the last 30 frames (exact for the first ones).
  gpu_.frames++;
  const float k = 1.0f / float(std::min(gpu_.frames, 30));
  float* avg[7] = {&gpu_.shadow, &gpu_.scene, &gpu_.ao, &gpu_.blur, &gpu_.composite, &gpu_.ui, &gpu_.total};
  for (int i = 0; i < 7; i++) *avg[i] += (now[i] - *avg[i]) * k, gpu_.last[i] = now[i];
  gpu_.wait += (waited - gpu_.wait) * k;
  if (const int step = skyStepOf_[slot]; step >= 0 && step < 16 && skyPlain_ > 0) {
    float& over = skyStepMs_[step];
    over += (now[6] - skyPlain_ - over) * (over == 0 ? 1.0f : 0.2f);
  } else if (step == -1) {
    skyPlain_ += (now[6] - skyPlain_) * (skyPlain_ == 0 ? 1.0f : 0.15f);
  }
  skyStepOf_[slot] = -2;
  gpuRecent_[gpuAt_] = now[6];
  gpuAt_ = (gpuAt_ + 1) % 300;
  gpu_.worst = *std::max_element(std::begin(gpuRecent_), std::end(gpuRecent_));
}

bool Renderer::videoMemory(float* usedMB, float* budgetMB) const {
  if (!device_ || !factory_) return false;
  Com<IDXGIAdapter3> a;
  if (FAILED(factory_->EnumAdapterByLuid(device_->GetAdapterLuid(), IID_PPV_ARGS(&a)))) return false;
  DXGI_QUERY_VIDEO_MEMORY_INFO info{};
  if (FAILED(a->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &info))) return false;
  if (usedMB) *usedMB = float(double(info.CurrentUsage) / 1048576.0);
  if (budgetMB) *budgetMB = float(double(info.Budget) / 1048576.0);
  return true;
}

std::string Renderer::gpuLine() const {
  if (gpu_.frames == 0) return "GPU time not measured";
  char b[200];
  std::snprintf(b, sizeof b,
                "GPU %.1f ms (worst %.1f): shadow %.1f, scene %.1f, AO+TAA %.1f, bloom+blur %.1f, composite %.1f, 2D %.1f%s",
                gpu_.total, gpu_.worst, gpu_.shadow, gpu_.scene, gpu_.ao, gpu_.blur, gpu_.composite, gpu_.ui,
                asyncCompute ? "; async" : "");
  if (asyncCompute) {
    const size_t n = std::strlen(b);
    std::snprintf(b + n, sizeof b - n, " (wait %.1f)", gpu_.wait);
  }
  return b;
}

std::string Renderer::groundLine() {
  if (!gGroundCache || !ground_[0] || groundFrames_ == 0) return "";
  char b[200];
  std::snprintf(b, sizeof b, "kept ground: %.0fk texels and %.0f draws a frame, %.2f ms (slowest %.2f); ", double(groundTexels_) / double(groundFrames_) / 1000,
                double(groundDraws_) / double(groundFrames_), double(groundMs_) / double(groundFrames_), double(groundWorst_));
  groundFrames_ = groundTexels_ = groundDraws_ = 0, groundMs_ = groundWorst_ = 0;
  return b;
}

std::string Renderer::skyLine() const {
  if (!skyFieldValid_) return "";
  std::string line = "sky field's frames over the others (canopy map, undersides, land, columns, parts of the grid), ms:";
  for (float ms : skyStepMs_) {
    if (ms == 0) break;
    char b[16];
    std::snprintf(b, sizeof b, " %+.1f", double(ms));
    line += b;
  }
  return line + "; ";
}

std::string Renderer::drawLine() const {
  char b[160];
  std::snprintf(b, sizeof b, "%dx%d; shadow %d draws %.2fM tris; scene %d draws %.2fM tris", outW_, outH_, stats_.shadowDraws,
                stats_.shadowTris / 1e6, stats_.sceneDraws, stats_.sceneTris / 1e6);
  return b;
}

void Renderer::fullscreen(ID3D12PipelineState* pso, D3D12_CPU_DESCRIPTOR_HANDLE target, int w, int h, const float* k,
                          int srvTable, int constants) {
  list_->SetPipelineState(pso);
  list_->SetGraphicsRootSignature(postSig_.Get());
  list_->SetGraphicsRoot32BitConstants(0, UINT(constants), k, 0);
  list_->SetGraphicsRootDescriptorTable(1, srv(srvTable));
  D3D12_VIEWPORT vp{0, 0, float(w), float(h), 0, 1};
  D3D12_RECT sc{0, 0, w, h};
  list_->RSSetViewports(1, &vp);
  list_->RSSetScissorRects(1, &sc);
  list_->OMSetRenderTargets(1, &target, FALSE, nullptr);
  list_->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
  list_->DrawInstanced(3, 1, 0, 0);
}

bool Renderer::frame(const FrameView& v, const DrawFn& draw, const float badge[4], const std::string& shotPath,
                     std::string* err) {
  if (!output_[0]) {
    if (err) *err = "no size yet";
    return false;
  }
  if (!finishLoading(err)) return false;
  takeMeshReads(patchesFirst);
  if (patchesFirst) waitMeshPatches();
  const Camera3D& cam = v.cam;
  const Light& light = v.light;
  const Lens& lens = v.lens;
  stats_ = counting_;  // the last frame's draws
  counting_ = {};
  waterDraws_.clear();
  impostorDraws_.clear();
  grassDraws_.clear();
  swardSquares_.clear();
  detailDraws_.clear();

  Vector3 dir = Vector3Normalize(light.sunDir);
  DepthRange depth = lens.depth.fogEnd > 0 ? lens.depth : overviewDepth(Vector3Distance(cam.position, cam.target));
  const Cascades cascades = cascadesFor(cam, float(w_) / float(h_), float(depth.nearPlane), dir, v.shadowCentre,
                                        v.shadowExtent, shadowSize_, gShadowFade ? nearRadius_ : nullptr, gShadowSteady ? shadowAnchor_ : nullptr);
  for (int i = 0; i < 2; i++) nearRadius_[i] = cascades.radius[i];
  const Matrix camGl =
      MatrixMultiply(viewMatrix(cam), projectionMatrix(cam, float(w_) / float(h_), depth.nearPlane, depth.farPlane));
  const Matrix camCull = viewProjOf(cam, float(outW_) / float(outH_));

  FrameCb cb{};
  for (int i = 0; i < kCascades; i++) {
    cb.cascadeVP[i] = MatrixMultiply(cascades.viewProj[i], zToD3d());
    cb.cascadeBias[i] = cascades.biasUnit[i];
    cb.cascadeTexel[i] = cascades.texel[i];
  }
  // The far map: redrawn now, or kept from a frame or two ago (only while
  // the near maps are in use: otherwise it is the only one).
  constexpr int kFarShadowEvery = 3;
  const int farMap = kCascades - 1;
  const float key[4] = {v.shadowCentre.x, v.shadowCentre.y, v.shadowCentre.z, v.shadowExtent};
  // (With the casters whose shadows the camera can't see left out, a kept
  // map does only until the camera has turned or moved past what it was
  // drawn for.)
  const bool unseen = culling() && (gGeoCull & kCullUnseen);
  const bool redrawFar = !farShadowValid_ || (unseen && seenOutgrown(farSeen_, cam)) || cascades.texel[0] <= 0 || shadowFrame_ % kFarShadowEvery == 0 ||
                         std::memcmp(key, farShadowKey_, sizeof key) != 0;
  // The rider, in a map of their own while the near maps are in use.
  RiderCast rider;
  RiderMap riderMap;
  if (cascades.texel[0] > 0) {
    constexpr float kRiderBox = 2.5f;
    draw(Pass::Shadow, cascades.viewProj[0], camCull, rider);
    if (!rider.parts.empty()) {
      const Vector3 c = rider.aim(dir, kRiderBox);
      riderMap = riderMapFor(dir, c, kRiderBox, cascades.texel[0], shadowSize_);
    }
  }
  cb.cascadeVP[kRiderMap] = MatrixMultiply(riderMap.viewProj, zToD3d());
  cb.cascadeBias[kRiderMap] = riderMap.bias;
  cb.cascadeTexel[kRiderMap] = riderMap.texel;
  cb.riderUv = float(riderMap.texels) / float(shadowSize_);
  // The canopy map (bounced light's other half): from straight above, round
  // the camera's target snapped to the grid; drawn again when the snap
  // moves (or the ground under it rises or falls a long way), and now and
  // then for what has changed in it (the next stage, the wake).
  const bool canopyOn = globalIllumination && canopyLight && canopyPso_ && canopyBlurPso_;
  bool redrawCanopy = false;
  // The sky each place sees, worked out anew with it (and when it is just
  // switched on, or the stage is another).
  const bool skyOn = canopyOn && gSkyField && light.glow <= 0 && skyColumnsPso_ && skySunPso_ && skyTracePso_ && canopyLowPso_ && canopyLowDetailPso_;
  if (!skyOn) skyFieldValid_ = false;
  const bool newLand = skyOn && v.skyMap && v.skyMap->spanX > 0 && (v.skyMap != skyWideOf_ || v.skyMap->land.data() != skyWideData_);
  if (skyOn && !(v.skyMap && v.skyMap->spanX > 0)) skyWideOf_ = nullptr;
  if (skyOn && (!skyFieldValid_ || newLand)) canopyValid_ = false;
  bool skyAll = false, skyLast = false;  // the whole field in this frame; the last step of it
  Matrix canopyVP{};
  if (canopyOn) {
    const float cx = std::floor(cam.target.x / kCanopySnap + 0.5f) * kCanopySnap;
    const float cz = std::floor(cam.target.z / kCanopySnap + 0.5f) * kCanopySnap;
    redrawCanopy = !canopyValid_ || cx != canopyAt_.x || cz != canopyAt_.z ||
                   std::fabs(cam.target.y - canopyAt_.y) > 25.0f || ++canopyFrame_ % kCanopyEvery == 0;
    if (redrawCanopy) {
      canopyAt_ = {cx, cam.target.y, cz};
      canopyFrame_ = 0;
    }
    if (!skyOn) skyStep_ = -1;
    else if (redrawCanopy) skyStep_ = 0;
    else if (skyStep_ >= 0) skyStep_ = skyStep_ < 3 + int(skyParts_.size()) ? skyStep_ + 1 : -1;
    skyAll = skyOn && redrawCanopy && (!skyFieldValid_ || newLand || Vector3Distance(canopyAt_, skyAt_) > kSkyBehind);
    if (skyAll) skyStep_ = -1;
    if (skyStep_ == 0) {
      const float apart = kCanopySpan / float(kSkyGrid);
      skyMovedX_ = int(std::lround((canopyAt_.x - skyAt_.x) / apart)), skyMovedZ_ = int(std::lround((canopyAt_.z - skyAt_.z) / apart));
      skyParts_.clear();
      const auto band = [](int moved) { return (std::abs(moved) + kSkyFresh + kSkyRows - 1) / kSkyRows * kSkyRows; };
      if (!skyMovedX_ && !skyMovedZ_)
        for (int z = 0; z < kSkyGrid; z += kSkyRows) skyParts_.push_back({0, z, kSkyGrid, kSkyRows});
      if (skyMovedX_)
        for (int i = 0; i < band(skyMovedX_); i += kSkyRows) skyParts_.push_back({skyMovedX_ > 0 ? kSkyGrid - kSkyRows - i : i, 0, kSkyRows, kSkyGrid});
      if (skyMovedZ_)
        for (int i = 0; i < band(skyMovedZ_); i += kSkyRows) skyParts_.push_back({0, skyMovedZ_ > 0 ? kSkyGrid - kSkyRows - i : i, kSkyGrid, kSkyRows});
    }
    skyLast = skyStep_ > 3 && skyStep_ == 3 + int(skyParts_.size());
    if (skyAll || skyLast) skyAt_ = canopyAt_;  // (whole in this frame, before the scene)
    const Vector3 centre = canopyAt_;
    Camera3D top{};
    top.target = centre;
    top.position = Vector3Add(centre, Vector3{0, kCanopyAbove, 0});
    top.up = {0, 0, -1};
    top.fovy = kCanopySpan;
    top.projection = CAMERA_ORTHOGRAPHIC;
    canopyVP = MatrixMultiply(viewMatrix(top), projectionMatrix(top, 1, kCanopyNear, kCanopyFar));
    cb.canopyAt[0] = centre.x - kCanopySpan * 0.5f;
    cb.canopyAt[1] = centre.z - kCanopySpan * 0.5f;
    cb.canopyAt[2] = 1.0f / kCanopySpan;
    cb.canopyAt[3] = canopyValid_ || redrawCanopy ? kCanopyStrength : 0.0f;
    if (skyOn) {
      cb.skyField[0] = skyAt_.x - kCanopySpan * 0.5f, cb.skyField[1] = skyAt_.y + kCanopyAbove - kCanopyNear;
      cb.skyField[2] = skyAt_.z - kCanopySpan * 0.5f, cb.skyField[3] = 1;
      cb.skyWide[0] = cb.skyWide[1] = -1e9f, cb.skyWide[2] = cb.skyWide[3] = 1;  // (none: nowhere is in it)
      if (const SkyMap* m = v.skyMap; m && m->spanX > 0)
        cb.skyWide[0] = m->x0, cb.skyWide[1] = m->z0, cb.skyWide[2] = 1 / m->spanX, cb.skyWide[3] = 1 / m->spanZ;
    }
  }
  // The near maps likewise when shadowNearEvery > 1, on the frames between
  // (and at once if the camera jumps or the map's scale changes).
  const bool keepNear = shadowNearEvery > 1 && cascades.texel[0] > 0;
  // With gShadowFade, only while each kept map still holds its slice of
  // the view: turning, the slice swung out past the kept map's side, and
  // there (every other frame) the far map's coarser shadow showed instead,
  // flickering along the seam.
  bool outgrown = false;
  if (gShadowFade)
    for (int i = 0; i < 2; i++)
      outgrown = outgrown || Vector3Distance(cascades.centre[i], nearShadowCentre_[i]) + cascades.tight[i] > nearShadowRadius_[i];
  const bool redrawNear = !keepNear || !nearShadowValid_ || (unseen && seenOutgrown(nearSeen_, cam)) || shadowFrame_ % shadowNearEvery != 1 || outgrown ||
                          Vector3Distance(cam.position, nearShadowCam_) > 3.0f ||
                          cascades.texel[0] != nearShadowTexel_[0] || cascades.texel[1] != nearShadowTexel_[1];
  if (redrawNear) {
    for (int i = 0; i < 2; i++) {
      nearShadowVP_[i] = cb.cascadeVP[i], nearShadowBias_[i] = cb.cascadeBias[i], nearShadowTexel_[i] = cb.cascadeTexel[i];
      nearShadowCentre_[i] = cascades.centre[i], nearShadowRadius_[i] = cascades.radius[i];
    }
    nearShadowCam_ = cam.position;
    nearSeen_ = cam;
    nearShadowValid_ = true;
  } else {
    for (int i = 0; i < 2; i++)
      cb.cascadeVP[i] = nearShadowVP_[i], cb.cascadeBias[i] = nearShadowBias_[i], cb.cascadeTexel[i] = nearShadowTexel_[i];
  }
  static_assert(kCascades == 3, "two near maps and the far one");
  shadowFrame_++;
  if (redrawFar) {
    farShadowVP_ = cb.cascadeVP[farMap], farShadowBias_ = cb.cascadeBias[farMap], farShadowTexel_ = cb.cascadeTexel[farMap];
    std::memcpy(farShadowKey_, key, sizeof key);
    farSeen_ = cam;
    farShadowValid_ = cascades.texel[farMap] > 0;
  } else {
    cb.cascadeVP[farMap] = farShadowVP_, cb.cascadeBias[farMap] = farShadowBias_, cb.cascadeTexel[farMap] = farShadowTexel_;
  }
  put3(cb.sunDir, dir);
  cb.time = v.time;
  {
    const float blows[4] = {v.wind.toward.x, v.wind.toward.y, v.wind.speed, v.wind.gust};
    std::memcpy(cb.windNow, blows, sizeof blows);
    static const WindMap open;  // (no stage's: the wind the same everywhere)
    (v.windMap ? *v.windMap : open).around(v.cam.position.x, v.cam.position.z, cb.windTops, cb.windNear, cb.windSpot);
    cb.windSpot[2] = 1 / WindMap::kApart;
    cb.windSpot[3] = !gOneWind ? 0.0f : gLeafFlutter ? 2.0f : 1.0f;  // (2: the leaf clumps flutter, detail.hlsli)
  }
  put3(cb.sunColor, light.sunColor);
  cb.shadowTexel = 1.0f / float(shadowSize_);
  // By day the sky's and the ground's light into the shade, at three
  // quarters of the biomes' own: in their colours the shade came out at
  // half the sunlit side's brightness, where under a clear sky it is
  // nearer a quarter to a fifth (the sun's 80-100 klx to the sky's
  // 15-25), and the land looked flat. This is a step towards that, not
  // all the way: the palettes were tuned with the old balance.
  const float ambient = light.glow > 0 ? 1.0f : kDayAmbient;
  put3(cb.skyColor, Vector3Scale(light.skyColor, ambient));
  // Or, by day, from the sky as it's drawn (core/skylight.h): worked out
  // again only when the light has changed.
  if (gSkyLight && light.glow <= 0) {
    const float now[] = {light.sunDir.x, light.sunDir.y, light.sunDir.z, light.sunColor.x, light.sunColor.y, light.sunColor.z,
                         light.skyColor.x, light.skyColor.y, light.skyColor.z, light.skyFrom.x, light.skyFrom.y, light.skyFrom.z,
                         float(light.skyHorizon.r), float(light.skyHorizon.g), float(light.skyHorizon.b), light.cloud,
                         gToneFilm ? 1.0f : 0.0f};
    static_assert(sizeof now == sizeof skyLightKey_, "the sky light's key");
    if (std::memcmp(now, skyLightKey_, sizeof now) != 0) {
      std::memcpy(skyLightKey_, now, sizeof now);
      skyLight_ = skyLight(light);
    }
    put3(cb.skyColor, skyLight_.up);
    put3(cb.skySide, skyLight_.side);
  }
  cb.skySide[3] = gLeafLight ? 1.0f : 0.0f;
  put3(cb.groundColor, Vector3Scale(light.groundColor, ambient));
  cb.glow = light.glow;
  putRgb(cb.fogColor, light.skyHorizon);
  const float haze = std::max(0.1f, light.haze);
  cb.fogStart = depth.fogStart / haze;
  cb.fogEnd = depth.fogEnd / haze;
  put3(cb.camPos, cam.position);
  cb.horizon[0] = v.horizon.x, cb.horizon[1] = v.horizon.y, cb.horizon[2] = v.horizon.z, cb.horizon[3] = v.horizon.w;
  // (Detail as fine as the output's pixels show, not the smaller 3D ones.)
  cb.upscale[0] = upscaling() ? float(w_) / float(std::max(outW_, 1)) : 1.0f;
  cb.invRes[0] = 1.0f / float(std::max(w_, 1)), cb.invRes[1] = 1.0f / float(std::max(h_, 1));
  cb.pcfLite = shadowPcfLite ? 1.0f : 0.0f;
  cb.cloudOff = probeNoCloudShadows ? 1.0f : 0.0f;
  cb.meanOff = probeNoMeanReads ? 1.0f : gGroundReadsEvery ? -1.0f : 0.0f;
  // Where each photo is in the material arrays: its slot in the photo pool,
  // or its layer in the whole arrays; -1 not in (yet).
  int photoAt[kMaterialLibraryLayers];
  for (int l = 0; l < kMaterialLibraryLayers; l++) photoAt[l] = materialsLoaded_ && l < matLayers_ ? l : -1;
  if (photos_) {
    GroundLook shared;  // (the one shared set, as before the biomes had their own)
    const std::vector<int> now = groundLayers(scannedGround ? light.ground : shared);
    servicePhotos(&now, photoAt);
  }
  const auto photoIn = [&](int l) { return l >= 0 && l < kMaterialLibraryLayers && photoAt[l] >= 0; };
  // (What stands in for one not in: the shared slot's own, else the shared ground.)
  constexpr int kAnyGround = int(Material::Ground) - 1;
  for (int i = 0; i < kMaterialLayers; i++) {
    // The biome's own scanned ground, where the arrays hold its layers.
    const GroundSlot& gs = light.ground.slot[i];
    const auto have = [&](int l) { return scannedGround && photoIn(l); };
    const int layer = have(gs.layer) ? gs.layer : photoIn(i) ? i : kAnyGround;
    const bool patches = have(gs.variant) && gs.amount > 0;
    cb.tiles[i] = 1.0f / kMaterialLibrary[layer].tile;
    cb.slotA[i][0] = float(std::max(photoAt[layer], 0));
    cb.slotA[i][1] = patches ? float(photoAt[gs.variant]) : -1.0f;
    cb.slotA[i][2] = patches ? gs.amount : 0.0f;
    cb.slotA[i][3] = 1.0f / std::max(gs.patch, 1.0f);
    cb.slotB[i][0] = scannedGround ? gs.key : 1.0f;
    cb.slotB[i][1] = gs.variantKey;
    cb.slotB[i][2] = patches ? 1.0f / kMaterialLibrary[gs.variant].tile : 1.0f;
    cb.slotB[i][3] = 0.0f;
  }
  cb.materials = photoIn(kAnyGround) ? 1.0f : 0.0f;
  cb.plants = plantsLoaded_ ? 1.0f : 0.0f;
  // Where each plant atlas is in the plant arrays (the pool's slots; slot 0
  // the blank one), else where it is in the whole arrays.
  std::memset(cb.plantSlots, 0, sizeof cb.plantSlots);
  if (pool_) servicePlants(true, cb.plantSlots);
  else
    for (int a = 0; a < kPlantLayers && a < 256; a++) cb.plantSlots[a / 4] |= uint32_t(a) << ((a % 4) * 8);
  // The bark strips whose atlas and scan the arrays hold, grouped by atlas
  // (core/bark.h lists them so).
  std::memset(cb.bark, 0, sizeof cb.bark);
  std::memset(cb.barkIndex, 0, sizeof cb.barkIndex);
  // (Its top bits: the trees whose leaf cards fade out edge on.)
  if (gLeafEdgeFade)
    for (int a = 0; a < kPlantLayers; a++)
      if (hasLeafSprays(uint8_t(kPlantMaterial + a))) cb.barkIndex[a / 2] |= 0x8000u << ((a % 2) * 16);
  if (fullBark) {
    int n = 0;
    for (int i = 0; i < kBarkStripCount; i++) {
      const BarkStrip& b = kBarkStrips[i];
      const int atlas = plantAtlas(b.atlas), layer = materialLayer(b.layer);
      if (atlas < 0 || !photoIn(layer)) continue;
      uint32_t& word = cb.barkIndex[atlas / 2];
      const int shift = (atlas % 2) * 16;
      uint32_t e = (word >> shift) & 0xffff;
      const uint32_t tree = e & 0x8000;
      e &= 0x7fff;
      if ((e >> 8) == 0) e = uint32_t(n);  // (its first)
      else if ((e & 255) + (e >> 8) != uint32_t(n)) continue;  // (not next to its atlas's others)
      e = (e + (1u << 8)) | tree;
      word = (word & ~(0xffffu << shift)) | (e << shift);
      std::memcpy(cb.bark[n][0], b.rect, sizeof b.rect);
      cb.bark[n][1][0] = float(photoAt[layer]), cb.bark[n][1][1] = b.vScale, cb.bark[n][1][2] = barkRelief ? b.depth : 0.0f;
      uint32_t kp = 0;
      for (int c = 0; c < 3; c++)
        kp |= uint32_t(std::lround((std::clamp(std::log2(std::max(b.k[c], 1e-3f)), -4.0f, 4.0f) + 4.0f) * (1023.0f / 8.0f))) << (10 * c);
      kp |= uint32_t(std::clamp(int(std::lround(std::log2(float(std::max(b.wraps, 1))))), 0, 3)) << 30;
      std::memcpy(&cb.bark[n][1][3], &kp, sizeof kp);
      n++;
    }
  }
  {
    // The boulders' moss (world_ps), its photo the mossy rock scan.
    // (Or the snow: rocks.z's half says so, world_ps boulderSkin.)
    const bool snow = std::strcmp(light.ground.rockCover, "snow") == 0;
    const int mossLayer = materialLayer(light.ground.rockCover);
    const bool on = gRockMoss && scannedGround && photoIn(mossLayer);
    cb.rocks[0] = light.ground.rockMoss, cb.rocks[1] = light.ground.rockLichen;
    cb.rocks[2] = float(on ? photoAt[mossLayer] : 0) + (snow ? 0.5f : 0.0f), cb.rocks[3] = on ? 1.0f : 0.0f;
    putRgb(cb.mossCol, light.ground.moss);
    cb.mossCol[3] = 0.75f;
  }
  {
    // The land under and beyond the sward (world_ps grassGround).
    const bool on = gGrassOn && gGrassNew;
    cb.grassLook[0] = on ? 1.0f : 0.0f, cb.grassLook[1] = gGrassReach, cb.grassLook[2] = gGrassUnder, cb.grassLook[3] = gGrassSheen;
    // (Times the biome's tone, which grass_ps reads back off it for the
    // light through the leaves: grassTip / (1.22, 1.13, 0.84).)
    const Vector3 tone = gGrassTone ? light.ground.grassTone : Vector3{1, 1, 1};
    cb.grassTip[0] = 1.22f * tone.x, cb.grassTip[1] = 1.13f * tone.y, cb.grassTip[2] = 0.84f * tone.z;
    // (w: how much the grass is greyed, 1 - grassSatOf; 0 none.)
    cb.grassTip[3] = gGrassTone ? 1.0f - light.ground.grassSat : 0.0f;
  }
  putRgb(cb.trailLook, light.ground.trailDirt);
  cb.trailLook[3] = float(mat(Material::Dirt) - 1);
  {
    const GroundLook& gl = light.ground;
    const bool on = gTrailLook;
    cb.trailShape[0] = on ? gl.trailWidth : 1.0f, cb.trailShape[1] = on ? gl.trailSwell : 0.0f;
    cb.trailShape[2] = on ? gl.trailBraid : 0.0f, cb.trailShape[3] = on ? 1.0f : 0.0f;
    cb.trailSurf[0] = on ? gl.trailStones : 0.0f, cb.trailSurf[1] = on ? gl.trailLeaves : 0.0f;
    cb.trailSurf[2] = on ? gl.trailPack : 0.0f, cb.trailSurf[3] = 0;
    putRgb(cb.trailWorn, gl.trailWorn);
  }
  {
    // The woodland floor under the canopy (world_ps floorCover).
    const GroundLook& gl = light.ground;
    // (Only where the arrays hold its layers, as the slots' own.)
    const auto held = [&](const char* name) { const int l = name ? materialLayer(name) : -1; return scannedGround && photoIn(l) ? l : -1; };
    const int a = held(gl.floorA), b = held(gl.floorB);
    const bool on = gForestFloor && a >= 0 && gl.floorAmount > 0;
    cb.floorLook[0] = float(a >= 0 ? photoAt[a] : 0), cb.floorLook[1] = float(b >= 0 ? photoAt[b] : -1), cb.floorLook[2] = gl.floorAmount, cb.floorLook[3] = on ? 1.0f : 0.0f;
    cb.floorTile[0] = a >= 0 ? 1.0f / kMaterialLibrary[a].tile : 1.0f, cb.floorTile[1] = b >= 0 ? 1.0f / kMaterialLibrary[b].tile : 1.0f;
    cb.floorTile[2] = gl.floorKey, cb.floorTile[3] = 1.0f / 9.0f;
  }
  // The sky: by day the table scaled so its horizon is the biome's.
  const bool night = light.glow > 0;
  // Contact shadows (contact_cs, 2.): from the depth pre-pass, so only
  // with it; by day with the sun up; not multisampled (its depth would
  // want a view of its own).
  const bool contact = gContactShadows && contactPso_ && depthPrepass && samples_ <= 1 && !night && dir.y > 0.02f &&
                       prepassPso_.count(1) && worldEqPso_.count(1);
  cb.lightLook[0] = contact ? 1.0f : 0.0f;
  cb.lightLook[1] = gToneFilm ? 1.0f : 0.0f;
  cb.lightLook[2] = gShadowFade ? 1.0f : 0.0f;
  cb.lightLook[3] = float(taaFrame_ & 63);
  {
    const GroundLook& gl = light.ground;
    cb.farLook[0] = gl.farFields, cb.farLook[1] = gl.farPatches, cb.farLook[2] = gl.farLone, cb.farLook[3] = gFarCover ? 1.0f + (gFarCrags ? gl.farCrags : 0.0f) : 0.0f;  // (w: on, plus how craggy)
    auto lin = [](Color c, float* o) {
      o[0] = std::pow(c.r / 255.0f, 2.2f), o[1] = std::pow(c.g / 255.0f, 2.2f), o[2] = std::pow(c.b / 255.0f, 2.2f), o[3] = 0;
    };
    lin(gl.farA, cb.farColA), lin(gl.farB, cb.farColB);
    cb.farColA[3] = gl.farConifer ? 1.0f : 0.0f;
  }
  const float sunAz = std::atan2(dir.z, dir.x);
  Vector3 skyScale{1, 1, 1};
  if (!night) {
    auto untone = [](unsigned char c) { return tone::untone(c); };  // (tone.hlsli's, by the curve in use)
    // (Taken where the biome's colours were tuned, its fair day's sun: the
    // weather's lower sun then dims and reddens the sky as it should.)
    const Vector3 tunedAt = Vector3Length(light.skyFrom) > 0.5f ? Vector3Normalize(light.skyFrom) : dir;
    skyScale = atmosphere::skyScale(tunedAt, {untone(light.skyHorizon.r), untone(light.skyHorizon.g), untone(light.skyHorizon.b)});
  }
  cb.sunAz = sunAz;
  cb.night = night ? 1.0f : 0.0f;
  put3(cb.skyScale, skyScale);
  cb.varnish = light.varnish;
  // The weather (core/weather.h).
  const float mist = probeNoMist ? 0.0f : light.mist;
  const float rain = probeNoRain ? 0.0f : light.rain;
  const float cloud = probeFairClouds ? 0.0f : light.cloud;
  cb.weather[0] = cloud, cb.weather[1] = probeNoWet ? 0.0f : light.wet, cb.weather[2] = rain, cb.weather[3] = mist;
  // The volumetric clouds (core/weather.h CloudLook), for the march and
  // their shadows; drifting with the wind, about 8 m/s.
  const bool cloudsOn = volumetricClouds && cloudsPso_ && cloudsTcPso_ && cloudPic_[0] && cloudNoisePso_ && cloudMapPso_;
  CloudLook look;
  {
    Light weatherOnly = light;
    if (probeFairClouds) weatherOnly.cloud = 0, weatherOnly.rain = 0;
    look = cloudLook(weatherOnly);
  }
  // With a front (core/weather.h Front), they are the sky's outside it (the
  // rain the rider's own, for the haze), the front's own beside them, and
  // the clouds drift the way it travels.
  const bool front = cloudsOn && light.frontDepth > 0 && !probeNoFront && !night && !probeFairClouds;
  // (With the one wind they drift the way it blows: core/wind.h.)
  float driftX = gOneWind ? -v.wind.toward.x * 8.5f : 8.0f, driftZ = gOneWind ? -v.wind.toward.y * 8.5f : 3.0f;
  float cloudFront[4] = {}, cloudStorm[4] = {};
  float frontRain = 0;
  if (front) {
    const CloudLook clear = frontClearLook(light), storm = frontStormLook();
    const float mine = look.rain;
    look = clear, look.rain = mine;
    driftX = -light.frontX * 8.5f, driftZ = -light.frontZ * 8.5f;
    cloudFront[0] = light.frontX, cloudFront[1] = light.frontZ;
    cloudFront[2] = cam.position.x * light.frontX + cam.position.z * light.frontZ + light.frontLead;
    cloudFront[3] = light.frontDepth;
    cloudStorm[0] = storm.cover, cloudStorm[1] = storm.base, cloudStorm[2] = storm.top, cloudStorm[3] = storm.sigma;
    frontRain = storm.rain;
    std::memcpy(cb.cloudFront, cloudFront, sizeof cloudFront);
    std::memcpy(cb.cloudStorm, cloudStorm, sizeof cloudStorm);
    cb.frontRain[0] = frontRain;
  }
  const float cloudLook0[4] = {look.cover, look.base, look.top, look.sigma};
  const float cloudLook1[4] = {look.baseShade, look.rain, v.time * driftX, v.time * driftZ};
  if (cloudsOn) {
    std::memcpy(cb.cloudLook0, cloudLook0, sizeof cloudLook0);
    std::memcpy(cb.cloudLook1, cloudLook1, sizeof cloudLook1);
  }  // (else x 0: the old clouds' shadows)
  cb.mirrors[0] = reflections && reflectPso_ ? 1.0f : 0.0f;
  cb.mirrors[2] = cb.mirrors[0] > 0.5f && gWetMirrors ? 1.0f : 0.0f;
  // (y: open water's chop, water_ps; windier under cloud.)
  cb.mirrors[1] = gWaterChop ? light.ground.waterChop * (1.0f + 0.4f * cloud) : 0.0f;
  cb.mirrors[3] = gRealWater ? 1.0f + 0.99f * light.ground.waterPeat : 0.0f;
  cb.mistAt[0] = light.mistFloor, cb.mistAt[1] = std::max(light.mistDepth, 1.0f);
  for (int i = 0; i < kWakePoints; i++)
    cb.wake[i][0] = v.wake[i].x, cb.wake[i][1] = v.wake[i].y, cb.wake[i][2] = v.wake[i].z, cb.wake[i][3] = v.wake[i].w;
  // The light shafts (2c): by day while the sun is up and not hidden by
  // cloud. With them, the mist's own unshadowed glow from the sun
  // (world_ps throughAir) keeps only a little, for beyond their reach, so
  // the mist in the shade reads darker and the beams stand out (Xbox
  // 0.1.454.23: at a third it was an even glow).
  const float sunLum = 0.2126f * light.sunColor.x + 0.7152f * light.sunColor.y + 0.0722f * light.sunColor.z;
  const bool shafts = lightShafts && shaftsPso_ && !night && dir.y > 0.02f && sunLum > 0.1f;
  cb.mistAt[2] = shafts ? 0.12f : 1.0f;
  // The volumetric fog (2c): in place of the shafts, and whenever there's
  // mist; the mist within its reach is the fog's (world.hlsli fogVol).
  const bool fog = volumetricFog && froxelPso_ && froxelSumPso_ && (shafts || cb.weather[3] > 0.0f);
  cb.fogVol[0] = fog ? kFroxReach : 0.0f;
  // The rider's and the bike's atlases, whose surface maps say what they are made of (world_ps).
  static const char* const kRiderAtlases[4] = {"rider", "bike", "rider2", "bike2"};
  for (int k = 0; k < 4; k++) cb.riderLayers[k] = float(plantAtlas(kRiderAtlases[k]));
  cb.riderLook[0] = riderLook ? 1.0f : 0.0f;
  cb.riderLook[1] = 0.5f;
  cb.riderLook[2] = 1.0f;
  cb.riderMud[0] = v.riderMud.x, cb.riderMud[1] = v.riderMud.y, cb.riderMud[2] = v.riderMud.z, cb.riderMud[3] = v.riderMud.w;
  cb.riderMudLook[0] = v.riderMudLook.x, cb.riderMudLook[1] = std::max(v.riderMudLook.y, 0.02f), cb.riderMudLook[2] = v.riderMudLook.z;
  // The haze's ground (world_ps haze()): the camera's own height on the
  // trail; under it when it looks down from above (the overview).
  cb.mistAt[3] = std::min(cam.position.y, cam.target.y);
  // This slot's last frame must be done before its constants, 2D
  // vertices and allocator are used again.
  const int slot = slot_;
  auto waitFrom = std::chrono::steady_clock::now();
  waitOn(presentFence_.Get(), frameFence_[slot]);  // (the present queue's is the frame's last work)
  double waited = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - waitFrom).count();
  readStamps(slot);
  skyStepOf_[slot] = skyAll ? -2 : skyStep_;
  readCull(slot);
  if (swardPending_[slot]) {  // (that frame's grass, as the graphics card counted it)
    swardPending_[slot] = false;
    const size_t from = size_t(kSwardArgsBytes) * size_t(slot);
    D3D12_RANGE range{from, from + kSwardArgsBytes}, none{0, 0};
    void* at = nullptr;
    if (SUCCEEDED(swardBack_->Map(0, &range, &at))) {
      const auto* a = reinterpret_cast<const D3D12_DRAW_INDEXED_ARGUMENTS*>(static_cast<const uint8_t*>(at) + from);
      swardTris_ = 0;
      for (int i = 0; i < kSwardMeshes; i++) swardTris_ += long(a[i].IndexCountPerInstance / 3) * long(a[i].InstanceCount);
      swardBack_->Unmap(0, &none);
    }
  }
  releaseDead(false);

  uint8_t* cbData = frameCbData_ + size_t(kCbSlot) * kPassSlots * size_t(slot);
  for (int i = 0; i < kCascades; i++) {
    cb.viewProj = cb.cascadeVP[i];
    std::memcpy(cbData + size_t(kCbSlot) * size_t(i), &cb, sizeof cb);
  }
  cb.viewProj = cb.cascadeVP[kRiderMap];
  std::memcpy(cbData + size_t(kCbSlot) * size_t(kCascades + 1), &cb, sizeof cb);
  cb.viewProj = MatrixMultiply(canopyVP, zToD3d());
  std::memcpy(cbData + size_t(kCbSlot) * size_t(kCanopySlot), &cb, sizeof cb);
  planGround(v, &cb, redrawCanopy);
  int groundRing = -1;
  for (const GroundPlan::Piece& p : groundPieces_) {
    if (p.ring == groundRing) continue;
    const int k = groundRing = p.ring;
    // (Each of its maps as looked at from straight above, 1 km either way of the camera.)
    FrameCb g = cb;
    const float half = GroundPlan::texel(k) * kGroundTexels * 0.5f;
    const GroundPlan::Rect& at = groundPlan_.held(k);
    g.viewProj = MatrixMultiply(groundView(float(double(at.x0) * GroundPlan::texel(k)) + half, groundY_, float(double(at.z0) * GroundPlan::texel(k)) + half, half, half), zToD3d());
    g.groundAt[1] = GroundPlan::distance(k);
    if (!GroundPlan::hasFloor(k)) g.floorLook[3] = 0;
    std::memcpy(cbData + size_t(kCbSlot) * size_t(kGroundSlot + k), &g, sizeof g);
  }
  cb.viewProj = MatrixMultiply(camGl, zToD3d());
  // Temporal antialiasing: this frame's sub-pixel offset, and last frame's
  // camera and time for the motion. A cut (or a fresh start) starts the
  // history again.
  if (taa_ && Vector3Distance(cam.position, taaCamPos_) > kTaaCut) taaFresh_ = true;
  const bool taaFresh = !taa_ || taaFresh_;
  cb.prevViewProj = taaFresh ? cb.viewProj : taaViewProj_;
  cb.prevTime = taaFresh ? v.time : taaTime_;
  if (taa_) {
    // (Upscaled, a longer cycle: as many samples an output pixel as before.)
    const int cycle = upscaling() ? int(std::ceil(float(kTaaSamples) * float(outW_ * outH_) / float(w_ * h_) - 0.01f)) : kTaaSamples;
    const int n = taaFrame_ % cycle + 1;
    cb.jitter[0] = (halton(n, 2) - 0.5f) * 2.0f / float(w_);
    cb.jitter[1] = -(halton(n, 3) - 0.5f) * 2.0f / float(h_);
  }
  taaViewProj_ = cb.viewProj;
  taaTime_ = v.time;
  taaCamPos_ = cam.position;
  taaFrame_++;
  // The draws' models: this frame's list starts empty, last frame's kept.
  modelsNow_ = 1 - modelsNow_;
  if (models_[modelsNow_].size() > 4096) models_[modelsNow_].clear();
  for (auto& m : models_[modelsNow_]) m.second.clear();
  std::memcpy(cbData + size_t(kCbSlot) * kCascades, &cb, sizeof cb);
  const D3D12_GPU_VIRTUAL_ADDRESS cbAt = frameCb_->GetGPUVirtualAddress() + UINT64(kCbSlot) * kPassSlots * UINT64(slot);

  TRY(alloc_[slot]->Reset(), "CommandAllocator::Reset");
  TRY(list_->Reset(alloc_[slot].Get(), nullptr), "CommandList::Reset");
  recording_ = true;
  struct Done {
    bool& b;
    ~Done() { b = false; }
  } done{recording_};
  auto stampOn = [&](ID3D12GraphicsCommandList* l, int i) {
    if (stamps_) l->EndQuery(stamps_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, UINT(kStamps * slot + i));
    static const char* const kNames[kStamps] = {"frame start", "shadows and canopy map", "scene list start", "fog, shafts", "2D", "post start", "AO, GI, resolve", "bloom, blur", "composite", "present start", "copy to the screen", "kept ground from", "kept ground"};
    mark(l, kNames[i]);
  };
  nextMarks();
  auto stamp = [&](int i) { stampOn(list_.Get(), i); };
  const bool async = asyncCompute;
  ringAt_ = 0;
  stamp(0);
  ID3D12DescriptorHeap* heaps[] = {srvHeap_.Get()};
  list_->SetDescriptorHeaps(1, heaps);
  copyPlants();  // (the plant atlases read in since the last frame, before anything draws)
  moveMeshes();
  readMeshes();

  // 1. The shadow maps, one per cascade in use.
  {
    transition(shadow_.Get(), D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_DEPTH_WRITE);
    list_->SetGraphicsRootSignature(worldSig_.Get());
    list_->SetGraphicsRootDescriptorTable(3, srv(kSrvPlant));
    D3D12_VIEWPORT vp{0, 0, float(shadowSize_), float(shadowSize_), 0, 1};
    D3D12_RECT sc{0, 0, shadowSize_, shadowSize_};
    list_->RSSetViewports(1, &vp);
    list_->RSSetScissorRects(1, &sc);
    list_->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    static const char* const kMaps[] = {"near shadow map", "middle shadow map", "far shadow map"};
    const auto due = [&](int i) { return i == farMap ? redrawFar : redrawNear; };  // (else kept: see above)
    // Clears a map; whether anything is to be drawn into it, and if so it is set to be.
    const auto startMap = [&](int i) {
      D3D12_CPU_DESCRIPTOR_HANDLE d = dsv(kDsvShadow + i);
      list_->ClearDepthStencilView(d, D3D12_CLEAR_FLAG_DEPTH, 1, 0, 0, nullptr);
      if (cascades.texel[i] <= 0) return false;
      list_->SetGraphicsRootConstantBufferView(0, cbAt + UINT64(kCbSlot) * UINT64(i));
      list_->OMSetRenderTargets(0, nullptr, FALSE, &d);
      list_->SetPipelineState(shadowCutoutPso());  // (as each new Sink takes it to be)
      return true;
    };
    // What the game draws into it, into sink.
    const auto gather = [&](int i, Sink& sink) {
      sink.farShadowMap = i == farMap && cascades.texel[0] > 0;
      // (The near maps: the rider has their own. The far map holds them only
      // when it is the only map: otherwise it is read only past the near
      // map, where they never are; and the detailed rider is 79k triangles.)
      sink.castRider = i == farMap && cascades.texel[0] <= 0;
      draw(Pass::Shadow, cascades.viewProj[i], camCull, sink);
      sink.finish();
    };
    const auto putHeld = [&](const SceneDraw& sd) {
      list_->SetGraphicsRoot32BitConstants(1, kDrawConstants, sd.k, 0);
      list_->IASetVertexBuffers(0, 1, &sd.view);
      if (sd.morph) list_->IASetVertexBuffers(1, 3, sd.more);
      list_->IASetIndexBuffer(&sd.index);
      if (sd.args != kNoArgs) drawCounted(cullSets_[0], sd.args);
      else list_->DrawIndexedInstanced(sd.count, 1, 0, 0, 0);
      drew("shadow draws");
    };
    if (!culling()) {
      for (int i = 0; i < kCascades; i++) {
        if (!due(i) || !startMap(i)) continue;
        Sink cascadeSink(*this);
        gather(i, cascadeSink);
        mark(list_.Get(), kMaps[i]);
      }
    } else {
      // Every map's draws first; the GPU goes through them all at once
      // (cullRun), so waits for that only once; then the maps are drawn.
      CullSet& c = cullSets_[0];
      cullBegin(c);
      for (int i = 0; i < kCascades; i++) {
        HeldMap& h = held_[i];
        h.draws.clear(), h.detail.clear();
        if (!due(i) || cascades.texel[i] <= 0) continue;
        Sink cascadeSink(*this);
        cascadeSink.hold = &h;
        gather(i, cascadeSink);
        const CullView v = cullViewShadow(cascades.viewProj[i], cam, float(w_) / float(h_), float(depth.nearPlane), dir, cascades.texel[i], gDetailReach);
        const auto view = cullView(c, slot, v);
        const PatchView fineAs = patchViewShadow(cascades.texel[i], 1);
        counting_.shadowTris -= cullDraws(c, slot, view, v, fineAs, h.draws);
        counting_.shadowTris -= cullDetail(c, slot, view, v, fineAs, h.detail);
      }
      // (The rider's own map: they are in patches too.)
      HeldMap& h = held_[kRiderMap];
      h.draws.clear(), h.detail.clear();
      if (riderMap.texel > 0 && meshPatching()) {
        Sink riderSink(*this);
        riderSink.hold = &h;
        riderSink.setRider(true);
        for (auto& p : rider.parts) riderSink.draw(*p.mesh, p.model);
        const CullView v = cullViewOf(riderMap.viewProj, cam.position, gDetailReach);
        counting_.shadowTris -= cullDraws(c, slot, cullView(c, slot, v), v, patchViewShadow(riderMap.texel, 1), h.draws);
      }
      cullRun(c, slot);
      if (!c.draws.empty()) counting_.shadowTris += c.tris;
      mark(list_.Get(), "shadow casters sorted");
      for (int i = 0; i < kCascades; i++) {
        if (!due(i) || !startMap(i)) continue;
        // (As Sink draws them: the land and the rest as they come, then the
        // animals, then the instanced things, each under one pipeline.)
        ID3D12PipelineState* now = shadowCutoutPso();
        for (const SceneDraw& sd : held_[i].draws) {
          ID3D12PipelineState* want = sd.morph ? morphDepthPso_.Get() : sd.solid ? depthSolidPso_.Get() : shadowCutoutPso();
          if (want != now) list_->SetPipelineState(want), now = want;
          putHeld(sd);
        }
        if (!held_[i].detail.empty()) list_->SetPipelineState(detailDepthPso_.Get());
        for (const DetailDraw& dd : held_[i].detail) {
          Sink::detailConstants(list_.Get(), dd.lod);
          list_->IASetVertexBuffers(0, 2, dd.views);
          list_->IASetIndexBuffer(&dd.index);
          if (dd.args != kNoArgs) drawCounted(c, dd.args, dd.draws);
          else list_->DrawIndexedInstanced(dd.indices, dd.count, 0, 0, dd.first);
          drew("shadow detail");
        }
        mark(list_.Get(), kMaps[i]);
      }
    }
    {
      D3D12_CPU_DESCRIPTOR_HANDLE d = dsv(kDsvShadow + kRiderMap);
      list_->ClearDepthStencilView(d, D3D12_CLEAR_FLAG_DEPTH, 1, 0, 0, nullptr);
      if (riderMap.texel > 0) {
        D3D12_VIEWPORT rvp{0, 0, float(riderMap.texels), float(riderMap.texels), 0, 1};
        D3D12_RECT rsc{0, 0, riderMap.texels, riderMap.texels};
        list_->RSSetViewports(1, &rvp);
        list_->RSSetScissorRects(1, &rsc);
        list_->SetGraphicsRootConstantBufferView(0, cbAt + UINT64(kCbSlot) * UINT64(kCascades + 1));
        list_->OMSetRenderTargets(0, nullptr, FALSE, &d);
        list_->SetPipelineState(shadowCutoutPso());
        if (culling() && meshPatching()) {
          for (const SceneDraw& sd : held_[kRiderMap].draws) putHeld(sd);
        } else {
          Sink riderSink(*this);
          for (auto& p : rider.parts) riderSink.draw(*p.mesh, p.model);
        }
        mark(list_.Get(), "rider's shadow map");
      }
    }
    transition(shadow_.Get(), D3D12_RESOURCE_STATE_DEPTH_WRITE, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    // The canopy map, when due: its depth and colour, then blurred for the
    // lit world (canopy_cs, a compute pass on this list).
    if (redrawCanopy) {
      const auto rtS = D3D12_RESOURCE_STATE_RENDER_TARGET, dw = D3D12_RESOURCE_STATE_DEPTH_WRITE;
      const auto psr = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, uavS = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
      transition(canopyDepth_.Get(), kRest, dw);
      transition(canopyCol_.Get(), kRest, rtS);
      D3D12_CPU_DESCRIPTOR_HANDLE d = dsv(kDsvCanopy), c = rtv(kRtvCanopy);
      const float clear[4] = {0, 0, 0, 0};
      list_->ClearDepthStencilView(d, D3D12_CLEAR_FLAG_DEPTH, 1, 0, 0, nullptr);
      list_->ClearRenderTargetView(c, clear, 0, nullptr);
      D3D12_VIEWPORT cvp{0, 0, float(kCanopyTexels), float(kCanopyTexels), 0, 1};
      D3D12_RECT csc{0, 0, kCanopyTexels, kCanopyTexels};
      list_->RSSetViewports(1, &cvp);
      list_->RSSetScissorRects(1, &csc);
      list_->SetGraphicsRootConstantBufferView(0, cbAt + UINT64(kCbSlot) * UINT64(kCanopySlot));
      list_->OMSetRenderTargets(1, &c, FALSE, &d);
      list_->SetPipelineState(canopyPso_.Get());
      Sink canopySink(*this);
      canopySink.canopy = true;
      canopySink.castRider = false;
      canopySink.castDetail = false;
      draw(Pass::Shadow, canopyVP, camCull, canopySink);
      canopySink.finish();
      mark(list_.Get(), "canopy map");
      transition(canopyDepth_.Get(), dw, kRest);
      transition(canopyCol_.Get(), rtS, kRest);
      transition(canopyBlur_.Get(), psr, uavS);
      transition(canopyTop_.Get(), psr, uavS);
      float k[kPostK] = {1.0f / float(kCanopyTexels), 1.0f / float(kCanopyTexels),
                         kCanopyRadius * float(kCanopyTexels) / kCanopySpan, 0,
                         canopyAt_.y + kCanopyAbove, kCanopyNear, kCanopyFar, 0,
                         float(kCanopyBlurTexels), float(kCanopyBlurTexels)};
      compute(list_.Get(), canopyBlurPso_.Get(), {canopyDepth_.Get(), canopyCol_.Get()}, {canopyBlur_.Get(), canopyTop_.Get()}, k,
              kCanopyBlurTexels, kCanopyBlurTexels);
      transition(canopyBlur_.Get(), uavS, psr);
      transition(canopyTop_.Get(), uavS, psr);
      canopyValid_ = true;
    }
    // The same from below, in depth: how low each crown and roof comes;
    // and the land alone, for the sky field, worked out from them below.
    if (skyAll || skyStep_ == 1 || skyStep_ == 2) {
      const auto dw = D3D12_RESOURCE_STATE_DEPTH_WRITE;
      auto lookDown = [&](ID3D12Resource* r, D3D12_RESOURCE_STATES rest, Dsv view, int size, float empty, ID3D12PipelineState* pso, bool land) {
        transition(r, rest, dw);
        D3D12_CPU_DESCRIPTOR_HANDLE to = dsv(view);
        list_->ClearDepthStencilView(to, D3D12_CLEAR_FLAG_DEPTH, empty, 0, 0, nullptr);
        D3D12_VIEWPORT vp{0, 0, float(size), float(size), 0, 1};
        D3D12_RECT sc{0, 0, size, size};
        list_->RSSetViewports(1, &vp);
        list_->RSSetScissorRects(1, &sc);
        list_->SetGraphicsRootSignature(worldSig_.Get());
        list_->SetGraphicsRootConstantBufferView(0, cbAt + UINT64(kCbSlot) * UINT64(kCanopySlot));
        list_->SetGraphicsRootDescriptorTable(3, srv(kSrvPlant));
        list_->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        list_->OMSetRenderTargets(0, nullptr, FALSE, &to);
        list_->SetPipelineState(pso);
        Sink sink(*this);
        sink.canopy = true, sink.canopyLow = !land, sink.landOnly = land;
        sink.castRider = sink.castDetail = false;
        draw(Pass::Shadow, canopyVP, camCull, sink);
        sink.finish();
        transition(r, dw, rest);
      };
      if (skyAll || skyStep_ == 1) lookDown(canopyLow_.Get(), kRest, kDsvCanopyLow, kCanopyTexels, 0, canopyLowPso_.Get(), false);
      mark(list_.Get(), "sky field: undersides");
      if (skyAll || skyStep_ == 2) lookDown(skyLand_.Get(), kRest, kDsvSkyLand, kSkyColumns, 1, depthSolidPso_.Get(), true);
      mark(list_.Get(), "sky field: land");
    }
  }
  stamp(1);

  // The shadow maps go to the GPU now, to start while the last frame's
  // passes on the compute queue finish (they read none of it). The scene
  // overwrites what the last frame's resolve reads, so waits for that.
  TRY(list_->Close(), "CommandList::Close");
  {
    ID3D12CommandList* first[] = {list_.Get()};
    queue_->ExecuteCommandLists(1, first);
  }
  if (resolveDone_) queue_->Wait(computeFence_.Get(), resolveDone_);
  TRY(list_->Reset(alloc_[slot].Get(), nullptr), "CommandList::Reset");
  list_->SetDescriptorHeaps(1, heaps);
  stamp(2);

  // The kept ground's new strips (after the canopy map, which the woodland floor follows).
  stamp(11);
  drawGround(draw, camCull, cbAt);
  stamp(12);

  // The sky-view table, by day: small, and the same for every pixel after.
  if (!night) {
    const auto rt = D3D12_RESOURCE_STATE_RENDER_TARGET;
    float k[12] = {dir.x, dir.y, dir.z, sunAz};
    transition(skyLut_.Get(), kAllRead, rt);
    fullscreen(skyLutPso_.Get(), rtv(kRtvSkyLut), kSkyLutW, kSkyLutH, k, kSrvSpare3);
    transition(skyLut_.Get(), rt, kAllRead);
  }

  mark(list_.Get(), "sky table");
  // The sky each place round the rider sees (sky_field.hlsli), when the
  // canopy map was drawn again: what stands there as columns, how much sun
  // gets to them, then the grid, a few rows of it a frame. The passes read
  // the last whole one until this is (the last frame's are done with it here).
  if (skyAll || skyStep_ >= 3) {
    if (newLand) {
      if (!uploadSkyMap(*v.skyMap, err)) return false;
      skyWideOf_ = v.skyMap, skyWideData_ = v.skyMap->land.data();
    }
    const auto uavS = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    float k[kPostK] = {float(kCanopyTexels / kSkyColumns), kCanopyNear, kCanopyFar - kCanopyNear, float(kSkyColumns)};
    if (skyAll || skyStep_ == 3) {
      transition(skyColumns_.Get(), kRest, uavS), transition(skyColour_.Get(), kRest, uavS);
      compute(list_.Get(), skyColumnsPso_.Get(), {canopyDepth_.Get(), canopyCol_.Get(), canopyLow_.Get()}, {skyColumns_.Get(), skyColour_.Get()}, k,
              kSkyColumns, kSkyColumns);
      transition(skyColumns_.Get(), uavS, kRest), transition(skyColour_.Get(), uavS, kRest);
    }
    k[0] = kCanopySpan;
    put3(k + 4, dir);
    k[7] = std::max(dir.y, 0.0f) * (1 - 0.8f * cb.weather[0]);
    if (skyAll || skyStep_ == 3) {
      transition(skySun_.Get(), kRest, uavS);
      compute(list_.Get(), skySunPso_.Get(), {skyColumns_.Get(), skyColour_.Get(), skyLand_.Get()}, {skySun_.Get()}, k, kSkyColumns, kSkyColumns);
      transition(skySun_.Get(), uavS, kRest);
    }
    std::memcpy(k + 8, cb.sunColor, sizeof(float) * 3), k[11] = float(kSkyGrid);
    std::memcpy(k + 12, cb.skyColor, sizeof(float) * 3);
    std::memcpy(k + 16, cb.groundColor, sizeof(float) * 3), k[19] = skyWideOf_ ? 1.0f : 0.0f;
    k[20] = (cb.canopyAt[0] - cb.skyWide[0]) * cb.skyWide[2], k[21] = (cb.canopyAt[1] - cb.skyWide[1]) * cb.skyWide[3];
    k[22] = cb.skyWide[2], k[23] = cb.skyWide[3];
    k[24] = canopyAt_.y + kCanopyAbove;
    if (skyAll || skyStep_ >= 4) {
      const SkyPart part = skyAll ? SkyPart{0, 0, kSkyGrid, kSkyGrid} : skyParts_[size_t(skyStep_ - 4)];
      k[25] = float(part.z), k[26] = float(part.x);
      if (skyStep_ == 4 && (skyMovedX_ || skyMovedZ_)) {  // the points already known, moved over
        const auto from = D3D12_RESOURCE_STATE_COPY_SOURCE, to = D3D12_RESOURCE_STATE_COPY_DEST;
        const auto end = [](int moved) { return UINT(std::min(kSkyGrid, kSkyGrid + moved)); };
        const D3D12_BOX box{UINT(std::max(0, skyMovedX_)), UINT(std::max(0, skyMovedZ_)), 0, end(skyMovedX_), end(skyMovedZ_), UINT(kSkyLayers)};
        for (int i = 0; i < 2; i++) {
          D3D12_TEXTURE_COPY_LOCATION a{}, b{};
          a.pResource = skyNext_[i].Get(), b.pResource = skyGrid_[i].Get();
          a.Type = b.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
          transition(skyNext_[i].Get(), kRest, to), transition(skyGrid_[i].Get(), kAllRead, from);
          list_->CopyTextureRegion(&a, UINT(std::max(0, -skyMovedX_)), UINT(std::max(0, -skyMovedZ_)), 0, &b, &box);
          transition(skyNext_[i].Get(), to, kRest), transition(skyGrid_[i].Get(), from, kAllRead);
        }
      }
      for (auto& g : skyNext_) transition(g.Get(), kRest, uavS);
      compute(list_.Get(), skyTracePso_.Get(), {skyColumns_.Get(), skyColour_.Get(), skyLand_.Get(), skySun_.Get(), skyWideLand_.Get()},
              {skyNext_[0].Get(), skyNext_[1].Get()}, k, part.w, part.h, 0, 0, kSkyLayers);
      for (auto& g : skyNext_) transition(g.Get(), uavS, kRest);
    }
    if (skyAll || skyLast) {
      const auto from = D3D12_RESOURCE_STATE_COPY_SOURCE, to = D3D12_RESOURCE_STATE_COPY_DEST;
      ID3D12Resource *whole[3] = {skyNext_[0].Get(), skyNext_[1].Get(), skyLand_.Get()}, *use[3] = {skyGrid_[0].Get(), skyGrid_[1].Get(), skyLandNow_.Get()};
      for (int i = 0; i < 3; i++) {
        transition(whole[i], kRest, from), transition(use[i], kAllRead, to);
        list_->CopyResource(use[i], whole[i]);
        transition(whole[i], from, kRest), transition(use[i], to, kAllRead);
      }
      skyFieldValid_ = true;
    }
    mark(list_.Get(), "sky field");
  }
  // 1c. The volumetric clouds (cloud_shape.hlsli). Their noise and weather
  // map are baked once, at the first frame (a few ms). Then by day: a
  // quarter of the half-size picture's pixels marched (one of each 2 x 2,
  // in turn), and the picture rebuilt from them and last frame's, turned
  // with the camera. The sky (pass 2) draws it.
  if (!cloudBaked_ && cloudNoisePso_ && cloudMapPso_) {
    float k[kPostK] = {0, float(kCloudShapeTexels)};
    compute(list_.Get(), cloudNoisePso_.Get(), {}, {cloudShape_.Get()}, k, 0, 0, kCloudShapeTexels / 8,
            kCloudShapeTexels * kCloudShapeTexels / 8);
    k[0] = 1, k[1] = float(kCloudDetailTexels);
    compute(list_.Get(), cloudNoisePso_.Get(), {}, {cloudDetail_.Get()}, k, 0, 0, kCloudDetailTexels / 8,
            kCloudDetailTexels * kCloudDetailTexels / 8);
    k[0] = 0, k[1] = float(kCloudMapTexels);
    compute(list_.Get(), cloudMapPso_.Get(), {}, {cloudMap_.Get()}, k, kCloudMapTexels, kCloudMapTexels);
    for (ID3D12Resource* r : {cloudShape_.Get(), cloudDetail_.Get(), cloudMap_.Get()})
      transition(r, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, kAllRead);
    cloudBaked_ = true;
  }
  const bool cloudsDrawn = cloudsOn && cloudBaked_ && !night;
  // The sky's view: the camera's frame, scaled by the field of view.
  const Vector3 skyFwd = Vector3Normalize(Vector3Subtract(cam.target, cam.position));
  const Vector3 skyRight = Vector3Normalize(Vector3CrossProduct(skyFwd, cam.up));
  const Vector3 skyUp = Vector3CrossProduct(skyRight, skyFwd);
  const float skyTanY = std::tan(cam.fovy * 0.5f * DEG2RAD), skyTanX = skyTanY * float(w_) / float(h_);
  if (cloudsDrawn) {
    const D3D12_RESOURCE_DESC pd = cloudPic_[0]->GetDesc(), fd = cloudFresh_->GetDesc();
    const int cw = int(pd.Width), ch = int(pd.Height), fw = int(fd.Width), fh = int(fd.Height);
    // The pixel of each 2 x 2 block this frame: in a Z, then the diagonal.
    static const int kOrder[4][2] = {{0, 0}, {1, 1}, {1, 0}, {0, 1}};
    const int* at = kOrder[cloudFrame_ % 4];
    const Vector3 right = Vector3Scale(skyRight, skyTanX), up = Vector3Scale(skyUp, skyTanY);
    float k[kPostK] = {};
    put3(k, skyFwd);
    k[3] = v.time;
    put3(k + 4, right);
    k[7] = float(cloudFrame_ % 64);
    put3(k + 8, up);
    k[11] = cloudFront[3];
    put3(k + 12, dir);
    k[15] = cam.position.x;
    put3(k + 16, skyScale);
    k[19] = cam.position.z;
    put3(k + 20, Vector3Scale(light.sunColor, look.sunKeep));
    k[23] = cloud;
    std::memcpy(k + 24, cloudLook0, sizeof cloudLook0);
    std::memcpy(k + 28, cloudLook1, sizeof cloudLook1);
    uint32_t two[8] = {twoHalves(float(at[0]), float(at[1])), twoHalves(float(cw), float(ch)), 0,
                       twoHalves(cloudFront[0], cloudFront[1]), twoHalves(cb.skyColor[0], cb.skyColor[1]),
                       twoHalves(cb.skyColor[2], frontRain), twoHalves(cloudStorm[0], cloudStorm[1]),
                       twoHalves(cloudStorm[2], cloudStorm[3])};
    std::memcpy(&two[2], &cloudFront[2], sizeof(float));
    std::memcpy(k + 32, two, sizeof two);
    transition(cloudFresh_.Get(), kRest, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    compute(list_.Get(), cloudsPso_.Get(), {skyLut_.Get(), cloudShape_.Get(), cloudDetail_.Get(), cloudMap_.Get()},
            {cloudFresh_.Get()}, k, fw, fh);
    transition(cloudFresh_.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, kRest);
    // The picture: this frame's marched pixels, the rest from the last.
    const int last = cloudPicAt_, next = 1 - cloudPicAt_;
    float kt[kPostK] = {};
    put3(kt, skyFwd);
    kt[3] = cloudValid_ ? 1.0f : 0.0f;
    put3(kt + 4, right);
    kt[7] = float(at[0]);
    put3(kt + 8, up);
    kt[11] = float(at[1]);
    put3(kt + 12, cloudPrev_[0]);
    put3(kt + 16, cloudPrev_[1]);
    put3(kt + 20, cloudPrev_[2]);
    kt[24] = float(cw), kt[25] = float(ch), kt[26] = float(fw), kt[27] = float(fh);
    transition(cloudPic_[next].Get(), kAllRead, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    compute(list_.Get(), cloudsTcPso_.Get(), {cloudFresh_.Get(), cloudPic_[last].Get()}, {cloudPic_[next].Get()}, kt, cw,
            ch);
    transition(cloudPic_[next].Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, kAllRead);
    cloudPicAt_ = next;
    cloudPrev_[0] = skyFwd, cloudPrev_[1] = right, cloudPrev_[2] = up;
    cloudValid_ = true;
    cloudFrame_++;
  } else {
    cloudValid_ = false;
  }

  mark(list_.Get(), "clouds");
  // 2. The sky and the lit scene, multisampled when antialiasing.
  {
    const bool ms = samples_ > 1;
    ID3D12Resource* target = ms ? msaa_.Get() : scene_.Get();
    ID3D12Resource* auxTarget = ms ? auxMsaa_.Get() : aux_.Get();
    ID3D12Resource* velTarget = ms ? velMsaa_.Get() : vel_.Get();
    D3D12_CPU_DESCRIPTOR_HANDLE t[3] = {rtv(ms ? kRtvMsaa : kRtvScene), rtv(ms ? kRtvAuxMsaa : kRtvAux),
                                        rtv(ms ? kRtvVelMsaa : kRtvVel)};
    D3D12_CPU_DESCRIPTOR_HANDLE d = dsv(kDsvDepth);
    if (!ms) {
      transition(scene_.Get(), kRest, D3D12_RESOURCE_STATE_RENDER_TARGET);
      transition(aux_.Get(), kRest, D3D12_RESOURCE_STATE_RENDER_TARGET);
      transition(vel_.Get(), kRest, D3D12_RESOURCE_STATE_RENDER_TARGET);
    }
    list_->ClearDepthStencilView(d, D3D12_CLEAR_FLAG_DEPTH, 1, 0, 0, nullptr);
    const float auxClear[4] = {0, 0, 0, kFarAux};
    list_->ClearRenderTargetView(t[1], auxClear, 0, nullptr);
    const float still[4] = {0, 0, 0, 0};
    list_->ClearRenderTargetView(t[2], still, 0, nullptr);

    // The sky's view (above): the camera's frame, scaled by the field of view.
    const Vector3 fwd = skyFwd, right = skyRight, up = skyUp;
    const float tanY = skyTanY, tanX = skyTanX;
    float k[kPostK] = {};
    put3(k, fwd);
    k[3] = v.time;
    put3(k + 4, Vector3Scale(right, tanX));
    k[7] = night ? 1.0f : 0.0f;
    put3(k + 8, Vector3Scale(up, tanY));
    k[11] = sunAz;
    put3(k + 12, dir);
    k[15] = cam.position.x, k[19] = cam.position.z;  // the clouds are the world's (clouds.hlsli)
    if (night) {
      putRgb(k + 16, light.skyHorizon);
      putRgb(k + 20, light.skyTop);
    } else {
      put3(k + 16, skyScale);
      put3(k + 20, light.sunColor);
    }
    // xa: the cloud cover, the mist (thickness, floor, depth); xb.x: the camera's height.
    k[24] = cloud, k[25] = mist, k[26] = light.mistFloor, k[27] = std::max(light.mistDepth, 1.0f);
    k[28] = cam.position.y;
    k[23] = gToneFilm ? 1.0f : 0.0f;  // (f.w: the night's colours back through the filmic curve)
    std::memcpy(k + 29, cb.skyColor, sizeof(float) * 3);
    // xc: the volumetric clouds' picture (1c), in t1 or t2; 0: the old march.
    k[32] = cloudsDrawn ? 1.0f : 0.0f, k[33] = float(cloudPicAt_), k[34] = look.rain;
    k[35] = cb.fogVol[0];
    k[36] = front ? 1.0f : 0.0f;  // (xd.x)
    const int s = std::max(samples_, 1);
    worldPipeline(s, nullptr);
    D3D12_VIEWPORT vp{0, 0, float(w_), float(h_), 0, 1};
    D3D12_RECT sc{0, 0, w_, h_};
    list_->RSSetViewports(1, &vp);
    list_->RSSetScissorRects(1, &sc);
    list_->OMSetRenderTargets(3, t, FALSE, &d);
    list_->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    list_->SetPipelineState(worldPso_[s].Get());
    list_->SetGraphicsRootSignature(worldSig_.Get());
    list_->SetGraphicsRootConstantBufferView(0, cbAt + UINT64(kCbSlot) * kCascades);
    list_->SetGraphicsRootDescriptorTable(2, srv(kSrvShadow));
    list_->SetGraphicsRootDescriptorTable(3, srv(kSrvPlant));
    Sink sceneSink(*this, true);  // the flags start afresh each pass
    sceneDraws_.clear();
    draw(Pass::Scene, camGl, camCull, sceneSink);
    const bool prepass = depthPrepass && prepassPso_.count(s) && worldEqPso_.count(s);
    // The instanced things in the pre-pass too (then lit depth-equal, below).
    const bool detailPre = prepass && !detailDraws_.empty() && detailPrepassPso_.count(s) && detailEqPso_.count(s);
    // What the camera can't see, left out (geo_cull.h). After the pre-pass
    // the lit pass's draws are picked over again, from all of them, leaving
    // out also what the depth shows to be hidden; so the small things on the
    // ground, which aren't in the pre-pass, wait for that.
    const bool behind = culling() && (gGeoCull & kCullHidden) && prepass && s == 1 && pyramid_ && pyramidPso_ && w_ >= kPyramidW && h_ >= kPyramidH;
    CullSet* culled = &cullSets_[1];
    const CullView sceneView = cullViewOf(camGl, cam.position, gDetailReach);
    const PatchView patchesAs = patchView(float(h_), cam.fovy, gPatchError), meshesAs = patchView(float(h_), cam.fovy, gMeshError);
    if (behind) {
      litDraws_ = sceneDraws_, litDetail_ = detailDraws_;
      detailDraws_.erase(std::remove_if(detailDraws_.begin(), detailDraws_.end(), [&](const DetailDraw& g) { return !g.pre || !detailPre; }), detailDraws_.end());
    }
    if (culling()) {
      cullBegin(*culled);
      const auto view = cullView(*culled, slot, sceneView);
      const long took = cullDraws(*culled, slot, view, sceneView, meshesAs, sceneDraws_);
      cullDetail(*culled, slot, view, sceneView, patchesAs, detailDraws_);
      cullRun(*culled, slot);
      if (!behind) counting_.sceneTris += (culled->draws.empty() ? 0 : culled->tris) - took;
      list_->SetPipelineState(worldPso_[s].Get());
    }
    auto put = [&](const SceneDraw& sd) {
      list_->SetGraphicsRoot32BitConstants(1, kDrawConstants, sd.k, 0);
      list_->IASetVertexBuffers(0, 1, &sd.view);
      if (sd.morph) list_->IASetVertexBuffers(1, 3, sd.more);
      list_->IASetIndexBuffer(&sd.index);
      if (sd.args != kNoArgs) drawCounted(*culled, sd.args);
      else list_->DrawIndexedInstanced(sd.count, 1, 0, 0, 0);
      drew("world draws");
    };
    // Those between poses, after the rest, with their own pipeline.
    auto putMorphs = [&](std::map<int, Com<ID3D12PipelineState>>& psos) {
      auto it = psos.find(s);
      if (it == psos.end()) return;
      bool set = false;
      for (const SceneDraw& sd : sceneDraws_) {
        if (!sd.morph) continue;
        if (!set) list_->SetPipelineState(it->second.Get()), set = true;
        put(sd);
      }
    };
    mark(list_.Get(), "scene collected");
    if (!swardSquares_.empty()) {
      sortSward(camCull, cam.position, slot);
      list_->SetPipelineState(worldPso_[s].Get());
    }
    // The instanced things' constants (detail.h; detail_vs, detail_prepass_vs).
    float dk[kDrawConstants] = {};
    {
      const Matrix id = MatrixIdentity();
      std::memcpy(dk, &id, sizeof(Matrix));
      dk[19] = gDetailReach;
      std::memcpy(dk + 20, &id, sizeof(Matrix));
    }
    auto putDetail = [&](const DetailDraw& g) {
      list_->SetGraphicsRoot32BitConstants(1, 4, g.lod, kLodConstant);
      list_->IASetVertexBuffers(0, 2, g.views);
      list_->IASetIndexBuffer(&g.index);
      if (g.args != kNoArgs) drawCounted(*culled, g.args, g.draws);
      else list_->DrawIndexedInstanced(g.indices, g.count, 0, 0, g.first);
      drew("detail draws");
    };
    // The grass: lit as smooth land (its own normals), the reach where it has
    // sunk away in the last constant. With the pre-pass, before the lit pass
    // (gGrassFirst): the land under a leaf then fails its depth-equal test,
    // so it isn't shaded only to be drawn over. Without it, after the world.
    const bool grassFirst = prepass && gGrassFirst;
    auto putGrass = [&] {
      if ((!grassDraws_.empty() || !swardSquares_.empty()) && grassPso_.count(s)) {
        list_->SetPipelineState(gGrassNew && swardPso_.count(s) ? swardPso_[s].Get() : grassPso_[s].Get());
        float gk[kDrawConstants] = {};
        const Matrix id = MatrixIdentity();
        std::memcpy(gk, &id, sizeof(Matrix));
        gk[17] = 1, gk[19] = gGrassReach;
        std::memcpy(gk + 20, &id, sizeof(Matrix));
        list_->SetGraphicsRoot32BitConstants(1, kDrawConstants, gk, 0);
        if (swardPso_.count(s)) drawSwardLists(slot);
        for (const GrassDraw& g : grassDraws_) {
          list_->IASetVertexBuffers(0, 2, g.views);
          list_->IASetIndexBuffer(&g.index);
          list_->DrawIndexedInstanced(g.verts, g.instances, 0, 0, 0);
          drew("grass draws");
          counting_.sceneDraws++, counting_.sceneTris += long(g.verts / 3) * long(g.instances);
        }
      }
    };
    if (prepass) {
      // Depth only, then the lit pass on it; the ghost (see-through) last,
      // as before, writing its depth.
      list_->SetPipelineState(prepassPso_[s].Get());
      list_->OMSetRenderTargets(0, nullptr, FALSE, &d);
      for (const SceneDraw& sd : sceneDraws_)
        if (!sd.ghost && !sd.morph) put(sd);
      putMorphs(morphPrepassPso_);
      if (detailPre) {
        list_->SetPipelineState(detailPrepassPso_[s].Get());
        list_->SetGraphicsRoot32BitConstants(1, kDrawConstants, dk, 0);
        for (const DetailDraw& g : detailDraws_)
          if (g.pre) putDetail(g);
      }
      // Contact shadows (contact_cs) from the depth just drawn, for the
      // lit pass to read (t15). (The grass isn't in the pre-pass: it reads
      // the ground's under it, which is where its shadows fall anyway.)
      const D3D12_RESOURCE_STATES depthWrite = D3D12_RESOURCE_STATE_DEPTH_WRITE;
      if (contact || behind) transition(depth_.Get(), depthWrite, kRest);
      if (behind) {
        const auto uav = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        transition(pyramid_.Get(), kRest, uav);
        const float kp[kPostK] = {float(w_), float(h_)};
        compute(list_.Get(), pyramidPso_.Get(), {depth_.Get()}, {pyramid_.Get()}, kp, 0, 0, kPyramidW / 16, kPyramidH / 16);
        transition(pyramid_.Get(), uav, kRest);
        culled = &cullSets_[2];
        cullBegin(*culled);
        CullView v = sceneView;
        cullHidden(v, MatrixMultiply(camGl, zToD3d()));
        const auto view = cullView(*culled, slot, v);
        sceneDraws_.swap(litDraws_), detailDraws_.swap(litDetail_);
        counting_.sceneTris -= cullDraws(*culled, slot, view, v, meshesAs, sceneDraws_);
        cullDetail(*culled, slot, view, v, patchesAs, detailDraws_);
        cullRun(*culled, slot);
        if (!culled->draws.empty()) counting_.sceneTris += culled->tris;
        mark(list_.Get(), "hidden things left out");
      }
      if (contact) {
        transition(contact_.Get(), kAllRead, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        const Vector3 cf = Vector3Normalize(Vector3Subtract(cam.target, cam.position));
        const Vector3 cr = Vector3Normalize(Vector3CrossProduct(cf, cam.up));
        const Vector3 cu = Vector3CrossProduct(cr, cf);
        const float tanY = std::tan(cam.fovy * 0.5f * DEG2RAD), tanX = tanY * float(w_) / float(h_);
        float kc[kPostK] = {1.0f / float(w_), 1.0f / float(h_), tanX, tanY,
                            float(depth.nearPlane), float(depth.farPlane), kContactPerMetre, kContactLeast,
                            Vector3DotProduct(dir, cr), Vector3DotProduct(dir, cu), Vector3DotProduct(dir, cf), kContactMost,
                            kContactFadeFrom, kContactFadeTo, float(taaFrame_ & 1023), kContactThickness};
        compute(list_.Get(), contactPso_.Get(), {depth_.Get()}, {contact_.Get()}, kc, w_, h_);
        transition(contact_.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, kAllRead);
      }
      if (contact || behind) {
        transition(depth_.Get(), kRest, depthWrite);
        // (compute() set the compute root signature; the graphics one stays,
        // but its tables are set again for good measure.)
        list_->SetGraphicsRootSignature(worldSig_.Get());
        list_->SetGraphicsRootConstantBufferView(0, cbAt + UINT64(kCbSlot) * kCascades);
        list_->SetGraphicsRootDescriptorTable(2, srv(kSrvShadow));
        list_->SetGraphicsRootDescriptorTable(3, srv(kSrvPlant));
      }
      list_->OMSetRenderTargets(3, t, FALSE, &d);
      if (grassFirst) putGrass();
      list_->SetPipelineState(worldEqPso_[s].Get());
      for (const SceneDraw& sd : sceneDraws_)
        if (!sd.ghost && !sd.morph) put(sd);
      putMorphs(morphEqPso_);
      list_->SetPipelineState(worldPso_[s].Get());
      for (const SceneDraw& sd : sceneDraws_)
        if (sd.ghost) put(sd);
    } else if (worldOpaquePso_.count(s)) {
      // (Unblended but the ghost, last, as with the pre-pass.)
      list_->SetPipelineState(worldOpaquePso_[s].Get());
      for (const SceneDraw& sd : sceneDraws_)
        if (!sd.ghost && !sd.morph) put(sd);
      putMorphs(morphPso_);
      list_->SetPipelineState(worldPso_[s].Get());
      for (const SceneDraw& sd : sceneDraws_)
        if (sd.ghost) put(sd);
    } else {
      for (const SceneDraw& sd : sceneDraws_)
        if (!sd.morph) put(sd);
      putMorphs(morphPso_);
    }
    sceneDraws_.clear();
    mark(list_.Get(), "world");
    if (!grassFirst) putGrass();
    grassDraws_.clear();
    mark(list_.Get(), "grass");
    // Incidental detail (core/detail.h), lit as the models in the soup are.
    // (Those in the pre-pass depth-equal over it; the rest, the small things
    // on the ground, as any opaque draw.)
    if (!detailDraws_.empty() && detailPso_.count(s)) {
      list_->SetGraphicsRoot32BitConstants(1, kDrawConstants, dk, 0);
      // (The plants by a shader of their own, plant_ps, once their textures are there.)
      const bool own = gPlantShader && cb.plants > 0.5f && plantPso_[s] && plantEqPso_[s];
      for (const bool pre : {true, false}) {
        for (const bool plants : {false, true}) {
          ID3D12PipelineState* const p = pre && detailPre ? (plants ? plantEqPso_ : detailEqPso_)[s].Get() : (plants ? plantPso_ : detailPso_)[s].Get();
          bool set = false;
          for (const DetailDraw& g : detailDraws_) {
            if (g.pre != pre || (own && g.plants) != plants) continue;
            if (!set) list_->SetPipelineState(p), set = true;
            putDetail(g);
            counting_.sceneDraws++;
            if (g.args == kNoArgs) counting_.sceneTris += long(g.indices / 3) * long(g.count);
          }
        }
      }
    }
    detailDraws_.clear();
    mark(list_.Get(), "detail");
    // The far trees' impostors, after the rest of the world.
    if (!impostorDraws_.empty() && impostorPso_.count(s)) {
      list_->SetPipelineState(impostorPso_[s].Get());
      float ik[kDrawConstants] = {};
      const Matrix id = MatrixIdentity();
      std::memcpy(ik, &id, sizeof(Matrix));
      std::memcpy(ik + 20, &id, sizeof(Matrix));
      list_->SetGraphicsRoot32BitConstants(1, kDrawConstants, ik, 0);
      for (const WaterDraw& d : impostorDraws_) {
        list_->SetGraphicsRoot32BitConstants(1, 4, d.lod, kLodConstant);
        list_->IASetVertexBuffers(0, 1, &d.view);
        list_->IASetIndexBuffer(&d.index);
        list_->DrawIndexedInstanced(d.count, 1, 0, 0, 0);
        counting_.sceneDraws++, counting_.sceneTris += d.count / 3;
      }
    }
    impostorDraws_.clear();
    mark(list_.Get(), "far trees");
    // The sky behind it all, on what the world left uncovered.
    list_->SetPipelineState(worldPso_[-s].Get());
    list_->SetGraphicsRootSignature(postSig_.Get());
    list_->SetGraphicsRoot32BitConstants(0, kPostK, k, 0);
    list_->SetGraphicsRootDescriptorTable(1, srv(kSrvSkyLut));
    list_->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    list_->DrawInstanced(3, 1, 0, 0);

    if (ms) {
      for (int i = 0; i < 3; i++) {
        ID3D12Resource* from = i == 0 ? target : i == 1 ? auxTarget : velTarget;
        ID3D12Resource* to = i == 0 ? scene_.Get() : i == 1 ? aux_.Get() : vel_.Get();
        transition(from, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_RESOLVE_SOURCE);
        transition(to, kRest, D3D12_RESOURCE_STATE_RESOLVE_DEST);
        list_->ResolveSubresource(to, 0, from, 0, i == 2 ? kVel : kHdr);
        transition(from, D3D12_RESOURCE_STATE_RESOLVE_SOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET);
        transition(to, D3D12_RESOURCE_STATE_RESOLVE_DEST, kRest);
      }
    } else {
      transition(aux_.Get(), D3D12_RESOURCE_STATE_RENDER_TARGET, kRest);
      transition(vel_.Get(), D3D12_RESOURCE_STATE_RENDER_TARGET, kRest);
    }
    // (The scene stays a render target for the water.)
    if (ms) transition(scene_.Get(), kRest, D3D12_RESOURCE_STATE_RENDER_TARGET);

    mark(list_.Get(), "sky");
    // 2a. The water (water_ps), over what's under it: copies of the scene
    // and its distances first, which it reads, then straight into both.
    // Before it, with the ground wet, the rain's puddles' reflections
    // (reflect_ps), from the same copies, into the scene's light.
    // (With wet ground mirroring, always: a trail's mud and a waterline
    // are wet in any weather.)
    const bool puddles = cb.mirrors[0] > 0.5f && (cb.weather[1] > 0.0f || cb.mirrors[2] > 0.5f);
    if (!waterDraws_.empty() || puddles) {
      const auto psr = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, rtS = D3D12_RESOURCE_STATE_RENDER_TARGET;
      const auto src = D3D12_RESOURCE_STATE_COPY_SOURCE, dst = D3D12_RESOURCE_STATE_COPY_DEST;
      transition(scene_.Get(), rtS, src);
      transition(sceneBelow_.Get(), psr, dst);
      list_->CopyResource(sceneBelow_.Get(), scene_.Get());
      transition(sceneBelow_.Get(), dst, psr);
      transition(scene_.Get(), src, rtS);
      transition(aux_.Get(), kRest, src);
      transition(auxBelow_.Get(), psr, dst);
      list_->CopyResource(auxBelow_.Get(), aux_.Get());
      transition(auxBelow_.Get(), dst, psr);
      transition(aux_.Get(), src, rtS);
      list_->SetPipelineState(waterPso_.Get());
      list_->SetGraphicsRootSignature(worldSig_.Get());
      list_->SetGraphicsRootConstantBufferView(0, cbAt + UINT64(kCbSlot) * kCascades);
      list_->SetGraphicsRootDescriptorTable(2, srv(kSrvShadow));
      list_->SetGraphicsRootDescriptorTable(3, srv(kSrvPlant));
      list_->SetGraphicsRootDescriptorTable(4, srv(kSrvWater));
      D3D12_VIEWPORT wvp{0, 0, float(w_), float(h_), 0, 1};
      D3D12_RECT wsc{0, 0, w_, h_};
      list_->RSSetViewports(1, &wvp);
      list_->RSSetScissorRects(1, &wsc);
      list_->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
      if (puddles) {
        list_->SetPipelineState(reflectPso_.Get());
        const Vector3 fwd = Vector3Normalize(Vector3Subtract(cam.target, cam.position));
        const Vector3 right = Vector3Normalize(Vector3CrossProduct(fwd, cam.up));
        const Vector3 up = Vector3CrossProduct(right, fwd);
        const float tanY = std::tan(cam.fovy * 0.5f * DEG2RAD), tanX = tanY * float(w_) / float(h_);
        float k[kDrawConstants] = {};
        put3(k, fwd);
        put3(k + 4, Vector3Scale(right, tanX));
        put3(k + 8, Vector3Scale(up, tanY));
        list_->SetGraphicsRoot32BitConstants(1, kDrawConstants, k, 0);
        D3D12_CPU_DESCRIPTOR_HANDLE st = rtv(kRtvScene);
        list_->OMSetRenderTargets(1, &st, FALSE, nullptr);
        list_->DrawInstanced(3, 1, 0, 0);
        list_->SetPipelineState(waterPso_.Get());
      }
      D3D12_CPU_DESCRIPTOR_HANDLE wt[2] = {rtv(kRtvScene), rtv(kRtvAux)};
      list_->OMSetRenderTargets(2, wt, FALSE, nullptr);
      // The streams near the rider, worked out (core/stream_sim.h): this
      // frame's surface, copied up. The waters don't hide each other (none
      // is in the depth), so they go in the order they mostly lie in: the
      // land's own, which leaves its streams out of the same square; these;
      // then the spray of its falls, over their pools. (kLodConstant: the
      // square's middle, half its size, and which of the three: 1, 2, 3.)
      // The lake last of all, as it was, covered a stream running down to it.
      // (Two such surfaces, one after the other in the same buffer: the
      // streams', and the wide rivers', on squares of their own.)
      const StreamSurface* flows[2] = {v.streams, v.rivers};
      constexpr size_t kVertRoom = kStreamVerts * sizeof(StreamVertex), kRoom = kVertRoom + kStreamIndices * sizeof(uint32_t);
      size_t firstVert[2] = {}, firstIndex[2] = {}, verts = 0, indices = 0;
      for (int f = 0; f < 2; f++) {
        if (flows[f] && (flows[f]->half <= 0 || verts + flows[f]->verts.size() > kStreamVerts || indices + flows[f]->index.size() > kStreamIndices))
          flows[f] = nullptr;  // (none near, or too big: the land's own, then)
        firstVert[f] = verts, firstIndex[f] = indices;
        if (flows[f]) verts += flows[f]->verts.size(), indices += flows[f]->index.size();
      }
      if (indices > 0) {
        Com<ID3D12Resource>& sb = streamVb_[slot_];
        if (!sb) {
          D3D12_HEAP_PROPERTIES up{};
          up.Type = D3D12_HEAP_TYPE_UPLOAD;
          D3D12_RESOURCE_DESC bd{};
          bd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
          bd.Width = kRoom;
          bd.Height = bd.DepthOrArraySize = bd.MipLevels = 1;
          bd.SampleDesc.Count = 1;
          bd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
          if (FAILED(device_->CreateCommittedResource(&up, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_GENERIC_READ, nullptr,
                                                      IID_PPV_ARGS(&sb))))
            sb.Reset();
        }
        uint8_t* dst = nullptr;
        D3D12_RANGE none{0, 0};
        if (sb && SUCCEEDED(sb->Map(0, &none, reinterpret_cast<void**>(&dst)))) {
          for (int f = 0; f < 2; f++) {
            if (!flows[f] || flows[f]->index.empty()) continue;
            std::memcpy(dst + firstVert[f] * sizeof(StreamVertex), flows[f]->verts.data(), flows[f]->verts.size() * sizeof(StreamVertex));
            std::memcpy(dst + kVertRoom + firstIndex[f] * sizeof(uint32_t), flows[f]->index.data(), flows[f]->index.size() * sizeof(uint32_t));
          }
          sb->Unmap(0, nullptr);
        } else {
          flows[0] = flows[1] = nullptr;  // (no memory: the land's own)
        }
      }
      const bool flowing = flows[0] || flows[1];
      auto landWater = [&](float which) {
        for (const WaterDraw& wd : waterDraws_) {
          float k[kDrawConstants] = {};
          std::memcpy(k, &wd.model, sizeof(Matrix));
          k[16] = 1;  // water
          std::memcpy(k + 20, &wd.model, sizeof(Matrix));
          if (flows[0]) k[kLodConstant] = flows[0]->x, k[kLodConstant + 1] = flows[0]->z, k[kLodConstant + 2] = flows[0]->half;
          if (flows[1]) k[17] = flows[1]->x, k[18] = flows[1]->z, k[19] = flows[1]->half;  // (smoothShade, ghost, drawPad: water_ps)
          if (flowing) k[kLodConstant + 3] = which;
          list_->SetGraphicsRoot32BitConstants(1, kDrawConstants, k, 0);
          list_->IASetVertexBuffers(0, 1, &wd.view);
          list_->IASetIndexBuffer(&wd.index);
          list_->DrawIndexedInstanced(wd.count, 1, 0, 0, 0);
          counting_.sceneDraws++, counting_.sceneTris += wd.count / 3;
        }
      };
      landWater(1);
      for (int f = 1; f >= 0; f--) {  // (the river first: a stream runs down into it)
        if (!flows[f] || flows[f]->index.empty()) continue;
        const StreamSurface& ss = *flows[f];
        float k[kDrawConstants] = {};
        const Matrix id = MatrixIdentity();
        std::memcpy(k, &id, sizeof(Matrix));
        k[16] = 1;
        std::memcpy(k + 20, &id, sizeof(Matrix));
        k[kLodConstant] = ss.x, k[kLodConstant + 1] = ss.z, k[kLodConstant + 2] = ss.half, k[kLodConstant + 3] = 2;
        list_->SetGraphicsRoot32BitConstants(1, kDrawConstants, k, 0);
        const D3D12_GPU_VIRTUAL_ADDRESS at = streamVb_[slot_]->GetGPUVirtualAddress();
        const D3D12_VERTEX_BUFFER_VIEW sv{at + firstVert[f] * sizeof(StreamVertex), UINT(ss.verts.size() * sizeof(StreamVertex)), UINT(sizeof(StreamVertex))};
        const D3D12_INDEX_BUFFER_VIEW si{at + kVertRoom + firstIndex[f] * sizeof(uint32_t), UINT(ss.index.size() * sizeof(uint32_t)), DXGI_FORMAT_R32_UINT};
        list_->IASetVertexBuffers(0, 1, &sv);
        list_->IASetIndexBuffer(&si);
        list_->DrawIndexedInstanced(UINT(ss.index.size()), 1, 0, 0, 0);
        counting_.sceneDraws++, counting_.sceneTris += long(ss.index.size() / 3);
      }
      if (flowing) landWater(3);
      transition(aux_.Get(), rtS, kRest);
      waterDraws_.clear();
    }

    mark(list_.Get(), "puddles, wet ground, water");
    // 2b. The particles (core/particles.h): dust, spray, mud and leaves,
    // furthest first, over the scene and the water, tested against the
    // scene's depth. (Not with multisampling: the depth is multisampled.)
    const int np = std::min(v.particleCount, kMaxParticles);
    if (np > 0 && v.particles && particlePso_ && !ms) {
      Com<ID3D12Resource>& pb = particleVb_[slot_];
      if (!pb) {
        D3D12_HEAP_PROPERTIES up{};
        up.Type = D3D12_HEAP_TYPE_UPLOAD;
        D3D12_RESOURCE_DESC bd{};
        bd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        bd.Width = UINT64(kMaxParticles) * sizeof(ParticleInstance);
        bd.Height = bd.DepthOrArraySize = bd.MipLevels = 1;
        bd.SampleDesc.Count = 1;
        bd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        if (FAILED(device_->CreateCommittedResource(&up, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_GENERIC_READ, nullptr,
                                                    IID_PPV_ARGS(&pb))))
          pb.Reset();
      }
      void* dst = nullptr;
      D3D12_RANGE none{0, 0};
      if (pb && SUCCEEDED(pb->Map(0, &none, &dst))) {
        std::memcpy(dst, v.particles, size_t(np) * sizeof(ParticleInstance));
        pb->Unmap(0, nullptr);
        list_->SetPipelineState(particlePso_.Get());
        list_->SetGraphicsRootSignature(worldSig_.Get());
        list_->SetGraphicsRootConstantBufferView(0, cbAt + UINT64(kCbSlot) * kCascades);
        list_->SetGraphicsRootDescriptorTable(2, srv(kSrvShadow));
        list_->SetGraphicsRootDescriptorTable(3, srv(kSrvPlant));
        float pk[kDrawConstants] = {};
        const Matrix id = MatrixIdentity();
        std::memcpy(pk, &id, sizeof(Matrix));
        std::memcpy(pk + 20, &id, sizeof(Matrix));
        list_->SetGraphicsRoot32BitConstants(1, kDrawConstants, pk, 0);
        D3D12_VIEWPORT pvp{0, 0, float(w_), float(h_), 0, 1};
        D3D12_RECT psc{0, 0, w_, h_};
        list_->RSSetViewports(1, &pvp);
        list_->RSSetScissorRects(1, &psc);
        D3D12_CPU_DESCRIPTOR_HANDLE pt = rtv(kRtvScene);
        D3D12_CPU_DESCRIPTOR_HANDLE pd = dsv(kDsvDepth);
        list_->OMSetRenderTargets(1, &pt, FALSE, &pd);
        list_->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        D3D12_VERTEX_BUFFER_VIEW pv{pb->GetGPUVirtualAddress(), UINT(np * sizeof(ParticleInstance)), UINT(sizeof(ParticleInstance))};
        list_->IASetVertexBuffers(0, 1, &pv);
        list_->DrawInstanced(6, UINT(np), 0, 0);
        counting_.sceneDraws++, counting_.sceneTris += long(np) * 2;
      }
    }

    mark(list_.Get(), "particles");
    // 2c. The volumetric fog's cells (froxel_ps), from the shadow maps
    // and the weather; summed on the compute queue (3c) for the resolve.
    if (fog) {
      transition(froxIn_.Get(), kRest, D3D12_RESOURCE_STATE_RENDER_TARGET);
      list_->SetPipelineState(froxelPso_.Get());
      list_->SetGraphicsRootSignature(worldSig_.Get());
      list_->SetGraphicsRootConstantBufferView(0, cbAt + UINT64(kCbSlot) * kCascades);
      list_->SetGraphicsRootDescriptorTable(2, srv(kSrvShadow));
      list_->SetGraphicsRootDescriptorTable(3, srv(kSrvPlant));
      list_->SetGraphicsRootDescriptorTable(4, srv(kSrvShafts));
      const Vector3 fwd = Vector3Normalize(Vector3Subtract(cam.target, cam.position));
      const Vector3 right = Vector3Normalize(Vector3CrossProduct(fwd, cam.up));
      const Vector3 up = Vector3CrossProduct(right, fwd);
      const float tanY = std::tan(cam.fovy * 0.5f * DEG2RAD), tanX = tanY * float(w_) / float(h_);
      float k[kDrawConstants] = {};
      put3(k, fwd);
      put3(k + 4, Vector3Scale(right, tanX));
      put3(k + 8, Vector3Scale(up, tanY));
      // (The reach; the beams' haze and strength, as the shafts' (none
      // while they'd be off); where in its slice each cell is read this
      // frame, the antialiasing evening out the steps.)
      k[12] = kFroxReach;
      k[13] = (kShaftHaze + kShaftLowHaze * (1.0f - std::clamp(dir.y / 0.34f, 0.0f, 1.0f))) * std::max(0.1f, light.haze);
      k[14] = 0.0f;  // (the beams are shafts_ps's, per pixel: in the grid they blurred to a glow)
      k[15] = halton(taaFrame_ % 16 + 1, 2);
      list_->SetGraphicsRoot32BitConstants(1, kDrawConstants, k, 0);
      D3D12_VIEWPORT fvp{0, 0, float(kFroxW), float(kFroxH * kFroxD), 0, 1};
      D3D12_RECT fsc{0, 0, kFroxW, kFroxH * kFroxD};
      list_->RSSetViewports(1, &fvp);
      list_->RSSetScissorRects(1, &fsc);
      D3D12_CPU_DESCRIPTOR_HANDLE ft = rtv(kRtvFroxel);
      list_->OMSetRenderTargets(1, &ft, FALSE, nullptr);
      list_->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
      list_->DrawInstanced(3, 1, 0, 0);
      transition(froxIn_.Get(), D3D12_RESOURCE_STATE_RENDER_TARGET, kRest);
    }
    mark(list_.Get(), "fog cells");
    // 2c. The light shafts (shafts_ps), at half size, from the distances
    // and the shadow maps; the resolve adds them to the scene.
    if (shafts) {
      const auto psr = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, rtS = D3D12_RESOURCE_STATE_RENDER_TARGET;
      transition(aux_.Get(), kRest, psr);
      transition(shafts_.Get(), kRest, rtS);
      const int sw = std::max(1, w_ / 2), sh = std::max(1, h_ / 2);
      list_->SetPipelineState(shaftsPso_.Get());
      list_->SetGraphicsRootSignature(worldSig_.Get());
      list_->SetGraphicsRootConstantBufferView(0, cbAt + UINT64(kCbSlot) * kCascades);
      list_->SetGraphicsRootDescriptorTable(2, srv(kSrvShadow));
      list_->SetGraphicsRootDescriptorTable(3, srv(kSrvPlant));
      list_->SetGraphicsRootDescriptorTable(4, srv(kSrvShafts));
      const Vector3 fwd = Vector3Normalize(Vector3Subtract(cam.target, cam.position));
      const Vector3 right = Vector3Normalize(Vector3CrossProduct(fwd, cam.up));
      const Vector3 up = Vector3CrossProduct(right, fwd);
      const float tanY = std::tan(cam.fovy * 0.5f * DEG2RAD), tanX = tanY * float(w_) / float(h_);
      float k[kDrawConstants] = {};
      put3(k, fwd);
      put3(k + 4, Vector3Scale(right, tanX));
      put3(k + 8, Vector3Scale(up, tanY));
      // (The reach; the haze's density, thin: a fair day's beams faint,
      // the mist's strong; the strength.)
      k[12] = kShaftReach, k[13] = (kShaftHaze + kShaftLowHaze * (1.0f - std::clamp(dir.y / 0.34f, 0.0f, 1.0f))) * std::max(0.1f, light.haze), k[14] = shaftStrength(dir.y);
      list_->SetGraphicsRoot32BitConstants(1, kDrawConstants, k, 0);
      D3D12_VIEWPORT svp{0, 0, float(sw), float(sh), 0, 1};
      D3D12_RECT ssc{0, 0, sw, sh};
      list_->RSSetViewports(1, &svp);
      list_->RSSetScissorRects(1, &ssc);
      D3D12_CPU_DESCRIPTOR_HANDLE st = rtv(kRtvShafts);
      list_->OMSetRenderTargets(1, &st, FALSE, nullptr);
      list_->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
      list_->DrawInstanced(3, 1, 0, 0);
      transition(shafts_.Get(), rtS, kRest);
      transition(aux_.Get(), psr, kRest);
    }
  }

  stamp(3);

  // 2d. The 2D, into this frame's overlay for the composite.
  const int f = slot;
  const bool hasUi = !ui2d::vertices().empty();
  if (hasUi) {
    const auto rt = D3D12_RESOURCE_STATE_RENDER_TARGET;
    transition(overlay_[f].Get(), kRest, rt);
    const float clear[4] = {0, 0, 0, 0};
    list_->ClearRenderTargetView(rtv(kRtvOverlay + f), clear, 0, nullptr);
    bool drew = false;
    if (!drawUi(slot, err, &drew)) return false;
    (void)drew;
    transition(overlay_[f].Get(), rt, kRest);
  }
  stamp(4);
  transition(scene_.Get(), D3D12_RESOURCE_STATE_RENDER_TARGET, kRest);

  // The passes after the scene: on the compute queue, once the main queue
  // has drawn the scene (async), or after it in the main list.
  ID3D12GraphicsCommandList* pl = list_.Get();
  uint64_t mainDone = 0;  // the main queue's last value for this frame
  auto submitMain = [&]() -> bool {
    TRY(list_->Close(), "CommandList::Close");
    ID3D12CommandList* l[] = {list_.Get()};
    queue_->ExecuteCommandLists(1, l);
    mainDone = ++fenceValue_;
    queue_->Signal(fence_.Get(), mainDone);
    return true;
  };
  // The compute list so far to the compute queue; the fence's value after it.
  auto submitCompute = [&](uint64_t* value, bool more) -> bool {
    TRY(computeList_->Close(), "CommandList::Close (compute)");
    ID3D12CommandList* l[] = {computeList_.Get()};
    computeQueue_->ExecuteCommandLists(1, l);
    *value = ++computeValue_;
    computeQueue_->Signal(computeFence_.Get(), *value);
    if (more) {  // (a list may be reset as soon as it is submitted, onto the same allocator)
      TRY(computeList_->Reset(computeAlloc_[slot].Get(), nullptr), "CommandList::Reset (compute)");
      ID3D12DescriptorHeap* h[] = {srvHeap_.Get()};
      computeList_->SetDescriptorHeaps(1, h);
    }
    return true;
  };
  if (async) {
    if (!submitMain()) return false;
    computeQueue_->Wait(fence_.Get(), mainDone);
    TRY(computeAlloc_[slot]->Reset(), "CommandAllocator::Reset (compute)");
    TRY(computeList_->Reset(computeAlloc_[slot].Get(), nullptr), "CommandList::Reset (compute)");
    pl = computeList_.Get();
    pl->SetDescriptorHeaps(1, heaps);
  }
  stampsAsync_[slot] = async;
  stampOn(pl, 5);
  const auto uav = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
  // A pass writing r: from rest to written and back.
  auto toUav = [&](ID3D12Resource* r, D3D12_RESOURCE_STATES rest) { barrier(pl, r, rest, uav); };
  auto fromUav = [&](ID3D12Resource* r, D3D12_RESOURCE_STATES rest) { barrier(pl, r, uav, rest); };

  // 3. Ambient occlusion: worked out at half size from the distances and
  // smoothed; then the resolve: the sky's share of the light it shuts out
  // taken off, and temporal antialiasing (this frame into the history,
  // which is the scene for everything after).
  const int aoW = std::max(1, w_ / 2), aoH = std::max(1, h_ / 2);
  {
    const float tanY = std::tan(cam.fovy * 0.5f * DEG2RAD), tanX = tanY * float(w_) / float(h_);
    float k[kPostK] = {1.0f / float(w_), 1.0f / float(h_), tanX, tanY,
                   kAoRadius, kAoFadeFrom, kAoFadeTo, float(h_) / (2.0f * tanY),
                   float(aoW), float(aoH)};
    if (ambientOcclusion) {
      toUav(ao_.Get(), kRest);
      compute(pl, aoPso_.Get(), {aux_.Get()}, {ao_.Get()}, k, aoW, aoH);
      fromUav(ao_.Get(), kRest);
      float kb[kPostK] = {0, 0, float(aoW), float(aoH)};
      toUav(aoBlur_.Get(), kRest);
      compute(pl, aoBlurPso_.Get(), {ao_.Get()}, {aoBlur_.Get()}, kb, aoW, aoH);
      fromUav(aoBlur_.Get(), kRest);
    }
  }
  // 3b. Bounced light (gi_cs): at quarter size, from the distances and the
  // scene's light as drawn, smoothed; the resolve applies it to the shade
  // light as the occlusion is. By day only (at night there's little to bounce).
  const int giW = std::max(1, w_ / 4), giH = std::max(1, h_ / 4);
  const bool gi = globalIllumination && giPso_ && !night;
  if (gi) {
    const float tanY = std::tan(cam.fovy * 0.5f * DEG2RAD), tanX = tanY * float(w_) / float(h_);
    const Vector3 fwd = Vector3Normalize(Vector3Subtract(cam.target, cam.position));
    const Vector3 right = Vector3Normalize(Vector3CrossProduct(fwd, cam.up));
    const Vector3 up = Vector3CrossProduct(right, fwd);
    float k[kPostK] = {1.0f / float(w_), 1.0f / float(h_), tanX, tanY,
                       kGiRadius, kGiFadeFrom, kGiFadeTo, float(h_) / (2.0f * tanY),
                       float(giW), float(giH), kGiThickness, kGiStrength,
                       right.y, up.y, fwd.y, 0.0f};
    std::memcpy(k + 16, cb.skyColor, sizeof(float) * 3);
    std::memcpy(k + 20, cb.groundColor, sizeof(float) * 3);
    std::memcpy(k + 24, cb.skySide, sizeof(float) * 3);
    // (The sun's bearing in the camera's frame, as the normals are.)
    const Vector3 bearing = Vector3Normalize({dir.x, 0, dir.z});
    put3(k + 28, {Vector3DotProduct(right, bearing), Vector3DotProduct(up, bearing), Vector3DotProduct(fwd, bearing)});
    // (Where the camera is in the sky field, in the shade's light it corrects.)
    if (cb.skyField[3] > 0.5f) {
      const uint32_t two[8] = {twoHalves(right.x, right.y), twoHalves(right.z, up.x), twoHalves(up.y, up.z),
                               twoHalves(cam.position.x - cb.skyField[0], cam.position.z - cb.skyField[2]),
                               twoHalves(cam.position.y - cb.skyField[1], kCanopyFar - kCanopyNear), twoHalves(cb.canopyAt[2], 1.0f), 0, 0};
      std::memcpy(k + 32, two, sizeof two);
    }
    toUav(gi_.Get(), kRest);
    toUav(giDist_.Get(), kRest);
    compute(pl, giPso_.Get(), {aux_.Get(), scene_.Get(), skyGrid_[0].Get(), skyGrid_[1].Get(), skyLandNow_.Get()}, {gi_.Get(), giDist_.Get()}, k, giW, giH);
    fromUav(gi_.Get(), kRest);
    fromUav(giDist_.Get(), kRest);
    float kb[kPostK] = {0, 0, float(giW), float(giH)};
    toUav(giBlur_.Get(), kRest);
    compute(pl, giBlurPso_.Get(), {gi_.Get(), giDist_.Get()}, {giBlur_.Get()}, kb, giW, giH);
    fromUav(giBlur_.Get(), kRest);
  }
  // 3c. The volumetric fog's cells summed from the camera out (froxel_cs),
  // a thread per column of the grid.
  if (fog) {
    // (A cut, or the fog just on: this frame's cells alone.)
    const bool fresh = taaFresh || !froxValid_;
    float kf[kPostK] = {kFroxReach, fresh ? 1.0f : kFroxShare};
    put3(kf + 4, cam.position);
    const Vector3 fwd = Vector3Normalize(Vector3Subtract(cam.target, cam.position));
    const Vector3 right = Vector3Normalize(Vector3CrossProduct(fwd, cam.up));
    const Vector3 up = Vector3CrossProduct(right, fwd);
    const float tanY = std::tan(cam.fovy * 0.5f * DEG2RAD), tanX = tanY * float(w_) / float(h_);
    put3(kf + 8, fwd);
    put3(kf + 12, Vector3Scale(right, tanX));
    put3(kf + 16, Vector3Scale(up, tanY));
    put3(kf + 20, froxCam_);
    const Matrix prevVp = froxVp_;
    std::memcpy(kf + 24, &prevVp, sizeof prevVp);
    const int now = 1 - froxAt_;
    toUav(froxSum_.Get(), kRest);
    toUav(froxHist_[now].Get(), kRest);
    compute(pl, froxelSumPso_.Get(), {froxIn_.Get(), froxHist_[froxAt_].Get()}, {froxSum_.Get(), froxHist_[now].Get()}, kf,
            kFroxW, kFroxH);
    fromUav(froxSum_.Get(), kRest);
    fromUav(froxHist_[now].Get(), kRest);
    froxAt_ = now;
  }
  // (This frame's camera, for the next frame's fog.)
  froxValid_ = fog;
  froxCam_ = cam.position;
  froxVp_ = cb.viewProj;
  const int from = historyIdx_, to = 1 - historyIdx_;
  // Where the sky was last frame, by the camera's turn (it writes no
  // motion): last frame's view and projection times the inverse of this
  // one's (rows, as the shaders' dot products take them).
  const Matrix reproj = MatrixMultiply(MatrixInvert(cb.viewProj), cb.prevViewProj);
  taaAge_ = taaFresh ? 0 : taaAge_ + 1;
  if (upscaling()) {
    float kt[kPostK] = {1.0f / float(postW_), 1.0f / float(postH_), kUpStill, taaFresh ? 1.0f : 0.0f,
                    ambientOcclusion ? kAoPower : 0.0f, (fog ? 2.0f : 0.0f) + (shafts ? 1.0f : 0.0f), float(aoW), float(aoH),
                    gi ? 1.0f : 0.0f, fog ? kFroxReach : 0.0f, float(giW), float(giH),
                    float(w_), float(h_), cb.jitter[0] * 0.5f * float(w_), -cb.jitter[1] * 0.5f * float(h_),
                    kUpMoving, kUpClipStill, kUpClipMoving, 1.0f / float(taaAge_ + 1)};
    std::memcpy(kt + 20, &reproj, sizeof reproj);
    toUav(history_[to].Get(), kRest);
    compute(pl, upscalePso_.Get(), {scene_.Get(), history_[from].Get(), vel_.Get(), aux_.Get(), aoBlur_.Get(), shafts_.Get(),
                                         giBlur_.Get(), giDist_.Get(), froxSum_.Get()},
            {history_[to].Get()}, kt, postW_, postH_, (postW_ + 15) / 16, (postH_ + 15) / 16);  // (its groups are 16 x 16)
    fromUav(history_[to].Get(), kRest);
  } else {
    float kt[kPostK] = {1.0f / float(w_), 1.0f / float(h_), kTaaWeight, taaFresh ? 1.0f : 0.0f,
                    ambientOcclusion ? kAoPower : 0.0f, (fog ? 2.0f : 0.0f) + (shafts ? 1.0f : 0.0f), float(aoW), float(aoH),
                    gi ? 1.0f : 0.0f, fog ? kFroxReach : 0.0f, float(giW), float(giH)};
    toUav(history_[to].Get(), kRest);
    compute(pl, resolvePso_.Get(), {scene_.Get(), history_[from].Get(), vel_.Get(), aux_.Get(), aoBlur_.Get(), shafts_.Get(),
                                         giBlur_.Get(), giDist_.Get(), froxSum_.Get()},
            {history_[to].Get()}, kt, w_, h_);
    fromUav(history_[to].Get(), kRest);
  }
  historyIdx_ = to;
  taaFresh_ = false;
  ID3D12Resource* resolved = history_[to].Get();
  // 3c. Motion blur (mblur_cs), from the sharp history into its own target,
  // before the next frame may overwrite the motion target. Not on a cut
  // (no motion), nor in a shot list's stills (a still camera has none).
  if (motionBlur && mblurPso_ && !taaFresh) {
    float k[kPostK] = {1.0f / float(postW_), 1.0f / float(postH_), kShutter, kBlurLongest * float(postH_) / 1080.0f,
                       float(kBlurSamples), float(w_), float(h_)};
    std::memcpy(k + 16, &reproj, sizeof reproj);
    toUav(blurred_.Get(), kRest);
    compute(pl, mblurPso_.Get(), {resolved, vel_.Get()}, {blurred_.Get()}, k, postW_, postH_);
    fromUav(blurred_.Get(), kRest);
    resolved = blurred_.Get();
  }
  stampOn(pl, 6);
  // The next frame's scene may start now (it overwrites the scene, aux and
  // motion targets this read).
  if (async && !submitCompute(&resolveDone_, true)) return false;

  auto texel = [](ID3D12Resource* r, float* k) {
    const D3D12_RESOURCE_DESC d = r->GetDesc();
    k[0] = 1.0f / float(d.Width), k[1] = 1.0f / float(d.Height);
  };
  auto dims = [](ID3D12Resource* r, int* w, int* h) {
    const D3D12_RESOURCE_DESC d = r->GetDesc();
    *w = int(d.Width), *h = int(d.Height);
  };
  // 4a. Bloom: the scene down a chain of half-size levels, then back up,
  // each level blending in the wider glow below it.
  for (int i = 0; i < kBloomLevels; i++) {
    ID3D12Resource* src = i == 0 ? resolved : bloom_[i - 1].Get();
    float k[kPostK] = {};
    texel(src, k);
    k[2] = i == 0 ? 1.0f : 0.0f;
    texel(bloom_[i].Get(), k + 8);
    int bw, bh;
    dims(bloom_[i].Get(), &bw, &bh);
    toUav(bloom_[i].Get(), kRest);
    compute(pl, bloomDownPso_.Get(), {src}, {bloom_[i].Get()}, k, bw, bh);
    fromUav(bloom_[i].Get(), kRest);
  }
  // 4b. The exposure, from the smallest level, moving from last frame's
  // towards what this one wants.
  {
    const float dt = v.time - lastTime_;
    const bool snap = exposureFresh_ || !(dt >= 0.0f && dt < 2.0f);
    const float adapt = snap ? 1.0f : 1.0f - std::exp(-dt * kExposureSpeed);
    // (Under a shower's clouds, aimed lower: a storm photographed is kept
    // dark, not lifted to a mid grey, which washed the dark cells out to
    // an even grey on the Xbox, e4b4463.)
    const float key = kExposureKey * (cloudsDrawn ? 1.0f - 0.45f * look.rain : 1.0f);
    float k[kPostK] = {adapt, key, kExposureMin, night ? kExposureMaxNight : kExposureMaxDay, kExposurePower};
    const int eFrom = exposureIdx_, eTo = 1 - exposureIdx_;
    toUav(exposure_[eTo].Get(), kRest);
    compute(pl, exposurePso_.Get(), {bloom_[kBloomLevels - 1].Get(), exposure_[eFrom].Get()}, {exposure_[eTo].Get()}, k,
            1, 1, 1, 1);
    fromUav(exposure_[eTo].Get(), kRest);
    exposureIdx_ = eTo;
    exposureFresh_ = false;
    lastTime_ = v.time;
  }
  for (int i = kBloomLevels - 2; i >= 0; i--) {
    ID3D12Resource* src = i + 1 == kBloomLevels - 1 ? bloom_[i + 1].Get() : bloomUp_[i + 1].Get();
    float k[kPostK] = {};
    texel(src, k);
    k[2] = kBloomScatter;
    texel(bloomUp_[i].Get(), k + 8);
    int bw, bh;
    dims(bloomUp_[i].Get(), &bw, &bh);
    toUav(bloomUp_[i].Get(), kRest);
    compute(pl, bloomUpPso_.Get(), {src, bloom_[i].Get()}, {bloomUp_[i].Get()}, k, bw, bh);
    fromUav(bloomUp_[i].Get(), kRest);
  }

  // 4c. Blur at half resolution, across then down; not with the lens off.
  if (lens.radius > 0.05f) {
    const float radius = lens.radius * float(postH_) / 1080.0f;  // full-res pixels
    int hw, hh;
    dims(halfA_.Get(), &hw, &hh);
    float k[kPostK] = {radius / 6.0f / float(postW_), 0};
    texel(halfA_.Get(), k + 8);
    toUav(halfA_.Get(), kRest);
    compute(pl, blurPso_.Get(), {resolved}, {halfA_.Get()}, k, hw, hh);
    fromUav(halfA_.Get(), kRest);
    float k2[kPostK] = {0, radius / 6.0f / float(postH_)};
    texel(halfB_.Get(), k2 + 8);
    toUav(halfB_.Get(), kRest);
    compute(pl, blurPso_.Get(), {halfA_.Get()}, {halfB_.Get()}, k2, hw, hh);
    fromUav(halfB_.Get(), kRest);
  }
  stampOn(pl, 7);

  // 5. The composite, at the output's size, with the 2D over it.
  {
    float band = lens.radius > 0.05f ? lens.bandHalf : 2.0f;  // no blur: all of the frame sharp
    bool showBadge = badge && badge[3] > 0;
    // The grade's tints: the sky's and the sun's colours at the same brightness.
    auto tint = [](Vector3 c) {
      const float l = std::max(0.299f * c.x + 0.587f * c.y + 0.114f * c.z, 1e-3f);
      return Vector3{std::clamp(c.x / l, 0.6f, 1.5f), std::clamp(c.y / l, 0.6f, 1.5f), std::clamp(c.z / l, 0.6f, 1.5f)};
    };
    const Vector3 shadeTint = tint(light.skyColor), lightTint = tint(light.sunColor);
    float k[kPostK] = {1.0f / float(postW_), 1.0f / float(postH_), lens.focusY, band,
                   lens.fade, showBadge ? std::max(16.0f, 28.0f * float(outH_) / 1080.0f) : 0.0f, kBloomAmount,
                   taaFresh ? 1.0f : 0.0f,  // FXAA only where there's no history to smooth the edges
                   showBadge ? badge[0] : 0, showBadge ? badge[1] : 0, showBadge ? badge[2] : 0,
                   upscaling() ? kUpSharpen : kTaaSharpen,
                   shadeTint.x, shadeTint.y, shadeTint.z, kGrade,
                   lightTint.x, lightTint.y, lightTint.z, 0,
                   1.0f / float(outW_), 1.0f / float(outH_), hasUi ? 1.0f : 0.0f, gToneFilm ? 1.0f : 0.0f};
    // The falling rain (composite_cs): the camera's frame (xa, xb, xc), how
    // hard it rains, the time, the wind's slant, and the light the drops
    // catch (xd: mostly the sky's, a little of the sun's).
    if (rain > 0 && !night) {
      const Vector3 fwd = Vector3Normalize(Vector3Subtract(cam.target, cam.position));
      const Vector3 right = Vector3Normalize(Vector3CrossProduct(fwd, cam.up));
      const Vector3 up = Vector3CrossProduct(right, fwd);
      const float tanY = std::tan(cam.fovy * 0.5f * DEG2RAD), tanX = tanY * float(outW_) / float(outH_);
      put3(k + 24, fwd);
      k[27] = rain;
      put3(k + 28, Vector3Scale(right, tanX));
      k[31] = v.time;
      put3(k + 32, Vector3Scale(up, tanY));
      k[35] = 0.14f;
      if (gOneWind) {
        // (The one wind, as it is where the camera is: the drops, falling
        // at some 7 m/s, carried by what of it goes across the view, not all
        // of a gust reaching them before they are down.)
        const Vector2 w = windSpeeds(v.wind, v.windMap, cam.position.x, cam.position.z, v.time);
        const float across = std::atan2(fwd.z, fwd.x);
        k[35] = std::clamp((v.wind.toward.y * std::cos(across) - v.wind.toward.x * std::sin(across)) * 0.5f * (w.x + w.y) / 7, -0.6f, 0.6f);
      }
      put3(k + 36, Vector3Add(Vector3Scale(light.skyColor, 1.6f), Vector3Scale(light.sunColor, 0.25f)));
    }
    const auto cs = D3D12_RESOURCE_STATE_COPY_SOURCE;
    toUav(output_[f].Get(), cs);
    compute(pl, compPso_.Get(),
            {resolved, halfB_.Get(), bloomUp_[0].Get(), exposure_[exposureIdx_].Get(), overlay_[f].Get()},
            {output_[f].Get()}, k, outW_, outH_);
    fromUav(output_[f].Get(), cs);
  }
  stampOn(pl, 8);
  // The present queue starts once the composite is done.
  if (async) {
    uint64_t postDone = 0;
    if (!submitCompute(&postDone, false)) return false;
    presentQueue_->Wait(computeFence_.Get(), postDone);
  } else {
    if (!submitMain()) return false;
    presentQueue_->Wait(fence_.Get(), mainDone);
  }

  // 6. The present queue: the output to the swap chain (and read back for
  // a shot), the timestamps resolved, and Present.
  TRY(presentAlloc_[slot]->Reset(), "CommandAllocator::Reset (present)");
  TRY(presentList_->Reset(presentAlloc_[slot].Get(), nullptr), "CommandList::Reset (present)");
  ID3D12GraphicsCommandList* ql = presentList_.Get();
  stampOn(ql, 9);
  Com<ID3D12Resource> backBuffer;
  if (swap_) {
    TRY(swap_->GetBuffer(swap_->GetCurrentBackBufferIndex(), IID_PPV_ARGS(&backBuffer)), "GetBuffer");
    barrier(ql, backBuffer.Get(), D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_COPY_DEST);
    ql->CopyResource(backBuffer.Get(), output_[f].Get());
    barrier(ql, backBuffer.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PRESENT);
  }
  D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp{};
  if (!shotPath.empty()) {
    D3D12_RESOURCE_DESC od = output_[f]->GetDesc();
    device_->GetCopyableFootprints(&od, 0, 1, 0, &fp, nullptr, nullptr, nullptr);
    D3D12_TEXTURE_COPY_LOCATION dst{}, src{};
    dst.pResource = readback_.Get();
    dst.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
    dst.PlacedFootprint = fp;
    src.pResource = output_[f].Get();
    src.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
    ql->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
  }
  stampOn(ql, 10);
  if (stamps_) {
    ql->ResolveQueryData(stamps_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, UINT(kStamps * slot), kStamps, stampsBack_.Get(),
                         sizeof(uint64_t) * kStamps * slot);
    stampsPending_[slot] = true;
  }
  TRY(presentList_->Close(), "CommandList::Close (present)");
  {
    ID3D12CommandList* l[] = {presentList_.Get()};
    presentQueue_->ExecuteCommandLists(1, l);
  }
  waitFrom = std::chrono::steady_clock::now();
  if (swap_) TRY(swap_->Present(UINT(std::clamp(presentInterval, 0, 4)), 0), "Present");
  waited += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - waitFrom).count();
  waitMs_ += (float(waited) - waitMs_) * 0.1f;
  lastWaitMs_ = float(waited);
  frameFence_[slot] = ++presentValue_;
  presentQueue_->Signal(presentFence_.Get(), frameFence_[slot]);
  srvSetFence_[srvSet_] = frameFence_[slot];
  mainFrameFence_[slot] = mainDone;
  recording_ = false;
  {
    // (Meshes are drawn on the main queue alone.)
    std::lock_guard<std::mutex> l(meshM_);
    for (Dead& d : dead_)
      if (d.after == kPendingFence) d.after = mainDone;
  }
  if (backFence_ == kPendingFence) backFence_ = mainDone;
  slot_ = (slot + 1) % kFrames;
  TRY(device_->GetDeviceRemovedReason(), "the GPU device was removed");
  if (!shotPath.empty()) waitIdle();  // the readback below needs this frame finished

  if (!shotPath.empty()) {
    void* data = nullptr;
    D3D12_RANGE range{0, SIZE_T(fp.Footprint.RowPitch) * SIZE_T(outH_)};
    TRY(readback_->Map(0, &range, &data), "Map (readback)");
    std::vector<uint8_t> rgba(size_t(outW_) * size_t(outH_) * 4);
    for (int y = 0; y < outH_; y++)
      std::memcpy(&rgba[size_t(y) * size_t(outW_) * 4], static_cast<const uint8_t*>(data) + size_t(y) * fp.Footprint.RowPitch,
                  size_t(outW_) * 4);
    D3D12_RANGE none{0, 0};
    readback_->Unmap(0, &none);
    // A .jpg (the ride's picture for the phone: a fraction of the PNG's size), else a PNG.
    const bool jpg = shotPath.size() > 4 && shotPath.compare(shotPath.size() - 4, 4, ".jpg") == 0;
    if (jpg) {
      for (size_t i = 3; i < rgba.size(); i += 4) rgba[i] = 255;
    }
    const int w = outW_, h = outH_, q = std::clamp(jpegQuality, 1, 100);
    auto write = [w, h, q, jpg](const std::string& path, const std::vector<uint8_t>& px) {
      return jpg ? stbi_write_jpg(path.c_str(), w, h, 4, px.data(), q) != 0
                 : stbi_write_png(path.c_str(), w, h, 4, px.data(), w * 4) != 0;
    };
    if (shotsInBackground) {
      if (!finishShots(err)) return false;  // (one at a time: the last is long done by the next)
      shotWriter_ = std::thread([this, write, shotPath, px = std::move(rgba)] {
        const std::string part = shotPath + ".part";
        std::remove(shotPath.c_str());
        if (!write(part, px) || std::rename(part.c_str(), shotPath.c_str()) != 0) {
          std::lock_guard<std::mutex> l(shotM_);
          shotError_ = "couldn't write " + shotPath;
        }
      });
    } else if (!write(shotPath, rgba)) {
      if (err) *err = "couldn't write " + shotPath;
      return false;
    }
  }
  return true;
}

bool Renderer::ready() const {
  auto done = [](const auto& job) { return !job.valid() || job.wait_for(std::chrono::seconds(0)) == std::future_status::ready; };
  return done(pipelineJob_) && materialsAsked_ && done(materialJob_);
}

bool Renderer::finishLoading(std::string* err) {
  if (!finishPipelines(err)) return false;
  if (!materialsAsked_ || materialJob_.valid()) finishMaterials(nullptr);  // (without them, plain colours)
  return true;
}

// The 2D alone, straight to the screen: its own pipeline, the overlay and
// the present queue's copy of it, none of what the world needs.
bool Renderer::flatFrame(std::string* err) {
  if (!output_[0]) {
    if (err) *err = "no size yet";
    return false;
  }
  const int slot = slot_;
  waitOn(presentFence_.Get(), frameFence_[slot]);
  readStamps(slot);
  readCull(slot);
  releaseDead(false);
  TRY(alloc_[slot]->Reset(), "CommandAllocator::Reset");
  TRY(list_->Reset(alloc_[slot].Get(), nullptr), "CommandList::Reset");
  recording_ = true;
  nextMarks();
  struct Done {
    bool& b;
    ~Done() { b = false; }
  } done{recording_};
  ID3D12DescriptorHeap* heaps[] = {srvHeap_.Get()};
  list_->SetDescriptorHeaps(1, heaps);
  ID3D12Resource* picture = overlay_[slot].Get();
  transition(picture, kRest, D3D12_RESOURCE_STATE_RENDER_TARGET);
  const float black[4] = {0, 0, 0, 1};
  list_->ClearRenderTargetView(rtv(kRtvOverlay + slot), black, 0, nullptr);
  bool drew = false;
  if (!drawUi(slot, err, &drew)) return false;
  transition(picture, D3D12_RESOURCE_STATE_RENDER_TARGET, kRest);
  mark(list_.Get(), "2D alone");
  TRY(list_->Close(), "CommandList::Close");
  ID3D12CommandList* l[] = {list_.Get()};
  queue_->ExecuteCommandLists(1, l);
  const uint64_t mainDone = ++fenceValue_;
  queue_->Signal(fence_.Get(), mainDone);
  presentQueue_->Wait(fence_.Get(), mainDone);

  TRY(presentAlloc_[slot]->Reset(), "CommandAllocator::Reset (present)");
  TRY(presentList_->Reset(presentAlloc_[slot].Get(), nullptr), "CommandList::Reset (present)");
  if (swap_) {
    ID3D12GraphicsCommandList* ql = presentList_.Get();
    Com<ID3D12Resource> backBuffer;
    TRY(swap_->GetBuffer(swap_->GetCurrentBackBufferIndex(), IID_PPV_ARGS(&backBuffer)), "GetBuffer");
    barrier(ql, picture, kRest, D3D12_RESOURCE_STATE_COPY_SOURCE);
    barrier(ql, backBuffer.Get(), D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_COPY_DEST);
    ql->CopyResource(backBuffer.Get(), picture);
    barrier(ql, backBuffer.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PRESENT);
    barrier(ql, picture, D3D12_RESOURCE_STATE_COPY_SOURCE, kRest);
  }
  mark(presentList_.Get(), "2D alone, to the screen");
  TRY(presentList_->Close(), "CommandList::Close (present)");
  ID3D12CommandList* pl[] = {presentList_.Get()};
  presentQueue_->ExecuteCommandLists(1, pl);
  if (swap_) TRY(swap_->Present(1, 0), "Present");
  frameFence_[slot] = ++presentValue_;
  presentQueue_->Signal(presentFence_.Get(), frameFence_[slot]);
  srvSetFence_[srvSet_] = frameFence_[slot];
  mainFrameFence_[slot] = mainDone;
  recording_ = false;
  {
    std::lock_guard<std::mutex> g(meshM_);
    for (Dead& d : dead_)
      if (d.after == kPendingFence) d.after = mainDone;
  }
  if (backFence_ == kPendingFence) backFence_ = mainDone;
  slot_ = (slot + 1) % kFrames;
  TRY(device_->GetDeviceRemovedReason(), "the GPU device was removed");
  return true;
}

bool Renderer::finishShots(std::string* err) {
  if (shotWriter_.joinable()) shotWriter_.join();
  std::lock_guard<std::mutex> l(shotM_);
  if (shotError_.empty()) return true;
  if (err) *err = shotError_;
  shotError_.clear();
  return false;
}

void Renderer::cut() {
  taaFresh_ = true;
  exposureFresh_ = true;
  nearShadowValid_ = farShadowValid_ = false;
  canopyValid_ = false;
  cloudValid_ = false;
}

// --- the kept ground (ground_cache.hlsli) ----------------------------------------

bool Renderer::makeGround(std::string* err) {
  D3D12_HEAP_PROPERTIES heap{};
  heap.Type = D3D12_HEAP_TYPE_DEFAULT;
  for (int i = 0; i < 3; i++) {
    D3D12_RESOURCE_DESC rd{};
    rd.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    rd.Width = rd.Height = UINT(kGroundTexels);
    rd.DepthOrArraySize = UINT16(kGroundRings);
    rd.MipLevels = 1;
    rd.Format = kGroundFormat[i];
    rd.SampleDesc.Count = 1;
    rd.Flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
    D3D12_CLEAR_VALUE none{};
    none.Format = rd.Format;
    TRY(device_->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, &none, IID_PPV_ARGS(&ground_[i])), "kept ground");
    for (int k = 0; k < kGroundRings; k++) {
      D3D12_RENDER_TARGET_VIEW_DESC tv{};
      tv.Format = rd.Format;
      tv.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2DARRAY;
      tv.Texture2DArray.FirstArraySlice = UINT(k);
      tv.Texture2DArray.ArraySize = 1;
      device_->CreateRenderTargetView(ground_[i].Get(), &tv, rtv(kRtvGround + i * kGroundRings + k));
    }
    srvAll(kSrvGround + i, ground_[i].Get(), nullptr);
  }
  D3D12_CLEAR_VALUE cv{};
  cv.Format = DXGI_FORMAT_D32_FLOAT;
  cv.DepthStencil.Depth = 1;
  if (!(groundDepth_ = texture(kGroundTexels, kGroundTexels, DXGI_FORMAT_D32_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL, D3D12_RESOURCE_STATE_DEPTH_WRITE, 1, &cv, err, "kept ground"))) return false;
  device_->CreateDepthStencilView(groundDepth_.Get(), nullptr, dsv(kDsvGround));
  return true;
}

// Which strips of it this frame draws, and in cb where it holds the ground
// once they are. All of it afresh for another stage, or when anything its
// look hangs on is not as it was.
void Renderer::planGround(const FrameView& v, void* frame, bool newCanopy) {
  FrameCb& cb = *static_cast<FrameCb*>(frame);
  groundPieces_.clear();
  std::memset(cb.groundAt, 0, sizeof cb.groundAt);
  if (!gGroundCache || !groundPso_ || cb.materials < 0.5f || groundFailed_) {
    groundPlan_.forget();
    return;
  }
  if (!ground_[0]) {
    std::string err;
    if (!makeGround(&err)) {
      loadMark("kept ground: " + err + "; the land worked out per pixel");
      groundFailed_ = true;
      for (auto& g : ground_) g.Reset();
      return;
    }
    loadMark("kept ground: " + std::to_string(kGroundRings) + " maps of " + std::to_string(kGroundTexels) + " x " + std::to_string(kGroundTexels) + ", " +
             std::to_string((long(kGroundTexels) * kGroundTexels * (10 * kGroundRings + 4)) >> 20) + " MB");
  }
  std::vector<float> key(cb.tiles, cb.tiles + 8);
  const auto add = [&key](const float* f, size_t n) { key.insert(key.end(), f, f + n); };
  add(&cb.slotA[0][0], 28), add(&cb.slotB[0][0], 28);
  add(cb.trailLook, 4), add(cb.trailShape, 4), add(cb.trailSurf, 4), add(cb.trailWorn, 4), add(cb.floorLook, 4), add(cb.floorTile, 4);
  key.push_back(cb.varnish), key.push_back(cb.meanOff), key.push_back(cb.canopyAt[3]);
  const void* of = v.skyMap ? static_cast<const void*>(v.skyMap->land.data()) : nullptr;
  const Vector3& at = v.cam.position;
  if (key != groundKey_ || of != groundOf_ || std::fabs(at.y - groundY_) > 500) {
    groundPlan_.forget();
    groundKey_.swap(key), groundOf_ = of, groundY_ = at.y;
    groundAgain_ = 2;
  } else if (newCanopy && groundAgain_ > 0) {
    // (A stage just come to: its trees were perhaps still coming in when the
    // canopy map was first drawn, and the woodland floor lies under them.)
    groundAgain_--;
    if (cb.floorLook[3] > 0.5f) groundPlan_.forget(true);
  }
  if (gGroundRide > 0) {
    const float by = gGroundRide / 30;  // (a frame of a ride at 30 a second)
    groundPlan_.wear(by * 0.8f, by * 0.6f);
  }
  const Vector3 look = Vector3Normalize(Vector3Subtract(v.cam.target, at));
  groundPieces_ = groundPlan_.plan(at.x, at.z, look.x, look.z, cb.floorLook[3] > 0.5f, gGroundWhole ? 1L << 30 : kGroundShare);
  cb.groundAt[0] = kGroundFinest, cb.groundAt[3] = 1;
  for (int k = 0; k < kGroundRings; k++) {
    const GroundPlan::Rect& r = groundPlan_.held(k);
    const double t = GroundPlan::texel(k);
    cb.groundRing[k][0] = float(r.x0 * t), cb.groundRing[k][1] = float(r.z0 * t);
    cb.groundRing[k][2] = float(r.x1 * t), cb.groundRing[k][3] = float(r.z1 * t);
  }
}

// What the game has of the land in a strip of it, to draw where it lies in the map.
class Renderer::GroundSink : public SceneSink {
 public:
  struct Land {
    D3D12_VERTEX_BUFFER_VIEW view;
    D3D12_INDEX_BUFFER_VIEW index;
    UINT count;
    bool smooth;
  };
  std::vector<Land> land;
  explicit GroundSink(Renderer& r) : r_(r) { groundOnly = true, castRider = false, castDetail = false; }
  void draw(const Mesh& mesh, const Matrix&) override {
    if (!mesh.gpu) return;
    std::lock_guard<std::mutex> l(r_.meshM_);
    auto it = r_.meshes_.find(mesh.gpu);
    if (it != r_.meshes_.end()) land.push_back({it->second.view, it->second.index, it->second.count, smooth_});
  }
  void setWater(bool) override {}
  void setSmooth(bool on) override { smooth_ = on; }
  void setGhost(float) override {}

 private:
  Renderer& r_;
  bool smooth_ = false;
};

void Renderer::drawGround(const DrawFn& draw, const Matrix& camCull, uint64_t cbAt) {
  if (groundPieces_.empty()) return;
  list_->SetGraphicsRootSignature(worldSig_.Get());
  list_->SetGraphicsRootDescriptorTable(2, srv(kSrvShadow));
  list_->SetGraphicsRootDescriptorTable(3, srv(kSrvPlant));
  list_->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
  list_->SetPipelineState(groundPso_.Get());
  // (Only the maps drawn into change state: the rest stay read.)
  bool used[kGroundRings] = {};
  for (const auto& p : groundPieces_) used[p.ring] = true;
  const auto turn = [&](D3D12_RESOURCE_STATES from, D3D12_RESOURCE_STATES to) {
    D3D12_RESOURCE_BARRIER b[3 * kGroundRings]{};
    UINT n = 0;
    for (int i = 0; i < 3; i++)
      for (int k = 0; k < kGroundRings; k++)
        if (used[k]) {
          b[n].Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
          b[n].Transition.pResource = ground_[i].Get();
          b[n].Transition.Subresource = UINT(k);
          b[n].Transition.StateBefore = from, b[n].Transition.StateAfter = to;
          n++;
        }
    list_->ResourceBarrier(n, b);
  };
  const auto psr = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, rt = D3D12_RESOURCE_STATE_RENDER_TARGET;
  turn(psr, rt);
  const D3D12_CPU_DESCRIPTOR_HANDLE d = dsv(kDsvGround);
  const auto wrapped = [](int a) { return ((a % kGroundTexels) + kGroundTexels) % kGroundTexels; };
  int ring = -1;
  for (const auto& p : groundPieces_) {
    if (p.ring != ring) {
      ring = p.ring;
      D3D12_CPU_DESCRIPTOR_HANDLE t[3];
      for (int i = 0; i < 3; i++) t[i] = rtv(kRtvGround + i * kGroundRings + ring);
      list_->OMSetRenderTargets(3, t, FALSE, &d);
      list_->SetGraphicsRootConstantBufferView(0, cbAt + UINT64(kCbSlot) * UINT64(kGroundSlot + ring));
    }
    const float m = GroundPlan::texel(ring);
    const float x0 = float(double(p.at.x0) * m), x1 = float(double(p.at.x1) * m), z0 = float(double(p.at.z0) * m), z1 = float(double(p.at.z1) * m);
    GroundSink sink(*this);
    draw(Pass::Shadow, groundView((x0 + x1) / 2, groundY_, (z0 + z1) / 2, (x1 - x0) / 2, (z1 - z0) / 2), camCull, sink);
    // The map's own view starts at its least corner, which lies here in the
    // texture; what runs off the right or the bottom goes on from the left or
    // the top: the same again, a whole width over.
    const GroundPlan::Rect& all = groundPlan_.held(ring);
    const int ox = wrapped(all.x0), oz = wrapped(all.z0);
    for (int wz = 0; wz < 2; wz++)
      for (int wx = 0; wx < 2; wx++) {
        const int left = ox - wx * kGroundTexels, top = oz - wz * kGroundTexels;
        const D3D12_RECT sc{std::max(left + p.at.x0 - all.x0, 0), std::max(top + p.at.z0 - all.z0, 0),
                            std::min(left + p.at.x1 - all.x0, kGroundTexels), std::min(top + p.at.z1 - all.z0, kGroundTexels)};
        if (sc.right <= sc.left || sc.bottom <= sc.top) continue;
        const D3D12_VIEWPORT vp{float(left), float(top), float(kGroundTexels), float(kGroundTexels), 0, 1};
        list_->RSSetViewports(1, &vp);
        list_->RSSetScissorRects(1, &sc);
        const float none[4] = {};
        for (int i = 0; i < 3; i++) list_->ClearRenderTargetView(rtv(kRtvGround + i * kGroundRings + ring), none, 1, &sc);
        list_->ClearDepthStencilView(d, D3D12_CLEAR_FLAG_DEPTH, 1, 0, 1, &sc);
        for (const GroundSink::Land& l : sink.land) {
          float k[kDrawConstants] = {};
          const Matrix id = MatrixIdentity();
          std::memcpy(k, &id, sizeof(Matrix));
          k[17] = l.smooth ? 1.0f : 0.0f;
          std::memcpy(k + 20, &id, sizeof(Matrix));
          list_->SetGraphicsRoot32BitConstants(1, kDrawConstants, k, 0);
          list_->IASetVertexBuffers(0, 1, &l.view);
          list_->IASetIndexBuffer(&l.index);
          list_->DrawIndexedInstanced(l.count, 1, 0, 0, 0);
          drew("kept ground");
          groundDraws_++;
        }
      }
    groundTexels_ += p.at.area();
  }
  turn(rt, psr);
}

// --- the 2D -------------------------------------------------------------------

// A sheet of the 2D's texels (the font atlas, the pictures) to the GPU when
// it has changed: recorded into this frame's list, before the 2D draws.
bool Renderer::uploadSheet(UiSheet& s, const std::vector<uint8_t>& px, int w, int h, int texel, DXGI_FORMAT format, int version,
                           std::string* err) {
  if (s.tex && version == s.version) return true;
  if (!s.tex) {
    if (!(s.tex = texture(w, h, format, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, 1, nullptr, err, "2D sheet")))
      return false;
    D3D12_RESOURCE_DESC ad = s.tex->GetDesc();
    UINT64 total = 0;
    device_->GetCopyableFootprints(&ad, 0, 1, 0, nullptr, nullptr, nullptr, &total);
    D3D12_HEAP_PROPERTIES up{};
    up.Type = D3D12_HEAP_TYPE_UPLOAD;
    D3D12_RESOURCE_DESC bd{};
    bd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    bd.Width = total;
    bd.Height = bd.DepthOrArraySize = bd.MipLevels = 1;
    bd.SampleDesc.Count = 1;
    bd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    TRY(device_->CreateCommittedResource(&up, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_GENERIC_READ, nullptr,
                                         IID_PPV_ARGS(&s.upload)),
        "2D sheet upload");
  } else {
    // The upload buffer may still be the source of a frame in flight's
    // copy. Fonts are added rarely, so wait rather than keep two.
    waitIdle();
    transition(s.tex.Get(), D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, D3D12_RESOURCE_STATE_COPY_DEST);
  }
  D3D12_RESOURCE_DESC ad = s.tex->GetDesc();
  D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp{};
  device_->GetCopyableFootprints(&ad, 0, 1, 0, &fp, nullptr, nullptr, nullptr);
  uint8_t* dst = nullptr;
  D3D12_RANGE none{0, 0};
  TRY(s.upload->Map(0, &none, reinterpret_cast<void**>(&dst)), "Map (2D sheet)");
  const size_t row = size_t(w) * size_t(texel);
  for (int y = 0; y < h; y++) std::memcpy(dst + size_t(y) * fp.Footprint.RowPitch, &px[size_t(y) * row], row);
  s.upload->Unmap(0, nullptr);
  D3D12_TEXTURE_COPY_LOCATION to{}, from{};
  to.pResource = s.tex.Get();
  to.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
  from.pResource = s.upload.Get();
  from.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
  from.PlacedFootprint = fp;
  list_->CopyTextureRegion(&to, 0, 0, 0, &from, nullptr);
  transition(s.tex.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
  s.version = version;
  return true;
}

// The font atlas, and the pictures once there are any (until then their
// slot shows the atlas: nothing samples it).
bool Renderer::uploadAtlas(std::string* err) {
  int w, h, version;
  const bool first = !atlas_.tex, firstPictures = !pictures_.tex;
  const std::vector<uint8_t>& px = ui2d::atlas(&w, &h, &version);
  if (!uploadSheet(atlas_, px, w, h, 1, DXGI_FORMAT_R8_UNORM, version, err)) return false;
  if (first) srvAll(kSrvAtlas, atlas_.tex.Get(), nullptr), srvAll(kSrvPictures, atlas_.tex.Get(), nullptr);
  const std::vector<uint8_t>& pics = ui2d::pictures(&w, &h, &version);
  if (pics.empty()) return true;
  if (!uploadSheet(pictures_, pics, w, h, 4, DXGI_FORMAT_R8G8B8A8_UNORM, version, err)) return false;
  if (firstPictures) {
    waitIdle();  // (an earlier frame may still be reading the slot)
    srvAll(kSrvPictures, pictures_.tex.Get(), nullptr);
  }
  return true;
}

// The frame's 2D into this frame's overlay (a render target now, cleared).
// The 2D is laid out for the output's size: ui2d::begin(width(), height(), ...).
// drew: whether there was any.
bool Renderer::drawUi(int slot, std::string* err, bool* drew) {
  const std::vector<Vertex2D>& v = ui2d::vertices();
  *drew = !v.empty();
  if (v.empty()) return true;
  if (!uploadAtlas(err)) return false;
  const size_t bytes = v.size() * sizeof(Vertex2D);
  Com<ID3D12Resource>& vb = uiVb_[slot];
  if (bytes > uiVbBytes_[slot]) {
    // Room to grow, so it isn't remade every frame a menu gets busier.
    uiVbBytes_[slot] = std::max<size_t>(bytes * 3 / 2, 1 << 20);
    D3D12_HEAP_PROPERTIES up{};
    up.Type = D3D12_HEAP_TYPE_UPLOAD;
    D3D12_RESOURCE_DESC bd{};
    bd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    bd.Width = uiVbBytes_[slot];
    bd.Height = bd.DepthOrArraySize = bd.MipLevels = 1;
    bd.SampleDesc.Count = 1;
    bd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    vb.Reset();  // this slot's last frame is done with it (frame() waited for it)
    TRY(device_->CreateCommittedResource(&up, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_GENERIC_READ, nullptr,
                                         IID_PPV_ARGS(&vb)),
        "2D vertices");
  }
  void* dst = nullptr;
  D3D12_RANGE none{0, 0};
  TRY(vb->Map(0, &none, &dst), "Map (2D vertices)");
  std::memcpy(dst, v.data(), bytes);
  vb->Unmap(0, nullptr);

  float k[12] = {1.0f / float(outW_), 1.0f / float(outH_)};
  D3D12_CPU_DESCRIPTOR_HANDLE target = rtv(kRtvOverlay + slot);
  list_->SetPipelineState(uiPso_.Get());
  list_->SetGraphicsRootSignature(postSig_.Get());
  list_->SetGraphicsRoot32BitConstants(0, 12, k, 0);
  list_->SetGraphicsRootDescriptorTable(1, srv(kSrvAtlas));
  D3D12_VIEWPORT vp{0, 0, float(outW_), float(outH_), 0, 1};
  D3D12_RECT sc{0, 0, outW_, outH_};
  list_->RSSetViewports(1, &vp);
  list_->RSSetScissorRects(1, &sc);
  list_->OMSetRenderTargets(1, &target, FALSE, nullptr);
  list_->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
  D3D12_VERTEX_BUFFER_VIEW view{vb->GetGPUVirtualAddress(), UINT(bytes), sizeof(Vertex2D)};
  list_->IASetVertexBuffers(0, 1, &view);
  list_->DrawInstanced(UINT(v.size()), 1, 0, 0);
  return true;
}
