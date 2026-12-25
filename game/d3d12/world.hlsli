// The lit world's constants and the wind, shared by world_vs, world_ps and
// depth_vs. From cycle-trainer's world.vs, world.fs and depth.vs (GLSL).
// Matrices arrive as raymath lays them out in memory: row_major here, and
// mul(M, v) with column vectors, as in GLSL.
#define kBarkSlots 128  // (renderer.cpp kBarkSlots)
cbuffer Frame : register(b0) {
  row_major float4x4 viewProj;  // this pass's: the camera's, or a shadow map's (D3D clip space)
  row_major float4x4 cascadeVP[4];  // the sun's shadow maps: near, middle, the whole block; the rider's own
  float4 cascadeBias;   // one metre in each map's depth
  float4 cascadeTexel;  // each map's texel in metres; 0: that map isn't in use
  float3 sunDir;      float time;
  float3 sunColor;    float shadowTexel;  // 1 / shadow map size
  float3 skyColor;    float meanOff;      // 1, GPU probe only: no mean-colour reads (colours wrong; timing); -1: every ground photo read (--ground-reads every)
  float3 groundColor; float glow;         // night: how much of their own light the brightest colours give
  float3 fogColor;    float fogStart;
  float3 camPos;      float fogEnd;
  float4 horizon;     // xy: centre (x, z); z, w: haze from, haze full
  float2 invRes;      // 1 / the scene target's size in pixels (as dynamic resolution has it)
  float pcfLite;      // 1: the shadow maps read 2 x 2 rather than 3 x 3
  float cloudOff;     // GPU probe only: no cloud shadows (timing)
  float4 matScale[2]; // per Material slot: 1 / its photo's tile size in metres
  float materials;    // 1 once the photo materials are loaded
  float sunAz;        // the sun's bearing, for the sky table
  float night;        // 1: the biome's own sky colours (no table)
  float plants;       // 1 once the plant textures are loaded
  float3 skyScale;    // the sky table's radiance to this biome's sky
  float varnish;      // desert varnish: dark streaks down steep rock, 0..1
  // Temporal antialiasing (resolve_cs): last frame's view-projection and time,
  // for each pixel's motion, and this frame's offset (clip space, x y).
  row_major float4x4 prevViewProj;
  float2 jitter;
  float prevTime;
  float riderUv;      // the part of its slice the rider's map fills
  // The weather (core/weather.h, Light): x cloud (0 fair-weather cumulus ..
  // 1 overcast), y how wet the ground is, z rain falling, w the mist's
  // thickness at its floor (extinction per metre, 0 none).
  float4 weather;
  float4 mistAt;      // x the mist's floor (world y), y the metres it thins by e over above it,
                      // z how much of the sun's glow the mist keeps (less with the light shafts),
                      // w the ground's height under the view, where the haze is as thick as fogStart/fogEnd say
  // The rider's wake (core/wake.h): the bike's front and rear wheels, then
  // the line it has just ridden, newest first; xyz on the ground, w how
  // strongly it still pushes the plants aside (0: none, and none after).
  float4 wake[16];
  // Per Material slot (Rock .. Snow), the biome's own photos (core/light.h
  // GroundLook, core/material.h kMaterialLibrary): x the layer, y a second
  // layer in patches through it (-1: none), z how much of it they cover,
  // w 1 / their size in metres; and x how far the vertex colour sets the
  // photo's colour, y the same for the patches, z 1 / the patches' tile.
  float4 slotA[7];
  float4 slotB[7];
  // The canopy map (renderer.cpp, canopy_cs): what's overhead round the
  // rider, from straight above, blurred. canopyAt: world x, z of its
  // corner, 1 / its span (m), and how strongly it takes the sky's light
  // (0: off).
  float4 canopyAt;
  // Reflections (mirror.hlsli): x 1, still water and the rain's puddles
  // mirror the scene, the canopy overhead and the sky with its clouds
  // (puddles on the land through reflect_ps, after the scene); 0: as
  // before (water by its own march, the land's puddles the sky only).
  // z 1: wet rock, mud and tarmac mirror them too, smeared (reflect_ps).
  // y: open water's wind waves (water_ps; core/lighting.h gWaterChop), 0 none.
  // w 1: open water as open_water.hlsli has it (gRealWater),
  // and how peaty the lakes are (GroundLook waterPeat) added to it.
  float4 mirrors;
  // The volumetric clouds (cloud_shape.hlsli; core/weather.h CloudLook):
  // cover, base, top, extinction; base shade, rain, the wind's drift x, z.
  // cloudLook0.x 0: the old clouds (clouds.hlsli cloudSun).
  float4 cloudLook0;
  float4 cloudLook1;
  // The boulders (world_ps boulderSkin; core/light.h GroundLook): x how far
  // moss covers them, y how much lichen spots them, z the moss photo's
  // layer, w 1 on (0: as before); mossCol: its colour (rgb, sRGB) and how
  // far that keys the photo.
  float4 rocks;
  float4 mossCol;
  // The sward (core/grass.h gGrassNew; world_ps grassGround): x 1 on, y the
  // leaves' reach (m), z how dark the land is under them, w how strong the
  // tips' sheen is past them; grassTip: the tips' colour, times the land's.
  // grassTip.w: how much the grass is greyed (1 - core/grass.h grassSatOf).
  float4 grassLook;
  float4 grassTip;
  // The trees' bark strips drawn from the full-size scans (core/bark.h,
  // world_ps barkStrip): per strip, its rectangle in its atlas (u0 v0 u1
  // v1); then the library layer, the scan's height the strip stands for,
  // the relief's depth (m; 0: none) and the colour scale (linear; asuint:
  // three 10-bit parts, log2 of it from -4 in steps of 8 / 1023; the top
  // two bits log2 of how many times the strip goes round its trunk).
  // barkIndex: 16 bits per plant atlas, its first strip (low 8 bits) and
  // how many (high; its top bit: a tree's, whose leaf cards fade out seen
  // edge on, leafEdgeCut).
  float4 bark[kBarkSlots * 2];
  uint4 barkIndex[30];  // (renderer.cpp FrameCb::barkIndex: up to 240 plant atlases)
  // plantSlots: 8 bits per plant atlas, its slot in the plant arrays (the
  // plant pool, renderer.cpp PlantPool; 0 the blank one, for an atlas not in yet).
  uint4 plantSlots[16];
  // A trail's bare earth (sRGB) and its material slot (world_ps trailWear;
  // core/trail_wear.h).
  float4 trailLook;
  // The light's ways (core/lighting.h): x 1, contact shadows (contact_cs):
  // the lit pass's sunlight is multiplied by contactMap (t15) at its pixel
  // this frame; y 1, the filmic tone curve (tone.hlsli; for the colours
  // given as they should look, by night); z 1, the shadows fade (core/
  // lighting.h gShadowFade: the far map's edge fades out, the maps' seams
  // dither anew each frame); w this frame's turn of that dither.
  float4 lightLook;
  // The far land's cover (farcover.hlsli; core/light.h GroundLook): x
  // fields, y patches, z lone trees, w on; the patches' colours (linear).
  float4 farLook;
  float4 farColA;  // (w: 1, the woods are conifers)
  float4 farColB;
  // The trail's character (core/light.h GroundLook trailWidth ..;
  // world_ps trailBare, the same sums as core/trail_wear.h): x width, y
  // swell, z braid, w 1 on (0: the one even singletrack, as before);
  // trailSurf: x stones, y leaves, z how far its packed middle goes to
  // trailWorn (sRGB).
  float4 trailShape;
  float4 trailSurf;
  float4 trailWorn;
  // The woodland floor under the canopy (core/light.h GroundLook floorA ..;
  // world_ps floorCover): x its layer, y the patches' layer (-1 none), z how
  // much, w 1 on; floorTile: 1 / each one's tile (m), the key, the patches' scale.
  float4 floorLook;
  float4 floorTile;
  // The volumetric fog (froxel_ps, froxel_cs; renderer.cpp kFroxel*): x
  // how far its volume reaches (m; 0: off, the mist all worked out per
  // pixel as before). Inside it the mist is the volume's; world_ps and
  // sky_ps add only what lies beyond.
  float4 fogVol;
  // The sky's light by side (core/skylight.h): rgb how much more a wall
  // facing the sun's bearing gets from the sky than one side on to it (as
  // much less facing away); w 1: sunlight through the leaves as strong as
  // it is (world_ps leafThrough), 0 as before.
  float4 skySide;
  // The rider and the bike (tools/rider; core/material.h kPlantAtlases):
  // their four plant layers (rider, bike, rider2, bike2), where the surface
  // map's green is not a leaf's translucency but what the thing is made of
  // (tools/rider/atlas.py LOOK; world_ps): a half neither, under it cloth,
  // over it gloss and then, from three quarters, bare metal. riderLook: x 1
  // on (0: all one matt plastic, as before), y how strong the cloth's sheen
  // is, z how far gloss and metal mirror the sky.
  float4 riderLayers;
  float4 riderLook;
  // The mud (or dust) on them (core/rider_dirt.h): riderMud rgb its colour,
  // a how much, 0 none .. 1 caked; riderMudLook x its wet sheen, y how soft
  // its edges (spatter .. a film of dust), z how far it hides what is under
  // it. Each of their vertices says how much of it lands there (world_vs:
  // a second material of 255 with its share, into matB.z; Rider::splash).
  float4 riderMud;
  float4 riderMudLook;
  // Weather that arrives (cloud_shape.hlsli CloudSky; core/weather.h Front):
  // the way it travels (x, z), its leading edge, its depth (m; 0 none), and
  // its cloud. With one, cloudLook0 and 1 are the sky outside it.
  float4 cloudFront;
  float4 cloudStorm;
  float4 frontRain;  // x the rain under it
  // Temporal upscaling (upscale_cs): x the 3D picture's size over the
  // output's (1: not upscaled). The photos' reads take their changes across
  // a pixel times this, so they are as fine as the output will show.
  float4 upscale;
  // The one wind (core/wind.h; wind.hlsli). windNow: the way the air moves
  // (x, z), its mean speed (m/s), how gusty (0..1); windSpot: the first of
  // the 4 x 4 points round the camera its shelter is known at (x, z), 1 /
  // how far apart they are, on (0: --wind old; 2: leaves flutter too); windTops, windNear: how much
  // of it gets there at the tree tops and near the ground, a row per z.
  float4 windNow;
  float4 windSpot;
  float4 windTops[4];
  float4 windNear[4];
  // The sky each place sees (sky_ambient.hlsli): the grid's corner (x, z),
  // y the land map's top (t18: world y less its depth * kSkyDepth), w 1 on.
  // skyWide: the stage's land in t19
  // (core/sky_map.h), its corner (x, z) and 1 / its spans.
  float4 skyField;
  float4 skyWide;
  // The kept ground (ground_cache.hlsli): x its finest map's texel (m), y
  // while a map is drawn, how far off it is looked at from (m), w 1 on; and
  // the ground each map holds: its corners' (x, z), least then most.
  float4 groundAt;
  float4 groundRing[8];
};
#include "wind.hlsli"
// The contact shadows (contact_cs): 1 lit, 0 in one; at the scene's size.
Texture2D<float> contactMap : register(t15);
// The sky's and the ground's light on a surface facing n (skyColor, or what
// stands in for it under a canopy, sky; the ground's bounce, ground), in
// the open by open (0..1).
float3 shadeLight(float3 n, float3 sky, float3 ground, float open) {
  const float along = dot(n.xz, sunDir.xz) * rsqrt(max(dot(sunDir.xz, sunDir.xz), 1e-6));
  return max(lerp(ground, sky, n.y * 0.5 + 0.5) + skySide.rgb * (along * open), 0.0);
}
// How much of the sun a pixel of the lit pass keeps after them.
float contactLit(float2 pixel) {
  return lightLook.x > 0.5 ? contactMap.Load(int3(pixel, 0)) : 1.0;
}

cbuffer Draw : register(b1) {
  row_major float4x4 model;
  float water;        // 1 while drawing the lakes
  float smoothShade;  // 1 while drawing land that has a normal per vertex
  float ghost;        // > 0 while drawing the ghost rider: how solid it is
  float drawPad;
  row_major float4x4 prevModel;  // last frame's (the same, for what didn't move)
  // A level of detail's cross-fade (core/scene.h SceneSink::setLodFade):
  // x the distance it fades in over (0: none), y the one it fades out over
  // (0: none), each negative where it is measured to an instance's origin
  // across the ground (the instanced levels, core/detail.cpp: lodAt) rather
  // than to the pixel; z half the band's width as a share of its edge's distance
  // (0: no fade at all; so a level's two edges each have their own), w this
  // frame's turn of the dither. Two levels drawn over the same band take
  // complementary pixels, so between them every pixel is drawn once; the
  // dither moves every frame and the antialiasing blends it to a dissolve.
  float4 lodFade;
};

// The cross-fade's dither at a pixel, 0..1 (interleaved gradient noise,
// moved on each frame).
float lodDither(float2 pixel) {
  pixel += 5.588238 * lodFade.w;
  return frac(52.9829189 * frac(dot(pixel, float2(0.06711056, 0.00583715))));
}
// How far into its fade a level is at distance d from the camera (lodFade):
// fading in, the share of pixels it takes (1: all); fading out, the share
// it has left to the next (0: none). lodAt: an instance's own distance
// (detailLodAt), for the edges measured to it.
float lodIn(float d, float lodAt) {
  const float e = abs(lodFade.x), at = lodFade.x < 0.0 ? lodAt : d;
  return lodFade.x != 0.0 ? saturate((at / e - 1.0) * (0.5 / lodFade.z) + 0.5) : 1.0;
}
float lodOut(float d, float lodAt) {
  const float e = abs(lodFade.y), at = lodFade.y < 0.0 ? lodAt : d;
  return lodFade.y != 0.0 ? saturate((at / e - 1.0) * (0.5 / lodFade.z) + 0.5) : 0.0;
}
// Whether this level leaves the pixel to the other (lodFade): by the
// point's distance from the camera, so the band is the same place for
// both levels and in every pass (the shadow maps' too); or, between an
// instanced model's own levels, by its origin's (so the whole model
// dissolves at once, and one wholly out of the band is drawn in one level
// only: detail.hlsli detailLodGone).
bool lodCut(float3 world, float2 pixel, float lodAt) {
  bool cut = false;
  [branch] if (lodFade.z > 0.0) {
    const float d = length(world - camPos), n = lodDither(pixel);
    cut = n >= lodIn(d, lodAt) || n < lodOut(d, lodAt);
  }
  return cut;
}

// Whether a tree's leaf card is cut at this pixel for being seen nearly
// edge on (core/leaf_sprays.h gLeafEdgeFade): so foreshortened, its leaves
// are only streaks. It goes a share of its pixels at a time, by the levels'
// dither. face: its plane's normal (any length), toCam: the way to the
// camera (any length). The depth pre-pass alone asks: the lit pass draws
// only what is at the pre-pass's depth. (The bark has the atlas's left
// edge, up to 96 of its 1024 pixels.) From 14 degrees off
// edge on to 5.
bool leafEdgeCut(uint layer, float2 uv, float3 face, float3 toCam, float2 pixel) {
  const uint b = barkIndex[layer >> 3][(layer >> 1) & 3] >> ((layer & 1) * 16);
  bool cut = false;
  [branch] if ((b & 0x8000) != 0 && uv.x > 0.0942) {
    const float f = dot(face, toCam);
    const float s = abs(f) * rsqrt(max(dot(face, face) * dot(toCam, toCam), 1e-20));  // (the sine of the angle it is seen at)
    cut = lodDither(pixel) >= saturate((s - 0.08) / 0.17);
  }
  return cut;
}

struct VIn {
  float3 pos : POSITION;
  float4 col : COLOR;
  float3 nrm : NORMAL;
  uint4 mat : MATERIAL;  // x: the photo material (core/material.h), 0 none
  float2 uv : TEXCOORD;  // the textured plants' own (0 for the rest)
#ifdef MORPH
  float3 pos1 : POSITION1;  // the same vertex in the other poses
  float3 nrm1 : NORMAL1;
  float3 pos2 : POSITION2;
  float3 nrm2 : NORMAL2;
  float3 pos3 : POSITION3;
  float3 nrm3 : NORMAL3;
#endif
};

// The textured plants (core/material.h: material kPlantMaterial on), a
// layer each: colour with the cut-out in alpha (sRGB), normal (x, y), and
// surface (r roughness, g how much light comes through, b occlusion).
Texture2DArray plantAlbedo : register(t5);
Texture2DArray plantNormal : register(t6);
Texture2DArray plantSurface : register(t7);
static const uint kPlantMaterial = 8;
// Where plant atlas `atlas` (material - kPlantMaterial) is in plantAlbedo, plantNormal, plantSurface.
uint plantSlot(uint atlas) { return (plantSlots[atlas >> 4][(atlas >> 2) & 3] >> ((atlas & 3) * 8)) & 255; }

// Far-off trees drawn as impostors (tools/impostors.py, core/meshes.h
// appendImpostor): a square through the tree's middle facing whoever looks
// at it, showing the frame baked from nearest that way. Each layer holds a
// tree's frames: kImpAzimuths across (bearings round it), kImpRows down
// (heights above it, kImpElevStep apart). albedo: the colour, the cut-out
// in alpha (sRGB); normal: its normal in the tree's own space (xyz, 0..1)
// and how open to the sky it is (a).
Texture2DArray impAlbedo : register(t10);
Texture2DArray impNormal : register(t11);
static const uint kImpostorMaterial = 250;
static const float kImpAzimuths = 8.0;
static const float kImpRows = 3.0;
static const float kImpElevStep = 0.39269908;  // 22.5 degrees

// An impostor's corner: where it goes, facing `toView` (from the tree
// towards the camera, or the sun for the shadow maps), and which frames
// show it from there: x the bearing (0..8, in frames), y the height
// (0..2, in rows), z the layer, w the tree's own turn (yaw). Its vertex
// brings: pos, the corner with the square facing +z; nrm, (the square's
// size, the layer (+ translucency in the fraction), yaw); uv, the corner
// (0..1 across, 0..1 down).
float3 impostorCentre(VIn v) {
  float s = v.nrm.x;
  return v.pos - float3((v.uv.x - 0.5) * s, (0.5 - v.uv.y) * s, 0.0);
}
float3 impostorCorner(VIn v, float3 toView, out float4 frame) {
  float s = v.nrm.x, yaw = v.nrm.z;
  float3 centre = impostorCentre(v);
  float3 r = float3(toView.z, 0.0, -toView.x);
  r = dot(r, r) > 1e-6 ? normalize(r) : float3(1, 0, 0);
  float3 u = cross(toView, r);
  // The way it's seen from, in the tree's own space (turned back by its yaw).
  float c = cos(yaw), sn = sin(yaw);
  float3 m = float3(c * toView.x - sn * toView.z, toView.y, sn * toView.x + c * toView.z);
  float az = atan2(m.x, m.z) / 6.2831853;
  frame = float4(frac(az + 1.0) * kImpAzimuths, clamp(asin(clamp(m.y, -1.0, 1.0)) / kImpElevStep, 0.0, kImpRows - 1.0), floor(v.nrm.y), yaw);
  return centre + (v.uv.x - 0.5) * s * r + (0.5 - v.uv.y) * s * u;
}
// Where in the layer a frame's texel is: (bearing, row) whole frames.
float2 impostorUv(float2 corner, float az, float row) {
  float2 c = clamp(corner, 0.01, 0.99);
  return float2((az + c.x) / kImpAzimuths, (row + c.y) / kImpRows);
}

// How the bike pushes a plant standing at p aside: away from the nearest
// stretch of its line within `reach` metres (horizontally), as strongly as
// that stretch still pushes (1 as the wheels and legs go by, less as the
// plants stand up again behind). The way (x, z) times the strength; 0 with
// no wake, or out of its reach.
float3 wakePush(float3 p, float reach) {
  float3 push = 0;
  if (wake[0].w <= 0.0) return push;
  float2 d0 = p.xz - wake[0].xz;
  // (The line is under 10 m long: nothing further from the bike is near it.
  // Nor is anything well above it: tree tops.)
  if (dot(d0, d0) > 144.0 || abs(p.y - wake[0].y) > 2.5) return push;
  float best = 0;
  float2 way = 0;
  [loop] for (int i = 0; i < 15; i++) {
    float4 a = wake[i], b = wake[i + 1];
    if (b.w <= 0.0) break;
    float2 ab = b.xz - a.xz;
    float t = saturate(dot(p.xz - a.xz, ab) / max(dot(ab, ab), 1e-4));
    float2 off = p.xz - (a.xz + ab * t);
    float r = length(off);
    float w = lerp(a.w, b.w, t) * (1.0 - smoothstep(0.35 * reach, reach, r));
    if (w > best) {
      best = w;
      way = r > 1e-3 ? off / r : float2(0, 0);
    }
  }
  return float3(way.x, 0.0, way.y) * best;
}

// A vertex's alpha below 1 says how much the wind sways it (tree tops, bushes),
// and how far the bike pushes it aside going by.
// lee: how much of the wind gets there (swayLee), worked out once for a
// vertex that wants its place now and last frame.
float4 swayedAt(float3 p, float alpha, float4x4 m, float t, float2 lee) {
  float4 world = mul(m, float4(p, 1.0));
  float sway = 1.0 - alpha;
  [branch] if (oneWind()) {
    // (wind.hlsli: carried with the gust that is there, and the leaves
    // shivering, a centimetre or two.)
    [branch] if (sway > 0.0) {
      const float w = windOver(world.xz, t, lee);
      const float shiver = sin(t * 7.7 + dot(world.xyz, float3(2.9, 2.3, 3.3))) * min(w, 12.0) * 0.002;
      world.xz += sway * (crownSway(world.xyz, w, t) + float2(shiver, -shiver));
    }
  } else {
    world.xz += sway * 0.22 * float2(sin(t * 1.5 + world.x * 0.31 + world.z * 0.17),
                                     cos(t * 1.2 + world.z * 0.27 + world.x * 0.11));
  }
  if (sway > 0.0) {
    float3 push = wakePush(world.xyz, 1.1);
    world.xz += push.xz * (0.45 * sway);
    world.y -= length(push) * (0.15 * sway);
  }
  return world;
}
// (Nothing to work out for what doesn't sway: most of the world.)
float2 swayLee(float3 p, float alpha, float4x4 m) {
  float2 lee = 0;
  [branch] if (alpha < 1.0 && oneWind()) lee = windShelter(mul(m, float4(p, 1.0)).xz);
  return lee;
}
float4 swayed(float3 p, float alpha) { return swayedAt(p, alpha, model, time, swayLee(p, alpha, model)); }

// (core/rut.h: the metres an alpha of 1 stands for, RutTrail::kStep a row
// of 3; and kNose2.)
static const float kRutAlong = 255.0 / 3.0 * 0.05;
static const float kRutNose2 = 2.0 * 0.372 * 0.055;
// An animal between the poses of its set (SceneSink::drawMorph; the
// *_morph_vs shaders): drawPad's bits say how much of each of the others
// there is, ten bits each, and the rest is the first (which may be less
// than none). One function for every pass, and precise, as worldClip.
VIn morphed(VIn v) {
#ifdef MORPH
  const uint bits = asuint(drawPad);
  float3 w = float3(bits & 1023, (bits >> 10) & 1023, (bits >> 20) & 1023) / 1023.0;
  // Soft ground pressed down by the bike (bit 30, core/rut.h: a length of
  // the trail, pose 0 as it lies, 1 as the wheel leaves it): each vertex
  // goes from one to the other as the front wheel comes to it, along the
  // tyre's own curve (RutTrail::pressed). Its alpha is how far along the
  // length it is, not a sway; the length of its pressed normal how shut in
  // by the rut's walls.
  [branch] if (bits & 0x40000000u) {
    const float front = float(bits & 0xFFFFFu) / 4096.0 - 128.0;  // (RutTrail::wheelCode)
    const float d = max(0.0, v.col.a * kRutAlong - front);
    w = float3(saturate(1.0 - d * d / kRutNose2), 0, 0);
    const float shut = saturate(2.0 - 2.0 * length(v.nrm1)) * w.x;
    v.col.rgb *= 1.0 - float3(0.26, 0.21, 0.14) * shut;
    v.col.a = 1.0;
    v.nrm1 = normalize(v.nrm1);
  }
  precise float3 p = v.pos + (v.pos1 - v.pos) * w.x + (v.pos2 - v.pos) * w.y + (v.pos3 - v.pos) * w.z;
  const float3 n = v.nrm + (v.nrm1 - v.nrm) * w.x + (v.nrm2 - v.nrm) * w.y + (v.nrm3 - v.nrm) * w.z;
  v.pos = p;
  v.nrm = normalize(n + float3(0, 1e-5, 0));
#endif
  return v;
}

// Where a (non-impostor) vertex lands on screen, jittered for this frame:
// world_vs's and prepass_vs's both, through this one function and precise,
// so the pre-pass's depths and the lit pass's are the same to the bit (the
// lit pass tests depth EQUAL).
float4 worldClip(VIn v, out float4 world, out float2 lee) {
  lee = swayLee(v.pos, v.col.a, model);
  world = swayedAt(v.pos, v.col.a, model, time, lee);
  precise float4 pos = mul(viewProj, world);
  pos.xy += jitter * pos.w;  // this frame's sub-pixel offset (resolve_cs)
  return pos;
}

#include "tone.hlsli"  // toned(), untoned(), and the filmic curve
