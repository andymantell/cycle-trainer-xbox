// What a frame asks of the renderer, with no graphics API in it: the
// renderer calls back once per pass with that pass's view-projection, and
// the game hands it meshes through a SceneSink. stage_draw.cpp is the game's
// side; d3d12/renderer.cpp is the renderer's.
#pragma once
#include <cstdint>

#include "light.h"
#include "rl.h"
#include "wind.h"

enum class Pass { Shadow, Scene };

// An animal between its poses: up to four of them and how much of each. The
// weights come to one; the first may be below 0 (or over 1), the rest are
// 0..1.
struct PoseMix {
  int pose[4] = {0, 0, 0, 0};
  float w[4] = {1, 0, 0, 0};
  // Not 0: soft ground the wheel presses from pose[0] to pose[1], vertex by
  // vertex (rut.h, RutTrail::wheelCode), and w isn't read.
  uint32_t wheel = 0;
  static PoseMix between(int a, int b, float t) { return {{a, b, a, a}, {1 - t, t, 0, 0}, 0}; }
};

// Where the renderer takes what is drawn. The flags last until changed,
// and are reset at the start of each pass.
class SceneSink {
 public:
  virtual ~SceneSink() = default;
  virtual void draw(const Mesh& mesh, const Matrix& model) = 0;
  // An animal between its poses (rl.h UploadMorph).
  virtual void drawMorph(const Mesh& set, const PoseMix& mix, const Matrix& model) { (void)set, (void)mix, (void)model; }
  virtual void setWater(bool on) = 0;     // around the lakes (ripples), scene pass only
  virtual void setSmooth(bool on) = 0;    // around land with a normal per vertex
  virtual void setGhost(float alpha) = 0; // around the ghost rider: how solid, 0 off
  virtual void setRider(bool) {}          // around the rider and their bike
  // Around what has no cut-outs and no impostors (the land): the shadow
  // maps can draw it with no pixel shader. Shadow pass only.
  virtual void setSolid(bool) {}
  virtual void setImpostor(bool) {}       // around far trees' impostors (Tile::impMesh): their own shader
  // Around a level of detail that cross-fades with the next (world.hlsli
  // lodCut): it fades in over the band round `in` metres from the camera
  // and out over the band round `out` (0: no such edge), each band `band`
  // times its edge's distance wide (kLodBand). Two levels given the same
  // edge share its pixels between them, so both are drawn across it.
  // An edge given negative is measured to each instance's origin across
  // the ground (drawDetail's instanced levels), not to the pixel.
  // band 0: drawn whole, as before.
  virtual void setLodFade(float in, float out, float band) { (void)in, (void)out, (void)band; }
  // Grass (grass.h): the clump drawn once per instance in `instances` (only
  // the first `count` of them if count >= 0), scene pass only. Ignored where unsupported.
  virtual void drawGrass(const Mesh& clump, const Mesh& instances, int count = -1) { (void)clump, (void)instances, (void)count; }
  // The sward (grass.h), a square's first `count` clumps, `dist` from the
  // camera: to be sorted by the graphics card, each clump drawn as the one
  // of `levels` (n of them) its own distance asks for, or not at all. False
  // where that can't be done: the square is then drawn with drawGrass.
  virtual bool drawSward(const Mesh* levels, int n, const Mesh& instances, int count, float dist) {
    (void)levels, (void)n, (void)instances, (void)count, (void)dist;
    return false;
  }
  // Incidental detail (detail.h): `model` drawn once per instance in
  // instances[first, first + count). Both passes. Ignored where unsupported.
  virtual void drawDetail(const Mesh& model, const Mesh& instances, int first, int count) { (void)model, (void)instances, (void)first, (void)count; }
  // A model in patches (patches.h) drawn so, each instance's every patch only
  // as fine as shows; at: where each of the `count` stands, and in w its size.
  // Only where takesPatches() says so; elsewhere draw its whole models.
  virtual bool takesPatches() const { return false; }
  virtual void drawPatches(const Mesh& model, const Mesh& instances, int first, int count, const Vector4* at) {
    (void)model, (void)instances, (void)first, (void)count, (void)at;
  }
  // Around instanced draws that go through the depth pre-pass too (the
  // trees: their stacked leaf cards). The small things on the ground don't:
  // drawing them twice cost more than the overdraw it saved.
  virtual void setDetailPrepass(bool) {}
  // Set by the renderer while it draws the far shadow map with the near
  // map in use (so only what's past the near map reads it): full detail
  // only within ViewTuning::farMapDetail there.
  bool farShadowMap = false;
  // Set by the renderer for a near shadow map it keeps between frames:
  // the still world drawn (castWorld) on the frames it is redrawn, and the
  // rider (castRider) every frame over a copy of it.
  bool castWorld = true, castRider = true;
  // Set while the kept ground is drawn (ground_cache.h): only the land and
  // what lies on it as land does (Scenery::groundTiles).
  bool groundOnly = false;
  // The small things on the ground (Scenery::detail) drawn too (not into
  // the canopy map, which wants only what stands overhead: the trees).
  bool castDetail = true;
};

// The rider's wake (wake.h): this many points, the bike's two wheels then
// the line it has just ridden (world.hlsli's Frame.wake).
constexpr int kWakePoints = 16;

// One particle of dust, spray, mud, snow or a leaf (particles.h), as the
// renderer draws it: a little square facing the camera.
struct ParticleInstance {
  float pos[3];  // its middle, world metres
  float size;    // half its width
  float col[4];  // its colour (sRGB 0..1) and how solid (alpha)
  // x: its turn in the picture (radians); y: what it is (0 a soft puff of
  // dust, snow or mist, 1 a fleck of mud, a grain or a droplet, 2 a leaf or
  // a petal); z: how wide of its height (a leaf turning edge-on); w: how
  // wet and shiny (droplets).
  float misc[4];
};

// Everything about a frame but its meshes.
struct FrameView {
  Camera3D cam{};
  Vector3 shadowCentre{};
  float shadowExtent = 400;
  Light light;
  Lens lens;
  float time = 0;
  WindNow wind;                      // the one wind (wind.h), and where on the stage it gets to (null: everywhere)
  const WindMap* windMap = nullptr;
  const struct SkyMap* skyMap = nullptr;  // the stage's land, for how much of the sky a hollow sees (sky_map.h); null: open
  Vector4 horizon{0, 0, 1e9f, 2e9f};        // xy: centre (x, z); z, w: haze from, haze full
  // Where the bike is and has just been (RiderWake::put): xyz on the
  // ground, w how strongly it still pushes the plants aside (0: none).
  // All 0: no wake (the shaders skip it).
  Vector4 wake[kWakePoints]{};
  // Mud and dust on the rider and the bike (core/rider_dirt.h): its colour
  // (rgb, linear) and how much of it (w: 0 none .. 1 caked); and how it
  // lies: x its wet sheen, y how soft its edges (spattered mud 0.1 .. a
  // film of dust 0.7), z how far it hides what is under it.
  Vector4 riderMud{}, riderMudLook{};
  // The particles (particles.h), drawn last over the scene, furthest first;
  // owned by the game for the frame.
  const ParticleInstance* particles = nullptr;
  int particleCount = 0;
  // The streams near the rider as worked out (stream_sim.h), drawn in the
  // water's pass in place of the land's own there; null: none. The game's
  // for the frame, as the particles are.
  const struct StreamSurface* streams = nullptr;
  const struct StreamSurface* rivers = nullptr;  // and the wide rivers'
};

// raylib's BeginMode3D/rlSetClipPlanes maths, for whoever needs a camera's
// matrices without a GL context: OpenGL-style clip space (z -1..1).
Matrix viewMatrix(const Camera3D& cam);
Matrix projectionMatrix(const Camera3D& cam, float aspect, double nearPlane, double farPlane);
// Where a world point lands on a w x h screen (pixels, y down), as
// raylib's GetWorldToScreenEx.
Vector2 worldToScreen(Vector3 p, const Camera3D& cam, int w, int h, double nearPlane = 1, double farPlane = 20000);
