// The game's Direct3D 12 renderer, for the Xbox app and the desktop exe:
// the same passes as cycle-trainer's OpenGL one.
//
//   1. Shadow map: the sun's orthographic view, depth only.
//   2. The lit scene: the sky, then the world (world_vs/ps), optionally
//      multisampled and resolved, at the render scale.
//   2d. The 2D (HUD, menus): core/draw2d.h's list for the frame, if any,
//      into an overlay at the output's size, for the composite.
// Then compute passes (*_cs.hlsl), on a compute queue of their own so that
// they overlap the next frame's shadow maps and scene ("async compute"):
//   3. Ambient occlusion (ao_cs) at half size from the world's distances,
//      smoothed (ao_blur_cs); then the resolve (resolve_cs): the sky light
//      it shuts out taken off the scene, and temporal antialiasing (the
//      frame, drawn a sub-pixel off each time, blended into the history of
//      the last ones). The main queue's next scene waits for this much.
//      With temporal upscaling (upscale_cs, the default) the history is at
//      the output's size, however small the scene was drawn, and so is
//      everything after it.
//   4. Bloom: a chain of half-size levels down and back up; the exposure
//      from the smallest (exposure_cs); the tilt-shift's blur at half
//      resolution, across then down (skipped with no tilt-shift).
//   5. Composite: exposure, FXAA, tilt-shift, bloom, the grade and the 2D,
//      at the output size.
// A third queue (direct, high priority) copies the output to the swap chain
// and presents it once the composite is done. With asyncCompute off, the
// compute passes go on the main queue after the scene instead, as before.
//
// The output is copied to a swap chain (a window, or the Xbox's CoreWindow),
// or read back to a PNG with no window at all (CI renders with WARP).
//
// Meshes go up through the MeshBackend (core/rl.h) this installs: each is a
// vertex buffer of position, colour and normal.
//
// The 3D is drawn in linear HDR (16-bit float) and tone-mapped in the
// composite. Three frames are in flight: the CPU records the next while the
// GPU draws the last, so only what the CPU writes each frame (constants,
// the 2D's vertices, the command allocator) is kept per frame. The GPU
// times each pass (gpuTimes()).
#pragma once
#include <atomic>
#include <condition_variable>
#include <deque>
#include <cstdint>
#include <deque>
#include <functional>
#include <initializer_list>
#include <map>
#include <memory>
#include <unordered_map>
#include <mutex>
#include <string>
#include <future>
#include <thread>
#include <vector>

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <d3d12.h>
#include <dxgi1_6.h>
#include <windows.h>
#include <wrl/client.h>

#include "geo_cull.h"
#include "mesh_patches.h"
#include "patches.h"
#include "pipelines.h"
#include "scene.h"
#include "skylight.h"

class Renderer {
 public:
  // The scene's depth drawn first (cheap, leaves cut out), so the lit
  // pass shades each pixel once however many leaf cards overlap it. Dense
  // woods: crowns 15-25 m tall filling the screen. Off: one lit pass, as
  // before (launch args --prepass off, to time against).
  bool depthPrepass = true;
  // The shadow maps (on unless timing against how it was: the GPU probe).
  // linear: the leaves' cut-outs read with one bilinear sample, not the 8x
  // anisotropic filter. solidLand: the land drawn with no pixel shader.
  bool shadowLinearCutout = true, shadowSolidLand = true;
  // The lit pass's shadow filter: 2 x 2 reads (each the hardware's own 2 x 2
  // compare) rather than 3 x 3.
  bool shadowPcfLite = false;
  // The near shadow maps redrawn every Nth frame (1: every frame), kept in
  // between. They hold the still world only: the rider has a map of their
  // own, drawn every frame.
  int shadowNearEvery = 2;
  // Each biome's own photo-scanned ground (Light::ground: its rock, trail
  // and turf, and patches of a second layer through them). Off: the one
  // shared set everywhere, as before (launch args --ground old; the probe).
  bool scannedGround = true;
  // The trees' bark close by from the full-size scans (core/bark.h,
  // world_ps barkMaterial), and their relief (parallax occlusion mapping)
  // nearer still. Off: the atlases' narrow strips, as before (launch args
  // --bark new|flat|old; the probe).
  bool fullBark = true, barkRelief = true;
  // For the GPU probe's timings only (the picture is wrong with them on).
  bool probeNoCloudShadows = false, probeNoMeanReads = false;
  // The weather's parts left out, to time what each costs (GPU probe):
  // the mist, the wet ground and puddles, the falling rain.
  bool probeNoMist = false, probeNoWet = false, probeNoRain = false;
  bool probeNoFront = false;     // a shower's rain cloud all over the sky, not a front with an edge (core/weather.h Front)
  bool probeFairClouds = false;  // the fair day's cloud whatever the weather's
  // Light shafts (shafts_ps): the sunlight the haze and mist scatter,
  // shadowed, so beams show through the trees. Off: as before (probe).
  bool lightShafts = true;
  // Volumetric fog (froxel_ps, froxel_cs: the mist and the beams' haze in
  // a grid over the view, realism step 5): the mist in 3D drifts, lit and
  // shadowed, hiding what's behind it. Off (--fog old): the mist worked
  // out per pixel and the beams by shafts_ps, as before.
  bool volumetricFog = true;
  // What the rider and the bike are made of (world_ps; tools/rider/atlas.py
  // LOOK, the green of their atlases' surface map): cloth with a nap that
  // catches the light at a glancing angle, lacquered paint and a lens that
  // mirror the sky, bare metal. Off (--rider-look old): all lit as one
  // matt plastic, as before.
  bool riderLook = true;
  // Reflections (mirror.hlsli): still water, the trail's mud puddles and
  // the rain's puddles mirror the scene drawn so far, else the canopy
  // overhead (the canopy map), else the sky with its clouds; the rain's
  // puddles by reflect_ps after the scene. Off: as before (water by its
  // own shorter march, puddles on the land the sky only; launch args
  // --reflect off; the probe).
  bool reflections = true;
  // Meshes arrive as triangle soup, three vertices a triangle. As each goes
  // up, vertices that are the same to the byte are kept once and the
  // triangles made by index, so the GPU runs the vertex shader on each
  // once (two to three times fewer in the Autumn woods, measured) and the
  // buffers are about half the size. Off: every vertex kept, as before
  // (for meshes sent after it is set; to time against).
  bool weldMeshes = true;
  // Meshes start in upload buffers, memory the CPU writes and the GPU reads
  // through its slower path; those that last are copied into the GPU's own
  // (moveMeshes). Off (--mesh-heap upload): read where they are, as before.
  bool moveMeshesIn = true;

  // draw(pass, viewProj, camViewProj, out): draw everything for this pass.
  // Both matrices are raymath's (OpenGL clip space), as the culling expects.
  using DrawFn = std::function<void(Pass, const Matrix& viewProj, const Matrix& camViewProj, SceneSink& out)>;

  Renderer();
  ~Renderer();
  // WARP if asked, or if no GPU makes a feature level 11.0 device. Installs
  // the mesh backend.
  bool init(bool warp, std::string* err);
  bool attachHwnd(HWND hwnd, int w, int h, std::string* err);
  bool attachCoreWindow(IUnknown* coreWindow, int w, int h, std::string* err);
  // The output's size (and the swap chain's, if any).
  bool resize(int w, int h, std::string* err);
  // Shadow map size, the 3D picture's resolution (of the output's) and
  // antialiasing samples (0 none: FXAA only). A sample count the card
  // can't do falls back to none.
  // With temporal antialiasing on (the default) multisampling is not used.
  bool setQuality(int shadowMap, float scale, int msaa, std::string* err);
  bool setTemporalAA(bool on, std::string* err) {
    if (on == taa_) return true;
    taa_ = on;
    return !output_[0] || makeTargets(err);
  }
  bool temporalAA() const { return taa_; }
  // Temporal upscaling (upscale_cs): a 3D picture smaller than the output's
  // is built up to the output's size in the antialiasing's history, from
  // samples that fall somewhere new each frame. Off (launch args --upscale
  // old; the probe): the antialiasing at the 3D picture's size, stretched
  // to the output by the composite, as before. Needs temporal antialiasing.
  bool setTemporalUpscale(bool on, std::string* err) {
    if (on == upscale_) return true;
    upscale_ = on;
    return !output_[0] || makeTargets(err);
  }
  bool upscaling() const { return upscale_ && taa_; }
  // The passes after the scene on a compute queue of their own, overlapping
  // the next frame's shadow maps and scene (on), or on the main queue after
  // the scene (off). Read each frame: launch args --async on|off, to time it.
  bool asyncCompute = true;
  // The ambient occlusion (ao_cs, ao_blur_cs; the resolve takes nothing
  // off without it): off only for the GPU probe, to time it.
  bool ambientOcclusion = true;
  // Bounced light (gi_cs, gi_blur_cs): the shade takes the colour of what
  // it sees round it (green under the trees, warm off sunlit ground)
  // instead of only the sky's and the ground's colours. Off: as before
  // (launch args --gi off; the probe).
  bool globalIllumination = true;
  // Its other half: the canopy overhead (a map of it from straight above,
  // canopy_vs/ps/cs) takes the sky's light out of the shade under the
  // trees and puts the leaves' green in. Off: the screen's bounce only
  // (the probe; with globalIllumination off, neither).
  bool canopyLight = true;
  // The volumetric clouds (clouds_cs, cloud_shape.hlsli): big cumulus
  // marched at a quarter of the picture's size and built up over frames,
  // shaped by the weather (core/weather.h CloudLook). Off: the old,
  // smaller clouds marched in the sky's own pass (launch args --clouds
  // old; the probe).
  bool volumetricClouds = true;

  // The camera jumped (a shot list's next picture: shot_list.h): what is
  // carried from frame to frame starts again on the next one, the
  // antialiasing's history, the exposure (straight to the new view's), the
  // kept shadow maps, the canopy map and the clouds' build-up.
  void cut();
  // Present's sync interval: 1 waits for a vblank (as always); 0 doesn't,
  // so a shot list's settling frames go as fast as the GPU draws them.
  int presentInterval = 1;
  // Motion blur (mblur_cs): the frame smeared along its motion, a 108
  // degree shutter. On by default (--motion-blur off: as before).
  bool motionBlur = true;
  // Saved pictures: a JPEG's quality (1-100), and whether they're written
  // on a thread of their own (each as name.part, renamed when done, so a
  // reader never sees half of one) while the next frames are drawn.
  // finishShots() waits for the last.
  int jpegQuality = 88;
  bool shotsInBackground = false;
  bool finishShots(std::string* err = nullptr);

  // The load, spread out behind the first screen (the Xbox app). With both
  // set before init, init makes only what the 2D needs. From startLoading()
  // the pipelines are compiled and the material textures read, each on a
  // thread of its own (after every target is made: the Xbox's driver makes
  // no texture while it compiles, and four seconds went on waiting for it).
  // Until ready() flatFrame() draws the 2D alone
  // (over black, with no world). finishLoading (the main thread) waits for
  // what's left and puts it in place; frame() does so itself.
  // Not set (the desktop): init does it all.
  bool deferPipelines = false;
  bool deferMaterials = false;
  void startLoading();
  bool ready() const;  // finishLoading wouldn't wait
  bool finishLoading(std::string* err = nullptr);
  bool flatFrame(std::string* err = nullptr);

  // One frame. badge: a small square of this colour in the top left corner
  // (alpha 0: none). shotPath: also save the frame as a PNG (a JPEG if it ends .jpg).
  bool frame(const FrameView& view, const DrawFn& draw, const float badge[4] = nullptr, const std::string& shotPath = "",
             std::string* err = nullptr);

  // Before the app is suspended: every frame finished, everything released
  // that waits on one, and the driver asked to give back what it can.
  // resume() undoes nothing yet; it is there for the host to pair with it.
  void suspend();
  void resume() {}

  // The GPU's time per pass in milliseconds, averaged over the last frames
  // (all 0 until the first frames come back, or where timing isn't
  // supported).
  // With async compute, total is the main queue's frame (from the shadow
  // maps to the 2D, waits included: the scene waits for the last frame's
  // resolve) plus the present queue's copy: the passes on the compute queue
  // count only where the main queue waited for them. wait: that wait.
  struct GpuTimes {
    float shadow = 0, scene = 0, ao = 0, blur = 0, composite = 0, ui = 0, total = 0;
    float wait = 0;
    float worst = 0;  // the slowest single frame of the last 300 (5 s at 60 fps)
    int frames = 0;  // how many frames are in the average so far
    // The last finished frame's alone, in the same order (shadow, scene,
    // ao, blur, composite, ui, total): for the performance report.
    float last[7] = {};
  };
  const GpuTimes& gpuTimes() const { return gpu_; }
  // "GPU 9.1 ms (worst 12.0): shadow 1.2, scene 5.3, blur 0.4, composite 0.6, 2D 0.2"
  std::string gpuLine() const;
  // Last frame's work: draws and triangles in the shadow cascades and the
  // scene, and the picture's size. "shadow 812 draws 1.2M tris, scene ..."
  struct DrawStats {
    int shadowDraws = 0, sceneDraws = 0;
    long shadowTris = 0, sceneTris = 0;
  };
  const DrawStats& drawStats() const { return stats_; }
  std::string drawLine() const;
  std::string skyLine() const;  // what the sky field's frames cost over the others, with "; " after; empty: off
  // What the GPU left out of the last frame (geo_cull.h), as it counted it. Waits for it to finish: for a picture's log, not a ride.
  std::string cullLine();
  // Of frame()'s time on the CPU, how much (ms, smoothed) it spends waiting:
  // for the GPU to finish the frame before last, and in Present for vsync.
  float waitMs() const { return waitMs_; }
  float lastWaitMs() const { return lastWaitMs_; }  // the last frame's alone
  // Video memory this process uses, and the budget the OS gives it, in MB
  // (DXGI QueryVideoMemoryInfo, local segment). False if not known.
  bool videoMemory(float* usedMB, float* budgetMB) const;
  // How much of the meshes is in the GPU's own memory (moveMeshes), for the log.
  std::string meshHeapLine() const;

  // The plant atlases held at once (the plant pool: only those the meshes
  // on the GPU use, read in as they come; one slot is the blank one).
  // 0: every atlas held, all the time, as before. Set before init. A stage
  // uses at most 13 (2026-12-22, every biome, mtb and road), a ride holds
  // two stages, the rider and the animals a few more: 48 leaves room, at
  // 3.3 MB a slot (158 MB, against 410 MB for all of them).
  int plantPoolSlots = 48;
  // The photo materials held at once (the photo pool), the same way: the
  // ground of the stage ridden and of the next, and the bark of the trees
  // on the GPU. 0: all of them, all the time, as before (and without the
  // plant pool, which says what trees there are). 11.2 MB each. Any one
  // biome uses at most 18 of the 41, any two 28, all but one pair 26 or
  // fewer (2026-12-23); past that some bark waits, drawn from the trees'
  // own atlases, till the stage behind has gone.
  int photoPoolSlots = 26;
  // Whether the photo materials loaded, and if not why not.
  bool materialsLoaded() const { return materialsLoaded_; }
  const std::string& materialNote() const { return materialNote_; }

  std::string adapterName() const { return adapter_; }
  bool isWarp() const { return warp_; }
  int width() const { return outW_; }
  int height() const { return outH_; }
  int msaaSamples() const { return samples_; }
  long meshBytes() const;  // vertex memory in use
  // The meshes that got no memory on the GPU, so aren't drawn: "" if none.
  std::string meshTrouble() const;

  static constexpr int kBloomLevels = 6;  // half size each, from half the scene's
  // Frames in flight. Three: with the passes after the scene on the compute
  // queue and the copy on the present queue, a frame is done (and its slot
  // free) only well into the next one's scene; with two, the CPU waited for
  // that and the main queue sat idle meanwhile (0.1.413's Scenery tour:
  // 42 ms frames at 22 ms of GPU over the Alpine summit).
  static constexpr int kFrames = 3;

  // How far the GPU has got, noted as it goes (mark): 0 not at all, 1 after each pass, 2 every eighth draw too (and
  // each stage's first frames logged): --gpu-marks off|passes|draws.
  int gpuMarks = 1;
  // Each frame waits till the patches of every mesh drawn so far are made
  // (mesh_patches.h), instead of drawing those whole meanwhile: for pictures
  // and the GPU probe, which want the same thing every time.
  bool patchesFirst = false;
  // Why the GPU went, how far it had got, and the memory in use: for the log when a call fails ("": it hasn't gone).
  std::string lost() const;
  // Each of the first frames' (and of each stage's) progress on the GPU, for the log ("": enough said, or not asked for).
  std::string firstFrames();

 private:
  template <class T>
  using Com = Microsoft::WRL::ComPtr<T>;
  // A mesh's clusters of kClusterTris triangles (core/geo_cull.h), in its own
  // buffer after its indices: a ball round each.
  struct Clusters {
    D3D12_GPU_VIRTUAL_ADDRESS at = 0;  // the buffer
    UINT indexAt = 0, ballsAt = 0;     // in it, bytes: its indices, the balls
    UINT count = 0;                    // how many; 0: drawn whole
  };
  // A mesh's patches (core/mesh_patches.h), in a buffer of their own: the
  // indices, then the patches. The vertices are the mesh's.
  struct FinePatches {
    Com<ID3D12Resource> buffer;
    D3D12_GPU_VIRTUAL_ADDRESS at = 0;  // where in it, or in a block of the GPU's own memory (moveMeshes)
    UINT patchesAt = 0, bytes = 0;
    int block = -1;  // as GpuMesh's
    UINT blockOff = 0, blockBytes = 0;
    MeshPatches made;  // (what the CPU asks of them: `coarser` and `round`)
  };
  static constexpr UINT kNoArgs = ~0u;  // a draw the CPU counted, not the GPU (drawCounted)
  // A mesh on the GPU: its vertices, each once, and after them in the same
  // buffer the indices that make its triangles of them (uploadMesh).
  // What a mesh is all made of, and so the shortest of the world's pixel
  // shaders that draws it as world_ps would: textured plants (not the rider:
  // plant_ps); things with neither a plant's texture nor the land's texture
  // coordinates, one photo to a triangle (thing_ps); no plants (land_ps);
  // or some of each (world_ps).
  enum class MeshLook { Mixed, Plants, Things, Land };
  static constexpr int kLooks = 3;  // (the instanced models': not the land's)
  static MeshLook lookOf(const uint8_t* packed, const UINT* corner, UINT n);
  struct GpuMesh {
    Com<ID3D12Resource> vb;
    D3D12_VERTEX_BUFFER_VIEW view{};
    D3D12_INDEX_BUFFER_VIEW index{};
    UINT count = 0;  // indices: three per triangle
    UINT verts = 0;  // vertices in the buffer (a set of poses: in each)
    UINT poses = 0;  // how many poses, one after another in the buffer (uploadMorph), else 0
    UINT bytes = 0;  // the whole buffer's
    UINT spare = 0;  // its size if it goes back to spares_ when unloaded, else 0
    uint8_t* mapped = nullptr;  // (kept mapped while a spare, and a growing mesh's)
    UINT room = 0;   // a growing mesh's capacity in vertices (reserveMesh), else 0
    UINT arenaOff = 0, arenaBytes = 0;  // its place in arena_ (bytes 0: not there)
    int block = -1;          // which of blocks_ it is in (moveMeshes), else -1
    UINT blockOff = 0, blockBytes = 0;
    MeshLook look = MeshLook::Mixed;  // which pixel shader can draw it
    bool stone = false;            // all of it under the rock photo
    std::vector<uint8_t> atlases;  // the plant atlases its vertices use (the plant pool's references)
    CullBall ball;                 // round its vertices (cull_instances_cs)
    Clusters clusters;             // its clusters (cull_clusters_cs), if it has any
    std::shared_ptr<const FinePatches> fine;  // its patches, once made (makeMeshPatches)
    bool fineAsked = false;
    const PatchModel* patches = nullptr;  // a model in patches (uploadPatches): the indices are its patches',
    UINT patchesAt = 0;                   // and the patches themselves are here in the buffer (cull_patches_cs)
  };
  class Sink;
  friend class Sink;

  bool makePipelines(std::string* err);
  // assets/materials/{albedo,normal,surface}.dds into texture arrays.
  bool loadMaterials(const std::string& dir, std::string* err);
  bool finishMaterials(std::string* err);
  struct PendingArray {
    Com<ID3D12Resource> tex;
    DXGI_FORMAT format = DXGI_FORMAT_UNKNOWN;
    int mips = 0, layers = 0;
    bool ok = false;
    std::string err;
  };
  struct TextureStream;
  bool openStream(TextureStream& s, UINT64 bytes, std::string* err);  // an upload buffer of so many bytes, and its list
  bool flushStream(TextureStream& s, std::string* err);
  bool streamArray(const std::string& path, PendingArray& p, TextureStream& s);
  void streamMaterials(const std::string& dir);
  void viewArray(const PendingArray& p, Com<ID3D12Resource>& out, int srvSlot);
  std::vector<PendingArray> pending_;
  std::future<void> materialJob_;
  bool materialsAsked_ = false;            // startMaterials has been called
  std::string materialDir_, materialRead_;  // where from; how much and how fast (the job's, read once it's done)
  std::atomic<bool> stopLoading_{false};   // the game is closing
  Com<ID3D12Resource> matAlbedo_, matNormal_, matSurface_;
  int matLayers_ = 0;  // how many layers the photo arrays loaded hold
  Com<ID3D12Resource> plantAlbedo_, plantNormal_, plantSurface_;  // plants_*.dds, the same way
  bool materialsLoaded_ = false, plantsLoaded_ = false, impostorsLoaded_ = false;
  Com<ID3D12Resource> impAlbedo_, impNormal_;  // impostor_*.dds (far trees)
  std::string materialNote_;
  // The pipelines, and the job making all but the 2D's; no pipeline below
  // may be touched till finishPipelines has seen it done.
  Pipelines pipes_;
  std::future<bool> pipelineJob_;
  bool pipelinesAsked_ = false, pipelinesMade_ = false;
  void startPipelines();
  void startMaterials();
  std::string pipelineErr_;
  bool finishPipelines(std::string* err);
  void addWorldPipelines(int samples);
  void tidyWorldPipelines();
  Com<ID3D12PipelineState> worldPipeline(int samples, std::string* err);
  bool makeShadow(int size, std::string* err);
  ID3D12PipelineState* shadowCutoutPso() const { return (shadowLinearCutout ? depthLinPso_ : depthPso_).Get(); }
  bool makeTargets(std::string* err);
  Com<ID3D12Resource> texture(int w, int h, DXGI_FORMAT f, D3D12_RESOURCE_FLAGS flags, D3D12_RESOURCE_STATES state,
                              int samples, const D3D12_CLEAR_VALUE* clear, std::string* err, const char* what);
  void transition(ID3D12Resource* r, D3D12_RESOURCE_STATES from, D3D12_RESOURCE_STATES to);
  static void barrier(ID3D12GraphicsCommandList* l, ID3D12Resource* r, D3D12_RESOURCE_STATES from,
                      D3D12_RESOURCE_STATES to);
  void waitIdle();
  // A compute pass: up to 8 textures in (t0..t7) and 2 out (u0, u1), viewed
  // in this frame's part of the ring, constants (post.hlsli's a..f), and
  // groups of 8 x 8 over w x h (or exactly gx x gy groups, if given).
  void compute(ID3D12GraphicsCommandList* l, ID3D12PipelineState* pso, std::initializer_list<ID3D12Resource*> in,
               std::initializer_list<ID3D12Resource*> out, const float* k, int w, int h, int gx = 0, int gy = 0, int gz = 1);
  // k: the constants (post.hlsli's a, b, c, ...), 12 unless said.
  void fullscreen(ID3D12PipelineState* pso, D3D12_CPU_DESCRIPTOR_HANDLE rtv, int w, int h, const float* k,
                  int srvTable, int constants = 12);
  D3D12_CPU_DESCRIPTOR_HANDLE rtv(int i) const;
  D3D12_CPU_DESCRIPTOR_HANDLE dsv(int i) const;
  D3D12_GPU_DESCRIPTOR_HANDLE srv(int i) const;  // in the set frames read now
  D3D12_CPU_DESCRIPTOR_HANDLE srvCpu(int i, int set) const;
  void srvAll(int i, ID3D12Resource* r, const D3D12_SHADER_RESOURCE_VIEW_DESC* d);  // every set

  static unsigned uploadMesh(const Mesh& m);
  static unsigned uploadMorph(const Mesh* frames, int count, const uint32_t* corner, int corners);
  static unsigned uploadPatches(const Mesh& vertices, const PatchModel& model);
  unsigned keepMesh(const Mesh& m, const uint8_t* packed, UINT unique, UINT poses, const uint32_t* corner, UINT n, const PatchModel* patches = nullptr, bool inArena = false);
  static void unloadMesh(unsigned handle);
  static void flushMeshes();  // (FreeUnloadedMeshes)
  static unsigned meshFailed(HRESULT h, UINT bytes);  // notes it (meshTrouble) and returns 0
  static unsigned reserveMesh(int capacity);
  static void appendMesh(unsigned handle, const Mesh& part, int at);
  static bool settleMeshes(bool wait);
  // The plant pool (renderer.cpp PlantPool): the plant atlases as slots of
  // three arrays, each read in from plants_*.dds when a mesh first uses it.
  bool openPlantPool(const std::string& dir, std::string* err);
  void notePlants(const Mesh& m, std::vector<uint8_t>& atlases);  // which it uses; references them
  void dropPlants(const std::vector<uint8_t>& atlases);
  bool servicePlants(bool tick, uint32_t* table);  // the main thread, before a frame's constants: reads started, finished ones to copy
  void copyPlants();     // into this frame's list, first
  std::unique_ptr<struct PlantPool> pool_;
  // The photo pool (renderer.cpp PhotoPool): the ground and bark photos as
  // slots of the material arrays, read in as the stages and trees need them.
  bool openPhotoPool(const std::string& dir, std::string* err);
  static void wantGround(const int* layers, int count);  // the stage going up next (any thread)
  // Works out what is needed and starts reading what isn't in: whether all of
  // it is (or can't be yet). The main thread each frame, before its constants:
  // `now` its ground's photos, `at` filled in with each layer's slot or -1.
  bool servicePhotos(const std::vector<int>* now, int* at);
  void readPhotos();                               // the reading job
  void waitPhotos();                               // for that job, if any (stopLoading_ set: soon)
  bool readPhoto(int layer, int slot, TextureStream& s);
  std::unique_ptr<struct PhotoPool> photos_;
  bool makeArena(std::string* err);

  Com<IDXGIFactory4> factory_;
  Com<ID3D12Device> device_;
  Com<ID3D12CommandQueue> queue_;
  // Timestamps per frame: main queue start, after the shadow maps, the
  // scene's start (after the wait), after the scene, after the 2D; compute
  // start, after the resolve, after bloom and blur, after the composite;
  // present queue start and end.
  static constexpr int kStamps = 11;
  // The compute queue (the passes after the scene), with its own fence,
  // and the present queue (the copy to the swap chain, then Present), and
  // theirs. resolveDone_: the compute fence's value once the last frame's
  // resolve is done (the next scene overwrites what it reads).
  Com<ID3D12CommandQueue> computeQueue_, presentQueue_;
  Com<ID3D12CommandAllocator> computeAlloc_[kFrames], presentAlloc_[kFrames];
  Com<ID3D12GraphicsCommandList> computeList_, presentList_;
  Com<ID3D12Fence> computeFence_, presentFence_;
  uint64_t computeValue_ = 0, presentValue_ = 0, resolveDone_ = 0;
  uint64_t mainFrameFence_[kFrames] = {};  // the main queue's last value for each slot (meshes released after it)
  void waitOn(ID3D12Fence* f, uint64_t value);
  // The compute passes' views: per frame slot, written as each frame is
  // recorded, after the shader-visible sets.
  static constexpr int kRing = 320;  // (a pass takes kComputeTable: 11)
  int ringAt_ = 0;
  Com<ID3D12CommandAllocator> alloc_[kFrames];
  Com<ID3D12GraphicsCommandList> list_;
  Com<ID3D12Fence> fence_;
  HANDLE fenceEvent_ = nullptr;
  std::atomic<uint64_t> fenceValue_{0};  // the last value signalled
  uint64_t frameFence_[kFrames] = {};     // what each frame's slot signalled last, on the present fence
  int slot_ = 0;                          // the frame being recorded
  void waitFor(uint64_t value);
  // What no frame in flight can still be reading; idle: every frame is
  // finished and none is being recorded.
  void releaseDead(bool idle);
  bool recording_ = false;
  static constexpr uint64_t kPendingFence = ~uint64_t(0);  // not yet in a submitted frame
  Com<ID3D12QueryHeap> stamps_;
  Com<ID3D12Resource> stampsBack_;
  uint64_t stampHz_ = 0;
  bool stampsPending_[kFrames] = {};
  // How far the GPU has got: after each pass a list writes its number into
  // memory the CPU can read, one for each queue (main, compute, present),
  // so that when the GPU goes the log can name the pass it was in.
  void mark(ID3D12GraphicsCommandList* l, const char* what);
  std::string marksLine() const;
  // A draw recorded on the main list: every kDrawMark-th gets a mark of its own.
  void drew(const char* what) {
    if (gpuMarks > 1 && ++drewAt_ % kDrawMark == 0) mark(list_.Get(), what);
  }
  static constexpr uint32_t kDrawMark = 8;
  uint32_t drewAt_ = 0, markFrom_ = 0;
  std::atomic<bool> markStage_{false};  // a stage has gone up (perhaps on its own thread) since the last frame
  void nextMarks();
  static constexpr int kMarkFrames = 8, kMarks = 900;
  Com<ID3D12Resource> marks_;
  const volatile uint32_t* marksRead_ = nullptr;
  const char* markName_[kMarkFrames][kMarks] = {};
  uint32_t markFrame_ = 0, markAt_ = 0;
  uint32_t markLast_[3] = {};  // what each queue was last asked to write
  bool stampsAsync_[kFrames] = {};  // whether that frame's compute passes were on the compute queue
  GpuTimes gpu_;
  float gpuRecent_[300] = {};  // the last 300 frames' totals, for the worst of them
  int gpuAt_ = 0;
  DrawStats stats_, counting_;
  float waitMs_ = 0, lastWaitMs_ = 0;
  void readStamps(int slot);
  Com<IDXGISwapChain3> swap_;

  Com<ID3D12RootSignature> worldSig_, postSig_, computeSig_;
  Com<ID3D12PipelineState> depthPso_, depthLinPso_, depthSolidPso_, skyPso_, uiPso_, skyLutPso_;
  Com<ID3D12PipelineState> blurPso_, compPso_, bloomDownPso_, bloomUpPso_, exposurePso_, aoPso_, aoBlurPso_, resolvePso_, upscalePso_, giPso_, giBlurPso_;
  // Contact shadows (contact_cs, core/lighting.h gContactShadows): worked
  // out from the depth pre-pass, read by the lit pass (t15).
  Com<ID3D12PipelineState> contactPso_, mblurPso_;
  Com<ID3D12Resource> contact_;
  // The world's second target (ambient light, distance from the camera),
  // and the ambient occlusion at half size, raw and smoothed.
  Com<ID3D12Resource> aux_, auxMsaa_, ao_, aoBlur_;
  // The bounced light at quarter size: raw, its distances, and smoothed.
  Com<ID3D12Resource> gi_, giDist_, giBlur_;
  // The canopy map (makeCanopy): depth and colour from straight above, and
  // blurred (colour times cover, cover; the tops' height). Where it was
  // drawn (canopyAt_: the snapped centre), whether it holds anything yet,
  // and frames since.
  bool makeCanopy(std::string* err);
  Com<ID3D12Resource> canopyDepth_, canopyCol_, canopyBlur_, canopyTop_;
  // The volumetric clouds: their noise (shape 128^3, detail 32^3) and
  // weather map (512^2), baked at the first frame (cloudBaked_); the
  // quarter-size march (cloudFresh_) and the half-size picture built up
  // from it, two in turn (cloudPic_, the newest cloudPicAt_; cloudValid_:
  // the older one can be reprojected, from the camera's last view
  // cloudPrev_: forward, right and up scaled as the sky's).
  bool makeClouds(std::string* err);
  Com<ID3D12Resource> cloudShape_, cloudDetail_, cloudMap_, cloudFresh_, cloudPic_[2];
  Com<ID3D12PipelineState> cloudNoisePso_, cloudMapPso_, cloudsPso_, cloudsTcPso_;
  bool cloudBaked_ = false, cloudValid_ = false;
  int cloudPicAt_ = 0, cloudFrame_ = 0;
  Vector3 cloudPrev_[3] = {};
  Com<ID3D12PipelineState> canopyPso_, canopyBlurPso_;
  Vector3 canopyAt_{};
  bool canopyValid_ = false;
  int canopyFrame_ = 0;
  // The sky each point round the rider sees (sky_field.hlsli; core/sky_map.h
  // gSkyField), worked out whenever the canopy map is drawn again: the
  // undersides and the land from straight above, the columns between with
  // their colour and the sun on them, the grid (visibility, the light of
  // what hides it), and the stage's land beyond (whose: skyWideOf_).
  bool makeSkyField(std::string* err);
  bool uploadSkyMap(const struct SkyMap& m, std::string* err);
  Com<ID3D12Resource> canopyLow_, skyLand_, skyColumns_, skyColour_, skySun_, skyGrid_[2], skyWideLand_, skyWide_;
  // (Worked out in steps, one a frame, in skyNext_ and skyLand_, and copied
  // to skyGrid_ and skyLandNow_, which the passes read, when whole.)
  Com<ID3D12Resource> skyNext_[2], skyLandNow_;
  Com<ID3D12PipelineState> canopyLowPso_, canopyLowDetailPso_, skyColumnsPso_, skySunPso_, skyTracePso_;
  const struct SkyMap* skyWideOf_ = nullptr;
  const float* skyWideData_ = nullptr;
  bool skyFieldValid_ = false;
  Vector3 skyAt_{};   // where the grid in use is centred (a canopyAt_)
  int skyStep_ = -1;  // the step under way (-1: none)
  // The parts of the grid to trace this time, one a step (the first point's
  // column and row, how many of each), and how far the rest is moved over
  // from the grid in use (points; 0, 0: nothing is kept).
  struct SkyPart { int x, z, w, h; };
  std::vector<SkyPart> skyParts_;
  int skyMovedX_ = 0, skyMovedZ_ = 0;
  // How much longer than the frames round it a frame of each step takes on
  // the GPU (ms, for the log): each frame slot's step, the plain frames' mean.
  int skyStepOf_[8] = {-1, -1, -1, -1, -1, -1, -1, -1};
  float skyPlain_ = 0, skyStepMs_[16] = {};
  Com<ID3D12Resource> shafts_;  // the light shafts, half size (shafts_ps)
  // The water pass: copies of the scene's light and aux target as they
  // were before the water (what's under it), its pipeline, and the water
  // drawn in the scene pass, held back for it.
  Com<ID3D12Resource> sceneBelow_, auxBelow_;
  Com<ID3D12PipelineState> waterPso_, shaftsPso_, reflectPso_, froxelPso_, froxelSumPso_;
  Com<ID3D12Resource> froxIn_, froxSum_, froxHist_[2];
  int froxAt_ = 0;          // which history holds last frame's cells
  bool froxValid_ = false;  // last frame drew the fog (else no history)
  Vector3 froxCam_{};       // last frame's camera
  Matrix froxVp_{};         // and its view and projection (no jitter)  // the fog's grid (froxel.hlsli): its cells, and their sums
  // The particles' (particle_vs/ps), and their instances, per frame slot.
  Com<ID3D12PipelineState> particlePso_;
  Com<ID3D12Resource> particleVb_[kFrames];
  Com<ID3D12Resource> streamVb_[kFrames];  // the worked-out streams' surface: its vertices, then its indices (core/stream_sim.h)
  struct WaterDraw {
    D3D12_VERTEX_BUFFER_VIEW view;
    UINT count;
    Matrix model;
    D3D12_INDEX_BUFFER_VIEW index;
    float lod[4];  // its level of detail's cross-fade (world.hlsli lodFade): the impostors'
  };
  std::vector<WaterDraw> waterDraws_;
  std::vector<WaterDraw> impostorDraws_;  // the far trees' (Sink::setImpostor), drawn with impostorPso_
  // The scene pass's world draws, held so they can go twice: depth first
  // (prepassPso_), then lit (worldEqPso_, testing that depth, not writing).
  struct SceneDraw {
    D3D12_VERTEX_BUFFER_VIEW view;
    D3D12_INDEX_BUFFER_VIEW index;
    UINT count;  // indices
    float k[40];  // kDrawConstants (static_assert in renderer.cpp)
    bool ghost;
    bool morph = false;                  // between poses (Sink::drawMorph): view, and
    D3D12_VERTEX_BUFFER_VIEW more[3]{};  // the others'
    bool solid = false;             // a shadow map's: no cut-outs, so no pixel shader
    Clusters clusters;              // the mesh's, if they may be left out one by one
    std::shared_ptr<const FinePatches> fine;  // the mesh's patches, if it has them
    MeshLook look = MeshLook::Mixed;
    UINT args = kNoArgs;            // the GPU's count of what is left (cullDraws), in its set
  };
  std::vector<SceneDraw> sceneDraws_;
  std::map<int, Com<ID3D12PipelineState>> prepassPso_, worldEqPso_;  // by sample count
  // The same three for what is between poses (SceneDraw::morph): four
  // streams of vertices. And the shadow maps', drawn as they come.
  std::map<int, Com<ID3D12PipelineState>> morphPrepassPso_, morphEqPso_, morphPso_;
  Com<ID3D12PipelineState> morphDepthPso_;
  // Without the pre-pass: the world but the ghost, unblended (its alpha
  // carries the puddles' mirrored share, world_ps).
  std::map<int, Com<ID3D12PipelineState>> worldOpaquePso_;
  std::map<int, Com<ID3D12PipelineState>> impostorPso_;  // by sample count
  struct GrassDraw {
    D3D12_VERTEX_BUFFER_VIEW views[2];  // the clump, the instances
    UINT verts, instances;              // the clump's indices; how many instances
    D3D12_INDEX_BUFFER_VIEW index;      // the clump's
  };
  // The sward sorted by the graphics card (grass_cull_cs; core/grass.h
  // gGrassCull): the squares of clumps near enough to draw, sorted each
  // frame into a list a level, each drawn with one indirect draw.
  struct SwardSquare {
    D3D12_GPU_VIRTUAL_ADDRESS at;  // its clumps
    UINT count;
    float dist;  // from the camera: nearest first
  };
  std::vector<SwardSquare> swardSquares_;  // (Sink::drawSward)
  static constexpr int kSwardLists = 10;  // core/grass.h kSwardMeshes
  struct {
    D3D12_VERTEX_BUFFER_VIEW view;
    D3D12_INDEX_BUFFER_VIEW index;
    UINT count = 0;
  } swardMesh_[kSwardLists];
  Com<ID3D12RootSignature> swardSig_;
  Com<ID3D12CommandSignature> swardDraw_;
  Com<ID3D12PipelineState> swardCullPso_;
  // The lists; the draws' arguments, what they start each frame as, and
  // copies of them for the triangle counts (a frame or two late).
  Com<ID3D12Resource> swardLists_, swardArgs_, swardStart_[kFrames], swardBack_;
  bool swardPending_[kFrames] = {};
  long swardTris_ = 0;
  bool makeSward(std::string* err);
  void sortSward(const Matrix& viewProj, Vector3 eye, int slot);
  void drawSwardLists(int slot);
  std::vector<GrassDraw> grassDraws_;  // (Sink::drawGrass), drawn with grassPso_ after the world
  std::map<int, Com<ID3D12PipelineState>> grassPso_;  // by sample count
  std::map<int, Com<ID3D12PipelineState>> swardPso_;  // the sward's own shaders (gGrassNew)
  // Incidental detail (core/detail.h): a model drawn for a run of instances.
  struct DetailDraw {
    D3D12_VERTEX_BUFFER_VIEW views[2];  // the model, the instances
    UINT indices, first, count;         // the model's indices; the run of instances
    D3D12_INDEX_BUFFER_VIEW index;      // the model's
    float lod[4];                       // its level's cross-fade (world.hlsli lodFade)
    bool pre = false;                   // through the depth pre-pass too (SceneSink::setDetailPrepass: the trees)
    CullBall ball{};                    // round the model
    UINT args = kNoArgs;                // the GPU's count of the instances left (cullDetail), in its set
    // A model in patches (patches.h): drawn one instance at a time, each with
    // the indices of the patches chosen for it. Before cullDetail, where each
    // stands (its size in w); after it, how many draws there are from args on.
    const PatchModel* patches = nullptr;
    UINT patchesAt = 0;
    const Vector4* at = nullptr;
    UINT draws = 1;
    MeshLook look = MeshLook::Mixed;  // the model's
    bool stone = false;   // all of it rock: moss stands up off it close by (moss_vs)
  };
  // The moss on the stones near the camera, a shell at a time (moss_vs, moss_ps; lighting.h gMossShells): which
  // stones, each its own indirect draw (cullPatches), and how far off it stands.
  struct MossDraw {
    DetailDraw stone;
    float dist;
  };
  std::vector<MossDraw> mossDraws_;
  std::map<int, Com<ID3D12PipelineState>> mossPso_;  // by sample count
  // What a pass can't see left out by the GPU (core/geo_cull.h; cull_*_cs):
  // the passes hand their draws over, and get back draws whose counts the
  // GPU writes: a tile's mesh as indices of the clusters left, an instanced
  // model as one list of the instances left, however many squares they came
  // from. A set for the shadow maps, one for the scene
  // (its pre-pass, or all of it), and one for the lit scene where the
  // pre-pass has shown what is hidden.
  struct CullSet {
    Com<ID3D12Resource> lists, indices, args;  // the instances left, the clusters' indices left, the draws
    Com<ID3D12Resource> patchIndices;          // the indices of the models in patches
    Com<ID3D12Resource> work[kFrames], back;   // what the CPU gives (the draws as they start, the views, the runs), and the draws read back
    uint8_t* mapped[kFrames] = {};
    UINT listTop = 0, indexTop = 0, patchTop = 0, workTop = 0;  // how much of each this frame has used
    std::vector<D3D12_DRAW_INDEXED_ARGUMENTS> draws;
    struct Run {
      enum Kind { Instances, Clusters, Patches, Meshes } kind;
      D3D12_GPU_VIRTUAL_ADDRESS view, from;
      UINT k[5];
      UINT groups;
      D3D12_GPU_VIRTUAL_ADDRESS instances = 0;  // (the patches')
    };
    std::vector<Run> runs;
    UINT pending[kFrames] = {};  // that frame slot's draws, to be read back
    long asked = 0;              // triangles handed over this frame
    long whole = 0;              // and those of the meshes left as they were
    long tris = 0;               // drawn, as last read back (a frame or two late)
  };
  CullSet cullSets_[3];
  Com<ID3D12Resource> pyramid_;  // the depth pyramid (geo_cull.h depthPyramid)
  bool cullMade_ = false, cullFull_ = false;  // (full: said once)
  Com<ID3D12RootSignature> cullSig_;
  Com<ID3D12CommandSignature> countedDraw_;
  Com<ID3D12PipelineState> cullInstancesPso_, cullClustersPso_, cullPatchesPso_, cullMeshesPso_, pyramidPso_;
  bool culling() const { return gGeoCull != 0 && cullMade_ && cullInstancesPso_ && cullClustersPso_; }
  void makeCull();
  void cullBegin(CullSet& c);
  D3D12_GPU_VIRTUAL_ADDRESS cullView(CullSet& c, int slot, const CullView& v);
  // Hand draws over; each gives how many triangles it took charge of.
  // (v: the same view as `view` holds; pv: how fine it wants the meshes.)
  long cullDraws(CullSet& c, int slot, D3D12_GPU_VIRTUAL_ADDRESS view, const CullView& v, const PatchView& pv, std::vector<SceneDraw>& draws);
  bool cullMesh(CullSet& c, int slot, D3D12_GPU_VIRTUAL_ADDRESS view, const CullView& v, const PatchView& pv, SceneDraw& d);
  // (v: the same view as `view` holds; pv: how fine it wants the models in patches.)
  long cullDetail(CullSet& c, int slot, D3D12_GPU_VIRTUAL_ADDRESS view, const CullView& v, const PatchView& pv, std::vector<DetailDraw>& draws, std::vector<MossDraw>* moss = nullptr);
  long cullInstances(CullSet& c, int slot, D3D12_GPU_VIRTUAL_ADDRESS view, std::vector<DetailDraw>& draws);
  long cullPatches(CullSet& c, int slot, D3D12_GPU_VIRTUAL_ADDRESS view, const CullView& v, const PatchView& pv, std::vector<DetailDraw>& draws, std::vector<MossDraw>* moss = nullptr);
  bool patching() const { return culling() && (gGeoCull & kCullPatches) && cullPatchesPso_; }
  bool meshPatching() const { return culling() && (gGeoCull & kCullMeshes) && cullMeshesPso_; }
  // Meshes drawn that have no patches yet, handed to threads that make them,
  // below the game's own; each mesh is drawn whole till its are there.
  void askMeshPatches(unsigned mesh, bool land, bool close);
  void patchWork();
  void waitMeshPatches();
  struct PatchAsk {
    unsigned mesh;
    bool land, close;
    const uint8_t* from;  // its vertices and indices, if readMeshes has copied them back; else null
  };
  void makeMeshPatches(const PatchAsk& a);
  // Meshes asked for that are already in the GPU's own memory, copied back
  // for the patchers through one buffer. Under patchM_, but for backFence_, which
  // only the render thread uses.
  static constexpr UINT kBackBytes = 8 * 1024 * 1024;
  Com<ID3D12Resource> meshBack_;
  const uint8_t* backMapped_ = nullptr;  // (kept mapped)
  std::deque<PatchAsk> patchReads_;      // waiting to be copied
  std::vector<PatchAsk> back_;           // being copied, done at backFence_
  uint64_t backFence_ = 0;
  int backLeft_ = 0;                     // copied, not yet taken out of the buffer
  void readMeshes();
  void takeMeshReads(bool wait);
  std::vector<std::thread> patchers_;
  std::mutex patchM_;
  std::condition_variable patchCv_, patchDone_;
  std::deque<PatchAsk> patchAsks_;
  int patchBusy_ = 0;
  bool patchStop_ = false;
  void cullRun(CullSet& c, int slot);  // on the main list; the pipeline must be set again after
  void drawCounted(const CullSet& c, UINT args, UINT draws = 1);
  void readCull(int slot);
  // The shadow maps' draws, held till the GPU has gone through them.
  struct HeldMap {
    std::vector<SceneDraw> draws;
    std::vector<DetailDraw> detail;
  };
  HeldMap held_[4];  // (the last: the rider's own)
  std::vector<SceneDraw> litDraws_;  // the scene's draws whole, kept over the pre-pass for the lit pass
  std::vector<DetailDraw> litDetail_;
  Camera3D nearSeen_{}, farSeen_{};  // the cameras the kept maps were drawn for (seenOutgrown)
  std::vector<DetailDraw> detailDraws_;  // (Sink::drawDetail, scene pass), drawn with detailPso_ after the grass
  std::map<int, Com<ID3D12PipelineState>> detailPso_;  // by sample count
  // Its depth pre-pass and the lit pass depth-equal over it (as prepassPso_, worldEqPso_), by sample count.
  std::map<int, Com<ID3D12PipelineState>> detailPrepassPso_, detailEqPso_;
  // The shorter pixel shaders (core/detail.h gShortShaders), by MeshLook and
  // sample count: the instanced things' over the pre-pass and without it,
  // the land's over it. (Mixed: none, world_ps. The tiles' plants and the
  // animals too: plant_ps gained nothing there on the Xbox.)
  std::map<int, Com<ID3D12PipelineState>> detailShort_[kLooks], detailEqShort_[kLooks];
  std::map<int, Com<ID3D12PipelineState>> landEqPso_;
  Com<ID3D12PipelineState> detailDepthPso_;  // the shadow maps' (drawn as they come)
  Com<ID3D12PipelineState> canopyDetailPso_;  // the canopy map's, for the instanced trees
  // Temporal antialiasing: the world's motion target, the two histories
  // (last frame's, this one's), and what the next frame needs of this one.
  // Each draw's model by mesh and order, this frame's and last, for the
  // motion of what moves (Sink).
  Com<ID3D12Resource> vel_, velMsaa_, history_[2], blurred_;  // blurred_: motion blur's output
  bool taa_ = true, upscale_ = true, taaFresh_ = true;
  int taaAge_ = 0;  // frames in the history since it last started afresh
  int historyIdx_ = 0, taaFrame_ = 0;
  Matrix taaViewProj_{};
  // The far shadow map (the whole block) is redrawn every kFarShadowEvery
  // frames, not every frame: what it covers hardly changes from one frame
  // to the next. Between times the scene samples it with the view it was
  // drawn with.
  Matrix farShadowVP_{};
  float farShadowBias_ = 0, farShadowTexel_ = 0;
  float farShadowKey_[4] = {};  // the centre and extent it was drawn for
  int shadowFrame_ = 0;
  bool farShadowValid_ = false;
  // The near maps (rider and middle distance), when shadowNearEvery > 1:
  // kept like the far map between redraws.
  Matrix nearShadowVP_[2]{};
  float nearShadowBias_[2] = {}, nearShadowTexel_[2] = {};
  Vector3 nearShadowCam_{};
  bool nearShadowValid_ = false;
  // Their slices' spheres when drawn (the centre, the radius made for),
  // and the radii the next frame's keep if it can (cascadesFor, gShadowFade).
  Vector3 nearShadowCentre_[2]{};
  float nearShadowRadius_[2] = {};
  float nearRadius_[2] = {};
  Vector3 shadowAnchor_[3]{};  // a point of each map's texel grid (cascadesFor, gShadowSteady)
  float taaTime_ = 0;
  Vector3 taaCamPos_{};
  std::unordered_map<unsigned, std::vector<Matrix>> models_[2];
  int modelsNow_ = 0;
  // The bloom's chain, down and back up (bloomUp_[i]: level i on the way
  // up; the smallest level has none, it is the same both ways), and the
  // exposure: two texels, last frame's and this one's, swapping each
  // frame; fresh: the next frame takes its own at once.
  Com<ID3D12Resource> bloom_[kBloomLevels], bloomUp_[kBloomLevels - 1], exposure_[2];
  int exposureIdx_ = 0;
  bool exposureFresh_ = true;
  std::thread shotWriter_;   // shotsInBackground: the picture being written
  std::string shotError_;    // its failure, said by the next finishShots
  std::mutex shotM_;
  float lastTime_ = 0;
  SkyLight skyLight_;           // the shade light from the drawn sky (core/skylight.h),
  float skyLightKey_[17] = {};  // and the light it was worked out for
  Com<ID3D12Resource> skyLut_;  // the sky-view table (atmosphere.hlsli)
  std::map<int, Com<ID3D12PipelineState>> worldPso_;  // by sample count
  Com<ID3D12DescriptorHeap> rtvHeap_, dsvHeap_, srvHeap_;
  UINT rtvStep_ = 0, dsvStep_ = 0, srvStep_ = 0;
  // The shader-visible slots, in three sets: a change of the 3D picture's
  // size writes its targets' views into the next set while frames in flight
  // still read the last one. The rest of the slots are the same in every set.
  static constexpr int kSrvSets = 3;
  int srvSet_ = 0;
  uint64_t srvSetFence_[kSrvSets] = {};  // the last frame that read each set
  Com<ID3D12Resource> frameCb_;  // per frame, two 256-byte-aligned slots: shadow pass, scene pass
  uint8_t* frameCbData_ = nullptr;

  // The output and the 2D's overlay: one of each per frame slot, since the
  // composite of one frame may run while the next draws its 2D and the
  // present queue copies the last.
  Com<ID3D12Resource> shadow_, scene_, msaa_, depth_, halfA_, halfB_, output_[kFrames], overlay_[kFrames], readback_;
  // The targets made at each 3D size so far (makeTargets), for the dynamic
  // resolution to switch between without making them again.
  struct ScaledTargets {
    int w = 0, h = 0, samples = 0;
    Com<ID3D12Resource> scene, depth, msaa, auxMsaa, velMsaa, vel, aux, sceneBelow, auxBelow, ao,
        aoBlur, shafts, gi, giDist, giBlur, contact;
  };
  std::vector<ScaledTargets> scaled_;
  // And those from the resolve on, by the size it leaves the picture in
  // (postW_, postH_: the output's with temporal upscaling).
  struct PostTargets {
    int w = 0, h = 0;
    Com<ID3D12Resource> history[2], blurred, halfA, halfB, bloom[kBloomLevels], bloomUp[kBloomLevels - 1];
  };
  std::vector<PostTargets> post_;
  int postW_ = 0, postH_ = 0;
  int outMadeW_ = 0, outMadeH_ = 0;
  // The 2D: the atlas (and its upload copy), and the frame's vertices.
  struct UiSheet {  // the 2D's texels: the font atlas, or the pictures
    Com<ID3D12Resource> tex, upload;
    int version = 0;
  };
  bool uploadSheet(UiSheet& s, const std::vector<uint8_t>& px, int w, int h, int texel, DXGI_FORMAT format, int version, std::string* err);
  bool uploadAtlas(std::string* err);
  bool drawUi(int slot, std::string* err, bool* drew);
  UiSheet atlas_, pictures_;
  Com<ID3D12Resource> uiVb_[kFrames];
  size_t uiVbBytes_[kFrames] = {};
  int shadowSize_ = 2048, samples_ = 0, samplesWanted_ = 0;
  float scale_ = 1;
  int outW_ = 0, outH_ = 0, w_ = 0, h_ = 0;
  bool warp_ = false;
  std::string adapter_;

  mutable std::mutex meshM_;
  std::map<unsigned, GpuMesh> meshes_;
  struct Dead {
    Com<ID3D12Resource> r;
    uint64_t after;  // released once the fence has passed this
    UINT spare = 0;  // as GpuMesh::spare
    uint8_t* mapped = nullptr;
    UINT arenaOff = 0, arenaBytes = 0;  // as GpuMesh's: back to arenaFree_
    int block = -1;                     // as GpuMesh's: back to that block's free
    UINT blockOff = 0, blockBytes = 0;
  };
  // Small mesh buffers, finished with, kept for the next mesh of their size
  // (in 64 KB steps, as the GPU's pages are anyway) rather than released and
  // made again: making an upload buffer costs a call into the OS memory
  // manager, 3-6 ms a frame on the Xbox for tyre tracks in the 656ca3d tour,
  // waiting behind other GPU memory work. Under meshM_.
  static constexpr UINT kSpareStep = 64 * 1024, kSpareMax = 512 * 1024, kSparesEach = 16;
  struct Spare {
    Com<ID3D12Resource> r;
    uint8_t* mapped;
  };
  std::vector<Spare> spares_[kSpareMax / kSpareStep];
  std::vector<Dead> dead_;
  // Growing meshes (reserveMesh: the tyre tracks) live in one upload buffer
  // made at the start and kept mapped, handed out in kArenaStep pieces
  // (a piece's size goes back to its own list when freed, for the next of
  // that size: the tracks' chunks are all one of two sizes), so nothing is
  // made while the game is drawn. Under meshM_.
  static constexpr UINT kArenaStep = 16 * 1024, kArenaSize = 24 * 1024 * 1024;
  Com<ID3D12Resource> arena_;
  uint8_t* arenaMapped_ = nullptr;
  UINT arenaTop_ = 0;  // never handed out past this
  std::map<UINT, std::vector<UINT>> arenaFree_;  // by size: offsets free
  // Meshes in the GPU's own memory (default heap): blocks handed out in
  // pieces, so moving one makes no resource. A mesh moves once it has lasted
  // kMoveAfter frames, a few megabytes a frame, oldest first, copied at the
  // start of the frame that first draws it from there. Blocks are made on a
  // thread of their own (making one can wait on the OS). Under meshM_.
  static constexpr UINT kBlockSize = 32 * 1024 * 1024, kBlockAlign = 256, kMoveBytes = 16 * 1024 * 1024;
  static constexpr int kMoveAfter = 10, kMoveCount = 256;
  struct Block {
    Com<ID3D12Resource> r;          // null: this place in blocks_ is free
    UINT size = 0, used = 0;
    std::map<UINT, UINT> free;      // offset -> bytes, never two touching
  };
  std::vector<Block> blocks_;
  struct Mover {
    unsigned mesh;
    uint64_t after;  // the frame (moveFrame_) from which it may go
  };
  std::deque<Mover> movers_;
  std::deque<unsigned> fineMovers_;  // meshes whose patches (FinePatches) are to follow
  uint64_t moveFrame_ = 0;
  std::future<Com<ID3D12Resource>> blockJob_;
  UINT blockAsked_ = 0;
  uint64_t blockAskFrom_ = 0;
  bool blocksFull_ = false;  // no more memory for them: the rest stay as they are
  void moveMeshes();
  bool takeBlock(UINT bytes, int* block, UINT* off);
  void giveBlock(int block, UINT off, UINT bytes, std::vector<Com<ID3D12Resource>>& gone);
  // Releasing a buffer frees its memory, which isn't quick: after a jump
  // along the route, or a new stage, hundreds go at once (the 40-75 ms
  // render frames at tour stops, 0.1.274). Batches are released here, on
  // a thread of their own.
  std::thread releaser_;
  std::mutex relM_;
  std::condition_variable relCv_;
  std::vector<Com<ID3D12Resource>> toRelease_;
  bool relStop_ = false;
  void releaseLater(std::vector<Com<ID3D12Resource>>&& batch);
  unsigned nextMesh_ = 1;
  long meshBytes_ = 0;
  int meshFails_ = 0;            // meshes that got no buffer (meshTrouble)
  long meshFailBytes_ = 0;
  HRESULT meshFailWhy_ = S_OK;   // the first one's reason, and the GPU memory then
  float meshFailUsed_ = 0, meshFailBudget_ = 0;
};
