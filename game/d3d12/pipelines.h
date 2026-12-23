// The renderer's pipelines (a shader pair and its fixed state, compiled by
// the graphics driver for its GPU), asked for in one place and made in
// another: asked for first (add), then made (run), which may be on a thread
// of its own while the main one shows the ride screen. By December 2026 they
// were 26 s of the Xbox's 78 s from launch to the menu.
//
// Two things that ought to have made it shorter don't, on the Xbox One X
// (f178f33e, 2026-12-22):
//   - Several threads: the driver compiles one at a time whoever asks (7
//     threads took 30 s to one's 25), and making a texture then waits behind
//     all of them: the ride screen came up after 37 s, not 10.
//   - Keeping the driver's work for the next launch: asking a pipeline for it
//     (GetCachedBlob) loses the device there and then
//     (DXGI_ERROR_DRIVER_INTERNAL_ERROR).
#pragma once
#include <atomic>
#include <string>
#include <vector>

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <d3d12.h>
#include <windows.h>
#include <wrl/client.h>

class Pipelines {
 public:
  template <class T>
  using Com = Microsoft::WRL::ComPtr<T>;

  void open(ID3D12Device* device) { device_ = device; }
  // A pipeline to make, into out (left alone until run). The description is
  // copied, but what it points to (shaders, input layouts) must outlast
  // run. Not needed: the game goes on without it if it can't be made.
  void add(const D3D12_GRAPHICS_PIPELINE_STATE_DESC& d, Com<ID3D12PipelineState>* out, const char* what, bool needed = true);
  void add(const D3D12_COMPUTE_PIPELINE_STATE_DESC& d, Com<ID3D12PipelineState>* out, const char* what, bool needed = true);
  // Makes every one added since the last run. false, with the first one's
  // name in err, if one that's needed couldn't be made or the device went.
  bool run(std::string* err);
  // Set (from any thread, the game closing): run makes no more and says false.
  std::atomic<bool> stop{false};
  // "40 pipelines in 24.8 s; slowest incidental detail pipeline 7.9 s"
  const std::string& note() const { return note_; }

 private:
  struct Job {
    bool compute = false;
    D3D12_GRAPHICS_PIPELINE_STATE_DESC g{};
    D3D12_COMPUTE_PIPELINE_STATE_DESC c{};
    Com<ID3D12PipelineState>* out = nullptr;
    std::string what;
    bool needed = true;
  };
  Com<ID3D12Device> device_;
  std::string note_;
  std::vector<Job> jobs_;
};
