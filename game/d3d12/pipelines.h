// The renderer's pipelines (a shader pair and its fixed state, compiled by
// the graphics driver for its GPU), made several at a time and kept from
// one launch to the next.
//
// The driver compiles each from scratch, and by December 2026 that was 26 s
// of the Xbox's 78 s from launch to the menu, one after another on one core
// and again at every launch: the console keeps none of it. So:
//   - they are asked for first (add), then made on every core (run), which
//     may be on a thread of its own while the main one shows the ride screen;
//   - what the driver made of each (its cached blob) is kept in one file and
//     handed back next time. A blob is only taken by the driver that made it:
//     after a system update it says no, and that one is compiled again.
// A bad file can't stop the game: each blob is checked against a hash, and a
// file in use when the last two launches ended before they had drawn is
// thrown away (settled()).
#pragma once
#include <atomic>
#include <cstdint>
#include <map>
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

  // file: where the driver's work is kept ("": nowhere, all made anew).
  void open(ID3D12Device* device, const std::string& file);
  // A root signature the descriptions below use, by its serialized form.
  void signature(ID3D12RootSignature* sig, const void* blob, size_t n);
  // A pipeline to make, into out (left alone until run). The description is
  // copied, but what it points to (shaders, input layouts) must outlast
  // run. Not needed: the game goes on without it if it can't be made.
  void add(const D3D12_GRAPHICS_PIPELINE_STATE_DESC& d, Com<ID3D12PipelineState>* out, const char* what, bool needed = true);
  void add(const D3D12_COMPUTE_PIPELINE_STATE_DESC& d, Com<ID3D12PipelineState>* out, const char* what, bool needed = true);
  // Makes every one added since the last run, on this many threads, and
  // saves the file (unless save is false: more to come) if any so far was
  // new. false, with the first one's name
  // in err, if one that's needed couldn't be made.
  bool run(int threads, std::string* err, bool save = true);
  // "46 pipelines in 5.2 s (31.0 s of work on 6 threads): 0 kept from the last launch, ..."
  const std::string& note() const { return note_; }
  // The game has drawn with them: the file is good.
  void settled();

 private:
  struct Job {
    bool compute = false;
    D3D12_GRAPHICS_PIPELINE_STATE_DESC g{};
    D3D12_COMPUTE_PIPELINE_STATE_DESC c{};
    Com<ID3D12PipelineState>* out = nullptr;
    std::string what;
    bool needed = true;
    uint64_t key = 0;
    HRESULT result = S_OK;
    HRESULT blobResult = S_OK;  // GetCachedBlob's
    bool kept = false, refused = false;
    const char* lost = nullptr;  // the step of it after which the device was found gone
    float seconds = 0;
    std::vector<uint8_t> blob;  // the driver's, if made anew
  };
  void make(Job& j);
  void load();
  bool write();

  Com<ID3D12Device> device_;
  std::string file_, note_;
  std::map<ID3D12RootSignature*, uint64_t> sigs_;
  std::vector<Job> jobs_;
  std::map<uint64_t, std::vector<uint8_t>> have_;  // from the file
  std::map<uint64_t, std::vector<uint8_t>> used_;  // this launch's: what the next file holds
  bool trying_ = false, unsaved_ = false, letGo_ = false;
};
