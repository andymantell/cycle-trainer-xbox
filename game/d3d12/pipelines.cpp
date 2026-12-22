#include "pipelines.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <thread>

namespace {

// A running 64-bit hash (FNV-1a's step, eight bytes at a time).
struct Hash {
  uint64_t h = 1469598103934665603ull;
  void word(uint64_t v) { h = (h ^ v) * 1099511628211ull, h ^= h >> 32; }
  void bytes(const void* p, size_t n) {
    word(n);
    const uint8_t* b = static_cast<const uint8_t*>(p);
    for (; n >= 8; b += 8, n -= 8) {
      uint64_t v;
      std::memcpy(&v, b, 8);
      word(v);
    }
    uint64_t v = 0;
    if (n) std::memcpy(&v, b, n), word(v);
  }
  void text(const char* s) { bytes(s, s ? std::strlen(s) : 0); }
  void number(float f) {
    uint32_t v;
    std::memcpy(&v, &f, 4);
    word(v);
  }
  void code(const D3D12_SHADER_BYTECODE& c) { bytes(c.pShaderBytecode, c.pShaderBytecode ? c.BytecodeLength : 0); }
};

uint64_t hashOf(const void* p, size_t n) {
  Hash h;
  h.bytes(p, n);
  return h.h;
}

// Everything in a description that makes a different pipeline. Field by
// field: the structures have gaps, whose bytes can be anything.
uint64_t keyOf(const D3D12_GRAPHICS_PIPELINE_STATE_DESC& d, uint64_t sig) {
  Hash h;
  h.word(1), h.word(sig);
  h.code(d.VS), h.code(d.PS), h.code(d.DS), h.code(d.HS), h.code(d.GS);
  h.word(uint64_t(d.BlendState.AlphaToCoverageEnable)), h.word(uint64_t(d.BlendState.IndependentBlendEnable));
  for (const D3D12_RENDER_TARGET_BLEND_DESC& b : d.BlendState.RenderTarget)
    for (uint64_t v : {uint64_t(b.BlendEnable), uint64_t(b.LogicOpEnable), uint64_t(b.SrcBlend), uint64_t(b.DestBlend), uint64_t(b.BlendOp),
                       uint64_t(b.SrcBlendAlpha), uint64_t(b.DestBlendAlpha), uint64_t(b.BlendOpAlpha), uint64_t(b.LogicOp),
                       uint64_t(b.RenderTargetWriteMask)})
      h.word(v);
  h.word(d.SampleMask);
  const D3D12_RASTERIZER_DESC& r = d.RasterizerState;
  h.word(uint64_t(r.FillMode)), h.word(uint64_t(r.CullMode)), h.word(uint64_t(r.FrontCounterClockwise)), h.word(uint64_t(r.DepthBias));
  h.number(r.DepthBiasClamp), h.number(r.SlopeScaledDepthBias);
  h.word(uint64_t(r.DepthClipEnable)), h.word(uint64_t(r.MultisampleEnable)), h.word(uint64_t(r.AntialiasedLineEnable));
  h.word(r.ForcedSampleCount), h.word(uint64_t(r.ConservativeRaster));
  const D3D12_DEPTH_STENCIL_DESC& z = d.DepthStencilState;
  h.word(uint64_t(z.DepthEnable)), h.word(uint64_t(z.DepthWriteMask)), h.word(uint64_t(z.DepthFunc)), h.word(uint64_t(z.StencilEnable));
  h.word(z.StencilReadMask), h.word(z.StencilWriteMask);
  for (const D3D12_DEPTH_STENCILOP_DESC& o : {z.FrontFace, z.BackFace})
    h.word(uint64_t(o.StencilFailOp)), h.word(uint64_t(o.StencilDepthFailOp)), h.word(uint64_t(o.StencilPassOp)), h.word(uint64_t(o.StencilFunc));
  h.word(d.InputLayout.NumElements);
  for (UINT i = 0; i < d.InputLayout.NumElements; i++) {
    const D3D12_INPUT_ELEMENT_DESC& e = d.InputLayout.pInputElementDescs[i];
    h.text(e.SemanticName);
    h.word(e.SemanticIndex), h.word(uint64_t(e.Format)), h.word(e.InputSlot), h.word(e.AlignedByteOffset);
    h.word(uint64_t(e.InputSlotClass)), h.word(e.InstanceDataStepRate);
  }
  h.word(uint64_t(d.IBStripCutValue)), h.word(uint64_t(d.PrimitiveTopologyType));
  h.word(d.NumRenderTargets);
  for (DXGI_FORMAT f : d.RTVFormats) h.word(uint64_t(f));
  h.word(uint64_t(d.DSVFormat)), h.word(d.SampleDesc.Count), h.word(d.SampleDesc.Quality);
  h.word(d.NodeMask), h.word(uint64_t(d.Flags));
  return h.h;
}

uint64_t keyOf(const D3D12_COMPUTE_PIPELINE_STATE_DESC& d, uint64_t sig) {
  Hash h;
  h.word(2), h.word(sig);
  h.code(d.CS);
  h.word(d.NodeMask), h.word(uint64_t(d.Flags));
  return h.h;
}

double seconds() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

constexpr char kMagic[8] = {'T', 'H', 'P', 'S', 'O', '0', '0', '1'};
constexpr uint32_t kMostBytes = 64u << 20;  // of one blob, so a damaged length can't ask for the console's memory

}  // namespace

void Pipelines::open(ID3D12Device* device, const std::string& file) {
  device_ = device;
  file_ = file;
  have_.clear(), used_.clear();
  if (file_.empty()) return;
  // How many launches in a row had this file in use and never got to
  // settled(): one may only have been closed early, two is the file's fault.
  int tries = 0;
  if (std::ifstream in(file_ + ".trying"); in) in >> tries;
  if (tries >= 2) {
    std::remove(file_.c_str());
    tries = 0;
  }
  load();
  if (have_.empty()) return;
  trying_ = true;
  std::ofstream(file_ + ".trying") << tries + 1 << "\n";
}

void Pipelines::settled() {
  if (!trying_) return;
  trying_ = false;
  std::remove((file_ + ".trying").c_str());
}

void Pipelines::signature(ID3D12RootSignature* sig, const void* blob, size_t n) { sigs_[sig] = hashOf(blob, n); }

void Pipelines::add(const D3D12_GRAPHICS_PIPELINE_STATE_DESC& d, Com<ID3D12PipelineState>* out, const char* what, bool needed) {
  Job j;
  j.g = d, j.out = out, j.what = what, j.needed = needed;
  jobs_.push_back(std::move(j));
}

void Pipelines::add(const D3D12_COMPUTE_PIPELINE_STATE_DESC& d, Com<ID3D12PipelineState>* out, const char* what, bool needed) {
  Job j;
  j.compute = true;
  j.c = d, j.out = out, j.what = what, j.needed = needed;
  jobs_.push_back(std::move(j));
}

void Pipelines::make(Job& j) {
  const double from = seconds();
  auto create = [&](const std::vector<uint8_t>* blob) {
    D3D12_CACHED_PIPELINE_STATE c{};
    if (blob) c.pCachedBlob = blob->data(), c.CachedBlobSizeInBytes = blob->size();
    j.out->Reset();
    if (j.compute) {
      D3D12_COMPUTE_PIPELINE_STATE_DESC d = j.c;
      d.CachedPSO = c;
      return device_->CreateComputePipelineState(&d, IID_PPV_ARGS(j.out->GetAddressOf()));
    }
    D3D12_GRAPHICS_PIPELINE_STATE_DESC d = j.g;
    d.CachedPSO = c;
    return device_->CreateGraphicsPipelineState(&d, IID_PPV_ARGS(j.out->GetAddressOf()));
  };
  auto check = [&](const char* step) {
    if (!j.lost && FAILED(device_->GetDeviceRemovedReason())) j.lost = step;
  };
  check("before");
  const auto it = have_.find(j.key);
  if (it != have_.end()) {
    j.result = create(&it->second);
    check("made from the last launch's");
    j.kept = SUCCEEDED(j.result);
    j.refused = !j.kept;
  }
  if (!j.kept) {
    j.result = create(nullptr);
    check("made anew");
    if (FAILED(j.result)) {
      j.out->Reset();
    } else if (!file_.empty()) {
      Com<ID3DBlob> b;
      j.blobResult = (*j.out)->GetCachedBlob(b.GetAddressOf());
      if (SUCCEEDED(j.blobResult) && b && b->GetBufferSize() > 0 && b->GetBufferSize() <= kMostBytes) {
        const uint8_t* p = static_cast<const uint8_t*>(b->GetBufferPointer());
        j.blob.assign(p, p + b->GetBufferSize());
      }
      check("asked for what was compiled");
    }
  }
  j.seconds = float(seconds() - from);
}

bool Pipelines::run(int threads, std::string* err, bool save) {
  const double from = seconds();
  if (letGo_) load(), used_ = have_, letGo_ = false;  // (a later run adds to the file)
  std::vector<Job> jobs = std::move(jobs_);
  jobs_.clear();
  for (Job& j : jobs) {
    ID3D12RootSignature* s = j.compute ? j.c.pRootSignature : j.g.pRootSignature;
    const auto it = sigs_.find(s);
    const uint64_t sig = it == sigs_.end() ? 0 : it->second;
    j.key = j.compute ? keyOf(j.c, sig) : keyOf(j.g, sig);
  }
  // The longest shaders first, so the last thread isn't left with one alone.
  std::vector<Job*> order;
  for (Job& j : jobs) order.push_back(&j);
  auto size = [](const Job* j) { return j->compute ? j->c.CS.BytecodeLength : j->g.VS.BytecodeLength + j->g.PS.BytecodeLength; };
  std::stable_sort(order.begin(), order.end(), [&](const Job* a, const Job* b) { return size(a) > size(b); });
  threads = std::clamp(threads, 1, std::max(1, int(order.size())));
  std::atomic<size_t> next{0};
  auto work = [&] {
    for (size_t i; (i = next++) < order.size();) make(*order[i]);
  };
  if (threads == 1) {
    work();
  } else {
    std::vector<std::thread> pool;
    for (int t = 0; t < threads; t++)
      pool.emplace_back([&] {
        SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);  // (never at the ride screen's expense)
        work();
      });
    for (std::thread& t : pool) t.join();
  }

  int kept = 0, refused = 0, saved = 0;
  double sum = 0;
  size_t bytes = 0;
  const Job* slowest = nullptr;
  const Job* failed = nullptr;
  HRESULT blobSaid = S_OK;
  for (Job& j : jobs) {
    kept += j.kept, refused += j.refused, sum += j.seconds;
    if (!slowest || j.seconds > slowest->seconds) slowest = &j;
    if (FAILED(j.result) && j.needed && !failed) failed = &j;
    if (FAILED(j.blobResult)) blobSaid = j.blobResult;
    if (j.kept) used_[j.key] = have_[j.key];
    else if (!j.blob.empty()) used_[j.key] = std::move(j.blob), saved++;
    if (const auto it = used_.find(j.key); it != used_.end()) bytes += it->second.size();
  }
  const double made = seconds() - from;
  unsaved_ = unsaved_ || saved > 0;
  const HRESULT gone = device_->GetDeviceRemovedReason();
  const bool wrote = save && unsaved_ && SUCCEEDED(gone) && write();  // (nothing kept from a lost device)
  if (wrote) unsaved_ = false;
  char b[320];
  std::snprintf(b, sizeof b, "%d pipelines in %.2f s (%.1f s of work on %d threads; slowest %s %.1f s): %d kept from the last launch, %d of those refused, %d %s, %.1f MB",
                int(jobs.size()), made, sum, threads, slowest ? slowest->what.c_str() : "", slowest ? double(slowest->seconds) : 0.0, kept + refused, refused,
                saved, wrote || !unsaved_ ? "new ones saved" : "new ones NOT saved", double(bytes) / 1048576.0);
  note_ = b;
  // (The blobs are several MB the game has a use for: only the file keeps them.)
  if (save) have_.clear(), used_.clear(), letGo_ = !file_.empty();
  if (FAILED(blobSaid)) {
    std::snprintf(b, sizeof b, "; the driver won't hand some over (0x%08lx)", static_cast<unsigned long>(blobSaid));
    note_ += b;
  }
  // The device gone: which pipelines were under way when it went.
  if (FAILED(gone)) {
    std::snprintf(b, sizeof b, "the GPU device was lost (0x%08lx) while making the pipelines:", static_cast<unsigned long>(gone));
    std::string said = b;
    int n = 0;
    for (const Job* j : order)
      if (j->lost && std::strcmp(j->lost, "before") != 0 && n++ < 8) said += " " + j->what + " (" + j->lost + ");";
    if (!n) said += " by something else;";
    note_ = said + " " + note_;
    if (err) *err = said;
    return false;
  }
  if (!failed) return true;
  if (err) {
    std::snprintf(b, sizeof b, "%s: 0x%08lx", failed->what.c_str(), static_cast<unsigned long>(failed->result));
    *err = b;
  }
  return false;
}

// The file: kMagic, then for each blob its key, its length, its hash and
// its bytes. One that is cut short or doesn't match ends it there.
void Pipelines::load() {
  std::FILE* f = std::fopen(file_.c_str(), "rb");
  if (!f) return;
  char magic[8];
  if (std::fread(magic, 1, 8, f) == 8 && std::memcmp(magic, kMagic, 8) == 0) {
    uint64_t key, sum;
    uint32_t n;
    while (std::fread(&key, 8, 1, f) == 1 && std::fread(&n, 4, 1, f) == 1 && std::fread(&sum, 8, 1, f) == 1 && n > 0 && n <= kMostBytes) {
      std::vector<uint8_t> blob(n);
      if (std::fread(blob.data(), 1, n, f) != n || hashOf(blob.data(), n) != sum) break;
      have_[key] = std::move(blob);
    }
  }
  std::fclose(f);
}

bool Pipelines::write() {
  // (Beside it, then in its place: a launch cut off half way leaves the old one.)
  const std::string part = file_ + ".part";
  std::FILE* f = std::fopen(part.c_str(), "wb");
  if (!f) return false;
  bool ok = std::fwrite(kMagic, 1, 8, f) == 8;
  for (const auto& [key, blob] : used_) {
    const uint32_t n = uint32_t(blob.size());
    const uint64_t sum = hashOf(blob.data(), blob.size());
    ok = ok && std::fwrite(&key, 8, 1, f) == 1 && std::fwrite(&n, 4, 1, f) == 1 && std::fwrite(&sum, 8, 1, f) == 1 &&
         std::fwrite(blob.data(), 1, blob.size(), f) == blob.size();
  }
  ok = std::fclose(f) == 0 && ok;
  if (!ok) {
    std::remove(part.c_str());
    return false;
  }
  std::remove(file_.c_str());
  return std::rename(part.c_str(), file_.c_str()) == 0;
}
