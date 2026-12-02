#include "gpu.h"

#include <cstdio>
#include <cstring>

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

// Compiled by fxc at build time (CMake: VS_SHADER_* properties).
#include "tri_ps.h"
#include "tri_vs.h"

namespace {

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

}  // namespace

Gpu::~Gpu() {
  if (device_) waitIdle();
  if (fenceEvent_) CloseHandle(fenceEvent_);
}

bool Gpu::init(bool warp, std::string* err) {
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
  TRY(device_->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&alloc_)), "CreateCommandAllocator");
  TRY(device_->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, alloc_.Get(), nullptr, IID_PPV_ARGS(&list_)),
      "CreateCommandList");
  list_->Close();
  TRY(device_->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence_)), "CreateFence");
  fenceEvent_ = CreateEventEx(nullptr, nullptr, 0, EVENT_ALL_ACCESS);

  // Root signature: 12 constants (offset, angle, scale, tint, aspect) for both stages.
  D3D12_ROOT_PARAMETER param{};
  param.ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
  param.Constants.ShaderRegister = 0;
  param.Constants.Num32BitValues = 12;
  param.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
  D3D12_ROOT_SIGNATURE_DESC rs{};
  rs.NumParameters = 1;
  rs.pParameters = &param;
  Com<ID3DBlob> blob, errors;
  TRY(D3D12SerializeRootSignature(&rs, D3D_ROOT_SIGNATURE_VERSION_1, &blob, &errors), "D3D12SerializeRootSignature");
  TRY(device_->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(), IID_PPV_ARGS(&rootSig_)),
      "CreateRootSignature");

  D3D12_GRAPHICS_PIPELINE_STATE_DESC pd{};
  pd.pRootSignature = rootSig_.Get();
  pd.VS = {g_tri_vs, sizeof g_tri_vs};
  pd.PS = {g_tri_ps, sizeof g_tri_ps};
  pd.BlendState.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
  pd.SampleMask = 0xFFFFFFFF;
  pd.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
  pd.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
  pd.RasterizerState.DepthClipEnable = TRUE;
  pd.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
  pd.NumRenderTargets = 1;
  pd.RTVFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;
  pd.SampleDesc.Count = 1;
  TRY(device_->CreateGraphicsPipelineState(&pd, IID_PPV_ARGS(&pso_)), "CreateGraphicsPipelineState");

  D3D12_DESCRIPTOR_HEAP_DESC hd{};
  hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_RTV;
  hd.NumDescriptors = 1;
  TRY(device_->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&rtvHeap_)), "CreateDescriptorHeap");
  return true;
}

static DXGI_SWAP_CHAIN_DESC1 swapDesc(int w, int h) {
  DXGI_SWAP_CHAIN_DESC1 d{};
  d.Width = UINT(w);
  d.Height = UINT(h);
  d.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
  d.SampleDesc.Count = 1;
  d.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
  d.BufferCount = 2;
  d.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
  d.Scaling = DXGI_SCALING_STRETCH;
  return d;
}

bool Gpu::attachHwnd(HWND hwnd, int w, int h, std::string* err) {
  DXGI_SWAP_CHAIN_DESC1 d = swapDesc(w, h);
  Com<IDXGISwapChain1> sc;
  TRY(factory_->CreateSwapChainForHwnd(queue_.Get(), hwnd, &d, nullptr, nullptr, &sc), "CreateSwapChainForHwnd");
  TRY(sc.As(&swap_), "IDXGISwapChain3");
  w_ = h_ = 0;
  return resize(w, h, err);
}

bool Gpu::attachCoreWindow(IUnknown* window, int w, int h, std::string* err) {
  DXGI_SWAP_CHAIN_DESC1 d = swapDesc(w, h);
  Com<IDXGISwapChain1> sc;
  TRY(factory_->CreateSwapChainForCoreWindow(queue_.Get(), window, &d, nullptr, &sc), "CreateSwapChainForCoreWindow");
  TRY(sc.As(&swap_), "IDXGISwapChain3");
  w_ = h_ = 0;
  return resize(w, h, err);
}

bool Gpu::resize(int w, int h, std::string* err) {
  if (w <= 0 || h <= 0) return true;
  if (w == w_ && h == h_ && target_) return true;
  waitIdle();
  target_.Reset();
  readback_.Reset();
  if (swap_) {
    DXGI_SWAP_CHAIN_DESC1 d;
    swap_->GetDesc1(&d);
    if (int(d.Width) != w || int(d.Height) != h)
      TRY(swap_->ResizeBuffers(0, UINT(w), UINT(h), DXGI_FORMAT_UNKNOWN, 0), "ResizeBuffers");
  }
  w_ = w;
  h_ = h;
  return makeTarget(err);
}

bool Gpu::makeTarget(std::string* err) {
  D3D12_HEAP_PROPERTIES heap{};
  heap.Type = D3D12_HEAP_TYPE_DEFAULT;
  D3D12_RESOURCE_DESC rd{};
  rd.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
  rd.Width = UINT64(w_);
  rd.Height = UINT(h_);
  rd.DepthOrArraySize = 1;
  rd.MipLevels = 1;
  rd.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
  rd.SampleDesc.Count = 1;
  rd.Flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
  D3D12_CLEAR_VALUE cv{};
  cv.Format = rd.Format;
  TRY(device_->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &rd, D3D12_RESOURCE_STATE_COPY_SOURCE, &cv,
                                       IID_PPV_ARGS(&target_)),
      "CreateCommittedResource (target)");
  device_->CreateRenderTargetView(target_.Get(), nullptr, rtvHeap_->GetCPUDescriptorHandleForHeapStart());

  D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp;
  UINT64 total = 0;
  device_->GetCopyableFootprints(&rd, 0, 1, 0, &fp, nullptr, nullptr, &total);
  D3D12_HEAP_PROPERTIES rb{};
  rb.Type = D3D12_HEAP_TYPE_READBACK;
  D3D12_RESOURCE_DESC bd{};
  bd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
  bd.Width = total;
  bd.Height = 1;
  bd.DepthOrArraySize = 1;
  bd.MipLevels = 1;
  bd.SampleDesc.Count = 1;
  bd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
  TRY(device_->CreateCommittedResource(&rb, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                       IID_PPV_ARGS(&readback_)),
      "CreateCommittedResource (readback)");
  return true;
}

void Gpu::transition(ID3D12Resource* r, D3D12_RESOURCE_STATES from, D3D12_RESOURCE_STATES to) {
  D3D12_RESOURCE_BARRIER b{};
  b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
  b.Transition.pResource = r;
  b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
  b.Transition.StateBefore = from;
  b.Transition.StateAfter = to;
  list_->ResourceBarrier(1, &b);
}

void Gpu::waitIdle() {
  if (!queue_ || !fence_) return;
  queue_->Signal(fence_.Get(), ++fenceValue_);
  if (fence_->GetCompletedValue() < fenceValue_) {
    fence_->SetEventOnCompletion(fenceValue_, fenceEvent_);
    WaitForSingleObjectEx(fenceEvent_, INFINITE, FALSE);
  }
}

bool Gpu::frame(const FrameParams& p, const std::string& shotPath, std::string* err) {
  if (!target_) {
    if (err) *err = "no size yet";
    return false;
  }
  TRY(alloc_->Reset(), "CommandAllocator::Reset");
  TRY(list_->Reset(alloc_.Get(), pso_.Get()), "CommandList::Reset");

  transition(target_.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_RENDER_TARGET);
  D3D12_CPU_DESCRIPTOR_HANDLE rtv = rtvHeap_->GetCPUDescriptorHandleForHeapStart();
  list_->OMSetRenderTargets(1, &rtv, FALSE, nullptr);
  list_->ClearRenderTargetView(rtv, p.clear, 0, nullptr);
  D3D12_VIEWPORT vp{0, 0, float(w_), float(h_), 0, 1};
  D3D12_RECT sc{0, 0, w_, h_};
  list_->RSSetViewports(1, &vp);
  list_->RSSetScissorRects(1, &sc);
  list_->SetGraphicsRootSignature(rootSig_.Get());
  float k[12] = {p.offset[0], p.offset[1], p.angle, p.scale, p.tint[0], p.tint[1], p.tint[2], p.tint[3],
                 float(h_) / float(w_), 0, 0, 0};
  list_->SetGraphicsRoot32BitConstants(0, 12, k, 0);
  list_->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
  list_->DrawInstanced(3, 1, 0, 0);
  transition(target_.Get(), D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_SOURCE);

  Com<ID3D12Resource> back;
  if (swap_) {
    TRY(swap_->GetBuffer(swap_->GetCurrentBackBufferIndex(), IID_PPV_ARGS(&back)), "GetBuffer");
    transition(back.Get(), D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_COPY_DEST);
    list_->CopyResource(back.Get(), target_.Get());
    transition(back.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_PRESENT);
  }
  D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp{};
  if (!shotPath.empty()) {
    D3D12_RESOURCE_DESC rd = target_->GetDesc();
    device_->GetCopyableFootprints(&rd, 0, 1, 0, &fp, nullptr, nullptr, nullptr);
    D3D12_TEXTURE_COPY_LOCATION dst{}, src{};
    dst.pResource = readback_.Get();
    dst.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
    dst.PlacedFootprint = fp;
    src.pResource = target_.Get();
    src.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
    src.SubresourceIndex = 0;
    list_->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
  }
  TRY(list_->Close(), "CommandList::Close");
  ID3D12CommandList* lists[] = {list_.Get()};
  queue_->ExecuteCommandLists(1, lists);
  if (swap_) TRY(swap_->Present(1, 0), "Present");
  waitIdle();

  if (!shotPath.empty()) {
    void* data = nullptr;
    D3D12_RANGE range{0, SIZE_T(fp.Footprint.RowPitch) * SIZE_T(h_)};
    TRY(readback_->Map(0, &range, &data), "Map (readback)");
    // Opaque: the clear's alpha isn't the picture's.
    std::vector<uint8_t> rgba(size_t(w_) * size_t(h_) * 4);
    for (int y = 0; y < h_; y++) {
      const uint8_t* row = static_cast<const uint8_t*>(data) + size_t(y) * fp.Footprint.RowPitch;
      std::memcpy(&rgba[size_t(y) * size_t(w_) * 4], row, size_t(w_) * 4);
      for (int x = 0; x < w_; x++) rgba[(size_t(y) * size_t(w_) + size_t(x)) * 4 + 3] = 255;
    }
    D3D12_RANGE none{0, 0};
    readback_->Unmap(0, &none);
    if (!stbi_write_png(shotPath.c_str(), w_, h_, 4, rgba.data(), w_ * 4)) {
      if (err) *err = "couldn't write " + shotPath;
      return false;
    }
  }
  return true;
}
