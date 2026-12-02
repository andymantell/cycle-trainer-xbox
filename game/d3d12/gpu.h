// The G0 spike's Direct3D 12 renderer: a device (the GPU, or WARP, the
// software rasterizer), a triangle, and either a swap chain (on a desktop
// window or the Xbox's CoreWindow) or nothing but an off-screen picture
// that can be saved as a PNG. The same code runs in both hosts.
//
// Every frame is drawn into an off-screen target the size of the output,
// then copied to the swap chain's back buffer, or read back for a shot.
// G2 replaces the triangle with the real passes.
#pragma once
#include <cstdint>
#include <string>
#include <vector>

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <d3d12.h>
#include <dxgi1_6.h>
#include <windows.h>
#include <wrl/client.h>

struct FrameParams {
  float clear[4] = {0.1f, 0.1f, 0.12f, 1};
  float offset[2] = {0, 0};      // the triangle's centre, in clip space
  float angle = 0;               // radians
  float scale = 0.5f;
  float tint[4] = {1, 1, 1, 1};
};

class Gpu {
 public:
  ~Gpu();
  // Makes the device: WARP if asked or if no GPU gives feature level 11.0.
  bool init(bool warp, std::string* err);
  // Where frames go. Without either, frames stay off-screen.
  bool attachHwnd(HWND hwnd, int w, int h, std::string* err);
  bool attachCoreWindow(IUnknown* coreWindow, int w, int h, std::string* err);
  // The off-screen size (and the swap chain's, if any).
  bool resize(int w, int h, std::string* err);
  // Draws one frame and presents it. With shotPath, also saves it as a PNG.
  bool frame(const FrameParams& p, const std::string& shotPath = "", std::string* err = nullptr);

  std::string adapterName() const { return adapter_; }
  bool isWarp() const { return warp_; }
  int width() const { return w_; }
  int height() const { return h_; }

 private:
  bool makeTarget(std::string* err);
  void waitIdle();
  void transition(ID3D12Resource* r, D3D12_RESOURCE_STATES from, D3D12_RESOURCE_STATES to);

  template <class T>
  using Com = Microsoft::WRL::ComPtr<T>;
  Com<IDXGIFactory4> factory_;
  Com<ID3D12Device> device_;
  Com<ID3D12CommandQueue> queue_;
  Com<ID3D12CommandAllocator> alloc_;
  Com<ID3D12GraphicsCommandList> list_;
  Com<ID3D12Fence> fence_;
  HANDLE fenceEvent_ = nullptr;
  uint64_t fenceValue_ = 0;
  Com<ID3D12RootSignature> rootSig_;
  Com<ID3D12PipelineState> pso_;
  Com<ID3D12DescriptorHeap> rtvHeap_;
  Com<ID3D12Resource> target_;    // off-screen, RGBA8
  Com<ID3D12Resource> readback_;  // for shots
  Com<IDXGISwapChain3> swap_;
  int w_ = 0, h_ = 0;
  bool warp_ = false;
  std::string adapter_;
};
