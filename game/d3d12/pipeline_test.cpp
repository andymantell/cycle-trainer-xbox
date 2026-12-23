#include "pipeline_test.h"

#include <cstdio>
#include <iterator>

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <d3d12.h>
#include <dxgi1_6.h>
#include <windows.h>
#include <wrl/client.h>

#include "cull_clusters_cs.h"
#include "cull_instances_cs.h"
#include "pt_add_cs.h"
#include "pt_copy_cs.h"
#include "pt_grass_cs.h"
#include "pt_old_cs.h"
#include "pt_struct_cs.h"
#include "pt_typed_cs.h"
#include "pyramid_cs.h"

namespace {
template <class T>
using Com = Microsoft::WRL::ComPtr<T>;

struct Shape {
  const char* what;
  const void* cs;
  size_t size;
  bool table;         // its buffers through descriptor tables, not by address
  int constants = 0;  // b0 as this many root constants (0: a buffer by address)
};
#define CS(name) g_##name, sizeof g_##name
const Shape kShapes[] = {
    {"a pass over textures, groupshared (as the game has already)", CS(pyramid_cs), true},
    {"grass_cull_cs of 42b3ffc as the game has it, 36 constants", CS(pt_grass_cs), false, 36},
    {"raw buffers, copied; tables", CS(pt_copy_cs), true},
    {"raw buffers, copied; root", CS(pt_copy_cs), false},
    {"structured buffers, atomic add with its old value; tables", CS(pt_struct_cs), true},
    {"structured buffers, atomic add with its old value; root", CS(pt_struct_cs), false},
    {"typed buffers, atomic add with its old value; tables", CS(pt_typed_cs), true},
    {"raw buffers, atomic add; tables", CS(pt_add_cs), true},
    {"raw buffers, atomic add; root", CS(pt_add_cs), false},
    {"raw buffers, atomic add with its old value; tables", CS(pt_old_cs), true},
    {"raw buffers, atomic add with its old value; root", CS(pt_old_cs), false},
    {"cull_clusters_cs; tables", CS(cull_clusters_cs), true},
    {"cull_clusters_cs; root", CS(cull_clusters_cs), false},
    {"cull_instances_cs; tables", CS(cull_instances_cs), true},
    {"cull_instances_cs; root", CS(cull_instances_cs), false},
    {"grass_cull_cs of 42b3ffc, b0 by address; tables", CS(pt_grass_cs), true},
    {"grass_cull_cs of 42b3ffc, b0 by address; root", CS(pt_grass_cs), false},
    // (Last: 4 fewer than it reads, as in af883b7, which is thought to be what the driver fell over.)
    {"grass_cull_cs of 42b3ffc with only 32 constants", CS(pt_grass_cs), false, 32},
};
constexpr int kShapeCount = int(std::size(kShapes));
#undef CS

std::string code(HRESULT h) {
  char b[16];
  std::snprintf(b, sizeof b, "0x%08lx", static_cast<unsigned long>(h));
  return b;
}

HRESULT makeDevice(bool warp, Com<ID3D12Device>& out) {
  Com<IDXGIFactory4> f;
  HRESULT h = CreateDXGIFactory2(0, IID_PPV_ARGS(&f));
  if (FAILED(h)) return h;
  if (warp) {
    Com<IDXGIAdapter> a;
    if (FAILED(h = f->EnumWarpAdapter(IID_PPV_ARGS(&a)))) return h;
    return D3D12CreateDevice(a.Get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&out));
  }
  Com<IDXGIAdapter1> a;
  h = DXGI_ERROR_NOT_FOUND;
  for (UINT i = 0; f->EnumAdapters1(i, &a) != DXGI_ERROR_NOT_FOUND; i++, a.Reset()) {
    DXGI_ADAPTER_DESC1 d;
    a->GetDesc1(&d);
    if (d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) continue;
    if (SUCCEEDED(h = D3D12CreateDevice(a.Get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&out)))) return h;
  }
  return h;
}

// Constants at b0 (by address) and b1, buffers at t0 and t1 and u0 and u1,
// a texture at t2 always through a table. The textures' own pass finds its
// 2 t's in the table too (its constants are at b0 as well), and a sampler.
HRESULT makeSignature(ID3D12Device* device, bool table, int constants, Com<ID3D12RootSignature>& out) {
  D3D12_DESCRIPTOR_RANGE t[2] = {{D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 9, 0, 0, 0}, {D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 2, 0, 0}};
  D3D12_DESCRIPTOR_RANGE u{D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 2, 0, 0, 0};
  D3D12_ROOT_PARAMETER p[7]{};
  UINT n = 0;
  if (constants > 0) {
    p[n].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    p[n++].Constants.Num32BitValues = UINT(constants);
  } else {
    p[n++].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
  }
  p[n].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
  p[n].Constants.ShaderRegister = 1;
  p[n++].Constants.Num32BitValues = 5;
  if (table) {
    p[n].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    p[n++].DescriptorTable = {1, &t[0]};
    p[n].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    p[n++].DescriptorTable = {1, &u};
  } else {
    for (UINT i = 0; i < 2; i++) {
      p[n].ParameterType = D3D12_ROOT_PARAMETER_TYPE_SRV;
      p[n++].Descriptor.ShaderRegister = i;
    }
    for (UINT i = 0; i < 2; i++) {
      p[n].ParameterType = D3D12_ROOT_PARAMETER_TYPE_UAV;
      p[n++].Descriptor.ShaderRegister = i;
    }
    p[n].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    p[n++].DescriptorTable = {1, &t[1]};
  }
  D3D12_STATIC_SAMPLER_DESC s{};
  s.Filter = D3D12_FILTER_MIN_MAG_MIP_LINEAR;
  s.AddressU = s.AddressV = s.AddressW = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
  s.MaxLOD = D3D12_FLOAT32_MAX;
  const D3D12_ROOT_SIGNATURE_DESC d{n, p, 1, &s, D3D12_ROOT_SIGNATURE_FLAG_NONE};
  Com<ID3DBlob> blob, why;
  const HRESULT h = D3D12SerializeRootSignature(&d, D3D_ROOT_SIGNATURE_VERSION_1, &blob, &why);
  if (FAILED(h)) return h;
  return device->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(), IID_PPV_ARGS(&out));
}
}  // namespace

void pipelineTest(int from, bool warp, const std::function<void(const std::string&)>& log) {
  log("pipeline test: " + std::to_string(kShapeCount) + " shapes, from " + std::to_string(from));
  for (int i = from < 0 ? 0 : from; i < kShapeCount; i++) {
    const Shape& s = kShapes[i];
    const std::string name = "pipeline test " + std::to_string(i) + " (" + s.what + "): ";
    log(name + "trying");
    Com<ID3D12Device> device;  // (gone at the end of each turn, with all that was made on it)
    HRESULT h = makeDevice(warp, device);
    if (FAILED(h) || FAILED(h = device->GetDeviceRemovedReason())) {
      log(name + "no working device, " + code(h) + ": start again with --pipeline-test " + std::to_string(i));
      return;
    }
    Com<ID3D12RootSignature> sig;
    if (FAILED(h = makeSignature(device.Get(), s.table, s.constants, sig))) {
      log(name + "root signature " + code(h));
      continue;
    }
    D3D12_COMPUTE_PIPELINE_STATE_DESC d{};
    d.pRootSignature = sig.Get();
    d.CS = {s.cs, s.size};
    Com<ID3D12PipelineState> pso;
    h = device->CreateComputePipelineState(&d, IID_PPV_ARGS(&pso));
    const HRESULT gone = device->GetDeviceRemovedReason();
    log(name + (SUCCEEDED(h) && SUCCEEDED(gone) ? "OK" : "FAILED " + code(h) + ", device " + code(gone)));
  }
  // And drawing from arguments the GPU wrote.
  Com<ID3D12Device> device;
  HRESULT h = makeDevice(warp, device);
  if (SUCCEEDED(h)) {
    D3D12_INDIRECT_ARGUMENT_DESC a{};
    a.Type = D3D12_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED;
    D3D12_COMMAND_SIGNATURE_DESC c{};
    c.ByteStride = sizeof(D3D12_DRAW_INDEXED_ARGUMENTS);
    c.NumArgumentDescs = 1;
    c.pArgumentDescs = &a;
    Com<ID3D12CommandSignature> sig;
    h = device->CreateCommandSignature(&c, nullptr, IID_PPV_ARGS(&sig));
  }
  log("pipeline test: indirect draws' command signature " + (SUCCEEDED(h) ? std::string("OK") : code(h)));
  log("pipeline test: done");
}
