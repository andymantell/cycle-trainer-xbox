#include "pipelines.h"

#include <chrono>
#include <cstdio>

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

bool Pipelines::run(std::string* err) {
  auto seconds = [] { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
  const std::vector<Job> jobs = std::move(jobs_);
  jobs_.clear();
  const double from = seconds();
  double slowest = 0;
  std::string slow, failed;
  char b[200];
  for (const Job& j : jobs) {
    if (stop) {
      failed = "stopped";
      break;
    }
    const double start = seconds();
    j.out->Reset();
    const HRESULT h = j.compute ? device_->CreateComputePipelineState(&j.c, IID_PPV_ARGS(j.out->GetAddressOf()))
                                : device_->CreateGraphicsPipelineState(&j.g, IID_PPV_ARGS(j.out->GetAddressOf()));
    if (const double took = seconds() - start; took > slowest) slowest = took, slow = j.what;
    if (FAILED(h)) j.out->Reset();
    const HRESULT gone = device_->GetDeviceRemovedReason();
    if (FAILED(gone) || (FAILED(h) && j.needed && failed.empty())) {
      std::snprintf(b, sizeof b, "%s: 0x%08lx%s", j.what.c_str(), static_cast<unsigned long>(FAILED(gone) ? gone : h),
                    FAILED(gone) ? " (the GPU device was lost)" : "");
      failed = b;
    }
    if (FAILED(gone)) break;  // (none of the rest can be made)
  }
  std::snprintf(b, sizeof b, "%d pipelines in %.2f s; slowest %s %.1f s", int(jobs.size()), seconds() - from, slow.c_str(), slowest);
  note_ = b;
  if (failed.empty()) return true;
  if (err) *err = failed;
  return false;
}
