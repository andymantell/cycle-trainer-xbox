#include "audio_out.h"

#include <windows.h>
#include <xaudio2.h>

#include <array>
#include <atomic>
#include <cstdio>
#include <vector>

namespace {
constexpr int kFrames = 512, kBuffers = 3;

std::string hr(const char* what, HRESULT h) {
  char b[96];
  std::snprintf(b, sizeof b, "%s failed (0x%08lx)", what, static_cast<unsigned long>(h));
  return b;
}
}  // namespace

struct AudioOut::Impl : IXAudio2VoiceCallback {
  IXAudio2* x = nullptr;
  IXAudio2MasteringVoice* master = nullptr;
  IXAudio2SourceVoice* voice = nullptr;
  Render render;
  std::array<std::vector<float>, kBuffers> bufs;
  int next = 0;
  std::atomic<bool> stopping{false};

  void submit() {
    std::vector<float>& b = bufs[size_t(next)];
    next = (next + 1) % kBuffers;
    render(b.data(), kFrames);
    XAUDIO2_BUFFER xb{};
    xb.AudioBytes = UINT32(b.size() * sizeof(float));
    xb.pAudioData = reinterpret_cast<const BYTE*>(b.data());
    voice->SubmitSourceBuffer(&xb);
  }

  // IXAudio2VoiceCallback, on XAudio2's thread.
  void STDMETHODCALLTYPE OnBufferEnd(void*) override {
    if (!stopping) submit();
  }
  void STDMETHODCALLTYPE OnVoiceProcessingPassStart(UINT32) override {}
  void STDMETHODCALLTYPE OnVoiceProcessingPassEnd() override {}
  void STDMETHODCALLTYPE OnStreamEnd() override {}
  void STDMETHODCALLTYPE OnBufferStart(void*) override {}
  void STDMETHODCALLTYPE OnLoopEnd(void*) override {}
  void STDMETHODCALLTYPE OnVoiceError(void*, HRESULT) override {}
};

AudioOut::AudioOut() = default;
AudioOut::~AudioOut() { stop(); }

bool AudioOut::start(int rate, Render render, std::string* err) {
  if (impl_) return true;
  auto im = std::make_unique<Impl>();
  im->render = std::move(render);
  for (auto& b : im->bufs) b.assign(size_t(kFrames) * 2, 0.0f);
  // XAudio2 2.9 doesn't need COM, but the desktop host hasn't set it up
  // either way, and it costs nothing to ask (a mismatch is harmless here).
  CoInitializeEx(nullptr, COINIT_MULTITHREADED);
  HRESULT h = XAudio2Create(&im->x, 0, XAUDIO2_DEFAULT_PROCESSOR);
  if (FAILED(h)) {
    if (err) *err = hr("XAudio2Create", h);
    return false;
  }
  h = im->x->CreateMasteringVoice(&im->master);
  if (FAILED(h)) {
    if (err) *err = hr("CreateMasteringVoice (no audio device?)", h);
    im->x->Release();
    return false;
  }
  WAVEFORMATEX f{};
  f.wFormatTag = WAVE_FORMAT_IEEE_FLOAT;
  f.nChannels = 2;
  f.nSamplesPerSec = DWORD(rate);
  f.wBitsPerSample = 32;
  f.nBlockAlign = WORD(f.nChannels * f.wBitsPerSample / 8);
  f.nAvgBytesPerSec = f.nSamplesPerSec * f.nBlockAlign;
  h = im->x->CreateSourceVoice(&im->voice, &f, 0, XAUDIO2_DEFAULT_FREQ_RATIO, im.get());
  if (FAILED(h)) {
    if (err) *err = hr("CreateSourceVoice", h);
    im->master->DestroyVoice();
    im->x->Release();
    return false;
  }
  for (int i = 0; i < kBuffers; i++) im->submit();
  im->voice->Start(0);
  impl_ = std::move(im);
  return true;
}

void AudioOut::stop() {
  if (!impl_) return;
  impl_->stopping = true;
  impl_->voice->Stop(0);
  impl_->voice->DestroyVoice();  // waits for any callback in progress
  impl_->master->DestroyVoice();
  impl_->x->Release();
  impl_.reset();
}

bool AudioOut::running() const { return impl_ != nullptr; }
