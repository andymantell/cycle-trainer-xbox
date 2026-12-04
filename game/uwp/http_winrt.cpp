// http.h's transport on the Xbox: Windows.Web.Http (WinRT's HttpClient).
// Called from worker threads (the Strava queue, a sign-in), never the
// frame loop: it blocks.
#include <winrt/Windows.Foundation.h>
#include <winrt/Windows.Security.Cryptography.h>
#include <winrt/Windows.Storage.Streams.h>
#include <winrt/Windows.Web.Http.Headers.h>
#include <winrt/Windows.Web.Http.h>

#include <chrono>

#include "http.h"

HttpResponse winrtHttp(const HttpRequest& r) {
  using namespace winrt::Windows::Web::Http;
  using winrt::Windows::Foundation::AsyncStatus;
  using winrt::Windows::Foundation::Uri;
  HttpResponse out;
  try {
    try {
      winrt::init_apartment(winrt::apartment_type::multi_threaded);  // a new worker thread
    } catch (const winrt::hresult_error&) {
      // already in an apartment: fine
    }
    HttpClient client;
    HttpRequestMessage msg(r.method == "POST" ? HttpMethod::Post() : HttpMethod::Get(), Uri(winrt::to_hstring(r.url)));
    std::string contentType;
    for (auto& [k, v] : r.headers) {
      if (k == "Content-Type") contentType = v;
      else msg.Headers().TryAppendWithoutValidation(winrt::to_hstring(k), winrt::to_hstring(v));
    }
    if (r.method == "POST") {
      auto buffer = winrt::Windows::Security::Cryptography::CryptographicBuffer::CreateFromByteArray(
          winrt::array_view<const uint8_t>(reinterpret_cast<const uint8_t*>(r.body.data()),
                                           reinterpret_cast<const uint8_t*>(r.body.data()) + r.body.size()));
      HttpBufferContent content(buffer);
      if (!contentType.empty())
        content.Headers().TryAppendWithoutValidation(L"Content-Type", winrt::to_hstring(contentType));
      msg.Content(content);
    }
    auto send = client.SendRequestAsync(msg);
    if (send.wait_for(std::chrono::seconds(r.timeoutSeconds)) != AsyncStatus::Completed) {
      send.Cancel();
      out.error = "no answer in time";
      return out;
    }
    HttpResponseMessage resp = send.GetResults();
    auto body = resp.Content().ReadAsBufferAsync().get();
    out.body.assign(reinterpret_cast<const char*>(body.data()), body.Length());
    out.status = long(resp.StatusCode());
  } catch (const winrt::hresult_error& e) {
    out.status = 0;
    out.error = winrt::to_string(e.message());
    if (out.error.empty()) out.error = "network error";
  }
  return out;
}
