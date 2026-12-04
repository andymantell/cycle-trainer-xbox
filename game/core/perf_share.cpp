#include "perf_share.h"

#include <chrono>
#include <thread>

#include "http.h"

HttpRequest perfRequest(const std::string& bridgeIp, long id, const std::string& title, const std::string& text) {
  MultipartFile f{"file", "perf-" + std::to_string(id) + ".txt", "text/plain; charset=utf-8", text};
  HttpRequest r;
  r.method = "POST";
  r.url = "http://" + bridgeIp + "/perf?" +
          formEncode({{"id", std::to_string(id)}, {"size", std::to_string(text.size())}, {"title", title}});
  std::string type;
  r.body = multipartBody({}, f, type);
  r.headers = {{"Content-Type", type}};
  r.timeoutSeconds = 20;
  return r;
}

void PerfShare::send(const std::string& bridgeIp, long id, const std::string& title, const std::string& text) {
  step_ = Step::Sending;
  error_.clear();
  page_ = "http://" + bridgeIp + "/perf";
  HttpRequest r = perfRequest(bridgeIp, id, title, text);
  std::packaged_task<std::string()> task([r] {
    HttpResponse a = httpSend(r);
    if (a.status == 200) return std::string();
    if (a.status == 0) return a.error.empty() ? std::string("the handlebars didn't answer") : a.error;
    return "the handlebars said " + (a.body.empty() ? std::to_string(a.status) : a.body);
  });
  job_ = task.get_future();
  std::thread(std::move(task)).detach();
}

void PerfShare::poll() {
  if (!job_.valid() || job_.wait_for(std::chrono::seconds(0)) != std::future_status::ready) return;
  error_ = job_.get();
  step_ = error_.empty() ? Step::Sent : Step::Failed;
}
