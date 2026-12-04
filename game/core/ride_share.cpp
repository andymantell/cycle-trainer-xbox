#include "ride_share.h"

#include <chrono>
#include <fstream>
#include <iterator>
#include <thread>

#include "http.h"

namespace {
// One file to the bridge; "" if it took it, else why not.
std::string sendFile(const std::string& ip, long start, const char* kind, const std::string& title,
                     const std::string& path, const char* contentType) {
  std::ifstream in(path, std::ios::binary);
  if (!in) return std::string("the ride's ") + kind + " file is missing";
  MultipartFile f{"file", std::to_string(start) + "." + kind, contentType,
                  std::string(std::istreambuf_iterator<char>(in), {})};
  HttpRequest r;
  r.method = "POST";
  r.url = "http://" + ip + "/upload?" +
          formEncode({{"id", std::to_string(start)}, {"kind", kind}, {"size", std::to_string(f.bytes.size())}, {"title", title}});
  std::string type;
  r.body = multipartBody({}, f, type);
  r.headers = {{"Content-Type", type}};
  r.timeoutSeconds = 30;
  HttpResponse a = httpSend(r);
  if (a.status == 200) return "";
  if (a.status == 0) return a.error.empty() ? "the handlebars didn't answer" : a.error;
  return "the handlebars said " + (a.body.empty() ? std::to_string(a.status) : a.body);
}
}  // namespace

void RideShare::send(const std::string& bridgeIp, long start, const std::string& title, const std::string& fitPath,
                     const std::string& picturePath) {
  reset();
  page_ = "http://" + bridgeIp + "/ride";
  step_ = Step::Sending;
  std::packaged_task<std::string()> task([=] {
    std::string why = sendFile(bridgeIp, start, "fit", title, fitPath, "application/vnd.ant.fit");
    if (why.empty() && !picturePath.empty()) {
      std::ifstream test(picturePath, std::ios::binary);
      if (test) why = sendFile(bridgeIp, start, "jpg", title, picturePath, "image/jpeg");
    }
    return why;
  });
  job_ = task.get_future();
  std::thread(std::move(task)).detach();  // quitting mid-send doesn't wait for it
}

void RideShare::poll() {
  if (!job_.valid() || job_.wait_for(std::chrono::seconds(0)) != std::future_status::ready) return;
  error_ = job_.get();
  step_ = error_.empty() ? Step::Sent : Step::Failed;
}

void RideShare::reset() {
  step_ = Step::Idle;
  error_.clear();
  page_.clear();
  job_ = {};  // a send still going finishes on its own; its answer is dropped
}
