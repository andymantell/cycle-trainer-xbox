// Where a load's time goes: marks with the seconds since the one before,
// kept until the host takes them for its log (spike.log on the Xbox).
// Safe from any thread.
#pragma once
#include <string>
#include <vector>

// "what" just finished: noted with the time since the last mark.
void loadMark(const std::string& what);
// The marks so far ("load: game init 3.2 s (at 12.5 s)"), and forgets them.
std::vector<std::string> takeLoadMarks();

// Marks the time from here to the end of the scope.
class LoadTimer {
 public:
  explicit LoadTimer(std::string what);
  ~LoadTimer();
  LoadTimer(const LoadTimer&) = delete;
  LoadTimer& operator=(const LoadTimer&) = delete;

 private:
  std::string what_;
  double from_;
};
