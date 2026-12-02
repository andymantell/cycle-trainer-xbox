// setenv for the tests that set TZ, on MSVC too.
#pragma once
#include <cstdlib>
#include <ctime>
#ifdef _WIN32
inline int setenv(const char* name, const char* value, int) {
  int r = _putenv_s(name, value);
  _tzset();
  return r;
}
inline void tzset() { _tzset(); }
#endif
