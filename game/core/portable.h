// The few POSIX calls the core uses, on MSVC too.
#pragma once
#include <cstdio>
#include <ctime>
#ifdef _WIN32
#include <io.h>
inline std::tm* localtime_r(const std::time_t* t, std::tm* out) { return localtime_s(out, t) == 0 ? out : nullptr; }
inline int fsync(int fd) { return _commit(fd); }
#ifndef fileno
#define fileno _fileno
#endif
#else
#include <unistd.h>
#endif
