// A very small test harness: CHECK(cond) records a failure and carries on;
// main() returns the failure count via report().
#pragma once
#include <stdio.h>

static int g_failures = 0, g_checks = 0;
#define CHECK(cond)                                                    \
  do {                                                                 \
    g_checks++;                                                        \
    if (!(cond)) {                                                     \
      g_failures++;                                                    \
      printf("FAIL  %s:%d: %s\n", __FILE__, __LINE__, #cond);          \
    }                                                                  \
  } while (0)
#define CHECK_EQ(a, b)                                                                      \
  do {                                                                                      \
    g_checks++;                                                                             \
    long long va_ = (long long)(a), vb_ = (long long)(b);                                   \
    if (va_ != vb_) {                                                                       \
      g_failures++;                                                                         \
      printf("FAIL  %s:%d: %s == %s (%lld vs %lld)\n", __FILE__, __LINE__, #a, #b, va_, vb_); \
    }                                                                                       \
  } while (0)
#define TEST(name) static void name()
#define RUN(name)                \
  do {                           \
    int before_ = g_failures;    \
    name();                      \
    printf("%s  %s\n", g_failures == before_ ? "ok  " : "FAIL", #name); \
  } while (0)
static inline int report() {
  printf("%d checks, %d failed\n", g_checks, g_failures);
  return g_failures ? 1 : 0;
}
