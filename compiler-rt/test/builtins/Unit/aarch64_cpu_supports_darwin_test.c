// REQUIRES: aarch64-target-arch
// REQUIRES: native-run
// REQUIRES: darwin
// REQUIRES: librt_has_aarch64
// RUN: %clang_builtins -DNO_INIT %s %librt -o %t.noinit && %run %t.noinit
// RUN: %clang_builtins %s %librt -o %t && %run %t

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <sys/sysctl.h>

static int sysctl_has(const char *name) {
  int32_t val = 0;
  size_t size = sizeof(val);
  if (sysctlbyname(name, &val, &size, NULL, 0))
    return 0;
  return val != 0;
}

#define CHECK_FEATURE(feature, sysctl_name)                                    \
  do {                                                                         \
    int expected = sysctl_has(sysctl_name);                                    \
    int actual = __builtin_cpu_supports(feature) != 0;                         \
    if (expected != actual) {                                                  \
      printf("%s: expected %d, got %d\n", feature, expected, actual);          \
      failed = 1;                                                              \
    }                                                                          \
  } while (0)

int main(void) {
  int failed = 0;

#ifndef NO_INIT
  __builtin_cpu_init();
#endif

  if (!__builtin_cpu_supports("fp")) {
    printf("fp: expected 1, got 0\n");
    failed = 1;
  }

  CHECK_FEATURE("simd", "hw.optional.neon");
  CHECK_FEATURE("crc", "hw.optional.armv8_crc32");
  CHECK_FEATURE("lse", "hw.optional.arm.FEAT_LSE");
  CHECK_FEATURE("sha2", "hw.optional.arm.FEAT_SHA256");
  CHECK_FEATURE("aes", "hw.optional.arm.FEAT_PMULL");
  CHECK_FEATURE("dotprod", "hw.optional.arm.FEAT_DotProd");

  return failed;
}
