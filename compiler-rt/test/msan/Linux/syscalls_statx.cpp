// RUN: %clangxx_msan -DPRE1 -O0 %s -o %t && not %run %t 2>&1 | FileCheck %s
// RUN: %clangxx_msan -DPRE2 -O0 %s -o %t && not %run %t 2>&1 | FileCheck %s
// RUN: %clangxx_msan -O0 %s -o %t && %run %t

#include <assert.h>
#include <string.h>
#include <sys/stat.h>

#include <sanitizer/linux_syscall_hooks.h>
#include <sanitizer/msan_interface.h>

int main() {
  char buf[512];
  char path[] = "/path/to/file";

#if defined(PRE1)
  __msan_poison(path, 1);
  __sanitizer_syscall_pre_statx(5, path, 0, 0, buf);
  // CHECK: MemorySanitizer: use-of-uninitialized-value
#elif defined(PRE2)
  __msan_poison(path + strlen(path), 1);
  __sanitizer_syscall_pre_statx(5, path, 0, 0, buf);
  // CHECK: MemorySanitizer: use-of-uninitialized-value
#else
  __msan_poison(buf, sizeof(buf));
  __sanitizer_syscall_pre_statx(5, path, 0, 0, buf);

  // Failed syscall must not unpoison the output buffer.
  __sanitizer_syscall_post_statx(-1, 5, path, 0, 0, buf);
  assert(__msan_test_shadow(buf, sizeof(buf)) == 0);

  // Successful syscall unpoisons exactly struct statx (256 bytes).
  __sanitizer_syscall_post_statx(0, 5, path, 0, 0, buf);
#  ifdef STATX_TYPE
  assert(__msan_test_shadow(buf, sizeof(buf)) == sizeof(struct statx));
#  else
  assert(__msan_test_shadow(buf, sizeof(buf)) == 256);
#  endif

  // Null filename and buffer must be handled safely.
  __sanitizer_syscall_pre_statx(5, nullptr, 0, 0, nullptr);
  __sanitizer_syscall_post_statx(0, 5, nullptr, 0, 0, nullptr);
#endif
  return 0;
}
