// RUN: %clangxx_msan -O0 %s -o %t && %run %t

// Check that the stat/lstat/fstat syscall hooks unpoison everything that
// syscall(__NR_stat, ...) and friends write. On all architectures, these are
// the "new" stat syscalls, which fill in the full struct stat. Not all
// architectures have all of them (e.g. the asm-generic ones only have fstat).

#include <assert.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>

#include <sanitizer/linux_syscall_hooks.h>
#include <sanitizer/msan_interface.h>

int main() {
  const char *path = "/";
  struct stat st;
  long res;

#ifdef SYS_stat
  __msan_poison(&st, sizeof(st));
  __sanitizer_syscall_pre_stat(path, &st);
  res = syscall(SYS_stat, path, &st);
  __sanitizer_syscall_post_stat(res, path, &st);
  assert(res == 0);
  assert(__msan_test_shadow(&st, sizeof(st)) == -1);
#endif

#ifdef SYS_lstat
  __msan_poison(&st, sizeof(st));
  __sanitizer_syscall_pre_lstat(path, &st);
  res = syscall(SYS_lstat, path, &st);
  __sanitizer_syscall_post_lstat(res, path, &st);
  assert(res == 0);
  assert(__msan_test_shadow(&st, sizeof(st)) == -1);
#endif

#ifdef SYS_fstat
  int fd = open(path, O_RDONLY);
  assert(fd >= 0);
  __msan_poison(&st, sizeof(st));
  __sanitizer_syscall_pre_fstat(fd, &st);
  res = syscall(SYS_fstat, fd, &st);
  __sanitizer_syscall_post_fstat(res, fd, &st);
  assert(res == 0);
  assert(__msan_test_shadow(&st, sizeof(st)) == -1);
  close(fd);
#endif

  return 0;
}
