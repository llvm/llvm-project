// The leak check must report an error instead of hanging if seccomp kills
// ptrace in the tracer thread.
// RUN: %clangxx_lsan %s -o %t
// RUN: not %run %t 2>&1 | FileCheck %s

// UNSUPPORTED: android

#include <linux/filter.h>
#include <linux/seccomp.h>
#include <stddef.h>
#include <sys/prctl.h>
#include <sys/syscall.h>

int main() {
  sock_filter filter[] = {
      BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(seccomp_data, nr)),
      BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, SYS_ptrace, 0, 1),
      BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_KILL),
      BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ALLOW),
  };
  sock_fprog prog = {sizeof(filter) / sizeof(filter[0]), filter};
  prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0);
  // Exit with 0 so that the test fails if the filter is not installed.
  if (prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER, &prog, 0, 0))
    return 0;
}

// CHECK: WARNING: the tracer thread was killed by signal
// CHECK: LeakSanitizer has encountered a fatal error
