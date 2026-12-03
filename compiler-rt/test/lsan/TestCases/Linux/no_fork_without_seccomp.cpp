// The leak check at exit forks only if seccomp is on.
// RUN: %clangxx_lsan %s -o %t
// RUN: %run %t
// RUN: %run %t on

#include <linux/filter.h>
#include <linux/seccomp.h>
#include <signal.h>
#include <sys/prctl.h>
#include <unistd.h>

int main(int argc, char **argv) {
  if (argc > 1) {
    if (prctl(PR_GET_SECCOMP, 0, 0, 0, 0) <= 0) {
      sock_filter allow = BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ALLOW);
      sock_fprog prog = {1, &allow};
      prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0);
      if (prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER, &prog, 0, 0))
        return 1;
    }
    signal(SIGCHLD, [](int) { _exit(0); });
    return 1;
  }
  if (prctl(PR_GET_SECCOMP, 0, 0, 0, 0))
    return 0;
  signal(SIGCHLD, [](int) { _exit(1); });
}
