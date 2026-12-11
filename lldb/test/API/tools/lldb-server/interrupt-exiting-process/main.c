#define _GNU_SOURCE
#include <sched.h>
#include <stdlib.h>
#include <sys/syscall.h>
#include <unistd.h>

static int hold(void *arg) {
  for (;;)
    pause();
  return 0;
}

int main(void) {
  // lldb-server does not trace a thread created with CLONE_UNTRACED. This one
  // keeps the process alive after the main thread, the only thread that
  // lldb-server traces, has exited.
  const size_t stack_size = 64 * 1024;
  char *stack = malloc(stack_size);
  clone(hold, stack + stack_size,
        CLONE_VM | CLONE_FS | CLONE_FILES | CLONE_SIGHAND | CLONE_THREAD |
            CLONE_SYSVSEM | CLONE_UNTRACED,
        NULL);

  // Exit only the main thread. Returning from main would end the whole
  // process.
  syscall(SYS_exit, 0);
  return 0;
}
