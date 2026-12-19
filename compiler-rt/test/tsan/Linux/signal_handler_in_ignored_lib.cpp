// RUN: rm -rf %t.dir
// RUN: mkdir %t.dir
// RUN: %clangxx_tsan -O1 %s -DLIB -fPIC -fno-sanitize=thread -shared -o %dynamiclib %ld_flags_rpath_so
// RUN: %clangxx_tsan -O1 %s -o %t.dir/executable %ld_flags_rpath_exe
// RUN: %run %t.dir/executable 2>&1 | FileCheck %s
// RUN: %env_tsan_opts=suppressions='%s.supp' %run %t.dir/executable 2>&1 | FileCheck %s

// A signal that TSan defers is handled when the interceptor that is running
// exits. If that is a nested interceptor and the outer one was called from a
// library listed in a called_from_lib suppression, the handler must still get
// the synchronization of its semaphore calls.
//
// The sampled thread writes `x`, then calls into the ignored library, which
// sends itself a signal and calls strdup (the outer interceptor), whose malloc
// is the nested one. The handler hands over to the main thread, which reads
// `x`. Nothing but the handler's semaphores orders the two accesses.

// REQUIRES: stable-runtime

#ifndef LIB

#  include <pthread.h>
#  include <semaphore.h>
#  include <signal.h>
#  include <stdio.h>

extern "C" void raise_signal_and_allocate();

static sem_t sem2, sem3, sem4;
static int x;

static void handler(int, siginfo_t *, void *) {
  sem_post(&sem2);
  while (sem_wait(&sem3) == -1) {
  }
  sem_post(&sem4);
}

static void *sampled_thread(void *) {
  x = 42;
  raise_signal_and_allocate();
  return nullptr;
}

int main() {
  struct sigaction action = {};
  action.sa_sigaction = handler;
  action.sa_flags = SA_SIGINFO | SA_RESTART;
  sigaction(SIGPROF, &action, nullptr);
  sem_init(&sem2, 0, 0);
  sem_init(&sem3, 0, 0);
  sem_init(&sem4, 0, 0);

  pthread_t thread;
  pthread_create(&thread, nullptr, sampled_thread, nullptr);

  while (sem_wait(&sem2) == -1) {
  }
  int value = *(volatile int *)&x;
  (void)value;
  sem_post(&sem3);
  while (sem_wait(&sem4) == -1) {
  }

  pthread_join(thread, nullptr);
  fprintf(stderr, "DONE\n");
  return 0;
}

#else // #ifdef LIB

#  include <signal.h>
#  include <stdlib.h>
#  include <string.h>
#  include <sys/syscall.h>
#  include <unistd.h>

extern "C" void raise_signal_and_allocate() {
  // Raw syscall, so TSan does not intercept it and treat the signal as
  // synchronous. Sending the signal to the calling thread makes TSan defer the handler
  // until the next interceptor exits: here, the malloc nested in strdup.
  syscall(SYS_tgkill, getpid(), syscall(SYS_gettid), SIGPROF);
  // volatile, so the compiler cannot remove the strdup/free pair.
  char *volatile copy = strdup("x");
  free(copy);
}

#endif // #ifdef LIB

// CHECK-NOT: WARNING: ThreadSanitizer
// CHECK: DONE
