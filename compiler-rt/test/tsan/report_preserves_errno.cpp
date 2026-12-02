// RUN: %clangxx_tsan -O1 %s -o %t && %deflake %run %t 2>&1 | FileCheck %s
// Printing a report must not change the errno seen by the instrumented code
// (stderr is not a tty here, so color=auto probes it with isatty).
#include "test.h"
#include <errno.h>

int Global;

void *Thread1(void *x) {
  barrier_wait(&barrier);
  errno = 7;
  Global++;
  int e = errno;
  fprintf(stderr, "errno after racy access: %d\n", e);
  return NULL;
}

void *Thread2(void *x) {
  Global--;
  barrier_wait(&barrier);
  return NULL;
}

int main() {
  barrier_init(&barrier, 2);
  pthread_t t[2];
  pthread_create(&t[0], NULL, Thread1, NULL);
  pthread_create(&t[1], NULL, Thread2, NULL);
  pthread_join(t[0], NULL);
  pthread_join(t[1], NULL);
  return 0;
}

// CHECK: WARNING: ThreadSanitizer: data race
// CHECK: errno after racy access: 7
