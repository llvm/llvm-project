// RUN: %clang_tsan %s -o %t
// RUN: %run %t 2>&1 | FileCheck %s --implicit-check-not='ThreadSanitizer'

#if defined(__has_include) && __has_include(<os/recursive_lock.h>)
#  include <os/recursive_lock.h>
#endif
#include <assert.h>
#include <pthread.h>
#include <stdio.h>

// Allow compilation with older SDKs
#if !defined(OS_UNFAIR_RECURSIVE_LOCK_INIT)
int main() {
  fprintf(stderr, "global_variable = 8\n");
  return 0;
}
#else

// We can't set deployment target high enough to get the new
// os_unfair_recursive_lock_lock API (we may be running this test on an older
// OS), and as a result, the back-deploy wrapper replaces it with
// _os_unfair_recursive_lock_lock_with_options. We grab the exported
// os_unfair_recursive_lock_lock symbol to use directly when available.
extern void direct_os_unfair_recursive_lock_lock(
    os_unfair_recursive_lock_t lock) __asm__("_os_unfair_recursive_lock_lock")
    __attribute__((weak_import));

long global_variable;
os_unfair_recursive_lock lock = OS_UNFAIR_RECURSIVE_LOCK_INIT;
char direct_available = 0;
char flags_available = 0;

void *Thread(void *a) {
  os_unfair_recursive_lock_lock(&lock);
  os_unfair_recursive_lock_lock(&lock);
  global_variable++;
  os_unfair_recursive_lock_unlock(&lock);
  os_unfair_recursive_lock_unlock(&lock);
  return NULL;
}

void *ThreadDirect(void *a) {
  if (direct_os_unfair_recursive_lock_lock) {
    direct_os_unfair_recursive_lock_lock(&lock);
    direct_os_unfair_recursive_lock_lock(&lock);
    direct_available = 1;
    global_variable++;
    os_unfair_recursive_lock_unlock(&lock);
    os_unfair_recursive_lock_unlock(&lock);
    return NULL;
  }
  return Thread(a);
}

void *ThreadWithFlags(void *a) {
#  pragma clang diagnostic push
#  pragma clang diagnostic ignored "-Wunguarded-availability-new"
  if (os_unfair_recursive_lock_lock_with_flags) {
    os_unfair_recursive_lock_lock_with_flags(
        &lock, OS_UNFAIR_RECURSIVE_LOCK_FLAG_ADAPTIVE_SPIN);
    os_unfair_recursive_lock_lock_with_flags(
        &lock, OS_UNFAIR_RECURSIVE_LOCK_FLAG_NONE);
    flags_available = 1;
    global_variable++;
    os_unfair_recursive_lock_unlock(&lock);
    os_unfair_recursive_lock_unlock(&lock);
    return NULL;
  }
#  pragma clang diagnostic pop
  return Thread(a);
}

void *ThreadTrylock(void *a) {
  if (os_unfair_recursive_lock_trylock(&lock)) {
    assert(os_unfair_recursive_lock_trylock(&lock));
    global_variable++;
    os_unfair_recursive_lock_unlock(&lock);
    os_unfair_recursive_lock_unlock(&lock);
  } else {
    os_unfair_recursive_lock_lock(&lock);
    global_variable++;
    os_unfair_recursive_lock_unlock(&lock);
  }
  return NULL;
}

static void run_pair(void *(*fn)(void *)) {
  pthread_t t1, t2;
  pthread_create(&t1, NULL, fn, NULL);
  pthread_create(&t2, NULL, fn, NULL);
  pthread_join(t1, NULL);
  pthread_join(t2, NULL);
}

int main() {
  global_variable = 0;

  run_pair(Thread);
  run_pair(ThreadDirect);
  run_pair(ThreadWithFlags);
  run_pair(ThreadTrylock);

  fprintf(stderr,
          "global_variable = %ld, direct %savailable, with_flags %savailable\n",
          global_variable, direct_available ? "" : "un",
          flags_available ? "" : "un");
  return 0;
}

#endif

// CHECK: global_variable = 8
