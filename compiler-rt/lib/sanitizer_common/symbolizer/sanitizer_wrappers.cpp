//===-- sanitizer_wrappers.cpp ----------------------------------*- C++ -*-===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Isolates the symbolizer from the process. Only the allocator is shared, other
// functions are from llvm-libc, or replaced here.
//
//===----------------------------------------------------------------------===//

#include <errno.h>
#include <pthread.h>
#include <signal.h>
#include <stdlib.h>
#include <string.h>

#include <__verbose_abort>

extern "C" {

// Sanitizers call the symbolizer under a lock, so it does not need its own.
int pthread_cond_broadcast(pthread_cond_t *cond) { return 0; }
int pthread_cond_wait(pthread_cond_t *cond, pthread_mutex_t *mutex) {
  return 0;
}
int pthread_mutex_lock(pthread_mutex_t *mutex) { return 0; }
int pthread_mutex_unlock(pthread_mutex_t *mutex) { return 0; }
int pthread_mutex_destroy(pthread_mutex_t *mutex) { return 0; }
int pthread_mutex_init(pthread_mutex_t *mutex,
                       const pthread_mutexattr_t *attr) {
  return 0;
}
int pthread_mutexattr_destroy(pthread_mutexattr_t *attr) { return 0; }
int pthread_mutexattr_init(pthread_mutexattr_t *attr) { return 0; }
int pthread_mutexattr_settype(pthread_mutexattr_t *attr, int type) {
  return 0;
}

// Do not change errno of the process.
int *__errno_location() {
  static int symbolizer_errno;
  return &symbolizer_errno;
}

// Without no_builtin the compiler can replace the body with a call to calloc.
__attribute__((noinline, no_builtin)) void *calloc(size_t num, size_t size) {
  size_t bytes;
  if (__builtin_mul_overflow(num, size, &bytes))
    return nullptr;
  void *ptr = malloc(bytes);
  if (ptr)
    memset(ptr, 0, bytes);
  return ptr;
}

// Only LLVM stack traces use it, and they are disabled.
char *realpath(const char *path, char *resolved_path) {
  errno = ENOENT;
  return nullptr;
}

void abort() { __builtin_trap(); }

// The symbolizer should not depend on the environment, change signals, exit or
// print errors.
char *getenv(const char *name) { return nullptr; }
void exit(int status) { abort(); }
int sigfillset(sigset_t *set) { return 0; }
int sigprocmask(int how, const sigset_t *set, sigset_t *oldset) { return 0; }
void __abort_message(const char *format, ...) { abort(); }

}  // extern "C"

void std::__libcpp_verbose_abort(const char *format, ...) noexcept { abort(); }

// The compiler can add calls to these after the bitcode is linked.
__attribute__((used)) static void *const Libcalls[] = {
    (void *)memcpy, (void *)memmove, (void *)memset};
