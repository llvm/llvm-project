// Check that the process forked by --instrumentation-sleep-time writes the
// profile and exits if the program ends while its threads are updating indirect
// call counters, i.e. while they hold the locks of the counter tables.

// REQUIRES: system-linux,bolt-runtime

// RUN: %clangxx %cxxflags -O1 -Wl,-q -pthread %s -o %t.exe
// RUN: llvm-bolt %t.exe --instrument --instrumentation-file=%t.fdata \
// RUN:   --instrumentation-sleep-time=1000 \
// RUN:   --instrumentation-no-counters-clear -o %t.instrumented

// The pipe stays open until the forked process exits. That process blocks all
// signals while it waits for a lock, so only SIGKILL ends it.
// RUN: rm -f %t.fdata
// RUN: timeout -s KILL 30 bash -o pipefail -c "%t.instrumented | cat"
// RUN: FileCheck %s --input-file=%t.fdata

// CHECK: _Z6calleev 0 0 {{[1-9][0-9]*}}

#include <atomic>
#include <pthread.h>
#include <unistd.h>

__attribute__((noinline)) void callee() { asm volatile(""); }
void (*volatile Callee)() = callee;
std::atomic<int> Started;

// Every instance has its own call site, and with it its own table and lock.
template <int N> void *callForever(void *) {
  Callee();
  ++Started;
  for (;;)
    Callee();
}

template <int N> void startThreads() {
  pthread_t Thread;
  pthread_create(&Thread, nullptr, callForever<N>, nullptr);
  if constexpr (N > 1)
    startThreads<N - 1>();
}

int main() {
  startThreads<64>();
  while (Started < 64)
    usleep(1000);
  usleep(100000);
  _exit(0);
}
