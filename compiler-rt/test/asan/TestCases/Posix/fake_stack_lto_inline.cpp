// Check that the GC of the fake stack doesn't free a live frame when LTO has
// inlined another function that has a fake frame into the same function.

// REQUIRES: lld-available, lto
// RUN: %clangxx_asan -fexceptions -O2 -flto -c %s -o %t.main.o
// RUN: %clangxx_asan -fexceptions -O2 -flto -DINLINED -c %s -o %t.inlined.o
// RUN: %clangxx_asan -fexceptions -O2 -flto -fuse-ld=lld %t.main.o %t.inlined.o -o %t
// RUN: %env_asan_opts=detect_stack_use_after_return=1 %run %t

// FIXME: Fix this test for dynamic runtime on arm linux.
// UNSUPPORTED: (arm-linux || armhf-linux) && asan-dynamic-runtime

// Volatile, so that the arrays aren't known to be safe without a fake frame.
extern void (*volatile use)(volatile char *p);

#ifdef INLINED

void Inlined() {
  volatile char frame[100];
  use(frame);
}

#else

void Inlined();

#  define NOINLINE __attribute__((noinline))

NOINLINE void Use(volatile char *p) { p[0] = 0; }
void (*volatile use)(volatile char *p) = Use;

NOINLINE void Throw() { throw 1; }

NOINLINE void HasLiveFrame() {
  volatile char frame[100];
  use(frame);
  try {
    Throw();
  } catch (int) {
  }
  // This runs the GC.
  [[clang::always_inline]] Inlined();
  use(frame);
}

int main() {
  HasLiveFrame();
  return 0;
}

#endif
