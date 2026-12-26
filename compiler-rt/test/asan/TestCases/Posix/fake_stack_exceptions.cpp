// Check that the fake frames of the functions that an exception unwinds are
// collected, whatever runs next.

// RUN: %clangxx_asan -fexceptions -O0 %s -o %t
// RUN: %env_asan_opts=detect_stack_use_after_return=1:max_uar_stack_size_log=16 %run %t
// RUN: %clangxx_asan -fexceptions -O2 %s -o %t
// RUN: %env_asan_opts=detect_stack_use_after_return=1:max_uar_stack_size_log=16 %run %t

// FIXME: Fix this test for dynamic runtime on arm linux.
// UNSUPPORTED: (arm-linux || armhf-linux) && asan-dynamic-runtime

#include <initializer_list>
#include <sanitizer/asan_interface.h>
#include <stdio.h>
#include <stdlib.h>

#define NOINLINE __attribute__((noinline))

static bool may_run_out;
static bool ran_out;

// Lets `p` escape, so that it needs a fake frame, and checks that it has one.
NOINLINE void CheckFakeFrame(volatile char *p) {
  void *fake_stack = __asan_get_current_fake_stack();
  if (fake_stack &&
      __asan_addr_is_in_fake_stack(fake_stack, (void *)p, nullptr, nullptr))
    return;
  ran_out = true;
  if (!may_run_out) {
    fprintf(stderr, "Out of fake frames\n");
    abort();
  }
}

NOINLINE void UseFakeFrame() {
  volatile char frame[100];
  CheckFakeFrame(frame);
}

NOINLINE void UseSmallFakeFrame() {
  volatile char frame[8];
  CheckFakeFrame(frame);
}

struct UsesFakeFrameInDestructor {
  NOINLINE ~UsesFakeFrameInDestructor() { UseFakeFrame(); }
};

NOINLINE void ThrowPastDestructors(int count) {
  if (count == 0)
    throw 1;
  UsesFakeFrameInDestructor object;
  ThrowPastDestructors(count - 1);
}

// Has a fake frame, and nothing to clean up when an exception unwinds it.
NOINLINE void UnwoundWithFakeFrame(int destructors) {
  volatile char frame[100];
  CheckFakeFrame(frame);
  ThrowPastDestructors(destructors);
  CheckFakeFrame(frame);
}

NOINLINE void ThrowAndCatch(int destructors) {
  try {
    UnwoundWithFakeFrame(destructors);
  } catch (int) {
  }
}

NOINLINE void Use(volatile char *p) { p[0] = 0; }

// Calls `f` from deeper in the stack.
template <typename F>
__attribute__((noinline, no_sanitize("address"))) void CallDeeper(F f) {
  volatile char padding[8192];
  Use(padding);
  f();
  Use(padding);
}

// The GC runs a few times after a throw. This uses up all of them in
// destructors, from where it can't free the frame of UnwoundWithFakeFrame().
static const int kManyDestructors = 10;

int main() {
  // Throw and catch more exceptions than any size class has frames.
  for (int destructors : {0, 1}) {
    for (int i = 0; i < 2000; i++)
      ThrowAndCatch(destructors);
    // The next fake frame is at about the same depth as the leaked one.
    for (int i = 0; i < 2000; i++) {
      ThrowAndCatch(destructors);
      UseFakeFrame();
    }
    for (int i = 0; i < 2000; i++) {
      ThrowAndCatch(destructors);
      CallDeeper(UseFakeFrame);
    }
  }

  // If that does fill a size class, any fake frame that is higher in the stack
  // must free the leaked ones.
  may_run_out = true;
  CallDeeper([] {
    for (int i = 0; i < 2000 && !ran_out; i++)
      ThrowAndCatch(kManyDestructors);
  });
  // If this fails because the GC now frees these frames too, that's fine, but
  // the check below then needs another way to fill a size class.
  if (!ran_out) {
    fprintf(stderr, "Didn't fill a size class\n");
    abort();
  }
  may_run_out = false;
  UseSmallFakeFrame();
  CallDeeper(UseFakeFrame);
  return 0;
}
