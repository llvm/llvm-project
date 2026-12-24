// Check that the instrumentation runtime reports a failed mmap and exits.

// REQUIRES: system-linux,bolt-runtime

// RUN: %clang %cflags %s -o %t.exe -Wl,-q

// The runtime maps its allocator when the program starts. A mapping of size
// zero fails with EINVAL.
// RUN: llvm-bolt %t.exe -o %t.instr --instrument \
// RUN:   --instrumentation-file=%t.fdata --instrumentation-max-size=0
// RUN: not %t.instr 2>&1 | FileCheck %s

// CHECK: Assertion failed: BumpPtrAllocator: failed to mmap stack!

int main(void) { return 0; }
