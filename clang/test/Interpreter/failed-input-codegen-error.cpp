// REQUIRES: host-supports-jit
// Sema rejects aliases on Darwin.
// UNSUPPORTED: system-darwin
// RUN: cat %s | clang-repl 2>&1 | FileCheck %s

// CodeGen reports this error at the end of the unit. The input fails, and the
// next input works.

extern "C" int printf(const char *, ...);

extern "C" int no_target(); extern "C" int ali() __attribute__((alias("no_target")));
// CHECK: error: alias must point to a defined variable or function
printf("after = %d\n", 2);
// CHECK: after = 2

%quit
