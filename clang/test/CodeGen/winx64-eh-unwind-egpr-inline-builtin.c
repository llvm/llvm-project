// RUN: %clang_cc1 -triple x86_64-windows-msvc -target-feature +egpr -fwinx64-eh-unwind=v1 -emit-llvm %s -o - | FileCheck %s

// The EGPR unwind version check applies to the clone holding the body of an
// inline builtin, not to the declaration of the library function.

int vprintf(const char *fmt, __builtin_va_list ap);
extern inline __attribute__((always_inline)) __attribute__((gnu_inline))
int printf(const char *fmt, ...) {
  __builtin_va_list ap;
  __builtin_va_start(ap, fmt);
  int r = vprintf(fmt, ap);
  __builtin_va_end(ap);
  return r;
}

int use(const char *s) {
  return printf(s, 1);
}

// CHECK: define internal i32 @printf.inline(
// CHECK-NOT: "winx64-eh-unwind"
