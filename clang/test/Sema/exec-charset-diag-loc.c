// https://github.com/llvm/llvm-project/issues/242349
//
// "©" is two bytes in UTF-8 and one byte in ISO-8859-1. The diagnostic must
// point at the "%s" in the source, not at an offset into the converted string.

// REQUIRES: icu
// RUN: %clang_cc1 -fsyntax-only -Wformat -fexec-charset ISO-8859-1 %s 2>&1 | FileCheck --strict-whitespace %s

int printf(const char *, ...);
void f(void) {
  printf("©©%s");
}
// CHECK: exec-charset-diag-loc.c:[[@LINE-2]]:16: warning: more '%' conversions than data arguments
// CHECK-NEXT: {{ *}}[[@LINE-3]] |   printf("©©%s");
// CHECK-NEXT: {{ +}}| {{ +}}~^

// A UCN that becomes a single byte in the execution charset shortens the
// string, and the location of what follows it must account for that.
// https://github.com/llvm/llvm-project/issues/241514
void g(void) {
  printf("\N{MULTIPLICATION SIGN}%s");
}
// CHECK: exec-charset-diag-loc.c:[[@LINE-2]]:35: warning: more '%' conversions than data arguments
// CHECK-NEXT: {{ *}}[[@LINE-3]] |   printf("\N{MULTIPLICATION SIGN}%s");
// CHECK-NEXT: {{ +}}| {{ +}}~^
