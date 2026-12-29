// RUN: %clang_cc1 -triple s390x-none-zos -fexec-charset IBM-1047 %s -std=c++23 -fsyntax-only -verify
// RUN: not %clang_cc1 -triple s390x-none-zos -fexec-charset IBM-1047 %s -std=c++23 -fsyntax-only -DCOLUMN 2>&1 | FileCheck --strict-whitespace %s

// https://github.com/llvm/llvm-project/issues/241514
// https://github.com/llvm/llvm-project/issues/242350
//
// In IBM-1047, \x68 is U+00C7 (LATIN CAPITAL LETTER C WITH CEDILLA), so the
// asm string below is converted to UTF-8 with a different length than the
// source token. Computing diagnostic locations within the string must not
// assert, and must point at the right place in the source.
#ifndef COLUMN
void f(unsigned x) {
  __asm__("\tXR %[\x68\x68\x68],%[z]" : [\u{c7}\u{c7}\u{c7}] "=r"(x)); // expected-error {{unknown symbolic operand name in inline assembly string}}
}

// The numeric escapes in the first token make the converted string longer, so
// the location of the error in the second token must account for that.
void g(unsigned x) {
  __asm__("\x68\x68\x68\x68\n"
          "\tXR %[bad]" // expected-error {{unknown symbolic operand name in inline assembly string}}
          : "=r"(x));
}
#else
// Check the exact column of the diagnostic, not just the line.
void h(unsigned x) {
  __asm__("\x68\x68\x68\x68\n"
          "\tXR %[bad]"
          : "=r"(x));
}
// CHECK: systemz-charset-asm-diag-loc.cpp:[[@LINE-3]]:19: error: unknown symbolic operand name in inline assembly string
// CHECK-NEXT: {{ *}}[[@LINE-5]] |   __asm__("\x68\x68\x68\x68\n"
// CHECK-NEXT: {{ +}}|           {{~+}}
// CHECK-NEXT: {{ *}}[[@LINE-6]] |           "\tXR %[bad]"
// CHECK-NEXT: {{ +}}|           ~~~~~~~~^{{~+}}

// The error is in the middle of the first token, after escapes that grow.
void i(unsigned x) {
  __asm__("\x68\x68\x68\x68 %[bad]" : "=r"(x));
}
// CHECK: systemz-charset-asm-diag-loc.cpp:[[@LINE-2]]:31: error: unknown symbolic operand name in inline assembly string
#endif
