// Check that conflicting asm-label definitions are diagnosed.
//
// RUN: %clang_cc1 -triple x86_64-linux-gnu    -emit-llvm-only -verify=expected,linux  -DFUNC       %s
// RUN: %clang_cc1 -triple x86_64-apple-macosx -emit-llvm-only -verify=expected,darwin -DFUNC       %s
// RUN: %clang_cc1 -triple x86_64-linux-gnu    -emit-llvm-only -verify=expected,linux  -DVAR        %s
// RUN: %clang_cc1 -triple x86_64-apple-macosx -emit-llvm-only -verify=expected,darwin -DVAR        %s
// RUN: %clang_cc1 -triple x86_64-linux-gnu    -emit-llvm-only -verify                 -DGNU_INLINE %s

#ifdef FUNC
// Deferred (static) functions.
static void a(void) asm("foo");
static void b(void) asm("foo");
static void a(void) {}          // expected-note {{previous definition is here}}
static void b(void) {}          // linux-error {{definition with same mangled name 'foo' as another definition}}
                                // darwin-error@-1 {{definition with same mangled name '<U+0001>foo' as another definition}}
#endif

#ifdef VAR
// Deferred (static) variables.
static int x asm("v") = 1;      // expected-note {{previous definition is here}}
static int y asm("v") = 2;      // linux-error {{definition with same mangled name 'v' as another definition}}
                                // darwin-error@-1 {{definition with same mangled name '<U+0001>v' as another definition}}
#endif

#ifdef GNU_INLINE
// expected-no-diagnostics
// Deferred (inline) functions
int c(void) asm("bar");
int d(void) asm("bar");
extern inline __attribute__((gnu_inline)) int c(void) { return 1; }
extern inline __attribute__((gnu_inline)) int d(void) { return 1; }
#endif
