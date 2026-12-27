// RUN: %clang_cc1 -triple powerpc-ibm-aix -fsyntax-only -verify %s

// AIX does not provide the ABI information needed to lower swiftcall, so
// 32-bit AIX must not inherit support for it from the generic 32-bit target.

#if __has_extension(swiftcc)
#error swiftcc should not be available on 32-bit AIX
#endif

#if __has_extension(swiftasynccc)
#error swiftasynccc should not be available on 32-bit AIX
#endif

struct S { int a, b, c; };

// expected-warning@+1 {{'swiftcall' calling convention is not supported for this target}}
struct S __attribute__((swiftcall)) f(struct S s) { return s; }

// expected-error@+1 {{'swiftasynccall' calling convention is not supported for this target}}
void __attribute__((swiftasynccall)) g(void) {}

void __attribute__((cdecl)) h(void) {}
