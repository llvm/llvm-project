// RUN: %clang_cc1 -triple powerpc64le-linux-gnu -mabi=ieeelongdouble \
// RUN:   -emit-llvm -o - %s | FileCheck %s --check-prefix=IEEE128
// RUN: %clang_cc1 -triple powerpc64-ibm-aix -mlong-double-64 -fmath-errno \
// RUN:   -emit-llvm -o - %s | FileCheck %s --check-prefix=AIX

/// An asm label declared after a library call that Clang emitted under a
/// target-specific name still applies, using the label of the library
/// function the builtin is for.

double ldexp(double, int) __asm__("__GI_ldexp");

int test_printf_chk(int x) { return __builtin___printf_chk(1, "%d\n", x); }
// IEEE128-LABEL: @test_printf_chk(
// IEEE128:         call signext i32 (i32, ptr, ...) @__GI___printf_chk(

long double test_ldexpl(long double x, int e) { return __builtin_ldexpl(x, e); }
// AIX-LABEL: @test_ldexpl(
// AIX:         call double @__GI_ldexpl(

int __printf_chk(int, const char *, ...) __asm__("__GI___printf_chk");
long double ldexpl(long double, int) __asm__("__GI_ldexpl");

// IEEE128-NOT: @__printf_chkieee128
// AIX-NOT:     @ldexp(
