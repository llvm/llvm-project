// RUN: %clang_cc1 -O3 -emit-llvm -o - %s | FileCheck %s
// RUN: %clang_cc1 -O3 -emit-llvm -o - %s | llc

// CHECK-LABEL: @bar(
// CHECK: call void @foo()
// CHECK: declare extern_weak {{.*}}void @foo()

#if !defined(__linux__) && !defined(__FreeBSD__) && \
    !defined(__OpenBSD__) && !defined(__CYGWIN__) && !defined(__DragonFly__)
void foo(void) __attribute__((weak_import));
#else
void foo(void) __attribute__((weak));
#endif

void bar(void) { foo(); }

