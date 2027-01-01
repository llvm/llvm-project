// RUN: %clang_cc1 -triple=i686-pc-linux-gnu -fexceptions -emit-llvm %s -o - \
// RUN:   | FileCheck %s --implicit-check-not=@stpcpy --implicit-check-not=@abort

/// As with GCC, an asm label on a library function also applies to the calls
/// the compiler emitted itself before the label was declared.

void test_builtin_stpcpy(char *x, char *y) { __builtin_stpcpy(x, y); }
// CHECK-LABEL: @test_builtin_stpcpy(
// CHECK:         call ptr @__GI_stpcpy(

void release(int *);
void use(int *);
void test_cleanup_terminate(void) {
  int v __attribute__((cleanup(release))) = 0;
  use(&v);
}
// CHECK-LABEL: @test_cleanup_terminate(
// CHECK:       terminate.lpad:
// CHECK:         call void @__GI_abort()

typedef char *stpcpy_t(char *__restrict, const char *__restrict);
extern stpcpy_t stpcpy asm("__GI_stpcpy");
void abort(void) asm("__GI_abort") __attribute__((noreturn));

/// Calls emitted after the labels are seen use them directly.
static char *deferred(char *x, char *y) { return __builtin_stpcpy(x, y); }
char *test_deferred(char *x, char *y) { return deferred(x, y); }
// CHECK-LABEL: @deferred(
// CHECK:         call ptr @__GI_stpcpy(

// CHECK: declare ptr @__GI_stpcpy(
// CHECK: declare void @__GI_abort()
