// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -emit-llvm -o - %s | FileCheck %s
// RUN: %clang_cc1 -triple x86_64-unknown-linux-gnu -fsanitize=nonnull-attribute -emit-llvm -o - %s | FileCheck %s

// Builtins.td marks the buffer of snprintf and vsnprintf as
// NonNullIfNonZero<NonOptimizing, ...>, which is only for diagnostics. The
// buffer must not become nonnull in the IR or be checked by
// -fsanitize=nonnull-attribute.

typedef __SIZE_TYPE__ size_t;
int snprintf(char *restrict, size_t, const char *restrict, ...);
int vsnprintf(char *restrict, size_t, const char *restrict, __builtin_va_list);

// CHECK-LABEL: define{{.*}} i32 @test_snprintf(
// CHECK-NOT: __ubsan_handle
// CHECK: call i32 (ptr, i64, ptr, ...) @snprintf(ptr noundef %{{[0-9]+}}, i64 noundef %{{[0-9]+}}, ptr noundef @.str)
// CHECK-NOT: __ubsan_handle
// CHECK: ret i32
int test_snprintf(char *buf, size_t n) {
  return snprintf(buf, n, "x");
}

// CHECK: declare i32 @snprintf(ptr noundef, i64 noundef, ptr noundef, ...)

// CHECK-LABEL: define{{.*}} i32 @test_vsnprintf(
// CHECK-NOT: __ubsan_handle
// CHECK: call i32 @vsnprintf(ptr noundef %{{[0-9]+}}, i64 noundef %{{[0-9]+}}, ptr noundef @.str, ptr noundef %{{.*}})
// CHECK-NOT: __ubsan_handle
// CHECK: ret i32
int test_vsnprintf(char *buf, size_t n, __builtin_va_list ap) {
  return vsnprintf(buf, n, "x", ap);
}

// CHECK: declare i32 @vsnprintf(ptr noundef, i64 noundef, ptr noundef, ptr noundef)
