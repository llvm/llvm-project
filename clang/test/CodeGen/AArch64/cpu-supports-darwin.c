// RUN: %clang_cc1 -triple arm64-apple-macosx -emit-llvm -o - %s | FileCheck %s
// RUN: %clang_cc1 -triple aarch64-none-linux-gnu -emit-llvm -o - %s | FileCheck %s --check-prefix=LINUX

// CHECK-LABEL: define{{.*}} i32 @supports(
// CHECK:         call void @__init_cpu_features_resolver()
// CHECK-NEXT:    [[FEATS:%.*]] = load i64, ptr @__aarch64_cpu_features, align 8
// CHECK-NEXT:    [[AND:%.*]] = and i64 [[FEATS]], {{[0-9]+}}
// LINUX-LABEL: define{{.*}} i32 @supports(
// LINUX-NOT:     call void @__init_cpu_features_resolver()
// LINUX:         load i64, ptr @__aarch64_cpu_features, align 8
int supports(void) {
  return __builtin_cpu_supports("aes");
}

#ifdef __APPLE__
// CHECK-LABEL: define{{.*}} void @init(
// CHECK:         call void @__init_cpu_features_resolver()
// CHECK-NEXT:    ret void
void init(void) {
  __builtin_cpu_init();
}
#endif
