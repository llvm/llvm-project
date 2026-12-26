// RUN: %clang_cc1 -triple i386-pc-linux-gnu -emit-llvm -o - %s | FileCheck %s

// CHECK-DAG: @g0_ext = extern_weak global i32
extern int g0_ext __attribute__((weak));
// CHECK-DAG: declare extern_weak i32 @g1_ext()
extern int __attribute__((weak)) g1_ext (void);

// CHECK-DAG: @g0_common = weak global i32
int g0_common __attribute__((weak));

// CHECK-DAG: @g0_def = weak global i32
int g0_def __attribute__((weak)) = 52;
// CHECK-DAG: define weak i32 @g1_def()
int __attribute__((weak)) g1_def (void) { return 0; }

// Force _ext references
void f0(void) {
  int a = g0_ext;
  int b = g1_ext();
}

