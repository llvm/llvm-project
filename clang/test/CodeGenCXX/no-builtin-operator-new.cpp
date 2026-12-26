// Test that passing -fno-builtin prevents a dead operator new call from
// getting optimised out.
// RUN: %clang_cc1 -O1              -emit-llvm -o - %s | FileCheck --check-prefixes=CHECK,BUILTIN    %s
// RUN: %clang_cc1 -O1 -fno-builtin -emit-llvm -o - %s | FileCheck --check-prefixes=CHECK,NO-BUILTIN %s

// CHECK-LABEL: @_Z3foov
void foo() {
  // BUILTIN-NOT: call {{.*}} @_Znwm
  // NO-BUILTIN: call {{.*}} @_Znwm
  int *p = new int;
}
