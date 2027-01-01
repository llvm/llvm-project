// RUN: %clang_cc1 -emit-llvm < %s | FileCheck %s
// RUN: %clang_cc1 -emit-llvm -ftrapv < %s | FileCheck %s

// CHECK-LABEL: @a(
// CHECK-NOT: shufflevector
// CHECK: [[X:%.*]] = load <4 x i32>, ptr %x.addr
// CHECK-NEXT: [[Y:%.*]] = load <4 x i32>, ptr %y.addr
// CHECK-NEXT: shufflevector <4 x i32> [[X]], <4 x i32> [[Y]], <4 x i32> <i32 3, i32 2, i32 5, i32 7>
// CHECK-NOT: shufflevector

typedef int v4si __attribute__ ((vector_size (16)));

v4si a(v4si x, v4si y) {return __builtin_shufflevector(x, y, 3, 2, 5, (2*3)+1);}

