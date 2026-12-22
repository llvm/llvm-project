// RUN: fir-opt --help | FileCheck %s
// CHECK-DAG: --convert-complex-to-standard
// CHECK-DAG: --convert-math-to-funcs
// CHECK-DAG: --convert-math-to-llvm
// CHECK-DAG: --convert-scf-to-cf
// CHECK-DAG: --lower-affine
// CHECK-DAG: --reconcile-unrealized-casts
