// Check that the "float-abi" module flag is emitted for the CSKY hard float
// ABI, which differs from the soft float default.

// RUN: %clang_cc1 -triple csky -emit-llvm -o - %s \
// RUN:   | FileCheck %s --check-prefix=NONE
// RUN: %clang_cc1 -triple csky -mfloat-abi soft -emit-llvm -o - %s \
// RUN:   | FileCheck %s --check-prefix=NONE
// RUN: %clang_cc1 -triple csky -target-feature +fpuv2_sf -target-feature +fpuv2_df \
// RUN:   -target-feature +hard-float -mfloat-abi hard -emit-llvm -o - %s \
// RUN:   | FileCheck %s --check-prefix=HARD

double f(double a, double b) { return a * b + 1.0; }

// NONE-NOT: !"float-abi"
// HARD: !{i32 1, !"float-abi", !"hard"}
