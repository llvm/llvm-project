// RUN: llvm-mc -triple thumbv8.1m.main-none-eabi -mcpu=cortex-m42 %s | FileCheck %s

// CHECK: vsub.f32 q0, q0, q1
vsub.f32 q0, q0, q1
// CHECK: pacg r0, r1, r2
pacg r0, r1, r2

// CHECK: .cpu cortex-m42
.cpu cortex-m42
// CHECK: vsub.f32 q0, q0, q1
vsub.f32 q0, q0, q1
// CHECK: pacg r0, r1, r2
pacg r0, r1, r2
