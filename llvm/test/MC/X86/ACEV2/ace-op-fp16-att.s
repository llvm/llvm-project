// RUN: llvm-mc -triple x86_64-unknown-unknown -mattr=+aceopfp16 -show-encoding %s | FileCheck %s

// CHECK: top2phps %zmm28, %zmm29, %tmm6
// CHECK: encoding: [0x62,0x92,0x1f,0x40,0x5c,0xf5]
          top2phps %zmm28, %zmm29, %tmm6

// CHECK: top2phps %zmm17, %zmm2, %tmm3
// CHECK: encoding: [0x62,0xf2,0x77,0x40,0x5c,0xda]
          top2phps %zmm17, %zmm2, %tmm3
