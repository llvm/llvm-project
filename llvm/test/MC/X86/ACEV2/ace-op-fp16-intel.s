// RUN: llvm-mc -triple x86_64 -x86-asm-syntax=intel -output-asm-variant=1 -mattr=+aceopfp16 --show-encoding %s | FileCheck %s

// CHECK: top2phps tmm6, zmm29, zmm28
// CHECK: encoding: [0x62,0x92,0x1f,0x40,0x5c,0xf5]
          top2phps tmm6, zmm29, zmm28

// CHECK: top2phps tmm3, zmm2, zmm17
// CHECK: encoding: [0x62,0xf2,0x77,0x40,0x5c,0xda]
          top2phps tmm3, zmm2, zmm17
