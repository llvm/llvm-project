// RUN: llvm-mc -triple x86_64 -x86-asm-syntax=intel -output-asm-variant=1 -mattr=+aceopfp32 --show-encoding %s | FileCheck %s

// CHECK: top1ps tmm6, zmm29, zmm28
// CHECK: encoding: [0x62,0x92,0x1c,0x40,0x48,0xf5]
          top1ps tmm6, zmm29, zmm28

// CHECK: top1ps tmm3, zmm2, zmm17
// CHECK: encoding: [0x62,0xf2,0x74,0x40,0x48,0xda]
          top1ps tmm3, zmm2, zmm17

// CHECK: top1ps tmm6, zmm29, zmm28, {rn-sae}
// CHECK: encoding: [0x62,0x92,0x1c,0x10,0x48,0xf5]
          top1ps tmm6, zmm29, zmm28, {rn-sae}

// CHECK: top1ps tmm0, zmm14, zmm3, {rd-sae}
// CHECK: encoding: [0x62,0xd2,0x64,0x38,0x48,0xc6]
          top1ps tmm0, zmm14, zmm3, {rd-sae}

// CHECK: top1ps tmm7, zmm20, zmm11, {ru-sae}
// CHECK: encoding: [0x62,0xb2,0x24,0x58,0x48,0xfc]
          top1ps tmm7, zmm20, zmm11, {ru-sae}

// CHECK: top1ps tmm2, zmm8, zmm30, {rz-sae}
// CHECK: encoding: [0x62,0xd2,0x0c,0x70,0x48,0xd0]
          top1ps tmm2, zmm8, zmm30, {rz-sae}
