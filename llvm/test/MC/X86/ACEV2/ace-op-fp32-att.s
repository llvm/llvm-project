// RUN: llvm-mc -triple x86_64-unknown-unknown -mattr=+aceopfp32 -show-encoding %s | FileCheck %s

// CHECK: top1ps %zmm28, %zmm29, %tmm6
// CHECK: encoding: [0x62,0x92,0x1c,0x40,0x48,0xf5]
          top1ps %zmm28, %zmm29, %tmm6

// CHECK: top1ps %zmm17, %zmm2, %tmm3
// CHECK: encoding: [0x62,0xf2,0x74,0x40,0x48,0xda]
          top1ps %zmm17, %zmm2, %tmm3

// CHECK: top1ps {rn-sae}, %zmm28, %zmm29, %tmm6
// CHECK: encoding: [0x62,0x92,0x1c,0x10,0x48,0xf5]
          top1ps {rn-sae}, %zmm28, %zmm29, %tmm6

// CHECK: top1ps {rd-sae}, %zmm3, %zmm14, %tmm0
// CHECK: encoding: [0x62,0xd2,0x64,0x38,0x48,0xc6]
          top1ps {rd-sae}, %zmm3, %zmm14, %tmm0

// CHECK: top1ps {ru-sae}, %zmm11, %zmm20, %tmm7
// CHECK: encoding: [0x62,0xb2,0x24,0x58,0x48,0xfc]
          top1ps {ru-sae}, %zmm11, %zmm20, %tmm7

// CHECK: top1ps {rz-sae}, %zmm30, %zmm8, %tmm2
// CHECK: encoding: [0x62,0xd2,0x0c,0x70,0x48,0xd0]
          top1ps {rz-sae}, %zmm30, %zmm8, %tmm2
