// RUN: llvm-mc -triple i386 -mattr=+avx10.3 --show-encoding %s | FileCheck %s

// CHECK: vcvt2bf162bf4s %xmm4, %xmm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0xd7,0x08,0x76,0xf4]
          vcvt2bf162bf4s %xmm4, %xmm5, %xmm6

// CHECK: vcvt2bf162bf4s %ymm4, %ymm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0xd7,0x28,0x76,0xf4]
          vcvt2bf162bf4s %ymm4, %ymm5, %xmm6

// CHECK: vcvt2bf162bf4s %zmm4, %zmm5, %ymm6
// CHECK: encoding: [0x62,0xf5,0xd7,0x48,0x76,0xf4]
          vcvt2bf162bf4s %zmm4, %zmm5, %ymm6

// CHECK: vcvt2bf162bf4s  268435456(%esp,%esi,8), %xmm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0xd7,0x08,0x76,0xb4,0xf4,0x00,0x00,0x00,0x10]
          vcvt2bf162bf4s  268435456(%esp,%esi,8), %xmm5, %xmm6

// CHECK: vcvt2bf162bf4s  (%ecx){1to8}, %xmm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0xd7,0x18,0x76,0x31]
          vcvt2bf162bf4s  (%ecx){1to8}, %xmm5, %xmm6

// CHECK: vcvt2bf162bf4s  2032(%ecx), %xmm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0xd7,0x08,0x76,0x71,0x7f]
          vcvt2bf162bf4s  2032(%ecx), %xmm5, %xmm6

// CHECK: vcvt2bf162bf4s  -256(%edx){1to8}, %xmm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0xd7,0x18,0x76,0x72,0x80]
          vcvt2bf162bf4s  -256(%edx){1to8}, %xmm5, %xmm6

// CHECK: vcvt2bf162bf4s  268435456(%esp,%esi,8), %ymm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0xd7,0x28,0x76,0xb4,0xf4,0x00,0x00,0x00,0x10]
          vcvt2bf162bf4s  268435456(%esp,%esi,8), %ymm5, %xmm6

// CHECK: vcvt2bf162bf4s  (%ecx){1to16}, %ymm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0xd7,0x38,0x76,0x31]
          vcvt2bf162bf4s  (%ecx){1to16}, %ymm5, %xmm6

// CHECK: vcvt2bf162bf4s  4064(%ecx), %ymm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0xd7,0x28,0x76,0x71,0x7f]
          vcvt2bf162bf4s  4064(%ecx), %ymm5, %xmm6

// CHECK: vcvt2bf162bf4s  -256(%edx){1to16}, %ymm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0xd7,0x38,0x76,0x72,0x80]
          vcvt2bf162bf4s  -256(%edx){1to16}, %ymm5, %xmm6

// CHECK: vcvt2bf162bf4s  268435456(%esp,%esi,8), %zmm5, %ymm6
// CHECK: encoding: [0x62,0xf5,0xd7,0x48,0x76,0xb4,0xf4,0x00,0x00,0x00,0x10]
          vcvt2bf162bf4s  268435456(%esp,%esi,8), %zmm5, %ymm6

// CHECK: vcvt2bf162bf4s  (%ecx){1to32}, %zmm5, %ymm6
// CHECK: encoding: [0x62,0xf5,0xd7,0x58,0x76,0x31]
          vcvt2bf162bf4s  (%ecx){1to32}, %zmm5, %ymm6

// CHECK: vcvt2bf162bf4s  8128(%ecx), %zmm5, %ymm6
// CHECK: encoding: [0x62,0xf5,0xd7,0x48,0x76,0x71,0x7f]
          vcvt2bf162bf4s  8128(%ecx), %zmm5, %ymm6

// CHECK: vcvt2bf162bf4s  -256(%edx){1to32}, %zmm5, %ymm6
// CHECK: encoding: [0x62,0xf5,0xd7,0x58,0x76,0x72,0x80]
          vcvt2bf162bf4s  -256(%edx){1to32}, %zmm5, %ymm6

// CHECK: vcvt2bf162sns %xmm4, %xmm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0xd7,0x08,0x77,0xf4]
          vcvt2bf162sns %xmm4, %xmm5, %xmm6

// CHECK: vcvt2bf162sns %ymm4, %ymm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0xd7,0x28,0x77,0xf4]
          vcvt2bf162sns %ymm4, %ymm5, %xmm6

// CHECK: vcvt2bf162sns %zmm4, %zmm5, %ymm6
// CHECK: encoding: [0x62,0xf5,0xd7,0x48,0x77,0xf4]
          vcvt2bf162sns %zmm4, %zmm5, %ymm6

// CHECK: vcvt2bf162sns  268435456(%esp,%esi,8), %xmm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0xd7,0x08,0x77,0xb4,0xf4,0x00,0x00,0x00,0x10]
          vcvt2bf162sns  268435456(%esp,%esi,8), %xmm5, %xmm6

// CHECK: vcvt2bf162sns  (%ecx){1to8}, %xmm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0xd7,0x18,0x77,0x31]
          vcvt2bf162sns  (%ecx){1to8}, %xmm5, %xmm6

// CHECK: vcvt2bf162sns  2032(%ecx), %xmm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0xd7,0x08,0x77,0x71,0x7f]
          vcvt2bf162sns  2032(%ecx), %xmm5, %xmm6

// CHECK: vcvt2bf162sns  -256(%edx){1to8}, %xmm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0xd7,0x18,0x77,0x72,0x80]
          vcvt2bf162sns  -256(%edx){1to8}, %xmm5, %xmm6

// CHECK: vcvt2bf162sns  268435456(%esp,%esi,8), %ymm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0xd7,0x28,0x77,0xb4,0xf4,0x00,0x00,0x00,0x10]
          vcvt2bf162sns  268435456(%esp,%esi,8), %ymm5, %xmm6

// CHECK: vcvt2bf162sns  (%ecx){1to16}, %ymm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0xd7,0x38,0x77,0x31]
          vcvt2bf162sns  (%ecx){1to16}, %ymm5, %xmm6

// CHECK: vcvt2bf162sns  4064(%ecx), %ymm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0xd7,0x28,0x77,0x71,0x7f]
          vcvt2bf162sns  4064(%ecx), %ymm5, %xmm6

// CHECK: vcvt2bf162sns  -256(%edx){1to16}, %ymm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0xd7,0x38,0x77,0x72,0x80]
          vcvt2bf162sns  -256(%edx){1to16}, %ymm5, %xmm6

// CHECK: vcvt2bf162sns  268435456(%esp,%esi,8), %zmm5, %ymm6
// CHECK: encoding: [0x62,0xf5,0xd7,0x48,0x77,0xb4,0xf4,0x00,0x00,0x00,0x10]
          vcvt2bf162sns  268435456(%esp,%esi,8), %zmm5, %ymm6

// CHECK: vcvt2bf162sns  (%ecx){1to32}, %zmm5, %ymm6
// CHECK: encoding: [0x62,0xf5,0xd7,0x58,0x77,0x31]
          vcvt2bf162sns  (%ecx){1to32}, %zmm5, %ymm6

// CHECK: vcvt2bf162sns  8128(%ecx), %zmm5, %ymm6
// CHECK: encoding: [0x62,0xf5,0xd7,0x48,0x77,0x71,0x7f]
          vcvt2bf162sns  8128(%ecx), %zmm5, %ymm6

// CHECK: vcvt2bf162sns  -256(%edx){1to32}, %zmm5, %ymm6
// CHECK: encoding: [0x62,0xf5,0xd7,0x58,0x77,0x72,0x80]
          vcvt2bf162sns  -256(%edx){1to32}, %zmm5, %ymm6

// CHECK: vcvt2bf162uns %xmm4, %xmm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0xd7,0x08,0x75,0xf4]
          vcvt2bf162uns %xmm4, %xmm5, %xmm6

// CHECK: vcvt2bf162uns %ymm4, %ymm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0xd7,0x28,0x75,0xf4]
          vcvt2bf162uns %ymm4, %ymm5, %xmm6

// CHECK: vcvt2bf162uns %zmm4, %zmm5, %ymm6
// CHECK: encoding: [0x62,0xf5,0xd7,0x48,0x75,0xf4]
          vcvt2bf162uns %zmm4, %zmm5, %ymm6

// CHECK: vcvt2bf162uns  268435456(%esp,%esi,8), %xmm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0xd7,0x08,0x75,0xb4,0xf4,0x00,0x00,0x00,0x10]
          vcvt2bf162uns  268435456(%esp,%esi,8), %xmm5, %xmm6

// CHECK: vcvt2bf162uns  (%ecx){1to8}, %xmm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0xd7,0x18,0x75,0x31]
          vcvt2bf162uns  (%ecx){1to8}, %xmm5, %xmm6

// CHECK: vcvt2bf162uns  2032(%ecx), %xmm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0xd7,0x08,0x75,0x71,0x7f]
          vcvt2bf162uns  2032(%ecx), %xmm5, %xmm6

// CHECK: vcvt2bf162uns  -256(%edx){1to8}, %xmm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0xd7,0x18,0x75,0x72,0x80]
          vcvt2bf162uns  -256(%edx){1to8}, %xmm5, %xmm6

// CHECK: vcvt2bf162uns  268435456(%esp,%esi,8), %ymm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0xd7,0x28,0x75,0xb4,0xf4,0x00,0x00,0x00,0x10]
          vcvt2bf162uns  268435456(%esp,%esi,8), %ymm5, %xmm6

// CHECK: vcvt2bf162uns  (%ecx){1to16}, %ymm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0xd7,0x38,0x75,0x31]
          vcvt2bf162uns  (%ecx){1to16}, %ymm5, %xmm6

// CHECK: vcvt2bf162uns  4064(%ecx), %ymm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0xd7,0x28,0x75,0x71,0x7f]
          vcvt2bf162uns  4064(%ecx), %ymm5, %xmm6

// CHECK: vcvt2bf162uns  -256(%edx){1to16}, %ymm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0xd7,0x38,0x75,0x72,0x80]
          vcvt2bf162uns  -256(%edx){1to16}, %ymm5, %xmm6

// CHECK: vcvt2bf162uns  268435456(%esp,%esi,8), %zmm5, %ymm6
// CHECK: encoding: [0x62,0xf5,0xd7,0x48,0x75,0xb4,0xf4,0x00,0x00,0x00,0x10]
          vcvt2bf162uns  268435456(%esp,%esi,8), %zmm5, %ymm6

// CHECK: vcvt2bf162uns  (%ecx){1to32}, %zmm5, %ymm6
// CHECK: encoding: [0x62,0xf5,0xd7,0x58,0x75,0x31]
          vcvt2bf162uns  (%ecx){1to32}, %zmm5, %ymm6

// CHECK: vcvt2bf162uns  8128(%ecx), %zmm5, %ymm6
// CHECK: encoding: [0x62,0xf5,0xd7,0x48,0x75,0x71,0x7f]
          vcvt2bf162uns  8128(%ecx), %zmm5, %ymm6

// CHECK: vcvt2bf162uns  -256(%edx){1to32}, %zmm5, %ymm6
// CHECK: encoding: [0x62,0xf5,0xd7,0x58,0x75,0x72,0x80]
          vcvt2bf162uns  -256(%edx){1to32}, %zmm5, %ymm6

// CHECK: vcvt2ph2bf4s %xmm4, %xmm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0x57,0x08,0x76,0xf4]
          vcvt2ph2bf4s %xmm4, %xmm5, %xmm6

// CHECK: vcvt2ph2bf4s %ymm4, %ymm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0x57,0x28,0x76,0xf4]
          vcvt2ph2bf4s %ymm4, %ymm5, %xmm6

// CHECK: vcvt2ph2bf4s %zmm4, %zmm5, %ymm6
// CHECK: encoding: [0x62,0xf5,0x57,0x48,0x76,0xf4]
          vcvt2ph2bf4s %zmm4, %zmm5, %ymm6

// CHECK: vcvt2ph2bf4s  268435456(%esp,%esi,8), %xmm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0x57,0x08,0x76,0xb4,0xf4,0x00,0x00,0x00,0x10]
          vcvt2ph2bf4s  268435456(%esp,%esi,8), %xmm5, %xmm6

// CHECK: vcvt2ph2bf4s  (%ecx){1to8}, %xmm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0x57,0x18,0x76,0x31]
          vcvt2ph2bf4s  (%ecx){1to8}, %xmm5, %xmm6

// CHECK: vcvt2ph2bf4s  2032(%ecx), %xmm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0x57,0x08,0x76,0x71,0x7f]
          vcvt2ph2bf4s  2032(%ecx), %xmm5, %xmm6

// CHECK: vcvt2ph2bf4s  -256(%edx){1to8}, %xmm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0x57,0x18,0x76,0x72,0x80]
          vcvt2ph2bf4s  -256(%edx){1to8}, %xmm5, %xmm6

// CHECK: vcvt2ph2bf4s  268435456(%esp,%esi,8), %ymm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0x57,0x28,0x76,0xb4,0xf4,0x00,0x00,0x00,0x10]
          vcvt2ph2bf4s  268435456(%esp,%esi,8), %ymm5, %xmm6

// CHECK: vcvt2ph2bf4s  (%ecx){1to16}, %ymm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0x57,0x38,0x76,0x31]
          vcvt2ph2bf4s  (%ecx){1to16}, %ymm5, %xmm6

// CHECK: vcvt2ph2bf4s  4064(%ecx), %ymm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0x57,0x28,0x76,0x71,0x7f]
          vcvt2ph2bf4s  4064(%ecx), %ymm5, %xmm6

// CHECK: vcvt2ph2bf4s  -256(%edx){1to16}, %ymm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0x57,0x38,0x76,0x72,0x80]
          vcvt2ph2bf4s  -256(%edx){1to16}, %ymm5, %xmm6

// CHECK: vcvt2ph2bf4s  268435456(%esp,%esi,8), %zmm5, %ymm6
// CHECK: encoding: [0x62,0xf5,0x57,0x48,0x76,0xb4,0xf4,0x00,0x00,0x00,0x10]
          vcvt2ph2bf4s  268435456(%esp,%esi,8), %zmm5, %ymm6

// CHECK: vcvt2ph2bf4s  (%ecx){1to32}, %zmm5, %ymm6
// CHECK: encoding: [0x62,0xf5,0x57,0x58,0x76,0x31]
          vcvt2ph2bf4s  (%ecx){1to32}, %zmm5, %ymm6

// CHECK: vcvt2ph2bf4s  8128(%ecx), %zmm5, %ymm6
// CHECK: encoding: [0x62,0xf5,0x57,0x48,0x76,0x71,0x7f]
          vcvt2ph2bf4s  8128(%ecx), %zmm5, %ymm6

// CHECK: vcvt2ph2bf4s  -256(%edx){1to32}, %zmm5, %ymm6
// CHECK: encoding: [0x62,0xf5,0x57,0x58,0x76,0x72,0x80]
          vcvt2ph2bf4s  -256(%edx){1to32}, %zmm5, %ymm6

// CHECK: vcvt2ph2sns %xmm4, %xmm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0x57,0x08,0x77,0xf4]
          vcvt2ph2sns %xmm4, %xmm5, %xmm6

// CHECK: vcvt2ph2sns %ymm4, %ymm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0x57,0x28,0x77,0xf4]
          vcvt2ph2sns %ymm4, %ymm5, %xmm6

// CHECK: vcvt2ph2sns %zmm4, %zmm5, %ymm6
// CHECK: encoding: [0x62,0xf5,0x57,0x48,0x77,0xf4]
          vcvt2ph2sns %zmm4, %zmm5, %ymm6

// CHECK: vcvt2ph2sns  268435456(%esp,%esi,8), %xmm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0x57,0x08,0x77,0xb4,0xf4,0x00,0x00,0x00,0x10]
          vcvt2ph2sns  268435456(%esp,%esi,8), %xmm5, %xmm6

// CHECK: vcvt2ph2sns  (%ecx){1to8}, %xmm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0x57,0x18,0x77,0x31]
          vcvt2ph2sns  (%ecx){1to8}, %xmm5, %xmm6

// CHECK: vcvt2ph2sns  2032(%ecx), %xmm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0x57,0x08,0x77,0x71,0x7f]
          vcvt2ph2sns  2032(%ecx), %xmm5, %xmm6

// CHECK: vcvt2ph2sns  -256(%edx){1to8}, %xmm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0x57,0x18,0x77,0x72,0x80]
          vcvt2ph2sns  -256(%edx){1to8}, %xmm5, %xmm6

// CHECK: vcvt2ph2sns  268435456(%esp,%esi,8), %ymm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0x57,0x28,0x77,0xb4,0xf4,0x00,0x00,0x00,0x10]
          vcvt2ph2sns  268435456(%esp,%esi,8), %ymm5, %xmm6

// CHECK: vcvt2ph2sns  (%ecx){1to16}, %ymm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0x57,0x38,0x77,0x31]
          vcvt2ph2sns  (%ecx){1to16}, %ymm5, %xmm6

// CHECK: vcvt2ph2sns  4064(%ecx), %ymm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0x57,0x28,0x77,0x71,0x7f]
          vcvt2ph2sns  4064(%ecx), %ymm5, %xmm6

// CHECK: vcvt2ph2sns  -256(%edx){1to16}, %ymm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0x57,0x38,0x77,0x72,0x80]
          vcvt2ph2sns  -256(%edx){1to16}, %ymm5, %xmm6

// CHECK: vcvt2ph2sns  268435456(%esp,%esi,8), %zmm5, %ymm6
// CHECK: encoding: [0x62,0xf5,0x57,0x48,0x77,0xb4,0xf4,0x00,0x00,0x00,0x10]
          vcvt2ph2sns  268435456(%esp,%esi,8), %zmm5, %ymm6

// CHECK: vcvt2ph2sns  (%ecx){1to32}, %zmm5, %ymm6
// CHECK: encoding: [0x62,0xf5,0x57,0x58,0x77,0x31]
          vcvt2ph2sns  (%ecx){1to32}, %zmm5, %ymm6

// CHECK: vcvt2ph2sns  8128(%ecx), %zmm5, %ymm6
// CHECK: encoding: [0x62,0xf5,0x57,0x48,0x77,0x71,0x7f]
          vcvt2ph2sns  8128(%ecx), %zmm5, %ymm6

// CHECK: vcvt2ph2sns  -256(%edx){1to32}, %zmm5, %ymm6
// CHECK: encoding: [0x62,0xf5,0x57,0x58,0x77,0x72,0x80]
          vcvt2ph2sns  -256(%edx){1to32}, %zmm5, %ymm6

// CHECK: vcvt2ph2uns %xmm4, %xmm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0x57,0x08,0x75,0xf4]
          vcvt2ph2uns %xmm4, %xmm5, %xmm6

// CHECK: vcvt2ph2uns %ymm4, %ymm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0x57,0x28,0x75,0xf4]
          vcvt2ph2uns %ymm4, %ymm5, %xmm6

// CHECK: vcvt2ph2uns %zmm4, %zmm5, %ymm6
// CHECK: encoding: [0x62,0xf5,0x57,0x48,0x75,0xf4]
          vcvt2ph2uns %zmm4, %zmm5, %ymm6

// CHECK: vcvt2ph2uns  268435456(%esp,%esi,8), %xmm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0x57,0x08,0x75,0xb4,0xf4,0x00,0x00,0x00,0x10]
          vcvt2ph2uns  268435456(%esp,%esi,8), %xmm5, %xmm6

// CHECK: vcvt2ph2uns  (%ecx){1to8}, %xmm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0x57,0x18,0x75,0x31]
          vcvt2ph2uns  (%ecx){1to8}, %xmm5, %xmm6

// CHECK: vcvt2ph2uns  2032(%ecx), %xmm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0x57,0x08,0x75,0x71,0x7f]
          vcvt2ph2uns  2032(%ecx), %xmm5, %xmm6

// CHECK: vcvt2ph2uns  -256(%edx){1to8}, %xmm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0x57,0x18,0x75,0x72,0x80]
          vcvt2ph2uns  -256(%edx){1to8}, %xmm5, %xmm6

// CHECK: vcvt2ph2uns  268435456(%esp,%esi,8), %ymm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0x57,0x28,0x75,0xb4,0xf4,0x00,0x00,0x00,0x10]
          vcvt2ph2uns  268435456(%esp,%esi,8), %ymm5, %xmm6

// CHECK: vcvt2ph2uns  (%ecx){1to16}, %ymm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0x57,0x38,0x75,0x31]
          vcvt2ph2uns  (%ecx){1to16}, %ymm5, %xmm6

// CHECK: vcvt2ph2uns  4064(%ecx), %ymm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0x57,0x28,0x75,0x71,0x7f]
          vcvt2ph2uns  4064(%ecx), %ymm5, %xmm6

// CHECK: vcvt2ph2uns  -256(%edx){1to16}, %ymm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0x57,0x38,0x75,0x72,0x80]
          vcvt2ph2uns  -256(%edx){1to16}, %ymm5, %xmm6

// CHECK: vcvt2ph2uns  268435456(%esp,%esi,8), %zmm5, %ymm6
// CHECK: encoding: [0x62,0xf5,0x57,0x48,0x75,0xb4,0xf4,0x00,0x00,0x00,0x10]
          vcvt2ph2uns  268435456(%esp,%esi,8), %zmm5, %ymm6

// CHECK: vcvt2ph2uns  (%ecx){1to32}, %zmm5, %ymm6
// CHECK: encoding: [0x62,0xf5,0x57,0x58,0x75,0x31]
          vcvt2ph2uns  (%ecx){1to32}, %zmm5, %ymm6

// CHECK: vcvt2ph2uns  8128(%ecx), %zmm5, %ymm6
// CHECK: encoding: [0x62,0xf5,0x57,0x48,0x75,0x71,0x7f]
          vcvt2ph2uns  8128(%ecx), %zmm5, %ymm6

// CHECK: vcvt2ph2uns  -256(%edx){1to32}, %zmm5, %ymm6
// CHECK: encoding: [0x62,0xf5,0x57,0x58,0x75,0x72,0x80]
          vcvt2ph2uns  -256(%edx){1to32}, %zmm5, %ymm6

// CHECK: vcvtbf162bf4s %xmm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0xfe,0x08,0x76,0xf5]
          vcvtbf162bf4s %xmm5, %xmm6

// CHECK: vcvtbf162bf4s %ymm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0xfe,0x28,0x76,0xf5]
          vcvtbf162bf4s %ymm5, %xmm6

// CHECK: vcvtbf162bf4s %zmm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0xfe,0x48,0x76,0xf5]
          vcvtbf162bf4s %zmm5, %xmm6

// CHECK: vcvtbf162bf4sx  268435456(%esp,%esi,8), %xmm6
// CHECK: encoding: [0x62,0xf5,0xfe,0x08,0x76,0xb4,0xf4,0x00,0x00,0x00,0x10]
          vcvtbf162bf4sx  268435456(%esp,%esi,8), %xmm6

// CHECK: vcvtbf162bf4s  (%ecx){1to8}, %xmm6
// CHECK: encoding: [0x62,0xf5,0xfe,0x18,0x76,0x31]
          vcvtbf162bf4s  (%ecx){1to8}, %xmm6

// CHECK: vcvtbf162bf4sx  2032(%ecx), %xmm6
// CHECK: encoding: [0x62,0xf5,0xfe,0x08,0x76,0x71,0x7f]
          vcvtbf162bf4sx  2032(%ecx), %xmm6

// CHECK: vcvtbf162bf4s  -256(%edx){1to8}, %xmm6
// CHECK: encoding: [0x62,0xf5,0xfe,0x18,0x76,0x72,0x80]
          vcvtbf162bf4s  -256(%edx){1to8}, %xmm6

// CHECK: vcvtbf162bf4s  (%ecx){1to16}, %xmm6
// CHECK: encoding: [0x62,0xf5,0xfe,0x38,0x76,0x31]
          vcvtbf162bf4s  (%ecx){1to16}, %xmm6

// CHECK: vcvtbf162bf4sy  4064(%ecx), %xmm6
// CHECK: encoding: [0x62,0xf5,0xfe,0x28,0x76,0x71,0x7f]
          vcvtbf162bf4sy  4064(%ecx), %xmm6

// CHECK: vcvtbf162bf4s  -256(%edx){1to16}, %xmm6
// CHECK: encoding: [0x62,0xf5,0xfe,0x38,0x76,0x72,0x80]
          vcvtbf162bf4s  -256(%edx){1to16}, %xmm6

// CHECK: vcvtbf162bf4s  (%ecx){1to32}, %xmm6
// CHECK: encoding: [0x62,0xf5,0xfe,0x58,0x76,0x31]
          vcvtbf162bf4s  (%ecx){1to32}, %xmm6

// CHECK: vcvtbf162bf4sz  8128(%ecx), %xmm6
// CHECK: encoding: [0x62,0xf5,0xfe,0x48,0x76,0x71,0x7f]
          vcvtbf162bf4sz  8128(%ecx), %xmm6

// CHECK: vcvtbf162bf4s  -256(%edx){1to32}, %xmm6
// CHECK: encoding: [0x62,0xf5,0xfe,0x58,0x76,0x72,0x80]
          vcvtbf162bf4s  -256(%edx){1to32}, %xmm6

// CHECK: vcvtbf162sns %xmm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0xfe,0x08,0x77,0xf5]
          vcvtbf162sns %xmm5, %xmm6

// CHECK: vcvtbf162sns %ymm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0xfe,0x28,0x77,0xf5]
          vcvtbf162sns %ymm5, %xmm6

// CHECK: vcvtbf162sns %zmm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0xfe,0x48,0x77,0xf5]
          vcvtbf162sns %zmm5, %xmm6

// CHECK: vcvtbf162snsx  268435456(%esp,%esi,8), %xmm6
// CHECK: encoding: [0x62,0xf5,0xfe,0x08,0x77,0xb4,0xf4,0x00,0x00,0x00,0x10]
          vcvtbf162snsx  268435456(%esp,%esi,8), %xmm6

// CHECK: vcvtbf162sns  (%ecx){1to8}, %xmm6
// CHECK: encoding: [0x62,0xf5,0xfe,0x18,0x77,0x31]
          vcvtbf162sns  (%ecx){1to8}, %xmm6

// CHECK: vcvtbf162snsx  2032(%ecx), %xmm6
// CHECK: encoding: [0x62,0xf5,0xfe,0x08,0x77,0x71,0x7f]
          vcvtbf162snsx  2032(%ecx), %xmm6

// CHECK: vcvtbf162sns  -256(%edx){1to8}, %xmm6
// CHECK: encoding: [0x62,0xf5,0xfe,0x18,0x77,0x72,0x80]
          vcvtbf162sns  -256(%edx){1to8}, %xmm6

// CHECK: vcvtbf162sns  (%ecx){1to16}, %xmm6
// CHECK: encoding: [0x62,0xf5,0xfe,0x38,0x77,0x31]
          vcvtbf162sns  (%ecx){1to16}, %xmm6

// CHECK: vcvtbf162snsy  4064(%ecx), %xmm6
// CHECK: encoding: [0x62,0xf5,0xfe,0x28,0x77,0x71,0x7f]
          vcvtbf162snsy  4064(%ecx), %xmm6

// CHECK: vcvtbf162sns  -256(%edx){1to16}, %xmm6
// CHECK: encoding: [0x62,0xf5,0xfe,0x38,0x77,0x72,0x80]
          vcvtbf162sns  -256(%edx){1to16}, %xmm6

// CHECK: vcvtbf162sns  (%ecx){1to32}, %xmm6
// CHECK: encoding: [0x62,0xf5,0xfe,0x58,0x77,0x31]
          vcvtbf162sns  (%ecx){1to32}, %xmm6

// CHECK: vcvtbf162snsz  8128(%ecx), %xmm6
// CHECK: encoding: [0x62,0xf5,0xfe,0x48,0x77,0x71,0x7f]
          vcvtbf162snsz  8128(%ecx), %xmm6

// CHECK: vcvtbf162sns  -256(%edx){1to32}, %xmm6
// CHECK: encoding: [0x62,0xf5,0xfe,0x58,0x77,0x72,0x80]
          vcvtbf162sns  -256(%edx){1to32}, %xmm6

// CHECK: vcvtbf162uns %xmm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0xfe,0x08,0x75,0xf5]
          vcvtbf162uns %xmm5, %xmm6

// CHECK: vcvtbf162uns %ymm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0xfe,0x28,0x75,0xf5]
          vcvtbf162uns %ymm5, %xmm6

// CHECK: vcvtbf162uns %zmm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0xfe,0x48,0x75,0xf5]
          vcvtbf162uns %zmm5, %xmm6

// CHECK: vcvtbf162unsx  268435456(%esp,%esi,8), %xmm6
// CHECK: encoding: [0x62,0xf5,0xfe,0x08,0x75,0xb4,0xf4,0x00,0x00,0x00,0x10]
          vcvtbf162unsx  268435456(%esp,%esi,8), %xmm6

// CHECK: vcvtbf162uns  (%ecx){1to8}, %xmm6
// CHECK: encoding: [0x62,0xf5,0xfe,0x18,0x75,0x31]
          vcvtbf162uns  (%ecx){1to8}, %xmm6

// CHECK: vcvtbf162unsx  2032(%ecx), %xmm6
// CHECK: encoding: [0x62,0xf5,0xfe,0x08,0x75,0x71,0x7f]
          vcvtbf162unsx  2032(%ecx), %xmm6

// CHECK: vcvtbf162uns  -256(%edx){1to8}, %xmm6
// CHECK: encoding: [0x62,0xf5,0xfe,0x18,0x75,0x72,0x80]
          vcvtbf162uns  -256(%edx){1to8}, %xmm6

// CHECK: vcvtbf162uns  (%ecx){1to16}, %xmm6
// CHECK: encoding: [0x62,0xf5,0xfe,0x38,0x75,0x31]
          vcvtbf162uns  (%ecx){1to16}, %xmm6

// CHECK: vcvtbf162unsy  4064(%ecx), %xmm6
// CHECK: encoding: [0x62,0xf5,0xfe,0x28,0x75,0x71,0x7f]
          vcvtbf162unsy  4064(%ecx), %xmm6

// CHECK: vcvtbf162uns  -256(%edx){1to16}, %xmm6
// CHECK: encoding: [0x62,0xf5,0xfe,0x38,0x75,0x72,0x80]
          vcvtbf162uns  -256(%edx){1to16}, %xmm6

// CHECK: vcvtbf162uns  (%ecx){1to32}, %xmm6
// CHECK: encoding: [0x62,0xf5,0xfe,0x58,0x75,0x31]
          vcvtbf162uns  (%ecx){1to32}, %xmm6

// CHECK: vcvtbf162unsz  8128(%ecx), %xmm6
// CHECK: encoding: [0x62,0xf5,0xfe,0x48,0x75,0x71,0x7f]
          vcvtbf162unsz  8128(%ecx), %xmm6

// CHECK: vcvtbf162uns  -256(%edx){1to32}, %xmm6
// CHECK: encoding: [0x62,0xf5,0xfe,0x58,0x75,0x72,0x80]
          vcvtbf162uns  -256(%edx){1to32}, %xmm6

// CHECK: vcvtbiasbf162bf4s %xmm4, %xmm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0xd4,0x08,0x76,0xf4]
          vcvtbiasbf162bf4s %xmm4, %xmm5, %xmm6

// CHECK: vcvtbiasbf162bf4s %ymm4, %ymm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0xd4,0x28,0x76,0xf4]
          vcvtbiasbf162bf4s %ymm4, %ymm5, %xmm6

// CHECK: vcvtbiasbf162bf4s %zmm4, %zmm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0xd4,0x48,0x76,0xf4]
          vcvtbiasbf162bf4s %zmm4, %zmm5, %xmm6

// CHECK: vcvtbiasbf162bf4s  268435456(%esp,%esi,8), %xmm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0xd4,0x08,0x76,0xb4,0xf4,0x00,0x00,0x00,0x10]
          vcvtbiasbf162bf4s  268435456(%esp,%esi,8), %xmm5, %xmm6

// CHECK: vcvtbiasbf162bf4s  (%ecx){1to8}, %xmm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0xd4,0x18,0x76,0x31]
          vcvtbiasbf162bf4s  (%ecx){1to8}, %xmm5, %xmm6

// CHECK: vcvtbiasbf162bf4s  2032(%ecx), %xmm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0xd4,0x08,0x76,0x71,0x7f]
          vcvtbiasbf162bf4s  2032(%ecx), %xmm5, %xmm6

// CHECK: vcvtbiasbf162bf4s  -256(%edx){1to8}, %xmm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0xd4,0x18,0x76,0x72,0x80]
          vcvtbiasbf162bf4s  -256(%edx){1to8}, %xmm5, %xmm6

// CHECK: vcvtbiasbf162bf4s  268435456(%esp,%esi,8), %ymm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0xd4,0x28,0x76,0xb4,0xf4,0x00,0x00,0x00,0x10]
          vcvtbiasbf162bf4s  268435456(%esp,%esi,8), %ymm5, %xmm6

// CHECK: vcvtbiasbf162bf4s  (%ecx){1to16}, %ymm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0xd4,0x38,0x76,0x31]
          vcvtbiasbf162bf4s  (%ecx){1to16}, %ymm5, %xmm6

// CHECK: vcvtbiasbf162bf4s  4064(%ecx), %ymm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0xd4,0x28,0x76,0x71,0x7f]
          vcvtbiasbf162bf4s  4064(%ecx), %ymm5, %xmm6

// CHECK: vcvtbiasbf162bf4s  -256(%edx){1to16}, %ymm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0xd4,0x38,0x76,0x72,0x80]
          vcvtbiasbf162bf4s  -256(%edx){1to16}, %ymm5, %xmm6

// CHECK: vcvtbiasbf162bf4s  268435456(%esp,%esi,8), %zmm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0xd4,0x48,0x76,0xb4,0xf4,0x00,0x00,0x00,0x10]
          vcvtbiasbf162bf4s  268435456(%esp,%esi,8), %zmm5, %xmm6

// CHECK: vcvtbiasbf162bf4s  (%ecx){1to32}, %zmm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0xd4,0x58,0x76,0x31]
          vcvtbiasbf162bf4s  (%ecx){1to32}, %zmm5, %xmm6

// CHECK: vcvtbiasbf162bf4s  8128(%ecx), %zmm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0xd4,0x48,0x76,0x71,0x7f]
          vcvtbiasbf162bf4s  8128(%ecx), %zmm5, %xmm6

// CHECK: vcvtbiasbf162bf4s  -256(%edx){1to32}, %zmm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0xd4,0x58,0x76,0x72,0x80]
          vcvtbiasbf162bf4s  -256(%edx){1to32}, %zmm5, %xmm6

// CHECK: vcvtbiasph2bf4s %xmm4, %xmm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0x54,0x08,0x76,0xf4]
          vcvtbiasph2bf4s %xmm4, %xmm5, %xmm6

// CHECK: vcvtbiasph2bf4s %ymm4, %ymm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0x54,0x28,0x76,0xf4]
          vcvtbiasph2bf4s %ymm4, %ymm5, %xmm6

// CHECK: vcvtbiasph2bf4s %zmm4, %zmm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0x54,0x48,0x76,0xf4]
          vcvtbiasph2bf4s %zmm4, %zmm5, %xmm6

// CHECK: vcvtbiasph2bf4s  268435456(%esp,%esi,8), %xmm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0x54,0x08,0x76,0xb4,0xf4,0x00,0x00,0x00,0x10]
          vcvtbiasph2bf4s  268435456(%esp,%esi,8), %xmm5, %xmm6

// CHECK: vcvtbiasph2bf4s  (%ecx){1to8}, %xmm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0x54,0x18,0x76,0x31]
          vcvtbiasph2bf4s  (%ecx){1to8}, %xmm5, %xmm6

// CHECK: vcvtbiasph2bf4s  2032(%ecx), %xmm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0x54,0x08,0x76,0x71,0x7f]
          vcvtbiasph2bf4s  2032(%ecx), %xmm5, %xmm6

// CHECK: vcvtbiasph2bf4s  -256(%edx){1to8}, %xmm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0x54,0x18,0x76,0x72,0x80]
          vcvtbiasph2bf4s  -256(%edx){1to8}, %xmm5, %xmm6

// CHECK: vcvtbiasph2bf4s  268435456(%esp,%esi,8), %ymm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0x54,0x28,0x76,0xb4,0xf4,0x00,0x00,0x00,0x10]
          vcvtbiasph2bf4s  268435456(%esp,%esi,8), %ymm5, %xmm6

// CHECK: vcvtbiasph2bf4s  (%ecx){1to16}, %ymm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0x54,0x38,0x76,0x31]
          vcvtbiasph2bf4s  (%ecx){1to16}, %ymm5, %xmm6

// CHECK: vcvtbiasph2bf4s  4064(%ecx), %ymm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0x54,0x28,0x76,0x71,0x7f]
          vcvtbiasph2bf4s  4064(%ecx), %ymm5, %xmm6

// CHECK: vcvtbiasph2bf4s  -256(%edx){1to16}, %ymm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0x54,0x38,0x76,0x72,0x80]
          vcvtbiasph2bf4s  -256(%edx){1to16}, %ymm5, %xmm6

// CHECK: vcvtbiasph2bf4s  268435456(%esp,%esi,8), %zmm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0x54,0x48,0x76,0xb4,0xf4,0x00,0x00,0x00,0x10]
          vcvtbiasph2bf4s  268435456(%esp,%esi,8), %zmm5, %xmm6

// CHECK: vcvtbiasph2bf4s  (%ecx){1to32}, %zmm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0x54,0x58,0x76,0x31]
          vcvtbiasph2bf4s  (%ecx){1to32}, %zmm5, %xmm6

// CHECK: vcvtbiasph2bf4s  8128(%ecx), %zmm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0x54,0x48,0x76,0x71,0x7f]
          vcvtbiasph2bf4s  8128(%ecx), %zmm5, %xmm6

// CHECK: vcvtbiasph2bf4s  -256(%edx){1to32}, %zmm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0x54,0x58,0x76,0x72,0x80]
          vcvtbiasph2bf4s  -256(%edx){1to32}, %zmm5, %xmm6

// CHECK: vcvtph2bf4s %xmm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0x7e,0x08,0x76,0xf5]
          vcvtph2bf4s %xmm5, %xmm6

// CHECK: vcvtph2bf4s %ymm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0x7e,0x28,0x76,0xf5]
          vcvtph2bf4s %ymm5, %xmm6

// CHECK: vcvtph2bf4s %zmm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0x7e,0x48,0x76,0xf5]
          vcvtph2bf4s %zmm5, %xmm6

// CHECK: vcvtph2bf4sx  268435456(%esp,%esi,8), %xmm6
// CHECK: encoding: [0x62,0xf5,0x7e,0x08,0x76,0xb4,0xf4,0x00,0x00,0x00,0x10]
          vcvtph2bf4sx  268435456(%esp,%esi,8), %xmm6

// CHECK: vcvtph2bf4s  (%ecx){1to8}, %xmm6
// CHECK: encoding: [0x62,0xf5,0x7e,0x18,0x76,0x31]
          vcvtph2bf4s  (%ecx){1to8}, %xmm6

// CHECK: vcvtph2bf4sx  2032(%ecx), %xmm6
// CHECK: encoding: [0x62,0xf5,0x7e,0x08,0x76,0x71,0x7f]
          vcvtph2bf4sx  2032(%ecx), %xmm6

// CHECK: vcvtph2bf4s  -256(%edx){1to8}, %xmm6
// CHECK: encoding: [0x62,0xf5,0x7e,0x18,0x76,0x72,0x80]
          vcvtph2bf4s  -256(%edx){1to8}, %xmm6

// CHECK: vcvtph2bf4s  (%ecx){1to16}, %xmm6
// CHECK: encoding: [0x62,0xf5,0x7e,0x38,0x76,0x31]
          vcvtph2bf4s  (%ecx){1to16}, %xmm6

// CHECK: vcvtph2bf4sy  4064(%ecx), %xmm6
// CHECK: encoding: [0x62,0xf5,0x7e,0x28,0x76,0x71,0x7f]
          vcvtph2bf4sy  4064(%ecx), %xmm6

// CHECK: vcvtph2bf4s  -256(%edx){1to16}, %xmm6
// CHECK: encoding: [0x62,0xf5,0x7e,0x38,0x76,0x72,0x80]
          vcvtph2bf4s  -256(%edx){1to16}, %xmm6

// CHECK: vcvtph2bf4s  (%ecx){1to32}, %xmm6
// CHECK: encoding: [0x62,0xf5,0x7e,0x58,0x76,0x31]
          vcvtph2bf4s  (%ecx){1to32}, %xmm6

// CHECK: vcvtph2bf4sz  8128(%ecx), %xmm6
// CHECK: encoding: [0x62,0xf5,0x7e,0x48,0x76,0x71,0x7f]
          vcvtph2bf4sz  8128(%ecx), %xmm6

// CHECK: vcvtph2bf4s  -256(%edx){1to32}, %xmm6
// CHECK: encoding: [0x62,0xf5,0x7e,0x58,0x76,0x72,0x80]
          vcvtph2bf4s  -256(%edx){1to32}, %xmm6

// CHECK: vcvtph2sns %xmm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0x7e,0x08,0x77,0xf5]
          vcvtph2sns %xmm5, %xmm6

// CHECK: vcvtph2sns %ymm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0x7e,0x28,0x77,0xf5]
          vcvtph2sns %ymm5, %xmm6

// CHECK: vcvtph2sns %zmm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0x7e,0x48,0x77,0xf5]
          vcvtph2sns %zmm5, %xmm6

// CHECK: vcvtph2snsx  268435456(%esp,%esi,8), %xmm6
// CHECK: encoding: [0x62,0xf5,0x7e,0x08,0x77,0xb4,0xf4,0x00,0x00,0x00,0x10]
          vcvtph2snsx  268435456(%esp,%esi,8), %xmm6

// CHECK: vcvtph2sns  (%ecx){1to8}, %xmm6
// CHECK: encoding: [0x62,0xf5,0x7e,0x18,0x77,0x31]
          vcvtph2sns  (%ecx){1to8}, %xmm6

// CHECK: vcvtph2snsx  2032(%ecx), %xmm6
// CHECK: encoding: [0x62,0xf5,0x7e,0x08,0x77,0x71,0x7f]
          vcvtph2snsx  2032(%ecx), %xmm6

// CHECK: vcvtph2sns  -256(%edx){1to8}, %xmm6
// CHECK: encoding: [0x62,0xf5,0x7e,0x18,0x77,0x72,0x80]
          vcvtph2sns  -256(%edx){1to8}, %xmm6

// CHECK: vcvtph2sns  (%ecx){1to16}, %xmm6
// CHECK: encoding: [0x62,0xf5,0x7e,0x38,0x77,0x31]
          vcvtph2sns  (%ecx){1to16}, %xmm6

// CHECK: vcvtph2snsy  4064(%ecx), %xmm6
// CHECK: encoding: [0x62,0xf5,0x7e,0x28,0x77,0x71,0x7f]
          vcvtph2snsy  4064(%ecx), %xmm6

// CHECK: vcvtph2sns  -256(%edx){1to16}, %xmm6
// CHECK: encoding: [0x62,0xf5,0x7e,0x38,0x77,0x72,0x80]
          vcvtph2sns  -256(%edx){1to16}, %xmm6

// CHECK: vcvtph2sns  (%ecx){1to32}, %xmm6
// CHECK: encoding: [0x62,0xf5,0x7e,0x58,0x77,0x31]
          vcvtph2sns  (%ecx){1to32}, %xmm6

// CHECK: vcvtph2snsz  8128(%ecx), %xmm6
// CHECK: encoding: [0x62,0xf5,0x7e,0x48,0x77,0x71,0x7f]
          vcvtph2snsz  8128(%ecx), %xmm6

// CHECK: vcvtph2sns  -256(%edx){1to32}, %xmm6
// CHECK: encoding: [0x62,0xf5,0x7e,0x58,0x77,0x72,0x80]
          vcvtph2sns  -256(%edx){1to32}, %xmm6

// CHECK: vcvtph2uns %xmm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0x7e,0x08,0x75,0xf5]
          vcvtph2uns %xmm5, %xmm6

// CHECK: vcvtph2uns %ymm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0x7e,0x28,0x75,0xf5]
          vcvtph2uns %ymm5, %xmm6

// CHECK: vcvtph2uns %zmm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0x7e,0x48,0x75,0xf5]
          vcvtph2uns %zmm5, %xmm6

// CHECK: vcvtph2unsx  268435456(%esp,%esi,8), %xmm6
// CHECK: encoding: [0x62,0xf5,0x7e,0x08,0x75,0xb4,0xf4,0x00,0x00,0x00,0x10]
          vcvtph2unsx  268435456(%esp,%esi,8), %xmm6

// CHECK: vcvtph2uns  (%ecx){1to8}, %xmm6
// CHECK: encoding: [0x62,0xf5,0x7e,0x18,0x75,0x31]
          vcvtph2uns  (%ecx){1to8}, %xmm6

// CHECK: vcvtph2unsx  2032(%ecx), %xmm6
// CHECK: encoding: [0x62,0xf5,0x7e,0x08,0x75,0x71,0x7f]
          vcvtph2unsx  2032(%ecx), %xmm6

// CHECK: vcvtph2uns  -256(%edx){1to8}, %xmm6
// CHECK: encoding: [0x62,0xf5,0x7e,0x18,0x75,0x72,0x80]
          vcvtph2uns  -256(%edx){1to8}, %xmm6

// CHECK: vcvtph2uns  (%ecx){1to16}, %xmm6
// CHECK: encoding: [0x62,0xf5,0x7e,0x38,0x75,0x31]
          vcvtph2uns  (%ecx){1to16}, %xmm6

// CHECK: vcvtph2unsy  4064(%ecx), %xmm6
// CHECK: encoding: [0x62,0xf5,0x7e,0x28,0x75,0x71,0x7f]
          vcvtph2unsy  4064(%ecx), %xmm6

// CHECK: vcvtph2uns  -256(%edx){1to16}, %xmm6
// CHECK: encoding: [0x62,0xf5,0x7e,0x38,0x75,0x72,0x80]
          vcvtph2uns  -256(%edx){1to16}, %xmm6

// CHECK: vcvtph2uns  (%ecx){1to32}, %xmm6
// CHECK: encoding: [0x62,0xf5,0x7e,0x58,0x75,0x31]
          vcvtph2uns  (%ecx){1to32}, %xmm6

// CHECK: vcvtph2unsz  8128(%ecx), %xmm6
// CHECK: encoding: [0x62,0xf5,0x7e,0x48,0x75,0x71,0x7f]
          vcvtph2unsz  8128(%ecx), %xmm6

// CHECK: vcvtph2uns  -256(%edx){1to32}, %xmm6
// CHECK: encoding: [0x62,0xf5,0x7e,0x58,0x75,0x72,0x80]
          vcvtph2uns  -256(%edx){1to32}, %xmm6

// The x/y/z suffix is optional where the operands imply the vector length.

// CHECK: vcvtbf162bf4s %xmm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0xfe,0x08,0x76,0xf5]
          vcvtbf162bf4sx %xmm5, %xmm6

// CHECK: vcvtbf162bf4s %ymm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0xfe,0x28,0x76,0xf5]
          vcvtbf162bf4sy %ymm5, %xmm6

// CHECK: vcvtbf162bf4s %zmm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0xfe,0x48,0x76,0xf5]
          vcvtbf162bf4sz %zmm5, %xmm6

// CHECK: vcvtbf162bf4s  (%ecx){1to8}, %xmm6
// CHECK: encoding: [0x62,0xf5,0xfe,0x18,0x76,0x31]
          vcvtbf162bf4sx (%ecx){1to8}, %xmm6

// CHECK: vcvtbf162bf4s  (%ecx){1to16}, %xmm6
// CHECK: encoding: [0x62,0xf5,0xfe,0x38,0x76,0x31]
          vcvtbf162bf4sy (%ecx){1to16}, %xmm6

// CHECK: vcvtbf162bf4s  (%ecx){1to32}, %xmm6
// CHECK: encoding: [0x62,0xf5,0xfe,0x58,0x76,0x31]
          vcvtbf162bf4sz (%ecx){1to32}, %xmm6

// CHECK: vcvtbf162sns %xmm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0xfe,0x08,0x77,0xf5]
          vcvtbf162snsx %xmm5, %xmm6

// CHECK: vcvtbf162sns %ymm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0xfe,0x28,0x77,0xf5]
          vcvtbf162snsy %ymm5, %xmm6

// CHECK: vcvtbf162sns %zmm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0xfe,0x48,0x77,0xf5]
          vcvtbf162snsz %zmm5, %xmm6

// CHECK: vcvtbf162sns  (%ecx){1to8}, %xmm6
// CHECK: encoding: [0x62,0xf5,0xfe,0x18,0x77,0x31]
          vcvtbf162snsx (%ecx){1to8}, %xmm6

// CHECK: vcvtbf162sns  (%ecx){1to16}, %xmm6
// CHECK: encoding: [0x62,0xf5,0xfe,0x38,0x77,0x31]
          vcvtbf162snsy (%ecx){1to16}, %xmm6

// CHECK: vcvtbf162sns  (%ecx){1to32}, %xmm6
// CHECK: encoding: [0x62,0xf5,0xfe,0x58,0x77,0x31]
          vcvtbf162snsz (%ecx){1to32}, %xmm6

// CHECK: vcvtbf162uns %xmm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0xfe,0x08,0x75,0xf5]
          vcvtbf162unsx %xmm5, %xmm6

// CHECK: vcvtbf162uns %ymm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0xfe,0x28,0x75,0xf5]
          vcvtbf162unsy %ymm5, %xmm6

// CHECK: vcvtbf162uns %zmm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0xfe,0x48,0x75,0xf5]
          vcvtbf162unsz %zmm5, %xmm6

// CHECK: vcvtbf162uns  (%ecx){1to8}, %xmm6
// CHECK: encoding: [0x62,0xf5,0xfe,0x18,0x75,0x31]
          vcvtbf162unsx (%ecx){1to8}, %xmm6

// CHECK: vcvtbf162uns  (%ecx){1to16}, %xmm6
// CHECK: encoding: [0x62,0xf5,0xfe,0x38,0x75,0x31]
          vcvtbf162unsy (%ecx){1to16}, %xmm6

// CHECK: vcvtbf162uns  (%ecx){1to32}, %xmm6
// CHECK: encoding: [0x62,0xf5,0xfe,0x58,0x75,0x31]
          vcvtbf162unsz (%ecx){1to32}, %xmm6

// CHECK: vcvtph2bf4s %xmm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0x7e,0x08,0x76,0xf5]
          vcvtph2bf4sx %xmm5, %xmm6

// CHECK: vcvtph2bf4s %ymm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0x7e,0x28,0x76,0xf5]
          vcvtph2bf4sy %ymm5, %xmm6

// CHECK: vcvtph2bf4s %zmm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0x7e,0x48,0x76,0xf5]
          vcvtph2bf4sz %zmm5, %xmm6

// CHECK: vcvtph2bf4s  (%ecx){1to8}, %xmm6
// CHECK: encoding: [0x62,0xf5,0x7e,0x18,0x76,0x31]
          vcvtph2bf4sx (%ecx){1to8}, %xmm6

// CHECK: vcvtph2bf4s  (%ecx){1to16}, %xmm6
// CHECK: encoding: [0x62,0xf5,0x7e,0x38,0x76,0x31]
          vcvtph2bf4sy (%ecx){1to16}, %xmm6

// CHECK: vcvtph2bf4s  (%ecx){1to32}, %xmm6
// CHECK: encoding: [0x62,0xf5,0x7e,0x58,0x76,0x31]
          vcvtph2bf4sz (%ecx){1to32}, %xmm6

// CHECK: vcvtph2sns %xmm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0x7e,0x08,0x77,0xf5]
          vcvtph2snsx %xmm5, %xmm6

// CHECK: vcvtph2sns %ymm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0x7e,0x28,0x77,0xf5]
          vcvtph2snsy %ymm5, %xmm6

// CHECK: vcvtph2sns %zmm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0x7e,0x48,0x77,0xf5]
          vcvtph2snsz %zmm5, %xmm6

// CHECK: vcvtph2sns  (%ecx){1to8}, %xmm6
// CHECK: encoding: [0x62,0xf5,0x7e,0x18,0x77,0x31]
          vcvtph2snsx (%ecx){1to8}, %xmm6

// CHECK: vcvtph2sns  (%ecx){1to16}, %xmm6
// CHECK: encoding: [0x62,0xf5,0x7e,0x38,0x77,0x31]
          vcvtph2snsy (%ecx){1to16}, %xmm6

// CHECK: vcvtph2sns  (%ecx){1to32}, %xmm6
// CHECK: encoding: [0x62,0xf5,0x7e,0x58,0x77,0x31]
          vcvtph2snsz (%ecx){1to32}, %xmm6

// CHECK: vcvtph2uns %xmm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0x7e,0x08,0x75,0xf5]
          vcvtph2unsx %xmm5, %xmm6

// CHECK: vcvtph2uns %ymm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0x7e,0x28,0x75,0xf5]
          vcvtph2unsy %ymm5, %xmm6

// CHECK: vcvtph2uns %zmm5, %xmm6
// CHECK: encoding: [0x62,0xf5,0x7e,0x48,0x75,0xf5]
          vcvtph2unsz %zmm5, %xmm6

// CHECK: vcvtph2uns  (%ecx){1to8}, %xmm6
// CHECK: encoding: [0x62,0xf5,0x7e,0x18,0x75,0x31]
          vcvtph2unsx (%ecx){1to8}, %xmm6

// CHECK: vcvtph2uns  (%ecx){1to16}, %xmm6
// CHECK: encoding: [0x62,0xf5,0x7e,0x38,0x75,0x31]
          vcvtph2unsy (%ecx){1to16}, %xmm6

// CHECK: vcvtph2uns  (%ecx){1to32}, %xmm6
// CHECK: encoding: [0x62,0xf5,0x7e,0x58,0x75,0x31]
          vcvtph2unsz (%ecx){1to32}, %xmm6
