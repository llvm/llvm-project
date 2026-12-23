// RUN: llvm-mc -triple x86_64 -mattr=+avx10.3 --show-encoding %s | FileCheck %s

// CHECK: vcvt2bf162bf4s %xmm28, %xmm29, %xmm30
// CHECK: encoding: [0x62,0x05,0x97,0x00,0x76,0xf4]
          vcvt2bf162bf4s %xmm28, %xmm29, %xmm30

// CHECK: vcvt2bf162bf4s %ymm28, %ymm29, %xmm30
// CHECK: encoding: [0x62,0x05,0x97,0x20,0x76,0xf4]
          vcvt2bf162bf4s %ymm28, %ymm29, %xmm30

// CHECK: vcvt2bf162bf4s %zmm28, %zmm29, %ymm30
// CHECK: encoding: [0x62,0x05,0x97,0x40,0x76,0xf4]
          vcvt2bf162bf4s %zmm28, %zmm29, %ymm30

// CHECK: vcvt2bf162bf4s  268435456(%rbp,%r14,8), %xmm29, %xmm30
// CHECK: encoding: [0x62,0x25,0x97,0x00,0x76,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vcvt2bf162bf4s  268435456(%rbp,%r14,8), %xmm29, %xmm30

// CHECK: vcvt2bf162bf4s  (%r9){1to8}, %xmm29, %xmm30
// CHECK: encoding: [0x62,0x45,0x97,0x10,0x76,0x31]
          vcvt2bf162bf4s  (%r9){1to8}, %xmm29, %xmm30

// CHECK: vcvt2bf162bf4s  2032(%rcx), %xmm29, %xmm30
// CHECK: encoding: [0x62,0x65,0x97,0x00,0x76,0x71,0x7f]
          vcvt2bf162bf4s  2032(%rcx), %xmm29, %xmm30

// CHECK: vcvt2bf162bf4s  -256(%rdx){1to8}, %xmm29, %xmm30
// CHECK: encoding: [0x62,0x65,0x97,0x10,0x76,0x72,0x80]
          vcvt2bf162bf4s  -256(%rdx){1to8}, %xmm29, %xmm30

// CHECK: vcvt2bf162bf4s  268435456(%rbp,%r14,8), %ymm29, %xmm30
// CHECK: encoding: [0x62,0x25,0x97,0x20,0x76,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vcvt2bf162bf4s  268435456(%rbp,%r14,8), %ymm29, %xmm30

// CHECK: vcvt2bf162bf4s  (%r9){1to16}, %ymm29, %xmm30
// CHECK: encoding: [0x62,0x45,0x97,0x30,0x76,0x31]
          vcvt2bf162bf4s  (%r9){1to16}, %ymm29, %xmm30

// CHECK: vcvt2bf162bf4s  4064(%rcx), %ymm29, %xmm30
// CHECK: encoding: [0x62,0x65,0x97,0x20,0x76,0x71,0x7f]
          vcvt2bf162bf4s  4064(%rcx), %ymm29, %xmm30

// CHECK: vcvt2bf162bf4s  -256(%rdx){1to16}, %ymm29, %xmm30
// CHECK: encoding: [0x62,0x65,0x97,0x30,0x76,0x72,0x80]
          vcvt2bf162bf4s  -256(%rdx){1to16}, %ymm29, %xmm30

// CHECK: vcvt2bf162bf4s  268435456(%rbp,%r14,8), %zmm29, %ymm30
// CHECK: encoding: [0x62,0x25,0x97,0x40,0x76,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vcvt2bf162bf4s  268435456(%rbp,%r14,8), %zmm29, %ymm30

// CHECK: vcvt2bf162bf4s  (%r9){1to32}, %zmm29, %ymm30
// CHECK: encoding: [0x62,0x45,0x97,0x50,0x76,0x31]
          vcvt2bf162bf4s  (%r9){1to32}, %zmm29, %ymm30

// CHECK: vcvt2bf162bf4s  8128(%rcx), %zmm29, %ymm30
// CHECK: encoding: [0x62,0x65,0x97,0x40,0x76,0x71,0x7f]
          vcvt2bf162bf4s  8128(%rcx), %zmm29, %ymm30

// CHECK: vcvt2bf162bf4s  -256(%rdx){1to32}, %zmm29, %ymm30
// CHECK: encoding: [0x62,0x65,0x97,0x50,0x76,0x72,0x80]
          vcvt2bf162bf4s  -256(%rdx){1to32}, %zmm29, %ymm30

// CHECK: vcvt2bf162sns %xmm28, %xmm29, %xmm30
// CHECK: encoding: [0x62,0x05,0x97,0x00,0x77,0xf4]
          vcvt2bf162sns %xmm28, %xmm29, %xmm30

// CHECK: vcvt2bf162sns %ymm28, %ymm29, %xmm30
// CHECK: encoding: [0x62,0x05,0x97,0x20,0x77,0xf4]
          vcvt2bf162sns %ymm28, %ymm29, %xmm30

// CHECK: vcvt2bf162sns %zmm28, %zmm29, %ymm30
// CHECK: encoding: [0x62,0x05,0x97,0x40,0x77,0xf4]
          vcvt2bf162sns %zmm28, %zmm29, %ymm30

// CHECK: vcvt2bf162sns  268435456(%rbp,%r14,8), %xmm29, %xmm30
// CHECK: encoding: [0x62,0x25,0x97,0x00,0x77,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vcvt2bf162sns  268435456(%rbp,%r14,8), %xmm29, %xmm30

// CHECK: vcvt2bf162sns  (%r9){1to8}, %xmm29, %xmm30
// CHECK: encoding: [0x62,0x45,0x97,0x10,0x77,0x31]
          vcvt2bf162sns  (%r9){1to8}, %xmm29, %xmm30

// CHECK: vcvt2bf162sns  2032(%rcx), %xmm29, %xmm30
// CHECK: encoding: [0x62,0x65,0x97,0x00,0x77,0x71,0x7f]
          vcvt2bf162sns  2032(%rcx), %xmm29, %xmm30

// CHECK: vcvt2bf162sns  -256(%rdx){1to8}, %xmm29, %xmm30
// CHECK: encoding: [0x62,0x65,0x97,0x10,0x77,0x72,0x80]
          vcvt2bf162sns  -256(%rdx){1to8}, %xmm29, %xmm30

// CHECK: vcvt2bf162sns  268435456(%rbp,%r14,8), %ymm29, %xmm30
// CHECK: encoding: [0x62,0x25,0x97,0x20,0x77,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vcvt2bf162sns  268435456(%rbp,%r14,8), %ymm29, %xmm30

// CHECK: vcvt2bf162sns  (%r9){1to16}, %ymm29, %xmm30
// CHECK: encoding: [0x62,0x45,0x97,0x30,0x77,0x31]
          vcvt2bf162sns  (%r9){1to16}, %ymm29, %xmm30

// CHECK: vcvt2bf162sns  4064(%rcx), %ymm29, %xmm30
// CHECK: encoding: [0x62,0x65,0x97,0x20,0x77,0x71,0x7f]
          vcvt2bf162sns  4064(%rcx), %ymm29, %xmm30

// CHECK: vcvt2bf162sns  -256(%rdx){1to16}, %ymm29, %xmm30
// CHECK: encoding: [0x62,0x65,0x97,0x30,0x77,0x72,0x80]
          vcvt2bf162sns  -256(%rdx){1to16}, %ymm29, %xmm30

// CHECK: vcvt2bf162sns  268435456(%rbp,%r14,8), %zmm29, %ymm30
// CHECK: encoding: [0x62,0x25,0x97,0x40,0x77,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vcvt2bf162sns  268435456(%rbp,%r14,8), %zmm29, %ymm30

// CHECK: vcvt2bf162sns  (%r9){1to32}, %zmm29, %ymm30
// CHECK: encoding: [0x62,0x45,0x97,0x50,0x77,0x31]
          vcvt2bf162sns  (%r9){1to32}, %zmm29, %ymm30

// CHECK: vcvt2bf162sns  8128(%rcx), %zmm29, %ymm30
// CHECK: encoding: [0x62,0x65,0x97,0x40,0x77,0x71,0x7f]
          vcvt2bf162sns  8128(%rcx), %zmm29, %ymm30

// CHECK: vcvt2bf162sns  -256(%rdx){1to32}, %zmm29, %ymm30
// CHECK: encoding: [0x62,0x65,0x97,0x50,0x77,0x72,0x80]
          vcvt2bf162sns  -256(%rdx){1to32}, %zmm29, %ymm30

// CHECK: vcvt2bf162uns %xmm28, %xmm29, %xmm30
// CHECK: encoding: [0x62,0x05,0x97,0x00,0x75,0xf4]
          vcvt2bf162uns %xmm28, %xmm29, %xmm30

// CHECK: vcvt2bf162uns %ymm28, %ymm29, %xmm30
// CHECK: encoding: [0x62,0x05,0x97,0x20,0x75,0xf4]
          vcvt2bf162uns %ymm28, %ymm29, %xmm30

// CHECK: vcvt2bf162uns %zmm28, %zmm29, %ymm30
// CHECK: encoding: [0x62,0x05,0x97,0x40,0x75,0xf4]
          vcvt2bf162uns %zmm28, %zmm29, %ymm30

// CHECK: vcvt2bf162uns  268435456(%rbp,%r14,8), %xmm29, %xmm30
// CHECK: encoding: [0x62,0x25,0x97,0x00,0x75,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vcvt2bf162uns  268435456(%rbp,%r14,8), %xmm29, %xmm30

// CHECK: vcvt2bf162uns  (%r9){1to8}, %xmm29, %xmm30
// CHECK: encoding: [0x62,0x45,0x97,0x10,0x75,0x31]
          vcvt2bf162uns  (%r9){1to8}, %xmm29, %xmm30

// CHECK: vcvt2bf162uns  2032(%rcx), %xmm29, %xmm30
// CHECK: encoding: [0x62,0x65,0x97,0x00,0x75,0x71,0x7f]
          vcvt2bf162uns  2032(%rcx), %xmm29, %xmm30

// CHECK: vcvt2bf162uns  -256(%rdx){1to8}, %xmm29, %xmm30
// CHECK: encoding: [0x62,0x65,0x97,0x10,0x75,0x72,0x80]
          vcvt2bf162uns  -256(%rdx){1to8}, %xmm29, %xmm30

// CHECK: vcvt2bf162uns  268435456(%rbp,%r14,8), %ymm29, %xmm30
// CHECK: encoding: [0x62,0x25,0x97,0x20,0x75,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vcvt2bf162uns  268435456(%rbp,%r14,8), %ymm29, %xmm30

// CHECK: vcvt2bf162uns  (%r9){1to16}, %ymm29, %xmm30
// CHECK: encoding: [0x62,0x45,0x97,0x30,0x75,0x31]
          vcvt2bf162uns  (%r9){1to16}, %ymm29, %xmm30

// CHECK: vcvt2bf162uns  4064(%rcx), %ymm29, %xmm30
// CHECK: encoding: [0x62,0x65,0x97,0x20,0x75,0x71,0x7f]
          vcvt2bf162uns  4064(%rcx), %ymm29, %xmm30

// CHECK: vcvt2bf162uns  -256(%rdx){1to16}, %ymm29, %xmm30
// CHECK: encoding: [0x62,0x65,0x97,0x30,0x75,0x72,0x80]
          vcvt2bf162uns  -256(%rdx){1to16}, %ymm29, %xmm30

// CHECK: vcvt2bf162uns  268435456(%rbp,%r14,8), %zmm29, %ymm30
// CHECK: encoding: [0x62,0x25,0x97,0x40,0x75,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vcvt2bf162uns  268435456(%rbp,%r14,8), %zmm29, %ymm30

// CHECK: vcvt2bf162uns  (%r9){1to32}, %zmm29, %ymm30
// CHECK: encoding: [0x62,0x45,0x97,0x50,0x75,0x31]
          vcvt2bf162uns  (%r9){1to32}, %zmm29, %ymm30

// CHECK: vcvt2bf162uns  8128(%rcx), %zmm29, %ymm30
// CHECK: encoding: [0x62,0x65,0x97,0x40,0x75,0x71,0x7f]
          vcvt2bf162uns  8128(%rcx), %zmm29, %ymm30

// CHECK: vcvt2bf162uns  -256(%rdx){1to32}, %zmm29, %ymm30
// CHECK: encoding: [0x62,0x65,0x97,0x50,0x75,0x72,0x80]
          vcvt2bf162uns  -256(%rdx){1to32}, %zmm29, %ymm30

// CHECK: vcvt2ph2bf4s %xmm28, %xmm29, %xmm30
// CHECK: encoding: [0x62,0x05,0x17,0x00,0x76,0xf4]
          vcvt2ph2bf4s %xmm28, %xmm29, %xmm30

// CHECK: vcvt2ph2bf4s %ymm28, %ymm29, %xmm30
// CHECK: encoding: [0x62,0x05,0x17,0x20,0x76,0xf4]
          vcvt2ph2bf4s %ymm28, %ymm29, %xmm30

// CHECK: vcvt2ph2bf4s %zmm28, %zmm29, %ymm30
// CHECK: encoding: [0x62,0x05,0x17,0x40,0x76,0xf4]
          vcvt2ph2bf4s %zmm28, %zmm29, %ymm30

// CHECK: vcvt2ph2bf4s  268435456(%rbp,%r14,8), %xmm29, %xmm30
// CHECK: encoding: [0x62,0x25,0x17,0x00,0x76,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vcvt2ph2bf4s  268435456(%rbp,%r14,8), %xmm29, %xmm30

// CHECK: vcvt2ph2bf4s  (%r9){1to8}, %xmm29, %xmm30
// CHECK: encoding: [0x62,0x45,0x17,0x10,0x76,0x31]
          vcvt2ph2bf4s  (%r9){1to8}, %xmm29, %xmm30

// CHECK: vcvt2ph2bf4s  2032(%rcx), %xmm29, %xmm30
// CHECK: encoding: [0x62,0x65,0x17,0x00,0x76,0x71,0x7f]
          vcvt2ph2bf4s  2032(%rcx), %xmm29, %xmm30

// CHECK: vcvt2ph2bf4s  -256(%rdx){1to8}, %xmm29, %xmm30
// CHECK: encoding: [0x62,0x65,0x17,0x10,0x76,0x72,0x80]
          vcvt2ph2bf4s  -256(%rdx){1to8}, %xmm29, %xmm30

// CHECK: vcvt2ph2bf4s  268435456(%rbp,%r14,8), %ymm29, %xmm30
// CHECK: encoding: [0x62,0x25,0x17,0x20,0x76,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vcvt2ph2bf4s  268435456(%rbp,%r14,8), %ymm29, %xmm30

// CHECK: vcvt2ph2bf4s  (%r9){1to16}, %ymm29, %xmm30
// CHECK: encoding: [0x62,0x45,0x17,0x30,0x76,0x31]
          vcvt2ph2bf4s  (%r9){1to16}, %ymm29, %xmm30

// CHECK: vcvt2ph2bf4s  4064(%rcx), %ymm29, %xmm30
// CHECK: encoding: [0x62,0x65,0x17,0x20,0x76,0x71,0x7f]
          vcvt2ph2bf4s  4064(%rcx), %ymm29, %xmm30

// CHECK: vcvt2ph2bf4s  -256(%rdx){1to16}, %ymm29, %xmm30
// CHECK: encoding: [0x62,0x65,0x17,0x30,0x76,0x72,0x80]
          vcvt2ph2bf4s  -256(%rdx){1to16}, %ymm29, %xmm30

// CHECK: vcvt2ph2bf4s  268435456(%rbp,%r14,8), %zmm29, %ymm30
// CHECK: encoding: [0x62,0x25,0x17,0x40,0x76,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vcvt2ph2bf4s  268435456(%rbp,%r14,8), %zmm29, %ymm30

// CHECK: vcvt2ph2bf4s  (%r9){1to32}, %zmm29, %ymm30
// CHECK: encoding: [0x62,0x45,0x17,0x50,0x76,0x31]
          vcvt2ph2bf4s  (%r9){1to32}, %zmm29, %ymm30

// CHECK: vcvt2ph2bf4s  8128(%rcx), %zmm29, %ymm30
// CHECK: encoding: [0x62,0x65,0x17,0x40,0x76,0x71,0x7f]
          vcvt2ph2bf4s  8128(%rcx), %zmm29, %ymm30

// CHECK: vcvt2ph2bf4s  -256(%rdx){1to32}, %zmm29, %ymm30
// CHECK: encoding: [0x62,0x65,0x17,0x50,0x76,0x72,0x80]
          vcvt2ph2bf4s  -256(%rdx){1to32}, %zmm29, %ymm30

// CHECK: vcvt2ph2sns %xmm28, %xmm29, %xmm30
// CHECK: encoding: [0x62,0x05,0x17,0x00,0x77,0xf4]
          vcvt2ph2sns %xmm28, %xmm29, %xmm30

// CHECK: vcvt2ph2sns %ymm28, %ymm29, %xmm30
// CHECK: encoding: [0x62,0x05,0x17,0x20,0x77,0xf4]
          vcvt2ph2sns %ymm28, %ymm29, %xmm30

// CHECK: vcvt2ph2sns %zmm28, %zmm29, %ymm30
// CHECK: encoding: [0x62,0x05,0x17,0x40,0x77,0xf4]
          vcvt2ph2sns %zmm28, %zmm29, %ymm30

// CHECK: vcvt2ph2sns  268435456(%rbp,%r14,8), %xmm29, %xmm30
// CHECK: encoding: [0x62,0x25,0x17,0x00,0x77,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vcvt2ph2sns  268435456(%rbp,%r14,8), %xmm29, %xmm30

// CHECK: vcvt2ph2sns  (%r9){1to8}, %xmm29, %xmm30
// CHECK: encoding: [0x62,0x45,0x17,0x10,0x77,0x31]
          vcvt2ph2sns  (%r9){1to8}, %xmm29, %xmm30

// CHECK: vcvt2ph2sns  2032(%rcx), %xmm29, %xmm30
// CHECK: encoding: [0x62,0x65,0x17,0x00,0x77,0x71,0x7f]
          vcvt2ph2sns  2032(%rcx), %xmm29, %xmm30

// CHECK: vcvt2ph2sns  -256(%rdx){1to8}, %xmm29, %xmm30
// CHECK: encoding: [0x62,0x65,0x17,0x10,0x77,0x72,0x80]
          vcvt2ph2sns  -256(%rdx){1to8}, %xmm29, %xmm30

// CHECK: vcvt2ph2sns  268435456(%rbp,%r14,8), %ymm29, %xmm30
// CHECK: encoding: [0x62,0x25,0x17,0x20,0x77,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vcvt2ph2sns  268435456(%rbp,%r14,8), %ymm29, %xmm30

// CHECK: vcvt2ph2sns  (%r9){1to16}, %ymm29, %xmm30
// CHECK: encoding: [0x62,0x45,0x17,0x30,0x77,0x31]
          vcvt2ph2sns  (%r9){1to16}, %ymm29, %xmm30

// CHECK: vcvt2ph2sns  4064(%rcx), %ymm29, %xmm30
// CHECK: encoding: [0x62,0x65,0x17,0x20,0x77,0x71,0x7f]
          vcvt2ph2sns  4064(%rcx), %ymm29, %xmm30

// CHECK: vcvt2ph2sns  -256(%rdx){1to16}, %ymm29, %xmm30
// CHECK: encoding: [0x62,0x65,0x17,0x30,0x77,0x72,0x80]
          vcvt2ph2sns  -256(%rdx){1to16}, %ymm29, %xmm30

// CHECK: vcvt2ph2sns  268435456(%rbp,%r14,8), %zmm29, %ymm30
// CHECK: encoding: [0x62,0x25,0x17,0x40,0x77,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vcvt2ph2sns  268435456(%rbp,%r14,8), %zmm29, %ymm30

// CHECK: vcvt2ph2sns  (%r9){1to32}, %zmm29, %ymm30
// CHECK: encoding: [0x62,0x45,0x17,0x50,0x77,0x31]
          vcvt2ph2sns  (%r9){1to32}, %zmm29, %ymm30

// CHECK: vcvt2ph2sns  8128(%rcx), %zmm29, %ymm30
// CHECK: encoding: [0x62,0x65,0x17,0x40,0x77,0x71,0x7f]
          vcvt2ph2sns  8128(%rcx), %zmm29, %ymm30

// CHECK: vcvt2ph2sns  -256(%rdx){1to32}, %zmm29, %ymm30
// CHECK: encoding: [0x62,0x65,0x17,0x50,0x77,0x72,0x80]
          vcvt2ph2sns  -256(%rdx){1to32}, %zmm29, %ymm30

// CHECK: vcvt2ph2uns %xmm28, %xmm29, %xmm30
// CHECK: encoding: [0x62,0x05,0x17,0x00,0x75,0xf4]
          vcvt2ph2uns %xmm28, %xmm29, %xmm30

// CHECK: vcvt2ph2uns %ymm28, %ymm29, %xmm30
// CHECK: encoding: [0x62,0x05,0x17,0x20,0x75,0xf4]
          vcvt2ph2uns %ymm28, %ymm29, %xmm30

// CHECK: vcvt2ph2uns %zmm28, %zmm29, %ymm30
// CHECK: encoding: [0x62,0x05,0x17,0x40,0x75,0xf4]
          vcvt2ph2uns %zmm28, %zmm29, %ymm30

// CHECK: vcvt2ph2uns  268435456(%rbp,%r14,8), %xmm29, %xmm30
// CHECK: encoding: [0x62,0x25,0x17,0x00,0x75,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vcvt2ph2uns  268435456(%rbp,%r14,8), %xmm29, %xmm30

// CHECK: vcvt2ph2uns  (%r9){1to8}, %xmm29, %xmm30
// CHECK: encoding: [0x62,0x45,0x17,0x10,0x75,0x31]
          vcvt2ph2uns  (%r9){1to8}, %xmm29, %xmm30

// CHECK: vcvt2ph2uns  2032(%rcx), %xmm29, %xmm30
// CHECK: encoding: [0x62,0x65,0x17,0x00,0x75,0x71,0x7f]
          vcvt2ph2uns  2032(%rcx), %xmm29, %xmm30

// CHECK: vcvt2ph2uns  -256(%rdx){1to8}, %xmm29, %xmm30
// CHECK: encoding: [0x62,0x65,0x17,0x10,0x75,0x72,0x80]
          vcvt2ph2uns  -256(%rdx){1to8}, %xmm29, %xmm30

// CHECK: vcvt2ph2uns  268435456(%rbp,%r14,8), %ymm29, %xmm30
// CHECK: encoding: [0x62,0x25,0x17,0x20,0x75,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vcvt2ph2uns  268435456(%rbp,%r14,8), %ymm29, %xmm30

// CHECK: vcvt2ph2uns  (%r9){1to16}, %ymm29, %xmm30
// CHECK: encoding: [0x62,0x45,0x17,0x30,0x75,0x31]
          vcvt2ph2uns  (%r9){1to16}, %ymm29, %xmm30

// CHECK: vcvt2ph2uns  4064(%rcx), %ymm29, %xmm30
// CHECK: encoding: [0x62,0x65,0x17,0x20,0x75,0x71,0x7f]
          vcvt2ph2uns  4064(%rcx), %ymm29, %xmm30

// CHECK: vcvt2ph2uns  -256(%rdx){1to16}, %ymm29, %xmm30
// CHECK: encoding: [0x62,0x65,0x17,0x30,0x75,0x72,0x80]
          vcvt2ph2uns  -256(%rdx){1to16}, %ymm29, %xmm30

// CHECK: vcvt2ph2uns  268435456(%rbp,%r14,8), %zmm29, %ymm30
// CHECK: encoding: [0x62,0x25,0x17,0x40,0x75,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vcvt2ph2uns  268435456(%rbp,%r14,8), %zmm29, %ymm30

// CHECK: vcvt2ph2uns  (%r9){1to32}, %zmm29, %ymm30
// CHECK: encoding: [0x62,0x45,0x17,0x50,0x75,0x31]
          vcvt2ph2uns  (%r9){1to32}, %zmm29, %ymm30

// CHECK: vcvt2ph2uns  8128(%rcx), %zmm29, %ymm30
// CHECK: encoding: [0x62,0x65,0x17,0x40,0x75,0x71,0x7f]
          vcvt2ph2uns  8128(%rcx), %zmm29, %ymm30

// CHECK: vcvt2ph2uns  -256(%rdx){1to32}, %zmm29, %ymm30
// CHECK: encoding: [0x62,0x65,0x17,0x50,0x75,0x72,0x80]
          vcvt2ph2uns  -256(%rdx){1to32}, %zmm29, %ymm30

// CHECK: vcvtbf162bf4s %xmm29, %xmm30
// CHECK: encoding: [0x62,0x05,0xfe,0x08,0x76,0xf5]
          vcvtbf162bf4s %xmm29, %xmm30

// CHECK: vcvtbf162bf4s %ymm29, %xmm30
// CHECK: encoding: [0x62,0x05,0xfe,0x28,0x76,0xf5]
          vcvtbf162bf4s %ymm29, %xmm30

// CHECK: vcvtbf162bf4s %zmm29, %xmm30
// CHECK: encoding: [0x62,0x05,0xfe,0x48,0x76,0xf5]
          vcvtbf162bf4s %zmm29, %xmm30

// CHECK: vcvtbf162bf4sx  268435456(%rbp,%r14,8), %xmm30
// CHECK: encoding: [0x62,0x25,0xfe,0x08,0x76,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vcvtbf162bf4sx  268435456(%rbp,%r14,8), %xmm30

// CHECK: vcvtbf162bf4s  (%r9){1to8}, %xmm30
// CHECK: encoding: [0x62,0x45,0xfe,0x18,0x76,0x31]
          vcvtbf162bf4s  (%r9){1to8}, %xmm30

// CHECK: vcvtbf162bf4sx  2032(%rcx), %xmm30
// CHECK: encoding: [0x62,0x65,0xfe,0x08,0x76,0x71,0x7f]
          vcvtbf162bf4sx  2032(%rcx), %xmm30

// CHECK: vcvtbf162bf4s  -256(%rdx){1to8}, %xmm30
// CHECK: encoding: [0x62,0x65,0xfe,0x18,0x76,0x72,0x80]
          vcvtbf162bf4s  -256(%rdx){1to8}, %xmm30

// CHECK: vcvtbf162bf4s  (%r9){1to16}, %xmm30
// CHECK: encoding: [0x62,0x45,0xfe,0x38,0x76,0x31]
          vcvtbf162bf4s  (%r9){1to16}, %xmm30

// CHECK: vcvtbf162bf4sy  4064(%rcx), %xmm30
// CHECK: encoding: [0x62,0x65,0xfe,0x28,0x76,0x71,0x7f]
          vcvtbf162bf4sy  4064(%rcx), %xmm30

// CHECK: vcvtbf162bf4s  -256(%rdx){1to16}, %xmm30
// CHECK: encoding: [0x62,0x65,0xfe,0x38,0x76,0x72,0x80]
          vcvtbf162bf4s  -256(%rdx){1to16}, %xmm30

// CHECK: vcvtbf162bf4s  (%r9){1to32}, %xmm30
// CHECK: encoding: [0x62,0x45,0xfe,0x58,0x76,0x31]
          vcvtbf162bf4s  (%r9){1to32}, %xmm30

// CHECK: vcvtbf162bf4sz  8128(%rcx), %xmm30
// CHECK: encoding: [0x62,0x65,0xfe,0x48,0x76,0x71,0x7f]
          vcvtbf162bf4sz  8128(%rcx), %xmm30

// CHECK: vcvtbf162bf4s  -256(%rdx){1to32}, %xmm30
// CHECK: encoding: [0x62,0x65,0xfe,0x58,0x76,0x72,0x80]
          vcvtbf162bf4s  -256(%rdx){1to32}, %xmm30

// CHECK: vcvtbf162sns %xmm29, %xmm30
// CHECK: encoding: [0x62,0x05,0xfe,0x08,0x77,0xf5]
          vcvtbf162sns %xmm29, %xmm30

// CHECK: vcvtbf162sns %ymm29, %xmm30
// CHECK: encoding: [0x62,0x05,0xfe,0x28,0x77,0xf5]
          vcvtbf162sns %ymm29, %xmm30

// CHECK: vcvtbf162sns %zmm29, %xmm30
// CHECK: encoding: [0x62,0x05,0xfe,0x48,0x77,0xf5]
          vcvtbf162sns %zmm29, %xmm30

// CHECK: vcvtbf162snsx  268435456(%rbp,%r14,8), %xmm30
// CHECK: encoding: [0x62,0x25,0xfe,0x08,0x77,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vcvtbf162snsx  268435456(%rbp,%r14,8), %xmm30

// CHECK: vcvtbf162sns  (%r9){1to8}, %xmm30
// CHECK: encoding: [0x62,0x45,0xfe,0x18,0x77,0x31]
          vcvtbf162sns  (%r9){1to8}, %xmm30

// CHECK: vcvtbf162snsx  2032(%rcx), %xmm30
// CHECK: encoding: [0x62,0x65,0xfe,0x08,0x77,0x71,0x7f]
          vcvtbf162snsx  2032(%rcx), %xmm30

// CHECK: vcvtbf162sns  -256(%rdx){1to8}, %xmm30
// CHECK: encoding: [0x62,0x65,0xfe,0x18,0x77,0x72,0x80]
          vcvtbf162sns  -256(%rdx){1to8}, %xmm30

// CHECK: vcvtbf162sns  (%r9){1to16}, %xmm30
// CHECK: encoding: [0x62,0x45,0xfe,0x38,0x77,0x31]
          vcvtbf162sns  (%r9){1to16}, %xmm30

// CHECK: vcvtbf162snsy  4064(%rcx), %xmm30
// CHECK: encoding: [0x62,0x65,0xfe,0x28,0x77,0x71,0x7f]
          vcvtbf162snsy  4064(%rcx), %xmm30

// CHECK: vcvtbf162sns  -256(%rdx){1to16}, %xmm30
// CHECK: encoding: [0x62,0x65,0xfe,0x38,0x77,0x72,0x80]
          vcvtbf162sns  -256(%rdx){1to16}, %xmm30

// CHECK: vcvtbf162sns  (%r9){1to32}, %xmm30
// CHECK: encoding: [0x62,0x45,0xfe,0x58,0x77,0x31]
          vcvtbf162sns  (%r9){1to32}, %xmm30

// CHECK: vcvtbf162snsz  8128(%rcx), %xmm30
// CHECK: encoding: [0x62,0x65,0xfe,0x48,0x77,0x71,0x7f]
          vcvtbf162snsz  8128(%rcx), %xmm30

// CHECK: vcvtbf162sns  -256(%rdx){1to32}, %xmm30
// CHECK: encoding: [0x62,0x65,0xfe,0x58,0x77,0x72,0x80]
          vcvtbf162sns  -256(%rdx){1to32}, %xmm30

// CHECK: vcvtbf162uns %xmm29, %xmm30
// CHECK: encoding: [0x62,0x05,0xfe,0x08,0x75,0xf5]
          vcvtbf162uns %xmm29, %xmm30

// CHECK: vcvtbf162uns %ymm29, %xmm30
// CHECK: encoding: [0x62,0x05,0xfe,0x28,0x75,0xf5]
          vcvtbf162uns %ymm29, %xmm30

// CHECK: vcvtbf162uns %zmm29, %xmm30
// CHECK: encoding: [0x62,0x05,0xfe,0x48,0x75,0xf5]
          vcvtbf162uns %zmm29, %xmm30

// CHECK: vcvtbf162unsx  268435456(%rbp,%r14,8), %xmm30
// CHECK: encoding: [0x62,0x25,0xfe,0x08,0x75,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vcvtbf162unsx  268435456(%rbp,%r14,8), %xmm30

// CHECK: vcvtbf162uns  (%r9){1to8}, %xmm30
// CHECK: encoding: [0x62,0x45,0xfe,0x18,0x75,0x31]
          vcvtbf162uns  (%r9){1to8}, %xmm30

// CHECK: vcvtbf162unsx  2032(%rcx), %xmm30
// CHECK: encoding: [0x62,0x65,0xfe,0x08,0x75,0x71,0x7f]
          vcvtbf162unsx  2032(%rcx), %xmm30

// CHECK: vcvtbf162uns  -256(%rdx){1to8}, %xmm30
// CHECK: encoding: [0x62,0x65,0xfe,0x18,0x75,0x72,0x80]
          vcvtbf162uns  -256(%rdx){1to8}, %xmm30

// CHECK: vcvtbf162uns  (%r9){1to16}, %xmm30
// CHECK: encoding: [0x62,0x45,0xfe,0x38,0x75,0x31]
          vcvtbf162uns  (%r9){1to16}, %xmm30

// CHECK: vcvtbf162unsy  4064(%rcx), %xmm30
// CHECK: encoding: [0x62,0x65,0xfe,0x28,0x75,0x71,0x7f]
          vcvtbf162unsy  4064(%rcx), %xmm30

// CHECK: vcvtbf162uns  -256(%rdx){1to16}, %xmm30
// CHECK: encoding: [0x62,0x65,0xfe,0x38,0x75,0x72,0x80]
          vcvtbf162uns  -256(%rdx){1to16}, %xmm30

// CHECK: vcvtbf162uns  (%r9){1to32}, %xmm30
// CHECK: encoding: [0x62,0x45,0xfe,0x58,0x75,0x31]
          vcvtbf162uns  (%r9){1to32}, %xmm30

// CHECK: vcvtbf162unsz  8128(%rcx), %xmm30
// CHECK: encoding: [0x62,0x65,0xfe,0x48,0x75,0x71,0x7f]
          vcvtbf162unsz  8128(%rcx), %xmm30

// CHECK: vcvtbf162uns  -256(%rdx){1to32}, %xmm30
// CHECK: encoding: [0x62,0x65,0xfe,0x58,0x75,0x72,0x80]
          vcvtbf162uns  -256(%rdx){1to32}, %xmm30

// CHECK: vcvtbiasbf162bf4s %xmm28, %xmm29, %xmm30
// CHECK: encoding: [0x62,0x05,0x94,0x00,0x76,0xf4]
          vcvtbiasbf162bf4s %xmm28, %xmm29, %xmm30

// CHECK: vcvtbiasbf162bf4s %ymm28, %ymm29, %xmm30
// CHECK: encoding: [0x62,0x05,0x94,0x20,0x76,0xf4]
          vcvtbiasbf162bf4s %ymm28, %ymm29, %xmm30

// CHECK: vcvtbiasbf162bf4s %zmm28, %zmm29, %xmm30
// CHECK: encoding: [0x62,0x05,0x94,0x40,0x76,0xf4]
          vcvtbiasbf162bf4s %zmm28, %zmm29, %xmm30

// CHECK: vcvtbiasbf162bf4s  268435456(%rbp,%r14,8), %xmm29, %xmm30
// CHECK: encoding: [0x62,0x25,0x94,0x00,0x76,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vcvtbiasbf162bf4s  268435456(%rbp,%r14,8), %xmm29, %xmm30

// CHECK: vcvtbiasbf162bf4s  (%r9){1to8}, %xmm29, %xmm30
// CHECK: encoding: [0x62,0x45,0x94,0x10,0x76,0x31]
          vcvtbiasbf162bf4s  (%r9){1to8}, %xmm29, %xmm30

// CHECK: vcvtbiasbf162bf4s  2032(%rcx), %xmm29, %xmm30
// CHECK: encoding: [0x62,0x65,0x94,0x00,0x76,0x71,0x7f]
          vcvtbiasbf162bf4s  2032(%rcx), %xmm29, %xmm30

// CHECK: vcvtbiasbf162bf4s  -256(%rdx){1to8}, %xmm29, %xmm30
// CHECK: encoding: [0x62,0x65,0x94,0x10,0x76,0x72,0x80]
          vcvtbiasbf162bf4s  -256(%rdx){1to8}, %xmm29, %xmm30

// CHECK: vcvtbiasbf162bf4s  268435456(%rbp,%r14,8), %ymm29, %xmm30
// CHECK: encoding: [0x62,0x25,0x94,0x20,0x76,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vcvtbiasbf162bf4s  268435456(%rbp,%r14,8), %ymm29, %xmm30

// CHECK: vcvtbiasbf162bf4s  (%r9){1to16}, %ymm29, %xmm30
// CHECK: encoding: [0x62,0x45,0x94,0x30,0x76,0x31]
          vcvtbiasbf162bf4s  (%r9){1to16}, %ymm29, %xmm30

// CHECK: vcvtbiasbf162bf4s  4064(%rcx), %ymm29, %xmm30
// CHECK: encoding: [0x62,0x65,0x94,0x20,0x76,0x71,0x7f]
          vcvtbiasbf162bf4s  4064(%rcx), %ymm29, %xmm30

// CHECK: vcvtbiasbf162bf4s  -256(%rdx){1to16}, %ymm29, %xmm30
// CHECK: encoding: [0x62,0x65,0x94,0x30,0x76,0x72,0x80]
          vcvtbiasbf162bf4s  -256(%rdx){1to16}, %ymm29, %xmm30

// CHECK: vcvtbiasbf162bf4s  268435456(%rbp,%r14,8), %zmm29, %xmm30
// CHECK: encoding: [0x62,0x25,0x94,0x40,0x76,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vcvtbiasbf162bf4s  268435456(%rbp,%r14,8), %zmm29, %xmm30

// CHECK: vcvtbiasbf162bf4s  (%r9){1to32}, %zmm29, %xmm30
// CHECK: encoding: [0x62,0x45,0x94,0x50,0x76,0x31]
          vcvtbiasbf162bf4s  (%r9){1to32}, %zmm29, %xmm30

// CHECK: vcvtbiasbf162bf4s  8128(%rcx), %zmm29, %xmm30
// CHECK: encoding: [0x62,0x65,0x94,0x40,0x76,0x71,0x7f]
          vcvtbiasbf162bf4s  8128(%rcx), %zmm29, %xmm30

// CHECK: vcvtbiasbf162bf4s  -256(%rdx){1to32}, %zmm29, %xmm30
// CHECK: encoding: [0x62,0x65,0x94,0x50,0x76,0x72,0x80]
          vcvtbiasbf162bf4s  -256(%rdx){1to32}, %zmm29, %xmm30

// CHECK: vcvtbiasph2bf4s %xmm28, %xmm29, %xmm30
// CHECK: encoding: [0x62,0x05,0x14,0x00,0x76,0xf4]
          vcvtbiasph2bf4s %xmm28, %xmm29, %xmm30

// CHECK: vcvtbiasph2bf4s %ymm28, %ymm29, %xmm30
// CHECK: encoding: [0x62,0x05,0x14,0x20,0x76,0xf4]
          vcvtbiasph2bf4s %ymm28, %ymm29, %xmm30

// CHECK: vcvtbiasph2bf4s %zmm28, %zmm29, %xmm30
// CHECK: encoding: [0x62,0x05,0x14,0x40,0x76,0xf4]
          vcvtbiasph2bf4s %zmm28, %zmm29, %xmm30

// CHECK: vcvtbiasph2bf4s  268435456(%rbp,%r14,8), %xmm29, %xmm30
// CHECK: encoding: [0x62,0x25,0x14,0x00,0x76,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vcvtbiasph2bf4s  268435456(%rbp,%r14,8), %xmm29, %xmm30

// CHECK: vcvtbiasph2bf4s  (%r9){1to8}, %xmm29, %xmm30
// CHECK: encoding: [0x62,0x45,0x14,0x10,0x76,0x31]
          vcvtbiasph2bf4s  (%r9){1to8}, %xmm29, %xmm30

// CHECK: vcvtbiasph2bf4s  2032(%rcx), %xmm29, %xmm30
// CHECK: encoding: [0x62,0x65,0x14,0x00,0x76,0x71,0x7f]
          vcvtbiasph2bf4s  2032(%rcx), %xmm29, %xmm30

// CHECK: vcvtbiasph2bf4s  -256(%rdx){1to8}, %xmm29, %xmm30
// CHECK: encoding: [0x62,0x65,0x14,0x10,0x76,0x72,0x80]
          vcvtbiasph2bf4s  -256(%rdx){1to8}, %xmm29, %xmm30

// CHECK: vcvtbiasph2bf4s  268435456(%rbp,%r14,8), %ymm29, %xmm30
// CHECK: encoding: [0x62,0x25,0x14,0x20,0x76,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vcvtbiasph2bf4s  268435456(%rbp,%r14,8), %ymm29, %xmm30

// CHECK: vcvtbiasph2bf4s  (%r9){1to16}, %ymm29, %xmm30
// CHECK: encoding: [0x62,0x45,0x14,0x30,0x76,0x31]
          vcvtbiasph2bf4s  (%r9){1to16}, %ymm29, %xmm30

// CHECK: vcvtbiasph2bf4s  4064(%rcx), %ymm29, %xmm30
// CHECK: encoding: [0x62,0x65,0x14,0x20,0x76,0x71,0x7f]
          vcvtbiasph2bf4s  4064(%rcx), %ymm29, %xmm30

// CHECK: vcvtbiasph2bf4s  -256(%rdx){1to16}, %ymm29, %xmm30
// CHECK: encoding: [0x62,0x65,0x14,0x30,0x76,0x72,0x80]
          vcvtbiasph2bf4s  -256(%rdx){1to16}, %ymm29, %xmm30

// CHECK: vcvtbiasph2bf4s  268435456(%rbp,%r14,8), %zmm29, %xmm30
// CHECK: encoding: [0x62,0x25,0x14,0x40,0x76,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vcvtbiasph2bf4s  268435456(%rbp,%r14,8), %zmm29, %xmm30

// CHECK: vcvtbiasph2bf4s  (%r9){1to32}, %zmm29, %xmm30
// CHECK: encoding: [0x62,0x45,0x14,0x50,0x76,0x31]
          vcvtbiasph2bf4s  (%r9){1to32}, %zmm29, %xmm30

// CHECK: vcvtbiasph2bf4s  8128(%rcx), %zmm29, %xmm30
// CHECK: encoding: [0x62,0x65,0x14,0x40,0x76,0x71,0x7f]
          vcvtbiasph2bf4s  8128(%rcx), %zmm29, %xmm30

// CHECK: vcvtbiasph2bf4s  -256(%rdx){1to32}, %zmm29, %xmm30
// CHECK: encoding: [0x62,0x65,0x14,0x50,0x76,0x72,0x80]
          vcvtbiasph2bf4s  -256(%rdx){1to32}, %zmm29, %xmm30

// CHECK: vcvtph2bf4s %xmm29, %xmm30
// CHECK: encoding: [0x62,0x05,0x7e,0x08,0x76,0xf5]
          vcvtph2bf4s %xmm29, %xmm30

// CHECK: vcvtph2bf4s %ymm29, %xmm30
// CHECK: encoding: [0x62,0x05,0x7e,0x28,0x76,0xf5]
          vcvtph2bf4s %ymm29, %xmm30

// CHECK: vcvtph2bf4s %zmm29, %xmm30
// CHECK: encoding: [0x62,0x05,0x7e,0x48,0x76,0xf5]
          vcvtph2bf4s %zmm29, %xmm30

// CHECK: vcvtph2bf4sx  268435456(%rbp,%r14,8), %xmm30
// CHECK: encoding: [0x62,0x25,0x7e,0x08,0x76,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vcvtph2bf4sx  268435456(%rbp,%r14,8), %xmm30

// CHECK: vcvtph2bf4s  (%r9){1to8}, %xmm30
// CHECK: encoding: [0x62,0x45,0x7e,0x18,0x76,0x31]
          vcvtph2bf4s  (%r9){1to8}, %xmm30

// CHECK: vcvtph2bf4sx  2032(%rcx), %xmm30
// CHECK: encoding: [0x62,0x65,0x7e,0x08,0x76,0x71,0x7f]
          vcvtph2bf4sx  2032(%rcx), %xmm30

// CHECK: vcvtph2bf4s  -256(%rdx){1to8}, %xmm30
// CHECK: encoding: [0x62,0x65,0x7e,0x18,0x76,0x72,0x80]
          vcvtph2bf4s  -256(%rdx){1to8}, %xmm30

// CHECK: vcvtph2bf4s  (%r9){1to16}, %xmm30
// CHECK: encoding: [0x62,0x45,0x7e,0x38,0x76,0x31]
          vcvtph2bf4s  (%r9){1to16}, %xmm30

// CHECK: vcvtph2bf4sy  4064(%rcx), %xmm30
// CHECK: encoding: [0x62,0x65,0x7e,0x28,0x76,0x71,0x7f]
          vcvtph2bf4sy  4064(%rcx), %xmm30

// CHECK: vcvtph2bf4s  -256(%rdx){1to16}, %xmm30
// CHECK: encoding: [0x62,0x65,0x7e,0x38,0x76,0x72,0x80]
          vcvtph2bf4s  -256(%rdx){1to16}, %xmm30

// CHECK: vcvtph2bf4s  (%r9){1to32}, %xmm30
// CHECK: encoding: [0x62,0x45,0x7e,0x58,0x76,0x31]
          vcvtph2bf4s  (%r9){1to32}, %xmm30

// CHECK: vcvtph2bf4sz  8128(%rcx), %xmm30
// CHECK: encoding: [0x62,0x65,0x7e,0x48,0x76,0x71,0x7f]
          vcvtph2bf4sz  8128(%rcx), %xmm30

// CHECK: vcvtph2bf4s  -256(%rdx){1to32}, %xmm30
// CHECK: encoding: [0x62,0x65,0x7e,0x58,0x76,0x72,0x80]
          vcvtph2bf4s  -256(%rdx){1to32}, %xmm30

// CHECK: vcvtph2sns %xmm29, %xmm30
// CHECK: encoding: [0x62,0x05,0x7e,0x08,0x77,0xf5]
          vcvtph2sns %xmm29, %xmm30

// CHECK: vcvtph2sns %ymm29, %xmm30
// CHECK: encoding: [0x62,0x05,0x7e,0x28,0x77,0xf5]
          vcvtph2sns %ymm29, %xmm30

// CHECK: vcvtph2sns %zmm29, %xmm30
// CHECK: encoding: [0x62,0x05,0x7e,0x48,0x77,0xf5]
          vcvtph2sns %zmm29, %xmm30

// CHECK: vcvtph2snsx  268435456(%rbp,%r14,8), %xmm30
// CHECK: encoding: [0x62,0x25,0x7e,0x08,0x77,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vcvtph2snsx  268435456(%rbp,%r14,8), %xmm30

// CHECK: vcvtph2sns  (%r9){1to8}, %xmm30
// CHECK: encoding: [0x62,0x45,0x7e,0x18,0x77,0x31]
          vcvtph2sns  (%r9){1to8}, %xmm30

// CHECK: vcvtph2snsx  2032(%rcx), %xmm30
// CHECK: encoding: [0x62,0x65,0x7e,0x08,0x77,0x71,0x7f]
          vcvtph2snsx  2032(%rcx), %xmm30

// CHECK: vcvtph2sns  -256(%rdx){1to8}, %xmm30
// CHECK: encoding: [0x62,0x65,0x7e,0x18,0x77,0x72,0x80]
          vcvtph2sns  -256(%rdx){1to8}, %xmm30

// CHECK: vcvtph2sns  (%r9){1to16}, %xmm30
// CHECK: encoding: [0x62,0x45,0x7e,0x38,0x77,0x31]
          vcvtph2sns  (%r9){1to16}, %xmm30

// CHECK: vcvtph2snsy  4064(%rcx), %xmm30
// CHECK: encoding: [0x62,0x65,0x7e,0x28,0x77,0x71,0x7f]
          vcvtph2snsy  4064(%rcx), %xmm30

// CHECK: vcvtph2sns  -256(%rdx){1to16}, %xmm30
// CHECK: encoding: [0x62,0x65,0x7e,0x38,0x77,0x72,0x80]
          vcvtph2sns  -256(%rdx){1to16}, %xmm30

// CHECK: vcvtph2sns  (%r9){1to32}, %xmm30
// CHECK: encoding: [0x62,0x45,0x7e,0x58,0x77,0x31]
          vcvtph2sns  (%r9){1to32}, %xmm30

// CHECK: vcvtph2snsz  8128(%rcx), %xmm30
// CHECK: encoding: [0x62,0x65,0x7e,0x48,0x77,0x71,0x7f]
          vcvtph2snsz  8128(%rcx), %xmm30

// CHECK: vcvtph2sns  -256(%rdx){1to32}, %xmm30
// CHECK: encoding: [0x62,0x65,0x7e,0x58,0x77,0x72,0x80]
          vcvtph2sns  -256(%rdx){1to32}, %xmm30

// CHECK: vcvtph2uns %xmm29, %xmm30
// CHECK: encoding: [0x62,0x05,0x7e,0x08,0x75,0xf5]
          vcvtph2uns %xmm29, %xmm30

// CHECK: vcvtph2uns %ymm29, %xmm30
// CHECK: encoding: [0x62,0x05,0x7e,0x28,0x75,0xf5]
          vcvtph2uns %ymm29, %xmm30

// CHECK: vcvtph2uns %zmm29, %xmm30
// CHECK: encoding: [0x62,0x05,0x7e,0x48,0x75,0xf5]
          vcvtph2uns %zmm29, %xmm30

// CHECK: vcvtph2unsx  268435456(%rbp,%r14,8), %xmm30
// CHECK: encoding: [0x62,0x25,0x7e,0x08,0x75,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vcvtph2unsx  268435456(%rbp,%r14,8), %xmm30

// CHECK: vcvtph2uns  (%r9){1to8}, %xmm30
// CHECK: encoding: [0x62,0x45,0x7e,0x18,0x75,0x31]
          vcvtph2uns  (%r9){1to8}, %xmm30

// CHECK: vcvtph2unsx  2032(%rcx), %xmm30
// CHECK: encoding: [0x62,0x65,0x7e,0x08,0x75,0x71,0x7f]
          vcvtph2unsx  2032(%rcx), %xmm30

// CHECK: vcvtph2uns  -256(%rdx){1to8}, %xmm30
// CHECK: encoding: [0x62,0x65,0x7e,0x18,0x75,0x72,0x80]
          vcvtph2uns  -256(%rdx){1to8}, %xmm30

// CHECK: vcvtph2uns  (%r9){1to16}, %xmm30
// CHECK: encoding: [0x62,0x45,0x7e,0x38,0x75,0x31]
          vcvtph2uns  (%r9){1to16}, %xmm30

// CHECK: vcvtph2unsy  4064(%rcx), %xmm30
// CHECK: encoding: [0x62,0x65,0x7e,0x28,0x75,0x71,0x7f]
          vcvtph2unsy  4064(%rcx), %xmm30

// CHECK: vcvtph2uns  -256(%rdx){1to16}, %xmm30
// CHECK: encoding: [0x62,0x65,0x7e,0x38,0x75,0x72,0x80]
          vcvtph2uns  -256(%rdx){1to16}, %xmm30

// CHECK: vcvtph2uns  (%r9){1to32}, %xmm30
// CHECK: encoding: [0x62,0x45,0x7e,0x58,0x75,0x31]
          vcvtph2uns  (%r9){1to32}, %xmm30

// CHECK: vcvtph2unsz  8128(%rcx), %xmm30
// CHECK: encoding: [0x62,0x65,0x7e,0x48,0x75,0x71,0x7f]
          vcvtph2unsz  8128(%rcx), %xmm30

// CHECK: vcvtph2uns  -256(%rdx){1to32}, %xmm30
// CHECK: encoding: [0x62,0x65,0x7e,0x58,0x75,0x72,0x80]
          vcvtph2uns  -256(%rdx){1to32}, %xmm30

// The x/y/z suffix is optional where the operands imply the vector length.

// CHECK: vcvtbf162bf4s %xmm29, %xmm30
// CHECK: encoding: [0x62,0x05,0xfe,0x08,0x76,0xf5]
          vcvtbf162bf4sx %xmm29, %xmm30

// CHECK: vcvtbf162bf4s %ymm29, %xmm30
// CHECK: encoding: [0x62,0x05,0xfe,0x28,0x76,0xf5]
          vcvtbf162bf4sy %ymm29, %xmm30

// CHECK: vcvtbf162bf4s %zmm29, %xmm30
// CHECK: encoding: [0x62,0x05,0xfe,0x48,0x76,0xf5]
          vcvtbf162bf4sz %zmm29, %xmm30

// CHECK: vcvtbf162bf4s  (%r9){1to8}, %xmm30
// CHECK: encoding: [0x62,0x45,0xfe,0x18,0x76,0x31]
          vcvtbf162bf4sx (%r9){1to8}, %xmm30

// CHECK: vcvtbf162bf4s  (%r9){1to16}, %xmm30
// CHECK: encoding: [0x62,0x45,0xfe,0x38,0x76,0x31]
          vcvtbf162bf4sy (%r9){1to16}, %xmm30

// CHECK: vcvtbf162bf4s  (%r9){1to32}, %xmm30
// CHECK: encoding: [0x62,0x45,0xfe,0x58,0x76,0x31]
          vcvtbf162bf4sz (%r9){1to32}, %xmm30

// CHECK: vcvtbf162sns %xmm29, %xmm30
// CHECK: encoding: [0x62,0x05,0xfe,0x08,0x77,0xf5]
          vcvtbf162snsx %xmm29, %xmm30

// CHECK: vcvtbf162sns %ymm29, %xmm30
// CHECK: encoding: [0x62,0x05,0xfe,0x28,0x77,0xf5]
          vcvtbf162snsy %ymm29, %xmm30

// CHECK: vcvtbf162sns %zmm29, %xmm30
// CHECK: encoding: [0x62,0x05,0xfe,0x48,0x77,0xf5]
          vcvtbf162snsz %zmm29, %xmm30

// CHECK: vcvtbf162sns  (%r9){1to8}, %xmm30
// CHECK: encoding: [0x62,0x45,0xfe,0x18,0x77,0x31]
          vcvtbf162snsx (%r9){1to8}, %xmm30

// CHECK: vcvtbf162sns  (%r9){1to16}, %xmm30
// CHECK: encoding: [0x62,0x45,0xfe,0x38,0x77,0x31]
          vcvtbf162snsy (%r9){1to16}, %xmm30

// CHECK: vcvtbf162sns  (%r9){1to32}, %xmm30
// CHECK: encoding: [0x62,0x45,0xfe,0x58,0x77,0x31]
          vcvtbf162snsz (%r9){1to32}, %xmm30

// CHECK: vcvtbf162uns %xmm29, %xmm30
// CHECK: encoding: [0x62,0x05,0xfe,0x08,0x75,0xf5]
          vcvtbf162unsx %xmm29, %xmm30

// CHECK: vcvtbf162uns %ymm29, %xmm30
// CHECK: encoding: [0x62,0x05,0xfe,0x28,0x75,0xf5]
          vcvtbf162unsy %ymm29, %xmm30

// CHECK: vcvtbf162uns %zmm29, %xmm30
// CHECK: encoding: [0x62,0x05,0xfe,0x48,0x75,0xf5]
          vcvtbf162unsz %zmm29, %xmm30

// CHECK: vcvtbf162uns  (%r9){1to8}, %xmm30
// CHECK: encoding: [0x62,0x45,0xfe,0x18,0x75,0x31]
          vcvtbf162unsx (%r9){1to8}, %xmm30

// CHECK: vcvtbf162uns  (%r9){1to16}, %xmm30
// CHECK: encoding: [0x62,0x45,0xfe,0x38,0x75,0x31]
          vcvtbf162unsy (%r9){1to16}, %xmm30

// CHECK: vcvtbf162uns  (%r9){1to32}, %xmm30
// CHECK: encoding: [0x62,0x45,0xfe,0x58,0x75,0x31]
          vcvtbf162unsz (%r9){1to32}, %xmm30

// CHECK: vcvtph2bf4s %xmm29, %xmm30
// CHECK: encoding: [0x62,0x05,0x7e,0x08,0x76,0xf5]
          vcvtph2bf4sx %xmm29, %xmm30

// CHECK: vcvtph2bf4s %ymm29, %xmm30
// CHECK: encoding: [0x62,0x05,0x7e,0x28,0x76,0xf5]
          vcvtph2bf4sy %ymm29, %xmm30

// CHECK: vcvtph2bf4s %zmm29, %xmm30
// CHECK: encoding: [0x62,0x05,0x7e,0x48,0x76,0xf5]
          vcvtph2bf4sz %zmm29, %xmm30

// CHECK: vcvtph2bf4s  (%r9){1to8}, %xmm30
// CHECK: encoding: [0x62,0x45,0x7e,0x18,0x76,0x31]
          vcvtph2bf4sx (%r9){1to8}, %xmm30

// CHECK: vcvtph2bf4s  (%r9){1to16}, %xmm30
// CHECK: encoding: [0x62,0x45,0x7e,0x38,0x76,0x31]
          vcvtph2bf4sy (%r9){1to16}, %xmm30

// CHECK: vcvtph2bf4s  (%r9){1to32}, %xmm30
// CHECK: encoding: [0x62,0x45,0x7e,0x58,0x76,0x31]
          vcvtph2bf4sz (%r9){1to32}, %xmm30

// CHECK: vcvtph2sns %xmm29, %xmm30
// CHECK: encoding: [0x62,0x05,0x7e,0x08,0x77,0xf5]
          vcvtph2snsx %xmm29, %xmm30

// CHECK: vcvtph2sns %ymm29, %xmm30
// CHECK: encoding: [0x62,0x05,0x7e,0x28,0x77,0xf5]
          vcvtph2snsy %ymm29, %xmm30

// CHECK: vcvtph2sns %zmm29, %xmm30
// CHECK: encoding: [0x62,0x05,0x7e,0x48,0x77,0xf5]
          vcvtph2snsz %zmm29, %xmm30

// CHECK: vcvtph2sns  (%r9){1to8}, %xmm30
// CHECK: encoding: [0x62,0x45,0x7e,0x18,0x77,0x31]
          vcvtph2snsx (%r9){1to8}, %xmm30

// CHECK: vcvtph2sns  (%r9){1to16}, %xmm30
// CHECK: encoding: [0x62,0x45,0x7e,0x38,0x77,0x31]
          vcvtph2snsy (%r9){1to16}, %xmm30

// CHECK: vcvtph2sns  (%r9){1to32}, %xmm30
// CHECK: encoding: [0x62,0x45,0x7e,0x58,0x77,0x31]
          vcvtph2snsz (%r9){1to32}, %xmm30

// CHECK: vcvtph2uns %xmm29, %xmm30
// CHECK: encoding: [0x62,0x05,0x7e,0x08,0x75,0xf5]
          vcvtph2unsx %xmm29, %xmm30

// CHECK: vcvtph2uns %ymm29, %xmm30
// CHECK: encoding: [0x62,0x05,0x7e,0x28,0x75,0xf5]
          vcvtph2unsy %ymm29, %xmm30

// CHECK: vcvtph2uns %zmm29, %xmm30
// CHECK: encoding: [0x62,0x05,0x7e,0x48,0x75,0xf5]
          vcvtph2unsz %zmm29, %xmm30

// CHECK: vcvtph2uns  (%r9){1to8}, %xmm30
// CHECK: encoding: [0x62,0x45,0x7e,0x18,0x75,0x31]
          vcvtph2unsx (%r9){1to8}, %xmm30

// CHECK: vcvtph2uns  (%r9){1to16}, %xmm30
// CHECK: encoding: [0x62,0x45,0x7e,0x38,0x75,0x31]
          vcvtph2unsy (%r9){1to16}, %xmm30

// CHECK: vcvtph2uns  (%r9){1to32}, %xmm30
// CHECK: encoding: [0x62,0x45,0x7e,0x58,0x75,0x31]
          vcvtph2unsz (%r9){1to32}, %xmm30
