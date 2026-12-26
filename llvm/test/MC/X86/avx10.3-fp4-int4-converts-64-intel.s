// RUN: llvm-mc -triple x86_64 -mattr=+avx10.3 -x86-asm-syntax=intel -output-asm-variant=1 --show-encoding %s | FileCheck %s

// CHECK: vcvt2bf162bf4s xmm30, xmm29, xmm28
// CHECK: encoding: [0x62,0x05,0x97,0x00,0x76,0xf4]
          vcvt2bf162bf4s xmm30, xmm29, xmm28

// CHECK: vcvt2bf162bf4s xmm30, ymm29, ymm28
// CHECK: encoding: [0x62,0x05,0x97,0x20,0x76,0xf4]
          vcvt2bf162bf4s xmm30, ymm29, ymm28

// CHECK: vcvt2bf162bf4s ymm30, zmm29, zmm28
// CHECK: encoding: [0x62,0x05,0x97,0x40,0x76,0xf4]
          vcvt2bf162bf4s ymm30, zmm29, zmm28

// CHECK: vcvt2bf162bf4s xmm30, xmm29, xmmword ptr [rbp + 8*r14 + 268435456]
// CHECK: encoding: [0x62,0x25,0x97,0x00,0x76,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vcvt2bf162bf4s xmm30, xmm29, xmmword ptr [rbp + 8*r14 + 268435456]

// CHECK: vcvt2bf162bf4s xmm30, xmm29, word ptr [r9]{1to8}
// CHECK: encoding: [0x62,0x45,0x97,0x10,0x76,0x31]
          vcvt2bf162bf4s xmm30, xmm29, word ptr [r9]{1to8}

// CHECK: vcvt2bf162bf4s xmm30, xmm29, xmmword ptr [rcx + 2032]
// CHECK: encoding: [0x62,0x65,0x97,0x00,0x76,0x71,0x7f]
          vcvt2bf162bf4s xmm30, xmm29, xmmword ptr [rcx + 2032]

// CHECK: vcvt2bf162bf4s xmm30, xmm29, word ptr [rdx - 256]{1to8}
// CHECK: encoding: [0x62,0x65,0x97,0x10,0x76,0x72,0x80]
          vcvt2bf162bf4s xmm30, xmm29, word ptr [rdx - 256]{1to8}

// CHECK: vcvt2bf162bf4s xmm30, ymm29, ymmword ptr [rbp + 8*r14 + 268435456]
// CHECK: encoding: [0x62,0x25,0x97,0x20,0x76,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vcvt2bf162bf4s xmm30, ymm29, ymmword ptr [rbp + 8*r14 + 268435456]

// CHECK: vcvt2bf162bf4s xmm30, ymm29, word ptr [r9]{1to16}
// CHECK: encoding: [0x62,0x45,0x97,0x30,0x76,0x31]
          vcvt2bf162bf4s xmm30, ymm29, word ptr [r9]{1to16}

// CHECK: vcvt2bf162bf4s xmm30, ymm29, ymmword ptr [rcx + 4064]
// CHECK: encoding: [0x62,0x65,0x97,0x20,0x76,0x71,0x7f]
          vcvt2bf162bf4s xmm30, ymm29, ymmword ptr [rcx + 4064]

// CHECK: vcvt2bf162bf4s xmm30, ymm29, word ptr [rdx - 256]{1to16}
// CHECK: encoding: [0x62,0x65,0x97,0x30,0x76,0x72,0x80]
          vcvt2bf162bf4s xmm30, ymm29, word ptr [rdx - 256]{1to16}

// CHECK: vcvt2bf162bf4s ymm30, zmm29, zmmword ptr [rbp + 8*r14 + 268435456]
// CHECK: encoding: [0x62,0x25,0x97,0x40,0x76,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vcvt2bf162bf4s ymm30, zmm29, zmmword ptr [rbp + 8*r14 + 268435456]

// CHECK: vcvt2bf162bf4s ymm30, zmm29, word ptr [r9]{1to32}
// CHECK: encoding: [0x62,0x45,0x97,0x50,0x76,0x31]
          vcvt2bf162bf4s ymm30, zmm29, word ptr [r9]{1to32}

// CHECK: vcvt2bf162bf4s ymm30, zmm29, zmmword ptr [rcx + 8128]
// CHECK: encoding: [0x62,0x65,0x97,0x40,0x76,0x71,0x7f]
          vcvt2bf162bf4s ymm30, zmm29, zmmword ptr [rcx + 8128]

// CHECK: vcvt2bf162bf4s ymm30, zmm29, word ptr [rdx - 256]{1to32}
// CHECK: encoding: [0x62,0x65,0x97,0x50,0x76,0x72,0x80]
          vcvt2bf162bf4s ymm30, zmm29, word ptr [rdx - 256]{1to32}

// CHECK: vcvt2bf162sns xmm30, xmm29, xmm28
// CHECK: encoding: [0x62,0x05,0x97,0x00,0x77,0xf4]
          vcvt2bf162sns xmm30, xmm29, xmm28

// CHECK: vcvt2bf162sns xmm30, ymm29, ymm28
// CHECK: encoding: [0x62,0x05,0x97,0x20,0x77,0xf4]
          vcvt2bf162sns xmm30, ymm29, ymm28

// CHECK: vcvt2bf162sns ymm30, zmm29, zmm28
// CHECK: encoding: [0x62,0x05,0x97,0x40,0x77,0xf4]
          vcvt2bf162sns ymm30, zmm29, zmm28

// CHECK: vcvt2bf162sns xmm30, xmm29, xmmword ptr [rbp + 8*r14 + 268435456]
// CHECK: encoding: [0x62,0x25,0x97,0x00,0x77,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vcvt2bf162sns xmm30, xmm29, xmmword ptr [rbp + 8*r14 + 268435456]

// CHECK: vcvt2bf162sns xmm30, xmm29, word ptr [r9]{1to8}
// CHECK: encoding: [0x62,0x45,0x97,0x10,0x77,0x31]
          vcvt2bf162sns xmm30, xmm29, word ptr [r9]{1to8}

// CHECK: vcvt2bf162sns xmm30, xmm29, xmmword ptr [rcx + 2032]
// CHECK: encoding: [0x62,0x65,0x97,0x00,0x77,0x71,0x7f]
          vcvt2bf162sns xmm30, xmm29, xmmword ptr [rcx + 2032]

// CHECK: vcvt2bf162sns xmm30, xmm29, word ptr [rdx - 256]{1to8}
// CHECK: encoding: [0x62,0x65,0x97,0x10,0x77,0x72,0x80]
          vcvt2bf162sns xmm30, xmm29, word ptr [rdx - 256]{1to8}

// CHECK: vcvt2bf162sns xmm30, ymm29, ymmword ptr [rbp + 8*r14 + 268435456]
// CHECK: encoding: [0x62,0x25,0x97,0x20,0x77,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vcvt2bf162sns xmm30, ymm29, ymmword ptr [rbp + 8*r14 + 268435456]

// CHECK: vcvt2bf162sns xmm30, ymm29, word ptr [r9]{1to16}
// CHECK: encoding: [0x62,0x45,0x97,0x30,0x77,0x31]
          vcvt2bf162sns xmm30, ymm29, word ptr [r9]{1to16}

// CHECK: vcvt2bf162sns xmm30, ymm29, ymmword ptr [rcx + 4064]
// CHECK: encoding: [0x62,0x65,0x97,0x20,0x77,0x71,0x7f]
          vcvt2bf162sns xmm30, ymm29, ymmword ptr [rcx + 4064]

// CHECK: vcvt2bf162sns xmm30, ymm29, word ptr [rdx - 256]{1to16}
// CHECK: encoding: [0x62,0x65,0x97,0x30,0x77,0x72,0x80]
          vcvt2bf162sns xmm30, ymm29, word ptr [rdx - 256]{1to16}

// CHECK: vcvt2bf162sns ymm30, zmm29, zmmword ptr [rbp + 8*r14 + 268435456]
// CHECK: encoding: [0x62,0x25,0x97,0x40,0x77,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vcvt2bf162sns ymm30, zmm29, zmmword ptr [rbp + 8*r14 + 268435456]

// CHECK: vcvt2bf162sns ymm30, zmm29, word ptr [r9]{1to32}
// CHECK: encoding: [0x62,0x45,0x97,0x50,0x77,0x31]
          vcvt2bf162sns ymm30, zmm29, word ptr [r9]{1to32}

// CHECK: vcvt2bf162sns ymm30, zmm29, zmmword ptr [rcx + 8128]
// CHECK: encoding: [0x62,0x65,0x97,0x40,0x77,0x71,0x7f]
          vcvt2bf162sns ymm30, zmm29, zmmword ptr [rcx + 8128]

// CHECK: vcvt2bf162sns ymm30, zmm29, word ptr [rdx - 256]{1to32}
// CHECK: encoding: [0x62,0x65,0x97,0x50,0x77,0x72,0x80]
          vcvt2bf162sns ymm30, zmm29, word ptr [rdx - 256]{1to32}

// CHECK: vcvt2bf162uns xmm30, xmm29, xmm28
// CHECK: encoding: [0x62,0x05,0x97,0x00,0x75,0xf4]
          vcvt2bf162uns xmm30, xmm29, xmm28

// CHECK: vcvt2bf162uns xmm30, ymm29, ymm28
// CHECK: encoding: [0x62,0x05,0x97,0x20,0x75,0xf4]
          vcvt2bf162uns xmm30, ymm29, ymm28

// CHECK: vcvt2bf162uns ymm30, zmm29, zmm28
// CHECK: encoding: [0x62,0x05,0x97,0x40,0x75,0xf4]
          vcvt2bf162uns ymm30, zmm29, zmm28

// CHECK: vcvt2bf162uns xmm30, xmm29, xmmword ptr [rbp + 8*r14 + 268435456]
// CHECK: encoding: [0x62,0x25,0x97,0x00,0x75,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vcvt2bf162uns xmm30, xmm29, xmmword ptr [rbp + 8*r14 + 268435456]

// CHECK: vcvt2bf162uns xmm30, xmm29, word ptr [r9]{1to8}
// CHECK: encoding: [0x62,0x45,0x97,0x10,0x75,0x31]
          vcvt2bf162uns xmm30, xmm29, word ptr [r9]{1to8}

// CHECK: vcvt2bf162uns xmm30, xmm29, xmmword ptr [rcx + 2032]
// CHECK: encoding: [0x62,0x65,0x97,0x00,0x75,0x71,0x7f]
          vcvt2bf162uns xmm30, xmm29, xmmword ptr [rcx + 2032]

// CHECK: vcvt2bf162uns xmm30, xmm29, word ptr [rdx - 256]{1to8}
// CHECK: encoding: [0x62,0x65,0x97,0x10,0x75,0x72,0x80]
          vcvt2bf162uns xmm30, xmm29, word ptr [rdx - 256]{1to8}

// CHECK: vcvt2bf162uns xmm30, ymm29, ymmword ptr [rbp + 8*r14 + 268435456]
// CHECK: encoding: [0x62,0x25,0x97,0x20,0x75,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vcvt2bf162uns xmm30, ymm29, ymmword ptr [rbp + 8*r14 + 268435456]

// CHECK: vcvt2bf162uns xmm30, ymm29, word ptr [r9]{1to16}
// CHECK: encoding: [0x62,0x45,0x97,0x30,0x75,0x31]
          vcvt2bf162uns xmm30, ymm29, word ptr [r9]{1to16}

// CHECK: vcvt2bf162uns xmm30, ymm29, ymmword ptr [rcx + 4064]
// CHECK: encoding: [0x62,0x65,0x97,0x20,0x75,0x71,0x7f]
          vcvt2bf162uns xmm30, ymm29, ymmword ptr [rcx + 4064]

// CHECK: vcvt2bf162uns xmm30, ymm29, word ptr [rdx - 256]{1to16}
// CHECK: encoding: [0x62,0x65,0x97,0x30,0x75,0x72,0x80]
          vcvt2bf162uns xmm30, ymm29, word ptr [rdx - 256]{1to16}

// CHECK: vcvt2bf162uns ymm30, zmm29, zmmword ptr [rbp + 8*r14 + 268435456]
// CHECK: encoding: [0x62,0x25,0x97,0x40,0x75,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vcvt2bf162uns ymm30, zmm29, zmmword ptr [rbp + 8*r14 + 268435456]

// CHECK: vcvt2bf162uns ymm30, zmm29, word ptr [r9]{1to32}
// CHECK: encoding: [0x62,0x45,0x97,0x50,0x75,0x31]
          vcvt2bf162uns ymm30, zmm29, word ptr [r9]{1to32}

// CHECK: vcvt2bf162uns ymm30, zmm29, zmmword ptr [rcx + 8128]
// CHECK: encoding: [0x62,0x65,0x97,0x40,0x75,0x71,0x7f]
          vcvt2bf162uns ymm30, zmm29, zmmword ptr [rcx + 8128]

// CHECK: vcvt2bf162uns ymm30, zmm29, word ptr [rdx - 256]{1to32}
// CHECK: encoding: [0x62,0x65,0x97,0x50,0x75,0x72,0x80]
          vcvt2bf162uns ymm30, zmm29, word ptr [rdx - 256]{1to32}

// CHECK: vcvt2ph2bf4s xmm30, xmm29, xmm28
// CHECK: encoding: [0x62,0x05,0x17,0x00,0x76,0xf4]
          vcvt2ph2bf4s xmm30, xmm29, xmm28

// CHECK: vcvt2ph2bf4s xmm30, ymm29, ymm28
// CHECK: encoding: [0x62,0x05,0x17,0x20,0x76,0xf4]
          vcvt2ph2bf4s xmm30, ymm29, ymm28

// CHECK: vcvt2ph2bf4s ymm30, zmm29, zmm28
// CHECK: encoding: [0x62,0x05,0x17,0x40,0x76,0xf4]
          vcvt2ph2bf4s ymm30, zmm29, zmm28

// CHECK: vcvt2ph2bf4s xmm30, xmm29, xmmword ptr [rbp + 8*r14 + 268435456]
// CHECK: encoding: [0x62,0x25,0x17,0x00,0x76,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vcvt2ph2bf4s xmm30, xmm29, xmmword ptr [rbp + 8*r14 + 268435456]

// CHECK: vcvt2ph2bf4s xmm30, xmm29, word ptr [r9]{1to8}
// CHECK: encoding: [0x62,0x45,0x17,0x10,0x76,0x31]
          vcvt2ph2bf4s xmm30, xmm29, word ptr [r9]{1to8}

// CHECK: vcvt2ph2bf4s xmm30, xmm29, xmmword ptr [rcx + 2032]
// CHECK: encoding: [0x62,0x65,0x17,0x00,0x76,0x71,0x7f]
          vcvt2ph2bf4s xmm30, xmm29, xmmword ptr [rcx + 2032]

// CHECK: vcvt2ph2bf4s xmm30, xmm29, word ptr [rdx - 256]{1to8}
// CHECK: encoding: [0x62,0x65,0x17,0x10,0x76,0x72,0x80]
          vcvt2ph2bf4s xmm30, xmm29, word ptr [rdx - 256]{1to8}

// CHECK: vcvt2ph2bf4s xmm30, ymm29, ymmword ptr [rbp + 8*r14 + 268435456]
// CHECK: encoding: [0x62,0x25,0x17,0x20,0x76,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vcvt2ph2bf4s xmm30, ymm29, ymmword ptr [rbp + 8*r14 + 268435456]

// CHECK: vcvt2ph2bf4s xmm30, ymm29, word ptr [r9]{1to16}
// CHECK: encoding: [0x62,0x45,0x17,0x30,0x76,0x31]
          vcvt2ph2bf4s xmm30, ymm29, word ptr [r9]{1to16}

// CHECK: vcvt2ph2bf4s xmm30, ymm29, ymmword ptr [rcx + 4064]
// CHECK: encoding: [0x62,0x65,0x17,0x20,0x76,0x71,0x7f]
          vcvt2ph2bf4s xmm30, ymm29, ymmword ptr [rcx + 4064]

// CHECK: vcvt2ph2bf4s xmm30, ymm29, word ptr [rdx - 256]{1to16}
// CHECK: encoding: [0x62,0x65,0x17,0x30,0x76,0x72,0x80]
          vcvt2ph2bf4s xmm30, ymm29, word ptr [rdx - 256]{1to16}

// CHECK: vcvt2ph2bf4s ymm30, zmm29, zmmword ptr [rbp + 8*r14 + 268435456]
// CHECK: encoding: [0x62,0x25,0x17,0x40,0x76,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vcvt2ph2bf4s ymm30, zmm29, zmmword ptr [rbp + 8*r14 + 268435456]

// CHECK: vcvt2ph2bf4s ymm30, zmm29, word ptr [r9]{1to32}
// CHECK: encoding: [0x62,0x45,0x17,0x50,0x76,0x31]
          vcvt2ph2bf4s ymm30, zmm29, word ptr [r9]{1to32}

// CHECK: vcvt2ph2bf4s ymm30, zmm29, zmmword ptr [rcx + 8128]
// CHECK: encoding: [0x62,0x65,0x17,0x40,0x76,0x71,0x7f]
          vcvt2ph2bf4s ymm30, zmm29, zmmword ptr [rcx + 8128]

// CHECK: vcvt2ph2bf4s ymm30, zmm29, word ptr [rdx - 256]{1to32}
// CHECK: encoding: [0x62,0x65,0x17,0x50,0x76,0x72,0x80]
          vcvt2ph2bf4s ymm30, zmm29, word ptr [rdx - 256]{1to32}

// CHECK: vcvt2ph2sns xmm30, xmm29, xmm28
// CHECK: encoding: [0x62,0x05,0x17,0x00,0x77,0xf4]
          vcvt2ph2sns xmm30, xmm29, xmm28

// CHECK: vcvt2ph2sns xmm30, ymm29, ymm28
// CHECK: encoding: [0x62,0x05,0x17,0x20,0x77,0xf4]
          vcvt2ph2sns xmm30, ymm29, ymm28

// CHECK: vcvt2ph2sns ymm30, zmm29, zmm28
// CHECK: encoding: [0x62,0x05,0x17,0x40,0x77,0xf4]
          vcvt2ph2sns ymm30, zmm29, zmm28

// CHECK: vcvt2ph2sns xmm30, xmm29, xmmword ptr [rbp + 8*r14 + 268435456]
// CHECK: encoding: [0x62,0x25,0x17,0x00,0x77,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vcvt2ph2sns xmm30, xmm29, xmmword ptr [rbp + 8*r14 + 268435456]

// CHECK: vcvt2ph2sns xmm30, xmm29, word ptr [r9]{1to8}
// CHECK: encoding: [0x62,0x45,0x17,0x10,0x77,0x31]
          vcvt2ph2sns xmm30, xmm29, word ptr [r9]{1to8}

// CHECK: vcvt2ph2sns xmm30, xmm29, xmmword ptr [rcx + 2032]
// CHECK: encoding: [0x62,0x65,0x17,0x00,0x77,0x71,0x7f]
          vcvt2ph2sns xmm30, xmm29, xmmword ptr [rcx + 2032]

// CHECK: vcvt2ph2sns xmm30, xmm29, word ptr [rdx - 256]{1to8}
// CHECK: encoding: [0x62,0x65,0x17,0x10,0x77,0x72,0x80]
          vcvt2ph2sns xmm30, xmm29, word ptr [rdx - 256]{1to8}

// CHECK: vcvt2ph2sns xmm30, ymm29, ymmword ptr [rbp + 8*r14 + 268435456]
// CHECK: encoding: [0x62,0x25,0x17,0x20,0x77,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vcvt2ph2sns xmm30, ymm29, ymmword ptr [rbp + 8*r14 + 268435456]

// CHECK: vcvt2ph2sns xmm30, ymm29, word ptr [r9]{1to16}
// CHECK: encoding: [0x62,0x45,0x17,0x30,0x77,0x31]
          vcvt2ph2sns xmm30, ymm29, word ptr [r9]{1to16}

// CHECK: vcvt2ph2sns xmm30, ymm29, ymmword ptr [rcx + 4064]
// CHECK: encoding: [0x62,0x65,0x17,0x20,0x77,0x71,0x7f]
          vcvt2ph2sns xmm30, ymm29, ymmword ptr [rcx + 4064]

// CHECK: vcvt2ph2sns xmm30, ymm29, word ptr [rdx - 256]{1to16}
// CHECK: encoding: [0x62,0x65,0x17,0x30,0x77,0x72,0x80]
          vcvt2ph2sns xmm30, ymm29, word ptr [rdx - 256]{1to16}

// CHECK: vcvt2ph2sns ymm30, zmm29, zmmword ptr [rbp + 8*r14 + 268435456]
// CHECK: encoding: [0x62,0x25,0x17,0x40,0x77,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vcvt2ph2sns ymm30, zmm29, zmmword ptr [rbp + 8*r14 + 268435456]

// CHECK: vcvt2ph2sns ymm30, zmm29, word ptr [r9]{1to32}
// CHECK: encoding: [0x62,0x45,0x17,0x50,0x77,0x31]
          vcvt2ph2sns ymm30, zmm29, word ptr [r9]{1to32}

// CHECK: vcvt2ph2sns ymm30, zmm29, zmmword ptr [rcx + 8128]
// CHECK: encoding: [0x62,0x65,0x17,0x40,0x77,0x71,0x7f]
          vcvt2ph2sns ymm30, zmm29, zmmword ptr [rcx + 8128]

// CHECK: vcvt2ph2sns ymm30, zmm29, word ptr [rdx - 256]{1to32}
// CHECK: encoding: [0x62,0x65,0x17,0x50,0x77,0x72,0x80]
          vcvt2ph2sns ymm30, zmm29, word ptr [rdx - 256]{1to32}

// CHECK: vcvt2ph2uns xmm30, xmm29, xmm28
// CHECK: encoding: [0x62,0x05,0x17,0x00,0x75,0xf4]
          vcvt2ph2uns xmm30, xmm29, xmm28

// CHECK: vcvt2ph2uns xmm30, ymm29, ymm28
// CHECK: encoding: [0x62,0x05,0x17,0x20,0x75,0xf4]
          vcvt2ph2uns xmm30, ymm29, ymm28

// CHECK: vcvt2ph2uns ymm30, zmm29, zmm28
// CHECK: encoding: [0x62,0x05,0x17,0x40,0x75,0xf4]
          vcvt2ph2uns ymm30, zmm29, zmm28

// CHECK: vcvt2ph2uns xmm30, xmm29, xmmword ptr [rbp + 8*r14 + 268435456]
// CHECK: encoding: [0x62,0x25,0x17,0x00,0x75,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vcvt2ph2uns xmm30, xmm29, xmmword ptr [rbp + 8*r14 + 268435456]

// CHECK: vcvt2ph2uns xmm30, xmm29, word ptr [r9]{1to8}
// CHECK: encoding: [0x62,0x45,0x17,0x10,0x75,0x31]
          vcvt2ph2uns xmm30, xmm29, word ptr [r9]{1to8}

// CHECK: vcvt2ph2uns xmm30, xmm29, xmmword ptr [rcx + 2032]
// CHECK: encoding: [0x62,0x65,0x17,0x00,0x75,0x71,0x7f]
          vcvt2ph2uns xmm30, xmm29, xmmword ptr [rcx + 2032]

// CHECK: vcvt2ph2uns xmm30, xmm29, word ptr [rdx - 256]{1to8}
// CHECK: encoding: [0x62,0x65,0x17,0x10,0x75,0x72,0x80]
          vcvt2ph2uns xmm30, xmm29, word ptr [rdx - 256]{1to8}

// CHECK: vcvt2ph2uns xmm30, ymm29, ymmword ptr [rbp + 8*r14 + 268435456]
// CHECK: encoding: [0x62,0x25,0x17,0x20,0x75,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vcvt2ph2uns xmm30, ymm29, ymmword ptr [rbp + 8*r14 + 268435456]

// CHECK: vcvt2ph2uns xmm30, ymm29, word ptr [r9]{1to16}
// CHECK: encoding: [0x62,0x45,0x17,0x30,0x75,0x31]
          vcvt2ph2uns xmm30, ymm29, word ptr [r9]{1to16}

// CHECK: vcvt2ph2uns xmm30, ymm29, ymmword ptr [rcx + 4064]
// CHECK: encoding: [0x62,0x65,0x17,0x20,0x75,0x71,0x7f]
          vcvt2ph2uns xmm30, ymm29, ymmword ptr [rcx + 4064]

// CHECK: vcvt2ph2uns xmm30, ymm29, word ptr [rdx - 256]{1to16}
// CHECK: encoding: [0x62,0x65,0x17,0x30,0x75,0x72,0x80]
          vcvt2ph2uns xmm30, ymm29, word ptr [rdx - 256]{1to16}

// CHECK: vcvt2ph2uns ymm30, zmm29, zmmword ptr [rbp + 8*r14 + 268435456]
// CHECK: encoding: [0x62,0x25,0x17,0x40,0x75,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vcvt2ph2uns ymm30, zmm29, zmmword ptr [rbp + 8*r14 + 268435456]

// CHECK: vcvt2ph2uns ymm30, zmm29, word ptr [r9]{1to32}
// CHECK: encoding: [0x62,0x45,0x17,0x50,0x75,0x31]
          vcvt2ph2uns ymm30, zmm29, word ptr [r9]{1to32}

// CHECK: vcvt2ph2uns ymm30, zmm29, zmmword ptr [rcx + 8128]
// CHECK: encoding: [0x62,0x65,0x17,0x40,0x75,0x71,0x7f]
          vcvt2ph2uns ymm30, zmm29, zmmword ptr [rcx + 8128]

// CHECK: vcvt2ph2uns ymm30, zmm29, word ptr [rdx - 256]{1to32}
// CHECK: encoding: [0x62,0x65,0x17,0x50,0x75,0x72,0x80]
          vcvt2ph2uns ymm30, zmm29, word ptr [rdx - 256]{1to32}

// CHECK: vcvtbf162bf4s xmm30, xmm29
// CHECK: encoding: [0x62,0x05,0xfe,0x08,0x76,0xf5]
          vcvtbf162bf4s xmm30, xmm29

// CHECK: vcvtbf162bf4s xmm30, ymm29
// CHECK: encoding: [0x62,0x05,0xfe,0x28,0x76,0xf5]
          vcvtbf162bf4s xmm30, ymm29

// CHECK: vcvtbf162bf4s xmm30, zmm29
// CHECK: encoding: [0x62,0x05,0xfe,0x48,0x76,0xf5]
          vcvtbf162bf4s xmm30, zmm29

// CHECK: vcvtbf162bf4s xmm30, xmmword ptr [rbp + 8*r14 + 268435456]
// CHECK: encoding: [0x62,0x25,0xfe,0x08,0x76,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vcvtbf162bf4s xmm30, xmmword ptr [rbp + 8*r14 + 268435456]

// CHECK: vcvtbf162bf4s xmm30, word ptr [r9]{1to8}
// CHECK: encoding: [0x62,0x45,0xfe,0x18,0x76,0x31]
          vcvtbf162bf4s xmm30, word ptr [r9]{1to8}

// CHECK: vcvtbf162bf4s xmm30, xmmword ptr [rcx + 2032]
// CHECK: encoding: [0x62,0x65,0xfe,0x08,0x76,0x71,0x7f]
          vcvtbf162bf4s xmm30, xmmword ptr [rcx + 2032]

// CHECK: vcvtbf162bf4s xmm30, word ptr [rdx - 256]{1to8}
// CHECK: encoding: [0x62,0x65,0xfe,0x18,0x76,0x72,0x80]
          vcvtbf162bf4s xmm30, word ptr [rdx - 256]{1to8}

// CHECK: vcvtbf162bf4s xmm30, word ptr [r9]{1to16}
// CHECK: encoding: [0x62,0x45,0xfe,0x38,0x76,0x31]
          vcvtbf162bf4s xmm30, word ptr [r9]{1to16}

// CHECK: vcvtbf162bf4s xmm30, ymmword ptr [rcx + 4064]
// CHECK: encoding: [0x62,0x65,0xfe,0x28,0x76,0x71,0x7f]
          vcvtbf162bf4s xmm30, ymmword ptr [rcx + 4064]

// CHECK: vcvtbf162bf4s xmm30, word ptr [rdx - 256]{1to16}
// CHECK: encoding: [0x62,0x65,0xfe,0x38,0x76,0x72,0x80]
          vcvtbf162bf4s xmm30, word ptr [rdx - 256]{1to16}

// CHECK: vcvtbf162bf4s xmm30, word ptr [r9]{1to32}
// CHECK: encoding: [0x62,0x45,0xfe,0x58,0x76,0x31]
          vcvtbf162bf4s xmm30, word ptr [r9]{1to32}

// CHECK: vcvtbf162bf4s xmm30, zmmword ptr [rcx + 8128]
// CHECK: encoding: [0x62,0x65,0xfe,0x48,0x76,0x71,0x7f]
          vcvtbf162bf4s xmm30, zmmword ptr [rcx + 8128]

// CHECK: vcvtbf162bf4s xmm30, word ptr [rdx - 256]{1to32}
// CHECK: encoding: [0x62,0x65,0xfe,0x58,0x76,0x72,0x80]
          vcvtbf162bf4s xmm30, word ptr [rdx - 256]{1to32}

// CHECK: vcvtbf162sns xmm30, xmm29
// CHECK: encoding: [0x62,0x05,0xfe,0x08,0x77,0xf5]
          vcvtbf162sns xmm30, xmm29

// CHECK: vcvtbf162sns xmm30, ymm29
// CHECK: encoding: [0x62,0x05,0xfe,0x28,0x77,0xf5]
          vcvtbf162sns xmm30, ymm29

// CHECK: vcvtbf162sns xmm30, zmm29
// CHECK: encoding: [0x62,0x05,0xfe,0x48,0x77,0xf5]
          vcvtbf162sns xmm30, zmm29

// CHECK: vcvtbf162sns xmm30, xmmword ptr [rbp + 8*r14 + 268435456]
// CHECK: encoding: [0x62,0x25,0xfe,0x08,0x77,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vcvtbf162sns xmm30, xmmword ptr [rbp + 8*r14 + 268435456]

// CHECK: vcvtbf162sns xmm30, word ptr [r9]{1to8}
// CHECK: encoding: [0x62,0x45,0xfe,0x18,0x77,0x31]
          vcvtbf162sns xmm30, word ptr [r9]{1to8}

// CHECK: vcvtbf162sns xmm30, xmmword ptr [rcx + 2032]
// CHECK: encoding: [0x62,0x65,0xfe,0x08,0x77,0x71,0x7f]
          vcvtbf162sns xmm30, xmmword ptr [rcx + 2032]

// CHECK: vcvtbf162sns xmm30, word ptr [rdx - 256]{1to8}
// CHECK: encoding: [0x62,0x65,0xfe,0x18,0x77,0x72,0x80]
          vcvtbf162sns xmm30, word ptr [rdx - 256]{1to8}

// CHECK: vcvtbf162sns xmm30, word ptr [r9]{1to16}
// CHECK: encoding: [0x62,0x45,0xfe,0x38,0x77,0x31]
          vcvtbf162sns xmm30, word ptr [r9]{1to16}

// CHECK: vcvtbf162sns xmm30, ymmword ptr [rcx + 4064]
// CHECK: encoding: [0x62,0x65,0xfe,0x28,0x77,0x71,0x7f]
          vcvtbf162sns xmm30, ymmword ptr [rcx + 4064]

// CHECK: vcvtbf162sns xmm30, word ptr [rdx - 256]{1to16}
// CHECK: encoding: [0x62,0x65,0xfe,0x38,0x77,0x72,0x80]
          vcvtbf162sns xmm30, word ptr [rdx - 256]{1to16}

// CHECK: vcvtbf162sns xmm30, word ptr [r9]{1to32}
// CHECK: encoding: [0x62,0x45,0xfe,0x58,0x77,0x31]
          vcvtbf162sns xmm30, word ptr [r9]{1to32}

// CHECK: vcvtbf162sns xmm30, zmmword ptr [rcx + 8128]
// CHECK: encoding: [0x62,0x65,0xfe,0x48,0x77,0x71,0x7f]
          vcvtbf162sns xmm30, zmmword ptr [rcx + 8128]

// CHECK: vcvtbf162sns xmm30, word ptr [rdx - 256]{1to32}
// CHECK: encoding: [0x62,0x65,0xfe,0x58,0x77,0x72,0x80]
          vcvtbf162sns xmm30, word ptr [rdx - 256]{1to32}

// CHECK: vcvtbf162uns xmm30, xmm29
// CHECK: encoding: [0x62,0x05,0xfe,0x08,0x75,0xf5]
          vcvtbf162uns xmm30, xmm29

// CHECK: vcvtbf162uns xmm30, ymm29
// CHECK: encoding: [0x62,0x05,0xfe,0x28,0x75,0xf5]
          vcvtbf162uns xmm30, ymm29

// CHECK: vcvtbf162uns xmm30, zmm29
// CHECK: encoding: [0x62,0x05,0xfe,0x48,0x75,0xf5]
          vcvtbf162uns xmm30, zmm29

// CHECK: vcvtbf162uns xmm30, xmmword ptr [rbp + 8*r14 + 268435456]
// CHECK: encoding: [0x62,0x25,0xfe,0x08,0x75,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vcvtbf162uns xmm30, xmmword ptr [rbp + 8*r14 + 268435456]

// CHECK: vcvtbf162uns xmm30, word ptr [r9]{1to8}
// CHECK: encoding: [0x62,0x45,0xfe,0x18,0x75,0x31]
          vcvtbf162uns xmm30, word ptr [r9]{1to8}

// CHECK: vcvtbf162uns xmm30, xmmword ptr [rcx + 2032]
// CHECK: encoding: [0x62,0x65,0xfe,0x08,0x75,0x71,0x7f]
          vcvtbf162uns xmm30, xmmword ptr [rcx + 2032]

// CHECK: vcvtbf162uns xmm30, word ptr [rdx - 256]{1to8}
// CHECK: encoding: [0x62,0x65,0xfe,0x18,0x75,0x72,0x80]
          vcvtbf162uns xmm30, word ptr [rdx - 256]{1to8}

// CHECK: vcvtbf162uns xmm30, word ptr [r9]{1to16}
// CHECK: encoding: [0x62,0x45,0xfe,0x38,0x75,0x31]
          vcvtbf162uns xmm30, word ptr [r9]{1to16}

// CHECK: vcvtbf162uns xmm30, ymmword ptr [rcx + 4064]
// CHECK: encoding: [0x62,0x65,0xfe,0x28,0x75,0x71,0x7f]
          vcvtbf162uns xmm30, ymmword ptr [rcx + 4064]

// CHECK: vcvtbf162uns xmm30, word ptr [rdx - 256]{1to16}
// CHECK: encoding: [0x62,0x65,0xfe,0x38,0x75,0x72,0x80]
          vcvtbf162uns xmm30, word ptr [rdx - 256]{1to16}

// CHECK: vcvtbf162uns xmm30, word ptr [r9]{1to32}
// CHECK: encoding: [0x62,0x45,0xfe,0x58,0x75,0x31]
          vcvtbf162uns xmm30, word ptr [r9]{1to32}

// CHECK: vcvtbf162uns xmm30, zmmword ptr [rcx + 8128]
// CHECK: encoding: [0x62,0x65,0xfe,0x48,0x75,0x71,0x7f]
          vcvtbf162uns xmm30, zmmword ptr [rcx + 8128]

// CHECK: vcvtbf162uns xmm30, word ptr [rdx - 256]{1to32}
// CHECK: encoding: [0x62,0x65,0xfe,0x58,0x75,0x72,0x80]
          vcvtbf162uns xmm30, word ptr [rdx - 256]{1to32}

// CHECK: vcvtbiasbf162bf4s xmm30, xmm29, xmm28
// CHECK: encoding: [0x62,0x05,0x94,0x00,0x76,0xf4]
          vcvtbiasbf162bf4s xmm30, xmm29, xmm28

// CHECK: vcvtbiasbf162bf4s xmm30, ymm29, ymm28
// CHECK: encoding: [0x62,0x05,0x94,0x20,0x76,0xf4]
          vcvtbiasbf162bf4s xmm30, ymm29, ymm28

// CHECK: vcvtbiasbf162bf4s xmm30, zmm29, zmm28
// CHECK: encoding: [0x62,0x05,0x94,0x40,0x76,0xf4]
          vcvtbiasbf162bf4s xmm30, zmm29, zmm28

// CHECK: vcvtbiasbf162bf4s xmm30, xmm29, xmmword ptr [rbp + 8*r14 + 268435456]
// CHECK: encoding: [0x62,0x25,0x94,0x00,0x76,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vcvtbiasbf162bf4s xmm30, xmm29, xmmword ptr [rbp + 8*r14 + 268435456]

// CHECK: vcvtbiasbf162bf4s xmm30, xmm29, word ptr [r9]{1to8}
// CHECK: encoding: [0x62,0x45,0x94,0x10,0x76,0x31]
          vcvtbiasbf162bf4s xmm30, xmm29, word ptr [r9]{1to8}

// CHECK: vcvtbiasbf162bf4s xmm30, xmm29, xmmword ptr [rcx + 2032]
// CHECK: encoding: [0x62,0x65,0x94,0x00,0x76,0x71,0x7f]
          vcvtbiasbf162bf4s xmm30, xmm29, xmmword ptr [rcx + 2032]

// CHECK: vcvtbiasbf162bf4s xmm30, xmm29, word ptr [rdx - 256]{1to8}
// CHECK: encoding: [0x62,0x65,0x94,0x10,0x76,0x72,0x80]
          vcvtbiasbf162bf4s xmm30, xmm29, word ptr [rdx - 256]{1to8}

// CHECK: vcvtbiasbf162bf4s xmm30, ymm29, ymmword ptr [rbp + 8*r14 + 268435456]
// CHECK: encoding: [0x62,0x25,0x94,0x20,0x76,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vcvtbiasbf162bf4s xmm30, ymm29, ymmword ptr [rbp + 8*r14 + 268435456]

// CHECK: vcvtbiasbf162bf4s xmm30, ymm29, word ptr [r9]{1to16}
// CHECK: encoding: [0x62,0x45,0x94,0x30,0x76,0x31]
          vcvtbiasbf162bf4s xmm30, ymm29, word ptr [r9]{1to16}

// CHECK: vcvtbiasbf162bf4s xmm30, ymm29, ymmword ptr [rcx + 4064]
// CHECK: encoding: [0x62,0x65,0x94,0x20,0x76,0x71,0x7f]
          vcvtbiasbf162bf4s xmm30, ymm29, ymmword ptr [rcx + 4064]

// CHECK: vcvtbiasbf162bf4s xmm30, ymm29, word ptr [rdx - 256]{1to16}
// CHECK: encoding: [0x62,0x65,0x94,0x30,0x76,0x72,0x80]
          vcvtbiasbf162bf4s xmm30, ymm29, word ptr [rdx - 256]{1to16}

// CHECK: vcvtbiasbf162bf4s xmm30, zmm29, zmmword ptr [rbp + 8*r14 + 268435456]
// CHECK: encoding: [0x62,0x25,0x94,0x40,0x76,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vcvtbiasbf162bf4s xmm30, zmm29, zmmword ptr [rbp + 8*r14 + 268435456]

// CHECK: vcvtbiasbf162bf4s xmm30, zmm29, word ptr [r9]{1to32}
// CHECK: encoding: [0x62,0x45,0x94,0x50,0x76,0x31]
          vcvtbiasbf162bf4s xmm30, zmm29, word ptr [r9]{1to32}

// CHECK: vcvtbiasbf162bf4s xmm30, zmm29, zmmword ptr [rcx + 8128]
// CHECK: encoding: [0x62,0x65,0x94,0x40,0x76,0x71,0x7f]
          vcvtbiasbf162bf4s xmm30, zmm29, zmmword ptr [rcx + 8128]

// CHECK: vcvtbiasbf162bf4s xmm30, zmm29, word ptr [rdx - 256]{1to32}
// CHECK: encoding: [0x62,0x65,0x94,0x50,0x76,0x72,0x80]
          vcvtbiasbf162bf4s xmm30, zmm29, word ptr [rdx - 256]{1to32}

// CHECK: vcvtbiasph2bf4s xmm30, xmm29, xmm28
// CHECK: encoding: [0x62,0x05,0x14,0x00,0x76,0xf4]
          vcvtbiasph2bf4s xmm30, xmm29, xmm28

// CHECK: vcvtbiasph2bf4s xmm30, ymm29, ymm28
// CHECK: encoding: [0x62,0x05,0x14,0x20,0x76,0xf4]
          vcvtbiasph2bf4s xmm30, ymm29, ymm28

// CHECK: vcvtbiasph2bf4s xmm30, zmm29, zmm28
// CHECK: encoding: [0x62,0x05,0x14,0x40,0x76,0xf4]
          vcvtbiasph2bf4s xmm30, zmm29, zmm28

// CHECK: vcvtbiasph2bf4s xmm30, xmm29, xmmword ptr [rbp + 8*r14 + 268435456]
// CHECK: encoding: [0x62,0x25,0x14,0x00,0x76,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vcvtbiasph2bf4s xmm30, xmm29, xmmword ptr [rbp + 8*r14 + 268435456]

// CHECK: vcvtbiasph2bf4s xmm30, xmm29, word ptr [r9]{1to8}
// CHECK: encoding: [0x62,0x45,0x14,0x10,0x76,0x31]
          vcvtbiasph2bf4s xmm30, xmm29, word ptr [r9]{1to8}

// CHECK: vcvtbiasph2bf4s xmm30, xmm29, xmmword ptr [rcx + 2032]
// CHECK: encoding: [0x62,0x65,0x14,0x00,0x76,0x71,0x7f]
          vcvtbiasph2bf4s xmm30, xmm29, xmmword ptr [rcx + 2032]

// CHECK: vcvtbiasph2bf4s xmm30, xmm29, word ptr [rdx - 256]{1to8}
// CHECK: encoding: [0x62,0x65,0x14,0x10,0x76,0x72,0x80]
          vcvtbiasph2bf4s xmm30, xmm29, word ptr [rdx - 256]{1to8}

// CHECK: vcvtbiasph2bf4s xmm30, ymm29, ymmword ptr [rbp + 8*r14 + 268435456]
// CHECK: encoding: [0x62,0x25,0x14,0x20,0x76,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vcvtbiasph2bf4s xmm30, ymm29, ymmword ptr [rbp + 8*r14 + 268435456]

// CHECK: vcvtbiasph2bf4s xmm30, ymm29, word ptr [r9]{1to16}
// CHECK: encoding: [0x62,0x45,0x14,0x30,0x76,0x31]
          vcvtbiasph2bf4s xmm30, ymm29, word ptr [r9]{1to16}

// CHECK: vcvtbiasph2bf4s xmm30, ymm29, ymmword ptr [rcx + 4064]
// CHECK: encoding: [0x62,0x65,0x14,0x20,0x76,0x71,0x7f]
          vcvtbiasph2bf4s xmm30, ymm29, ymmword ptr [rcx + 4064]

// CHECK: vcvtbiasph2bf4s xmm30, ymm29, word ptr [rdx - 256]{1to16}
// CHECK: encoding: [0x62,0x65,0x14,0x30,0x76,0x72,0x80]
          vcvtbiasph2bf4s xmm30, ymm29, word ptr [rdx - 256]{1to16}

// CHECK: vcvtbiasph2bf4s xmm30, zmm29, zmmword ptr [rbp + 8*r14 + 268435456]
// CHECK: encoding: [0x62,0x25,0x14,0x40,0x76,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vcvtbiasph2bf4s xmm30, zmm29, zmmword ptr [rbp + 8*r14 + 268435456]

// CHECK: vcvtbiasph2bf4s xmm30, zmm29, word ptr [r9]{1to32}
// CHECK: encoding: [0x62,0x45,0x14,0x50,0x76,0x31]
          vcvtbiasph2bf4s xmm30, zmm29, word ptr [r9]{1to32}

// CHECK: vcvtbiasph2bf4s xmm30, zmm29, zmmword ptr [rcx + 8128]
// CHECK: encoding: [0x62,0x65,0x14,0x40,0x76,0x71,0x7f]
          vcvtbiasph2bf4s xmm30, zmm29, zmmword ptr [rcx + 8128]

// CHECK: vcvtbiasph2bf4s xmm30, zmm29, word ptr [rdx - 256]{1to32}
// CHECK: encoding: [0x62,0x65,0x14,0x50,0x76,0x72,0x80]
          vcvtbiasph2bf4s xmm30, zmm29, word ptr [rdx - 256]{1to32}

// CHECK: vcvtph2bf4s xmm30, xmm29
// CHECK: encoding: [0x62,0x05,0x7e,0x08,0x76,0xf5]
          vcvtph2bf4s xmm30, xmm29

// CHECK: vcvtph2bf4s xmm30, ymm29
// CHECK: encoding: [0x62,0x05,0x7e,0x28,0x76,0xf5]
          vcvtph2bf4s xmm30, ymm29

// CHECK: vcvtph2bf4s xmm30, zmm29
// CHECK: encoding: [0x62,0x05,0x7e,0x48,0x76,0xf5]
          vcvtph2bf4s xmm30, zmm29

// CHECK: vcvtph2bf4s xmm30, xmmword ptr [rbp + 8*r14 + 268435456]
// CHECK: encoding: [0x62,0x25,0x7e,0x08,0x76,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vcvtph2bf4s xmm30, xmmword ptr [rbp + 8*r14 + 268435456]

// CHECK: vcvtph2bf4s xmm30, word ptr [r9]{1to8}
// CHECK: encoding: [0x62,0x45,0x7e,0x18,0x76,0x31]
          vcvtph2bf4s xmm30, word ptr [r9]{1to8}

// CHECK: vcvtph2bf4s xmm30, xmmword ptr [rcx + 2032]
// CHECK: encoding: [0x62,0x65,0x7e,0x08,0x76,0x71,0x7f]
          vcvtph2bf4s xmm30, xmmword ptr [rcx + 2032]

// CHECK: vcvtph2bf4s xmm30, word ptr [rdx - 256]{1to8}
// CHECK: encoding: [0x62,0x65,0x7e,0x18,0x76,0x72,0x80]
          vcvtph2bf4s xmm30, word ptr [rdx - 256]{1to8}

// CHECK: vcvtph2bf4s xmm30, word ptr [r9]{1to16}
// CHECK: encoding: [0x62,0x45,0x7e,0x38,0x76,0x31]
          vcvtph2bf4s xmm30, word ptr [r9]{1to16}

// CHECK: vcvtph2bf4s xmm30, ymmword ptr [rcx + 4064]
// CHECK: encoding: [0x62,0x65,0x7e,0x28,0x76,0x71,0x7f]
          vcvtph2bf4s xmm30, ymmword ptr [rcx + 4064]

// CHECK: vcvtph2bf4s xmm30, word ptr [rdx - 256]{1to16}
// CHECK: encoding: [0x62,0x65,0x7e,0x38,0x76,0x72,0x80]
          vcvtph2bf4s xmm30, word ptr [rdx - 256]{1to16}

// CHECK: vcvtph2bf4s xmm30, word ptr [r9]{1to32}
// CHECK: encoding: [0x62,0x45,0x7e,0x58,0x76,0x31]
          vcvtph2bf4s xmm30, word ptr [r9]{1to32}

// CHECK: vcvtph2bf4s xmm30, zmmword ptr [rcx + 8128]
// CHECK: encoding: [0x62,0x65,0x7e,0x48,0x76,0x71,0x7f]
          vcvtph2bf4s xmm30, zmmword ptr [rcx + 8128]

// CHECK: vcvtph2bf4s xmm30, word ptr [rdx - 256]{1to32}
// CHECK: encoding: [0x62,0x65,0x7e,0x58,0x76,0x72,0x80]
          vcvtph2bf4s xmm30, word ptr [rdx - 256]{1to32}

// CHECK: vcvtph2sns xmm30, xmm29
// CHECK: encoding: [0x62,0x05,0x7e,0x08,0x77,0xf5]
          vcvtph2sns xmm30, xmm29

// CHECK: vcvtph2sns xmm30, ymm29
// CHECK: encoding: [0x62,0x05,0x7e,0x28,0x77,0xf5]
          vcvtph2sns xmm30, ymm29

// CHECK: vcvtph2sns xmm30, zmm29
// CHECK: encoding: [0x62,0x05,0x7e,0x48,0x77,0xf5]
          vcvtph2sns xmm30, zmm29

// CHECK: vcvtph2sns xmm30, xmmword ptr [rbp + 8*r14 + 268435456]
// CHECK: encoding: [0x62,0x25,0x7e,0x08,0x77,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vcvtph2sns xmm30, xmmword ptr [rbp + 8*r14 + 268435456]

// CHECK: vcvtph2sns xmm30, word ptr [r9]{1to8}
// CHECK: encoding: [0x62,0x45,0x7e,0x18,0x77,0x31]
          vcvtph2sns xmm30, word ptr [r9]{1to8}

// CHECK: vcvtph2sns xmm30, xmmword ptr [rcx + 2032]
// CHECK: encoding: [0x62,0x65,0x7e,0x08,0x77,0x71,0x7f]
          vcvtph2sns xmm30, xmmword ptr [rcx + 2032]

// CHECK: vcvtph2sns xmm30, word ptr [rdx - 256]{1to8}
// CHECK: encoding: [0x62,0x65,0x7e,0x18,0x77,0x72,0x80]
          vcvtph2sns xmm30, word ptr [rdx - 256]{1to8}

// CHECK: vcvtph2sns xmm30, word ptr [r9]{1to16}
// CHECK: encoding: [0x62,0x45,0x7e,0x38,0x77,0x31]
          vcvtph2sns xmm30, word ptr [r9]{1to16}

// CHECK: vcvtph2sns xmm30, ymmword ptr [rcx + 4064]
// CHECK: encoding: [0x62,0x65,0x7e,0x28,0x77,0x71,0x7f]
          vcvtph2sns xmm30, ymmword ptr [rcx + 4064]

// CHECK: vcvtph2sns xmm30, word ptr [rdx - 256]{1to16}
// CHECK: encoding: [0x62,0x65,0x7e,0x38,0x77,0x72,0x80]
          vcvtph2sns xmm30, word ptr [rdx - 256]{1to16}

// CHECK: vcvtph2sns xmm30, word ptr [r9]{1to32}
// CHECK: encoding: [0x62,0x45,0x7e,0x58,0x77,0x31]
          vcvtph2sns xmm30, word ptr [r9]{1to32}

// CHECK: vcvtph2sns xmm30, zmmword ptr [rcx + 8128]
// CHECK: encoding: [0x62,0x65,0x7e,0x48,0x77,0x71,0x7f]
          vcvtph2sns xmm30, zmmword ptr [rcx + 8128]

// CHECK: vcvtph2sns xmm30, word ptr [rdx - 256]{1to32}
// CHECK: encoding: [0x62,0x65,0x7e,0x58,0x77,0x72,0x80]
          vcvtph2sns xmm30, word ptr [rdx - 256]{1to32}

// CHECK: vcvtph2uns xmm30, xmm29
// CHECK: encoding: [0x62,0x05,0x7e,0x08,0x75,0xf5]
          vcvtph2uns xmm30, xmm29

// CHECK: vcvtph2uns xmm30, ymm29
// CHECK: encoding: [0x62,0x05,0x7e,0x28,0x75,0xf5]
          vcvtph2uns xmm30, ymm29

// CHECK: vcvtph2uns xmm30, zmm29
// CHECK: encoding: [0x62,0x05,0x7e,0x48,0x75,0xf5]
          vcvtph2uns xmm30, zmm29

// CHECK: vcvtph2uns xmm30, xmmword ptr [rbp + 8*r14 + 268435456]
// CHECK: encoding: [0x62,0x25,0x7e,0x08,0x75,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vcvtph2uns xmm30, xmmword ptr [rbp + 8*r14 + 268435456]

// CHECK: vcvtph2uns xmm30, word ptr [r9]{1to8}
// CHECK: encoding: [0x62,0x45,0x7e,0x18,0x75,0x31]
          vcvtph2uns xmm30, word ptr [r9]{1to8}

// CHECK: vcvtph2uns xmm30, xmmword ptr [rcx + 2032]
// CHECK: encoding: [0x62,0x65,0x7e,0x08,0x75,0x71,0x7f]
          vcvtph2uns xmm30, xmmword ptr [rcx + 2032]

// CHECK: vcvtph2uns xmm30, word ptr [rdx - 256]{1to8}
// CHECK: encoding: [0x62,0x65,0x7e,0x18,0x75,0x72,0x80]
          vcvtph2uns xmm30, word ptr [rdx - 256]{1to8}

// CHECK: vcvtph2uns xmm30, word ptr [r9]{1to16}
// CHECK: encoding: [0x62,0x45,0x7e,0x38,0x75,0x31]
          vcvtph2uns xmm30, word ptr [r9]{1to16}

// CHECK: vcvtph2uns xmm30, ymmword ptr [rcx + 4064]
// CHECK: encoding: [0x62,0x65,0x7e,0x28,0x75,0x71,0x7f]
          vcvtph2uns xmm30, ymmword ptr [rcx + 4064]

// CHECK: vcvtph2uns xmm30, word ptr [rdx - 256]{1to16}
// CHECK: encoding: [0x62,0x65,0x7e,0x38,0x75,0x72,0x80]
          vcvtph2uns xmm30, word ptr [rdx - 256]{1to16}

// CHECK: vcvtph2uns xmm30, word ptr [r9]{1to32}
// CHECK: encoding: [0x62,0x45,0x7e,0x58,0x75,0x31]
          vcvtph2uns xmm30, word ptr [r9]{1to32}

// CHECK: vcvtph2uns xmm30, zmmword ptr [rcx + 8128]
// CHECK: encoding: [0x62,0x65,0x7e,0x48,0x75,0x71,0x7f]
          vcvtph2uns xmm30, zmmword ptr [rcx + 8128]

// CHECK: vcvtph2uns xmm30, word ptr [rdx - 256]{1to32}
// CHECK: encoding: [0x62,0x65,0x7e,0x58,0x75,0x72,0x80]
          vcvtph2uns xmm30, word ptr [rdx - 256]{1to32}

// The x/y/z suffix is optional where the operands imply the vector length.

// CHECK: vcvtbf162bf4s xmm30, xmm29
// CHECK: encoding: [0x62,0x05,0xfe,0x08,0x76,0xf5]
          vcvtbf162bf4sx xmm30, xmm29

// CHECK: vcvtbf162bf4s xmm30, ymm29
// CHECK: encoding: [0x62,0x05,0xfe,0x28,0x76,0xf5]
          vcvtbf162bf4sy xmm30, ymm29

// CHECK: vcvtbf162bf4s xmm30, zmm29
// CHECK: encoding: [0x62,0x05,0xfe,0x48,0x76,0xf5]
          vcvtbf162bf4sz xmm30, zmm29

// CHECK: vcvtbf162bf4s xmm30, xmmword ptr [rbp + 8*r14 + 268435456]
// CHECK: encoding: [0x62,0x25,0xfe,0x08,0x76,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vcvtbf162bf4sx xmm30, xmmword ptr [rbp + 8*r14 + 268435456]

// CHECK: vcvtbf162bf4s xmm30, ymmword ptr [rcx + 4064]
// CHECK: encoding: [0x62,0x65,0xfe,0x28,0x76,0x71,0x7f]
          vcvtbf162bf4sy xmm30, ymmword ptr [rcx + 4064]

// CHECK: vcvtbf162bf4s xmm30, zmmword ptr [rcx + 8128]
// CHECK: encoding: [0x62,0x65,0xfe,0x48,0x76,0x71,0x7f]
          vcvtbf162bf4sz xmm30, zmmword ptr [rcx + 8128]

// CHECK: vcvtbf162sns xmm30, xmm29
// CHECK: encoding: [0x62,0x05,0xfe,0x08,0x77,0xf5]
          vcvtbf162snsx xmm30, xmm29

// CHECK: vcvtbf162sns xmm30, ymm29
// CHECK: encoding: [0x62,0x05,0xfe,0x28,0x77,0xf5]
          vcvtbf162snsy xmm30, ymm29

// CHECK: vcvtbf162sns xmm30, zmm29
// CHECK: encoding: [0x62,0x05,0xfe,0x48,0x77,0xf5]
          vcvtbf162snsz xmm30, zmm29

// CHECK: vcvtbf162sns xmm30, xmmword ptr [rbp + 8*r14 + 268435456]
// CHECK: encoding: [0x62,0x25,0xfe,0x08,0x77,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vcvtbf162snsx xmm30, xmmword ptr [rbp + 8*r14 + 268435456]

// CHECK: vcvtbf162sns xmm30, ymmword ptr [rcx + 4064]
// CHECK: encoding: [0x62,0x65,0xfe,0x28,0x77,0x71,0x7f]
          vcvtbf162snsy xmm30, ymmword ptr [rcx + 4064]

// CHECK: vcvtbf162sns xmm30, zmmword ptr [rcx + 8128]
// CHECK: encoding: [0x62,0x65,0xfe,0x48,0x77,0x71,0x7f]
          vcvtbf162snsz xmm30, zmmword ptr [rcx + 8128]

// CHECK: vcvtbf162uns xmm30, xmm29
// CHECK: encoding: [0x62,0x05,0xfe,0x08,0x75,0xf5]
          vcvtbf162unsx xmm30, xmm29

// CHECK: vcvtbf162uns xmm30, ymm29
// CHECK: encoding: [0x62,0x05,0xfe,0x28,0x75,0xf5]
          vcvtbf162unsy xmm30, ymm29

// CHECK: vcvtbf162uns xmm30, zmm29
// CHECK: encoding: [0x62,0x05,0xfe,0x48,0x75,0xf5]
          vcvtbf162unsz xmm30, zmm29

// CHECK: vcvtbf162uns xmm30, xmmword ptr [rbp + 8*r14 + 268435456]
// CHECK: encoding: [0x62,0x25,0xfe,0x08,0x75,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vcvtbf162unsx xmm30, xmmword ptr [rbp + 8*r14 + 268435456]

// CHECK: vcvtbf162uns xmm30, ymmword ptr [rcx + 4064]
// CHECK: encoding: [0x62,0x65,0xfe,0x28,0x75,0x71,0x7f]
          vcvtbf162unsy xmm30, ymmword ptr [rcx + 4064]

// CHECK: vcvtbf162uns xmm30, zmmword ptr [rcx + 8128]
// CHECK: encoding: [0x62,0x65,0xfe,0x48,0x75,0x71,0x7f]
          vcvtbf162unsz xmm30, zmmword ptr [rcx + 8128]

// CHECK: vcvtph2bf4s xmm30, xmm29
// CHECK: encoding: [0x62,0x05,0x7e,0x08,0x76,0xf5]
          vcvtph2bf4sx xmm30, xmm29

// CHECK: vcvtph2bf4s xmm30, ymm29
// CHECK: encoding: [0x62,0x05,0x7e,0x28,0x76,0xf5]
          vcvtph2bf4sy xmm30, ymm29

// CHECK: vcvtph2bf4s xmm30, zmm29
// CHECK: encoding: [0x62,0x05,0x7e,0x48,0x76,0xf5]
          vcvtph2bf4sz xmm30, zmm29

// CHECK: vcvtph2bf4s xmm30, xmmword ptr [rbp + 8*r14 + 268435456]
// CHECK: encoding: [0x62,0x25,0x7e,0x08,0x76,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vcvtph2bf4sx xmm30, xmmword ptr [rbp + 8*r14 + 268435456]

// CHECK: vcvtph2bf4s xmm30, ymmword ptr [rcx + 4064]
// CHECK: encoding: [0x62,0x65,0x7e,0x28,0x76,0x71,0x7f]
          vcvtph2bf4sy xmm30, ymmword ptr [rcx + 4064]

// CHECK: vcvtph2bf4s xmm30, zmmword ptr [rcx + 8128]
// CHECK: encoding: [0x62,0x65,0x7e,0x48,0x76,0x71,0x7f]
          vcvtph2bf4sz xmm30, zmmword ptr [rcx + 8128]

// CHECK: vcvtph2sns xmm30, xmm29
// CHECK: encoding: [0x62,0x05,0x7e,0x08,0x77,0xf5]
          vcvtph2snsx xmm30, xmm29

// CHECK: vcvtph2sns xmm30, ymm29
// CHECK: encoding: [0x62,0x05,0x7e,0x28,0x77,0xf5]
          vcvtph2snsy xmm30, ymm29

// CHECK: vcvtph2sns xmm30, zmm29
// CHECK: encoding: [0x62,0x05,0x7e,0x48,0x77,0xf5]
          vcvtph2snsz xmm30, zmm29

// CHECK: vcvtph2sns xmm30, xmmword ptr [rbp + 8*r14 + 268435456]
// CHECK: encoding: [0x62,0x25,0x7e,0x08,0x77,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vcvtph2snsx xmm30, xmmword ptr [rbp + 8*r14 + 268435456]

// CHECK: vcvtph2sns xmm30, ymmword ptr [rcx + 4064]
// CHECK: encoding: [0x62,0x65,0x7e,0x28,0x77,0x71,0x7f]
          vcvtph2snsy xmm30, ymmword ptr [rcx + 4064]

// CHECK: vcvtph2sns xmm30, zmmword ptr [rcx + 8128]
// CHECK: encoding: [0x62,0x65,0x7e,0x48,0x77,0x71,0x7f]
          vcvtph2snsz xmm30, zmmword ptr [rcx + 8128]

// CHECK: vcvtph2uns xmm30, xmm29
// CHECK: encoding: [0x62,0x05,0x7e,0x08,0x75,0xf5]
          vcvtph2unsx xmm30, xmm29

// CHECK: vcvtph2uns xmm30, ymm29
// CHECK: encoding: [0x62,0x05,0x7e,0x28,0x75,0xf5]
          vcvtph2unsy xmm30, ymm29

// CHECK: vcvtph2uns xmm30, zmm29
// CHECK: encoding: [0x62,0x05,0x7e,0x48,0x75,0xf5]
          vcvtph2unsz xmm30, zmm29

// CHECK: vcvtph2uns xmm30, xmmword ptr [rbp + 8*r14 + 268435456]
// CHECK: encoding: [0x62,0x25,0x7e,0x08,0x75,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vcvtph2unsx xmm30, xmmword ptr [rbp + 8*r14 + 268435456]

// CHECK: vcvtph2uns xmm30, ymmword ptr [rcx + 4064]
// CHECK: encoding: [0x62,0x65,0x7e,0x28,0x75,0x71,0x7f]
          vcvtph2unsy xmm30, ymmword ptr [rcx + 4064]

// CHECK: vcvtph2uns xmm30, zmmword ptr [rcx + 8128]
// CHECK: encoding: [0x62,0x65,0x7e,0x48,0x75,0x71,0x7f]
          vcvtph2unsz xmm30, zmmword ptr [rcx + 8128]
