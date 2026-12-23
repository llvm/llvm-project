// RUN: llvm-mc -triple i386 -mattr=+avx10.3 -x86-asm-syntax=intel -output-asm-variant=1 --show-encoding %s | FileCheck %s

// CHECK: vcvt2bf162bf4s xmm6, xmm5, xmm4
// CHECK: encoding: [0x62,0xf5,0xd7,0x08,0x76,0xf4]
          vcvt2bf162bf4s xmm6, xmm5, xmm4

// CHECK: vcvt2bf162bf4s xmm6, ymm5, ymm4
// CHECK: encoding: [0x62,0xf5,0xd7,0x28,0x76,0xf4]
          vcvt2bf162bf4s xmm6, ymm5, ymm4

// CHECK: vcvt2bf162bf4s ymm6, zmm5, zmm4
// CHECK: encoding: [0x62,0xf5,0xd7,0x48,0x76,0xf4]
          vcvt2bf162bf4s ymm6, zmm5, zmm4

// CHECK: vcvt2bf162bf4s xmm6, xmm5, xmmword ptr [esp + 8*esi + 268435456]
// CHECK: encoding: [0x62,0xf5,0xd7,0x08,0x76,0xb4,0xf4,0x00,0x00,0x00,0x10]
          vcvt2bf162bf4s xmm6, xmm5, xmmword ptr [esp + 8*esi + 268435456]

// CHECK: vcvt2bf162bf4s xmm6, xmm5, word ptr [ecx]{1to8}
// CHECK: encoding: [0x62,0xf5,0xd7,0x18,0x76,0x31]
          vcvt2bf162bf4s xmm6, xmm5, word ptr [ecx]{1to8}

// CHECK: vcvt2bf162bf4s xmm6, xmm5, xmmword ptr [ecx + 2032]
// CHECK: encoding: [0x62,0xf5,0xd7,0x08,0x76,0x71,0x7f]
          vcvt2bf162bf4s xmm6, xmm5, xmmword ptr [ecx + 2032]

// CHECK: vcvt2bf162bf4s xmm6, xmm5, word ptr [edx - 256]{1to8}
// CHECK: encoding: [0x62,0xf5,0xd7,0x18,0x76,0x72,0x80]
          vcvt2bf162bf4s xmm6, xmm5, word ptr [edx - 256]{1to8}

// CHECK: vcvt2bf162bf4s xmm6, ymm5, ymmword ptr [esp + 8*esi + 268435456]
// CHECK: encoding: [0x62,0xf5,0xd7,0x28,0x76,0xb4,0xf4,0x00,0x00,0x00,0x10]
          vcvt2bf162bf4s xmm6, ymm5, ymmword ptr [esp + 8*esi + 268435456]

// CHECK: vcvt2bf162bf4s xmm6, ymm5, word ptr [ecx]{1to16}
// CHECK: encoding: [0x62,0xf5,0xd7,0x38,0x76,0x31]
          vcvt2bf162bf4s xmm6, ymm5, word ptr [ecx]{1to16}

// CHECK: vcvt2bf162bf4s xmm6, ymm5, ymmword ptr [ecx + 4064]
// CHECK: encoding: [0x62,0xf5,0xd7,0x28,0x76,0x71,0x7f]
          vcvt2bf162bf4s xmm6, ymm5, ymmword ptr [ecx + 4064]

// CHECK: vcvt2bf162bf4s xmm6, ymm5, word ptr [edx - 256]{1to16}
// CHECK: encoding: [0x62,0xf5,0xd7,0x38,0x76,0x72,0x80]
          vcvt2bf162bf4s xmm6, ymm5, word ptr [edx - 256]{1to16}

// CHECK: vcvt2bf162bf4s ymm6, zmm5, zmmword ptr [esp + 8*esi + 268435456]
// CHECK: encoding: [0x62,0xf5,0xd7,0x48,0x76,0xb4,0xf4,0x00,0x00,0x00,0x10]
          vcvt2bf162bf4s ymm6, zmm5, zmmword ptr [esp + 8*esi + 268435456]

// CHECK: vcvt2bf162bf4s ymm6, zmm5, word ptr [ecx]{1to32}
// CHECK: encoding: [0x62,0xf5,0xd7,0x58,0x76,0x31]
          vcvt2bf162bf4s ymm6, zmm5, word ptr [ecx]{1to32}

// CHECK: vcvt2bf162bf4s ymm6, zmm5, zmmword ptr [ecx + 8128]
// CHECK: encoding: [0x62,0xf5,0xd7,0x48,0x76,0x71,0x7f]
          vcvt2bf162bf4s ymm6, zmm5, zmmword ptr [ecx + 8128]

// CHECK: vcvt2bf162bf4s ymm6, zmm5, word ptr [edx - 256]{1to32}
// CHECK: encoding: [0x62,0xf5,0xd7,0x58,0x76,0x72,0x80]
          vcvt2bf162bf4s ymm6, zmm5, word ptr [edx - 256]{1to32}

// CHECK: vcvt2bf162sns xmm6, xmm5, xmm4
// CHECK: encoding: [0x62,0xf5,0xd7,0x08,0x77,0xf4]
          vcvt2bf162sns xmm6, xmm5, xmm4

// CHECK: vcvt2bf162sns xmm6, ymm5, ymm4
// CHECK: encoding: [0x62,0xf5,0xd7,0x28,0x77,0xf4]
          vcvt2bf162sns xmm6, ymm5, ymm4

// CHECK: vcvt2bf162sns ymm6, zmm5, zmm4
// CHECK: encoding: [0x62,0xf5,0xd7,0x48,0x77,0xf4]
          vcvt2bf162sns ymm6, zmm5, zmm4

// CHECK: vcvt2bf162sns xmm6, xmm5, xmmword ptr [esp + 8*esi + 268435456]
// CHECK: encoding: [0x62,0xf5,0xd7,0x08,0x77,0xb4,0xf4,0x00,0x00,0x00,0x10]
          vcvt2bf162sns xmm6, xmm5, xmmword ptr [esp + 8*esi + 268435456]

// CHECK: vcvt2bf162sns xmm6, xmm5, word ptr [ecx]{1to8}
// CHECK: encoding: [0x62,0xf5,0xd7,0x18,0x77,0x31]
          vcvt2bf162sns xmm6, xmm5, word ptr [ecx]{1to8}

// CHECK: vcvt2bf162sns xmm6, xmm5, xmmword ptr [ecx + 2032]
// CHECK: encoding: [0x62,0xf5,0xd7,0x08,0x77,0x71,0x7f]
          vcvt2bf162sns xmm6, xmm5, xmmword ptr [ecx + 2032]

// CHECK: vcvt2bf162sns xmm6, xmm5, word ptr [edx - 256]{1to8}
// CHECK: encoding: [0x62,0xf5,0xd7,0x18,0x77,0x72,0x80]
          vcvt2bf162sns xmm6, xmm5, word ptr [edx - 256]{1to8}

// CHECK: vcvt2bf162sns xmm6, ymm5, ymmword ptr [esp + 8*esi + 268435456]
// CHECK: encoding: [0x62,0xf5,0xd7,0x28,0x77,0xb4,0xf4,0x00,0x00,0x00,0x10]
          vcvt2bf162sns xmm6, ymm5, ymmword ptr [esp + 8*esi + 268435456]

// CHECK: vcvt2bf162sns xmm6, ymm5, word ptr [ecx]{1to16}
// CHECK: encoding: [0x62,0xf5,0xd7,0x38,0x77,0x31]
          vcvt2bf162sns xmm6, ymm5, word ptr [ecx]{1to16}

// CHECK: vcvt2bf162sns xmm6, ymm5, ymmword ptr [ecx + 4064]
// CHECK: encoding: [0x62,0xf5,0xd7,0x28,0x77,0x71,0x7f]
          vcvt2bf162sns xmm6, ymm5, ymmword ptr [ecx + 4064]

// CHECK: vcvt2bf162sns xmm6, ymm5, word ptr [edx - 256]{1to16}
// CHECK: encoding: [0x62,0xf5,0xd7,0x38,0x77,0x72,0x80]
          vcvt2bf162sns xmm6, ymm5, word ptr [edx - 256]{1to16}

// CHECK: vcvt2bf162sns ymm6, zmm5, zmmword ptr [esp + 8*esi + 268435456]
// CHECK: encoding: [0x62,0xf5,0xd7,0x48,0x77,0xb4,0xf4,0x00,0x00,0x00,0x10]
          vcvt2bf162sns ymm6, zmm5, zmmword ptr [esp + 8*esi + 268435456]

// CHECK: vcvt2bf162sns ymm6, zmm5, word ptr [ecx]{1to32}
// CHECK: encoding: [0x62,0xf5,0xd7,0x58,0x77,0x31]
          vcvt2bf162sns ymm6, zmm5, word ptr [ecx]{1to32}

// CHECK: vcvt2bf162sns ymm6, zmm5, zmmword ptr [ecx + 8128]
// CHECK: encoding: [0x62,0xf5,0xd7,0x48,0x77,0x71,0x7f]
          vcvt2bf162sns ymm6, zmm5, zmmword ptr [ecx + 8128]

// CHECK: vcvt2bf162sns ymm6, zmm5, word ptr [edx - 256]{1to32}
// CHECK: encoding: [0x62,0xf5,0xd7,0x58,0x77,0x72,0x80]
          vcvt2bf162sns ymm6, zmm5, word ptr [edx - 256]{1to32}

// CHECK: vcvt2bf162uns xmm6, xmm5, xmm4
// CHECK: encoding: [0x62,0xf5,0xd7,0x08,0x75,0xf4]
          vcvt2bf162uns xmm6, xmm5, xmm4

// CHECK: vcvt2bf162uns xmm6, ymm5, ymm4
// CHECK: encoding: [0x62,0xf5,0xd7,0x28,0x75,0xf4]
          vcvt2bf162uns xmm6, ymm5, ymm4

// CHECK: vcvt2bf162uns ymm6, zmm5, zmm4
// CHECK: encoding: [0x62,0xf5,0xd7,0x48,0x75,0xf4]
          vcvt2bf162uns ymm6, zmm5, zmm4

// CHECK: vcvt2bf162uns xmm6, xmm5, xmmword ptr [esp + 8*esi + 268435456]
// CHECK: encoding: [0x62,0xf5,0xd7,0x08,0x75,0xb4,0xf4,0x00,0x00,0x00,0x10]
          vcvt2bf162uns xmm6, xmm5, xmmword ptr [esp + 8*esi + 268435456]

// CHECK: vcvt2bf162uns xmm6, xmm5, word ptr [ecx]{1to8}
// CHECK: encoding: [0x62,0xf5,0xd7,0x18,0x75,0x31]
          vcvt2bf162uns xmm6, xmm5, word ptr [ecx]{1to8}

// CHECK: vcvt2bf162uns xmm6, xmm5, xmmword ptr [ecx + 2032]
// CHECK: encoding: [0x62,0xf5,0xd7,0x08,0x75,0x71,0x7f]
          vcvt2bf162uns xmm6, xmm5, xmmword ptr [ecx + 2032]

// CHECK: vcvt2bf162uns xmm6, xmm5, word ptr [edx - 256]{1to8}
// CHECK: encoding: [0x62,0xf5,0xd7,0x18,0x75,0x72,0x80]
          vcvt2bf162uns xmm6, xmm5, word ptr [edx - 256]{1to8}

// CHECK: vcvt2bf162uns xmm6, ymm5, ymmword ptr [esp + 8*esi + 268435456]
// CHECK: encoding: [0x62,0xf5,0xd7,0x28,0x75,0xb4,0xf4,0x00,0x00,0x00,0x10]
          vcvt2bf162uns xmm6, ymm5, ymmword ptr [esp + 8*esi + 268435456]

// CHECK: vcvt2bf162uns xmm6, ymm5, word ptr [ecx]{1to16}
// CHECK: encoding: [0x62,0xf5,0xd7,0x38,0x75,0x31]
          vcvt2bf162uns xmm6, ymm5, word ptr [ecx]{1to16}

// CHECK: vcvt2bf162uns xmm6, ymm5, ymmword ptr [ecx + 4064]
// CHECK: encoding: [0x62,0xf5,0xd7,0x28,0x75,0x71,0x7f]
          vcvt2bf162uns xmm6, ymm5, ymmword ptr [ecx + 4064]

// CHECK: vcvt2bf162uns xmm6, ymm5, word ptr [edx - 256]{1to16}
// CHECK: encoding: [0x62,0xf5,0xd7,0x38,0x75,0x72,0x80]
          vcvt2bf162uns xmm6, ymm5, word ptr [edx - 256]{1to16}

// CHECK: vcvt2bf162uns ymm6, zmm5, zmmword ptr [esp + 8*esi + 268435456]
// CHECK: encoding: [0x62,0xf5,0xd7,0x48,0x75,0xb4,0xf4,0x00,0x00,0x00,0x10]
          vcvt2bf162uns ymm6, zmm5, zmmword ptr [esp + 8*esi + 268435456]

// CHECK: vcvt2bf162uns ymm6, zmm5, word ptr [ecx]{1to32}
// CHECK: encoding: [0x62,0xf5,0xd7,0x58,0x75,0x31]
          vcvt2bf162uns ymm6, zmm5, word ptr [ecx]{1to32}

// CHECK: vcvt2bf162uns ymm6, zmm5, zmmword ptr [ecx + 8128]
// CHECK: encoding: [0x62,0xf5,0xd7,0x48,0x75,0x71,0x7f]
          vcvt2bf162uns ymm6, zmm5, zmmword ptr [ecx + 8128]

// CHECK: vcvt2bf162uns ymm6, zmm5, word ptr [edx - 256]{1to32}
// CHECK: encoding: [0x62,0xf5,0xd7,0x58,0x75,0x72,0x80]
          vcvt2bf162uns ymm6, zmm5, word ptr [edx - 256]{1to32}

// CHECK: vcvt2ph2bf4s xmm6, xmm5, xmm4
// CHECK: encoding: [0x62,0xf5,0x57,0x08,0x76,0xf4]
          vcvt2ph2bf4s xmm6, xmm5, xmm4

// CHECK: vcvt2ph2bf4s xmm6, ymm5, ymm4
// CHECK: encoding: [0x62,0xf5,0x57,0x28,0x76,0xf4]
          vcvt2ph2bf4s xmm6, ymm5, ymm4

// CHECK: vcvt2ph2bf4s ymm6, zmm5, zmm4
// CHECK: encoding: [0x62,0xf5,0x57,0x48,0x76,0xf4]
          vcvt2ph2bf4s ymm6, zmm5, zmm4

// CHECK: vcvt2ph2bf4s xmm6, xmm5, xmmword ptr [esp + 8*esi + 268435456]
// CHECK: encoding: [0x62,0xf5,0x57,0x08,0x76,0xb4,0xf4,0x00,0x00,0x00,0x10]
          vcvt2ph2bf4s xmm6, xmm5, xmmword ptr [esp + 8*esi + 268435456]

// CHECK: vcvt2ph2bf4s xmm6, xmm5, word ptr [ecx]{1to8}
// CHECK: encoding: [0x62,0xf5,0x57,0x18,0x76,0x31]
          vcvt2ph2bf4s xmm6, xmm5, word ptr [ecx]{1to8}

// CHECK: vcvt2ph2bf4s xmm6, xmm5, xmmword ptr [ecx + 2032]
// CHECK: encoding: [0x62,0xf5,0x57,0x08,0x76,0x71,0x7f]
          vcvt2ph2bf4s xmm6, xmm5, xmmword ptr [ecx + 2032]

// CHECK: vcvt2ph2bf4s xmm6, xmm5, word ptr [edx - 256]{1to8}
// CHECK: encoding: [0x62,0xf5,0x57,0x18,0x76,0x72,0x80]
          vcvt2ph2bf4s xmm6, xmm5, word ptr [edx - 256]{1to8}

// CHECK: vcvt2ph2bf4s xmm6, ymm5, ymmword ptr [esp + 8*esi + 268435456]
// CHECK: encoding: [0x62,0xf5,0x57,0x28,0x76,0xb4,0xf4,0x00,0x00,0x00,0x10]
          vcvt2ph2bf4s xmm6, ymm5, ymmword ptr [esp + 8*esi + 268435456]

// CHECK: vcvt2ph2bf4s xmm6, ymm5, word ptr [ecx]{1to16}
// CHECK: encoding: [0x62,0xf5,0x57,0x38,0x76,0x31]
          vcvt2ph2bf4s xmm6, ymm5, word ptr [ecx]{1to16}

// CHECK: vcvt2ph2bf4s xmm6, ymm5, ymmword ptr [ecx + 4064]
// CHECK: encoding: [0x62,0xf5,0x57,0x28,0x76,0x71,0x7f]
          vcvt2ph2bf4s xmm6, ymm5, ymmword ptr [ecx + 4064]

// CHECK: vcvt2ph2bf4s xmm6, ymm5, word ptr [edx - 256]{1to16}
// CHECK: encoding: [0x62,0xf5,0x57,0x38,0x76,0x72,0x80]
          vcvt2ph2bf4s xmm6, ymm5, word ptr [edx - 256]{1to16}

// CHECK: vcvt2ph2bf4s ymm6, zmm5, zmmword ptr [esp + 8*esi + 268435456]
// CHECK: encoding: [0x62,0xf5,0x57,0x48,0x76,0xb4,0xf4,0x00,0x00,0x00,0x10]
          vcvt2ph2bf4s ymm6, zmm5, zmmword ptr [esp + 8*esi + 268435456]

// CHECK: vcvt2ph2bf4s ymm6, zmm5, word ptr [ecx]{1to32}
// CHECK: encoding: [0x62,0xf5,0x57,0x58,0x76,0x31]
          vcvt2ph2bf4s ymm6, zmm5, word ptr [ecx]{1to32}

// CHECK: vcvt2ph2bf4s ymm6, zmm5, zmmword ptr [ecx + 8128]
// CHECK: encoding: [0x62,0xf5,0x57,0x48,0x76,0x71,0x7f]
          vcvt2ph2bf4s ymm6, zmm5, zmmword ptr [ecx + 8128]

// CHECK: vcvt2ph2bf4s ymm6, zmm5, word ptr [edx - 256]{1to32}
// CHECK: encoding: [0x62,0xf5,0x57,0x58,0x76,0x72,0x80]
          vcvt2ph2bf4s ymm6, zmm5, word ptr [edx - 256]{1to32}

// CHECK: vcvt2ph2sns xmm6, xmm5, xmm4
// CHECK: encoding: [0x62,0xf5,0x57,0x08,0x77,0xf4]
          vcvt2ph2sns xmm6, xmm5, xmm4

// CHECK: vcvt2ph2sns xmm6, ymm5, ymm4
// CHECK: encoding: [0x62,0xf5,0x57,0x28,0x77,0xf4]
          vcvt2ph2sns xmm6, ymm5, ymm4

// CHECK: vcvt2ph2sns ymm6, zmm5, zmm4
// CHECK: encoding: [0x62,0xf5,0x57,0x48,0x77,0xf4]
          vcvt2ph2sns ymm6, zmm5, zmm4

// CHECK: vcvt2ph2sns xmm6, xmm5, xmmword ptr [esp + 8*esi + 268435456]
// CHECK: encoding: [0x62,0xf5,0x57,0x08,0x77,0xb4,0xf4,0x00,0x00,0x00,0x10]
          vcvt2ph2sns xmm6, xmm5, xmmword ptr [esp + 8*esi + 268435456]

// CHECK: vcvt2ph2sns xmm6, xmm5, word ptr [ecx]{1to8}
// CHECK: encoding: [0x62,0xf5,0x57,0x18,0x77,0x31]
          vcvt2ph2sns xmm6, xmm5, word ptr [ecx]{1to8}

// CHECK: vcvt2ph2sns xmm6, xmm5, xmmword ptr [ecx + 2032]
// CHECK: encoding: [0x62,0xf5,0x57,0x08,0x77,0x71,0x7f]
          vcvt2ph2sns xmm6, xmm5, xmmword ptr [ecx + 2032]

// CHECK: vcvt2ph2sns xmm6, xmm5, word ptr [edx - 256]{1to8}
// CHECK: encoding: [0x62,0xf5,0x57,0x18,0x77,0x72,0x80]
          vcvt2ph2sns xmm6, xmm5, word ptr [edx - 256]{1to8}

// CHECK: vcvt2ph2sns xmm6, ymm5, ymmword ptr [esp + 8*esi + 268435456]
// CHECK: encoding: [0x62,0xf5,0x57,0x28,0x77,0xb4,0xf4,0x00,0x00,0x00,0x10]
          vcvt2ph2sns xmm6, ymm5, ymmword ptr [esp + 8*esi + 268435456]

// CHECK: vcvt2ph2sns xmm6, ymm5, word ptr [ecx]{1to16}
// CHECK: encoding: [0x62,0xf5,0x57,0x38,0x77,0x31]
          vcvt2ph2sns xmm6, ymm5, word ptr [ecx]{1to16}

// CHECK: vcvt2ph2sns xmm6, ymm5, ymmword ptr [ecx + 4064]
// CHECK: encoding: [0x62,0xf5,0x57,0x28,0x77,0x71,0x7f]
          vcvt2ph2sns xmm6, ymm5, ymmword ptr [ecx + 4064]

// CHECK: vcvt2ph2sns xmm6, ymm5, word ptr [edx - 256]{1to16}
// CHECK: encoding: [0x62,0xf5,0x57,0x38,0x77,0x72,0x80]
          vcvt2ph2sns xmm6, ymm5, word ptr [edx - 256]{1to16}

// CHECK: vcvt2ph2sns ymm6, zmm5, zmmword ptr [esp + 8*esi + 268435456]
// CHECK: encoding: [0x62,0xf5,0x57,0x48,0x77,0xb4,0xf4,0x00,0x00,0x00,0x10]
          vcvt2ph2sns ymm6, zmm5, zmmword ptr [esp + 8*esi + 268435456]

// CHECK: vcvt2ph2sns ymm6, zmm5, word ptr [ecx]{1to32}
// CHECK: encoding: [0x62,0xf5,0x57,0x58,0x77,0x31]
          vcvt2ph2sns ymm6, zmm5, word ptr [ecx]{1to32}

// CHECK: vcvt2ph2sns ymm6, zmm5, zmmword ptr [ecx + 8128]
// CHECK: encoding: [0x62,0xf5,0x57,0x48,0x77,0x71,0x7f]
          vcvt2ph2sns ymm6, zmm5, zmmword ptr [ecx + 8128]

// CHECK: vcvt2ph2sns ymm6, zmm5, word ptr [edx - 256]{1to32}
// CHECK: encoding: [0x62,0xf5,0x57,0x58,0x77,0x72,0x80]
          vcvt2ph2sns ymm6, zmm5, word ptr [edx - 256]{1to32}

// CHECK: vcvt2ph2uns xmm6, xmm5, xmm4
// CHECK: encoding: [0x62,0xf5,0x57,0x08,0x75,0xf4]
          vcvt2ph2uns xmm6, xmm5, xmm4

// CHECK: vcvt2ph2uns xmm6, ymm5, ymm4
// CHECK: encoding: [0x62,0xf5,0x57,0x28,0x75,0xf4]
          vcvt2ph2uns xmm6, ymm5, ymm4

// CHECK: vcvt2ph2uns ymm6, zmm5, zmm4
// CHECK: encoding: [0x62,0xf5,0x57,0x48,0x75,0xf4]
          vcvt2ph2uns ymm6, zmm5, zmm4

// CHECK: vcvt2ph2uns xmm6, xmm5, xmmword ptr [esp + 8*esi + 268435456]
// CHECK: encoding: [0x62,0xf5,0x57,0x08,0x75,0xb4,0xf4,0x00,0x00,0x00,0x10]
          vcvt2ph2uns xmm6, xmm5, xmmword ptr [esp + 8*esi + 268435456]

// CHECK: vcvt2ph2uns xmm6, xmm5, word ptr [ecx]{1to8}
// CHECK: encoding: [0x62,0xf5,0x57,0x18,0x75,0x31]
          vcvt2ph2uns xmm6, xmm5, word ptr [ecx]{1to8}

// CHECK: vcvt2ph2uns xmm6, xmm5, xmmword ptr [ecx + 2032]
// CHECK: encoding: [0x62,0xf5,0x57,0x08,0x75,0x71,0x7f]
          vcvt2ph2uns xmm6, xmm5, xmmword ptr [ecx + 2032]

// CHECK: vcvt2ph2uns xmm6, xmm5, word ptr [edx - 256]{1to8}
// CHECK: encoding: [0x62,0xf5,0x57,0x18,0x75,0x72,0x80]
          vcvt2ph2uns xmm6, xmm5, word ptr [edx - 256]{1to8}

// CHECK: vcvt2ph2uns xmm6, ymm5, ymmword ptr [esp + 8*esi + 268435456]
// CHECK: encoding: [0x62,0xf5,0x57,0x28,0x75,0xb4,0xf4,0x00,0x00,0x00,0x10]
          vcvt2ph2uns xmm6, ymm5, ymmword ptr [esp + 8*esi + 268435456]

// CHECK: vcvt2ph2uns xmm6, ymm5, word ptr [ecx]{1to16}
// CHECK: encoding: [0x62,0xf5,0x57,0x38,0x75,0x31]
          vcvt2ph2uns xmm6, ymm5, word ptr [ecx]{1to16}

// CHECK: vcvt2ph2uns xmm6, ymm5, ymmword ptr [ecx + 4064]
// CHECK: encoding: [0x62,0xf5,0x57,0x28,0x75,0x71,0x7f]
          vcvt2ph2uns xmm6, ymm5, ymmword ptr [ecx + 4064]

// CHECK: vcvt2ph2uns xmm6, ymm5, word ptr [edx - 256]{1to16}
// CHECK: encoding: [0x62,0xf5,0x57,0x38,0x75,0x72,0x80]
          vcvt2ph2uns xmm6, ymm5, word ptr [edx - 256]{1to16}

// CHECK: vcvt2ph2uns ymm6, zmm5, zmmword ptr [esp + 8*esi + 268435456]
// CHECK: encoding: [0x62,0xf5,0x57,0x48,0x75,0xb4,0xf4,0x00,0x00,0x00,0x10]
          vcvt2ph2uns ymm6, zmm5, zmmword ptr [esp + 8*esi + 268435456]

// CHECK: vcvt2ph2uns ymm6, zmm5, word ptr [ecx]{1to32}
// CHECK: encoding: [0x62,0xf5,0x57,0x58,0x75,0x31]
          vcvt2ph2uns ymm6, zmm5, word ptr [ecx]{1to32}

// CHECK: vcvt2ph2uns ymm6, zmm5, zmmword ptr [ecx + 8128]
// CHECK: encoding: [0x62,0xf5,0x57,0x48,0x75,0x71,0x7f]
          vcvt2ph2uns ymm6, zmm5, zmmword ptr [ecx + 8128]

// CHECK: vcvt2ph2uns ymm6, zmm5, word ptr [edx - 256]{1to32}
// CHECK: encoding: [0x62,0xf5,0x57,0x58,0x75,0x72,0x80]
          vcvt2ph2uns ymm6, zmm5, word ptr [edx - 256]{1to32}

// CHECK: vcvtbf162bf4s xmm6, xmm5
// CHECK: encoding: [0x62,0xf5,0xfe,0x08,0x76,0xf5]
          vcvtbf162bf4s xmm6, xmm5

// CHECK: vcvtbf162bf4s xmm6, ymm5
// CHECK: encoding: [0x62,0xf5,0xfe,0x28,0x76,0xf5]
          vcvtbf162bf4s xmm6, ymm5

// CHECK: vcvtbf162bf4s xmm6, zmm5
// CHECK: encoding: [0x62,0xf5,0xfe,0x48,0x76,0xf5]
          vcvtbf162bf4s xmm6, zmm5

// CHECK: vcvtbf162bf4s xmm6, xmmword ptr [esp + 8*esi + 268435456]
// CHECK: encoding: [0x62,0xf5,0xfe,0x08,0x76,0xb4,0xf4,0x00,0x00,0x00,0x10]
          vcvtbf162bf4s xmm6, xmmword ptr [esp + 8*esi + 268435456]

// CHECK: vcvtbf162bf4s xmm6, word ptr [ecx]{1to8}
// CHECK: encoding: [0x62,0xf5,0xfe,0x18,0x76,0x31]
          vcvtbf162bf4s xmm6, word ptr [ecx]{1to8}

// CHECK: vcvtbf162bf4s xmm6, xmmword ptr [ecx + 2032]
// CHECK: encoding: [0x62,0xf5,0xfe,0x08,0x76,0x71,0x7f]
          vcvtbf162bf4s xmm6, xmmword ptr [ecx + 2032]

// CHECK: vcvtbf162bf4s xmm6, word ptr [edx - 256]{1to8}
// CHECK: encoding: [0x62,0xf5,0xfe,0x18,0x76,0x72,0x80]
          vcvtbf162bf4s xmm6, word ptr [edx - 256]{1to8}

// CHECK: vcvtbf162bf4s xmm6, word ptr [ecx]{1to16}
// CHECK: encoding: [0x62,0xf5,0xfe,0x38,0x76,0x31]
          vcvtbf162bf4s xmm6, word ptr [ecx]{1to16}

// CHECK: vcvtbf162bf4s xmm6, ymmword ptr [ecx + 4064]
// CHECK: encoding: [0x62,0xf5,0xfe,0x28,0x76,0x71,0x7f]
          vcvtbf162bf4s xmm6, ymmword ptr [ecx + 4064]

// CHECK: vcvtbf162bf4s xmm6, word ptr [edx - 256]{1to16}
// CHECK: encoding: [0x62,0xf5,0xfe,0x38,0x76,0x72,0x80]
          vcvtbf162bf4s xmm6, word ptr [edx - 256]{1to16}

// CHECK: vcvtbf162bf4s xmm6, word ptr [ecx]{1to32}
// CHECK: encoding: [0x62,0xf5,0xfe,0x58,0x76,0x31]
          vcvtbf162bf4s xmm6, word ptr [ecx]{1to32}

// CHECK: vcvtbf162bf4s xmm6, zmmword ptr [ecx + 8128]
// CHECK: encoding: [0x62,0xf5,0xfe,0x48,0x76,0x71,0x7f]
          vcvtbf162bf4s xmm6, zmmword ptr [ecx + 8128]

// CHECK: vcvtbf162bf4s xmm6, word ptr [edx - 256]{1to32}
// CHECK: encoding: [0x62,0xf5,0xfe,0x58,0x76,0x72,0x80]
          vcvtbf162bf4s xmm6, word ptr [edx - 256]{1to32}

// CHECK: vcvtbf162sns xmm6, xmm5
// CHECK: encoding: [0x62,0xf5,0xfe,0x08,0x77,0xf5]
          vcvtbf162sns xmm6, xmm5

// CHECK: vcvtbf162sns xmm6, ymm5
// CHECK: encoding: [0x62,0xf5,0xfe,0x28,0x77,0xf5]
          vcvtbf162sns xmm6, ymm5

// CHECK: vcvtbf162sns xmm6, zmm5
// CHECK: encoding: [0x62,0xf5,0xfe,0x48,0x77,0xf5]
          vcvtbf162sns xmm6, zmm5

// CHECK: vcvtbf162sns xmm6, xmmword ptr [esp + 8*esi + 268435456]
// CHECK: encoding: [0x62,0xf5,0xfe,0x08,0x77,0xb4,0xf4,0x00,0x00,0x00,0x10]
          vcvtbf162sns xmm6, xmmword ptr [esp + 8*esi + 268435456]

// CHECK: vcvtbf162sns xmm6, word ptr [ecx]{1to8}
// CHECK: encoding: [0x62,0xf5,0xfe,0x18,0x77,0x31]
          vcvtbf162sns xmm6, word ptr [ecx]{1to8}

// CHECK: vcvtbf162sns xmm6, xmmword ptr [ecx + 2032]
// CHECK: encoding: [0x62,0xf5,0xfe,0x08,0x77,0x71,0x7f]
          vcvtbf162sns xmm6, xmmword ptr [ecx + 2032]

// CHECK: vcvtbf162sns xmm6, word ptr [edx - 256]{1to8}
// CHECK: encoding: [0x62,0xf5,0xfe,0x18,0x77,0x72,0x80]
          vcvtbf162sns xmm6, word ptr [edx - 256]{1to8}

// CHECK: vcvtbf162sns xmm6, word ptr [ecx]{1to16}
// CHECK: encoding: [0x62,0xf5,0xfe,0x38,0x77,0x31]
          vcvtbf162sns xmm6, word ptr [ecx]{1to16}

// CHECK: vcvtbf162sns xmm6, ymmword ptr [ecx + 4064]
// CHECK: encoding: [0x62,0xf5,0xfe,0x28,0x77,0x71,0x7f]
          vcvtbf162sns xmm6, ymmword ptr [ecx + 4064]

// CHECK: vcvtbf162sns xmm6, word ptr [edx - 256]{1to16}
// CHECK: encoding: [0x62,0xf5,0xfe,0x38,0x77,0x72,0x80]
          vcvtbf162sns xmm6, word ptr [edx - 256]{1to16}

// CHECK: vcvtbf162sns xmm6, word ptr [ecx]{1to32}
// CHECK: encoding: [0x62,0xf5,0xfe,0x58,0x77,0x31]
          vcvtbf162sns xmm6, word ptr [ecx]{1to32}

// CHECK: vcvtbf162sns xmm6, zmmword ptr [ecx + 8128]
// CHECK: encoding: [0x62,0xf5,0xfe,0x48,0x77,0x71,0x7f]
          vcvtbf162sns xmm6, zmmword ptr [ecx + 8128]

// CHECK: vcvtbf162sns xmm6, word ptr [edx - 256]{1to32}
// CHECK: encoding: [0x62,0xf5,0xfe,0x58,0x77,0x72,0x80]
          vcvtbf162sns xmm6, word ptr [edx - 256]{1to32}

// CHECK: vcvtbf162uns xmm6, xmm5
// CHECK: encoding: [0x62,0xf5,0xfe,0x08,0x75,0xf5]
          vcvtbf162uns xmm6, xmm5

// CHECK: vcvtbf162uns xmm6, ymm5
// CHECK: encoding: [0x62,0xf5,0xfe,0x28,0x75,0xf5]
          vcvtbf162uns xmm6, ymm5

// CHECK: vcvtbf162uns xmm6, zmm5
// CHECK: encoding: [0x62,0xf5,0xfe,0x48,0x75,0xf5]
          vcvtbf162uns xmm6, zmm5

// CHECK: vcvtbf162uns xmm6, xmmword ptr [esp + 8*esi + 268435456]
// CHECK: encoding: [0x62,0xf5,0xfe,0x08,0x75,0xb4,0xf4,0x00,0x00,0x00,0x10]
          vcvtbf162uns xmm6, xmmword ptr [esp + 8*esi + 268435456]

// CHECK: vcvtbf162uns xmm6, word ptr [ecx]{1to8}
// CHECK: encoding: [0x62,0xf5,0xfe,0x18,0x75,0x31]
          vcvtbf162uns xmm6, word ptr [ecx]{1to8}

// CHECK: vcvtbf162uns xmm6, xmmword ptr [ecx + 2032]
// CHECK: encoding: [0x62,0xf5,0xfe,0x08,0x75,0x71,0x7f]
          vcvtbf162uns xmm6, xmmword ptr [ecx + 2032]

// CHECK: vcvtbf162uns xmm6, word ptr [edx - 256]{1to8}
// CHECK: encoding: [0x62,0xf5,0xfe,0x18,0x75,0x72,0x80]
          vcvtbf162uns xmm6, word ptr [edx - 256]{1to8}

// CHECK: vcvtbf162uns xmm6, word ptr [ecx]{1to16}
// CHECK: encoding: [0x62,0xf5,0xfe,0x38,0x75,0x31]
          vcvtbf162uns xmm6, word ptr [ecx]{1to16}

// CHECK: vcvtbf162uns xmm6, ymmword ptr [ecx + 4064]
// CHECK: encoding: [0x62,0xf5,0xfe,0x28,0x75,0x71,0x7f]
          vcvtbf162uns xmm6, ymmword ptr [ecx + 4064]

// CHECK: vcvtbf162uns xmm6, word ptr [edx - 256]{1to16}
// CHECK: encoding: [0x62,0xf5,0xfe,0x38,0x75,0x72,0x80]
          vcvtbf162uns xmm6, word ptr [edx - 256]{1to16}

// CHECK: vcvtbf162uns xmm6, word ptr [ecx]{1to32}
// CHECK: encoding: [0x62,0xf5,0xfe,0x58,0x75,0x31]
          vcvtbf162uns xmm6, word ptr [ecx]{1to32}

// CHECK: vcvtbf162uns xmm6, zmmword ptr [ecx + 8128]
// CHECK: encoding: [0x62,0xf5,0xfe,0x48,0x75,0x71,0x7f]
          vcvtbf162uns xmm6, zmmword ptr [ecx + 8128]

// CHECK: vcvtbf162uns xmm6, word ptr [edx - 256]{1to32}
// CHECK: encoding: [0x62,0xf5,0xfe,0x58,0x75,0x72,0x80]
          vcvtbf162uns xmm6, word ptr [edx - 256]{1to32}

// CHECK: vcvtbiasbf162bf4s xmm6, xmm5, xmm4
// CHECK: encoding: [0x62,0xf5,0xd4,0x08,0x76,0xf4]
          vcvtbiasbf162bf4s xmm6, xmm5, xmm4

// CHECK: vcvtbiasbf162bf4s xmm6, ymm5, ymm4
// CHECK: encoding: [0x62,0xf5,0xd4,0x28,0x76,0xf4]
          vcvtbiasbf162bf4s xmm6, ymm5, ymm4

// CHECK: vcvtbiasbf162bf4s xmm6, zmm5, zmm4
// CHECK: encoding: [0x62,0xf5,0xd4,0x48,0x76,0xf4]
          vcvtbiasbf162bf4s xmm6, zmm5, zmm4

// CHECK: vcvtbiasbf162bf4s xmm6, xmm5, xmmword ptr [esp + 8*esi + 268435456]
// CHECK: encoding: [0x62,0xf5,0xd4,0x08,0x76,0xb4,0xf4,0x00,0x00,0x00,0x10]
          vcvtbiasbf162bf4s xmm6, xmm5, xmmword ptr [esp + 8*esi + 268435456]

// CHECK: vcvtbiasbf162bf4s xmm6, xmm5, word ptr [ecx]{1to8}
// CHECK: encoding: [0x62,0xf5,0xd4,0x18,0x76,0x31]
          vcvtbiasbf162bf4s xmm6, xmm5, word ptr [ecx]{1to8}

// CHECK: vcvtbiasbf162bf4s xmm6, xmm5, xmmword ptr [ecx + 2032]
// CHECK: encoding: [0x62,0xf5,0xd4,0x08,0x76,0x71,0x7f]
          vcvtbiasbf162bf4s xmm6, xmm5, xmmword ptr [ecx + 2032]

// CHECK: vcvtbiasbf162bf4s xmm6, xmm5, word ptr [edx - 256]{1to8}
// CHECK: encoding: [0x62,0xf5,0xd4,0x18,0x76,0x72,0x80]
          vcvtbiasbf162bf4s xmm6, xmm5, word ptr [edx - 256]{1to8}

// CHECK: vcvtbiasbf162bf4s xmm6, ymm5, ymmword ptr [esp + 8*esi + 268435456]
// CHECK: encoding: [0x62,0xf5,0xd4,0x28,0x76,0xb4,0xf4,0x00,0x00,0x00,0x10]
          vcvtbiasbf162bf4s xmm6, ymm5, ymmword ptr [esp + 8*esi + 268435456]

// CHECK: vcvtbiasbf162bf4s xmm6, ymm5, word ptr [ecx]{1to16}
// CHECK: encoding: [0x62,0xf5,0xd4,0x38,0x76,0x31]
          vcvtbiasbf162bf4s xmm6, ymm5, word ptr [ecx]{1to16}

// CHECK: vcvtbiasbf162bf4s xmm6, ymm5, ymmword ptr [ecx + 4064]
// CHECK: encoding: [0x62,0xf5,0xd4,0x28,0x76,0x71,0x7f]
          vcvtbiasbf162bf4s xmm6, ymm5, ymmword ptr [ecx + 4064]

// CHECK: vcvtbiasbf162bf4s xmm6, ymm5, word ptr [edx - 256]{1to16}
// CHECK: encoding: [0x62,0xf5,0xd4,0x38,0x76,0x72,0x80]
          vcvtbiasbf162bf4s xmm6, ymm5, word ptr [edx - 256]{1to16}

// CHECK: vcvtbiasbf162bf4s xmm6, zmm5, zmmword ptr [esp + 8*esi + 268435456]
// CHECK: encoding: [0x62,0xf5,0xd4,0x48,0x76,0xb4,0xf4,0x00,0x00,0x00,0x10]
          vcvtbiasbf162bf4s xmm6, zmm5, zmmword ptr [esp + 8*esi + 268435456]

// CHECK: vcvtbiasbf162bf4s xmm6, zmm5, word ptr [ecx]{1to32}
// CHECK: encoding: [0x62,0xf5,0xd4,0x58,0x76,0x31]
          vcvtbiasbf162bf4s xmm6, zmm5, word ptr [ecx]{1to32}

// CHECK: vcvtbiasbf162bf4s xmm6, zmm5, zmmword ptr [ecx + 8128]
// CHECK: encoding: [0x62,0xf5,0xd4,0x48,0x76,0x71,0x7f]
          vcvtbiasbf162bf4s xmm6, zmm5, zmmword ptr [ecx + 8128]

// CHECK: vcvtbiasbf162bf4s xmm6, zmm5, word ptr [edx - 256]{1to32}
// CHECK: encoding: [0x62,0xf5,0xd4,0x58,0x76,0x72,0x80]
          vcvtbiasbf162bf4s xmm6, zmm5, word ptr [edx - 256]{1to32}

// CHECK: vcvtbiasph2bf4s xmm6, xmm5, xmm4
// CHECK: encoding: [0x62,0xf5,0x54,0x08,0x76,0xf4]
          vcvtbiasph2bf4s xmm6, xmm5, xmm4

// CHECK: vcvtbiasph2bf4s xmm6, ymm5, ymm4
// CHECK: encoding: [0x62,0xf5,0x54,0x28,0x76,0xf4]
          vcvtbiasph2bf4s xmm6, ymm5, ymm4

// CHECK: vcvtbiasph2bf4s xmm6, zmm5, zmm4
// CHECK: encoding: [0x62,0xf5,0x54,0x48,0x76,0xf4]
          vcvtbiasph2bf4s xmm6, zmm5, zmm4

// CHECK: vcvtbiasph2bf4s xmm6, xmm5, xmmword ptr [esp + 8*esi + 268435456]
// CHECK: encoding: [0x62,0xf5,0x54,0x08,0x76,0xb4,0xf4,0x00,0x00,0x00,0x10]
          vcvtbiasph2bf4s xmm6, xmm5, xmmword ptr [esp + 8*esi + 268435456]

// CHECK: vcvtbiasph2bf4s xmm6, xmm5, word ptr [ecx]{1to8}
// CHECK: encoding: [0x62,0xf5,0x54,0x18,0x76,0x31]
          vcvtbiasph2bf4s xmm6, xmm5, word ptr [ecx]{1to8}

// CHECK: vcvtbiasph2bf4s xmm6, xmm5, xmmword ptr [ecx + 2032]
// CHECK: encoding: [0x62,0xf5,0x54,0x08,0x76,0x71,0x7f]
          vcvtbiasph2bf4s xmm6, xmm5, xmmword ptr [ecx + 2032]

// CHECK: vcvtbiasph2bf4s xmm6, xmm5, word ptr [edx - 256]{1to8}
// CHECK: encoding: [0x62,0xf5,0x54,0x18,0x76,0x72,0x80]
          vcvtbiasph2bf4s xmm6, xmm5, word ptr [edx - 256]{1to8}

// CHECK: vcvtbiasph2bf4s xmm6, ymm5, ymmword ptr [esp + 8*esi + 268435456]
// CHECK: encoding: [0x62,0xf5,0x54,0x28,0x76,0xb4,0xf4,0x00,0x00,0x00,0x10]
          vcvtbiasph2bf4s xmm6, ymm5, ymmword ptr [esp + 8*esi + 268435456]

// CHECK: vcvtbiasph2bf4s xmm6, ymm5, word ptr [ecx]{1to16}
// CHECK: encoding: [0x62,0xf5,0x54,0x38,0x76,0x31]
          vcvtbiasph2bf4s xmm6, ymm5, word ptr [ecx]{1to16}

// CHECK: vcvtbiasph2bf4s xmm6, ymm5, ymmword ptr [ecx + 4064]
// CHECK: encoding: [0x62,0xf5,0x54,0x28,0x76,0x71,0x7f]
          vcvtbiasph2bf4s xmm6, ymm5, ymmword ptr [ecx + 4064]

// CHECK: vcvtbiasph2bf4s xmm6, ymm5, word ptr [edx - 256]{1to16}
// CHECK: encoding: [0x62,0xf5,0x54,0x38,0x76,0x72,0x80]
          vcvtbiasph2bf4s xmm6, ymm5, word ptr [edx - 256]{1to16}

// CHECK: vcvtbiasph2bf4s xmm6, zmm5, zmmword ptr [esp + 8*esi + 268435456]
// CHECK: encoding: [0x62,0xf5,0x54,0x48,0x76,0xb4,0xf4,0x00,0x00,0x00,0x10]
          vcvtbiasph2bf4s xmm6, zmm5, zmmword ptr [esp + 8*esi + 268435456]

// CHECK: vcvtbiasph2bf4s xmm6, zmm5, word ptr [ecx]{1to32}
// CHECK: encoding: [0x62,0xf5,0x54,0x58,0x76,0x31]
          vcvtbiasph2bf4s xmm6, zmm5, word ptr [ecx]{1to32}

// CHECK: vcvtbiasph2bf4s xmm6, zmm5, zmmword ptr [ecx + 8128]
// CHECK: encoding: [0x62,0xf5,0x54,0x48,0x76,0x71,0x7f]
          vcvtbiasph2bf4s xmm6, zmm5, zmmword ptr [ecx + 8128]

// CHECK: vcvtbiasph2bf4s xmm6, zmm5, word ptr [edx - 256]{1to32}
// CHECK: encoding: [0x62,0xf5,0x54,0x58,0x76,0x72,0x80]
          vcvtbiasph2bf4s xmm6, zmm5, word ptr [edx - 256]{1to32}

// CHECK: vcvtph2bf4s xmm6, xmm5
// CHECK: encoding: [0x62,0xf5,0x7e,0x08,0x76,0xf5]
          vcvtph2bf4s xmm6, xmm5

// CHECK: vcvtph2bf4s xmm6, ymm5
// CHECK: encoding: [0x62,0xf5,0x7e,0x28,0x76,0xf5]
          vcvtph2bf4s xmm6, ymm5

// CHECK: vcvtph2bf4s xmm6, zmm5
// CHECK: encoding: [0x62,0xf5,0x7e,0x48,0x76,0xf5]
          vcvtph2bf4s xmm6, zmm5

// CHECK: vcvtph2bf4s xmm6, xmmword ptr [esp + 8*esi + 268435456]
// CHECK: encoding: [0x62,0xf5,0x7e,0x08,0x76,0xb4,0xf4,0x00,0x00,0x00,0x10]
          vcvtph2bf4s xmm6, xmmword ptr [esp + 8*esi + 268435456]

// CHECK: vcvtph2bf4s xmm6, word ptr [ecx]{1to8}
// CHECK: encoding: [0x62,0xf5,0x7e,0x18,0x76,0x31]
          vcvtph2bf4s xmm6, word ptr [ecx]{1to8}

// CHECK: vcvtph2bf4s xmm6, xmmword ptr [ecx + 2032]
// CHECK: encoding: [0x62,0xf5,0x7e,0x08,0x76,0x71,0x7f]
          vcvtph2bf4s xmm6, xmmword ptr [ecx + 2032]

// CHECK: vcvtph2bf4s xmm6, word ptr [edx - 256]{1to8}
// CHECK: encoding: [0x62,0xf5,0x7e,0x18,0x76,0x72,0x80]
          vcvtph2bf4s xmm6, word ptr [edx - 256]{1to8}

// CHECK: vcvtph2bf4s xmm6, word ptr [ecx]{1to16}
// CHECK: encoding: [0x62,0xf5,0x7e,0x38,0x76,0x31]
          vcvtph2bf4s xmm6, word ptr [ecx]{1to16}

// CHECK: vcvtph2bf4s xmm6, ymmword ptr [ecx + 4064]
// CHECK: encoding: [0x62,0xf5,0x7e,0x28,0x76,0x71,0x7f]
          vcvtph2bf4s xmm6, ymmword ptr [ecx + 4064]

// CHECK: vcvtph2bf4s xmm6, word ptr [edx - 256]{1to16}
// CHECK: encoding: [0x62,0xf5,0x7e,0x38,0x76,0x72,0x80]
          vcvtph2bf4s xmm6, word ptr [edx - 256]{1to16}

// CHECK: vcvtph2bf4s xmm6, word ptr [ecx]{1to32}
// CHECK: encoding: [0x62,0xf5,0x7e,0x58,0x76,0x31]
          vcvtph2bf4s xmm6, word ptr [ecx]{1to32}

// CHECK: vcvtph2bf4s xmm6, zmmword ptr [ecx + 8128]
// CHECK: encoding: [0x62,0xf5,0x7e,0x48,0x76,0x71,0x7f]
          vcvtph2bf4s xmm6, zmmword ptr [ecx + 8128]

// CHECK: vcvtph2bf4s xmm6, word ptr [edx - 256]{1to32}
// CHECK: encoding: [0x62,0xf5,0x7e,0x58,0x76,0x72,0x80]
          vcvtph2bf4s xmm6, word ptr [edx - 256]{1to32}

// CHECK: vcvtph2sns xmm6, xmm5
// CHECK: encoding: [0x62,0xf5,0x7e,0x08,0x77,0xf5]
          vcvtph2sns xmm6, xmm5

// CHECK: vcvtph2sns xmm6, ymm5
// CHECK: encoding: [0x62,0xf5,0x7e,0x28,0x77,0xf5]
          vcvtph2sns xmm6, ymm5

// CHECK: vcvtph2sns xmm6, zmm5
// CHECK: encoding: [0x62,0xf5,0x7e,0x48,0x77,0xf5]
          vcvtph2sns xmm6, zmm5

// CHECK: vcvtph2sns xmm6, xmmword ptr [esp + 8*esi + 268435456]
// CHECK: encoding: [0x62,0xf5,0x7e,0x08,0x77,0xb4,0xf4,0x00,0x00,0x00,0x10]
          vcvtph2sns xmm6, xmmword ptr [esp + 8*esi + 268435456]

// CHECK: vcvtph2sns xmm6, word ptr [ecx]{1to8}
// CHECK: encoding: [0x62,0xf5,0x7e,0x18,0x77,0x31]
          vcvtph2sns xmm6, word ptr [ecx]{1to8}

// CHECK: vcvtph2sns xmm6, xmmword ptr [ecx + 2032]
// CHECK: encoding: [0x62,0xf5,0x7e,0x08,0x77,0x71,0x7f]
          vcvtph2sns xmm6, xmmword ptr [ecx + 2032]

// CHECK: vcvtph2sns xmm6, word ptr [edx - 256]{1to8}
// CHECK: encoding: [0x62,0xf5,0x7e,0x18,0x77,0x72,0x80]
          vcvtph2sns xmm6, word ptr [edx - 256]{1to8}

// CHECK: vcvtph2sns xmm6, word ptr [ecx]{1to16}
// CHECK: encoding: [0x62,0xf5,0x7e,0x38,0x77,0x31]
          vcvtph2sns xmm6, word ptr [ecx]{1to16}

// CHECK: vcvtph2sns xmm6, ymmword ptr [ecx + 4064]
// CHECK: encoding: [0x62,0xf5,0x7e,0x28,0x77,0x71,0x7f]
          vcvtph2sns xmm6, ymmword ptr [ecx + 4064]

// CHECK: vcvtph2sns xmm6, word ptr [edx - 256]{1to16}
// CHECK: encoding: [0x62,0xf5,0x7e,0x38,0x77,0x72,0x80]
          vcvtph2sns xmm6, word ptr [edx - 256]{1to16}

// CHECK: vcvtph2sns xmm6, word ptr [ecx]{1to32}
// CHECK: encoding: [0x62,0xf5,0x7e,0x58,0x77,0x31]
          vcvtph2sns xmm6, word ptr [ecx]{1to32}

// CHECK: vcvtph2sns xmm6, zmmword ptr [ecx + 8128]
// CHECK: encoding: [0x62,0xf5,0x7e,0x48,0x77,0x71,0x7f]
          vcvtph2sns xmm6, zmmword ptr [ecx + 8128]

// CHECK: vcvtph2sns xmm6, word ptr [edx - 256]{1to32}
// CHECK: encoding: [0x62,0xf5,0x7e,0x58,0x77,0x72,0x80]
          vcvtph2sns xmm6, word ptr [edx - 256]{1to32}

// CHECK: vcvtph2uns xmm6, xmm5
// CHECK: encoding: [0x62,0xf5,0x7e,0x08,0x75,0xf5]
          vcvtph2uns xmm6, xmm5

// CHECK: vcvtph2uns xmm6, ymm5
// CHECK: encoding: [0x62,0xf5,0x7e,0x28,0x75,0xf5]
          vcvtph2uns xmm6, ymm5

// CHECK: vcvtph2uns xmm6, zmm5
// CHECK: encoding: [0x62,0xf5,0x7e,0x48,0x75,0xf5]
          vcvtph2uns xmm6, zmm5

// CHECK: vcvtph2uns xmm6, xmmword ptr [esp + 8*esi + 268435456]
// CHECK: encoding: [0x62,0xf5,0x7e,0x08,0x75,0xb4,0xf4,0x00,0x00,0x00,0x10]
          vcvtph2uns xmm6, xmmword ptr [esp + 8*esi + 268435456]

// CHECK: vcvtph2uns xmm6, word ptr [ecx]{1to8}
// CHECK: encoding: [0x62,0xf5,0x7e,0x18,0x75,0x31]
          vcvtph2uns xmm6, word ptr [ecx]{1to8}

// CHECK: vcvtph2uns xmm6, xmmword ptr [ecx + 2032]
// CHECK: encoding: [0x62,0xf5,0x7e,0x08,0x75,0x71,0x7f]
          vcvtph2uns xmm6, xmmword ptr [ecx + 2032]

// CHECK: vcvtph2uns xmm6, word ptr [edx - 256]{1to8}
// CHECK: encoding: [0x62,0xf5,0x7e,0x18,0x75,0x72,0x80]
          vcvtph2uns xmm6, word ptr [edx - 256]{1to8}

// CHECK: vcvtph2uns xmm6, word ptr [ecx]{1to16}
// CHECK: encoding: [0x62,0xf5,0x7e,0x38,0x75,0x31]
          vcvtph2uns xmm6, word ptr [ecx]{1to16}

// CHECK: vcvtph2uns xmm6, ymmword ptr [ecx + 4064]
// CHECK: encoding: [0x62,0xf5,0x7e,0x28,0x75,0x71,0x7f]
          vcvtph2uns xmm6, ymmword ptr [ecx + 4064]

// CHECK: vcvtph2uns xmm6, word ptr [edx - 256]{1to16}
// CHECK: encoding: [0x62,0xf5,0x7e,0x38,0x75,0x72,0x80]
          vcvtph2uns xmm6, word ptr [edx - 256]{1to16}

// CHECK: vcvtph2uns xmm6, word ptr [ecx]{1to32}
// CHECK: encoding: [0x62,0xf5,0x7e,0x58,0x75,0x31]
          vcvtph2uns xmm6, word ptr [ecx]{1to32}

// CHECK: vcvtph2uns xmm6, zmmword ptr [ecx + 8128]
// CHECK: encoding: [0x62,0xf5,0x7e,0x48,0x75,0x71,0x7f]
          vcvtph2uns xmm6, zmmword ptr [ecx + 8128]

// CHECK: vcvtph2uns xmm6, word ptr [edx - 256]{1to32}
// CHECK: encoding: [0x62,0xf5,0x7e,0x58,0x75,0x72,0x80]
          vcvtph2uns xmm6, word ptr [edx - 256]{1to32}

// The x/y/z suffix is optional where the operands imply the vector length.

// CHECK: vcvtbf162bf4s xmm6, xmm5
// CHECK: encoding: [0x62,0xf5,0xfe,0x08,0x76,0xf5]
          vcvtbf162bf4sx xmm6, xmm5

// CHECK: vcvtbf162bf4s xmm6, ymm5
// CHECK: encoding: [0x62,0xf5,0xfe,0x28,0x76,0xf5]
          vcvtbf162bf4sy xmm6, ymm5

// CHECK: vcvtbf162bf4s xmm6, zmm5
// CHECK: encoding: [0x62,0xf5,0xfe,0x48,0x76,0xf5]
          vcvtbf162bf4sz xmm6, zmm5

// CHECK: vcvtbf162bf4s xmm6, xmmword ptr [esp + 8*esi + 268435456]
// CHECK: encoding: [0x62,0xf5,0xfe,0x08,0x76,0xb4,0xf4,0x00,0x00,0x00,0x10]
          vcvtbf162bf4sx xmm6, xmmword ptr [esp + 8*esi + 268435456]

// CHECK: vcvtbf162bf4s xmm6, ymmword ptr [ecx + 4064]
// CHECK: encoding: [0x62,0xf5,0xfe,0x28,0x76,0x71,0x7f]
          vcvtbf162bf4sy xmm6, ymmword ptr [ecx + 4064]

// CHECK: vcvtbf162bf4s xmm6, zmmword ptr [ecx + 8128]
// CHECK: encoding: [0x62,0xf5,0xfe,0x48,0x76,0x71,0x7f]
          vcvtbf162bf4sz xmm6, zmmword ptr [ecx + 8128]

// CHECK: vcvtbf162sns xmm6, xmm5
// CHECK: encoding: [0x62,0xf5,0xfe,0x08,0x77,0xf5]
          vcvtbf162snsx xmm6, xmm5

// CHECK: vcvtbf162sns xmm6, ymm5
// CHECK: encoding: [0x62,0xf5,0xfe,0x28,0x77,0xf5]
          vcvtbf162snsy xmm6, ymm5

// CHECK: vcvtbf162sns xmm6, zmm5
// CHECK: encoding: [0x62,0xf5,0xfe,0x48,0x77,0xf5]
          vcvtbf162snsz xmm6, zmm5

// CHECK: vcvtbf162sns xmm6, xmmword ptr [esp + 8*esi + 268435456]
// CHECK: encoding: [0x62,0xf5,0xfe,0x08,0x77,0xb4,0xf4,0x00,0x00,0x00,0x10]
          vcvtbf162snsx xmm6, xmmword ptr [esp + 8*esi + 268435456]

// CHECK: vcvtbf162sns xmm6, ymmword ptr [ecx + 4064]
// CHECK: encoding: [0x62,0xf5,0xfe,0x28,0x77,0x71,0x7f]
          vcvtbf162snsy xmm6, ymmword ptr [ecx + 4064]

// CHECK: vcvtbf162sns xmm6, zmmword ptr [ecx + 8128]
// CHECK: encoding: [0x62,0xf5,0xfe,0x48,0x77,0x71,0x7f]
          vcvtbf162snsz xmm6, zmmword ptr [ecx + 8128]

// CHECK: vcvtbf162uns xmm6, xmm5
// CHECK: encoding: [0x62,0xf5,0xfe,0x08,0x75,0xf5]
          vcvtbf162unsx xmm6, xmm5

// CHECK: vcvtbf162uns xmm6, ymm5
// CHECK: encoding: [0x62,0xf5,0xfe,0x28,0x75,0xf5]
          vcvtbf162unsy xmm6, ymm5

// CHECK: vcvtbf162uns xmm6, zmm5
// CHECK: encoding: [0x62,0xf5,0xfe,0x48,0x75,0xf5]
          vcvtbf162unsz xmm6, zmm5

// CHECK: vcvtbf162uns xmm6, xmmword ptr [esp + 8*esi + 268435456]
// CHECK: encoding: [0x62,0xf5,0xfe,0x08,0x75,0xb4,0xf4,0x00,0x00,0x00,0x10]
          vcvtbf162unsx xmm6, xmmword ptr [esp + 8*esi + 268435456]

// CHECK: vcvtbf162uns xmm6, ymmword ptr [ecx + 4064]
// CHECK: encoding: [0x62,0xf5,0xfe,0x28,0x75,0x71,0x7f]
          vcvtbf162unsy xmm6, ymmword ptr [ecx + 4064]

// CHECK: vcvtbf162uns xmm6, zmmword ptr [ecx + 8128]
// CHECK: encoding: [0x62,0xf5,0xfe,0x48,0x75,0x71,0x7f]
          vcvtbf162unsz xmm6, zmmword ptr [ecx + 8128]

// CHECK: vcvtph2bf4s xmm6, xmm5
// CHECK: encoding: [0x62,0xf5,0x7e,0x08,0x76,0xf5]
          vcvtph2bf4sx xmm6, xmm5

// CHECK: vcvtph2bf4s xmm6, ymm5
// CHECK: encoding: [0x62,0xf5,0x7e,0x28,0x76,0xf5]
          vcvtph2bf4sy xmm6, ymm5

// CHECK: vcvtph2bf4s xmm6, zmm5
// CHECK: encoding: [0x62,0xf5,0x7e,0x48,0x76,0xf5]
          vcvtph2bf4sz xmm6, zmm5

// CHECK: vcvtph2bf4s xmm6, xmmword ptr [esp + 8*esi + 268435456]
// CHECK: encoding: [0x62,0xf5,0x7e,0x08,0x76,0xb4,0xf4,0x00,0x00,0x00,0x10]
          vcvtph2bf4sx xmm6, xmmword ptr [esp + 8*esi + 268435456]

// CHECK: vcvtph2bf4s xmm6, ymmword ptr [ecx + 4064]
// CHECK: encoding: [0x62,0xf5,0x7e,0x28,0x76,0x71,0x7f]
          vcvtph2bf4sy xmm6, ymmword ptr [ecx + 4064]

// CHECK: vcvtph2bf4s xmm6, zmmword ptr [ecx + 8128]
// CHECK: encoding: [0x62,0xf5,0x7e,0x48,0x76,0x71,0x7f]
          vcvtph2bf4sz xmm6, zmmword ptr [ecx + 8128]

// CHECK: vcvtph2sns xmm6, xmm5
// CHECK: encoding: [0x62,0xf5,0x7e,0x08,0x77,0xf5]
          vcvtph2snsx xmm6, xmm5

// CHECK: vcvtph2sns xmm6, ymm5
// CHECK: encoding: [0x62,0xf5,0x7e,0x28,0x77,0xf5]
          vcvtph2snsy xmm6, ymm5

// CHECK: vcvtph2sns xmm6, zmm5
// CHECK: encoding: [0x62,0xf5,0x7e,0x48,0x77,0xf5]
          vcvtph2snsz xmm6, zmm5

// CHECK: vcvtph2sns xmm6, xmmword ptr [esp + 8*esi + 268435456]
// CHECK: encoding: [0x62,0xf5,0x7e,0x08,0x77,0xb4,0xf4,0x00,0x00,0x00,0x10]
          vcvtph2snsx xmm6, xmmword ptr [esp + 8*esi + 268435456]

// CHECK: vcvtph2sns xmm6, ymmword ptr [ecx + 4064]
// CHECK: encoding: [0x62,0xf5,0x7e,0x28,0x77,0x71,0x7f]
          vcvtph2snsy xmm6, ymmword ptr [ecx + 4064]

// CHECK: vcvtph2sns xmm6, zmmword ptr [ecx + 8128]
// CHECK: encoding: [0x62,0xf5,0x7e,0x48,0x77,0x71,0x7f]
          vcvtph2snsz xmm6, zmmword ptr [ecx + 8128]

// CHECK: vcvtph2uns xmm6, xmm5
// CHECK: encoding: [0x62,0xf5,0x7e,0x08,0x75,0xf5]
          vcvtph2unsx xmm6, xmm5

// CHECK: vcvtph2uns xmm6, ymm5
// CHECK: encoding: [0x62,0xf5,0x7e,0x28,0x75,0xf5]
          vcvtph2unsy xmm6, ymm5

// CHECK: vcvtph2uns xmm6, zmm5
// CHECK: encoding: [0x62,0xf5,0x7e,0x48,0x75,0xf5]
          vcvtph2unsz xmm6, zmm5

// CHECK: vcvtph2uns xmm6, xmmword ptr [esp + 8*esi + 268435456]
// CHECK: encoding: [0x62,0xf5,0x7e,0x08,0x75,0xb4,0xf4,0x00,0x00,0x00,0x10]
          vcvtph2unsx xmm6, xmmword ptr [esp + 8*esi + 268435456]

// CHECK: vcvtph2uns xmm6, ymmword ptr [ecx + 4064]
// CHECK: encoding: [0x62,0xf5,0x7e,0x28,0x75,0x71,0x7f]
          vcvtph2unsy xmm6, ymmword ptr [ecx + 4064]

// CHECK: vcvtph2uns xmm6, zmmword ptr [ecx + 8128]
// CHECK: encoding: [0x62,0xf5,0x7e,0x48,0x75,0x71,0x7f]
          vcvtph2unsz xmm6, zmmword ptr [ecx + 8128]
