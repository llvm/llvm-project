// RUN: llvm-mc -triple x86_64 -mattr=+avx10.3 -x86-asm-syntax=intel -output-asm-variant=1 --show-encoding %s | FileCheck %s

// CHECK: vcvtbf162bf8	xmm6, xmm2
// CHECK: encoding: [0x62,0xf2,0xfe,0x08,0x74,0xf2]
          vcvtbf162bf8	xmm6, xmm2

// CHECK: vcvtbf162bf8	xmm14 {k1}, xmm11
// CHECK: encoding: [0x62,0x52,0xfe,0x09,0x74,0xf3]
          vcvtbf162bf8	xmm14 {k1}, xmm11

// CHECK: vcvtbf162bf8	xmm20 {k1} {z}, xmm17
// CHECK: encoding: [0x62,0xa2,0xfe,0x89,0x74,0xe1]
          vcvtbf162bf8	xmm20 {k1} {z}, xmm17

// CHECK: vcvtbf162bf8	xmm22, xmmword ptr [rbp + 8*r14 + 268435456]
// CHECK: encoding: [0x62,0xa2,0xfe,0x08,0x74,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vcvtbf162bf8	xmm22, xmmword ptr [rbp + 8*r14 + 268435456]

// CHECK: vcvtbf162bf8	xmm25 {k1}, xmmword ptr [r8 + 4*rax + 291]
// CHECK: encoding: [0x62,0x42,0xfe,0x09,0x74,0x8c,0x80,0x23,0x01,0x00,0x00]
          vcvtbf162bf8	xmm25 {k1}, xmmword ptr [r8 + 4*rax + 291]

// CHECK: vcvtbf162bf8	xmm28 {k1} {z}, xmmword ptr [2*rbp - 512]
// CHECK: encoding: [0x62,0x62,0xfe,0x89,0x74,0x24,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbf162bf8	xmm28 {k1} {z}, xmmword ptr [2*rbp - 512]

// CHECK: vcvtbf162bf8	xmm30, word ptr [rip]{1to8}
// CHECK: encoding: [0x62,0x62,0xfe,0x18,0x74,0x35,0x00,0x00,0x00,0x00]
          vcvtbf162bf8	xmm30, word ptr [rip]{1to8}

// CHECK: vcvtbf162bf8	xmm3 {k1}, word ptr [rcx + 1024]{1to8}
// CHECK: encoding: [0x62,0xf2,0xfe,0x19,0x74,0x99,0x00,0x04,0x00,0x00]
          vcvtbf162bf8	xmm3 {k1}, word ptr [rcx + 1024]{1to8}

// CHECK: vcvtbf162bf8	xmm8 {k1} {z}, word ptr [rdx - 256]{1to8}
// CHECK: encoding: [0x62,0x72,0xfe,0x99,0x74,0x42,0x80]
          vcvtbf162bf8	xmm8 {k1} {z}, word ptr [rdx - 256]{1to8}

// CHECK: vcvtbf162bf8	xmm6, ymm2
// CHECK: encoding: [0x62,0xf2,0xfe,0x28,0x74,0xf2]
          vcvtbf162bf8	xmm6, ymm2

// CHECK: vcvtbf162bf8	xmm14 {k1}, ymm11
// CHECK: encoding: [0x62,0x52,0xfe,0x29,0x74,0xf3]
          vcvtbf162bf8	xmm14 {k1}, ymm11

// CHECK: vcvtbf162bf8	xmm20 {k1} {z}, ymm17
// CHECK: encoding: [0x62,0xa2,0xfe,0xa9,0x74,0xe1]
          vcvtbf162bf8	xmm20 {k1} {z}, ymm17

// CHECK: vcvtbf162bf8	xmm22, ymmword ptr [rbp + 8*r14 + 268435456]
// CHECK: encoding: [0x62,0xa2,0xfe,0x28,0x74,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vcvtbf162bf8	xmm22, ymmword ptr [rbp + 8*r14 + 268435456]

// CHECK: vcvtbf162bf8	xmm25 {k1}, ymmword ptr [r8 + 4*rax + 291]
// CHECK: encoding: [0x62,0x42,0xfe,0x29,0x74,0x8c,0x80,0x23,0x01,0x00,0x00]
          vcvtbf162bf8	xmm25 {k1}, ymmword ptr [r8 + 4*rax + 291]

// CHECK: vcvtbf162bf8	xmm28 {k1} {z}, ymmword ptr [2*rbp - 512]
// CHECK: encoding: [0x62,0x62,0xfe,0xa9,0x74,0x24,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbf162bf8	xmm28 {k1} {z}, ymmword ptr [2*rbp - 512]

// CHECK: vcvtbf162bf8	xmm30, word ptr [rip]{1to16}
// CHECK: encoding: [0x62,0x62,0xfe,0x38,0x74,0x35,0x00,0x00,0x00,0x00]
          vcvtbf162bf8	xmm30, word ptr [rip]{1to16}

// CHECK: vcvtbf162bf8	xmm3 {k1}, word ptr [rcx + 1024]{1to16}
// CHECK: encoding: [0x62,0xf2,0xfe,0x39,0x74,0x99,0x00,0x04,0x00,0x00]
          vcvtbf162bf8	xmm3 {k1}, word ptr [rcx + 1024]{1to16}

// CHECK: vcvtbf162bf8	xmm8 {k1} {z}, word ptr [rdx - 256]{1to16}
// CHECK: encoding: [0x62,0x72,0xfe,0xb9,0x74,0x42,0x80]
          vcvtbf162bf8	xmm8 {k1} {z}, word ptr [rdx - 256]{1to16}

// CHECK: vcvtbf162bf8	ymm6, zmm2
// CHECK: encoding: [0x62,0xf2,0xfe,0x48,0x74,0xf2]
          vcvtbf162bf8	ymm6, zmm2

// CHECK: vcvtbf162bf8	ymm14 {k1}, zmm11
// CHECK: encoding: [0x62,0x52,0xfe,0x49,0x74,0xf3]
          vcvtbf162bf8	ymm14 {k1}, zmm11

// CHECK: vcvtbf162bf8	ymm20 {k1} {z}, zmm17
// CHECK: encoding: [0x62,0xa2,0xfe,0xc9,0x74,0xe1]
          vcvtbf162bf8	ymm20 {k1} {z}, zmm17

// CHECK: vcvtbf162bf8	ymm22, zmmword ptr [rbp + 8*r14 + 268435456]
// CHECK: encoding: [0x62,0xa2,0xfe,0x48,0x74,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vcvtbf162bf8	ymm22, zmmword ptr [rbp + 8*r14 + 268435456]

// CHECK: vcvtbf162bf8	ymm25 {k1}, zmmword ptr [r8 + 4*rax + 291]
// CHECK: encoding: [0x62,0x42,0xfe,0x49,0x74,0x8c,0x80,0x23,0x01,0x00,0x00]
          vcvtbf162bf8	ymm25 {k1}, zmmword ptr [r8 + 4*rax + 291]

// CHECK: vcvtbf162bf8	ymm28 {k1} {z}, zmmword ptr [2*rbp - 512]
// CHECK: encoding: [0x62,0x62,0xfe,0xc9,0x74,0x24,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbf162bf8	ymm28 {k1} {z}, zmmword ptr [2*rbp - 512]

// CHECK: vcvtbf162bf8	ymm30, word ptr [rip]{1to32}
// CHECK: encoding: [0x62,0x62,0xfe,0x58,0x74,0x35,0x00,0x00,0x00,0x00]
          vcvtbf162bf8	ymm30, word ptr [rip]{1to32}

// CHECK: vcvtbf162bf8	ymm3 {k1}, word ptr [rcx + 1024]{1to32}
// CHECK: encoding: [0x62,0xf2,0xfe,0x59,0x74,0x99,0x00,0x04,0x00,0x00]
          vcvtbf162bf8	ymm3 {k1}, word ptr [rcx + 1024]{1to32}

// CHECK: vcvtbf162bf8	ymm8 {k1} {z}, word ptr [rdx - 256]{1to32}
// CHECK: encoding: [0x62,0x72,0xfe,0xd9,0x74,0x42,0x80]
          vcvtbf162bf8	ymm8 {k1} {z}, word ptr [rdx - 256]{1to32}

// CHECK: vcvtbf162bf8s	xmm6, xmm2
// CHECK: encoding: [0x62,0xf5,0xfe,0x08,0x74,0xf2]
          vcvtbf162bf8s	xmm6, xmm2

// CHECK: vcvtbf162bf8s	xmm14 {k1}, xmm11
// CHECK: encoding: [0x62,0x55,0xfe,0x09,0x74,0xf3]
          vcvtbf162bf8s	xmm14 {k1}, xmm11

// CHECK: vcvtbf162bf8s	xmm20 {k1} {z}, xmm17
// CHECK: encoding: [0x62,0xa5,0xfe,0x89,0x74,0xe1]
          vcvtbf162bf8s	xmm20 {k1} {z}, xmm17

// CHECK: vcvtbf162bf8s	xmm22, xmmword ptr [rbp + 8*r14 + 268435456]
// CHECK: encoding: [0x62,0xa5,0xfe,0x08,0x74,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vcvtbf162bf8s	xmm22, xmmword ptr [rbp + 8*r14 + 268435456]

// CHECK: vcvtbf162bf8s	xmm25 {k1}, xmmword ptr [r8 + 4*rax + 291]
// CHECK: encoding: [0x62,0x45,0xfe,0x09,0x74,0x8c,0x80,0x23,0x01,0x00,0x00]
          vcvtbf162bf8s	xmm25 {k1}, xmmword ptr [r8 + 4*rax + 291]

// CHECK: vcvtbf162bf8s	xmm28 {k1} {z}, xmmword ptr [2*rbp - 512]
// CHECK: encoding: [0x62,0x65,0xfe,0x89,0x74,0x24,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbf162bf8s	xmm28 {k1} {z}, xmmword ptr [2*rbp - 512]

// CHECK: vcvtbf162bf8s	xmm30, word ptr [rip]{1to8}
// CHECK: encoding: [0x62,0x65,0xfe,0x18,0x74,0x35,0x00,0x00,0x00,0x00]
          vcvtbf162bf8s	xmm30, word ptr [rip]{1to8}

// CHECK: vcvtbf162bf8s	xmm3 {k1}, word ptr [rcx + 1024]{1to8}
// CHECK: encoding: [0x62,0xf5,0xfe,0x19,0x74,0x99,0x00,0x04,0x00,0x00]
          vcvtbf162bf8s	xmm3 {k1}, word ptr [rcx + 1024]{1to8}

// CHECK: vcvtbf162bf8s	xmm8 {k1} {z}, word ptr [rdx - 256]{1to8}
// CHECK: encoding: [0x62,0x75,0xfe,0x99,0x74,0x42,0x80]
          vcvtbf162bf8s	xmm8 {k1} {z}, word ptr [rdx - 256]{1to8}

// CHECK: vcvtbf162bf8s	xmm6, ymm2
// CHECK: encoding: [0x62,0xf5,0xfe,0x28,0x74,0xf2]
          vcvtbf162bf8s	xmm6, ymm2

// CHECK: vcvtbf162bf8s	xmm14 {k1}, ymm11
// CHECK: encoding: [0x62,0x55,0xfe,0x29,0x74,0xf3]
          vcvtbf162bf8s	xmm14 {k1}, ymm11

// CHECK: vcvtbf162bf8s	xmm20 {k1} {z}, ymm17
// CHECK: encoding: [0x62,0xa5,0xfe,0xa9,0x74,0xe1]
          vcvtbf162bf8s	xmm20 {k1} {z}, ymm17

// CHECK: vcvtbf162bf8s	xmm22, ymmword ptr [rbp + 8*r14 + 268435456]
// CHECK: encoding: [0x62,0xa5,0xfe,0x28,0x74,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vcvtbf162bf8s	xmm22, ymmword ptr [rbp + 8*r14 + 268435456]

// CHECK: vcvtbf162bf8s	xmm25 {k1}, ymmword ptr [r8 + 4*rax + 291]
// CHECK: encoding: [0x62,0x45,0xfe,0x29,0x74,0x8c,0x80,0x23,0x01,0x00,0x00]
          vcvtbf162bf8s	xmm25 {k1}, ymmword ptr [r8 + 4*rax + 291]

// CHECK: vcvtbf162bf8s	xmm28 {k1} {z}, ymmword ptr [2*rbp - 512]
// CHECK: encoding: [0x62,0x65,0xfe,0xa9,0x74,0x24,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbf162bf8s	xmm28 {k1} {z}, ymmword ptr [2*rbp - 512]

// CHECK: vcvtbf162bf8s	xmm30, word ptr [rip]{1to16}
// CHECK: encoding: [0x62,0x65,0xfe,0x38,0x74,0x35,0x00,0x00,0x00,0x00]
          vcvtbf162bf8s	xmm30, word ptr [rip]{1to16}

// CHECK: vcvtbf162bf8s	xmm3 {k1}, word ptr [rcx + 1024]{1to16}
// CHECK: encoding: [0x62,0xf5,0xfe,0x39,0x74,0x99,0x00,0x04,0x00,0x00]
          vcvtbf162bf8s	xmm3 {k1}, word ptr [rcx + 1024]{1to16}

// CHECK: vcvtbf162bf8s	xmm8 {k1} {z}, word ptr [rdx - 256]{1to16}
// CHECK: encoding: [0x62,0x75,0xfe,0xb9,0x74,0x42,0x80]
          vcvtbf162bf8s	xmm8 {k1} {z}, word ptr [rdx - 256]{1to16}

// CHECK: vcvtbf162bf8s	ymm6, zmm2
// CHECK: encoding: [0x62,0xf5,0xfe,0x48,0x74,0xf2]
          vcvtbf162bf8s	ymm6, zmm2

// CHECK: vcvtbf162bf8s	ymm14 {k1}, zmm11
// CHECK: encoding: [0x62,0x55,0xfe,0x49,0x74,0xf3]
          vcvtbf162bf8s	ymm14 {k1}, zmm11

// CHECK: vcvtbf162bf8s	ymm20 {k1} {z}, zmm17
// CHECK: encoding: [0x62,0xa5,0xfe,0xc9,0x74,0xe1]
          vcvtbf162bf8s	ymm20 {k1} {z}, zmm17

// CHECK: vcvtbf162bf8s	ymm22, zmmword ptr [rbp + 8*r14 + 268435456]
// CHECK: encoding: [0x62,0xa5,0xfe,0x48,0x74,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vcvtbf162bf8s	ymm22, zmmword ptr [rbp + 8*r14 + 268435456]

// CHECK: vcvtbf162bf8s	ymm25 {k1}, zmmword ptr [r8 + 4*rax + 291]
// CHECK: encoding: [0x62,0x45,0xfe,0x49,0x74,0x8c,0x80,0x23,0x01,0x00,0x00]
          vcvtbf162bf8s	ymm25 {k1}, zmmword ptr [r8 + 4*rax + 291]

// CHECK: vcvtbf162bf8s	ymm28 {k1} {z}, zmmword ptr [2*rbp - 512]
// CHECK: encoding: [0x62,0x65,0xfe,0xc9,0x74,0x24,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbf162bf8s	ymm28 {k1} {z}, zmmword ptr [2*rbp - 512]

// CHECK: vcvtbf162bf8s	ymm30, word ptr [rip]{1to32}
// CHECK: encoding: [0x62,0x65,0xfe,0x58,0x74,0x35,0x00,0x00,0x00,0x00]
          vcvtbf162bf8s	ymm30, word ptr [rip]{1to32}

// CHECK: vcvtbf162bf8s	ymm3 {k1}, word ptr [rcx + 1024]{1to32}
// CHECK: encoding: [0x62,0xf5,0xfe,0x59,0x74,0x99,0x00,0x04,0x00,0x00]
          vcvtbf162bf8s	ymm3 {k1}, word ptr [rcx + 1024]{1to32}

// CHECK: vcvtbf162bf8s	ymm8 {k1} {z}, word ptr [rdx - 256]{1to32}
// CHECK: encoding: [0x62,0x75,0xfe,0xd9,0x74,0x42,0x80]
          vcvtbf162bf8s	ymm8 {k1} {z}, word ptr [rdx - 256]{1to32}

// CHECK: vcvtbf162hf8	xmm6, xmm2
// CHECK: encoding: [0x62,0xf5,0xfe,0x08,0x18,0xf2]
          vcvtbf162hf8	xmm6, xmm2

// CHECK: vcvtbf162hf8	xmm14 {k1}, xmm11
// CHECK: encoding: [0x62,0x55,0xfe,0x09,0x18,0xf3]
          vcvtbf162hf8	xmm14 {k1}, xmm11

// CHECK: vcvtbf162hf8	xmm20 {k1} {z}, xmm17
// CHECK: encoding: [0x62,0xa5,0xfe,0x89,0x18,0xe1]
          vcvtbf162hf8	xmm20 {k1} {z}, xmm17

// CHECK: vcvtbf162hf8	xmm22, xmmword ptr [rbp + 8*r14 + 268435456]
// CHECK: encoding: [0x62,0xa5,0xfe,0x08,0x18,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vcvtbf162hf8	xmm22, xmmword ptr [rbp + 8*r14 + 268435456]

// CHECK: vcvtbf162hf8	xmm25 {k1}, xmmword ptr [r8 + 4*rax + 291]
// CHECK: encoding: [0x62,0x45,0xfe,0x09,0x18,0x8c,0x80,0x23,0x01,0x00,0x00]
          vcvtbf162hf8	xmm25 {k1}, xmmword ptr [r8 + 4*rax + 291]

// CHECK: vcvtbf162hf8	xmm28 {k1} {z}, xmmword ptr [2*rbp - 512]
// CHECK: encoding: [0x62,0x65,0xfe,0x89,0x18,0x24,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbf162hf8	xmm28 {k1} {z}, xmmword ptr [2*rbp - 512]

// CHECK: vcvtbf162hf8	xmm30, word ptr [rip]{1to8}
// CHECK: encoding: [0x62,0x65,0xfe,0x18,0x18,0x35,0x00,0x00,0x00,0x00]
          vcvtbf162hf8	xmm30, word ptr [rip]{1to8}

// CHECK: vcvtbf162hf8	xmm3 {k1}, word ptr [rcx + 1024]{1to8}
// CHECK: encoding: [0x62,0xf5,0xfe,0x19,0x18,0x99,0x00,0x04,0x00,0x00]
          vcvtbf162hf8	xmm3 {k1}, word ptr [rcx + 1024]{1to8}

// CHECK: vcvtbf162hf8	xmm8 {k1} {z}, word ptr [rdx - 256]{1to8}
// CHECK: encoding: [0x62,0x75,0xfe,0x99,0x18,0x42,0x80]
          vcvtbf162hf8	xmm8 {k1} {z}, word ptr [rdx - 256]{1to8}

// CHECK: vcvtbf162hf8	xmm6, ymm2
// CHECK: encoding: [0x62,0xf5,0xfe,0x28,0x18,0xf2]
          vcvtbf162hf8	xmm6, ymm2

// CHECK: vcvtbf162hf8	xmm14 {k1}, ymm11
// CHECK: encoding: [0x62,0x55,0xfe,0x29,0x18,0xf3]
          vcvtbf162hf8	xmm14 {k1}, ymm11

// CHECK: vcvtbf162hf8	xmm20 {k1} {z}, ymm17
// CHECK: encoding: [0x62,0xa5,0xfe,0xa9,0x18,0xe1]
          vcvtbf162hf8	xmm20 {k1} {z}, ymm17

// CHECK: vcvtbf162hf8	xmm22, ymmword ptr [rbp + 8*r14 + 268435456]
// CHECK: encoding: [0x62,0xa5,0xfe,0x28,0x18,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vcvtbf162hf8	xmm22, ymmword ptr [rbp + 8*r14 + 268435456]

// CHECK: vcvtbf162hf8	xmm25 {k1}, ymmword ptr [r8 + 4*rax + 291]
// CHECK: encoding: [0x62,0x45,0xfe,0x29,0x18,0x8c,0x80,0x23,0x01,0x00,0x00]
          vcvtbf162hf8	xmm25 {k1}, ymmword ptr [r8 + 4*rax + 291]

// CHECK: vcvtbf162hf8	xmm28 {k1} {z}, ymmword ptr [2*rbp - 512]
// CHECK: encoding: [0x62,0x65,0xfe,0xa9,0x18,0x24,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbf162hf8	xmm28 {k1} {z}, ymmword ptr [2*rbp - 512]

// CHECK: vcvtbf162hf8	xmm30, word ptr [rip]{1to16}
// CHECK: encoding: [0x62,0x65,0xfe,0x38,0x18,0x35,0x00,0x00,0x00,0x00]
          vcvtbf162hf8	xmm30, word ptr [rip]{1to16}

// CHECK: vcvtbf162hf8	xmm3 {k1}, word ptr [rcx + 1024]{1to16}
// CHECK: encoding: [0x62,0xf5,0xfe,0x39,0x18,0x99,0x00,0x04,0x00,0x00]
          vcvtbf162hf8	xmm3 {k1}, word ptr [rcx + 1024]{1to16}

// CHECK: vcvtbf162hf8	xmm8 {k1} {z}, word ptr [rdx - 256]{1to16}
// CHECK: encoding: [0x62,0x75,0xfe,0xb9,0x18,0x42,0x80]
          vcvtbf162hf8	xmm8 {k1} {z}, word ptr [rdx - 256]{1to16}

// CHECK: vcvtbf162hf8	ymm6, zmm2
// CHECK: encoding: [0x62,0xf5,0xfe,0x48,0x18,0xf2]
          vcvtbf162hf8	ymm6, zmm2

// CHECK: vcvtbf162hf8	ymm14 {k1}, zmm11
// CHECK: encoding: [0x62,0x55,0xfe,0x49,0x18,0xf3]
          vcvtbf162hf8	ymm14 {k1}, zmm11

// CHECK: vcvtbf162hf8	ymm20 {k1} {z}, zmm17
// CHECK: encoding: [0x62,0xa5,0xfe,0xc9,0x18,0xe1]
          vcvtbf162hf8	ymm20 {k1} {z}, zmm17

// CHECK: vcvtbf162hf8	ymm22, zmmword ptr [rbp + 8*r14 + 268435456]
// CHECK: encoding: [0x62,0xa5,0xfe,0x48,0x18,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vcvtbf162hf8	ymm22, zmmword ptr [rbp + 8*r14 + 268435456]

// CHECK: vcvtbf162hf8	ymm25 {k1}, zmmword ptr [r8 + 4*rax + 291]
// CHECK: encoding: [0x62,0x45,0xfe,0x49,0x18,0x8c,0x80,0x23,0x01,0x00,0x00]
          vcvtbf162hf8	ymm25 {k1}, zmmword ptr [r8 + 4*rax + 291]

// CHECK: vcvtbf162hf8	ymm28 {k1} {z}, zmmword ptr [2*rbp - 512]
// CHECK: encoding: [0x62,0x65,0xfe,0xc9,0x18,0x24,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbf162hf8	ymm28 {k1} {z}, zmmword ptr [2*rbp - 512]

// CHECK: vcvtbf162hf8	ymm30, word ptr [rip]{1to32}
// CHECK: encoding: [0x62,0x65,0xfe,0x58,0x18,0x35,0x00,0x00,0x00,0x00]
          vcvtbf162hf8	ymm30, word ptr [rip]{1to32}

// CHECK: vcvtbf162hf8	ymm3 {k1}, word ptr [rcx + 1024]{1to32}
// CHECK: encoding: [0x62,0xf5,0xfe,0x59,0x18,0x99,0x00,0x04,0x00,0x00]
          vcvtbf162hf8	ymm3 {k1}, word ptr [rcx + 1024]{1to32}

// CHECK: vcvtbf162hf8	ymm8 {k1} {z}, word ptr [rdx - 256]{1to32}
// CHECK: encoding: [0x62,0x75,0xfe,0xd9,0x18,0x42,0x80]
          vcvtbf162hf8	ymm8 {k1} {z}, word ptr [rdx - 256]{1to32}

// CHECK: vcvtbf162hf8s	xmm6, xmm2
// CHECK: encoding: [0x62,0xf5,0xfe,0x08,0x1b,0xf2]
          vcvtbf162hf8s	xmm6, xmm2

// CHECK: vcvtbf162hf8s	xmm14 {k1}, xmm11
// CHECK: encoding: [0x62,0x55,0xfe,0x09,0x1b,0xf3]
          vcvtbf162hf8s	xmm14 {k1}, xmm11

// CHECK: vcvtbf162hf8s	xmm20 {k1} {z}, xmm17
// CHECK: encoding: [0x62,0xa5,0xfe,0x89,0x1b,0xe1]
          vcvtbf162hf8s	xmm20 {k1} {z}, xmm17

// CHECK: vcvtbf162hf8s	xmm22, xmmword ptr [rbp + 8*r14 + 268435456]
// CHECK: encoding: [0x62,0xa5,0xfe,0x08,0x1b,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vcvtbf162hf8s	xmm22, xmmword ptr [rbp + 8*r14 + 268435456]

// CHECK: vcvtbf162hf8s	xmm25 {k1}, xmmword ptr [r8 + 4*rax + 291]
// CHECK: encoding: [0x62,0x45,0xfe,0x09,0x1b,0x8c,0x80,0x23,0x01,0x00,0x00]
          vcvtbf162hf8s	xmm25 {k1}, xmmword ptr [r8 + 4*rax + 291]

// CHECK: vcvtbf162hf8s	xmm28 {k1} {z}, xmmword ptr [2*rbp - 512]
// CHECK: encoding: [0x62,0x65,0xfe,0x89,0x1b,0x24,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbf162hf8s	xmm28 {k1} {z}, xmmword ptr [2*rbp - 512]

// CHECK: vcvtbf162hf8s	xmm30, word ptr [rip]{1to8}
// CHECK: encoding: [0x62,0x65,0xfe,0x18,0x1b,0x35,0x00,0x00,0x00,0x00]
          vcvtbf162hf8s	xmm30, word ptr [rip]{1to8}

// CHECK: vcvtbf162hf8s	xmm3 {k1}, word ptr [rcx + 1024]{1to8}
// CHECK: encoding: [0x62,0xf5,0xfe,0x19,0x1b,0x99,0x00,0x04,0x00,0x00]
          vcvtbf162hf8s	xmm3 {k1}, word ptr [rcx + 1024]{1to8}

// CHECK: vcvtbf162hf8s	xmm8 {k1} {z}, word ptr [rdx - 256]{1to8}
// CHECK: encoding: [0x62,0x75,0xfe,0x99,0x1b,0x42,0x80]
          vcvtbf162hf8s	xmm8 {k1} {z}, word ptr [rdx - 256]{1to8}

// CHECK: vcvtbf162hf8s	xmm6, ymm2
// CHECK: encoding: [0x62,0xf5,0xfe,0x28,0x1b,0xf2]
          vcvtbf162hf8s	xmm6, ymm2

// CHECK: vcvtbf162hf8s	xmm14 {k1}, ymm11
// CHECK: encoding: [0x62,0x55,0xfe,0x29,0x1b,0xf3]
          vcvtbf162hf8s	xmm14 {k1}, ymm11

// CHECK: vcvtbf162hf8s	xmm20 {k1} {z}, ymm17
// CHECK: encoding: [0x62,0xa5,0xfe,0xa9,0x1b,0xe1]
          vcvtbf162hf8s	xmm20 {k1} {z}, ymm17

// CHECK: vcvtbf162hf8s	xmm22, ymmword ptr [rbp + 8*r14 + 268435456]
// CHECK: encoding: [0x62,0xa5,0xfe,0x28,0x1b,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vcvtbf162hf8s	xmm22, ymmword ptr [rbp + 8*r14 + 268435456]

// CHECK: vcvtbf162hf8s	xmm25 {k1}, ymmword ptr [r8 + 4*rax + 291]
// CHECK: encoding: [0x62,0x45,0xfe,0x29,0x1b,0x8c,0x80,0x23,0x01,0x00,0x00]
          vcvtbf162hf8s	xmm25 {k1}, ymmword ptr [r8 + 4*rax + 291]

// CHECK: vcvtbf162hf8s	xmm28 {k1} {z}, ymmword ptr [2*rbp - 512]
// CHECK: encoding: [0x62,0x65,0xfe,0xa9,0x1b,0x24,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbf162hf8s	xmm28 {k1} {z}, ymmword ptr [2*rbp - 512]

// CHECK: vcvtbf162hf8s	xmm30, word ptr [rip]{1to16}
// CHECK: encoding: [0x62,0x65,0xfe,0x38,0x1b,0x35,0x00,0x00,0x00,0x00]
          vcvtbf162hf8s	xmm30, word ptr [rip]{1to16}

// CHECK: vcvtbf162hf8s	xmm3 {k1}, word ptr [rcx + 1024]{1to16}
// CHECK: encoding: [0x62,0xf5,0xfe,0x39,0x1b,0x99,0x00,0x04,0x00,0x00]
          vcvtbf162hf8s	xmm3 {k1}, word ptr [rcx + 1024]{1to16}

// CHECK: vcvtbf162hf8s	xmm8 {k1} {z}, word ptr [rdx - 256]{1to16}
// CHECK: encoding: [0x62,0x75,0xfe,0xb9,0x1b,0x42,0x80]
          vcvtbf162hf8s	xmm8 {k1} {z}, word ptr [rdx - 256]{1to16}

// CHECK: vcvtbf162hf8s	ymm6, zmm2
// CHECK: encoding: [0x62,0xf5,0xfe,0x48,0x1b,0xf2]
          vcvtbf162hf8s	ymm6, zmm2

// CHECK: vcvtbf162hf8s	ymm14 {k1}, zmm11
// CHECK: encoding: [0x62,0x55,0xfe,0x49,0x1b,0xf3]
          vcvtbf162hf8s	ymm14 {k1}, zmm11

// CHECK: vcvtbf162hf8s	ymm20 {k1} {z}, zmm17
// CHECK: encoding: [0x62,0xa5,0xfe,0xc9,0x1b,0xe1]
          vcvtbf162hf8s	ymm20 {k1} {z}, zmm17

// CHECK: vcvtbf162hf8s	ymm22, zmmword ptr [rbp + 8*r14 + 268435456]
// CHECK: encoding: [0x62,0xa5,0xfe,0x48,0x1b,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vcvtbf162hf8s	ymm22, zmmword ptr [rbp + 8*r14 + 268435456]

// CHECK: vcvtbf162hf8s	ymm25 {k1}, zmmword ptr [r8 + 4*rax + 291]
// CHECK: encoding: [0x62,0x45,0xfe,0x49,0x1b,0x8c,0x80,0x23,0x01,0x00,0x00]
          vcvtbf162hf8s	ymm25 {k1}, zmmword ptr [r8 + 4*rax + 291]

// CHECK: vcvtbf162hf8s	ymm28 {k1} {z}, zmmword ptr [2*rbp - 512]
// CHECK: encoding: [0x62,0x65,0xfe,0xc9,0x1b,0x24,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbf162hf8s	ymm28 {k1} {z}, zmmword ptr [2*rbp - 512]

// CHECK: vcvtbf162hf8s	ymm30, word ptr [rip]{1to32}
// CHECK: encoding: [0x62,0x65,0xfe,0x58,0x1b,0x35,0x00,0x00,0x00,0x00]
          vcvtbf162hf8s	ymm30, word ptr [rip]{1to32}

// CHECK: vcvtbf162hf8s	ymm3 {k1}, word ptr [rcx + 1024]{1to32}
// CHECK: encoding: [0x62,0xf5,0xfe,0x59,0x1b,0x99,0x00,0x04,0x00,0x00]
          vcvtbf162hf8s	ymm3 {k1}, word ptr [rcx + 1024]{1to32}

// CHECK: vcvtbf162hf8s	ymm8 {k1} {z}, word ptr [rdx - 256]{1to32}
// CHECK: encoding: [0x62,0x75,0xfe,0xd9,0x1b,0x42,0x80]
          vcvtbf162hf8s	ymm8 {k1} {z}, word ptr [rdx - 256]{1to32}

// CHECK: vcvtbf162uf8	xmm6, xmm2
// CHECK: encoding: [0x62,0xf5,0xfe,0x08,0x16,0xf2]
          vcvtbf162uf8	xmm6, xmm2

// CHECK: vcvtbf162uf8	xmm14 {k1}, xmm11
// CHECK: encoding: [0x62,0x55,0xfe,0x09,0x16,0xf3]
          vcvtbf162uf8	xmm14 {k1}, xmm11

// CHECK: vcvtbf162uf8	xmm20 {k1} {z}, xmm17
// CHECK: encoding: [0x62,0xa5,0xfe,0x89,0x16,0xe1]
          vcvtbf162uf8	xmm20 {k1} {z}, xmm17

// CHECK: vcvtbf162uf8	xmm22, xmmword ptr [rbp + 8*r14 + 268435456]
// CHECK: encoding: [0x62,0xa5,0xfe,0x08,0x16,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vcvtbf162uf8	xmm22, xmmword ptr [rbp + 8*r14 + 268435456]

// CHECK: vcvtbf162uf8	xmm25 {k1}, xmmword ptr [r8 + 4*rax + 291]
// CHECK: encoding: [0x62,0x45,0xfe,0x09,0x16,0x8c,0x80,0x23,0x01,0x00,0x00]
          vcvtbf162uf8	xmm25 {k1}, xmmword ptr [r8 + 4*rax + 291]

// CHECK: vcvtbf162uf8	xmm28 {k1} {z}, xmmword ptr [2*rbp - 512]
// CHECK: encoding: [0x62,0x65,0xfe,0x89,0x16,0x24,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbf162uf8	xmm28 {k1} {z}, xmmword ptr [2*rbp - 512]

// CHECK: vcvtbf162uf8	xmm30, word ptr [rip]{1to8}
// CHECK: encoding: [0x62,0x65,0xfe,0x18,0x16,0x35,0x00,0x00,0x00,0x00]
          vcvtbf162uf8	xmm30, word ptr [rip]{1to8}

// CHECK: vcvtbf162uf8	xmm3 {k1}, word ptr [rcx + 1024]{1to8}
// CHECK: encoding: [0x62,0xf5,0xfe,0x19,0x16,0x99,0x00,0x04,0x00,0x00]
          vcvtbf162uf8	xmm3 {k1}, word ptr [rcx + 1024]{1to8}

// CHECK: vcvtbf162uf8	xmm8 {k1} {z}, word ptr [rdx - 256]{1to8}
// CHECK: encoding: [0x62,0x75,0xfe,0x99,0x16,0x42,0x80]
          vcvtbf162uf8	xmm8 {k1} {z}, word ptr [rdx - 256]{1to8}

// CHECK: vcvtbf162uf8	xmm6, ymm2
// CHECK: encoding: [0x62,0xf5,0xfe,0x28,0x16,0xf2]
          vcvtbf162uf8	xmm6, ymm2

// CHECK: vcvtbf162uf8	xmm14 {k1}, ymm11
// CHECK: encoding: [0x62,0x55,0xfe,0x29,0x16,0xf3]
          vcvtbf162uf8	xmm14 {k1}, ymm11

// CHECK: vcvtbf162uf8	xmm20 {k1} {z}, ymm17
// CHECK: encoding: [0x62,0xa5,0xfe,0xa9,0x16,0xe1]
          vcvtbf162uf8	xmm20 {k1} {z}, ymm17

// CHECK: vcvtbf162uf8	xmm22, ymmword ptr [rbp + 8*r14 + 268435456]
// CHECK: encoding: [0x62,0xa5,0xfe,0x28,0x16,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vcvtbf162uf8	xmm22, ymmword ptr [rbp + 8*r14 + 268435456]

// CHECK: vcvtbf162uf8	xmm25 {k1}, ymmword ptr [r8 + 4*rax + 291]
// CHECK: encoding: [0x62,0x45,0xfe,0x29,0x16,0x8c,0x80,0x23,0x01,0x00,0x00]
          vcvtbf162uf8	xmm25 {k1}, ymmword ptr [r8 + 4*rax + 291]

// CHECK: vcvtbf162uf8	xmm28 {k1} {z}, ymmword ptr [2*rbp - 512]
// CHECK: encoding: [0x62,0x65,0xfe,0xa9,0x16,0x24,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbf162uf8	xmm28 {k1} {z}, ymmword ptr [2*rbp - 512]

// CHECK: vcvtbf162uf8	xmm30, word ptr [rip]{1to16}
// CHECK: encoding: [0x62,0x65,0xfe,0x38,0x16,0x35,0x00,0x00,0x00,0x00]
          vcvtbf162uf8	xmm30, word ptr [rip]{1to16}

// CHECK: vcvtbf162uf8	xmm3 {k1}, word ptr [rcx + 1024]{1to16}
// CHECK: encoding: [0x62,0xf5,0xfe,0x39,0x16,0x99,0x00,0x04,0x00,0x00]
          vcvtbf162uf8	xmm3 {k1}, word ptr [rcx + 1024]{1to16}

// CHECK: vcvtbf162uf8	xmm8 {k1} {z}, word ptr [rdx - 256]{1to16}
// CHECK: encoding: [0x62,0x75,0xfe,0xb9,0x16,0x42,0x80]
          vcvtbf162uf8	xmm8 {k1} {z}, word ptr [rdx - 256]{1to16}

// CHECK: vcvtbf162uf8	ymm6, zmm2
// CHECK: encoding: [0x62,0xf5,0xfe,0x48,0x16,0xf2]
          vcvtbf162uf8	ymm6, zmm2

// CHECK: vcvtbf162uf8	ymm14 {k1}, zmm11
// CHECK: encoding: [0x62,0x55,0xfe,0x49,0x16,0xf3]
          vcvtbf162uf8	ymm14 {k1}, zmm11

// CHECK: vcvtbf162uf8	ymm20 {k1} {z}, zmm17
// CHECK: encoding: [0x62,0xa5,0xfe,0xc9,0x16,0xe1]
          vcvtbf162uf8	ymm20 {k1} {z}, zmm17

// CHECK: vcvtbf162uf8	ymm22, zmmword ptr [rbp + 8*r14 + 268435456]
// CHECK: encoding: [0x62,0xa5,0xfe,0x48,0x16,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vcvtbf162uf8	ymm22, zmmword ptr [rbp + 8*r14 + 268435456]

// CHECK: vcvtbf162uf8	ymm25 {k1}, zmmword ptr [r8 + 4*rax + 291]
// CHECK: encoding: [0x62,0x45,0xfe,0x49,0x16,0x8c,0x80,0x23,0x01,0x00,0x00]
          vcvtbf162uf8	ymm25 {k1}, zmmword ptr [r8 + 4*rax + 291]

// CHECK: vcvtbf162uf8	ymm28 {k1} {z}, zmmword ptr [2*rbp - 512]
// CHECK: encoding: [0x62,0x65,0xfe,0xc9,0x16,0x24,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbf162uf8	ymm28 {k1} {z}, zmmword ptr [2*rbp - 512]

// CHECK: vcvtbf162uf8	ymm30, word ptr [rip]{1to32}
// CHECK: encoding: [0x62,0x65,0xfe,0x58,0x16,0x35,0x00,0x00,0x00,0x00]
          vcvtbf162uf8	ymm30, word ptr [rip]{1to32}

// CHECK: vcvtbf162uf8	ymm3 {k1}, word ptr [rcx + 1024]{1to32}
// CHECK: encoding: [0x62,0xf5,0xfe,0x59,0x16,0x99,0x00,0x04,0x00,0x00]
          vcvtbf162uf8	ymm3 {k1}, word ptr [rcx + 1024]{1to32}

// CHECK: vcvtbf162uf8	ymm8 {k1} {z}, word ptr [rdx - 256]{1to32}
// CHECK: encoding: [0x62,0x75,0xfe,0xd9,0x16,0x42,0x80]
          vcvtbf162uf8	ymm8 {k1} {z}, word ptr [rdx - 256]{1to32}

// CHECK: vcvtbf162uf8s	xmm6, xmm2
// CHECK: encoding: [0x62,0xf5,0xfe,0x08,0x17,0xf2]
          vcvtbf162uf8s	xmm6, xmm2

// CHECK: vcvtbf162uf8s	xmm14 {k1}, xmm11
// CHECK: encoding: [0x62,0x55,0xfe,0x09,0x17,0xf3]
          vcvtbf162uf8s	xmm14 {k1}, xmm11

// CHECK: vcvtbf162uf8s	xmm20 {k1} {z}, xmm17
// CHECK: encoding: [0x62,0xa5,0xfe,0x89,0x17,0xe1]
          vcvtbf162uf8s	xmm20 {k1} {z}, xmm17

// CHECK: vcvtbf162uf8s	xmm22, xmmword ptr [rbp + 8*r14 + 268435456]
// CHECK: encoding: [0x62,0xa5,0xfe,0x08,0x17,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vcvtbf162uf8s	xmm22, xmmword ptr [rbp + 8*r14 + 268435456]

// CHECK: vcvtbf162uf8s	xmm25 {k1}, xmmword ptr [r8 + 4*rax + 291]
// CHECK: encoding: [0x62,0x45,0xfe,0x09,0x17,0x8c,0x80,0x23,0x01,0x00,0x00]
          vcvtbf162uf8s	xmm25 {k1}, xmmword ptr [r8 + 4*rax + 291]

// CHECK: vcvtbf162uf8s	xmm28 {k1} {z}, xmmword ptr [2*rbp - 512]
// CHECK: encoding: [0x62,0x65,0xfe,0x89,0x17,0x24,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbf162uf8s	xmm28 {k1} {z}, xmmword ptr [2*rbp - 512]

// CHECK: vcvtbf162uf8s	xmm30, word ptr [rip]{1to8}
// CHECK: encoding: [0x62,0x65,0xfe,0x18,0x17,0x35,0x00,0x00,0x00,0x00]
          vcvtbf162uf8s	xmm30, word ptr [rip]{1to8}

// CHECK: vcvtbf162uf8s	xmm3 {k1}, word ptr [rcx + 1024]{1to8}
// CHECK: encoding: [0x62,0xf5,0xfe,0x19,0x17,0x99,0x00,0x04,0x00,0x00]
          vcvtbf162uf8s	xmm3 {k1}, word ptr [rcx + 1024]{1to8}

// CHECK: vcvtbf162uf8s	xmm8 {k1} {z}, word ptr [rdx - 256]{1to8}
// CHECK: encoding: [0x62,0x75,0xfe,0x99,0x17,0x42,0x80]
          vcvtbf162uf8s	xmm8 {k1} {z}, word ptr [rdx - 256]{1to8}

// CHECK: vcvtbf162uf8s	xmm6, ymm2
// CHECK: encoding: [0x62,0xf5,0xfe,0x28,0x17,0xf2]
          vcvtbf162uf8s	xmm6, ymm2

// CHECK: vcvtbf162uf8s	xmm14 {k1}, ymm11
// CHECK: encoding: [0x62,0x55,0xfe,0x29,0x17,0xf3]
          vcvtbf162uf8s	xmm14 {k1}, ymm11

// CHECK: vcvtbf162uf8s	xmm20 {k1} {z}, ymm17
// CHECK: encoding: [0x62,0xa5,0xfe,0xa9,0x17,0xe1]
          vcvtbf162uf8s	xmm20 {k1} {z}, ymm17

// CHECK: vcvtbf162uf8s	xmm22, ymmword ptr [rbp + 8*r14 + 268435456]
// CHECK: encoding: [0x62,0xa5,0xfe,0x28,0x17,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vcvtbf162uf8s	xmm22, ymmword ptr [rbp + 8*r14 + 268435456]

// CHECK: vcvtbf162uf8s	xmm25 {k1}, ymmword ptr [r8 + 4*rax + 291]
// CHECK: encoding: [0x62,0x45,0xfe,0x29,0x17,0x8c,0x80,0x23,0x01,0x00,0x00]
          vcvtbf162uf8s	xmm25 {k1}, ymmword ptr [r8 + 4*rax + 291]

// CHECK: vcvtbf162uf8s	xmm28 {k1} {z}, ymmword ptr [2*rbp - 512]
// CHECK: encoding: [0x62,0x65,0xfe,0xa9,0x17,0x24,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbf162uf8s	xmm28 {k1} {z}, ymmword ptr [2*rbp - 512]

// CHECK: vcvtbf162uf8s	xmm30, word ptr [rip]{1to16}
// CHECK: encoding: [0x62,0x65,0xfe,0x38,0x17,0x35,0x00,0x00,0x00,0x00]
          vcvtbf162uf8s	xmm30, word ptr [rip]{1to16}

// CHECK: vcvtbf162uf8s	xmm3 {k1}, word ptr [rcx + 1024]{1to16}
// CHECK: encoding: [0x62,0xf5,0xfe,0x39,0x17,0x99,0x00,0x04,0x00,0x00]
          vcvtbf162uf8s	xmm3 {k1}, word ptr [rcx + 1024]{1to16}

// CHECK: vcvtbf162uf8s	xmm8 {k1} {z}, word ptr [rdx - 256]{1to16}
// CHECK: encoding: [0x62,0x75,0xfe,0xb9,0x17,0x42,0x80]
          vcvtbf162uf8s	xmm8 {k1} {z}, word ptr [rdx - 256]{1to16}

// CHECK: vcvtbf162uf8s	ymm6, zmm2
// CHECK: encoding: [0x62,0xf5,0xfe,0x48,0x17,0xf2]
          vcvtbf162uf8s	ymm6, zmm2

// CHECK: vcvtbf162uf8s	ymm14 {k1}, zmm11
// CHECK: encoding: [0x62,0x55,0xfe,0x49,0x17,0xf3]
          vcvtbf162uf8s	ymm14 {k1}, zmm11

// CHECK: vcvtbf162uf8s	ymm20 {k1} {z}, zmm17
// CHECK: encoding: [0x62,0xa5,0xfe,0xc9,0x17,0xe1]
          vcvtbf162uf8s	ymm20 {k1} {z}, zmm17

// CHECK: vcvtbf162uf8s	ymm22, zmmword ptr [rbp + 8*r14 + 268435456]
// CHECK: encoding: [0x62,0xa5,0xfe,0x48,0x17,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vcvtbf162uf8s	ymm22, zmmword ptr [rbp + 8*r14 + 268435456]

// CHECK: vcvtbf162uf8s	ymm25 {k1}, zmmword ptr [r8 + 4*rax + 291]
// CHECK: encoding: [0x62,0x45,0xfe,0x49,0x17,0x8c,0x80,0x23,0x01,0x00,0x00]
          vcvtbf162uf8s	ymm25 {k1}, zmmword ptr [r8 + 4*rax + 291]

// CHECK: vcvtbf162uf8s	ymm28 {k1} {z}, zmmword ptr [2*rbp - 512]
// CHECK: encoding: [0x62,0x65,0xfe,0xc9,0x17,0x24,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbf162uf8s	ymm28 {k1} {z}, zmmword ptr [2*rbp - 512]

// CHECK: vcvtbf162uf8s	ymm30, word ptr [rip]{1to32}
// CHECK: encoding: [0x62,0x65,0xfe,0x58,0x17,0x35,0x00,0x00,0x00,0x00]
          vcvtbf162uf8s	ymm30, word ptr [rip]{1to32}

// CHECK: vcvtbf162uf8s	ymm3 {k1}, word ptr [rcx + 1024]{1to32}
// CHECK: encoding: [0x62,0xf5,0xfe,0x59,0x17,0x99,0x00,0x04,0x00,0x00]
          vcvtbf162uf8s	ymm3 {k1}, word ptr [rcx + 1024]{1to32}

// CHECK: vcvtbf162uf8s	ymm8 {k1} {z}, word ptr [rdx - 256]{1to32}
// CHECK: encoding: [0x62,0x75,0xfe,0xd9,0x17,0x42,0x80]
          vcvtbf162uf8s	ymm8 {k1} {z}, word ptr [rdx - 256]{1to32}

// CHECK: vcvt2bf162bf8	xmm11, xmm6, xmm2
// CHECK: encoding: [0x62,0x72,0xcf,0x08,0x74,0xda]
          vcvt2bf162bf8	xmm11, xmm6, xmm2

// CHECK: vcvt2bf162bf8	xmm20 {k1}, xmm17, xmm14
// CHECK: encoding: [0x62,0xc2,0xf7,0x01,0x74,0xe6]
          vcvt2bf162bf8	xmm20 {k1}, xmm17, xmm14

// CHECK: vcvt2bf162bf8	xmm28 {k1} {z}, xmm25, xmm22
// CHECK: encoding: [0x62,0x22,0xb7,0x81,0x74,0xe6]
          vcvt2bf162bf8	xmm28 {k1} {z}, xmm25, xmm22

// CHECK: vcvt2bf162bf8	xmm3, xmm30, xmmword ptr [rbp + 8*r14 + 268435456]
// CHECK: encoding: [0x62,0xb2,0x8f,0x00,0x74,0x9c,0xf5,0x00,0x00,0x00,0x10]
          vcvt2bf162bf8	xmm3, xmm30, xmmword ptr [rbp + 8*r14 + 268435456]

// CHECK: vcvt2bf162bf8	xmm2 {k1}, xmm8, xmmword ptr [r8 + 4*rax + 291]
// CHECK: encoding: [0x62,0xd2,0xbf,0x09,0x74,0x94,0x80,0x23,0x01,0x00,0x00]
          vcvt2bf162bf8	xmm2 {k1}, xmm8, xmmword ptr [r8 + 4*rax + 291]

// CHECK: vcvt2bf162bf8	xmm11 {k1} {z}, xmm6, xmmword ptr [2*rbp - 512]
// CHECK: encoding: [0x62,0x72,0xcf,0x89,0x74,0x1c,0x6d,0x00,0xfe,0xff,0xff]
          vcvt2bf162bf8	xmm11 {k1} {z}, xmm6, xmmword ptr [2*rbp - 512]

// CHECK: vcvt2bf162bf8	xmm17, xmm14, word ptr [rip]{1to8}
// CHECK: encoding: [0x62,0xe2,0x8f,0x18,0x74,0x0d,0x00,0x00,0x00,0x00]
          vcvt2bf162bf8	xmm17, xmm14, word ptr [rip]{1to8}

// CHECK: vcvt2bf162bf8	xmm22 {k1}, xmm20, word ptr [rcx + 1024]{1to8}
// CHECK: encoding: [0x62,0xe2,0xdf,0x11,0x74,0xb1,0x00,0x04,0x00,0x00]
          vcvt2bf162bf8	xmm22 {k1}, xmm20, word ptr [rcx + 1024]{1to8}

// CHECK: vcvt2bf162bf8	xmm28 {k1} {z}, xmm25, word ptr [rdx - 256]{1to8}
// CHECK: encoding: [0x62,0x62,0xb7,0x91,0x74,0x62,0x80]
          vcvt2bf162bf8	xmm28 {k1} {z}, xmm25, word ptr [rdx - 256]{1to8}

// CHECK: vcvt2bf162bf8	ymm8, ymm3, ymm30
// CHECK: encoding: [0x62,0x12,0xe7,0x28,0x74,0xc6]
          vcvt2bf162bf8	ymm8, ymm3, ymm30

// CHECK: vcvt2bf162bf8	ymm11 {k1}, ymm6, ymm2
// CHECK: encoding: [0x62,0x72,0xcf,0x29,0x74,0xda]
          vcvt2bf162bf8	ymm11 {k1}, ymm6, ymm2

// CHECK: vcvt2bf162bf8	ymm20 {k1} {z}, ymm17, ymm14
// CHECK: encoding: [0x62,0xc2,0xf7,0xa1,0x74,0xe6]
          vcvt2bf162bf8	ymm20 {k1} {z}, ymm17, ymm14

// CHECK: vcvt2bf162bf8	ymm25, ymm22, ymmword ptr [rbp + 8*r14 + 268435456]
// CHECK: encoding: [0x62,0x22,0xcf,0x20,0x74,0x8c,0xf5,0x00,0x00,0x00,0x10]
          vcvt2bf162bf8	ymm25, ymm22, ymmword ptr [rbp + 8*r14 + 268435456]

// CHECK: vcvt2bf162bf8	ymm30 {k1}, ymm28, ymmword ptr [r8 + 4*rax + 291]
// CHECK: encoding: [0x62,0x42,0x9f,0x21,0x74,0xb4,0x80,0x23,0x01,0x00,0x00]
          vcvt2bf162bf8	ymm30 {k1}, ymm28, ymmword ptr [r8 + 4*rax + 291]

// CHECK: vcvt2bf162bf8	ymm8 {k1} {z}, ymm3, ymmword ptr [2*rbp - 512]
// CHECK: encoding: [0x62,0x72,0xe7,0xa9,0x74,0x04,0x6d,0x00,0xfe,0xff,0xff]
          vcvt2bf162bf8	ymm8 {k1} {z}, ymm3, ymmword ptr [2*rbp - 512]

// CHECK: vcvt2bf162bf8	ymm6, ymm2, word ptr [rip]{1to16}
// CHECK: encoding: [0x62,0xf2,0xef,0x38,0x74,0x35,0x00,0x00,0x00,0x00]
          vcvt2bf162bf8	ymm6, ymm2, word ptr [rip]{1to16}

// CHECK: vcvt2bf162bf8	ymm14 {k1}, ymm11, word ptr [rcx + 1024]{1to16}
// CHECK: encoding: [0x62,0x72,0xa7,0x39,0x74,0xb1,0x00,0x04,0x00,0x00]
          vcvt2bf162bf8	ymm14 {k1}, ymm11, word ptr [rcx + 1024]{1to16}

// CHECK: vcvt2bf162bf8	ymm20 {k1} {z}, ymm17, word ptr [rdx - 256]{1to16}
// CHECK: encoding: [0x62,0xe2,0xf7,0xb1,0x74,0x62,0x80]
          vcvt2bf162bf8	ymm20 {k1} {z}, ymm17, word ptr [rdx - 256]{1to16}

// CHECK: vcvt2bf162bf8	zmm28, zmm25, zmm22
// CHECK: encoding: [0x62,0x22,0xb7,0x40,0x74,0xe6]
          vcvt2bf162bf8	zmm28, zmm25, zmm22

// CHECK: vcvt2bf162bf8	zmm8 {k1}, zmm3, zmm30
// CHECK: encoding: [0x62,0x12,0xe7,0x49,0x74,0xc6]
          vcvt2bf162bf8	zmm8 {k1}, zmm3, zmm30

// CHECK: vcvt2bf162bf8	zmm11 {k1} {z}, zmm6, zmm2
// CHECK: encoding: [0x62,0x72,0xcf,0xc9,0x74,0xda]
          vcvt2bf162bf8	zmm11 {k1} {z}, zmm6, zmm2

// CHECK: vcvt2bf162bf8	zmm17, zmm14, zmmword ptr [rbp + 8*r14 + 268435456]
// CHECK: encoding: [0x62,0xa2,0x8f,0x48,0x74,0x8c,0xf5,0x00,0x00,0x00,0x10]
          vcvt2bf162bf8	zmm17, zmm14, zmmword ptr [rbp + 8*r14 + 268435456]

// CHECK: vcvt2bf162bf8	zmm22 {k1}, zmm20, zmmword ptr [r8 + 4*rax + 291]
// CHECK: encoding: [0x62,0xc2,0xdf,0x41,0x74,0xb4,0x80,0x23,0x01,0x00,0x00]
          vcvt2bf162bf8	zmm22 {k1}, zmm20, zmmword ptr [r8 + 4*rax + 291]

// CHECK: vcvt2bf162bf8	zmm28 {k1} {z}, zmm25, zmmword ptr [2*rbp - 512]
// CHECK: encoding: [0x62,0x62,0xb7,0xc1,0x74,0x24,0x6d,0x00,0xfe,0xff,0xff]
          vcvt2bf162bf8	zmm28 {k1} {z}, zmm25, zmmword ptr [2*rbp - 512]

// CHECK: vcvt2bf162bf8	zmm3, zmm30, word ptr [rip]{1to32}
// CHECK: encoding: [0x62,0xf2,0x8f,0x50,0x74,0x1d,0x00,0x00,0x00,0x00]
          vcvt2bf162bf8	zmm3, zmm30, word ptr [rip]{1to32}

// CHECK: vcvt2bf162bf8	zmm2 {k1}, zmm8, word ptr [rcx + 1024]{1to32}
// CHECK: encoding: [0x62,0xf2,0xbf,0x59,0x74,0x91,0x00,0x04,0x00,0x00]
          vcvt2bf162bf8	zmm2 {k1}, zmm8, word ptr [rcx + 1024]{1to32}

// CHECK: vcvt2bf162bf8	zmm11 {k1} {z}, zmm6, word ptr [rdx - 256]{1to32}
// CHECK: encoding: [0x62,0x72,0xcf,0xd9,0x74,0x5a,0x80]
          vcvt2bf162bf8	zmm11 {k1} {z}, zmm6, word ptr [rdx - 256]{1to32}

// CHECK: vcvt2bf162bf8s	xmm11, xmm6, xmm2
// CHECK: encoding: [0x62,0x75,0xcf,0x08,0x74,0xda]
          vcvt2bf162bf8s	xmm11, xmm6, xmm2

// CHECK: vcvt2bf162bf8s	xmm20 {k1}, xmm17, xmm14
// CHECK: encoding: [0x62,0xc5,0xf7,0x01,0x74,0xe6]
          vcvt2bf162bf8s	xmm20 {k1}, xmm17, xmm14

// CHECK: vcvt2bf162bf8s	xmm28 {k1} {z}, xmm25, xmm22
// CHECK: encoding: [0x62,0x25,0xb7,0x81,0x74,0xe6]
          vcvt2bf162bf8s	xmm28 {k1} {z}, xmm25, xmm22

// CHECK: vcvt2bf162bf8s	xmm3, xmm30, xmmword ptr [rbp + 8*r14 + 268435456]
// CHECK: encoding: [0x62,0xb5,0x8f,0x00,0x74,0x9c,0xf5,0x00,0x00,0x00,0x10]
          vcvt2bf162bf8s	xmm3, xmm30, xmmword ptr [rbp + 8*r14 + 268435456]

// CHECK: vcvt2bf162bf8s	xmm2 {k1}, xmm8, xmmword ptr [r8 + 4*rax + 291]
// CHECK: encoding: [0x62,0xd5,0xbf,0x09,0x74,0x94,0x80,0x23,0x01,0x00,0x00]
          vcvt2bf162bf8s	xmm2 {k1}, xmm8, xmmword ptr [r8 + 4*rax + 291]

// CHECK: vcvt2bf162bf8s	xmm11 {k1} {z}, xmm6, xmmword ptr [2*rbp - 512]
// CHECK: encoding: [0x62,0x75,0xcf,0x89,0x74,0x1c,0x6d,0x00,0xfe,0xff,0xff]
          vcvt2bf162bf8s	xmm11 {k1} {z}, xmm6, xmmword ptr [2*rbp - 512]

// CHECK: vcvt2bf162bf8s	xmm17, xmm14, word ptr [rip]{1to8}
// CHECK: encoding: [0x62,0xe5,0x8f,0x18,0x74,0x0d,0x00,0x00,0x00,0x00]
          vcvt2bf162bf8s	xmm17, xmm14, word ptr [rip]{1to8}

// CHECK: vcvt2bf162bf8s	xmm22 {k1}, xmm20, word ptr [rcx + 1024]{1to8}
// CHECK: encoding: [0x62,0xe5,0xdf,0x11,0x74,0xb1,0x00,0x04,0x00,0x00]
          vcvt2bf162bf8s	xmm22 {k1}, xmm20, word ptr [rcx + 1024]{1to8}

// CHECK: vcvt2bf162bf8s	xmm28 {k1} {z}, xmm25, word ptr [rdx - 256]{1to8}
// CHECK: encoding: [0x62,0x65,0xb7,0x91,0x74,0x62,0x80]
          vcvt2bf162bf8s	xmm28 {k1} {z}, xmm25, word ptr [rdx - 256]{1to8}

// CHECK: vcvt2bf162bf8s	ymm8, ymm3, ymm30
// CHECK: encoding: [0x62,0x15,0xe7,0x28,0x74,0xc6]
          vcvt2bf162bf8s	ymm8, ymm3, ymm30

// CHECK: vcvt2bf162bf8s	ymm11 {k1}, ymm6, ymm2
// CHECK: encoding: [0x62,0x75,0xcf,0x29,0x74,0xda]
          vcvt2bf162bf8s	ymm11 {k1}, ymm6, ymm2

// CHECK: vcvt2bf162bf8s	ymm20 {k1} {z}, ymm17, ymm14
// CHECK: encoding: [0x62,0xc5,0xf7,0xa1,0x74,0xe6]
          vcvt2bf162bf8s	ymm20 {k1} {z}, ymm17, ymm14

// CHECK: vcvt2bf162bf8s	ymm25, ymm22, ymmword ptr [rbp + 8*r14 + 268435456]
// CHECK: encoding: [0x62,0x25,0xcf,0x20,0x74,0x8c,0xf5,0x00,0x00,0x00,0x10]
          vcvt2bf162bf8s	ymm25, ymm22, ymmword ptr [rbp + 8*r14 + 268435456]

// CHECK: vcvt2bf162bf8s	ymm30 {k1}, ymm28, ymmword ptr [r8 + 4*rax + 291]
// CHECK: encoding: [0x62,0x45,0x9f,0x21,0x74,0xb4,0x80,0x23,0x01,0x00,0x00]
          vcvt2bf162bf8s	ymm30 {k1}, ymm28, ymmword ptr [r8 + 4*rax + 291]

// CHECK: vcvt2bf162bf8s	ymm8 {k1} {z}, ymm3, ymmword ptr [2*rbp - 512]
// CHECK: encoding: [0x62,0x75,0xe7,0xa9,0x74,0x04,0x6d,0x00,0xfe,0xff,0xff]
          vcvt2bf162bf8s	ymm8 {k1} {z}, ymm3, ymmword ptr [2*rbp - 512]

// CHECK: vcvt2bf162bf8s	ymm6, ymm2, word ptr [rip]{1to16}
// CHECK: encoding: [0x62,0xf5,0xef,0x38,0x74,0x35,0x00,0x00,0x00,0x00]
          vcvt2bf162bf8s	ymm6, ymm2, word ptr [rip]{1to16}

// CHECK: vcvt2bf162bf8s	ymm14 {k1}, ymm11, word ptr [rcx + 1024]{1to16}
// CHECK: encoding: [0x62,0x75,0xa7,0x39,0x74,0xb1,0x00,0x04,0x00,0x00]
          vcvt2bf162bf8s	ymm14 {k1}, ymm11, word ptr [rcx + 1024]{1to16}

// CHECK: vcvt2bf162bf8s	ymm20 {k1} {z}, ymm17, word ptr [rdx - 256]{1to16}
// CHECK: encoding: [0x62,0xe5,0xf7,0xb1,0x74,0x62,0x80]
          vcvt2bf162bf8s	ymm20 {k1} {z}, ymm17, word ptr [rdx - 256]{1to16}

// CHECK: vcvt2bf162bf8s	zmm28, zmm25, zmm22
// CHECK: encoding: [0x62,0x25,0xb7,0x40,0x74,0xe6]
          vcvt2bf162bf8s	zmm28, zmm25, zmm22

// CHECK: vcvt2bf162bf8s	zmm8 {k1}, zmm3, zmm30
// CHECK: encoding: [0x62,0x15,0xe7,0x49,0x74,0xc6]
          vcvt2bf162bf8s	zmm8 {k1}, zmm3, zmm30

// CHECK: vcvt2bf162bf8s	zmm11 {k1} {z}, zmm6, zmm2
// CHECK: encoding: [0x62,0x75,0xcf,0xc9,0x74,0xda]
          vcvt2bf162bf8s	zmm11 {k1} {z}, zmm6, zmm2

// CHECK: vcvt2bf162bf8s	zmm17, zmm14, zmmword ptr [rbp + 8*r14 + 268435456]
// CHECK: encoding: [0x62,0xa5,0x8f,0x48,0x74,0x8c,0xf5,0x00,0x00,0x00,0x10]
          vcvt2bf162bf8s	zmm17, zmm14, zmmword ptr [rbp + 8*r14 + 268435456]

// CHECK: vcvt2bf162bf8s	zmm22 {k1}, zmm20, zmmword ptr [r8 + 4*rax + 291]
// CHECK: encoding: [0x62,0xc5,0xdf,0x41,0x74,0xb4,0x80,0x23,0x01,0x00,0x00]
          vcvt2bf162bf8s	zmm22 {k1}, zmm20, zmmword ptr [r8 + 4*rax + 291]

// CHECK: vcvt2bf162bf8s	zmm28 {k1} {z}, zmm25, zmmword ptr [2*rbp - 512]
// CHECK: encoding: [0x62,0x65,0xb7,0xc1,0x74,0x24,0x6d,0x00,0xfe,0xff,0xff]
          vcvt2bf162bf8s	zmm28 {k1} {z}, zmm25, zmmword ptr [2*rbp - 512]

// CHECK: vcvt2bf162bf8s	zmm3, zmm30, word ptr [rip]{1to32}
// CHECK: encoding: [0x62,0xf5,0x8f,0x50,0x74,0x1d,0x00,0x00,0x00,0x00]
          vcvt2bf162bf8s	zmm3, zmm30, word ptr [rip]{1to32}

// CHECK: vcvt2bf162bf8s	zmm2 {k1}, zmm8, word ptr [rcx + 1024]{1to32}
// CHECK: encoding: [0x62,0xf5,0xbf,0x59,0x74,0x91,0x00,0x04,0x00,0x00]
          vcvt2bf162bf8s	zmm2 {k1}, zmm8, word ptr [rcx + 1024]{1to32}

// CHECK: vcvt2bf162bf8s	zmm11 {k1} {z}, zmm6, word ptr [rdx - 256]{1to32}
// CHECK: encoding: [0x62,0x75,0xcf,0xd9,0x74,0x5a,0x80]
          vcvt2bf162bf8s	zmm11 {k1} {z}, zmm6, word ptr [rdx - 256]{1to32}

// CHECK: vcvt2bf162hf8	xmm11, xmm6, xmm2
// CHECK: encoding: [0x62,0x75,0xcf,0x08,0x18,0xda]
          vcvt2bf162hf8	xmm11, xmm6, xmm2

// CHECK: vcvt2bf162hf8	xmm20 {k1}, xmm17, xmm14
// CHECK: encoding: [0x62,0xc5,0xf7,0x01,0x18,0xe6]
          vcvt2bf162hf8	xmm20 {k1}, xmm17, xmm14

// CHECK: vcvt2bf162hf8	xmm28 {k1} {z}, xmm25, xmm22
// CHECK: encoding: [0x62,0x25,0xb7,0x81,0x18,0xe6]
          vcvt2bf162hf8	xmm28 {k1} {z}, xmm25, xmm22

// CHECK: vcvt2bf162hf8	xmm3, xmm30, xmmword ptr [rbp + 8*r14 + 268435456]
// CHECK: encoding: [0x62,0xb5,0x8f,0x00,0x18,0x9c,0xf5,0x00,0x00,0x00,0x10]
          vcvt2bf162hf8	xmm3, xmm30, xmmword ptr [rbp + 8*r14 + 268435456]

// CHECK: vcvt2bf162hf8	xmm2 {k1}, xmm8, xmmword ptr [r8 + 4*rax + 291]
// CHECK: encoding: [0x62,0xd5,0xbf,0x09,0x18,0x94,0x80,0x23,0x01,0x00,0x00]
          vcvt2bf162hf8	xmm2 {k1}, xmm8, xmmword ptr [r8 + 4*rax + 291]

// CHECK: vcvt2bf162hf8	xmm11 {k1} {z}, xmm6, xmmword ptr [2*rbp - 512]
// CHECK: encoding: [0x62,0x75,0xcf,0x89,0x18,0x1c,0x6d,0x00,0xfe,0xff,0xff]
          vcvt2bf162hf8	xmm11 {k1} {z}, xmm6, xmmword ptr [2*rbp - 512]

// CHECK: vcvt2bf162hf8	xmm17, xmm14, word ptr [rip]{1to8}
// CHECK: encoding: [0x62,0xe5,0x8f,0x18,0x18,0x0d,0x00,0x00,0x00,0x00]
          vcvt2bf162hf8	xmm17, xmm14, word ptr [rip]{1to8}

// CHECK: vcvt2bf162hf8	xmm22 {k1}, xmm20, word ptr [rcx + 1024]{1to8}
// CHECK: encoding: [0x62,0xe5,0xdf,0x11,0x18,0xb1,0x00,0x04,0x00,0x00]
          vcvt2bf162hf8	xmm22 {k1}, xmm20, word ptr [rcx + 1024]{1to8}

// CHECK: vcvt2bf162hf8	xmm28 {k1} {z}, xmm25, word ptr [rdx - 256]{1to8}
// CHECK: encoding: [0x62,0x65,0xb7,0x91,0x18,0x62,0x80]
          vcvt2bf162hf8	xmm28 {k1} {z}, xmm25, word ptr [rdx - 256]{1to8}

// CHECK: vcvt2bf162hf8	ymm8, ymm3, ymm30
// CHECK: encoding: [0x62,0x15,0xe7,0x28,0x18,0xc6]
          vcvt2bf162hf8	ymm8, ymm3, ymm30

// CHECK: vcvt2bf162hf8	ymm11 {k1}, ymm6, ymm2
// CHECK: encoding: [0x62,0x75,0xcf,0x29,0x18,0xda]
          vcvt2bf162hf8	ymm11 {k1}, ymm6, ymm2

// CHECK: vcvt2bf162hf8	ymm20 {k1} {z}, ymm17, ymm14
// CHECK: encoding: [0x62,0xc5,0xf7,0xa1,0x18,0xe6]
          vcvt2bf162hf8	ymm20 {k1} {z}, ymm17, ymm14

// CHECK: vcvt2bf162hf8	ymm25, ymm22, ymmword ptr [rbp + 8*r14 + 268435456]
// CHECK: encoding: [0x62,0x25,0xcf,0x20,0x18,0x8c,0xf5,0x00,0x00,0x00,0x10]
          vcvt2bf162hf8	ymm25, ymm22, ymmword ptr [rbp + 8*r14 + 268435456]

// CHECK: vcvt2bf162hf8	ymm30 {k1}, ymm28, ymmword ptr [r8 + 4*rax + 291]
// CHECK: encoding: [0x62,0x45,0x9f,0x21,0x18,0xb4,0x80,0x23,0x01,0x00,0x00]
          vcvt2bf162hf8	ymm30 {k1}, ymm28, ymmword ptr [r8 + 4*rax + 291]

// CHECK: vcvt2bf162hf8	ymm8 {k1} {z}, ymm3, ymmword ptr [2*rbp - 512]
// CHECK: encoding: [0x62,0x75,0xe7,0xa9,0x18,0x04,0x6d,0x00,0xfe,0xff,0xff]
          vcvt2bf162hf8	ymm8 {k1} {z}, ymm3, ymmword ptr [2*rbp - 512]

// CHECK: vcvt2bf162hf8	ymm6, ymm2, word ptr [rip]{1to16}
// CHECK: encoding: [0x62,0xf5,0xef,0x38,0x18,0x35,0x00,0x00,0x00,0x00]
          vcvt2bf162hf8	ymm6, ymm2, word ptr [rip]{1to16}

// CHECK: vcvt2bf162hf8	ymm14 {k1}, ymm11, word ptr [rcx + 1024]{1to16}
// CHECK: encoding: [0x62,0x75,0xa7,0x39,0x18,0xb1,0x00,0x04,0x00,0x00]
          vcvt2bf162hf8	ymm14 {k1}, ymm11, word ptr [rcx + 1024]{1to16}

// CHECK: vcvt2bf162hf8	ymm20 {k1} {z}, ymm17, word ptr [rdx - 256]{1to16}
// CHECK: encoding: [0x62,0xe5,0xf7,0xb1,0x18,0x62,0x80]
          vcvt2bf162hf8	ymm20 {k1} {z}, ymm17, word ptr [rdx - 256]{1to16}

// CHECK: vcvt2bf162hf8	zmm28, zmm25, zmm22
// CHECK: encoding: [0x62,0x25,0xb7,0x40,0x18,0xe6]
          vcvt2bf162hf8	zmm28, zmm25, zmm22

// CHECK: vcvt2bf162hf8	zmm8 {k1}, zmm3, zmm30
// CHECK: encoding: [0x62,0x15,0xe7,0x49,0x18,0xc6]
          vcvt2bf162hf8	zmm8 {k1}, zmm3, zmm30

// CHECK: vcvt2bf162hf8	zmm11 {k1} {z}, zmm6, zmm2
// CHECK: encoding: [0x62,0x75,0xcf,0xc9,0x18,0xda]
          vcvt2bf162hf8	zmm11 {k1} {z}, zmm6, zmm2

// CHECK: vcvt2bf162hf8	zmm17, zmm14, zmmword ptr [rbp + 8*r14 + 268435456]
// CHECK: encoding: [0x62,0xa5,0x8f,0x48,0x18,0x8c,0xf5,0x00,0x00,0x00,0x10]
          vcvt2bf162hf8	zmm17, zmm14, zmmword ptr [rbp + 8*r14 + 268435456]

// CHECK: vcvt2bf162hf8	zmm22 {k1}, zmm20, zmmword ptr [r8 + 4*rax + 291]
// CHECK: encoding: [0x62,0xc5,0xdf,0x41,0x18,0xb4,0x80,0x23,0x01,0x00,0x00]
          vcvt2bf162hf8	zmm22 {k1}, zmm20, zmmword ptr [r8 + 4*rax + 291]

// CHECK: vcvt2bf162hf8	zmm28 {k1} {z}, zmm25, zmmword ptr [2*rbp - 512]
// CHECK: encoding: [0x62,0x65,0xb7,0xc1,0x18,0x24,0x6d,0x00,0xfe,0xff,0xff]
          vcvt2bf162hf8	zmm28 {k1} {z}, zmm25, zmmword ptr [2*rbp - 512]

// CHECK: vcvt2bf162hf8	zmm3, zmm30, word ptr [rip]{1to32}
// CHECK: encoding: [0x62,0xf5,0x8f,0x50,0x18,0x1d,0x00,0x00,0x00,0x00]
          vcvt2bf162hf8	zmm3, zmm30, word ptr [rip]{1to32}

// CHECK: vcvt2bf162hf8	zmm2 {k1}, zmm8, word ptr [rcx + 1024]{1to32}
// CHECK: encoding: [0x62,0xf5,0xbf,0x59,0x18,0x91,0x00,0x04,0x00,0x00]
          vcvt2bf162hf8	zmm2 {k1}, zmm8, word ptr [rcx + 1024]{1to32}

// CHECK: vcvt2bf162hf8	zmm11 {k1} {z}, zmm6, word ptr [rdx - 256]{1to32}
// CHECK: encoding: [0x62,0x75,0xcf,0xd9,0x18,0x5a,0x80]
          vcvt2bf162hf8	zmm11 {k1} {z}, zmm6, word ptr [rdx - 256]{1to32}

// CHECK: vcvt2bf162hf8s	xmm11, xmm6, xmm2
// CHECK: encoding: [0x62,0x75,0xcf,0x08,0x1b,0xda]
          vcvt2bf162hf8s	xmm11, xmm6, xmm2

// CHECK: vcvt2bf162hf8s	xmm20 {k1}, xmm17, xmm14
// CHECK: encoding: [0x62,0xc5,0xf7,0x01,0x1b,0xe6]
          vcvt2bf162hf8s	xmm20 {k1}, xmm17, xmm14

// CHECK: vcvt2bf162hf8s	xmm28 {k1} {z}, xmm25, xmm22
// CHECK: encoding: [0x62,0x25,0xb7,0x81,0x1b,0xe6]
          vcvt2bf162hf8s	xmm28 {k1} {z}, xmm25, xmm22

// CHECK: vcvt2bf162hf8s	xmm3, xmm30, xmmword ptr [rbp + 8*r14 + 268435456]
// CHECK: encoding: [0x62,0xb5,0x8f,0x00,0x1b,0x9c,0xf5,0x00,0x00,0x00,0x10]
          vcvt2bf162hf8s	xmm3, xmm30, xmmword ptr [rbp + 8*r14 + 268435456]

// CHECK: vcvt2bf162hf8s	xmm2 {k1}, xmm8, xmmword ptr [r8 + 4*rax + 291]
// CHECK: encoding: [0x62,0xd5,0xbf,0x09,0x1b,0x94,0x80,0x23,0x01,0x00,0x00]
          vcvt2bf162hf8s	xmm2 {k1}, xmm8, xmmword ptr [r8 + 4*rax + 291]

// CHECK: vcvt2bf162hf8s	xmm11 {k1} {z}, xmm6, xmmword ptr [2*rbp - 512]
// CHECK: encoding: [0x62,0x75,0xcf,0x89,0x1b,0x1c,0x6d,0x00,0xfe,0xff,0xff]
          vcvt2bf162hf8s	xmm11 {k1} {z}, xmm6, xmmword ptr [2*rbp - 512]

// CHECK: vcvt2bf162hf8s	xmm17, xmm14, word ptr [rip]{1to8}
// CHECK: encoding: [0x62,0xe5,0x8f,0x18,0x1b,0x0d,0x00,0x00,0x00,0x00]
          vcvt2bf162hf8s	xmm17, xmm14, word ptr [rip]{1to8}

// CHECK: vcvt2bf162hf8s	xmm22 {k1}, xmm20, word ptr [rcx + 1024]{1to8}
// CHECK: encoding: [0x62,0xe5,0xdf,0x11,0x1b,0xb1,0x00,0x04,0x00,0x00]
          vcvt2bf162hf8s	xmm22 {k1}, xmm20, word ptr [rcx + 1024]{1to8}

// CHECK: vcvt2bf162hf8s	xmm28 {k1} {z}, xmm25, word ptr [rdx - 256]{1to8}
// CHECK: encoding: [0x62,0x65,0xb7,0x91,0x1b,0x62,0x80]
          vcvt2bf162hf8s	xmm28 {k1} {z}, xmm25, word ptr [rdx - 256]{1to8}

// CHECK: vcvt2bf162hf8s	ymm8, ymm3, ymm30
// CHECK: encoding: [0x62,0x15,0xe7,0x28,0x1b,0xc6]
          vcvt2bf162hf8s	ymm8, ymm3, ymm30

// CHECK: vcvt2bf162hf8s	ymm11 {k1}, ymm6, ymm2
// CHECK: encoding: [0x62,0x75,0xcf,0x29,0x1b,0xda]
          vcvt2bf162hf8s	ymm11 {k1}, ymm6, ymm2

// CHECK: vcvt2bf162hf8s	ymm20 {k1} {z}, ymm17, ymm14
// CHECK: encoding: [0x62,0xc5,0xf7,0xa1,0x1b,0xe6]
          vcvt2bf162hf8s	ymm20 {k1} {z}, ymm17, ymm14

// CHECK: vcvt2bf162hf8s	ymm25, ymm22, ymmword ptr [rbp + 8*r14 + 268435456]
// CHECK: encoding: [0x62,0x25,0xcf,0x20,0x1b,0x8c,0xf5,0x00,0x00,0x00,0x10]
          vcvt2bf162hf8s	ymm25, ymm22, ymmword ptr [rbp + 8*r14 + 268435456]

// CHECK: vcvt2bf162hf8s	ymm30 {k1}, ymm28, ymmword ptr [r8 + 4*rax + 291]
// CHECK: encoding: [0x62,0x45,0x9f,0x21,0x1b,0xb4,0x80,0x23,0x01,0x00,0x00]
          vcvt2bf162hf8s	ymm30 {k1}, ymm28, ymmword ptr [r8 + 4*rax + 291]

// CHECK: vcvt2bf162hf8s	ymm8 {k1} {z}, ymm3, ymmword ptr [2*rbp - 512]
// CHECK: encoding: [0x62,0x75,0xe7,0xa9,0x1b,0x04,0x6d,0x00,0xfe,0xff,0xff]
          vcvt2bf162hf8s	ymm8 {k1} {z}, ymm3, ymmword ptr [2*rbp - 512]

// CHECK: vcvt2bf162hf8s	ymm6, ymm2, word ptr [rip]{1to16}
// CHECK: encoding: [0x62,0xf5,0xef,0x38,0x1b,0x35,0x00,0x00,0x00,0x00]
          vcvt2bf162hf8s	ymm6, ymm2, word ptr [rip]{1to16}

// CHECK: vcvt2bf162hf8s	ymm14 {k1}, ymm11, word ptr [rcx + 1024]{1to16}
// CHECK: encoding: [0x62,0x75,0xa7,0x39,0x1b,0xb1,0x00,0x04,0x00,0x00]
          vcvt2bf162hf8s	ymm14 {k1}, ymm11, word ptr [rcx + 1024]{1to16}

// CHECK: vcvt2bf162hf8s	ymm20 {k1} {z}, ymm17, word ptr [rdx - 256]{1to16}
// CHECK: encoding: [0x62,0xe5,0xf7,0xb1,0x1b,0x62,0x80]
          vcvt2bf162hf8s	ymm20 {k1} {z}, ymm17, word ptr [rdx - 256]{1to16}

// CHECK: vcvt2bf162hf8s	zmm28, zmm25, zmm22
// CHECK: encoding: [0x62,0x25,0xb7,0x40,0x1b,0xe6]
          vcvt2bf162hf8s	zmm28, zmm25, zmm22

// CHECK: vcvt2bf162hf8s	zmm8 {k1}, zmm3, zmm30
// CHECK: encoding: [0x62,0x15,0xe7,0x49,0x1b,0xc6]
          vcvt2bf162hf8s	zmm8 {k1}, zmm3, zmm30

// CHECK: vcvt2bf162hf8s	zmm11 {k1} {z}, zmm6, zmm2
// CHECK: encoding: [0x62,0x75,0xcf,0xc9,0x1b,0xda]
          vcvt2bf162hf8s	zmm11 {k1} {z}, zmm6, zmm2

// CHECK: vcvt2bf162hf8s	zmm17, zmm14, zmmword ptr [rbp + 8*r14 + 268435456]
// CHECK: encoding: [0x62,0xa5,0x8f,0x48,0x1b,0x8c,0xf5,0x00,0x00,0x00,0x10]
          vcvt2bf162hf8s	zmm17, zmm14, zmmword ptr [rbp + 8*r14 + 268435456]

// CHECK: vcvt2bf162hf8s	zmm22 {k1}, zmm20, zmmword ptr [r8 + 4*rax + 291]
// CHECK: encoding: [0x62,0xc5,0xdf,0x41,0x1b,0xb4,0x80,0x23,0x01,0x00,0x00]
          vcvt2bf162hf8s	zmm22 {k1}, zmm20, zmmword ptr [r8 + 4*rax + 291]

// CHECK: vcvt2bf162hf8s	zmm28 {k1} {z}, zmm25, zmmword ptr [2*rbp - 512]
// CHECK: encoding: [0x62,0x65,0xb7,0xc1,0x1b,0x24,0x6d,0x00,0xfe,0xff,0xff]
          vcvt2bf162hf8s	zmm28 {k1} {z}, zmm25, zmmword ptr [2*rbp - 512]

// CHECK: vcvt2bf162hf8s	zmm3, zmm30, word ptr [rip]{1to32}
// CHECK: encoding: [0x62,0xf5,0x8f,0x50,0x1b,0x1d,0x00,0x00,0x00,0x00]
          vcvt2bf162hf8s	zmm3, zmm30, word ptr [rip]{1to32}

// CHECK: vcvt2bf162hf8s	zmm2 {k1}, zmm8, word ptr [rcx + 1024]{1to32}
// CHECK: encoding: [0x62,0xf5,0xbf,0x59,0x1b,0x91,0x00,0x04,0x00,0x00]
          vcvt2bf162hf8s	zmm2 {k1}, zmm8, word ptr [rcx + 1024]{1to32}

// CHECK: vcvt2bf162hf8s	zmm11 {k1} {z}, zmm6, word ptr [rdx - 256]{1to32}
// CHECK: encoding: [0x62,0x75,0xcf,0xd9,0x1b,0x5a,0x80]
          vcvt2bf162hf8s	zmm11 {k1} {z}, zmm6, word ptr [rdx - 256]{1to32}

// CHECK: vcvt2bf162uf8	xmm11, xmm6, xmm2
// CHECK: encoding: [0x62,0x75,0xcf,0x08,0x16,0xda]
          vcvt2bf162uf8	xmm11, xmm6, xmm2

// CHECK: vcvt2bf162uf8	xmm20 {k1}, xmm17, xmm14
// CHECK: encoding: [0x62,0xc5,0xf7,0x01,0x16,0xe6]
          vcvt2bf162uf8	xmm20 {k1}, xmm17, xmm14

// CHECK: vcvt2bf162uf8	xmm28 {k1} {z}, xmm25, xmm22
// CHECK: encoding: [0x62,0x25,0xb7,0x81,0x16,0xe6]
          vcvt2bf162uf8	xmm28 {k1} {z}, xmm25, xmm22

// CHECK: vcvt2bf162uf8	xmm3, xmm30, xmmword ptr [rbp + 8*r14 + 268435456]
// CHECK: encoding: [0x62,0xb5,0x8f,0x00,0x16,0x9c,0xf5,0x00,0x00,0x00,0x10]
          vcvt2bf162uf8	xmm3, xmm30, xmmword ptr [rbp + 8*r14 + 268435456]

// CHECK: vcvt2bf162uf8	xmm2 {k1}, xmm8, xmmword ptr [r8 + 4*rax + 291]
// CHECK: encoding: [0x62,0xd5,0xbf,0x09,0x16,0x94,0x80,0x23,0x01,0x00,0x00]
          vcvt2bf162uf8	xmm2 {k1}, xmm8, xmmword ptr [r8 + 4*rax + 291]

// CHECK: vcvt2bf162uf8	xmm11 {k1} {z}, xmm6, xmmword ptr [2*rbp - 512]
// CHECK: encoding: [0x62,0x75,0xcf,0x89,0x16,0x1c,0x6d,0x00,0xfe,0xff,0xff]
          vcvt2bf162uf8	xmm11 {k1} {z}, xmm6, xmmword ptr [2*rbp - 512]

// CHECK: vcvt2bf162uf8	xmm17, xmm14, word ptr [rip]{1to8}
// CHECK: encoding: [0x62,0xe5,0x8f,0x18,0x16,0x0d,0x00,0x00,0x00,0x00]
          vcvt2bf162uf8	xmm17, xmm14, word ptr [rip]{1to8}

// CHECK: vcvt2bf162uf8	xmm22 {k1}, xmm20, word ptr [rcx + 1024]{1to8}
// CHECK: encoding: [0x62,0xe5,0xdf,0x11,0x16,0xb1,0x00,0x04,0x00,0x00]
          vcvt2bf162uf8	xmm22 {k1}, xmm20, word ptr [rcx + 1024]{1to8}

// CHECK: vcvt2bf162uf8	xmm28 {k1} {z}, xmm25, word ptr [rdx - 256]{1to8}
// CHECK: encoding: [0x62,0x65,0xb7,0x91,0x16,0x62,0x80]
          vcvt2bf162uf8	xmm28 {k1} {z}, xmm25, word ptr [rdx - 256]{1to8}

// CHECK: vcvt2bf162uf8	ymm8, ymm3, ymm30
// CHECK: encoding: [0x62,0x15,0xe7,0x28,0x16,0xc6]
          vcvt2bf162uf8	ymm8, ymm3, ymm30

// CHECK: vcvt2bf162uf8	ymm11 {k1}, ymm6, ymm2
// CHECK: encoding: [0x62,0x75,0xcf,0x29,0x16,0xda]
          vcvt2bf162uf8	ymm11 {k1}, ymm6, ymm2

// CHECK: vcvt2bf162uf8	ymm20 {k1} {z}, ymm17, ymm14
// CHECK: encoding: [0x62,0xc5,0xf7,0xa1,0x16,0xe6]
          vcvt2bf162uf8	ymm20 {k1} {z}, ymm17, ymm14

// CHECK: vcvt2bf162uf8	ymm25, ymm22, ymmword ptr [rbp + 8*r14 + 268435456]
// CHECK: encoding: [0x62,0x25,0xcf,0x20,0x16,0x8c,0xf5,0x00,0x00,0x00,0x10]
          vcvt2bf162uf8	ymm25, ymm22, ymmword ptr [rbp + 8*r14 + 268435456]

// CHECK: vcvt2bf162uf8	ymm30 {k1}, ymm28, ymmword ptr [r8 + 4*rax + 291]
// CHECK: encoding: [0x62,0x45,0x9f,0x21,0x16,0xb4,0x80,0x23,0x01,0x00,0x00]
          vcvt2bf162uf8	ymm30 {k1}, ymm28, ymmword ptr [r8 + 4*rax + 291]

// CHECK: vcvt2bf162uf8	ymm8 {k1} {z}, ymm3, ymmword ptr [2*rbp - 512]
// CHECK: encoding: [0x62,0x75,0xe7,0xa9,0x16,0x04,0x6d,0x00,0xfe,0xff,0xff]
          vcvt2bf162uf8	ymm8 {k1} {z}, ymm3, ymmword ptr [2*rbp - 512]

// CHECK: vcvt2bf162uf8	ymm6, ymm2, word ptr [rip]{1to16}
// CHECK: encoding: [0x62,0xf5,0xef,0x38,0x16,0x35,0x00,0x00,0x00,0x00]
          vcvt2bf162uf8	ymm6, ymm2, word ptr [rip]{1to16}

// CHECK: vcvt2bf162uf8	ymm14 {k1}, ymm11, word ptr [rcx + 1024]{1to16}
// CHECK: encoding: [0x62,0x75,0xa7,0x39,0x16,0xb1,0x00,0x04,0x00,0x00]
          vcvt2bf162uf8	ymm14 {k1}, ymm11, word ptr [rcx + 1024]{1to16}

// CHECK: vcvt2bf162uf8	ymm20 {k1} {z}, ymm17, word ptr [rdx - 256]{1to16}
// CHECK: encoding: [0x62,0xe5,0xf7,0xb1,0x16,0x62,0x80]
          vcvt2bf162uf8	ymm20 {k1} {z}, ymm17, word ptr [rdx - 256]{1to16}

// CHECK: vcvt2bf162uf8	zmm28, zmm25, zmm22
// CHECK: encoding: [0x62,0x25,0xb7,0x40,0x16,0xe6]
          vcvt2bf162uf8	zmm28, zmm25, zmm22

// CHECK: vcvt2bf162uf8	zmm8 {k1}, zmm3, zmm30
// CHECK: encoding: [0x62,0x15,0xe7,0x49,0x16,0xc6]
          vcvt2bf162uf8	zmm8 {k1}, zmm3, zmm30

// CHECK: vcvt2bf162uf8	zmm11 {k1} {z}, zmm6, zmm2
// CHECK: encoding: [0x62,0x75,0xcf,0xc9,0x16,0xda]
          vcvt2bf162uf8	zmm11 {k1} {z}, zmm6, zmm2

// CHECK: vcvt2bf162uf8	zmm17, zmm14, zmmword ptr [rbp + 8*r14 + 268435456]
// CHECK: encoding: [0x62,0xa5,0x8f,0x48,0x16,0x8c,0xf5,0x00,0x00,0x00,0x10]
          vcvt2bf162uf8	zmm17, zmm14, zmmword ptr [rbp + 8*r14 + 268435456]

// CHECK: vcvt2bf162uf8	zmm22 {k1}, zmm20, zmmword ptr [r8 + 4*rax + 291]
// CHECK: encoding: [0x62,0xc5,0xdf,0x41,0x16,0xb4,0x80,0x23,0x01,0x00,0x00]
          vcvt2bf162uf8	zmm22 {k1}, zmm20, zmmword ptr [r8 + 4*rax + 291]

// CHECK: vcvt2bf162uf8	zmm28 {k1} {z}, zmm25, zmmword ptr [2*rbp - 512]
// CHECK: encoding: [0x62,0x65,0xb7,0xc1,0x16,0x24,0x6d,0x00,0xfe,0xff,0xff]
          vcvt2bf162uf8	zmm28 {k1} {z}, zmm25, zmmword ptr [2*rbp - 512]

// CHECK: vcvt2bf162uf8	zmm3, zmm30, word ptr [rip]{1to32}
// CHECK: encoding: [0x62,0xf5,0x8f,0x50,0x16,0x1d,0x00,0x00,0x00,0x00]
          vcvt2bf162uf8	zmm3, zmm30, word ptr [rip]{1to32}

// CHECK: vcvt2bf162uf8	zmm2 {k1}, zmm8, word ptr [rcx + 1024]{1to32}
// CHECK: encoding: [0x62,0xf5,0xbf,0x59,0x16,0x91,0x00,0x04,0x00,0x00]
          vcvt2bf162uf8	zmm2 {k1}, zmm8, word ptr [rcx + 1024]{1to32}

// CHECK: vcvt2bf162uf8	zmm11 {k1} {z}, zmm6, word ptr [rdx - 256]{1to32}
// CHECK: encoding: [0x62,0x75,0xcf,0xd9,0x16,0x5a,0x80]
          vcvt2bf162uf8	zmm11 {k1} {z}, zmm6, word ptr [rdx - 256]{1to32}

// CHECK: vcvt2bf162uf8s	xmm11, xmm6, xmm2
// CHECK: encoding: [0x62,0x75,0xcf,0x08,0x17,0xda]
          vcvt2bf162uf8s	xmm11, xmm6, xmm2

// CHECK: vcvt2bf162uf8s	xmm20 {k1}, xmm17, xmm14
// CHECK: encoding: [0x62,0xc5,0xf7,0x01,0x17,0xe6]
          vcvt2bf162uf8s	xmm20 {k1}, xmm17, xmm14

// CHECK: vcvt2bf162uf8s	xmm28 {k1} {z}, xmm25, xmm22
// CHECK: encoding: [0x62,0x25,0xb7,0x81,0x17,0xe6]
          vcvt2bf162uf8s	xmm28 {k1} {z}, xmm25, xmm22

// CHECK: vcvt2bf162uf8s	xmm3, xmm30, xmmword ptr [rbp + 8*r14 + 268435456]
// CHECK: encoding: [0x62,0xb5,0x8f,0x00,0x17,0x9c,0xf5,0x00,0x00,0x00,0x10]
          vcvt2bf162uf8s	xmm3, xmm30, xmmword ptr [rbp + 8*r14 + 268435456]

// CHECK: vcvt2bf162uf8s	xmm2 {k1}, xmm8, xmmword ptr [r8 + 4*rax + 291]
// CHECK: encoding: [0x62,0xd5,0xbf,0x09,0x17,0x94,0x80,0x23,0x01,0x00,0x00]
          vcvt2bf162uf8s	xmm2 {k1}, xmm8, xmmword ptr [r8 + 4*rax + 291]

// CHECK: vcvt2bf162uf8s	xmm11 {k1} {z}, xmm6, xmmword ptr [2*rbp - 512]
// CHECK: encoding: [0x62,0x75,0xcf,0x89,0x17,0x1c,0x6d,0x00,0xfe,0xff,0xff]
          vcvt2bf162uf8s	xmm11 {k1} {z}, xmm6, xmmword ptr [2*rbp - 512]

// CHECK: vcvt2bf162uf8s	xmm17, xmm14, word ptr [rip]{1to8}
// CHECK: encoding: [0x62,0xe5,0x8f,0x18,0x17,0x0d,0x00,0x00,0x00,0x00]
          vcvt2bf162uf8s	xmm17, xmm14, word ptr [rip]{1to8}

// CHECK: vcvt2bf162uf8s	xmm22 {k1}, xmm20, word ptr [rcx + 1024]{1to8}
// CHECK: encoding: [0x62,0xe5,0xdf,0x11,0x17,0xb1,0x00,0x04,0x00,0x00]
          vcvt2bf162uf8s	xmm22 {k1}, xmm20, word ptr [rcx + 1024]{1to8}

// CHECK: vcvt2bf162uf8s	xmm28 {k1} {z}, xmm25, word ptr [rdx - 256]{1to8}
// CHECK: encoding: [0x62,0x65,0xb7,0x91,0x17,0x62,0x80]
          vcvt2bf162uf8s	xmm28 {k1} {z}, xmm25, word ptr [rdx - 256]{1to8}

// CHECK: vcvt2bf162uf8s	ymm8, ymm3, ymm30
// CHECK: encoding: [0x62,0x15,0xe7,0x28,0x17,0xc6]
          vcvt2bf162uf8s	ymm8, ymm3, ymm30

// CHECK: vcvt2bf162uf8s	ymm11 {k1}, ymm6, ymm2
// CHECK: encoding: [0x62,0x75,0xcf,0x29,0x17,0xda]
          vcvt2bf162uf8s	ymm11 {k1}, ymm6, ymm2

// CHECK: vcvt2bf162uf8s	ymm20 {k1} {z}, ymm17, ymm14
// CHECK: encoding: [0x62,0xc5,0xf7,0xa1,0x17,0xe6]
          vcvt2bf162uf8s	ymm20 {k1} {z}, ymm17, ymm14

// CHECK: vcvt2bf162uf8s	ymm25, ymm22, ymmword ptr [rbp + 8*r14 + 268435456]
// CHECK: encoding: [0x62,0x25,0xcf,0x20,0x17,0x8c,0xf5,0x00,0x00,0x00,0x10]
          vcvt2bf162uf8s	ymm25, ymm22, ymmword ptr [rbp + 8*r14 + 268435456]

// CHECK: vcvt2bf162uf8s	ymm30 {k1}, ymm28, ymmword ptr [r8 + 4*rax + 291]
// CHECK: encoding: [0x62,0x45,0x9f,0x21,0x17,0xb4,0x80,0x23,0x01,0x00,0x00]
          vcvt2bf162uf8s	ymm30 {k1}, ymm28, ymmword ptr [r8 + 4*rax + 291]

// CHECK: vcvt2bf162uf8s	ymm8 {k1} {z}, ymm3, ymmword ptr [2*rbp - 512]
// CHECK: encoding: [0x62,0x75,0xe7,0xa9,0x17,0x04,0x6d,0x00,0xfe,0xff,0xff]
          vcvt2bf162uf8s	ymm8 {k1} {z}, ymm3, ymmword ptr [2*rbp - 512]

// CHECK: vcvt2bf162uf8s	ymm6, ymm2, word ptr [rip]{1to16}
// CHECK: encoding: [0x62,0xf5,0xef,0x38,0x17,0x35,0x00,0x00,0x00,0x00]
          vcvt2bf162uf8s	ymm6, ymm2, word ptr [rip]{1to16}

// CHECK: vcvt2bf162uf8s	ymm14 {k1}, ymm11, word ptr [rcx + 1024]{1to16}
// CHECK: encoding: [0x62,0x75,0xa7,0x39,0x17,0xb1,0x00,0x04,0x00,0x00]
          vcvt2bf162uf8s	ymm14 {k1}, ymm11, word ptr [rcx + 1024]{1to16}

// CHECK: vcvt2bf162uf8s	ymm20 {k1} {z}, ymm17, word ptr [rdx - 256]{1to16}
// CHECK: encoding: [0x62,0xe5,0xf7,0xb1,0x17,0x62,0x80]
          vcvt2bf162uf8s	ymm20 {k1} {z}, ymm17, word ptr [rdx - 256]{1to16}

// CHECK: vcvt2bf162uf8s	zmm28, zmm25, zmm22
// CHECK: encoding: [0x62,0x25,0xb7,0x40,0x17,0xe6]
          vcvt2bf162uf8s	zmm28, zmm25, zmm22

// CHECK: vcvt2bf162uf8s	zmm8 {k1}, zmm3, zmm30
// CHECK: encoding: [0x62,0x15,0xe7,0x49,0x17,0xc6]
          vcvt2bf162uf8s	zmm8 {k1}, zmm3, zmm30

// CHECK: vcvt2bf162uf8s	zmm11 {k1} {z}, zmm6, zmm2
// CHECK: encoding: [0x62,0x75,0xcf,0xc9,0x17,0xda]
          vcvt2bf162uf8s	zmm11 {k1} {z}, zmm6, zmm2

// CHECK: vcvt2bf162uf8s	zmm17, zmm14, zmmword ptr [rbp + 8*r14 + 268435456]
// CHECK: encoding: [0x62,0xa5,0x8f,0x48,0x17,0x8c,0xf5,0x00,0x00,0x00,0x10]
          vcvt2bf162uf8s	zmm17, zmm14, zmmword ptr [rbp + 8*r14 + 268435456]

// CHECK: vcvt2bf162uf8s	zmm22 {k1}, zmm20, zmmword ptr [r8 + 4*rax + 291]
// CHECK: encoding: [0x62,0xc5,0xdf,0x41,0x17,0xb4,0x80,0x23,0x01,0x00,0x00]
          vcvt2bf162uf8s	zmm22 {k1}, zmm20, zmmword ptr [r8 + 4*rax + 291]

// CHECK: vcvt2bf162uf8s	zmm28 {k1} {z}, zmm25, zmmword ptr [2*rbp - 512]
// CHECK: encoding: [0x62,0x65,0xb7,0xc1,0x17,0x24,0x6d,0x00,0xfe,0xff,0xff]
          vcvt2bf162uf8s	zmm28 {k1} {z}, zmm25, zmmword ptr [2*rbp - 512]

// CHECK: vcvt2bf162uf8s	zmm3, zmm30, word ptr [rip]{1to32}
// CHECK: encoding: [0x62,0xf5,0x8f,0x50,0x17,0x1d,0x00,0x00,0x00,0x00]
          vcvt2bf162uf8s	zmm3, zmm30, word ptr [rip]{1to32}

// CHECK: vcvt2bf162uf8s	zmm2 {k1}, zmm8, word ptr [rcx + 1024]{1to32}
// CHECK: encoding: [0x62,0xf5,0xbf,0x59,0x17,0x91,0x00,0x04,0x00,0x00]
          vcvt2bf162uf8s	zmm2 {k1}, zmm8, word ptr [rcx + 1024]{1to32}

// CHECK: vcvt2bf162uf8s	zmm11 {k1} {z}, zmm6, word ptr [rdx - 256]{1to32}
// CHECK: encoding: [0x62,0x75,0xcf,0xd9,0x17,0x5a,0x80]
          vcvt2bf162uf8s	zmm11 {k1} {z}, zmm6, word ptr [rdx - 256]{1to32}

// CHECK: vcvtbf82bf16	xmm6, xmm2
// CHECK: encoding: [0x62,0xf5,0xff,0x08,0x1f,0xf2]
          vcvtbf82bf16	xmm6, xmm2

// CHECK: vcvtbf82bf16	xmm14 {k1}, xmm11
// CHECK: encoding: [0x62,0x55,0xff,0x09,0x1f,0xf3]
          vcvtbf82bf16	xmm14 {k1}, xmm11

// CHECK: vcvtbf82bf16	xmm20 {k2} {z}, xmm17
// CHECK: encoding: [0x62,0xa5,0xff,0x8a,0x1f,0xe1]
          vcvtbf82bf16	xmm20 {k2} {z}, xmm17

// CHECK: vcvtbf82bf16	xmm22, qword ptr [rbp + 8*r14 + 268435456]
// CHECK: encoding: [0x62,0xa5,0xff,0x08,0x1f,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vcvtbf82bf16	xmm22, qword ptr [rbp + 8*r14 + 268435456]

// CHECK: vcvtbf82bf16	xmm25 {k3}, qword ptr [r8 + 4*rax + 291]
// CHECK: encoding: [0x62,0x45,0xff,0x0b,0x1f,0x8c,0x80,0x23,0x01,0x00,0x00]
          vcvtbf82bf16	xmm25 {k3}, qword ptr [r8 + 4*rax + 291]

// CHECK: vcvtbf82bf16	xmm28 {k4} {z}, qword ptr [2*rbp - 512]
// CHECK: encoding: [0x62,0x65,0xff,0x8c,0x1f,0x24,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbf82bf16	xmm28 {k4} {z}, qword ptr [2*rbp - 512]

// CHECK: vcvtbf82bf16	ymm8, xmm3
// CHECK: encoding: [0x62,0x75,0xff,0x28,0x1f,0xc3]
          vcvtbf82bf16	ymm8, xmm3

// CHECK: vcvtbf82bf16	ymm11 {k5}, xmm6
// CHECK: encoding: [0x62,0x75,0xff,0x2d,0x1f,0xde]
          vcvtbf82bf16	ymm11 {k5}, xmm6

// CHECK: vcvtbf82bf16	ymm17 {k6} {z}, xmm14
// CHECK: encoding: [0x62,0xc5,0xff,0xae,0x1f,0xce]
          vcvtbf82bf16	ymm17 {k6} {z}, xmm14

// CHECK: vcvtbf82bf16	ymm20, xmmword ptr [rip]
// CHECK: encoding: [0x62,0xe5,0xff,0x28,0x1f,0x25,0x00,0x00,0x00,0x00]
          vcvtbf82bf16	ymm20, xmmword ptr [rip]

// CHECK: vcvtbf82bf16	ymm22 {k7}, xmmword ptr [rcx + 1024]
// CHECK: encoding: [0x62,0xe5,0xff,0x2f,0x1f,0x71,0x40]
          vcvtbf82bf16	ymm22 {k7}, xmmword ptr [rcx + 1024]

// CHECK: vcvtbf82bf16	ymm25 {k1} {z}, xmmword ptr [rdx - 256]
// CHECK: encoding: [0x62,0x65,0xff,0xa9,0x1f,0x4a,0xf0]
          vcvtbf82bf16	ymm25 {k1} {z}, xmmword ptr [rdx - 256]

// CHECK: vcvtbf82bf16	zmm2, ymm30
// CHECK: encoding: [0x62,0x95,0xff,0x48,0x1f,0xd6]
          vcvtbf82bf16	zmm2, ymm30

// CHECK: vcvtbf82bf16	zmm6 {k2}, ymm8
// CHECK: encoding: [0x62,0xd5,0xff,0x4a,0x1f,0xf0]
          vcvtbf82bf16	zmm6 {k2}, ymm8

// CHECK: vcvtbf82bf16	zmm14 {k3} {z}, ymm11
// CHECK: encoding: [0x62,0x55,0xff,0xcb,0x1f,0xf3]
          vcvtbf82bf16	zmm14 {k3} {z}, ymm11

// CHECK: vcvtbf82bf16	zmm17, ymmword ptr [rbp + 8*r14 + 268435456]
// CHECK: encoding: [0x62,0xa5,0xff,0x48,0x1f,0x8c,0xf5,0x00,0x00,0x00,0x10]
          vcvtbf82bf16	zmm17, ymmword ptr [rbp + 8*r14 + 268435456]

// CHECK: vcvtbf82bf16	zmm20 {k4}, ymmword ptr [r8 + 4*rax + 291]
// CHECK: encoding: [0x62,0xc5,0xff,0x4c,0x1f,0xa4,0x80,0x23,0x01,0x00,0x00]
          vcvtbf82bf16	zmm20 {k4}, ymmword ptr [r8 + 4*rax + 291]

// CHECK: vcvtbf82bf16	zmm22 {k5} {z}, ymmword ptr [2*rbp - 512]
// CHECK: encoding: [0x62,0xe5,0xff,0xcd,0x1f,0x34,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbf82bf16	zmm22 {k5} {z}, ymmword ptr [2*rbp - 512]

// CHECK: vcvthf82bf16	xmm30, xmm28
// CHECK: encoding: [0x62,0x05,0x7f,0x08,0x1f,0xf4]
          vcvthf82bf16	xmm30, xmm28

// CHECK: vcvthf82bf16	xmm8 {k6}, xmm3
// CHECK: encoding: [0x62,0x75,0x7f,0x0e,0x1f,0xc3]
          vcvthf82bf16	xmm8 {k6}, xmm3

// CHECK: vcvthf82bf16	xmm11 {k7} {z}, xmm6
// CHECK: encoding: [0x62,0x75,0x7f,0x8f,0x1f,0xde]
          vcvthf82bf16	xmm11 {k7} {z}, xmm6

// CHECK: vcvthf82bf16	xmm14, qword ptr [rip]
// CHECK: encoding: [0x62,0x75,0x7f,0x08,0x1f,0x35,0x00,0x00,0x00,0x00]
          vcvthf82bf16	xmm14, qword ptr [rip]

// CHECK: vcvthf82bf16	xmm17 {k1}, qword ptr [rcx + 1024]
// CHECK: encoding: [0x62,0xe5,0x7f,0x09,0x1f,0x89,0x00,0x04,0x00,0x00]
          vcvthf82bf16	xmm17 {k1}, qword ptr [rcx + 1024]

// CHECK: vcvthf82bf16	xmm20 {k2} {z}, qword ptr [rdx - 256]
// CHECK: encoding: [0x62,0xe5,0x7f,0x8a,0x1f,0x62,0xe0]
          vcvthf82bf16	xmm20 {k2} {z}, qword ptr [rdx - 256]

// CHECK: vcvthf82bf16	ymm25, xmm22
// CHECK: encoding: [0x62,0x25,0x7f,0x28,0x1f,0xce]
          vcvthf82bf16	ymm25, xmm22

// CHECK: vcvthf82bf16	ymm30 {k3}, xmm28
// CHECK: encoding: [0x62,0x05,0x7f,0x2b,0x1f,0xf4]
          vcvthf82bf16	ymm30 {k3}, xmm28

// CHECK: vcvthf82bf16	ymm6 {k4} {z}, xmm2
// CHECK: encoding: [0x62,0xf5,0x7f,0xac,0x1f,0xf2]
          vcvthf82bf16	ymm6 {k4} {z}, xmm2

// CHECK: vcvthf82bf16	ymm8, xmmword ptr [rbp + 8*r14 + 268435456]
// CHECK: encoding: [0x62,0x35,0x7f,0x28,0x1f,0x84,0xf5,0x00,0x00,0x00,0x10]
          vcvthf82bf16	ymm8, xmmword ptr [rbp + 8*r14 + 268435456]

// CHECK: vcvthf82bf16	ymm11 {k5}, xmmword ptr [r8 + 4*rax + 291]
// CHECK: encoding: [0x62,0x55,0x7f,0x2d,0x1f,0x9c,0x80,0x23,0x01,0x00,0x00]
          vcvthf82bf16	ymm11 {k5}, xmmword ptr [r8 + 4*rax + 291]

// CHECK: vcvthf82bf16	ymm14 {k6} {z}, xmmword ptr [2*rbp - 512]
// CHECK: encoding: [0x62,0x75,0x7f,0xae,0x1f,0x34,0x6d,0x00,0xfe,0xff,0xff]
          vcvthf82bf16	ymm14 {k6} {z}, xmmword ptr [2*rbp - 512]

// CHECK: vcvthf82bf16	zmm20, ymm17
// CHECK: encoding: [0x62,0xa5,0x7f,0x48,0x1f,0xe1]
          vcvthf82bf16	zmm20, ymm17

// CHECK: vcvthf82bf16	zmm25 {k7}, ymm22
// CHECK: encoding: [0x62,0x25,0x7f,0x4f,0x1f,0xce]
          vcvthf82bf16	zmm25 {k7}, ymm22

// CHECK: vcvthf82bf16	zmm30 {k1} {z}, ymm28
// CHECK: encoding: [0x62,0x05,0x7f,0xc9,0x1f,0xf4]
          vcvthf82bf16	zmm30 {k1} {z}, ymm28

// CHECK: vcvthf82bf16	zmm3, ymmword ptr [rip]
// CHECK: encoding: [0x62,0xf5,0x7f,0x48,0x1f,0x1d,0x00,0x00,0x00,0x00]
          vcvthf82bf16	zmm3, ymmword ptr [rip]

// CHECK: vcvthf82bf16	zmm6 {k2}, ymmword ptr [rcx + 1024]
// CHECK: encoding: [0x62,0xf5,0x7f,0x4a,0x1f,0x71,0x20]
          vcvthf82bf16	zmm6 {k2}, ymmword ptr [rcx + 1024]

// CHECK: vcvthf82bf16	zmm8 {k3} {z}, ymmword ptr [rdx - 256]
// CHECK: encoding: [0x62,0x75,0x7f,0xcb,0x1f,0x42,0xf8]
          vcvthf82bf16	zmm8 {k3} {z}, ymmword ptr [rdx - 256]

// CHECK: vcvtbiasbf162bf8	xmm11, xmm6, xmm2
// CHECK: encoding: [0x62,0x72,0xcc,0x08,0x74,0xda]
          vcvtbiasbf162bf8	xmm11, xmm6, xmm2

// CHECK: vcvtbiasbf162bf8	xmm20 {k1}, xmm17, xmm14
// CHECK: encoding: [0x62,0xc2,0xf4,0x01,0x74,0xe6]
          vcvtbiasbf162bf8	xmm20 {k1}, xmm17, xmm14

// CHECK: vcvtbiasbf162bf8	xmm28 {k1} {z}, xmm25, xmm22
// CHECK: encoding: [0x62,0x22,0xb4,0x81,0x74,0xe6]
          vcvtbiasbf162bf8	xmm28 {k1} {z}, xmm25, xmm22

// CHECK: vcvtbiasbf162bf8	xmm3, xmm30, xmmword ptr [rbp + 8*r14 + 268435456]
// CHECK: encoding: [0x62,0xb2,0x8c,0x00,0x74,0x9c,0xf5,0x00,0x00,0x00,0x10]
          vcvtbiasbf162bf8	xmm3, xmm30, xmmword ptr [rbp + 8*r14 + 268435456]

// CHECK: vcvtbiasbf162bf8	xmm2 {k1}, xmm8, xmmword ptr [r8 + 4*rax + 291]
// CHECK: encoding: [0x62,0xd2,0xbc,0x09,0x74,0x94,0x80,0x23,0x01,0x00,0x00]
          vcvtbiasbf162bf8	xmm2 {k1}, xmm8, xmmword ptr [r8 + 4*rax + 291]

// CHECK: vcvtbiasbf162bf8	xmm11 {k1} {z}, xmm6, xmmword ptr [2*rbp - 512]
// CHECK: encoding: [0x62,0x72,0xcc,0x89,0x74,0x1c,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbiasbf162bf8	xmm11 {k1} {z}, xmm6, xmmword ptr [2*rbp - 512]

// CHECK: vcvtbiasbf162bf8	xmm17, xmm14, word ptr [rip]{1to8}
// CHECK: encoding: [0x62,0xe2,0x8c,0x18,0x74,0x0d,0x00,0x00,0x00,0x00]
          vcvtbiasbf162bf8	xmm17, xmm14, word ptr [rip]{1to8}

// CHECK: vcvtbiasbf162bf8	xmm22 {k1}, xmm20, word ptr [rcx + 1024]{1to8}
// CHECK: encoding: [0x62,0xe2,0xdc,0x11,0x74,0xb1,0x00,0x04,0x00,0x00]
          vcvtbiasbf162bf8	xmm22 {k1}, xmm20, word ptr [rcx + 1024]{1to8}

// CHECK: vcvtbiasbf162bf8	xmm28 {k1} {z}, xmm25, word ptr [rdx - 256]{1to8}
// CHECK: encoding: [0x62,0x62,0xb4,0x91,0x74,0x62,0x80]
          vcvtbiasbf162bf8	xmm28 {k1} {z}, xmm25, word ptr [rdx - 256]{1to8}

// CHECK: vcvtbiasbf162bf8	xmm8, ymm3, ymm30
// CHECK: encoding: [0x62,0x12,0xe4,0x28,0x74,0xc6]
          vcvtbiasbf162bf8	xmm8, ymm3, ymm30

// CHECK: vcvtbiasbf162bf8	xmm11 {k1}, ymm6, ymm2
// CHECK: encoding: [0x62,0x72,0xcc,0x29,0x74,0xda]
          vcvtbiasbf162bf8	xmm11 {k1}, ymm6, ymm2

// CHECK: vcvtbiasbf162bf8	xmm20 {k1} {z}, ymm17, ymm14
// CHECK: encoding: [0x62,0xc2,0xf4,0xa1,0x74,0xe6]
          vcvtbiasbf162bf8	xmm20 {k1} {z}, ymm17, ymm14

// CHECK: vcvtbiasbf162bf8	xmm25, ymm22, ymmword ptr [rbp + 8*r14 + 268435456]
// CHECK: encoding: [0x62,0x22,0xcc,0x20,0x74,0x8c,0xf5,0x00,0x00,0x00,0x10]
          vcvtbiasbf162bf8	xmm25, ymm22, ymmword ptr [rbp + 8*r14 + 268435456]

// CHECK: vcvtbiasbf162bf8	xmm30 {k1}, ymm28, ymmword ptr [r8 + 4*rax + 291]
// CHECK: encoding: [0x62,0x42,0x9c,0x21,0x74,0xb4,0x80,0x23,0x01,0x00,0x00]
          vcvtbiasbf162bf8	xmm30 {k1}, ymm28, ymmword ptr [r8 + 4*rax + 291]

// CHECK: vcvtbiasbf162bf8	xmm8 {k1} {z}, ymm3, ymmword ptr [2*rbp - 512]
// CHECK: encoding: [0x62,0x72,0xe4,0xa9,0x74,0x04,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbiasbf162bf8	xmm8 {k1} {z}, ymm3, ymmword ptr [2*rbp - 512]

// CHECK: vcvtbiasbf162bf8	xmm6, ymm2, word ptr [rip]{1to16}
// CHECK: encoding: [0x62,0xf2,0xec,0x38,0x74,0x35,0x00,0x00,0x00,0x00]
          vcvtbiasbf162bf8	xmm6, ymm2, word ptr [rip]{1to16}

// CHECK: vcvtbiasbf162bf8	xmm14 {k1}, ymm11, word ptr [rcx + 1024]{1to16}
// CHECK: encoding: [0x62,0x72,0xa4,0x39,0x74,0xb1,0x00,0x04,0x00,0x00]
          vcvtbiasbf162bf8	xmm14 {k1}, ymm11, word ptr [rcx + 1024]{1to16}

// CHECK: vcvtbiasbf162bf8	xmm20 {k1} {z}, ymm17, word ptr [rdx - 256]{1to16}
// CHECK: encoding: [0x62,0xe2,0xf4,0xb1,0x74,0x62,0x80]
          vcvtbiasbf162bf8	xmm20 {k1} {z}, ymm17, word ptr [rdx - 256]{1to16}

// CHECK: vcvtbiasbf162bf8	ymm28, zmm25, zmm22
// CHECK: encoding: [0x62,0x22,0xb4,0x40,0x74,0xe6]
          vcvtbiasbf162bf8	ymm28, zmm25, zmm22

// CHECK: vcvtbiasbf162bf8	ymm8 {k1}, zmm3, zmm30
// CHECK: encoding: [0x62,0x12,0xe4,0x49,0x74,0xc6]
          vcvtbiasbf162bf8	ymm8 {k1}, zmm3, zmm30

// CHECK: vcvtbiasbf162bf8	ymm11 {k1} {z}, zmm6, zmm2
// CHECK: encoding: [0x62,0x72,0xcc,0xc9,0x74,0xda]
          vcvtbiasbf162bf8	ymm11 {k1} {z}, zmm6, zmm2

// CHECK: vcvtbiasbf162bf8	ymm17, zmm14, zmmword ptr [rbp + 8*r14 + 268435456]
// CHECK: encoding: [0x62,0xa2,0x8c,0x48,0x74,0x8c,0xf5,0x00,0x00,0x00,0x10]
          vcvtbiasbf162bf8	ymm17, zmm14, zmmword ptr [rbp + 8*r14 + 268435456]

// CHECK: vcvtbiasbf162bf8	ymm22 {k1}, zmm20, zmmword ptr [r8 + 4*rax + 291]
// CHECK: encoding: [0x62,0xc2,0xdc,0x41,0x74,0xb4,0x80,0x23,0x01,0x00,0x00]
          vcvtbiasbf162bf8	ymm22 {k1}, zmm20, zmmword ptr [r8 + 4*rax + 291]

// CHECK: vcvtbiasbf162bf8	ymm28 {k1} {z}, zmm25, zmmword ptr [2*rbp - 512]
// CHECK: encoding: [0x62,0x62,0xb4,0xc1,0x74,0x24,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbiasbf162bf8	ymm28 {k1} {z}, zmm25, zmmword ptr [2*rbp - 512]

// CHECK: vcvtbiasbf162bf8	ymm3, zmm30, word ptr [rip]{1to32}
// CHECK: encoding: [0x62,0xf2,0x8c,0x50,0x74,0x1d,0x00,0x00,0x00,0x00]
          vcvtbiasbf162bf8	ymm3, zmm30, word ptr [rip]{1to32}

// CHECK: vcvtbiasbf162bf8	ymm2 {k1}, zmm8, word ptr [rcx + 1024]{1to32}
// CHECK: encoding: [0x62,0xf2,0xbc,0x59,0x74,0x91,0x00,0x04,0x00,0x00]
          vcvtbiasbf162bf8	ymm2 {k1}, zmm8, word ptr [rcx + 1024]{1to32}

// CHECK: vcvtbiasbf162bf8	ymm11 {k1} {z}, zmm6, word ptr [rdx - 256]{1to32}
// CHECK: encoding: [0x62,0x72,0xcc,0xd9,0x74,0x5a,0x80]
          vcvtbiasbf162bf8	ymm11 {k1} {z}, zmm6, word ptr [rdx - 256]{1to32}

// CHECK: vcvtbiasbf162bf8s	xmm11, xmm6, xmm2
// CHECK: encoding: [0x62,0x75,0xcc,0x08,0x74,0xda]
          vcvtbiasbf162bf8s	xmm11, xmm6, xmm2

// CHECK: vcvtbiasbf162bf8s	xmm20 {k1}, xmm17, xmm14
// CHECK: encoding: [0x62,0xc5,0xf4,0x01,0x74,0xe6]
          vcvtbiasbf162bf8s	xmm20 {k1}, xmm17, xmm14

// CHECK: vcvtbiasbf162bf8s	xmm28 {k1} {z}, xmm25, xmm22
// CHECK: encoding: [0x62,0x25,0xb4,0x81,0x74,0xe6]
          vcvtbiasbf162bf8s	xmm28 {k1} {z}, xmm25, xmm22

// CHECK: vcvtbiasbf162bf8s	xmm3, xmm30, xmmword ptr [rbp + 8*r14 + 268435456]
// CHECK: encoding: [0x62,0xb5,0x8c,0x00,0x74,0x9c,0xf5,0x00,0x00,0x00,0x10]
          vcvtbiasbf162bf8s	xmm3, xmm30, xmmword ptr [rbp + 8*r14 + 268435456]

// CHECK: vcvtbiasbf162bf8s	xmm2 {k1}, xmm8, xmmword ptr [r8 + 4*rax + 291]
// CHECK: encoding: [0x62,0xd5,0xbc,0x09,0x74,0x94,0x80,0x23,0x01,0x00,0x00]
          vcvtbiasbf162bf8s	xmm2 {k1}, xmm8, xmmword ptr [r8 + 4*rax + 291]

// CHECK: vcvtbiasbf162bf8s	xmm11 {k1} {z}, xmm6, xmmword ptr [2*rbp - 512]
// CHECK: encoding: [0x62,0x75,0xcc,0x89,0x74,0x1c,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbiasbf162bf8s	xmm11 {k1} {z}, xmm6, xmmword ptr [2*rbp - 512]

// CHECK: vcvtbiasbf162bf8s	xmm17, xmm14, word ptr [rip]{1to8}
// CHECK: encoding: [0x62,0xe5,0x8c,0x18,0x74,0x0d,0x00,0x00,0x00,0x00]
          vcvtbiasbf162bf8s	xmm17, xmm14, word ptr [rip]{1to8}

// CHECK: vcvtbiasbf162bf8s	xmm22 {k1}, xmm20, word ptr [rcx + 1024]{1to8}
// CHECK: encoding: [0x62,0xe5,0xdc,0x11,0x74,0xb1,0x00,0x04,0x00,0x00]
          vcvtbiasbf162bf8s	xmm22 {k1}, xmm20, word ptr [rcx + 1024]{1to8}

// CHECK: vcvtbiasbf162bf8s	xmm28 {k1} {z}, xmm25, word ptr [rdx - 256]{1to8}
// CHECK: encoding: [0x62,0x65,0xb4,0x91,0x74,0x62,0x80]
          vcvtbiasbf162bf8s	xmm28 {k1} {z}, xmm25, word ptr [rdx - 256]{1to8}

// CHECK: vcvtbiasbf162bf8s	xmm8, ymm3, ymm30
// CHECK: encoding: [0x62,0x15,0xe4,0x28,0x74,0xc6]
          vcvtbiasbf162bf8s	xmm8, ymm3, ymm30

// CHECK: vcvtbiasbf162bf8s	xmm11 {k1}, ymm6, ymm2
// CHECK: encoding: [0x62,0x75,0xcc,0x29,0x74,0xda]
          vcvtbiasbf162bf8s	xmm11 {k1}, ymm6, ymm2

// CHECK: vcvtbiasbf162bf8s	xmm20 {k1} {z}, ymm17, ymm14
// CHECK: encoding: [0x62,0xc5,0xf4,0xa1,0x74,0xe6]
          vcvtbiasbf162bf8s	xmm20 {k1} {z}, ymm17, ymm14

// CHECK: vcvtbiasbf162bf8s	xmm25, ymm22, ymmword ptr [rbp + 8*r14 + 268435456]
// CHECK: encoding: [0x62,0x25,0xcc,0x20,0x74,0x8c,0xf5,0x00,0x00,0x00,0x10]
          vcvtbiasbf162bf8s	xmm25, ymm22, ymmword ptr [rbp + 8*r14 + 268435456]

// CHECK: vcvtbiasbf162bf8s	xmm30 {k1}, ymm28, ymmword ptr [r8 + 4*rax + 291]
// CHECK: encoding: [0x62,0x45,0x9c,0x21,0x74,0xb4,0x80,0x23,0x01,0x00,0x00]
          vcvtbiasbf162bf8s	xmm30 {k1}, ymm28, ymmword ptr [r8 + 4*rax + 291]

// CHECK: vcvtbiasbf162bf8s	xmm8 {k1} {z}, ymm3, ymmword ptr [2*rbp - 512]
// CHECK: encoding: [0x62,0x75,0xe4,0xa9,0x74,0x04,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbiasbf162bf8s	xmm8 {k1} {z}, ymm3, ymmword ptr [2*rbp - 512]

// CHECK: vcvtbiasbf162bf8s	xmm6, ymm2, word ptr [rip]{1to16}
// CHECK: encoding: [0x62,0xf5,0xec,0x38,0x74,0x35,0x00,0x00,0x00,0x00]
          vcvtbiasbf162bf8s	xmm6, ymm2, word ptr [rip]{1to16}

// CHECK: vcvtbiasbf162bf8s	xmm14 {k1}, ymm11, word ptr [rcx + 1024]{1to16}
// CHECK: encoding: [0x62,0x75,0xa4,0x39,0x74,0xb1,0x00,0x04,0x00,0x00]
          vcvtbiasbf162bf8s	xmm14 {k1}, ymm11, word ptr [rcx + 1024]{1to16}

// CHECK: vcvtbiasbf162bf8s	xmm20 {k1} {z}, ymm17, word ptr [rdx - 256]{1to16}
// CHECK: encoding: [0x62,0xe5,0xf4,0xb1,0x74,0x62,0x80]
          vcvtbiasbf162bf8s	xmm20 {k1} {z}, ymm17, word ptr [rdx - 256]{1to16}

// CHECK: vcvtbiasbf162bf8s	ymm28, zmm25, zmm22
// CHECK: encoding: [0x62,0x25,0xb4,0x40,0x74,0xe6]
          vcvtbiasbf162bf8s	ymm28, zmm25, zmm22

// CHECK: vcvtbiasbf162bf8s	ymm8 {k1}, zmm3, zmm30
// CHECK: encoding: [0x62,0x15,0xe4,0x49,0x74,0xc6]
          vcvtbiasbf162bf8s	ymm8 {k1}, zmm3, zmm30

// CHECK: vcvtbiasbf162bf8s	ymm11 {k1} {z}, zmm6, zmm2
// CHECK: encoding: [0x62,0x75,0xcc,0xc9,0x74,0xda]
          vcvtbiasbf162bf8s	ymm11 {k1} {z}, zmm6, zmm2

// CHECK: vcvtbiasbf162bf8s	ymm17, zmm14, zmmword ptr [rbp + 8*r14 + 268435456]
// CHECK: encoding: [0x62,0xa5,0x8c,0x48,0x74,0x8c,0xf5,0x00,0x00,0x00,0x10]
          vcvtbiasbf162bf8s	ymm17, zmm14, zmmword ptr [rbp + 8*r14 + 268435456]

// CHECK: vcvtbiasbf162bf8s	ymm22 {k1}, zmm20, zmmword ptr [r8 + 4*rax + 291]
// CHECK: encoding: [0x62,0xc5,0xdc,0x41,0x74,0xb4,0x80,0x23,0x01,0x00,0x00]
          vcvtbiasbf162bf8s	ymm22 {k1}, zmm20, zmmword ptr [r8 + 4*rax + 291]

// CHECK: vcvtbiasbf162bf8s	ymm28 {k1} {z}, zmm25, zmmword ptr [2*rbp - 512]
// CHECK: encoding: [0x62,0x65,0xb4,0xc1,0x74,0x24,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbiasbf162bf8s	ymm28 {k1} {z}, zmm25, zmmword ptr [2*rbp - 512]

// CHECK: vcvtbiasbf162bf8s	ymm3, zmm30, word ptr [rip]{1to32}
// CHECK: encoding: [0x62,0xf5,0x8c,0x50,0x74,0x1d,0x00,0x00,0x00,0x00]
          vcvtbiasbf162bf8s	ymm3, zmm30, word ptr [rip]{1to32}

// CHECK: vcvtbiasbf162bf8s	ymm2 {k1}, zmm8, word ptr [rcx + 1024]{1to32}
// CHECK: encoding: [0x62,0xf5,0xbc,0x59,0x74,0x91,0x00,0x04,0x00,0x00]
          vcvtbiasbf162bf8s	ymm2 {k1}, zmm8, word ptr [rcx + 1024]{1to32}

// CHECK: vcvtbiasbf162bf8s	ymm11 {k1} {z}, zmm6, word ptr [rdx - 256]{1to32}
// CHECK: encoding: [0x62,0x75,0xcc,0xd9,0x74,0x5a,0x80]
          vcvtbiasbf162bf8s	ymm11 {k1} {z}, zmm6, word ptr [rdx - 256]{1to32}

// CHECK: vcvtbiasbf162hf8	xmm11, xmm6, xmm2
// CHECK: encoding: [0x62,0x75,0xcc,0x08,0x18,0xda]
          vcvtbiasbf162hf8	xmm11, xmm6, xmm2

// CHECK: vcvtbiasbf162hf8	xmm20 {k1}, xmm17, xmm14
// CHECK: encoding: [0x62,0xc5,0xf4,0x01,0x18,0xe6]
          vcvtbiasbf162hf8	xmm20 {k1}, xmm17, xmm14

// CHECK: vcvtbiasbf162hf8	xmm28 {k1} {z}, xmm25, xmm22
// CHECK: encoding: [0x62,0x25,0xb4,0x81,0x18,0xe6]
          vcvtbiasbf162hf8	xmm28 {k1} {z}, xmm25, xmm22

// CHECK: vcvtbiasbf162hf8	xmm3, xmm30, xmmword ptr [rbp + 8*r14 + 268435456]
// CHECK: encoding: [0x62,0xb5,0x8c,0x00,0x18,0x9c,0xf5,0x00,0x00,0x00,0x10]
          vcvtbiasbf162hf8	xmm3, xmm30, xmmword ptr [rbp + 8*r14 + 268435456]

// CHECK: vcvtbiasbf162hf8	xmm2 {k1}, xmm8, xmmword ptr [r8 + 4*rax + 291]
// CHECK: encoding: [0x62,0xd5,0xbc,0x09,0x18,0x94,0x80,0x23,0x01,0x00,0x00]
          vcvtbiasbf162hf8	xmm2 {k1}, xmm8, xmmword ptr [r8 + 4*rax + 291]

// CHECK: vcvtbiasbf162hf8	xmm11 {k1} {z}, xmm6, xmmword ptr [2*rbp - 512]
// CHECK: encoding: [0x62,0x75,0xcc,0x89,0x18,0x1c,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbiasbf162hf8	xmm11 {k1} {z}, xmm6, xmmword ptr [2*rbp - 512]

// CHECK: vcvtbiasbf162hf8	xmm17, xmm14, word ptr [rip]{1to8}
// CHECK: encoding: [0x62,0xe5,0x8c,0x18,0x18,0x0d,0x00,0x00,0x00,0x00]
          vcvtbiasbf162hf8	xmm17, xmm14, word ptr [rip]{1to8}

// CHECK: vcvtbiasbf162hf8	xmm22 {k1}, xmm20, word ptr [rcx + 1024]{1to8}
// CHECK: encoding: [0x62,0xe5,0xdc,0x11,0x18,0xb1,0x00,0x04,0x00,0x00]
          vcvtbiasbf162hf8	xmm22 {k1}, xmm20, word ptr [rcx + 1024]{1to8}

// CHECK: vcvtbiasbf162hf8	xmm28 {k1} {z}, xmm25, word ptr [rdx - 256]{1to8}
// CHECK: encoding: [0x62,0x65,0xb4,0x91,0x18,0x62,0x80]
          vcvtbiasbf162hf8	xmm28 {k1} {z}, xmm25, word ptr [rdx - 256]{1to8}

// CHECK: vcvtbiasbf162hf8	xmm8, ymm3, ymm30
// CHECK: encoding: [0x62,0x15,0xe4,0x28,0x18,0xc6]
          vcvtbiasbf162hf8	xmm8, ymm3, ymm30

// CHECK: vcvtbiasbf162hf8	xmm11 {k1}, ymm6, ymm2
// CHECK: encoding: [0x62,0x75,0xcc,0x29,0x18,0xda]
          vcvtbiasbf162hf8	xmm11 {k1}, ymm6, ymm2

// CHECK: vcvtbiasbf162hf8	xmm20 {k1} {z}, ymm17, ymm14
// CHECK: encoding: [0x62,0xc5,0xf4,0xa1,0x18,0xe6]
          vcvtbiasbf162hf8	xmm20 {k1} {z}, ymm17, ymm14

// CHECK: vcvtbiasbf162hf8	xmm25, ymm22, ymmword ptr [rbp + 8*r14 + 268435456]
// CHECK: encoding: [0x62,0x25,0xcc,0x20,0x18,0x8c,0xf5,0x00,0x00,0x00,0x10]
          vcvtbiasbf162hf8	xmm25, ymm22, ymmword ptr [rbp + 8*r14 + 268435456]

// CHECK: vcvtbiasbf162hf8	xmm30 {k1}, ymm28, ymmword ptr [r8 + 4*rax + 291]
// CHECK: encoding: [0x62,0x45,0x9c,0x21,0x18,0xb4,0x80,0x23,0x01,0x00,0x00]
          vcvtbiasbf162hf8	xmm30 {k1}, ymm28, ymmword ptr [r8 + 4*rax + 291]

// CHECK: vcvtbiasbf162hf8	xmm8 {k1} {z}, ymm3, ymmword ptr [2*rbp - 512]
// CHECK: encoding: [0x62,0x75,0xe4,0xa9,0x18,0x04,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbiasbf162hf8	xmm8 {k1} {z}, ymm3, ymmword ptr [2*rbp - 512]

// CHECK: vcvtbiasbf162hf8	xmm6, ymm2, word ptr [rip]{1to16}
// CHECK: encoding: [0x62,0xf5,0xec,0x38,0x18,0x35,0x00,0x00,0x00,0x00]
          vcvtbiasbf162hf8	xmm6, ymm2, word ptr [rip]{1to16}

// CHECK: vcvtbiasbf162hf8	xmm14 {k1}, ymm11, word ptr [rcx + 1024]{1to16}
// CHECK: encoding: [0x62,0x75,0xa4,0x39,0x18,0xb1,0x00,0x04,0x00,0x00]
          vcvtbiasbf162hf8	xmm14 {k1}, ymm11, word ptr [rcx + 1024]{1to16}

// CHECK: vcvtbiasbf162hf8	xmm20 {k1} {z}, ymm17, word ptr [rdx - 256]{1to16}
// CHECK: encoding: [0x62,0xe5,0xf4,0xb1,0x18,0x62,0x80]
          vcvtbiasbf162hf8	xmm20 {k1} {z}, ymm17, word ptr [rdx - 256]{1to16}

// CHECK: vcvtbiasbf162hf8	ymm28, zmm25, zmm22
// CHECK: encoding: [0x62,0x25,0xb4,0x40,0x18,0xe6]
          vcvtbiasbf162hf8	ymm28, zmm25, zmm22

// CHECK: vcvtbiasbf162hf8	ymm8 {k1}, zmm3, zmm30
// CHECK: encoding: [0x62,0x15,0xe4,0x49,0x18,0xc6]
          vcvtbiasbf162hf8	ymm8 {k1}, zmm3, zmm30

// CHECK: vcvtbiasbf162hf8	ymm11 {k1} {z}, zmm6, zmm2
// CHECK: encoding: [0x62,0x75,0xcc,0xc9,0x18,0xda]
          vcvtbiasbf162hf8	ymm11 {k1} {z}, zmm6, zmm2

// CHECK: vcvtbiasbf162hf8	ymm17, zmm14, zmmword ptr [rbp + 8*r14 + 268435456]
// CHECK: encoding: [0x62,0xa5,0x8c,0x48,0x18,0x8c,0xf5,0x00,0x00,0x00,0x10]
          vcvtbiasbf162hf8	ymm17, zmm14, zmmword ptr [rbp + 8*r14 + 268435456]

// CHECK: vcvtbiasbf162hf8	ymm22 {k1}, zmm20, zmmword ptr [r8 + 4*rax + 291]
// CHECK: encoding: [0x62,0xc5,0xdc,0x41,0x18,0xb4,0x80,0x23,0x01,0x00,0x00]
          vcvtbiasbf162hf8	ymm22 {k1}, zmm20, zmmword ptr [r8 + 4*rax + 291]

// CHECK: vcvtbiasbf162hf8	ymm28 {k1} {z}, zmm25, zmmword ptr [2*rbp - 512]
// CHECK: encoding: [0x62,0x65,0xb4,0xc1,0x18,0x24,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbiasbf162hf8	ymm28 {k1} {z}, zmm25, zmmword ptr [2*rbp - 512]

// CHECK: vcvtbiasbf162hf8	ymm3, zmm30, word ptr [rip]{1to32}
// CHECK: encoding: [0x62,0xf5,0x8c,0x50,0x18,0x1d,0x00,0x00,0x00,0x00]
          vcvtbiasbf162hf8	ymm3, zmm30, word ptr [rip]{1to32}

// CHECK: vcvtbiasbf162hf8	ymm2 {k1}, zmm8, word ptr [rcx + 1024]{1to32}
// CHECK: encoding: [0x62,0xf5,0xbc,0x59,0x18,0x91,0x00,0x04,0x00,0x00]
          vcvtbiasbf162hf8	ymm2 {k1}, zmm8, word ptr [rcx + 1024]{1to32}

// CHECK: vcvtbiasbf162hf8	ymm11 {k1} {z}, zmm6, word ptr [rdx - 256]{1to32}
// CHECK: encoding: [0x62,0x75,0xcc,0xd9,0x18,0x5a,0x80]
          vcvtbiasbf162hf8	ymm11 {k1} {z}, zmm6, word ptr [rdx - 256]{1to32}

// CHECK: vcvtbiasbf162hf8s	xmm11, xmm6, xmm2
// CHECK: encoding: [0x62,0x75,0xcc,0x08,0x1b,0xda]
          vcvtbiasbf162hf8s	xmm11, xmm6, xmm2

// CHECK: vcvtbiasbf162hf8s	xmm20 {k1}, xmm17, xmm14
// CHECK: encoding: [0x62,0xc5,0xf4,0x01,0x1b,0xe6]
          vcvtbiasbf162hf8s	xmm20 {k1}, xmm17, xmm14

// CHECK: vcvtbiasbf162hf8s	xmm28 {k1} {z}, xmm25, xmm22
// CHECK: encoding: [0x62,0x25,0xb4,0x81,0x1b,0xe6]
          vcvtbiasbf162hf8s	xmm28 {k1} {z}, xmm25, xmm22

// CHECK: vcvtbiasbf162hf8s	xmm3, xmm30, xmmword ptr [rbp + 8*r14 + 268435456]
// CHECK: encoding: [0x62,0xb5,0x8c,0x00,0x1b,0x9c,0xf5,0x00,0x00,0x00,0x10]
          vcvtbiasbf162hf8s	xmm3, xmm30, xmmword ptr [rbp + 8*r14 + 268435456]

// CHECK: vcvtbiasbf162hf8s	xmm2 {k1}, xmm8, xmmword ptr [r8 + 4*rax + 291]
// CHECK: encoding: [0x62,0xd5,0xbc,0x09,0x1b,0x94,0x80,0x23,0x01,0x00,0x00]
          vcvtbiasbf162hf8s	xmm2 {k1}, xmm8, xmmword ptr [r8 + 4*rax + 291]

// CHECK: vcvtbiasbf162hf8s	xmm11 {k1} {z}, xmm6, xmmword ptr [2*rbp - 512]
// CHECK: encoding: [0x62,0x75,0xcc,0x89,0x1b,0x1c,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbiasbf162hf8s	xmm11 {k1} {z}, xmm6, xmmword ptr [2*rbp - 512]

// CHECK: vcvtbiasbf162hf8s	xmm17, xmm14, word ptr [rip]{1to8}
// CHECK: encoding: [0x62,0xe5,0x8c,0x18,0x1b,0x0d,0x00,0x00,0x00,0x00]
          vcvtbiasbf162hf8s	xmm17, xmm14, word ptr [rip]{1to8}

// CHECK: vcvtbiasbf162hf8s	xmm22 {k1}, xmm20, word ptr [rcx + 1024]{1to8}
// CHECK: encoding: [0x62,0xe5,0xdc,0x11,0x1b,0xb1,0x00,0x04,0x00,0x00]
          vcvtbiasbf162hf8s	xmm22 {k1}, xmm20, word ptr [rcx + 1024]{1to8}

// CHECK: vcvtbiasbf162hf8s	xmm28 {k1} {z}, xmm25, word ptr [rdx - 256]{1to8}
// CHECK: encoding: [0x62,0x65,0xb4,0x91,0x1b,0x62,0x80]
          vcvtbiasbf162hf8s	xmm28 {k1} {z}, xmm25, word ptr [rdx - 256]{1to8}

// CHECK: vcvtbiasbf162hf8s	xmm8, ymm3, ymm30
// CHECK: encoding: [0x62,0x15,0xe4,0x28,0x1b,0xc6]
          vcvtbiasbf162hf8s	xmm8, ymm3, ymm30

// CHECK: vcvtbiasbf162hf8s	xmm11 {k1}, ymm6, ymm2
// CHECK: encoding: [0x62,0x75,0xcc,0x29,0x1b,0xda]
          vcvtbiasbf162hf8s	xmm11 {k1}, ymm6, ymm2

// CHECK: vcvtbiasbf162hf8s	xmm20 {k1} {z}, ymm17, ymm14
// CHECK: encoding: [0x62,0xc5,0xf4,0xa1,0x1b,0xe6]
          vcvtbiasbf162hf8s	xmm20 {k1} {z}, ymm17, ymm14

// CHECK: vcvtbiasbf162hf8s	xmm25, ymm22, ymmword ptr [rbp + 8*r14 + 268435456]
// CHECK: encoding: [0x62,0x25,0xcc,0x20,0x1b,0x8c,0xf5,0x00,0x00,0x00,0x10]
          vcvtbiasbf162hf8s	xmm25, ymm22, ymmword ptr [rbp + 8*r14 + 268435456]

// CHECK: vcvtbiasbf162hf8s	xmm30 {k1}, ymm28, ymmword ptr [r8 + 4*rax + 291]
// CHECK: encoding: [0x62,0x45,0x9c,0x21,0x1b,0xb4,0x80,0x23,0x01,0x00,0x00]
          vcvtbiasbf162hf8s	xmm30 {k1}, ymm28, ymmword ptr [r8 + 4*rax + 291]

// CHECK: vcvtbiasbf162hf8s	xmm8 {k1} {z}, ymm3, ymmword ptr [2*rbp - 512]
// CHECK: encoding: [0x62,0x75,0xe4,0xa9,0x1b,0x04,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbiasbf162hf8s	xmm8 {k1} {z}, ymm3, ymmword ptr [2*rbp - 512]

// CHECK: vcvtbiasbf162hf8s	xmm6, ymm2, word ptr [rip]{1to16}
// CHECK: encoding: [0x62,0xf5,0xec,0x38,0x1b,0x35,0x00,0x00,0x00,0x00]
          vcvtbiasbf162hf8s	xmm6, ymm2, word ptr [rip]{1to16}

// CHECK: vcvtbiasbf162hf8s	xmm14 {k1}, ymm11, word ptr [rcx + 1024]{1to16}
// CHECK: encoding: [0x62,0x75,0xa4,0x39,0x1b,0xb1,0x00,0x04,0x00,0x00]
          vcvtbiasbf162hf8s	xmm14 {k1}, ymm11, word ptr [rcx + 1024]{1to16}

// CHECK: vcvtbiasbf162hf8s	xmm20 {k1} {z}, ymm17, word ptr [rdx - 256]{1to16}
// CHECK: encoding: [0x62,0xe5,0xf4,0xb1,0x1b,0x62,0x80]
          vcvtbiasbf162hf8s	xmm20 {k1} {z}, ymm17, word ptr [rdx - 256]{1to16}

// CHECK: vcvtbiasbf162hf8s	ymm28, zmm25, zmm22
// CHECK: encoding: [0x62,0x25,0xb4,0x40,0x1b,0xe6]
          vcvtbiasbf162hf8s	ymm28, zmm25, zmm22

// CHECK: vcvtbiasbf162hf8s	ymm8 {k1}, zmm3, zmm30
// CHECK: encoding: [0x62,0x15,0xe4,0x49,0x1b,0xc6]
          vcvtbiasbf162hf8s	ymm8 {k1}, zmm3, zmm30

// CHECK: vcvtbiasbf162hf8s	ymm11 {k1} {z}, zmm6, zmm2
// CHECK: encoding: [0x62,0x75,0xcc,0xc9,0x1b,0xda]
          vcvtbiasbf162hf8s	ymm11 {k1} {z}, zmm6, zmm2

// CHECK: vcvtbiasbf162hf8s	ymm17, zmm14, zmmword ptr [rbp + 8*r14 + 268435456]
// CHECK: encoding: [0x62,0xa5,0x8c,0x48,0x1b,0x8c,0xf5,0x00,0x00,0x00,0x10]
          vcvtbiasbf162hf8s	ymm17, zmm14, zmmword ptr [rbp + 8*r14 + 268435456]

// CHECK: vcvtbiasbf162hf8s	ymm22 {k1}, zmm20, zmmword ptr [r8 + 4*rax + 291]
// CHECK: encoding: [0x62,0xc5,0xdc,0x41,0x1b,0xb4,0x80,0x23,0x01,0x00,0x00]
          vcvtbiasbf162hf8s	ymm22 {k1}, zmm20, zmmword ptr [r8 + 4*rax + 291]

// CHECK: vcvtbiasbf162hf8s	ymm28 {k1} {z}, zmm25, zmmword ptr [2*rbp - 512]
// CHECK: encoding: [0x62,0x65,0xb4,0xc1,0x1b,0x24,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbiasbf162hf8s	ymm28 {k1} {z}, zmm25, zmmword ptr [2*rbp - 512]

// CHECK: vcvtbiasbf162hf8s	ymm3, zmm30, word ptr [rip]{1to32}
// CHECK: encoding: [0x62,0xf5,0x8c,0x50,0x1b,0x1d,0x00,0x00,0x00,0x00]
          vcvtbiasbf162hf8s	ymm3, zmm30, word ptr [rip]{1to32}

// CHECK: vcvtbiasbf162hf8s	ymm2 {k1}, zmm8, word ptr [rcx + 1024]{1to32}
// CHECK: encoding: [0x62,0xf5,0xbc,0x59,0x1b,0x91,0x00,0x04,0x00,0x00]
          vcvtbiasbf162hf8s	ymm2 {k1}, zmm8, word ptr [rcx + 1024]{1to32}

// CHECK: vcvtbiasbf162hf8s	ymm11 {k1} {z}, zmm6, word ptr [rdx - 256]{1to32}
// CHECK: encoding: [0x62,0x75,0xcc,0xd9,0x1b,0x5a,0x80]
          vcvtbiasbf162hf8s	ymm11 {k1} {z}, zmm6, word ptr [rdx - 256]{1to32}
