// RUN: llvm-mc -triple i386 -mattr=+avx10.3 -x86-asm-syntax=intel -output-asm-variant=1 --show-encoding %s | FileCheck %s

// CHECK: vcvtbf162bf8	xmm6, xmm2
// CHECK: encoding: [0x62,0xf2,0xfe,0x08,0x74,0xf2]
          vcvtbf162bf8	xmm6, xmm2

// CHECK: vcvtbf162bf8	xmm7 {k1}, xmm3
// CHECK: encoding: [0x62,0xf2,0xfe,0x09,0x74,0xfb]
          vcvtbf162bf8	xmm7 {k1}, xmm3

// CHECK: vcvtbf162bf8	xmm4 {k1} {z}, xmm1
// CHECK: encoding: [0x62,0xf2,0xfe,0x89,0x74,0xe1]
          vcvtbf162bf8	xmm4 {k1} {z}, xmm1

// CHECK: vcvtbf162bf8	xmm0, xmmword ptr [esp + 8*esi + 268435456]
// CHECK: encoding: [0x62,0xf2,0xfe,0x08,0x74,0x84,0xf4,0x00,0x00,0x00,0x10]
          vcvtbf162bf8	xmm0, xmmword ptr [esp + 8*esi + 268435456]

// CHECK: vcvtbf162bf8	xmm5 {k1}, xmmword ptr [edi + 4*eax + 291]
// CHECK: encoding: [0x62,0xf2,0xfe,0x09,0x74,0xac,0x87,0x23,0x01,0x00,0x00]
          vcvtbf162bf8	xmm5 {k1}, xmmword ptr [edi + 4*eax + 291]

// CHECK: vcvtbf162bf8	xmm2 {k1} {z}, xmmword ptr [2*ebp - 512]
// CHECK: encoding: [0x62,0xf2,0xfe,0x89,0x74,0x14,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbf162bf8	xmm2 {k1} {z}, xmmword ptr [2*ebp - 512]

// CHECK: vcvtbf162bf8	xmm6, word ptr [eax]{1to8}
// CHECK: encoding: [0x62,0xf2,0xfe,0x18,0x74,0x30]
          vcvtbf162bf8	xmm6, word ptr [eax]{1to8}

// CHECK: vcvtbf162bf8	xmm3 {k1}, word ptr [ecx + 1024]{1to8}
// CHECK: encoding: [0x62,0xf2,0xfe,0x19,0x74,0x99,0x00,0x04,0x00,0x00]
          vcvtbf162bf8	xmm3 {k1}, word ptr [ecx + 1024]{1to8}

// CHECK: vcvtbf162bf8	xmm7 {k1} {z}, word ptr [edx - 256]{1to8}
// CHECK: encoding: [0x62,0xf2,0xfe,0x99,0x74,0x7a,0x80]
          vcvtbf162bf8	xmm7 {k1} {z}, word ptr [edx - 256]{1to8}

// CHECK: vcvtbf162bf8	xmm4, ymm1
// CHECK: encoding: [0x62,0xf2,0xfe,0x28,0x74,0xe1]
          vcvtbf162bf8	xmm4, ymm1

// CHECK: vcvtbf162bf8	xmm5 {k1}, ymm0
// CHECK: encoding: [0x62,0xf2,0xfe,0x29,0x74,0xe8]
          vcvtbf162bf8	xmm5 {k1}, ymm0

// CHECK: vcvtbf162bf8	xmm6 {k1} {z}, ymm2
// CHECK: encoding: [0x62,0xf2,0xfe,0xa9,0x74,0xf2]
          vcvtbf162bf8	xmm6 {k1} {z}, ymm2

// CHECK: vcvtbf162bf8	xmm3, ymmword ptr [esp + 8*esi + 268435456]
// CHECK: encoding: [0x62,0xf2,0xfe,0x28,0x74,0x9c,0xf4,0x00,0x00,0x00,0x10]
          vcvtbf162bf8	xmm3, ymmword ptr [esp + 8*esi + 268435456]

// CHECK: vcvtbf162bf8	xmm7 {k1}, ymmword ptr [edi + 4*eax + 291]
// CHECK: encoding: [0x62,0xf2,0xfe,0x29,0x74,0xbc,0x87,0x23,0x01,0x00,0x00]
          vcvtbf162bf8	xmm7 {k1}, ymmword ptr [edi + 4*eax + 291]

// CHECK: vcvtbf162bf8	xmm1 {k1} {z}, ymmword ptr [2*ebp - 512]
// CHECK: encoding: [0x62,0xf2,0xfe,0xa9,0x74,0x0c,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbf162bf8	xmm1 {k1} {z}, ymmword ptr [2*ebp - 512]

// CHECK: vcvtbf162bf8	xmm4, word ptr [eax]{1to16}
// CHECK: encoding: [0x62,0xf2,0xfe,0x38,0x74,0x20]
          vcvtbf162bf8	xmm4, word ptr [eax]{1to16}

// CHECK: vcvtbf162bf8	xmm0 {k1}, word ptr [ecx + 1024]{1to16}
// CHECK: encoding: [0x62,0xf2,0xfe,0x39,0x74,0x81,0x00,0x04,0x00,0x00]
          vcvtbf162bf8	xmm0 {k1}, word ptr [ecx + 1024]{1to16}

// CHECK: vcvtbf162bf8	xmm5 {k1} {z}, word ptr [edx - 256]{1to16}
// CHECK: encoding: [0x62,0xf2,0xfe,0xb9,0x74,0x6a,0x80]
          vcvtbf162bf8	xmm5 {k1} {z}, word ptr [edx - 256]{1to16}

// CHECK: vcvtbf162bf8	ymm6, zmm2
// CHECK: encoding: [0x62,0xf2,0xfe,0x48,0x74,0xf2]
          vcvtbf162bf8	ymm6, zmm2

// CHECK: vcvtbf162bf8	ymm7 {k1}, zmm3
// CHECK: encoding: [0x62,0xf2,0xfe,0x49,0x74,0xfb]
          vcvtbf162bf8	ymm7 {k1}, zmm3

// CHECK: vcvtbf162bf8	ymm4 {k1} {z}, zmm1
// CHECK: encoding: [0x62,0xf2,0xfe,0xc9,0x74,0xe1]
          vcvtbf162bf8	ymm4 {k1} {z}, zmm1

// CHECK: vcvtbf162bf8	ymm0, zmmword ptr [esp + 8*esi + 268435456]
// CHECK: encoding: [0x62,0xf2,0xfe,0x48,0x74,0x84,0xf4,0x00,0x00,0x00,0x10]
          vcvtbf162bf8	ymm0, zmmword ptr [esp + 8*esi + 268435456]

// CHECK: vcvtbf162bf8	ymm5 {k1}, zmmword ptr [edi + 4*eax + 291]
// CHECK: encoding: [0x62,0xf2,0xfe,0x49,0x74,0xac,0x87,0x23,0x01,0x00,0x00]
          vcvtbf162bf8	ymm5 {k1}, zmmword ptr [edi + 4*eax + 291]

// CHECK: vcvtbf162bf8	ymm2 {k1} {z}, zmmword ptr [2*ebp - 512]
// CHECK: encoding: [0x62,0xf2,0xfe,0xc9,0x74,0x14,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbf162bf8	ymm2 {k1} {z}, zmmword ptr [2*ebp - 512]

// CHECK: vcvtbf162bf8	ymm6, word ptr [eax]{1to32}
// CHECK: encoding: [0x62,0xf2,0xfe,0x58,0x74,0x30]
          vcvtbf162bf8	ymm6, word ptr [eax]{1to32}

// CHECK: vcvtbf162bf8	ymm3 {k1}, word ptr [ecx + 1024]{1to32}
// CHECK: encoding: [0x62,0xf2,0xfe,0x59,0x74,0x99,0x00,0x04,0x00,0x00]
          vcvtbf162bf8	ymm3 {k1}, word ptr [ecx + 1024]{1to32}

// CHECK: vcvtbf162bf8	ymm7 {k1} {z}, word ptr [edx - 256]{1to32}
// CHECK: encoding: [0x62,0xf2,0xfe,0xd9,0x74,0x7a,0x80]
          vcvtbf162bf8	ymm7 {k1} {z}, word ptr [edx - 256]{1to32}

// CHECK: vcvtbf162bf8s	xmm6, xmm2
// CHECK: encoding: [0x62,0xf5,0xfe,0x08,0x74,0xf2]
          vcvtbf162bf8s	xmm6, xmm2

// CHECK: vcvtbf162bf8s	xmm7 {k1}, xmm3
// CHECK: encoding: [0x62,0xf5,0xfe,0x09,0x74,0xfb]
          vcvtbf162bf8s	xmm7 {k1}, xmm3

// CHECK: vcvtbf162bf8s	xmm4 {k1} {z}, xmm1
// CHECK: encoding: [0x62,0xf5,0xfe,0x89,0x74,0xe1]
          vcvtbf162bf8s	xmm4 {k1} {z}, xmm1

// CHECK: vcvtbf162bf8s	xmm0, xmmword ptr [esp + 8*esi + 268435456]
// CHECK: encoding: [0x62,0xf5,0xfe,0x08,0x74,0x84,0xf4,0x00,0x00,0x00,0x10]
          vcvtbf162bf8s	xmm0, xmmword ptr [esp + 8*esi + 268435456]

// CHECK: vcvtbf162bf8s	xmm5 {k1}, xmmword ptr [edi + 4*eax + 291]
// CHECK: encoding: [0x62,0xf5,0xfe,0x09,0x74,0xac,0x87,0x23,0x01,0x00,0x00]
          vcvtbf162bf8s	xmm5 {k1}, xmmword ptr [edi + 4*eax + 291]

// CHECK: vcvtbf162bf8s	xmm2 {k1} {z}, xmmword ptr [2*ebp - 512]
// CHECK: encoding: [0x62,0xf5,0xfe,0x89,0x74,0x14,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbf162bf8s	xmm2 {k1} {z}, xmmword ptr [2*ebp - 512]

// CHECK: vcvtbf162bf8s	xmm6, word ptr [eax]{1to8}
// CHECK: encoding: [0x62,0xf5,0xfe,0x18,0x74,0x30]
          vcvtbf162bf8s	xmm6, word ptr [eax]{1to8}

// CHECK: vcvtbf162bf8s	xmm3 {k1}, word ptr [ecx + 1024]{1to8}
// CHECK: encoding: [0x62,0xf5,0xfe,0x19,0x74,0x99,0x00,0x04,0x00,0x00]
          vcvtbf162bf8s	xmm3 {k1}, word ptr [ecx + 1024]{1to8}

// CHECK: vcvtbf162bf8s	xmm7 {k1} {z}, word ptr [edx - 256]{1to8}
// CHECK: encoding: [0x62,0xf5,0xfe,0x99,0x74,0x7a,0x80]
          vcvtbf162bf8s	xmm7 {k1} {z}, word ptr [edx - 256]{1to8}

// CHECK: vcvtbf162bf8s	xmm4, ymm1
// CHECK: encoding: [0x62,0xf5,0xfe,0x28,0x74,0xe1]
          vcvtbf162bf8s	xmm4, ymm1

// CHECK: vcvtbf162bf8s	xmm5 {k1}, ymm0
// CHECK: encoding: [0x62,0xf5,0xfe,0x29,0x74,0xe8]
          vcvtbf162bf8s	xmm5 {k1}, ymm0

// CHECK: vcvtbf162bf8s	xmm6 {k1} {z}, ymm2
// CHECK: encoding: [0x62,0xf5,0xfe,0xa9,0x74,0xf2]
          vcvtbf162bf8s	xmm6 {k1} {z}, ymm2

// CHECK: vcvtbf162bf8s	xmm3, ymmword ptr [esp + 8*esi + 268435456]
// CHECK: encoding: [0x62,0xf5,0xfe,0x28,0x74,0x9c,0xf4,0x00,0x00,0x00,0x10]
          vcvtbf162bf8s	xmm3, ymmword ptr [esp + 8*esi + 268435456]

// CHECK: vcvtbf162bf8s	xmm7 {k1}, ymmword ptr [edi + 4*eax + 291]
// CHECK: encoding: [0x62,0xf5,0xfe,0x29,0x74,0xbc,0x87,0x23,0x01,0x00,0x00]
          vcvtbf162bf8s	xmm7 {k1}, ymmword ptr [edi + 4*eax + 291]

// CHECK: vcvtbf162bf8s	xmm1 {k1} {z}, ymmword ptr [2*ebp - 512]
// CHECK: encoding: [0x62,0xf5,0xfe,0xa9,0x74,0x0c,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbf162bf8s	xmm1 {k1} {z}, ymmword ptr [2*ebp - 512]

// CHECK: vcvtbf162bf8s	xmm4, word ptr [eax]{1to16}
// CHECK: encoding: [0x62,0xf5,0xfe,0x38,0x74,0x20]
          vcvtbf162bf8s	xmm4, word ptr [eax]{1to16}

// CHECK: vcvtbf162bf8s	xmm0 {k1}, word ptr [ecx + 1024]{1to16}
// CHECK: encoding: [0x62,0xf5,0xfe,0x39,0x74,0x81,0x00,0x04,0x00,0x00]
          vcvtbf162bf8s	xmm0 {k1}, word ptr [ecx + 1024]{1to16}

// CHECK: vcvtbf162bf8s	xmm5 {k1} {z}, word ptr [edx - 256]{1to16}
// CHECK: encoding: [0x62,0xf5,0xfe,0xb9,0x74,0x6a,0x80]
          vcvtbf162bf8s	xmm5 {k1} {z}, word ptr [edx - 256]{1to16}

// CHECK: vcvtbf162bf8s	ymm6, zmm2
// CHECK: encoding: [0x62,0xf5,0xfe,0x48,0x74,0xf2]
          vcvtbf162bf8s	ymm6, zmm2

// CHECK: vcvtbf162bf8s	ymm7 {k1}, zmm3
// CHECK: encoding: [0x62,0xf5,0xfe,0x49,0x74,0xfb]
          vcvtbf162bf8s	ymm7 {k1}, zmm3

// CHECK: vcvtbf162bf8s	ymm4 {k1} {z}, zmm1
// CHECK: encoding: [0x62,0xf5,0xfe,0xc9,0x74,0xe1]
          vcvtbf162bf8s	ymm4 {k1} {z}, zmm1

// CHECK: vcvtbf162bf8s	ymm0, zmmword ptr [esp + 8*esi + 268435456]
// CHECK: encoding: [0x62,0xf5,0xfe,0x48,0x74,0x84,0xf4,0x00,0x00,0x00,0x10]
          vcvtbf162bf8s	ymm0, zmmword ptr [esp + 8*esi + 268435456]

// CHECK: vcvtbf162bf8s	ymm5 {k1}, zmmword ptr [edi + 4*eax + 291]
// CHECK: encoding: [0x62,0xf5,0xfe,0x49,0x74,0xac,0x87,0x23,0x01,0x00,0x00]
          vcvtbf162bf8s	ymm5 {k1}, zmmword ptr [edi + 4*eax + 291]

// CHECK: vcvtbf162bf8s	ymm2 {k1} {z}, zmmword ptr [2*ebp - 512]
// CHECK: encoding: [0x62,0xf5,0xfe,0xc9,0x74,0x14,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbf162bf8s	ymm2 {k1} {z}, zmmword ptr [2*ebp - 512]

// CHECK: vcvtbf162bf8s	ymm6, word ptr [eax]{1to32}
// CHECK: encoding: [0x62,0xf5,0xfe,0x58,0x74,0x30]
          vcvtbf162bf8s	ymm6, word ptr [eax]{1to32}

// CHECK: vcvtbf162bf8s	ymm3 {k1}, word ptr [ecx + 1024]{1to32}
// CHECK: encoding: [0x62,0xf5,0xfe,0x59,0x74,0x99,0x00,0x04,0x00,0x00]
          vcvtbf162bf8s	ymm3 {k1}, word ptr [ecx + 1024]{1to32}

// CHECK: vcvtbf162bf8s	ymm7 {k1} {z}, word ptr [edx - 256]{1to32}
// CHECK: encoding: [0x62,0xf5,0xfe,0xd9,0x74,0x7a,0x80]
          vcvtbf162bf8s	ymm7 {k1} {z}, word ptr [edx - 256]{1to32}

// CHECK: vcvtbf162hf8	xmm6, xmm2
// CHECK: encoding: [0x62,0xf5,0xfe,0x08,0x18,0xf2]
          vcvtbf162hf8	xmm6, xmm2

// CHECK: vcvtbf162hf8	xmm7 {k1}, xmm3
// CHECK: encoding: [0x62,0xf5,0xfe,0x09,0x18,0xfb]
          vcvtbf162hf8	xmm7 {k1}, xmm3

// CHECK: vcvtbf162hf8	xmm4 {k1} {z}, xmm1
// CHECK: encoding: [0x62,0xf5,0xfe,0x89,0x18,0xe1]
          vcvtbf162hf8	xmm4 {k1} {z}, xmm1

// CHECK: vcvtbf162hf8	xmm0, xmmword ptr [esp + 8*esi + 268435456]
// CHECK: encoding: [0x62,0xf5,0xfe,0x08,0x18,0x84,0xf4,0x00,0x00,0x00,0x10]
          vcvtbf162hf8	xmm0, xmmword ptr [esp + 8*esi + 268435456]

// CHECK: vcvtbf162hf8	xmm5 {k1}, xmmword ptr [edi + 4*eax + 291]
// CHECK: encoding: [0x62,0xf5,0xfe,0x09,0x18,0xac,0x87,0x23,0x01,0x00,0x00]
          vcvtbf162hf8	xmm5 {k1}, xmmword ptr [edi + 4*eax + 291]

// CHECK: vcvtbf162hf8	xmm2 {k1} {z}, xmmword ptr [2*ebp - 512]
// CHECK: encoding: [0x62,0xf5,0xfe,0x89,0x18,0x14,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbf162hf8	xmm2 {k1} {z}, xmmword ptr [2*ebp - 512]

// CHECK: vcvtbf162hf8	xmm6, word ptr [eax]{1to8}
// CHECK: encoding: [0x62,0xf5,0xfe,0x18,0x18,0x30]
          vcvtbf162hf8	xmm6, word ptr [eax]{1to8}

// CHECK: vcvtbf162hf8	xmm3 {k1}, word ptr [ecx + 1024]{1to8}
// CHECK: encoding: [0x62,0xf5,0xfe,0x19,0x18,0x99,0x00,0x04,0x00,0x00]
          vcvtbf162hf8	xmm3 {k1}, word ptr [ecx + 1024]{1to8}

// CHECK: vcvtbf162hf8	xmm7 {k1} {z}, word ptr [edx - 256]{1to8}
// CHECK: encoding: [0x62,0xf5,0xfe,0x99,0x18,0x7a,0x80]
          vcvtbf162hf8	xmm7 {k1} {z}, word ptr [edx - 256]{1to8}

// CHECK: vcvtbf162hf8	xmm4, ymm1
// CHECK: encoding: [0x62,0xf5,0xfe,0x28,0x18,0xe1]
          vcvtbf162hf8	xmm4, ymm1

// CHECK: vcvtbf162hf8	xmm5 {k1}, ymm0
// CHECK: encoding: [0x62,0xf5,0xfe,0x29,0x18,0xe8]
          vcvtbf162hf8	xmm5 {k1}, ymm0

// CHECK: vcvtbf162hf8	xmm6 {k1} {z}, ymm2
// CHECK: encoding: [0x62,0xf5,0xfe,0xa9,0x18,0xf2]
          vcvtbf162hf8	xmm6 {k1} {z}, ymm2

// CHECK: vcvtbf162hf8	xmm3, ymmword ptr [esp + 8*esi + 268435456]
// CHECK: encoding: [0x62,0xf5,0xfe,0x28,0x18,0x9c,0xf4,0x00,0x00,0x00,0x10]
          vcvtbf162hf8	xmm3, ymmword ptr [esp + 8*esi + 268435456]

// CHECK: vcvtbf162hf8	xmm7 {k1}, ymmword ptr [edi + 4*eax + 291]
// CHECK: encoding: [0x62,0xf5,0xfe,0x29,0x18,0xbc,0x87,0x23,0x01,0x00,0x00]
          vcvtbf162hf8	xmm7 {k1}, ymmword ptr [edi + 4*eax + 291]

// CHECK: vcvtbf162hf8	xmm1 {k1} {z}, ymmword ptr [2*ebp - 512]
// CHECK: encoding: [0x62,0xf5,0xfe,0xa9,0x18,0x0c,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbf162hf8	xmm1 {k1} {z}, ymmword ptr [2*ebp - 512]

// CHECK: vcvtbf162hf8	xmm4, word ptr [eax]{1to16}
// CHECK: encoding: [0x62,0xf5,0xfe,0x38,0x18,0x20]
          vcvtbf162hf8	xmm4, word ptr [eax]{1to16}

// CHECK: vcvtbf162hf8	xmm0 {k1}, word ptr [ecx + 1024]{1to16}
// CHECK: encoding: [0x62,0xf5,0xfe,0x39,0x18,0x81,0x00,0x04,0x00,0x00]
          vcvtbf162hf8	xmm0 {k1}, word ptr [ecx + 1024]{1to16}

// CHECK: vcvtbf162hf8	xmm5 {k1} {z}, word ptr [edx - 256]{1to16}
// CHECK: encoding: [0x62,0xf5,0xfe,0xb9,0x18,0x6a,0x80]
          vcvtbf162hf8	xmm5 {k1} {z}, word ptr [edx - 256]{1to16}

// CHECK: vcvtbf162hf8	ymm6, zmm2
// CHECK: encoding: [0x62,0xf5,0xfe,0x48,0x18,0xf2]
          vcvtbf162hf8	ymm6, zmm2

// CHECK: vcvtbf162hf8	ymm7 {k1}, zmm3
// CHECK: encoding: [0x62,0xf5,0xfe,0x49,0x18,0xfb]
          vcvtbf162hf8	ymm7 {k1}, zmm3

// CHECK: vcvtbf162hf8	ymm4 {k1} {z}, zmm1
// CHECK: encoding: [0x62,0xf5,0xfe,0xc9,0x18,0xe1]
          vcvtbf162hf8	ymm4 {k1} {z}, zmm1

// CHECK: vcvtbf162hf8	ymm0, zmmword ptr [esp + 8*esi + 268435456]
// CHECK: encoding: [0x62,0xf5,0xfe,0x48,0x18,0x84,0xf4,0x00,0x00,0x00,0x10]
          vcvtbf162hf8	ymm0, zmmword ptr [esp + 8*esi + 268435456]

// CHECK: vcvtbf162hf8	ymm5 {k1}, zmmword ptr [edi + 4*eax + 291]
// CHECK: encoding: [0x62,0xf5,0xfe,0x49,0x18,0xac,0x87,0x23,0x01,0x00,0x00]
          vcvtbf162hf8	ymm5 {k1}, zmmword ptr [edi + 4*eax + 291]

// CHECK: vcvtbf162hf8	ymm2 {k1} {z}, zmmword ptr [2*ebp - 512]
// CHECK: encoding: [0x62,0xf5,0xfe,0xc9,0x18,0x14,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbf162hf8	ymm2 {k1} {z}, zmmword ptr [2*ebp - 512]

// CHECK: vcvtbf162hf8	ymm6, word ptr [eax]{1to32}
// CHECK: encoding: [0x62,0xf5,0xfe,0x58,0x18,0x30]
          vcvtbf162hf8	ymm6, word ptr [eax]{1to32}

// CHECK: vcvtbf162hf8	ymm3 {k1}, word ptr [ecx + 1024]{1to32}
// CHECK: encoding: [0x62,0xf5,0xfe,0x59,0x18,0x99,0x00,0x04,0x00,0x00]
          vcvtbf162hf8	ymm3 {k1}, word ptr [ecx + 1024]{1to32}

// CHECK: vcvtbf162hf8	ymm7 {k1} {z}, word ptr [edx - 256]{1to32}
// CHECK: encoding: [0x62,0xf5,0xfe,0xd9,0x18,0x7a,0x80]
          vcvtbf162hf8	ymm7 {k1} {z}, word ptr [edx - 256]{1to32}

// CHECK: vcvtbf162hf8s	xmm6, xmm2
// CHECK: encoding: [0x62,0xf5,0xfe,0x08,0x1b,0xf2]
          vcvtbf162hf8s	xmm6, xmm2

// CHECK: vcvtbf162hf8s	xmm7 {k1}, xmm3
// CHECK: encoding: [0x62,0xf5,0xfe,0x09,0x1b,0xfb]
          vcvtbf162hf8s	xmm7 {k1}, xmm3

// CHECK: vcvtbf162hf8s	xmm4 {k1} {z}, xmm1
// CHECK: encoding: [0x62,0xf5,0xfe,0x89,0x1b,0xe1]
          vcvtbf162hf8s	xmm4 {k1} {z}, xmm1

// CHECK: vcvtbf162hf8s	xmm0, xmmword ptr [esp + 8*esi + 268435456]
// CHECK: encoding: [0x62,0xf5,0xfe,0x08,0x1b,0x84,0xf4,0x00,0x00,0x00,0x10]
          vcvtbf162hf8s	xmm0, xmmword ptr [esp + 8*esi + 268435456]

// CHECK: vcvtbf162hf8s	xmm5 {k1}, xmmword ptr [edi + 4*eax + 291]
// CHECK: encoding: [0x62,0xf5,0xfe,0x09,0x1b,0xac,0x87,0x23,0x01,0x00,0x00]
          vcvtbf162hf8s	xmm5 {k1}, xmmword ptr [edi + 4*eax + 291]

// CHECK: vcvtbf162hf8s	xmm2 {k1} {z}, xmmword ptr [2*ebp - 512]
// CHECK: encoding: [0x62,0xf5,0xfe,0x89,0x1b,0x14,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbf162hf8s	xmm2 {k1} {z}, xmmword ptr [2*ebp - 512]

// CHECK: vcvtbf162hf8s	xmm6, word ptr [eax]{1to8}
// CHECK: encoding: [0x62,0xf5,0xfe,0x18,0x1b,0x30]
          vcvtbf162hf8s	xmm6, word ptr [eax]{1to8}

// CHECK: vcvtbf162hf8s	xmm3 {k1}, word ptr [ecx + 1024]{1to8}
// CHECK: encoding: [0x62,0xf5,0xfe,0x19,0x1b,0x99,0x00,0x04,0x00,0x00]
          vcvtbf162hf8s	xmm3 {k1}, word ptr [ecx + 1024]{1to8}

// CHECK: vcvtbf162hf8s	xmm7 {k1} {z}, word ptr [edx - 256]{1to8}
// CHECK: encoding: [0x62,0xf5,0xfe,0x99,0x1b,0x7a,0x80]
          vcvtbf162hf8s	xmm7 {k1} {z}, word ptr [edx - 256]{1to8}

// CHECK: vcvtbf162hf8s	xmm4, ymm1
// CHECK: encoding: [0x62,0xf5,0xfe,0x28,0x1b,0xe1]
          vcvtbf162hf8s	xmm4, ymm1

// CHECK: vcvtbf162hf8s	xmm5 {k1}, ymm0
// CHECK: encoding: [0x62,0xf5,0xfe,0x29,0x1b,0xe8]
          vcvtbf162hf8s	xmm5 {k1}, ymm0

// CHECK: vcvtbf162hf8s	xmm6 {k1} {z}, ymm2
// CHECK: encoding: [0x62,0xf5,0xfe,0xa9,0x1b,0xf2]
          vcvtbf162hf8s	xmm6 {k1} {z}, ymm2

// CHECK: vcvtbf162hf8s	xmm3, ymmword ptr [esp + 8*esi + 268435456]
// CHECK: encoding: [0x62,0xf5,0xfe,0x28,0x1b,0x9c,0xf4,0x00,0x00,0x00,0x10]
          vcvtbf162hf8s	xmm3, ymmword ptr [esp + 8*esi + 268435456]

// CHECK: vcvtbf162hf8s	xmm7 {k1}, ymmword ptr [edi + 4*eax + 291]
// CHECK: encoding: [0x62,0xf5,0xfe,0x29,0x1b,0xbc,0x87,0x23,0x01,0x00,0x00]
          vcvtbf162hf8s	xmm7 {k1}, ymmword ptr [edi + 4*eax + 291]

// CHECK: vcvtbf162hf8s	xmm1 {k1} {z}, ymmword ptr [2*ebp - 512]
// CHECK: encoding: [0x62,0xf5,0xfe,0xa9,0x1b,0x0c,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbf162hf8s	xmm1 {k1} {z}, ymmword ptr [2*ebp - 512]

// CHECK: vcvtbf162hf8s	xmm4, word ptr [eax]{1to16}
// CHECK: encoding: [0x62,0xf5,0xfe,0x38,0x1b,0x20]
          vcvtbf162hf8s	xmm4, word ptr [eax]{1to16}

// CHECK: vcvtbf162hf8s	xmm0 {k1}, word ptr [ecx + 1024]{1to16}
// CHECK: encoding: [0x62,0xf5,0xfe,0x39,0x1b,0x81,0x00,0x04,0x00,0x00]
          vcvtbf162hf8s	xmm0 {k1}, word ptr [ecx + 1024]{1to16}

// CHECK: vcvtbf162hf8s	xmm5 {k1} {z}, word ptr [edx - 256]{1to16}
// CHECK: encoding: [0x62,0xf5,0xfe,0xb9,0x1b,0x6a,0x80]
          vcvtbf162hf8s	xmm5 {k1} {z}, word ptr [edx - 256]{1to16}

// CHECK: vcvtbf162hf8s	ymm6, zmm2
// CHECK: encoding: [0x62,0xf5,0xfe,0x48,0x1b,0xf2]
          vcvtbf162hf8s	ymm6, zmm2

// CHECK: vcvtbf162hf8s	ymm7 {k1}, zmm3
// CHECK: encoding: [0x62,0xf5,0xfe,0x49,0x1b,0xfb]
          vcvtbf162hf8s	ymm7 {k1}, zmm3

// CHECK: vcvtbf162hf8s	ymm4 {k1} {z}, zmm1
// CHECK: encoding: [0x62,0xf5,0xfe,0xc9,0x1b,0xe1]
          vcvtbf162hf8s	ymm4 {k1} {z}, zmm1

// CHECK: vcvtbf162hf8s	ymm0, zmmword ptr [esp + 8*esi + 268435456]
// CHECK: encoding: [0x62,0xf5,0xfe,0x48,0x1b,0x84,0xf4,0x00,0x00,0x00,0x10]
          vcvtbf162hf8s	ymm0, zmmword ptr [esp + 8*esi + 268435456]

// CHECK: vcvtbf162hf8s	ymm5 {k1}, zmmword ptr [edi + 4*eax + 291]
// CHECK: encoding: [0x62,0xf5,0xfe,0x49,0x1b,0xac,0x87,0x23,0x01,0x00,0x00]
          vcvtbf162hf8s	ymm5 {k1}, zmmword ptr [edi + 4*eax + 291]

// CHECK: vcvtbf162hf8s	ymm2 {k1} {z}, zmmword ptr [2*ebp - 512]
// CHECK: encoding: [0x62,0xf5,0xfe,0xc9,0x1b,0x14,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbf162hf8s	ymm2 {k1} {z}, zmmword ptr [2*ebp - 512]

// CHECK: vcvtbf162hf8s	ymm6, word ptr [eax]{1to32}
// CHECK: encoding: [0x62,0xf5,0xfe,0x58,0x1b,0x30]
          vcvtbf162hf8s	ymm6, word ptr [eax]{1to32}

// CHECK: vcvtbf162hf8s	ymm3 {k1}, word ptr [ecx + 1024]{1to32}
// CHECK: encoding: [0x62,0xf5,0xfe,0x59,0x1b,0x99,0x00,0x04,0x00,0x00]
          vcvtbf162hf8s	ymm3 {k1}, word ptr [ecx + 1024]{1to32}

// CHECK: vcvtbf162hf8s	ymm7 {k1} {z}, word ptr [edx - 256]{1to32}
// CHECK: encoding: [0x62,0xf5,0xfe,0xd9,0x1b,0x7a,0x80]
          vcvtbf162hf8s	ymm7 {k1} {z}, word ptr [edx - 256]{1to32}

// CHECK: vcvtbf162uf8	xmm6, xmm2
// CHECK: encoding: [0x62,0xf5,0xfe,0x08,0x16,0xf2]
          vcvtbf162uf8	xmm6, xmm2

// CHECK: vcvtbf162uf8	xmm7 {k1}, xmm3
// CHECK: encoding: [0x62,0xf5,0xfe,0x09,0x16,0xfb]
          vcvtbf162uf8	xmm7 {k1}, xmm3

// CHECK: vcvtbf162uf8	xmm4 {k1} {z}, xmm1
// CHECK: encoding: [0x62,0xf5,0xfe,0x89,0x16,0xe1]
          vcvtbf162uf8	xmm4 {k1} {z}, xmm1

// CHECK: vcvtbf162uf8	xmm0, xmmword ptr [esp + 8*esi + 268435456]
// CHECK: encoding: [0x62,0xf5,0xfe,0x08,0x16,0x84,0xf4,0x00,0x00,0x00,0x10]
          vcvtbf162uf8	xmm0, xmmword ptr [esp + 8*esi + 268435456]

// CHECK: vcvtbf162uf8	xmm5 {k1}, xmmword ptr [edi + 4*eax + 291]
// CHECK: encoding: [0x62,0xf5,0xfe,0x09,0x16,0xac,0x87,0x23,0x01,0x00,0x00]
          vcvtbf162uf8	xmm5 {k1}, xmmword ptr [edi + 4*eax + 291]

// CHECK: vcvtbf162uf8	xmm2 {k1} {z}, xmmword ptr [2*ebp - 512]
// CHECK: encoding: [0x62,0xf5,0xfe,0x89,0x16,0x14,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbf162uf8	xmm2 {k1} {z}, xmmword ptr [2*ebp - 512]

// CHECK: vcvtbf162uf8	xmm6, word ptr [eax]{1to8}
// CHECK: encoding: [0x62,0xf5,0xfe,0x18,0x16,0x30]
          vcvtbf162uf8	xmm6, word ptr [eax]{1to8}

// CHECK: vcvtbf162uf8	xmm3 {k1}, word ptr [ecx + 1024]{1to8}
// CHECK: encoding: [0x62,0xf5,0xfe,0x19,0x16,0x99,0x00,0x04,0x00,0x00]
          vcvtbf162uf8	xmm3 {k1}, word ptr [ecx + 1024]{1to8}

// CHECK: vcvtbf162uf8	xmm7 {k1} {z}, word ptr [edx - 256]{1to8}
// CHECK: encoding: [0x62,0xf5,0xfe,0x99,0x16,0x7a,0x80]
          vcvtbf162uf8	xmm7 {k1} {z}, word ptr [edx - 256]{1to8}

// CHECK: vcvtbf162uf8	xmm4, ymm1
// CHECK: encoding: [0x62,0xf5,0xfe,0x28,0x16,0xe1]
          vcvtbf162uf8	xmm4, ymm1

// CHECK: vcvtbf162uf8	xmm5 {k1}, ymm0
// CHECK: encoding: [0x62,0xf5,0xfe,0x29,0x16,0xe8]
          vcvtbf162uf8	xmm5 {k1}, ymm0

// CHECK: vcvtbf162uf8	xmm6 {k1} {z}, ymm2
// CHECK: encoding: [0x62,0xf5,0xfe,0xa9,0x16,0xf2]
          vcvtbf162uf8	xmm6 {k1} {z}, ymm2

// CHECK: vcvtbf162uf8	xmm3, ymmword ptr [esp + 8*esi + 268435456]
// CHECK: encoding: [0x62,0xf5,0xfe,0x28,0x16,0x9c,0xf4,0x00,0x00,0x00,0x10]
          vcvtbf162uf8	xmm3, ymmword ptr [esp + 8*esi + 268435456]

// CHECK: vcvtbf162uf8	xmm7 {k1}, ymmword ptr [edi + 4*eax + 291]
// CHECK: encoding: [0x62,0xf5,0xfe,0x29,0x16,0xbc,0x87,0x23,0x01,0x00,0x00]
          vcvtbf162uf8	xmm7 {k1}, ymmword ptr [edi + 4*eax + 291]

// CHECK: vcvtbf162uf8	xmm1 {k1} {z}, ymmword ptr [2*ebp - 512]
// CHECK: encoding: [0x62,0xf5,0xfe,0xa9,0x16,0x0c,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbf162uf8	xmm1 {k1} {z}, ymmword ptr [2*ebp - 512]

// CHECK: vcvtbf162uf8	xmm4, word ptr [eax]{1to16}
// CHECK: encoding: [0x62,0xf5,0xfe,0x38,0x16,0x20]
          vcvtbf162uf8	xmm4, word ptr [eax]{1to16}

// CHECK: vcvtbf162uf8	xmm0 {k1}, word ptr [ecx + 1024]{1to16}
// CHECK: encoding: [0x62,0xf5,0xfe,0x39,0x16,0x81,0x00,0x04,0x00,0x00]
          vcvtbf162uf8	xmm0 {k1}, word ptr [ecx + 1024]{1to16}

// CHECK: vcvtbf162uf8	xmm5 {k1} {z}, word ptr [edx - 256]{1to16}
// CHECK: encoding: [0x62,0xf5,0xfe,0xb9,0x16,0x6a,0x80]
          vcvtbf162uf8	xmm5 {k1} {z}, word ptr [edx - 256]{1to16}

// CHECK: vcvtbf162uf8	ymm6, zmm2
// CHECK: encoding: [0x62,0xf5,0xfe,0x48,0x16,0xf2]
          vcvtbf162uf8	ymm6, zmm2

// CHECK: vcvtbf162uf8	ymm7 {k1}, zmm3
// CHECK: encoding: [0x62,0xf5,0xfe,0x49,0x16,0xfb]
          vcvtbf162uf8	ymm7 {k1}, zmm3

// CHECK: vcvtbf162uf8	ymm4 {k1} {z}, zmm1
// CHECK: encoding: [0x62,0xf5,0xfe,0xc9,0x16,0xe1]
          vcvtbf162uf8	ymm4 {k1} {z}, zmm1

// CHECK: vcvtbf162uf8	ymm0, zmmword ptr [esp + 8*esi + 268435456]
// CHECK: encoding: [0x62,0xf5,0xfe,0x48,0x16,0x84,0xf4,0x00,0x00,0x00,0x10]
          vcvtbf162uf8	ymm0, zmmword ptr [esp + 8*esi + 268435456]

// CHECK: vcvtbf162uf8	ymm5 {k1}, zmmword ptr [edi + 4*eax + 291]
// CHECK: encoding: [0x62,0xf5,0xfe,0x49,0x16,0xac,0x87,0x23,0x01,0x00,0x00]
          vcvtbf162uf8	ymm5 {k1}, zmmword ptr [edi + 4*eax + 291]

// CHECK: vcvtbf162uf8	ymm2 {k1} {z}, zmmword ptr [2*ebp - 512]
// CHECK: encoding: [0x62,0xf5,0xfe,0xc9,0x16,0x14,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbf162uf8	ymm2 {k1} {z}, zmmword ptr [2*ebp - 512]

// CHECK: vcvtbf162uf8	ymm6, word ptr [eax]{1to32}
// CHECK: encoding: [0x62,0xf5,0xfe,0x58,0x16,0x30]
          vcvtbf162uf8	ymm6, word ptr [eax]{1to32}

// CHECK: vcvtbf162uf8	ymm3 {k1}, word ptr [ecx + 1024]{1to32}
// CHECK: encoding: [0x62,0xf5,0xfe,0x59,0x16,0x99,0x00,0x04,0x00,0x00]
          vcvtbf162uf8	ymm3 {k1}, word ptr [ecx + 1024]{1to32}

// CHECK: vcvtbf162uf8	ymm7 {k1} {z}, word ptr [edx - 256]{1to32}
// CHECK: encoding: [0x62,0xf5,0xfe,0xd9,0x16,0x7a,0x80]
          vcvtbf162uf8	ymm7 {k1} {z}, word ptr [edx - 256]{1to32}

// CHECK: vcvtbf162uf8s	xmm6, xmm2
// CHECK: encoding: [0x62,0xf5,0xfe,0x08,0x17,0xf2]
          vcvtbf162uf8s	xmm6, xmm2

// CHECK: vcvtbf162uf8s	xmm7 {k1}, xmm3
// CHECK: encoding: [0x62,0xf5,0xfe,0x09,0x17,0xfb]
          vcvtbf162uf8s	xmm7 {k1}, xmm3

// CHECK: vcvtbf162uf8s	xmm4 {k1} {z}, xmm1
// CHECK: encoding: [0x62,0xf5,0xfe,0x89,0x17,0xe1]
          vcvtbf162uf8s	xmm4 {k1} {z}, xmm1

// CHECK: vcvtbf162uf8s	xmm0, xmmword ptr [esp + 8*esi + 268435456]
// CHECK: encoding: [0x62,0xf5,0xfe,0x08,0x17,0x84,0xf4,0x00,0x00,0x00,0x10]
          vcvtbf162uf8s	xmm0, xmmword ptr [esp + 8*esi + 268435456]

// CHECK: vcvtbf162uf8s	xmm5 {k1}, xmmword ptr [edi + 4*eax + 291]
// CHECK: encoding: [0x62,0xf5,0xfe,0x09,0x17,0xac,0x87,0x23,0x01,0x00,0x00]
          vcvtbf162uf8s	xmm5 {k1}, xmmword ptr [edi + 4*eax + 291]

// CHECK: vcvtbf162uf8s	xmm2 {k1} {z}, xmmword ptr [2*ebp - 512]
// CHECK: encoding: [0x62,0xf5,0xfe,0x89,0x17,0x14,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbf162uf8s	xmm2 {k1} {z}, xmmword ptr [2*ebp - 512]

// CHECK: vcvtbf162uf8s	xmm6, word ptr [eax]{1to8}
// CHECK: encoding: [0x62,0xf5,0xfe,0x18,0x17,0x30]
          vcvtbf162uf8s	xmm6, word ptr [eax]{1to8}

// CHECK: vcvtbf162uf8s	xmm3 {k1}, word ptr [ecx + 1024]{1to8}
// CHECK: encoding: [0x62,0xf5,0xfe,0x19,0x17,0x99,0x00,0x04,0x00,0x00]
          vcvtbf162uf8s	xmm3 {k1}, word ptr [ecx + 1024]{1to8}

// CHECK: vcvtbf162uf8s	xmm7 {k1} {z}, word ptr [edx - 256]{1to8}
// CHECK: encoding: [0x62,0xf5,0xfe,0x99,0x17,0x7a,0x80]
          vcvtbf162uf8s	xmm7 {k1} {z}, word ptr [edx - 256]{1to8}

// CHECK: vcvtbf162uf8s	xmm4, ymm1
// CHECK: encoding: [0x62,0xf5,0xfe,0x28,0x17,0xe1]
          vcvtbf162uf8s	xmm4, ymm1

// CHECK: vcvtbf162uf8s	xmm5 {k1}, ymm0
// CHECK: encoding: [0x62,0xf5,0xfe,0x29,0x17,0xe8]
          vcvtbf162uf8s	xmm5 {k1}, ymm0

// CHECK: vcvtbf162uf8s	xmm6 {k1} {z}, ymm2
// CHECK: encoding: [0x62,0xf5,0xfe,0xa9,0x17,0xf2]
          vcvtbf162uf8s	xmm6 {k1} {z}, ymm2

// CHECK: vcvtbf162uf8s	xmm3, ymmword ptr [esp + 8*esi + 268435456]
// CHECK: encoding: [0x62,0xf5,0xfe,0x28,0x17,0x9c,0xf4,0x00,0x00,0x00,0x10]
          vcvtbf162uf8s	xmm3, ymmword ptr [esp + 8*esi + 268435456]

// CHECK: vcvtbf162uf8s	xmm7 {k1}, ymmword ptr [edi + 4*eax + 291]
// CHECK: encoding: [0x62,0xf5,0xfe,0x29,0x17,0xbc,0x87,0x23,0x01,0x00,0x00]
          vcvtbf162uf8s	xmm7 {k1}, ymmword ptr [edi + 4*eax + 291]

// CHECK: vcvtbf162uf8s	xmm1 {k1} {z}, ymmword ptr [2*ebp - 512]
// CHECK: encoding: [0x62,0xf5,0xfe,0xa9,0x17,0x0c,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbf162uf8s	xmm1 {k1} {z}, ymmword ptr [2*ebp - 512]

// CHECK: vcvtbf162uf8s	xmm4, word ptr [eax]{1to16}
// CHECK: encoding: [0x62,0xf5,0xfe,0x38,0x17,0x20]
          vcvtbf162uf8s	xmm4, word ptr [eax]{1to16}

// CHECK: vcvtbf162uf8s	xmm0 {k1}, word ptr [ecx + 1024]{1to16}
// CHECK: encoding: [0x62,0xf5,0xfe,0x39,0x17,0x81,0x00,0x04,0x00,0x00]
          vcvtbf162uf8s	xmm0 {k1}, word ptr [ecx + 1024]{1to16}

// CHECK: vcvtbf162uf8s	xmm5 {k1} {z}, word ptr [edx - 256]{1to16}
// CHECK: encoding: [0x62,0xf5,0xfe,0xb9,0x17,0x6a,0x80]
          vcvtbf162uf8s	xmm5 {k1} {z}, word ptr [edx - 256]{1to16}

// CHECK: vcvtbf162uf8s	ymm6, zmm2
// CHECK: encoding: [0x62,0xf5,0xfe,0x48,0x17,0xf2]
          vcvtbf162uf8s	ymm6, zmm2

// CHECK: vcvtbf162uf8s	ymm7 {k1}, zmm3
// CHECK: encoding: [0x62,0xf5,0xfe,0x49,0x17,0xfb]
          vcvtbf162uf8s	ymm7 {k1}, zmm3

// CHECK: vcvtbf162uf8s	ymm4 {k1} {z}, zmm1
// CHECK: encoding: [0x62,0xf5,0xfe,0xc9,0x17,0xe1]
          vcvtbf162uf8s	ymm4 {k1} {z}, zmm1

// CHECK: vcvtbf162uf8s	ymm0, zmmword ptr [esp + 8*esi + 268435456]
// CHECK: encoding: [0x62,0xf5,0xfe,0x48,0x17,0x84,0xf4,0x00,0x00,0x00,0x10]
          vcvtbf162uf8s	ymm0, zmmword ptr [esp + 8*esi + 268435456]

// CHECK: vcvtbf162uf8s	ymm5 {k1}, zmmword ptr [edi + 4*eax + 291]
// CHECK: encoding: [0x62,0xf5,0xfe,0x49,0x17,0xac,0x87,0x23,0x01,0x00,0x00]
          vcvtbf162uf8s	ymm5 {k1}, zmmword ptr [edi + 4*eax + 291]

// CHECK: vcvtbf162uf8s	ymm2 {k1} {z}, zmmword ptr [2*ebp - 512]
// CHECK: encoding: [0x62,0xf5,0xfe,0xc9,0x17,0x14,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbf162uf8s	ymm2 {k1} {z}, zmmword ptr [2*ebp - 512]

// CHECK: vcvtbf162uf8s	ymm6, word ptr [eax]{1to32}
// CHECK: encoding: [0x62,0xf5,0xfe,0x58,0x17,0x30]
          vcvtbf162uf8s	ymm6, word ptr [eax]{1to32}

// CHECK: vcvtbf162uf8s	ymm3 {k1}, word ptr [ecx + 1024]{1to32}
// CHECK: encoding: [0x62,0xf5,0xfe,0x59,0x17,0x99,0x00,0x04,0x00,0x00]
          vcvtbf162uf8s	ymm3 {k1}, word ptr [ecx + 1024]{1to32}

// CHECK: vcvtbf162uf8s	ymm7 {k1} {z}, word ptr [edx - 256]{1to32}
// CHECK: encoding: [0x62,0xf5,0xfe,0xd9,0x17,0x7a,0x80]
          vcvtbf162uf8s	ymm7 {k1} {z}, word ptr [edx - 256]{1to32}

// CHECK: vcvt2bf162bf8	xmm3, xmm6, xmm2
// CHECK: encoding: [0x62,0xf2,0xcf,0x08,0x74,0xda]
          vcvt2bf162bf8	xmm3, xmm6, xmm2

// CHECK: vcvt2bf162bf8	xmm4 {k1}, xmm1, xmm7
// CHECK: encoding: [0x62,0xf2,0xf7,0x09,0x74,0xe7]
          vcvt2bf162bf8	xmm4 {k1}, xmm1, xmm7

// CHECK: vcvt2bf162bf8	xmm2 {k1} {z}, xmm5, xmm0
// CHECK: encoding: [0x62,0xf2,0xd7,0x89,0x74,0xd0]
          vcvt2bf162bf8	xmm2 {k1} {z}, xmm5, xmm0

// CHECK: vcvt2bf162bf8	xmm3, xmm6, xmmword ptr [esp + 8*esi + 268435456]
// CHECK: encoding: [0x62,0xf2,0xcf,0x08,0x74,0x9c,0xf4,0x00,0x00,0x00,0x10]
          vcvt2bf162bf8	xmm3, xmm6, xmmword ptr [esp + 8*esi + 268435456]

// CHECK: vcvt2bf162bf8	xmm1 {k1}, xmm7, xmmword ptr [edi + 4*eax + 291]
// CHECK: encoding: [0x62,0xf2,0xc7,0x09,0x74,0x8c,0x87,0x23,0x01,0x00,0x00]
          vcvt2bf162bf8	xmm1 {k1}, xmm7, xmmword ptr [edi + 4*eax + 291]

// CHECK: vcvt2bf162bf8	xmm0 {k1} {z}, xmm4, xmmword ptr [2*ebp - 512]
// CHECK: encoding: [0x62,0xf2,0xdf,0x89,0x74,0x04,0x6d,0x00,0xfe,0xff,0xff]
          vcvt2bf162bf8	xmm0 {k1} {z}, xmm4, xmmword ptr [2*ebp - 512]

// CHECK: vcvt2bf162bf8	xmm2, xmm5, word ptr [eax]{1to8}
// CHECK: encoding: [0x62,0xf2,0xd7,0x18,0x74,0x10]
          vcvt2bf162bf8	xmm2, xmm5, word ptr [eax]{1to8}

// CHECK: vcvt2bf162bf8	xmm3 {k1}, xmm6, word ptr [ecx + 1024]{1to8}
// CHECK: encoding: [0x62,0xf2,0xcf,0x19,0x74,0x99,0x00,0x04,0x00,0x00]
          vcvt2bf162bf8	xmm3 {k1}, xmm6, word ptr [ecx + 1024]{1to8}

// CHECK: vcvt2bf162bf8	xmm1 {k1} {z}, xmm7, word ptr [edx - 256]{1to8}
// CHECK: encoding: [0x62,0xf2,0xc7,0x99,0x74,0x4a,0x80]
          vcvt2bf162bf8	xmm1 {k1} {z}, xmm7, word ptr [edx - 256]{1to8}

// CHECK: vcvt2bf162bf8	ymm5, ymm0, ymm4
// CHECK: encoding: [0x62,0xf2,0xff,0x28,0x74,0xec]
          vcvt2bf162bf8	ymm5, ymm0, ymm4

// CHECK: vcvt2bf162bf8	ymm3 {k1}, ymm6, ymm2
// CHECK: encoding: [0x62,0xf2,0xcf,0x29,0x74,0xda]
          vcvt2bf162bf8	ymm3 {k1}, ymm6, ymm2

// CHECK: vcvt2bf162bf8	ymm4 {k1} {z}, ymm1, ymm7
// CHECK: encoding: [0x62,0xf2,0xf7,0xa9,0x74,0xe7]
          vcvt2bf162bf8	ymm4 {k1} {z}, ymm1, ymm7

// CHECK: vcvt2bf162bf8	ymm5, ymm0, ymmword ptr [esp + 8*esi + 268435456]
// CHECK: encoding: [0x62,0xf2,0xff,0x28,0x74,0xac,0xf4,0x00,0x00,0x00,0x10]
          vcvt2bf162bf8	ymm5, ymm0, ymmword ptr [esp + 8*esi + 268435456]

// CHECK: vcvt2bf162bf8	ymm6 {k1}, ymm2, ymmword ptr [edi + 4*eax + 291]
// CHECK: encoding: [0x62,0xf2,0xef,0x29,0x74,0xb4,0x87,0x23,0x01,0x00,0x00]
          vcvt2bf162bf8	ymm6 {k1}, ymm2, ymmword ptr [edi + 4*eax + 291]

// CHECK: vcvt2bf162bf8	ymm7 {k1} {z}, ymm3, ymmword ptr [2*ebp - 512]
// CHECK: encoding: [0x62,0xf2,0xe7,0xa9,0x74,0x3c,0x6d,0x00,0xfe,0xff,0xff]
          vcvt2bf162bf8	ymm7 {k1} {z}, ymm3, ymmword ptr [2*ebp - 512]

// CHECK: vcvt2bf162bf8	ymm4, ymm1, word ptr [eax]{1to16}
// CHECK: encoding: [0x62,0xf2,0xf7,0x38,0x74,0x20]
          vcvt2bf162bf8	ymm4, ymm1, word ptr [eax]{1to16}

// CHECK: vcvt2bf162bf8	ymm5 {k1}, ymm0, word ptr [ecx + 1024]{1to16}
// CHECK: encoding: [0x62,0xf2,0xff,0x39,0x74,0xa9,0x00,0x04,0x00,0x00]
          vcvt2bf162bf8	ymm5 {k1}, ymm0, word ptr [ecx + 1024]{1to16}

// CHECK: vcvt2bf162bf8	ymm6 {k1} {z}, ymm2, word ptr [edx - 256]{1to16}
// CHECK: encoding: [0x62,0xf2,0xef,0xb9,0x74,0x72,0x80]
          vcvt2bf162bf8	ymm6 {k1} {z}, ymm2, word ptr [edx - 256]{1to16}

// CHECK: vcvt2bf162bf8	zmm1, zmm7, zmm3
// CHECK: encoding: [0x62,0xf2,0xc7,0x48,0x74,0xcb]
          vcvt2bf162bf8	zmm1, zmm7, zmm3

// CHECK: vcvt2bf162bf8	zmm5 {k1}, zmm0, zmm4
// CHECK: encoding: [0x62,0xf2,0xff,0x49,0x74,0xec]
          vcvt2bf162bf8	zmm5 {k1}, zmm0, zmm4

// CHECK: vcvt2bf162bf8	zmm3 {k1} {z}, zmm6, zmm2
// CHECK: encoding: [0x62,0xf2,0xcf,0xc9,0x74,0xda]
          vcvt2bf162bf8	zmm3 {k1} {z}, zmm6, zmm2

// CHECK: vcvt2bf162bf8	zmm1, zmm7, zmmword ptr [esp + 8*esi + 268435456]
// CHECK: encoding: [0x62,0xf2,0xc7,0x48,0x74,0x8c,0xf4,0x00,0x00,0x00,0x10]
          vcvt2bf162bf8	zmm1, zmm7, zmmword ptr [esp + 8*esi + 268435456]

// CHECK: vcvt2bf162bf8	zmm0 {k1}, zmm4, zmmword ptr [edi + 4*eax + 291]
// CHECK: encoding: [0x62,0xf2,0xdf,0x49,0x74,0x84,0x87,0x23,0x01,0x00,0x00]
          vcvt2bf162bf8	zmm0 {k1}, zmm4, zmmword ptr [edi + 4*eax + 291]

// CHECK: vcvt2bf162bf8	zmm2 {k1} {z}, zmm5, zmmword ptr [2*ebp - 512]
// CHECK: encoding: [0x62,0xf2,0xd7,0xc9,0x74,0x14,0x6d,0x00,0xfe,0xff,0xff]
          vcvt2bf162bf8	zmm2 {k1} {z}, zmm5, zmmword ptr [2*ebp - 512]

// CHECK: vcvt2bf162bf8	zmm3, zmm6, word ptr [eax]{1to32}
// CHECK: encoding: [0x62,0xf2,0xcf,0x58,0x74,0x18]
          vcvt2bf162bf8	zmm3, zmm6, word ptr [eax]{1to32}

// CHECK: vcvt2bf162bf8	zmm1 {k1}, zmm7, word ptr [ecx + 1024]{1to32}
// CHECK: encoding: [0x62,0xf2,0xc7,0x59,0x74,0x89,0x00,0x04,0x00,0x00]
          vcvt2bf162bf8	zmm1 {k1}, zmm7, word ptr [ecx + 1024]{1to32}

// CHECK: vcvt2bf162bf8	zmm0 {k1} {z}, zmm4, word ptr [edx - 256]{1to32}
// CHECK: encoding: [0x62,0xf2,0xdf,0xd9,0x74,0x42,0x80]
          vcvt2bf162bf8	zmm0 {k1} {z}, zmm4, word ptr [edx - 256]{1to32}

// CHECK: vcvt2bf162bf8s	xmm3, xmm6, xmm2
// CHECK: encoding: [0x62,0xf5,0xcf,0x08,0x74,0xda]
          vcvt2bf162bf8s	xmm3, xmm6, xmm2

// CHECK: vcvt2bf162bf8s	xmm4 {k1}, xmm1, xmm7
// CHECK: encoding: [0x62,0xf5,0xf7,0x09,0x74,0xe7]
          vcvt2bf162bf8s	xmm4 {k1}, xmm1, xmm7

// CHECK: vcvt2bf162bf8s	xmm2 {k1} {z}, xmm5, xmm0
// CHECK: encoding: [0x62,0xf5,0xd7,0x89,0x74,0xd0]
          vcvt2bf162bf8s	xmm2 {k1} {z}, xmm5, xmm0

// CHECK: vcvt2bf162bf8s	xmm3, xmm6, xmmword ptr [esp + 8*esi + 268435456]
// CHECK: encoding: [0x62,0xf5,0xcf,0x08,0x74,0x9c,0xf4,0x00,0x00,0x00,0x10]
          vcvt2bf162bf8s	xmm3, xmm6, xmmword ptr [esp + 8*esi + 268435456]

// CHECK: vcvt2bf162bf8s	xmm1 {k1}, xmm7, xmmword ptr [edi + 4*eax + 291]
// CHECK: encoding: [0x62,0xf5,0xc7,0x09,0x74,0x8c,0x87,0x23,0x01,0x00,0x00]
          vcvt2bf162bf8s	xmm1 {k1}, xmm7, xmmword ptr [edi + 4*eax + 291]

// CHECK: vcvt2bf162bf8s	xmm0 {k1} {z}, xmm4, xmmword ptr [2*ebp - 512]
// CHECK: encoding: [0x62,0xf5,0xdf,0x89,0x74,0x04,0x6d,0x00,0xfe,0xff,0xff]
          vcvt2bf162bf8s	xmm0 {k1} {z}, xmm4, xmmword ptr [2*ebp - 512]

// CHECK: vcvt2bf162bf8s	xmm2, xmm5, word ptr [eax]{1to8}
// CHECK: encoding: [0x62,0xf5,0xd7,0x18,0x74,0x10]
          vcvt2bf162bf8s	xmm2, xmm5, word ptr [eax]{1to8}

// CHECK: vcvt2bf162bf8s	xmm3 {k1}, xmm6, word ptr [ecx + 1024]{1to8}
// CHECK: encoding: [0x62,0xf5,0xcf,0x19,0x74,0x99,0x00,0x04,0x00,0x00]
          vcvt2bf162bf8s	xmm3 {k1}, xmm6, word ptr [ecx + 1024]{1to8}

// CHECK: vcvt2bf162bf8s	xmm1 {k1} {z}, xmm7, word ptr [edx - 256]{1to8}
// CHECK: encoding: [0x62,0xf5,0xc7,0x99,0x74,0x4a,0x80]
          vcvt2bf162bf8s	xmm1 {k1} {z}, xmm7, word ptr [edx - 256]{1to8}

// CHECK: vcvt2bf162bf8s	ymm5, ymm0, ymm4
// CHECK: encoding: [0x62,0xf5,0xff,0x28,0x74,0xec]
          vcvt2bf162bf8s	ymm5, ymm0, ymm4

// CHECK: vcvt2bf162bf8s	ymm3 {k1}, ymm6, ymm2
// CHECK: encoding: [0x62,0xf5,0xcf,0x29,0x74,0xda]
          vcvt2bf162bf8s	ymm3 {k1}, ymm6, ymm2

// CHECK: vcvt2bf162bf8s	ymm4 {k1} {z}, ymm1, ymm7
// CHECK: encoding: [0x62,0xf5,0xf7,0xa9,0x74,0xe7]
          vcvt2bf162bf8s	ymm4 {k1} {z}, ymm1, ymm7

// CHECK: vcvt2bf162bf8s	ymm5, ymm0, ymmword ptr [esp + 8*esi + 268435456]
// CHECK: encoding: [0x62,0xf5,0xff,0x28,0x74,0xac,0xf4,0x00,0x00,0x00,0x10]
          vcvt2bf162bf8s	ymm5, ymm0, ymmword ptr [esp + 8*esi + 268435456]

// CHECK: vcvt2bf162bf8s	ymm6 {k1}, ymm2, ymmword ptr [edi + 4*eax + 291]
// CHECK: encoding: [0x62,0xf5,0xef,0x29,0x74,0xb4,0x87,0x23,0x01,0x00,0x00]
          vcvt2bf162bf8s	ymm6 {k1}, ymm2, ymmword ptr [edi + 4*eax + 291]

// CHECK: vcvt2bf162bf8s	ymm7 {k1} {z}, ymm3, ymmword ptr [2*ebp - 512]
// CHECK: encoding: [0x62,0xf5,0xe7,0xa9,0x74,0x3c,0x6d,0x00,0xfe,0xff,0xff]
          vcvt2bf162bf8s	ymm7 {k1} {z}, ymm3, ymmword ptr [2*ebp - 512]

// CHECK: vcvt2bf162bf8s	ymm4, ymm1, word ptr [eax]{1to16}
// CHECK: encoding: [0x62,0xf5,0xf7,0x38,0x74,0x20]
          vcvt2bf162bf8s	ymm4, ymm1, word ptr [eax]{1to16}

// CHECK: vcvt2bf162bf8s	ymm5 {k1}, ymm0, word ptr [ecx + 1024]{1to16}
// CHECK: encoding: [0x62,0xf5,0xff,0x39,0x74,0xa9,0x00,0x04,0x00,0x00]
          vcvt2bf162bf8s	ymm5 {k1}, ymm0, word ptr [ecx + 1024]{1to16}

// CHECK: vcvt2bf162bf8s	ymm6 {k1} {z}, ymm2, word ptr [edx - 256]{1to16}
// CHECK: encoding: [0x62,0xf5,0xef,0xb9,0x74,0x72,0x80]
          vcvt2bf162bf8s	ymm6 {k1} {z}, ymm2, word ptr [edx - 256]{1to16}

// CHECK: vcvt2bf162bf8s	zmm1, zmm7, zmm3
// CHECK: encoding: [0x62,0xf5,0xc7,0x48,0x74,0xcb]
          vcvt2bf162bf8s	zmm1, zmm7, zmm3

// CHECK: vcvt2bf162bf8s	zmm5 {k1}, zmm0, zmm4
// CHECK: encoding: [0x62,0xf5,0xff,0x49,0x74,0xec]
          vcvt2bf162bf8s	zmm5 {k1}, zmm0, zmm4

// CHECK: vcvt2bf162bf8s	zmm3 {k1} {z}, zmm6, zmm2
// CHECK: encoding: [0x62,0xf5,0xcf,0xc9,0x74,0xda]
          vcvt2bf162bf8s	zmm3 {k1} {z}, zmm6, zmm2

// CHECK: vcvt2bf162bf8s	zmm1, zmm7, zmmword ptr [esp + 8*esi + 268435456]
// CHECK: encoding: [0x62,0xf5,0xc7,0x48,0x74,0x8c,0xf4,0x00,0x00,0x00,0x10]
          vcvt2bf162bf8s	zmm1, zmm7, zmmword ptr [esp + 8*esi + 268435456]

// CHECK: vcvt2bf162bf8s	zmm0 {k1}, zmm4, zmmword ptr [edi + 4*eax + 291]
// CHECK: encoding: [0x62,0xf5,0xdf,0x49,0x74,0x84,0x87,0x23,0x01,0x00,0x00]
          vcvt2bf162bf8s	zmm0 {k1}, zmm4, zmmword ptr [edi + 4*eax + 291]

// CHECK: vcvt2bf162bf8s	zmm2 {k1} {z}, zmm5, zmmword ptr [2*ebp - 512]
// CHECK: encoding: [0x62,0xf5,0xd7,0xc9,0x74,0x14,0x6d,0x00,0xfe,0xff,0xff]
          vcvt2bf162bf8s	zmm2 {k1} {z}, zmm5, zmmword ptr [2*ebp - 512]

// CHECK: vcvt2bf162bf8s	zmm3, zmm6, word ptr [eax]{1to32}
// CHECK: encoding: [0x62,0xf5,0xcf,0x58,0x74,0x18]
          vcvt2bf162bf8s	zmm3, zmm6, word ptr [eax]{1to32}

// CHECK: vcvt2bf162bf8s	zmm1 {k1}, zmm7, word ptr [ecx + 1024]{1to32}
// CHECK: encoding: [0x62,0xf5,0xc7,0x59,0x74,0x89,0x00,0x04,0x00,0x00]
          vcvt2bf162bf8s	zmm1 {k1}, zmm7, word ptr [ecx + 1024]{1to32}

// CHECK: vcvt2bf162bf8s	zmm0 {k1} {z}, zmm4, word ptr [edx - 256]{1to32}
// CHECK: encoding: [0x62,0xf5,0xdf,0xd9,0x74,0x42,0x80]
          vcvt2bf162bf8s	zmm0 {k1} {z}, zmm4, word ptr [edx - 256]{1to32}

// CHECK: vcvt2bf162hf8	xmm3, xmm6, xmm2
// CHECK: encoding: [0x62,0xf5,0xcf,0x08,0x18,0xda]
          vcvt2bf162hf8	xmm3, xmm6, xmm2

// CHECK: vcvt2bf162hf8	xmm4 {k1}, xmm1, xmm7
// CHECK: encoding: [0x62,0xf5,0xf7,0x09,0x18,0xe7]
          vcvt2bf162hf8	xmm4 {k1}, xmm1, xmm7

// CHECK: vcvt2bf162hf8	xmm2 {k1} {z}, xmm5, xmm0
// CHECK: encoding: [0x62,0xf5,0xd7,0x89,0x18,0xd0]
          vcvt2bf162hf8	xmm2 {k1} {z}, xmm5, xmm0

// CHECK: vcvt2bf162hf8	xmm3, xmm6, xmmword ptr [esp + 8*esi + 268435456]
// CHECK: encoding: [0x62,0xf5,0xcf,0x08,0x18,0x9c,0xf4,0x00,0x00,0x00,0x10]
          vcvt2bf162hf8	xmm3, xmm6, xmmword ptr [esp + 8*esi + 268435456]

// CHECK: vcvt2bf162hf8	xmm1 {k1}, xmm7, xmmword ptr [edi + 4*eax + 291]
// CHECK: encoding: [0x62,0xf5,0xc7,0x09,0x18,0x8c,0x87,0x23,0x01,0x00,0x00]
          vcvt2bf162hf8	xmm1 {k1}, xmm7, xmmword ptr [edi + 4*eax + 291]

// CHECK: vcvt2bf162hf8	xmm0 {k1} {z}, xmm4, xmmword ptr [2*ebp - 512]
// CHECK: encoding: [0x62,0xf5,0xdf,0x89,0x18,0x04,0x6d,0x00,0xfe,0xff,0xff]
          vcvt2bf162hf8	xmm0 {k1} {z}, xmm4, xmmword ptr [2*ebp - 512]

// CHECK: vcvt2bf162hf8	xmm2, xmm5, word ptr [eax]{1to8}
// CHECK: encoding: [0x62,0xf5,0xd7,0x18,0x18,0x10]
          vcvt2bf162hf8	xmm2, xmm5, word ptr [eax]{1to8}

// CHECK: vcvt2bf162hf8	xmm3 {k1}, xmm6, word ptr [ecx + 1024]{1to8}
// CHECK: encoding: [0x62,0xf5,0xcf,0x19,0x18,0x99,0x00,0x04,0x00,0x00]
          vcvt2bf162hf8	xmm3 {k1}, xmm6, word ptr [ecx + 1024]{1to8}

// CHECK: vcvt2bf162hf8	xmm1 {k1} {z}, xmm7, word ptr [edx - 256]{1to8}
// CHECK: encoding: [0x62,0xf5,0xc7,0x99,0x18,0x4a,0x80]
          vcvt2bf162hf8	xmm1 {k1} {z}, xmm7, word ptr [edx - 256]{1to8}

// CHECK: vcvt2bf162hf8	ymm5, ymm0, ymm4
// CHECK: encoding: [0x62,0xf5,0xff,0x28,0x18,0xec]
          vcvt2bf162hf8	ymm5, ymm0, ymm4

// CHECK: vcvt2bf162hf8	ymm3 {k1}, ymm6, ymm2
// CHECK: encoding: [0x62,0xf5,0xcf,0x29,0x18,0xda]
          vcvt2bf162hf8	ymm3 {k1}, ymm6, ymm2

// CHECK: vcvt2bf162hf8	ymm4 {k1} {z}, ymm1, ymm7
// CHECK: encoding: [0x62,0xf5,0xf7,0xa9,0x18,0xe7]
          vcvt2bf162hf8	ymm4 {k1} {z}, ymm1, ymm7

// CHECK: vcvt2bf162hf8	ymm5, ymm0, ymmword ptr [esp + 8*esi + 268435456]
// CHECK: encoding: [0x62,0xf5,0xff,0x28,0x18,0xac,0xf4,0x00,0x00,0x00,0x10]
          vcvt2bf162hf8	ymm5, ymm0, ymmword ptr [esp + 8*esi + 268435456]

// CHECK: vcvt2bf162hf8	ymm6 {k1}, ymm2, ymmword ptr [edi + 4*eax + 291]
// CHECK: encoding: [0x62,0xf5,0xef,0x29,0x18,0xb4,0x87,0x23,0x01,0x00,0x00]
          vcvt2bf162hf8	ymm6 {k1}, ymm2, ymmword ptr [edi + 4*eax + 291]

// CHECK: vcvt2bf162hf8	ymm7 {k1} {z}, ymm3, ymmword ptr [2*ebp - 512]
// CHECK: encoding: [0x62,0xf5,0xe7,0xa9,0x18,0x3c,0x6d,0x00,0xfe,0xff,0xff]
          vcvt2bf162hf8	ymm7 {k1} {z}, ymm3, ymmword ptr [2*ebp - 512]

// CHECK: vcvt2bf162hf8	ymm4, ymm1, word ptr [eax]{1to16}
// CHECK: encoding: [0x62,0xf5,0xf7,0x38,0x18,0x20]
          vcvt2bf162hf8	ymm4, ymm1, word ptr [eax]{1to16}

// CHECK: vcvt2bf162hf8	ymm5 {k1}, ymm0, word ptr [ecx + 1024]{1to16}
// CHECK: encoding: [0x62,0xf5,0xff,0x39,0x18,0xa9,0x00,0x04,0x00,0x00]
          vcvt2bf162hf8	ymm5 {k1}, ymm0, word ptr [ecx + 1024]{1to16}

// CHECK: vcvt2bf162hf8	ymm6 {k1} {z}, ymm2, word ptr [edx - 256]{1to16}
// CHECK: encoding: [0x62,0xf5,0xef,0xb9,0x18,0x72,0x80]
          vcvt2bf162hf8	ymm6 {k1} {z}, ymm2, word ptr [edx - 256]{1to16}

// CHECK: vcvt2bf162hf8	zmm1, zmm7, zmm3
// CHECK: encoding: [0x62,0xf5,0xc7,0x48,0x18,0xcb]
          vcvt2bf162hf8	zmm1, zmm7, zmm3

// CHECK: vcvt2bf162hf8	zmm5 {k1}, zmm0, zmm4
// CHECK: encoding: [0x62,0xf5,0xff,0x49,0x18,0xec]
          vcvt2bf162hf8	zmm5 {k1}, zmm0, zmm4

// CHECK: vcvt2bf162hf8	zmm3 {k1} {z}, zmm6, zmm2
// CHECK: encoding: [0x62,0xf5,0xcf,0xc9,0x18,0xda]
          vcvt2bf162hf8	zmm3 {k1} {z}, zmm6, zmm2

// CHECK: vcvt2bf162hf8	zmm1, zmm7, zmmword ptr [esp + 8*esi + 268435456]
// CHECK: encoding: [0x62,0xf5,0xc7,0x48,0x18,0x8c,0xf4,0x00,0x00,0x00,0x10]
          vcvt2bf162hf8	zmm1, zmm7, zmmword ptr [esp + 8*esi + 268435456]

// CHECK: vcvt2bf162hf8	zmm0 {k1}, zmm4, zmmword ptr [edi + 4*eax + 291]
// CHECK: encoding: [0x62,0xf5,0xdf,0x49,0x18,0x84,0x87,0x23,0x01,0x00,0x00]
          vcvt2bf162hf8	zmm0 {k1}, zmm4, zmmword ptr [edi + 4*eax + 291]

// CHECK: vcvt2bf162hf8	zmm2 {k1} {z}, zmm5, zmmword ptr [2*ebp - 512]
// CHECK: encoding: [0x62,0xf5,0xd7,0xc9,0x18,0x14,0x6d,0x00,0xfe,0xff,0xff]
          vcvt2bf162hf8	zmm2 {k1} {z}, zmm5, zmmword ptr [2*ebp - 512]

// CHECK: vcvt2bf162hf8	zmm3, zmm6, word ptr [eax]{1to32}
// CHECK: encoding: [0x62,0xf5,0xcf,0x58,0x18,0x18]
          vcvt2bf162hf8	zmm3, zmm6, word ptr [eax]{1to32}

// CHECK: vcvt2bf162hf8	zmm1 {k1}, zmm7, word ptr [ecx + 1024]{1to32}
// CHECK: encoding: [0x62,0xf5,0xc7,0x59,0x18,0x89,0x00,0x04,0x00,0x00]
          vcvt2bf162hf8	zmm1 {k1}, zmm7, word ptr [ecx + 1024]{1to32}

// CHECK: vcvt2bf162hf8	zmm0 {k1} {z}, zmm4, word ptr [edx - 256]{1to32}
// CHECK: encoding: [0x62,0xf5,0xdf,0xd9,0x18,0x42,0x80]
          vcvt2bf162hf8	zmm0 {k1} {z}, zmm4, word ptr [edx - 256]{1to32}

// CHECK: vcvt2bf162hf8s	xmm3, xmm6, xmm2
// CHECK: encoding: [0x62,0xf5,0xcf,0x08,0x1b,0xda]
          vcvt2bf162hf8s	xmm3, xmm6, xmm2

// CHECK: vcvt2bf162hf8s	xmm4 {k1}, xmm1, xmm7
// CHECK: encoding: [0x62,0xf5,0xf7,0x09,0x1b,0xe7]
          vcvt2bf162hf8s	xmm4 {k1}, xmm1, xmm7

// CHECK: vcvt2bf162hf8s	xmm2 {k1} {z}, xmm5, xmm0
// CHECK: encoding: [0x62,0xf5,0xd7,0x89,0x1b,0xd0]
          vcvt2bf162hf8s	xmm2 {k1} {z}, xmm5, xmm0

// CHECK: vcvt2bf162hf8s	xmm3, xmm6, xmmword ptr [esp + 8*esi + 268435456]
// CHECK: encoding: [0x62,0xf5,0xcf,0x08,0x1b,0x9c,0xf4,0x00,0x00,0x00,0x10]
          vcvt2bf162hf8s	xmm3, xmm6, xmmword ptr [esp + 8*esi + 268435456]

// CHECK: vcvt2bf162hf8s	xmm1 {k1}, xmm7, xmmword ptr [edi + 4*eax + 291]
// CHECK: encoding: [0x62,0xf5,0xc7,0x09,0x1b,0x8c,0x87,0x23,0x01,0x00,0x00]
          vcvt2bf162hf8s	xmm1 {k1}, xmm7, xmmword ptr [edi + 4*eax + 291]

// CHECK: vcvt2bf162hf8s	xmm0 {k1} {z}, xmm4, xmmword ptr [2*ebp - 512]
// CHECK: encoding: [0x62,0xf5,0xdf,0x89,0x1b,0x04,0x6d,0x00,0xfe,0xff,0xff]
          vcvt2bf162hf8s	xmm0 {k1} {z}, xmm4, xmmword ptr [2*ebp - 512]

// CHECK: vcvt2bf162hf8s	xmm2, xmm5, word ptr [eax]{1to8}
// CHECK: encoding: [0x62,0xf5,0xd7,0x18,0x1b,0x10]
          vcvt2bf162hf8s	xmm2, xmm5, word ptr [eax]{1to8}

// CHECK: vcvt2bf162hf8s	xmm3 {k1}, xmm6, word ptr [ecx + 1024]{1to8}
// CHECK: encoding: [0x62,0xf5,0xcf,0x19,0x1b,0x99,0x00,0x04,0x00,0x00]
          vcvt2bf162hf8s	xmm3 {k1}, xmm6, word ptr [ecx + 1024]{1to8}

// CHECK: vcvt2bf162hf8s	xmm1 {k1} {z}, xmm7, word ptr [edx - 256]{1to8}
// CHECK: encoding: [0x62,0xf5,0xc7,0x99,0x1b,0x4a,0x80]
          vcvt2bf162hf8s	xmm1 {k1} {z}, xmm7, word ptr [edx - 256]{1to8}

// CHECK: vcvt2bf162hf8s	ymm5, ymm0, ymm4
// CHECK: encoding: [0x62,0xf5,0xff,0x28,0x1b,0xec]
          vcvt2bf162hf8s	ymm5, ymm0, ymm4

// CHECK: vcvt2bf162hf8s	ymm3 {k1}, ymm6, ymm2
// CHECK: encoding: [0x62,0xf5,0xcf,0x29,0x1b,0xda]
          vcvt2bf162hf8s	ymm3 {k1}, ymm6, ymm2

// CHECK: vcvt2bf162hf8s	ymm4 {k1} {z}, ymm1, ymm7
// CHECK: encoding: [0x62,0xf5,0xf7,0xa9,0x1b,0xe7]
          vcvt2bf162hf8s	ymm4 {k1} {z}, ymm1, ymm7

// CHECK: vcvt2bf162hf8s	ymm5, ymm0, ymmword ptr [esp + 8*esi + 268435456]
// CHECK: encoding: [0x62,0xf5,0xff,0x28,0x1b,0xac,0xf4,0x00,0x00,0x00,0x10]
          vcvt2bf162hf8s	ymm5, ymm0, ymmword ptr [esp + 8*esi + 268435456]

// CHECK: vcvt2bf162hf8s	ymm6 {k1}, ymm2, ymmword ptr [edi + 4*eax + 291]
// CHECK: encoding: [0x62,0xf5,0xef,0x29,0x1b,0xb4,0x87,0x23,0x01,0x00,0x00]
          vcvt2bf162hf8s	ymm6 {k1}, ymm2, ymmword ptr [edi + 4*eax + 291]

// CHECK: vcvt2bf162hf8s	ymm7 {k1} {z}, ymm3, ymmword ptr [2*ebp - 512]
// CHECK: encoding: [0x62,0xf5,0xe7,0xa9,0x1b,0x3c,0x6d,0x00,0xfe,0xff,0xff]
          vcvt2bf162hf8s	ymm7 {k1} {z}, ymm3, ymmword ptr [2*ebp - 512]

// CHECK: vcvt2bf162hf8s	ymm4, ymm1, word ptr [eax]{1to16}
// CHECK: encoding: [0x62,0xf5,0xf7,0x38,0x1b,0x20]
          vcvt2bf162hf8s	ymm4, ymm1, word ptr [eax]{1to16}

// CHECK: vcvt2bf162hf8s	ymm5 {k1}, ymm0, word ptr [ecx + 1024]{1to16}
// CHECK: encoding: [0x62,0xf5,0xff,0x39,0x1b,0xa9,0x00,0x04,0x00,0x00]
          vcvt2bf162hf8s	ymm5 {k1}, ymm0, word ptr [ecx + 1024]{1to16}

// CHECK: vcvt2bf162hf8s	ymm6 {k1} {z}, ymm2, word ptr [edx - 256]{1to16}
// CHECK: encoding: [0x62,0xf5,0xef,0xb9,0x1b,0x72,0x80]
          vcvt2bf162hf8s	ymm6 {k1} {z}, ymm2, word ptr [edx - 256]{1to16}

// CHECK: vcvt2bf162hf8s	zmm1, zmm7, zmm3
// CHECK: encoding: [0x62,0xf5,0xc7,0x48,0x1b,0xcb]
          vcvt2bf162hf8s	zmm1, zmm7, zmm3

// CHECK: vcvt2bf162hf8s	zmm5 {k1}, zmm0, zmm4
// CHECK: encoding: [0x62,0xf5,0xff,0x49,0x1b,0xec]
          vcvt2bf162hf8s	zmm5 {k1}, zmm0, zmm4

// CHECK: vcvt2bf162hf8s	zmm3 {k1} {z}, zmm6, zmm2
// CHECK: encoding: [0x62,0xf5,0xcf,0xc9,0x1b,0xda]
          vcvt2bf162hf8s	zmm3 {k1} {z}, zmm6, zmm2

// CHECK: vcvt2bf162hf8s	zmm1, zmm7, zmmword ptr [esp + 8*esi + 268435456]
// CHECK: encoding: [0x62,0xf5,0xc7,0x48,0x1b,0x8c,0xf4,0x00,0x00,0x00,0x10]
          vcvt2bf162hf8s	zmm1, zmm7, zmmword ptr [esp + 8*esi + 268435456]

// CHECK: vcvt2bf162hf8s	zmm0 {k1}, zmm4, zmmword ptr [edi + 4*eax + 291]
// CHECK: encoding: [0x62,0xf5,0xdf,0x49,0x1b,0x84,0x87,0x23,0x01,0x00,0x00]
          vcvt2bf162hf8s	zmm0 {k1}, zmm4, zmmword ptr [edi + 4*eax + 291]

// CHECK: vcvt2bf162hf8s	zmm2 {k1} {z}, zmm5, zmmword ptr [2*ebp - 512]
// CHECK: encoding: [0x62,0xf5,0xd7,0xc9,0x1b,0x14,0x6d,0x00,0xfe,0xff,0xff]
          vcvt2bf162hf8s	zmm2 {k1} {z}, zmm5, zmmword ptr [2*ebp - 512]

// CHECK: vcvt2bf162hf8s	zmm3, zmm6, word ptr [eax]{1to32}
// CHECK: encoding: [0x62,0xf5,0xcf,0x58,0x1b,0x18]
          vcvt2bf162hf8s	zmm3, zmm6, word ptr [eax]{1to32}

// CHECK: vcvt2bf162hf8s	zmm1 {k1}, zmm7, word ptr [ecx + 1024]{1to32}
// CHECK: encoding: [0x62,0xf5,0xc7,0x59,0x1b,0x89,0x00,0x04,0x00,0x00]
          vcvt2bf162hf8s	zmm1 {k1}, zmm7, word ptr [ecx + 1024]{1to32}

// CHECK: vcvt2bf162hf8s	zmm0 {k1} {z}, zmm4, word ptr [edx - 256]{1to32}
// CHECK: encoding: [0x62,0xf5,0xdf,0xd9,0x1b,0x42,0x80]
          vcvt2bf162hf8s	zmm0 {k1} {z}, zmm4, word ptr [edx - 256]{1to32}

// CHECK: vcvt2bf162uf8	xmm3, xmm6, xmm2
// CHECK: encoding: [0x62,0xf5,0xcf,0x08,0x16,0xda]
          vcvt2bf162uf8	xmm3, xmm6, xmm2

// CHECK: vcvt2bf162uf8	xmm4 {k1}, xmm1, xmm7
// CHECK: encoding: [0x62,0xf5,0xf7,0x09,0x16,0xe7]
          vcvt2bf162uf8	xmm4 {k1}, xmm1, xmm7

// CHECK: vcvt2bf162uf8	xmm2 {k1} {z}, xmm5, xmm0
// CHECK: encoding: [0x62,0xf5,0xd7,0x89,0x16,0xd0]
          vcvt2bf162uf8	xmm2 {k1} {z}, xmm5, xmm0

// CHECK: vcvt2bf162uf8	xmm3, xmm6, xmmword ptr [esp + 8*esi + 268435456]
// CHECK: encoding: [0x62,0xf5,0xcf,0x08,0x16,0x9c,0xf4,0x00,0x00,0x00,0x10]
          vcvt2bf162uf8	xmm3, xmm6, xmmword ptr [esp + 8*esi + 268435456]

// CHECK: vcvt2bf162uf8	xmm1 {k1}, xmm7, xmmword ptr [edi + 4*eax + 291]
// CHECK: encoding: [0x62,0xf5,0xc7,0x09,0x16,0x8c,0x87,0x23,0x01,0x00,0x00]
          vcvt2bf162uf8	xmm1 {k1}, xmm7, xmmword ptr [edi + 4*eax + 291]

// CHECK: vcvt2bf162uf8	xmm0 {k1} {z}, xmm4, xmmword ptr [2*ebp - 512]
// CHECK: encoding: [0x62,0xf5,0xdf,0x89,0x16,0x04,0x6d,0x00,0xfe,0xff,0xff]
          vcvt2bf162uf8	xmm0 {k1} {z}, xmm4, xmmword ptr [2*ebp - 512]

// CHECK: vcvt2bf162uf8	xmm2, xmm5, word ptr [eax]{1to8}
// CHECK: encoding: [0x62,0xf5,0xd7,0x18,0x16,0x10]
          vcvt2bf162uf8	xmm2, xmm5, word ptr [eax]{1to8}

// CHECK: vcvt2bf162uf8	xmm3 {k1}, xmm6, word ptr [ecx + 1024]{1to8}
// CHECK: encoding: [0x62,0xf5,0xcf,0x19,0x16,0x99,0x00,0x04,0x00,0x00]
          vcvt2bf162uf8	xmm3 {k1}, xmm6, word ptr [ecx + 1024]{1to8}

// CHECK: vcvt2bf162uf8	xmm1 {k1} {z}, xmm7, word ptr [edx - 256]{1to8}
// CHECK: encoding: [0x62,0xf5,0xc7,0x99,0x16,0x4a,0x80]
          vcvt2bf162uf8	xmm1 {k1} {z}, xmm7, word ptr [edx - 256]{1to8}

// CHECK: vcvt2bf162uf8	ymm5, ymm0, ymm4
// CHECK: encoding: [0x62,0xf5,0xff,0x28,0x16,0xec]
          vcvt2bf162uf8	ymm5, ymm0, ymm4

// CHECK: vcvt2bf162uf8	ymm3 {k1}, ymm6, ymm2
// CHECK: encoding: [0x62,0xf5,0xcf,0x29,0x16,0xda]
          vcvt2bf162uf8	ymm3 {k1}, ymm6, ymm2

// CHECK: vcvt2bf162uf8	ymm4 {k1} {z}, ymm1, ymm7
// CHECK: encoding: [0x62,0xf5,0xf7,0xa9,0x16,0xe7]
          vcvt2bf162uf8	ymm4 {k1} {z}, ymm1, ymm7

// CHECK: vcvt2bf162uf8	ymm5, ymm0, ymmword ptr [esp + 8*esi + 268435456]
// CHECK: encoding: [0x62,0xf5,0xff,0x28,0x16,0xac,0xf4,0x00,0x00,0x00,0x10]
          vcvt2bf162uf8	ymm5, ymm0, ymmword ptr [esp + 8*esi + 268435456]

// CHECK: vcvt2bf162uf8	ymm6 {k1}, ymm2, ymmword ptr [edi + 4*eax + 291]
// CHECK: encoding: [0x62,0xf5,0xef,0x29,0x16,0xb4,0x87,0x23,0x01,0x00,0x00]
          vcvt2bf162uf8	ymm6 {k1}, ymm2, ymmword ptr [edi + 4*eax + 291]

// CHECK: vcvt2bf162uf8	ymm7 {k1} {z}, ymm3, ymmword ptr [2*ebp - 512]
// CHECK: encoding: [0x62,0xf5,0xe7,0xa9,0x16,0x3c,0x6d,0x00,0xfe,0xff,0xff]
          vcvt2bf162uf8	ymm7 {k1} {z}, ymm3, ymmword ptr [2*ebp - 512]

// CHECK: vcvt2bf162uf8	ymm4, ymm1, word ptr [eax]{1to16}
// CHECK: encoding: [0x62,0xf5,0xf7,0x38,0x16,0x20]
          vcvt2bf162uf8	ymm4, ymm1, word ptr [eax]{1to16}

// CHECK: vcvt2bf162uf8	ymm5 {k1}, ymm0, word ptr [ecx + 1024]{1to16}
// CHECK: encoding: [0x62,0xf5,0xff,0x39,0x16,0xa9,0x00,0x04,0x00,0x00]
          vcvt2bf162uf8	ymm5 {k1}, ymm0, word ptr [ecx + 1024]{1to16}

// CHECK: vcvt2bf162uf8	ymm6 {k1} {z}, ymm2, word ptr [edx - 256]{1to16}
// CHECK: encoding: [0x62,0xf5,0xef,0xb9,0x16,0x72,0x80]
          vcvt2bf162uf8	ymm6 {k1} {z}, ymm2, word ptr [edx - 256]{1to16}

// CHECK: vcvt2bf162uf8	zmm1, zmm7, zmm3
// CHECK: encoding: [0x62,0xf5,0xc7,0x48,0x16,0xcb]
          vcvt2bf162uf8	zmm1, zmm7, zmm3

// CHECK: vcvt2bf162uf8	zmm5 {k1}, zmm0, zmm4
// CHECK: encoding: [0x62,0xf5,0xff,0x49,0x16,0xec]
          vcvt2bf162uf8	zmm5 {k1}, zmm0, zmm4

// CHECK: vcvt2bf162uf8	zmm3 {k1} {z}, zmm6, zmm2
// CHECK: encoding: [0x62,0xf5,0xcf,0xc9,0x16,0xda]
          vcvt2bf162uf8	zmm3 {k1} {z}, zmm6, zmm2

// CHECK: vcvt2bf162uf8	zmm1, zmm7, zmmword ptr [esp + 8*esi + 268435456]
// CHECK: encoding: [0x62,0xf5,0xc7,0x48,0x16,0x8c,0xf4,0x00,0x00,0x00,0x10]
          vcvt2bf162uf8	zmm1, zmm7, zmmword ptr [esp + 8*esi + 268435456]

// CHECK: vcvt2bf162uf8	zmm0 {k1}, zmm4, zmmword ptr [edi + 4*eax + 291]
// CHECK: encoding: [0x62,0xf5,0xdf,0x49,0x16,0x84,0x87,0x23,0x01,0x00,0x00]
          vcvt2bf162uf8	zmm0 {k1}, zmm4, zmmword ptr [edi + 4*eax + 291]

// CHECK: vcvt2bf162uf8	zmm2 {k1} {z}, zmm5, zmmword ptr [2*ebp - 512]
// CHECK: encoding: [0x62,0xf5,0xd7,0xc9,0x16,0x14,0x6d,0x00,0xfe,0xff,0xff]
          vcvt2bf162uf8	zmm2 {k1} {z}, zmm5, zmmword ptr [2*ebp - 512]

// CHECK: vcvt2bf162uf8	zmm3, zmm6, word ptr [eax]{1to32}
// CHECK: encoding: [0x62,0xf5,0xcf,0x58,0x16,0x18]
          vcvt2bf162uf8	zmm3, zmm6, word ptr [eax]{1to32}

// CHECK: vcvt2bf162uf8	zmm1 {k1}, zmm7, word ptr [ecx + 1024]{1to32}
// CHECK: encoding: [0x62,0xf5,0xc7,0x59,0x16,0x89,0x00,0x04,0x00,0x00]
          vcvt2bf162uf8	zmm1 {k1}, zmm7, word ptr [ecx + 1024]{1to32}

// CHECK: vcvt2bf162uf8	zmm0 {k1} {z}, zmm4, word ptr [edx - 256]{1to32}
// CHECK: encoding: [0x62,0xf5,0xdf,0xd9,0x16,0x42,0x80]
          vcvt2bf162uf8	zmm0 {k1} {z}, zmm4, word ptr [edx - 256]{1to32}

// CHECK: vcvt2bf162uf8s	xmm3, xmm6, xmm2
// CHECK: encoding: [0x62,0xf5,0xcf,0x08,0x17,0xda]
          vcvt2bf162uf8s	xmm3, xmm6, xmm2

// CHECK: vcvt2bf162uf8s	xmm4 {k1}, xmm1, xmm7
// CHECK: encoding: [0x62,0xf5,0xf7,0x09,0x17,0xe7]
          vcvt2bf162uf8s	xmm4 {k1}, xmm1, xmm7

// CHECK: vcvt2bf162uf8s	xmm2 {k1} {z}, xmm5, xmm0
// CHECK: encoding: [0x62,0xf5,0xd7,0x89,0x17,0xd0]
          vcvt2bf162uf8s	xmm2 {k1} {z}, xmm5, xmm0

// CHECK: vcvt2bf162uf8s	xmm3, xmm6, xmmword ptr [esp + 8*esi + 268435456]
// CHECK: encoding: [0x62,0xf5,0xcf,0x08,0x17,0x9c,0xf4,0x00,0x00,0x00,0x10]
          vcvt2bf162uf8s	xmm3, xmm6, xmmword ptr [esp + 8*esi + 268435456]

// CHECK: vcvt2bf162uf8s	xmm1 {k1}, xmm7, xmmword ptr [edi + 4*eax + 291]
// CHECK: encoding: [0x62,0xf5,0xc7,0x09,0x17,0x8c,0x87,0x23,0x01,0x00,0x00]
          vcvt2bf162uf8s	xmm1 {k1}, xmm7, xmmword ptr [edi + 4*eax + 291]

// CHECK: vcvt2bf162uf8s	xmm0 {k1} {z}, xmm4, xmmword ptr [2*ebp - 512]
// CHECK: encoding: [0x62,0xf5,0xdf,0x89,0x17,0x04,0x6d,0x00,0xfe,0xff,0xff]
          vcvt2bf162uf8s	xmm0 {k1} {z}, xmm4, xmmword ptr [2*ebp - 512]

// CHECK: vcvt2bf162uf8s	xmm2, xmm5, word ptr [eax]{1to8}
// CHECK: encoding: [0x62,0xf5,0xd7,0x18,0x17,0x10]
          vcvt2bf162uf8s	xmm2, xmm5, word ptr [eax]{1to8}

// CHECK: vcvt2bf162uf8s	xmm3 {k1}, xmm6, word ptr [ecx + 1024]{1to8}
// CHECK: encoding: [0x62,0xf5,0xcf,0x19,0x17,0x99,0x00,0x04,0x00,0x00]
          vcvt2bf162uf8s	xmm3 {k1}, xmm6, word ptr [ecx + 1024]{1to8}

// CHECK: vcvt2bf162uf8s	xmm1 {k1} {z}, xmm7, word ptr [edx - 256]{1to8}
// CHECK: encoding: [0x62,0xf5,0xc7,0x99,0x17,0x4a,0x80]
          vcvt2bf162uf8s	xmm1 {k1} {z}, xmm7, word ptr [edx - 256]{1to8}

// CHECK: vcvt2bf162uf8s	ymm5, ymm0, ymm4
// CHECK: encoding: [0x62,0xf5,0xff,0x28,0x17,0xec]
          vcvt2bf162uf8s	ymm5, ymm0, ymm4

// CHECK: vcvt2bf162uf8s	ymm3 {k1}, ymm6, ymm2
// CHECK: encoding: [0x62,0xf5,0xcf,0x29,0x17,0xda]
          vcvt2bf162uf8s	ymm3 {k1}, ymm6, ymm2

// CHECK: vcvt2bf162uf8s	ymm4 {k1} {z}, ymm1, ymm7
// CHECK: encoding: [0x62,0xf5,0xf7,0xa9,0x17,0xe7]
          vcvt2bf162uf8s	ymm4 {k1} {z}, ymm1, ymm7

// CHECK: vcvt2bf162uf8s	ymm5, ymm0, ymmword ptr [esp + 8*esi + 268435456]
// CHECK: encoding: [0x62,0xf5,0xff,0x28,0x17,0xac,0xf4,0x00,0x00,0x00,0x10]
          vcvt2bf162uf8s	ymm5, ymm0, ymmword ptr [esp + 8*esi + 268435456]

// CHECK: vcvt2bf162uf8s	ymm6 {k1}, ymm2, ymmword ptr [edi + 4*eax + 291]
// CHECK: encoding: [0x62,0xf5,0xef,0x29,0x17,0xb4,0x87,0x23,0x01,0x00,0x00]
          vcvt2bf162uf8s	ymm6 {k1}, ymm2, ymmword ptr [edi + 4*eax + 291]

// CHECK: vcvt2bf162uf8s	ymm7 {k1} {z}, ymm3, ymmword ptr [2*ebp - 512]
// CHECK: encoding: [0x62,0xf5,0xe7,0xa9,0x17,0x3c,0x6d,0x00,0xfe,0xff,0xff]
          vcvt2bf162uf8s	ymm7 {k1} {z}, ymm3, ymmword ptr [2*ebp - 512]

// CHECK: vcvt2bf162uf8s	ymm4, ymm1, word ptr [eax]{1to16}
// CHECK: encoding: [0x62,0xf5,0xf7,0x38,0x17,0x20]
          vcvt2bf162uf8s	ymm4, ymm1, word ptr [eax]{1to16}

// CHECK: vcvt2bf162uf8s	ymm5 {k1}, ymm0, word ptr [ecx + 1024]{1to16}
// CHECK: encoding: [0x62,0xf5,0xff,0x39,0x17,0xa9,0x00,0x04,0x00,0x00]
          vcvt2bf162uf8s	ymm5 {k1}, ymm0, word ptr [ecx + 1024]{1to16}

// CHECK: vcvt2bf162uf8s	ymm6 {k1} {z}, ymm2, word ptr [edx - 256]{1to16}
// CHECK: encoding: [0x62,0xf5,0xef,0xb9,0x17,0x72,0x80]
          vcvt2bf162uf8s	ymm6 {k1} {z}, ymm2, word ptr [edx - 256]{1to16}

// CHECK: vcvt2bf162uf8s	zmm1, zmm7, zmm3
// CHECK: encoding: [0x62,0xf5,0xc7,0x48,0x17,0xcb]
          vcvt2bf162uf8s	zmm1, zmm7, zmm3

// CHECK: vcvt2bf162uf8s	zmm5 {k1}, zmm0, zmm4
// CHECK: encoding: [0x62,0xf5,0xff,0x49,0x17,0xec]
          vcvt2bf162uf8s	zmm5 {k1}, zmm0, zmm4

// CHECK: vcvt2bf162uf8s	zmm3 {k1} {z}, zmm6, zmm2
// CHECK: encoding: [0x62,0xf5,0xcf,0xc9,0x17,0xda]
          vcvt2bf162uf8s	zmm3 {k1} {z}, zmm6, zmm2

// CHECK: vcvt2bf162uf8s	zmm1, zmm7, zmmword ptr [esp + 8*esi + 268435456]
// CHECK: encoding: [0x62,0xf5,0xc7,0x48,0x17,0x8c,0xf4,0x00,0x00,0x00,0x10]
          vcvt2bf162uf8s	zmm1, zmm7, zmmword ptr [esp + 8*esi + 268435456]

// CHECK: vcvt2bf162uf8s	zmm0 {k1}, zmm4, zmmword ptr [edi + 4*eax + 291]
// CHECK: encoding: [0x62,0xf5,0xdf,0x49,0x17,0x84,0x87,0x23,0x01,0x00,0x00]
          vcvt2bf162uf8s	zmm0 {k1}, zmm4, zmmword ptr [edi + 4*eax + 291]

// CHECK: vcvt2bf162uf8s	zmm2 {k1} {z}, zmm5, zmmword ptr [2*ebp - 512]
// CHECK: encoding: [0x62,0xf5,0xd7,0xc9,0x17,0x14,0x6d,0x00,0xfe,0xff,0xff]
          vcvt2bf162uf8s	zmm2 {k1} {z}, zmm5, zmmword ptr [2*ebp - 512]

// CHECK: vcvt2bf162uf8s	zmm3, zmm6, word ptr [eax]{1to32}
// CHECK: encoding: [0x62,0xf5,0xcf,0x58,0x17,0x18]
          vcvt2bf162uf8s	zmm3, zmm6, word ptr [eax]{1to32}

// CHECK: vcvt2bf162uf8s	zmm1 {k1}, zmm7, word ptr [ecx + 1024]{1to32}
// CHECK: encoding: [0x62,0xf5,0xc7,0x59,0x17,0x89,0x00,0x04,0x00,0x00]
          vcvt2bf162uf8s	zmm1 {k1}, zmm7, word ptr [ecx + 1024]{1to32}

// CHECK: vcvt2bf162uf8s	zmm0 {k1} {z}, zmm4, word ptr [edx - 256]{1to32}
// CHECK: encoding: [0x62,0xf5,0xdf,0xd9,0x17,0x42,0x80]
          vcvt2bf162uf8s	zmm0 {k1} {z}, zmm4, word ptr [edx - 256]{1to32}

// CHECK: vcvtbf82bf16	xmm6, xmm2
// CHECK: encoding: [0x62,0xf5,0xff,0x08,0x1f,0xf2]
          vcvtbf82bf16	xmm6, xmm2

// CHECK: vcvtbf82bf16	xmm6 {k1}, xmm3
// CHECK: encoding: [0x62,0xf5,0xff,0x09,0x1f,0xf3]
          vcvtbf82bf16	xmm6 {k1}, xmm3

// CHECK: vcvtbf82bf16	xmm4 {k2} {z}, xmm1
// CHECK: encoding: [0x62,0xf5,0xff,0x8a,0x1f,0xe1]
          vcvtbf82bf16	xmm4 {k2} {z}, xmm1

// CHECK: vcvtbf82bf16	xmm6, qword ptr [esp + 8*esi + 268435456]
// CHECK: encoding: [0x62,0xf5,0xff,0x08,0x1f,0xb4,0xf4,0x00,0x00,0x00,0x10]
          vcvtbf82bf16	xmm6, qword ptr [esp + 8*esi + 268435456]

// CHECK: vcvtbf82bf16	xmm1 {k3}, qword ptr [edi + 4*eax + 291]
// CHECK: encoding: [0x62,0xf5,0xff,0x0b,0x1f,0x8c,0x87,0x23,0x01,0x00,0x00]
          vcvtbf82bf16	xmm1 {k3}, qword ptr [edi + 4*eax + 291]

// CHECK: vcvtbf82bf16	xmm4 {k4} {z}, qword ptr [2*ebp - 512]
// CHECK: encoding: [0x62,0xf5,0xff,0x8c,0x1f,0x24,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbf82bf16	xmm4 {k4} {z}, qword ptr [2*ebp - 512]

// CHECK: vcvtbf82bf16	ymm0, xmm3
// CHECK: encoding: [0x62,0xf5,0xff,0x28,0x1f,0xc3]
          vcvtbf82bf16	ymm0, xmm3

// CHECK: vcvtbf82bf16	ymm3 {k5}, xmm6
// CHECK: encoding: [0x62,0xf5,0xff,0x2d,0x1f,0xde]
          vcvtbf82bf16	ymm3 {k5}, xmm6

// CHECK: vcvtbf82bf16	ymm1 {k6} {z}, xmm6
// CHECK: encoding: [0x62,0xf5,0xff,0xae,0x1f,0xce]
          vcvtbf82bf16	ymm1 {k6} {z}, xmm6

// CHECK: vcvtbf82bf16	ymm4, xmmword ptr [eax]
// CHECK: encoding: [0x62,0xf5,0xff,0x28,0x1f,0x20]
          vcvtbf82bf16	ymm4, xmmword ptr [eax]

// CHECK: vcvtbf82bf16	ymm6 {k7}, xmmword ptr [ecx + 1024]
// CHECK: encoding: [0x62,0xf5,0xff,0x2f,0x1f,0x71,0x40]
          vcvtbf82bf16	ymm6 {k7}, xmmword ptr [ecx + 1024]

// CHECK: vcvtbf82bf16	ymm1 {k1} {z}, xmmword ptr [edx - 256]
// CHECK: encoding: [0x62,0xf5,0xff,0xa9,0x1f,0x4a,0xf0]
          vcvtbf82bf16	ymm1 {k1} {z}, xmmword ptr [edx - 256]

// CHECK: vcvtbf82bf16	zmm2, ymm6
// CHECK: encoding: [0x62,0xf5,0xff,0x48,0x1f,0xd6]
          vcvtbf82bf16	zmm2, ymm6

// CHECK: vcvtbf82bf16	zmm6 {k2}, ymm0
// CHECK: encoding: [0x62,0xf5,0xff,0x4a,0x1f,0xf0]
          vcvtbf82bf16	zmm6 {k2}, ymm0

// CHECK: vcvtbf82bf16	zmm6 {k3} {z}, ymm3
// CHECK: encoding: [0x62,0xf5,0xff,0xcb,0x1f,0xf3]
          vcvtbf82bf16	zmm6 {k3} {z}, ymm3

// CHECK: vcvtbf82bf16	zmm1, ymmword ptr [esp + 8*esi + 268435456]
// CHECK: encoding: [0x62,0xf5,0xff,0x48,0x1f,0x8c,0xf4,0x00,0x00,0x00,0x10]
          vcvtbf82bf16	zmm1, ymmword ptr [esp + 8*esi + 268435456]

// CHECK: vcvtbf82bf16	zmm4 {k4}, ymmword ptr [edi + 4*eax + 291]
// CHECK: encoding: [0x62,0xf5,0xff,0x4c,0x1f,0xa4,0x87,0x23,0x01,0x00,0x00]
          vcvtbf82bf16	zmm4 {k4}, ymmword ptr [edi + 4*eax + 291]

// CHECK: vcvtbf82bf16	zmm6 {k5} {z}, ymmword ptr [2*ebp - 512]
// CHECK: encoding: [0x62,0xf5,0xff,0xcd,0x1f,0x34,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbf82bf16	zmm6 {k5} {z}, ymmword ptr [2*ebp - 512]

// CHECK: vcvthf82bf16	xmm6, xmm4
// CHECK: encoding: [0x62,0xf5,0x7f,0x08,0x1f,0xf4]
          vcvthf82bf16	xmm6, xmm4

// CHECK: vcvthf82bf16	xmm0 {k6}, xmm3
// CHECK: encoding: [0x62,0xf5,0x7f,0x0e,0x1f,0xc3]
          vcvthf82bf16	xmm0 {k6}, xmm3

// CHECK: vcvthf82bf16	xmm3 {k7} {z}, xmm6
// CHECK: encoding: [0x62,0xf5,0x7f,0x8f,0x1f,0xde]
          vcvthf82bf16	xmm3 {k7} {z}, xmm6

// CHECK: vcvthf82bf16	xmm6, qword ptr [eax]
// CHECK: encoding: [0x62,0xf5,0x7f,0x08,0x1f,0x30]
          vcvthf82bf16	xmm6, qword ptr [eax]

// CHECK: vcvthf82bf16	xmm1 {k1}, qword ptr [ecx + 1024]
// CHECK: encoding: [0x62,0xf5,0x7f,0x09,0x1f,0x89,0x00,0x04,0x00,0x00]
          vcvthf82bf16	xmm1 {k1}, qword ptr [ecx + 1024]

// CHECK: vcvthf82bf16	xmm4 {k2} {z}, qword ptr [edx - 256]
// CHECK: encoding: [0x62,0xf5,0x7f,0x8a,0x1f,0x62,0xe0]
          vcvthf82bf16	xmm4 {k2} {z}, qword ptr [edx - 256]

// CHECK: vcvthf82bf16	ymm1, xmm6
// CHECK: encoding: [0x62,0xf5,0x7f,0x28,0x1f,0xce]
          vcvthf82bf16	ymm1, xmm6

// CHECK: vcvthf82bf16	ymm6 {k3}, xmm4
// CHECK: encoding: [0x62,0xf5,0x7f,0x2b,0x1f,0xf4]
          vcvthf82bf16	ymm6 {k3}, xmm4

// CHECK: vcvthf82bf16	ymm6 {k4} {z}, xmm2
// CHECK: encoding: [0x62,0xf5,0x7f,0xac,0x1f,0xf2]
          vcvthf82bf16	ymm6 {k4} {z}, xmm2

// CHECK: vcvthf82bf16	ymm0, xmmword ptr [esp + 8*esi + 268435456]
// CHECK: encoding: [0x62,0xf5,0x7f,0x28,0x1f,0x84,0xf4,0x00,0x00,0x00,0x10]
          vcvthf82bf16	ymm0, xmmword ptr [esp + 8*esi + 268435456]

// CHECK: vcvthf82bf16	ymm3 {k5}, xmmword ptr [edi + 4*eax + 291]
// CHECK: encoding: [0x62,0xf5,0x7f,0x2d,0x1f,0x9c,0x87,0x23,0x01,0x00,0x00]
          vcvthf82bf16	ymm3 {k5}, xmmword ptr [edi + 4*eax + 291]

// CHECK: vcvthf82bf16	ymm6 {k6} {z}, xmmword ptr [2*ebp - 512]
// CHECK: encoding: [0x62,0xf5,0x7f,0xae,0x1f,0x34,0x6d,0x00,0xfe,0xff,0xff]
          vcvthf82bf16	ymm6 {k6} {z}, xmmword ptr [2*ebp - 512]

// CHECK: vcvthf82bf16	zmm4, ymm1
// CHECK: encoding: [0x62,0xf5,0x7f,0x48,0x1f,0xe1]
          vcvthf82bf16	zmm4, ymm1

// CHECK: vcvthf82bf16	zmm1 {k7}, ymm6
// CHECK: encoding: [0x62,0xf5,0x7f,0x4f,0x1f,0xce]
          vcvthf82bf16	zmm1 {k7}, ymm6

// CHECK: vcvthf82bf16	zmm6 {k1} {z}, ymm4
// CHECK: encoding: [0x62,0xf5,0x7f,0xc9,0x1f,0xf4]
          vcvthf82bf16	zmm6 {k1} {z}, ymm4

// CHECK: vcvthf82bf16	zmm3, ymmword ptr [eax]
// CHECK: encoding: [0x62,0xf5,0x7f,0x48,0x1f,0x18]
          vcvthf82bf16	zmm3, ymmword ptr [eax]

// CHECK: vcvthf82bf16	zmm6 {k2}, ymmword ptr [ecx + 1024]
// CHECK: encoding: [0x62,0xf5,0x7f,0x4a,0x1f,0x71,0x20]
          vcvthf82bf16	zmm6 {k2}, ymmword ptr [ecx + 1024]

// CHECK: vcvthf82bf16	zmm0 {k3} {z}, ymmword ptr [edx - 256]
// CHECK: encoding: [0x62,0xf5,0x7f,0xcb,0x1f,0x42,0xf8]
          vcvthf82bf16	zmm0 {k3} {z}, ymmword ptr [edx - 256]

// CHECK: vcvtbiasbf162bf8	xmm3, xmm6, xmm2
// CHECK: encoding: [0x62,0xf2,0xcc,0x08,0x74,0xda]
          vcvtbiasbf162bf8	xmm3, xmm6, xmm2

// CHECK: vcvtbiasbf162bf8	xmm4 {k1}, xmm1, xmm7
// CHECK: encoding: [0x62,0xf2,0xf4,0x09,0x74,0xe7]
          vcvtbiasbf162bf8	xmm4 {k1}, xmm1, xmm7

// CHECK: vcvtbiasbf162bf8	xmm2 {k1} {z}, xmm5, xmm0
// CHECK: encoding: [0x62,0xf2,0xd4,0x89,0x74,0xd0]
          vcvtbiasbf162bf8	xmm2 {k1} {z}, xmm5, xmm0

// CHECK: vcvtbiasbf162bf8	xmm3, xmm6, xmmword ptr [esp + 8*esi + 268435456]
// CHECK: encoding: [0x62,0xf2,0xcc,0x08,0x74,0x9c,0xf4,0x00,0x00,0x00,0x10]
          vcvtbiasbf162bf8	xmm3, xmm6, xmmword ptr [esp + 8*esi + 268435456]

// CHECK: vcvtbiasbf162bf8	xmm1 {k1}, xmm7, xmmword ptr [edi + 4*eax + 291]
// CHECK: encoding: [0x62,0xf2,0xc4,0x09,0x74,0x8c,0x87,0x23,0x01,0x00,0x00]
          vcvtbiasbf162bf8	xmm1 {k1}, xmm7, xmmword ptr [edi + 4*eax + 291]

// CHECK: vcvtbiasbf162bf8	xmm0 {k1} {z}, xmm4, xmmword ptr [2*ebp - 512]
// CHECK: encoding: [0x62,0xf2,0xdc,0x89,0x74,0x04,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbiasbf162bf8	xmm0 {k1} {z}, xmm4, xmmword ptr [2*ebp - 512]

// CHECK: vcvtbiasbf162bf8	xmm2, xmm5, word ptr [eax]{1to8}
// CHECK: encoding: [0x62,0xf2,0xd4,0x18,0x74,0x10]
          vcvtbiasbf162bf8	xmm2, xmm5, word ptr [eax]{1to8}

// CHECK: vcvtbiasbf162bf8	xmm3 {k1}, xmm6, word ptr [ecx + 1024]{1to8}
// CHECK: encoding: [0x62,0xf2,0xcc,0x19,0x74,0x99,0x00,0x04,0x00,0x00]
          vcvtbiasbf162bf8	xmm3 {k1}, xmm6, word ptr [ecx + 1024]{1to8}

// CHECK: vcvtbiasbf162bf8	xmm1 {k1} {z}, xmm7, word ptr [edx - 256]{1to8}
// CHECK: encoding: [0x62,0xf2,0xc4,0x99,0x74,0x4a,0x80]
          vcvtbiasbf162bf8	xmm1 {k1} {z}, xmm7, word ptr [edx - 256]{1to8}

// CHECK: vcvtbiasbf162bf8	xmm5, ymm0, ymm4
// CHECK: encoding: [0x62,0xf2,0xfc,0x28,0x74,0xec]
          vcvtbiasbf162bf8	xmm5, ymm0, ymm4

// CHECK: vcvtbiasbf162bf8	xmm3 {k1}, ymm6, ymm2
// CHECK: encoding: [0x62,0xf2,0xcc,0x29,0x74,0xda]
          vcvtbiasbf162bf8	xmm3 {k1}, ymm6, ymm2

// CHECK: vcvtbiasbf162bf8	xmm4 {k1} {z}, ymm1, ymm7
// CHECK: encoding: [0x62,0xf2,0xf4,0xa9,0x74,0xe7]
          vcvtbiasbf162bf8	xmm4 {k1} {z}, ymm1, ymm7

// CHECK: vcvtbiasbf162bf8	xmm5, ymm0, ymmword ptr [esp + 8*esi + 268435456]
// CHECK: encoding: [0x62,0xf2,0xfc,0x28,0x74,0xac,0xf4,0x00,0x00,0x00,0x10]
          vcvtbiasbf162bf8	xmm5, ymm0, ymmword ptr [esp + 8*esi + 268435456]

// CHECK: vcvtbiasbf162bf8	xmm6 {k1}, ymm2, ymmword ptr [edi + 4*eax + 291]
// CHECK: encoding: [0x62,0xf2,0xec,0x29,0x74,0xb4,0x87,0x23,0x01,0x00,0x00]
          vcvtbiasbf162bf8	xmm6 {k1}, ymm2, ymmword ptr [edi + 4*eax + 291]

// CHECK: vcvtbiasbf162bf8	xmm7 {k1} {z}, ymm3, ymmword ptr [2*ebp - 512]
// CHECK: encoding: [0x62,0xf2,0xe4,0xa9,0x74,0x3c,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbiasbf162bf8	xmm7 {k1} {z}, ymm3, ymmword ptr [2*ebp - 512]

// CHECK: vcvtbiasbf162bf8	xmm4, ymm1, word ptr [eax]{1to16}
// CHECK: encoding: [0x62,0xf2,0xf4,0x38,0x74,0x20]
          vcvtbiasbf162bf8	xmm4, ymm1, word ptr [eax]{1to16}

// CHECK: vcvtbiasbf162bf8	xmm5 {k1}, ymm0, word ptr [ecx + 1024]{1to16}
// CHECK: encoding: [0x62,0xf2,0xfc,0x39,0x74,0xa9,0x00,0x04,0x00,0x00]
          vcvtbiasbf162bf8	xmm5 {k1}, ymm0, word ptr [ecx + 1024]{1to16}

// CHECK: vcvtbiasbf162bf8	xmm6 {k1} {z}, ymm2, word ptr [edx - 256]{1to16}
// CHECK: encoding: [0x62,0xf2,0xec,0xb9,0x74,0x72,0x80]
          vcvtbiasbf162bf8	xmm6 {k1} {z}, ymm2, word ptr [edx - 256]{1to16}

// CHECK: vcvtbiasbf162bf8	ymm1, zmm7, zmm3
// CHECK: encoding: [0x62,0xf2,0xc4,0x48,0x74,0xcb]
          vcvtbiasbf162bf8	ymm1, zmm7, zmm3

// CHECK: vcvtbiasbf162bf8	ymm5 {k1}, zmm0, zmm4
// CHECK: encoding: [0x62,0xf2,0xfc,0x49,0x74,0xec]
          vcvtbiasbf162bf8	ymm5 {k1}, zmm0, zmm4

// CHECK: vcvtbiasbf162bf8	ymm3 {k1} {z}, zmm6, zmm2
// CHECK: encoding: [0x62,0xf2,0xcc,0xc9,0x74,0xda]
          vcvtbiasbf162bf8	ymm3 {k1} {z}, zmm6, zmm2

// CHECK: vcvtbiasbf162bf8	ymm1, zmm7, zmmword ptr [esp + 8*esi + 268435456]
// CHECK: encoding: [0x62,0xf2,0xc4,0x48,0x74,0x8c,0xf4,0x00,0x00,0x00,0x10]
          vcvtbiasbf162bf8	ymm1, zmm7, zmmword ptr [esp + 8*esi + 268435456]

// CHECK: vcvtbiasbf162bf8	ymm0 {k1}, zmm4, zmmword ptr [edi + 4*eax + 291]
// CHECK: encoding: [0x62,0xf2,0xdc,0x49,0x74,0x84,0x87,0x23,0x01,0x00,0x00]
          vcvtbiasbf162bf8	ymm0 {k1}, zmm4, zmmword ptr [edi + 4*eax + 291]

// CHECK: vcvtbiasbf162bf8	ymm2 {k1} {z}, zmm5, zmmword ptr [2*ebp - 512]
// CHECK: encoding: [0x62,0xf2,0xd4,0xc9,0x74,0x14,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbiasbf162bf8	ymm2 {k1} {z}, zmm5, zmmword ptr [2*ebp - 512]

// CHECK: vcvtbiasbf162bf8	ymm3, zmm6, word ptr [eax]{1to32}
// CHECK: encoding: [0x62,0xf2,0xcc,0x58,0x74,0x18]
          vcvtbiasbf162bf8	ymm3, zmm6, word ptr [eax]{1to32}

// CHECK: vcvtbiasbf162bf8	ymm1 {k1}, zmm7, word ptr [ecx + 1024]{1to32}
// CHECK: encoding: [0x62,0xf2,0xc4,0x59,0x74,0x89,0x00,0x04,0x00,0x00]
          vcvtbiasbf162bf8	ymm1 {k1}, zmm7, word ptr [ecx + 1024]{1to32}

// CHECK: vcvtbiasbf162bf8	ymm0 {k1} {z}, zmm4, word ptr [edx - 256]{1to32}
// CHECK: encoding: [0x62,0xf2,0xdc,0xd9,0x74,0x42,0x80]
          vcvtbiasbf162bf8	ymm0 {k1} {z}, zmm4, word ptr [edx - 256]{1to32}

// CHECK: vcvtbiasbf162bf8s	xmm3, xmm6, xmm2
// CHECK: encoding: [0x62,0xf5,0xcc,0x08,0x74,0xda]
          vcvtbiasbf162bf8s	xmm3, xmm6, xmm2

// CHECK: vcvtbiasbf162bf8s	xmm4 {k1}, xmm1, xmm7
// CHECK: encoding: [0x62,0xf5,0xf4,0x09,0x74,0xe7]
          vcvtbiasbf162bf8s	xmm4 {k1}, xmm1, xmm7

// CHECK: vcvtbiasbf162bf8s	xmm2 {k1} {z}, xmm5, xmm0
// CHECK: encoding: [0x62,0xf5,0xd4,0x89,0x74,0xd0]
          vcvtbiasbf162bf8s	xmm2 {k1} {z}, xmm5, xmm0

// CHECK: vcvtbiasbf162bf8s	xmm3, xmm6, xmmword ptr [esp + 8*esi + 268435456]
// CHECK: encoding: [0x62,0xf5,0xcc,0x08,0x74,0x9c,0xf4,0x00,0x00,0x00,0x10]
          vcvtbiasbf162bf8s	xmm3, xmm6, xmmword ptr [esp + 8*esi + 268435456]

// CHECK: vcvtbiasbf162bf8s	xmm1 {k1}, xmm7, xmmword ptr [edi + 4*eax + 291]
// CHECK: encoding: [0x62,0xf5,0xc4,0x09,0x74,0x8c,0x87,0x23,0x01,0x00,0x00]
          vcvtbiasbf162bf8s	xmm1 {k1}, xmm7, xmmword ptr [edi + 4*eax + 291]

// CHECK: vcvtbiasbf162bf8s	xmm0 {k1} {z}, xmm4, xmmword ptr [2*ebp - 512]
// CHECK: encoding: [0x62,0xf5,0xdc,0x89,0x74,0x04,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbiasbf162bf8s	xmm0 {k1} {z}, xmm4, xmmword ptr [2*ebp - 512]

// CHECK: vcvtbiasbf162bf8s	xmm2, xmm5, word ptr [eax]{1to8}
// CHECK: encoding: [0x62,0xf5,0xd4,0x18,0x74,0x10]
          vcvtbiasbf162bf8s	xmm2, xmm5, word ptr [eax]{1to8}

// CHECK: vcvtbiasbf162bf8s	xmm3 {k1}, xmm6, word ptr [ecx + 1024]{1to8}
// CHECK: encoding: [0x62,0xf5,0xcc,0x19,0x74,0x99,0x00,0x04,0x00,0x00]
          vcvtbiasbf162bf8s	xmm3 {k1}, xmm6, word ptr [ecx + 1024]{1to8}

// CHECK: vcvtbiasbf162bf8s	xmm1 {k1} {z}, xmm7, word ptr [edx - 256]{1to8}
// CHECK: encoding: [0x62,0xf5,0xc4,0x99,0x74,0x4a,0x80]
          vcvtbiasbf162bf8s	xmm1 {k1} {z}, xmm7, word ptr [edx - 256]{1to8}

// CHECK: vcvtbiasbf162bf8s	xmm5, ymm0, ymm4
// CHECK: encoding: [0x62,0xf5,0xfc,0x28,0x74,0xec]
          vcvtbiasbf162bf8s	xmm5, ymm0, ymm4

// CHECK: vcvtbiasbf162bf8s	xmm3 {k1}, ymm6, ymm2
// CHECK: encoding: [0x62,0xf5,0xcc,0x29,0x74,0xda]
          vcvtbiasbf162bf8s	xmm3 {k1}, ymm6, ymm2

// CHECK: vcvtbiasbf162bf8s	xmm4 {k1} {z}, ymm1, ymm7
// CHECK: encoding: [0x62,0xf5,0xf4,0xa9,0x74,0xe7]
          vcvtbiasbf162bf8s	xmm4 {k1} {z}, ymm1, ymm7

// CHECK: vcvtbiasbf162bf8s	xmm5, ymm0, ymmword ptr [esp + 8*esi + 268435456]
// CHECK: encoding: [0x62,0xf5,0xfc,0x28,0x74,0xac,0xf4,0x00,0x00,0x00,0x10]
          vcvtbiasbf162bf8s	xmm5, ymm0, ymmword ptr [esp + 8*esi + 268435456]

// CHECK: vcvtbiasbf162bf8s	xmm6 {k1}, ymm2, ymmword ptr [edi + 4*eax + 291]
// CHECK: encoding: [0x62,0xf5,0xec,0x29,0x74,0xb4,0x87,0x23,0x01,0x00,0x00]
          vcvtbiasbf162bf8s	xmm6 {k1}, ymm2, ymmword ptr [edi + 4*eax + 291]

// CHECK: vcvtbiasbf162bf8s	xmm7 {k1} {z}, ymm3, ymmword ptr [2*ebp - 512]
// CHECK: encoding: [0x62,0xf5,0xe4,0xa9,0x74,0x3c,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbiasbf162bf8s	xmm7 {k1} {z}, ymm3, ymmword ptr [2*ebp - 512]

// CHECK: vcvtbiasbf162bf8s	xmm4, ymm1, word ptr [eax]{1to16}
// CHECK: encoding: [0x62,0xf5,0xf4,0x38,0x74,0x20]
          vcvtbiasbf162bf8s	xmm4, ymm1, word ptr [eax]{1to16}

// CHECK: vcvtbiasbf162bf8s	xmm5 {k1}, ymm0, word ptr [ecx + 1024]{1to16}
// CHECK: encoding: [0x62,0xf5,0xfc,0x39,0x74,0xa9,0x00,0x04,0x00,0x00]
          vcvtbiasbf162bf8s	xmm5 {k1}, ymm0, word ptr [ecx + 1024]{1to16}

// CHECK: vcvtbiasbf162bf8s	xmm6 {k1} {z}, ymm2, word ptr [edx - 256]{1to16}
// CHECK: encoding: [0x62,0xf5,0xec,0xb9,0x74,0x72,0x80]
          vcvtbiasbf162bf8s	xmm6 {k1} {z}, ymm2, word ptr [edx - 256]{1to16}

// CHECK: vcvtbiasbf162bf8s	ymm1, zmm7, zmm3
// CHECK: encoding: [0x62,0xf5,0xc4,0x48,0x74,0xcb]
          vcvtbiasbf162bf8s	ymm1, zmm7, zmm3

// CHECK: vcvtbiasbf162bf8s	ymm5 {k1}, zmm0, zmm4
// CHECK: encoding: [0x62,0xf5,0xfc,0x49,0x74,0xec]
          vcvtbiasbf162bf8s	ymm5 {k1}, zmm0, zmm4

// CHECK: vcvtbiasbf162bf8s	ymm3 {k1} {z}, zmm6, zmm2
// CHECK: encoding: [0x62,0xf5,0xcc,0xc9,0x74,0xda]
          vcvtbiasbf162bf8s	ymm3 {k1} {z}, zmm6, zmm2

// CHECK: vcvtbiasbf162bf8s	ymm1, zmm7, zmmword ptr [esp + 8*esi + 268435456]
// CHECK: encoding: [0x62,0xf5,0xc4,0x48,0x74,0x8c,0xf4,0x00,0x00,0x00,0x10]
          vcvtbiasbf162bf8s	ymm1, zmm7, zmmword ptr [esp + 8*esi + 268435456]

// CHECK: vcvtbiasbf162bf8s	ymm0 {k1}, zmm4, zmmword ptr [edi + 4*eax + 291]
// CHECK: encoding: [0x62,0xf5,0xdc,0x49,0x74,0x84,0x87,0x23,0x01,0x00,0x00]
          vcvtbiasbf162bf8s	ymm0 {k1}, zmm4, zmmword ptr [edi + 4*eax + 291]

// CHECK: vcvtbiasbf162bf8s	ymm2 {k1} {z}, zmm5, zmmword ptr [2*ebp - 512]
// CHECK: encoding: [0x62,0xf5,0xd4,0xc9,0x74,0x14,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbiasbf162bf8s	ymm2 {k1} {z}, zmm5, zmmword ptr [2*ebp - 512]

// CHECK: vcvtbiasbf162bf8s	ymm3, zmm6, word ptr [eax]{1to32}
// CHECK: encoding: [0x62,0xf5,0xcc,0x58,0x74,0x18]
          vcvtbiasbf162bf8s	ymm3, zmm6, word ptr [eax]{1to32}

// CHECK: vcvtbiasbf162bf8s	ymm1 {k1}, zmm7, word ptr [ecx + 1024]{1to32}
// CHECK: encoding: [0x62,0xf5,0xc4,0x59,0x74,0x89,0x00,0x04,0x00,0x00]
          vcvtbiasbf162bf8s	ymm1 {k1}, zmm7, word ptr [ecx + 1024]{1to32}

// CHECK: vcvtbiasbf162bf8s	ymm0 {k1} {z}, zmm4, word ptr [edx - 256]{1to32}
// CHECK: encoding: [0x62,0xf5,0xdc,0xd9,0x74,0x42,0x80]
          vcvtbiasbf162bf8s	ymm0 {k1} {z}, zmm4, word ptr [edx - 256]{1to32}

// CHECK: vcvtbiasbf162hf8	xmm3, xmm6, xmm2
// CHECK: encoding: [0x62,0xf5,0xcc,0x08,0x18,0xda]
          vcvtbiasbf162hf8	xmm3, xmm6, xmm2

// CHECK: vcvtbiasbf162hf8	xmm4 {k1}, xmm1, xmm7
// CHECK: encoding: [0x62,0xf5,0xf4,0x09,0x18,0xe7]
          vcvtbiasbf162hf8	xmm4 {k1}, xmm1, xmm7

// CHECK: vcvtbiasbf162hf8	xmm2 {k1} {z}, xmm5, xmm0
// CHECK: encoding: [0x62,0xf5,0xd4,0x89,0x18,0xd0]
          vcvtbiasbf162hf8	xmm2 {k1} {z}, xmm5, xmm0

// CHECK: vcvtbiasbf162hf8	xmm3, xmm6, xmmword ptr [esp + 8*esi + 268435456]
// CHECK: encoding: [0x62,0xf5,0xcc,0x08,0x18,0x9c,0xf4,0x00,0x00,0x00,0x10]
          vcvtbiasbf162hf8	xmm3, xmm6, xmmword ptr [esp + 8*esi + 268435456]

// CHECK: vcvtbiasbf162hf8	xmm1 {k1}, xmm7, xmmword ptr [edi + 4*eax + 291]
// CHECK: encoding: [0x62,0xf5,0xc4,0x09,0x18,0x8c,0x87,0x23,0x01,0x00,0x00]
          vcvtbiasbf162hf8	xmm1 {k1}, xmm7, xmmword ptr [edi + 4*eax + 291]

// CHECK: vcvtbiasbf162hf8	xmm0 {k1} {z}, xmm4, xmmword ptr [2*ebp - 512]
// CHECK: encoding: [0x62,0xf5,0xdc,0x89,0x18,0x04,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbiasbf162hf8	xmm0 {k1} {z}, xmm4, xmmword ptr [2*ebp - 512]

// CHECK: vcvtbiasbf162hf8	xmm2, xmm5, word ptr [eax]{1to8}
// CHECK: encoding: [0x62,0xf5,0xd4,0x18,0x18,0x10]
          vcvtbiasbf162hf8	xmm2, xmm5, word ptr [eax]{1to8}

// CHECK: vcvtbiasbf162hf8	xmm3 {k1}, xmm6, word ptr [ecx + 1024]{1to8}
// CHECK: encoding: [0x62,0xf5,0xcc,0x19,0x18,0x99,0x00,0x04,0x00,0x00]
          vcvtbiasbf162hf8	xmm3 {k1}, xmm6, word ptr [ecx + 1024]{1to8}

// CHECK: vcvtbiasbf162hf8	xmm1 {k1} {z}, xmm7, word ptr [edx - 256]{1to8}
// CHECK: encoding: [0x62,0xf5,0xc4,0x99,0x18,0x4a,0x80]
          vcvtbiasbf162hf8	xmm1 {k1} {z}, xmm7, word ptr [edx - 256]{1to8}

// CHECK: vcvtbiasbf162hf8	xmm5, ymm0, ymm4
// CHECK: encoding: [0x62,0xf5,0xfc,0x28,0x18,0xec]
          vcvtbiasbf162hf8	xmm5, ymm0, ymm4

// CHECK: vcvtbiasbf162hf8	xmm3 {k1}, ymm6, ymm2
// CHECK: encoding: [0x62,0xf5,0xcc,0x29,0x18,0xda]
          vcvtbiasbf162hf8	xmm3 {k1}, ymm6, ymm2

// CHECK: vcvtbiasbf162hf8	xmm4 {k1} {z}, ymm1, ymm7
// CHECK: encoding: [0x62,0xf5,0xf4,0xa9,0x18,0xe7]
          vcvtbiasbf162hf8	xmm4 {k1} {z}, ymm1, ymm7

// CHECK: vcvtbiasbf162hf8	xmm5, ymm0, ymmword ptr [esp + 8*esi + 268435456]
// CHECK: encoding: [0x62,0xf5,0xfc,0x28,0x18,0xac,0xf4,0x00,0x00,0x00,0x10]
          vcvtbiasbf162hf8	xmm5, ymm0, ymmword ptr [esp + 8*esi + 268435456]

// CHECK: vcvtbiasbf162hf8	xmm6 {k1}, ymm2, ymmword ptr [edi + 4*eax + 291]
// CHECK: encoding: [0x62,0xf5,0xec,0x29,0x18,0xb4,0x87,0x23,0x01,0x00,0x00]
          vcvtbiasbf162hf8	xmm6 {k1}, ymm2, ymmword ptr [edi + 4*eax + 291]

// CHECK: vcvtbiasbf162hf8	xmm7 {k1} {z}, ymm3, ymmword ptr [2*ebp - 512]
// CHECK: encoding: [0x62,0xf5,0xe4,0xa9,0x18,0x3c,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbiasbf162hf8	xmm7 {k1} {z}, ymm3, ymmword ptr [2*ebp - 512]

// CHECK: vcvtbiasbf162hf8	xmm4, ymm1, word ptr [eax]{1to16}
// CHECK: encoding: [0x62,0xf5,0xf4,0x38,0x18,0x20]
          vcvtbiasbf162hf8	xmm4, ymm1, word ptr [eax]{1to16}

// CHECK: vcvtbiasbf162hf8	xmm5 {k1}, ymm0, word ptr [ecx + 1024]{1to16}
// CHECK: encoding: [0x62,0xf5,0xfc,0x39,0x18,0xa9,0x00,0x04,0x00,0x00]
          vcvtbiasbf162hf8	xmm5 {k1}, ymm0, word ptr [ecx + 1024]{1to16}

// CHECK: vcvtbiasbf162hf8	xmm6 {k1} {z}, ymm2, word ptr [edx - 256]{1to16}
// CHECK: encoding: [0x62,0xf5,0xec,0xb9,0x18,0x72,0x80]
          vcvtbiasbf162hf8	xmm6 {k1} {z}, ymm2, word ptr [edx - 256]{1to16}

// CHECK: vcvtbiasbf162hf8	ymm1, zmm7, zmm3
// CHECK: encoding: [0x62,0xf5,0xc4,0x48,0x18,0xcb]
          vcvtbiasbf162hf8	ymm1, zmm7, zmm3

// CHECK: vcvtbiasbf162hf8	ymm5 {k1}, zmm0, zmm4
// CHECK: encoding: [0x62,0xf5,0xfc,0x49,0x18,0xec]
          vcvtbiasbf162hf8	ymm5 {k1}, zmm0, zmm4

// CHECK: vcvtbiasbf162hf8	ymm3 {k1} {z}, zmm6, zmm2
// CHECK: encoding: [0x62,0xf5,0xcc,0xc9,0x18,0xda]
          vcvtbiasbf162hf8	ymm3 {k1} {z}, zmm6, zmm2

// CHECK: vcvtbiasbf162hf8	ymm1, zmm7, zmmword ptr [esp + 8*esi + 268435456]
// CHECK: encoding: [0x62,0xf5,0xc4,0x48,0x18,0x8c,0xf4,0x00,0x00,0x00,0x10]
          vcvtbiasbf162hf8	ymm1, zmm7, zmmword ptr [esp + 8*esi + 268435456]

// CHECK: vcvtbiasbf162hf8	ymm0 {k1}, zmm4, zmmword ptr [edi + 4*eax + 291]
// CHECK: encoding: [0x62,0xf5,0xdc,0x49,0x18,0x84,0x87,0x23,0x01,0x00,0x00]
          vcvtbiasbf162hf8	ymm0 {k1}, zmm4, zmmword ptr [edi + 4*eax + 291]

// CHECK: vcvtbiasbf162hf8	ymm2 {k1} {z}, zmm5, zmmword ptr [2*ebp - 512]
// CHECK: encoding: [0x62,0xf5,0xd4,0xc9,0x18,0x14,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbiasbf162hf8	ymm2 {k1} {z}, zmm5, zmmword ptr [2*ebp - 512]

// CHECK: vcvtbiasbf162hf8	ymm3, zmm6, word ptr [eax]{1to32}
// CHECK: encoding: [0x62,0xf5,0xcc,0x58,0x18,0x18]
          vcvtbiasbf162hf8	ymm3, zmm6, word ptr [eax]{1to32}

// CHECK: vcvtbiasbf162hf8	ymm1 {k1}, zmm7, word ptr [ecx + 1024]{1to32}
// CHECK: encoding: [0x62,0xf5,0xc4,0x59,0x18,0x89,0x00,0x04,0x00,0x00]
          vcvtbiasbf162hf8	ymm1 {k1}, zmm7, word ptr [ecx + 1024]{1to32}

// CHECK: vcvtbiasbf162hf8	ymm0 {k1} {z}, zmm4, word ptr [edx - 256]{1to32}
// CHECK: encoding: [0x62,0xf5,0xdc,0xd9,0x18,0x42,0x80]
          vcvtbiasbf162hf8	ymm0 {k1} {z}, zmm4, word ptr [edx - 256]{1to32}

// CHECK: vcvtbiasbf162hf8s	xmm3, xmm6, xmm2
// CHECK: encoding: [0x62,0xf5,0xcc,0x08,0x1b,0xda]
          vcvtbiasbf162hf8s	xmm3, xmm6, xmm2

// CHECK: vcvtbiasbf162hf8s	xmm4 {k1}, xmm1, xmm7
// CHECK: encoding: [0x62,0xf5,0xf4,0x09,0x1b,0xe7]
          vcvtbiasbf162hf8s	xmm4 {k1}, xmm1, xmm7

// CHECK: vcvtbiasbf162hf8s	xmm2 {k1} {z}, xmm5, xmm0
// CHECK: encoding: [0x62,0xf5,0xd4,0x89,0x1b,0xd0]
          vcvtbiasbf162hf8s	xmm2 {k1} {z}, xmm5, xmm0

// CHECK: vcvtbiasbf162hf8s	xmm3, xmm6, xmmword ptr [esp + 8*esi + 268435456]
// CHECK: encoding: [0x62,0xf5,0xcc,0x08,0x1b,0x9c,0xf4,0x00,0x00,0x00,0x10]
          vcvtbiasbf162hf8s	xmm3, xmm6, xmmword ptr [esp + 8*esi + 268435456]

// CHECK: vcvtbiasbf162hf8s	xmm1 {k1}, xmm7, xmmword ptr [edi + 4*eax + 291]
// CHECK: encoding: [0x62,0xf5,0xc4,0x09,0x1b,0x8c,0x87,0x23,0x01,0x00,0x00]
          vcvtbiasbf162hf8s	xmm1 {k1}, xmm7, xmmword ptr [edi + 4*eax + 291]

// CHECK: vcvtbiasbf162hf8s	xmm0 {k1} {z}, xmm4, xmmword ptr [2*ebp - 512]
// CHECK: encoding: [0x62,0xf5,0xdc,0x89,0x1b,0x04,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbiasbf162hf8s	xmm0 {k1} {z}, xmm4, xmmword ptr [2*ebp - 512]

// CHECK: vcvtbiasbf162hf8s	xmm2, xmm5, word ptr [eax]{1to8}
// CHECK: encoding: [0x62,0xf5,0xd4,0x18,0x1b,0x10]
          vcvtbiasbf162hf8s	xmm2, xmm5, word ptr [eax]{1to8}

// CHECK: vcvtbiasbf162hf8s	xmm3 {k1}, xmm6, word ptr [ecx + 1024]{1to8}
// CHECK: encoding: [0x62,0xf5,0xcc,0x19,0x1b,0x99,0x00,0x04,0x00,0x00]
          vcvtbiasbf162hf8s	xmm3 {k1}, xmm6, word ptr [ecx + 1024]{1to8}

// CHECK: vcvtbiasbf162hf8s	xmm1 {k1} {z}, xmm7, word ptr [edx - 256]{1to8}
// CHECK: encoding: [0x62,0xf5,0xc4,0x99,0x1b,0x4a,0x80]
          vcvtbiasbf162hf8s	xmm1 {k1} {z}, xmm7, word ptr [edx - 256]{1to8}

// CHECK: vcvtbiasbf162hf8s	xmm5, ymm0, ymm4
// CHECK: encoding: [0x62,0xf5,0xfc,0x28,0x1b,0xec]
          vcvtbiasbf162hf8s	xmm5, ymm0, ymm4

// CHECK: vcvtbiasbf162hf8s	xmm3 {k1}, ymm6, ymm2
// CHECK: encoding: [0x62,0xf5,0xcc,0x29,0x1b,0xda]
          vcvtbiasbf162hf8s	xmm3 {k1}, ymm6, ymm2

// CHECK: vcvtbiasbf162hf8s	xmm4 {k1} {z}, ymm1, ymm7
// CHECK: encoding: [0x62,0xf5,0xf4,0xa9,0x1b,0xe7]
          vcvtbiasbf162hf8s	xmm4 {k1} {z}, ymm1, ymm7

// CHECK: vcvtbiasbf162hf8s	xmm5, ymm0, ymmword ptr [esp + 8*esi + 268435456]
// CHECK: encoding: [0x62,0xf5,0xfc,0x28,0x1b,0xac,0xf4,0x00,0x00,0x00,0x10]
          vcvtbiasbf162hf8s	xmm5, ymm0, ymmword ptr [esp + 8*esi + 268435456]

// CHECK: vcvtbiasbf162hf8s	xmm6 {k1}, ymm2, ymmword ptr [edi + 4*eax + 291]
// CHECK: encoding: [0x62,0xf5,0xec,0x29,0x1b,0xb4,0x87,0x23,0x01,0x00,0x00]
          vcvtbiasbf162hf8s	xmm6 {k1}, ymm2, ymmword ptr [edi + 4*eax + 291]

// CHECK: vcvtbiasbf162hf8s	xmm7 {k1} {z}, ymm3, ymmword ptr [2*ebp - 512]
// CHECK: encoding: [0x62,0xf5,0xe4,0xa9,0x1b,0x3c,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbiasbf162hf8s	xmm7 {k1} {z}, ymm3, ymmword ptr [2*ebp - 512]

// CHECK: vcvtbiasbf162hf8s	xmm4, ymm1, word ptr [eax]{1to16}
// CHECK: encoding: [0x62,0xf5,0xf4,0x38,0x1b,0x20]
          vcvtbiasbf162hf8s	xmm4, ymm1, word ptr [eax]{1to16}

// CHECK: vcvtbiasbf162hf8s	xmm5 {k1}, ymm0, word ptr [ecx + 1024]{1to16}
// CHECK: encoding: [0x62,0xf5,0xfc,0x39,0x1b,0xa9,0x00,0x04,0x00,0x00]
          vcvtbiasbf162hf8s	xmm5 {k1}, ymm0, word ptr [ecx + 1024]{1to16}

// CHECK: vcvtbiasbf162hf8s	xmm6 {k1} {z}, ymm2, word ptr [edx - 256]{1to16}
// CHECK: encoding: [0x62,0xf5,0xec,0xb9,0x1b,0x72,0x80]
          vcvtbiasbf162hf8s	xmm6 {k1} {z}, ymm2, word ptr [edx - 256]{1to16}

// CHECK: vcvtbiasbf162hf8s	ymm1, zmm7, zmm3
// CHECK: encoding: [0x62,0xf5,0xc4,0x48,0x1b,0xcb]
          vcvtbiasbf162hf8s	ymm1, zmm7, zmm3

// CHECK: vcvtbiasbf162hf8s	ymm5 {k1}, zmm0, zmm4
// CHECK: encoding: [0x62,0xf5,0xfc,0x49,0x1b,0xec]
          vcvtbiasbf162hf8s	ymm5 {k1}, zmm0, zmm4

// CHECK: vcvtbiasbf162hf8s	ymm3 {k1} {z}, zmm6, zmm2
// CHECK: encoding: [0x62,0xf5,0xcc,0xc9,0x1b,0xda]
          vcvtbiasbf162hf8s	ymm3 {k1} {z}, zmm6, zmm2

// CHECK: vcvtbiasbf162hf8s	ymm1, zmm7, zmmword ptr [esp + 8*esi + 268435456]
// CHECK: encoding: [0x62,0xf5,0xc4,0x48,0x1b,0x8c,0xf4,0x00,0x00,0x00,0x10]
          vcvtbiasbf162hf8s	ymm1, zmm7, zmmword ptr [esp + 8*esi + 268435456]

// CHECK: vcvtbiasbf162hf8s	ymm0 {k1}, zmm4, zmmword ptr [edi + 4*eax + 291]
// CHECK: encoding: [0x62,0xf5,0xdc,0x49,0x1b,0x84,0x87,0x23,0x01,0x00,0x00]
          vcvtbiasbf162hf8s	ymm0 {k1}, zmm4, zmmword ptr [edi + 4*eax + 291]

// CHECK: vcvtbiasbf162hf8s	ymm2 {k1} {z}, zmm5, zmmword ptr [2*ebp - 512]
// CHECK: encoding: [0x62,0xf5,0xd4,0xc9,0x1b,0x14,0x6d,0x00,0xfe,0xff,0xff]
          vcvtbiasbf162hf8s	ymm2 {k1} {z}, zmm5, zmmword ptr [2*ebp - 512]

// CHECK: vcvtbiasbf162hf8s	ymm3, zmm6, word ptr [eax]{1to32}
// CHECK: encoding: [0x62,0xf5,0xcc,0x58,0x1b,0x18]
          vcvtbiasbf162hf8s	ymm3, zmm6, word ptr [eax]{1to32}

// CHECK: vcvtbiasbf162hf8s	ymm1 {k1}, zmm7, word ptr [ecx + 1024]{1to32}
// CHECK: encoding: [0x62,0xf5,0xc4,0x59,0x1b,0x89,0x00,0x04,0x00,0x00]
          vcvtbiasbf162hf8s	ymm1 {k1}, zmm7, word ptr [ecx + 1024]{1to32}

// CHECK: vcvtbiasbf162hf8s	ymm0 {k1} {z}, zmm4, word ptr [edx - 256]{1to32}
// CHECK: encoding: [0x62,0xf5,0xdc,0xd9,0x1b,0x42,0x80]
          vcvtbiasbf162hf8s	ymm0 {k1} {z}, zmm4, word ptr [edx - 256]{1to32}
