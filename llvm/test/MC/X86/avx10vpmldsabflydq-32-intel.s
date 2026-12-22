// RUN: llvm-mc -triple i386 -x86-asm-syntax=intel -output-asm-variant=1 --show-encoding %s | FileCheck %s

// CHECK: vpmldsabflydq xmm2, xmm3, xmm4, 123
// CHECK: encoding: [0x62,0xf3,0xe5,0x08,0xdc,0xd4,0x7b]
          vpmldsabflydq xmm2, xmm3, xmm4, 123

// CHECK: vpmldsabflydq ymm2, ymm3, ymm4, 123
// CHECK: encoding: [0x62,0xf3,0xe5,0x28,0xdc,0xd4,0x7b]
          vpmldsabflydq ymm2, ymm3, ymm4, 123

// CHECK: vpmldsabflydq zmm2, zmm3, zmm4, 123
// CHECK: encoding: [0x62,0xf3,0xe5,0x48,0xdc,0xd4,0x7b]
          vpmldsabflydq zmm2, zmm3, zmm4, 123

// CHECK: vpmldsabflydq xmm2, xmm3, xmmword ptr [esp + 8*esi + 268435456], 123
// CHECK: encoding: [0x62,0xf3,0xe5,0x08,0xdc,0x94,0xf4,0x00,0x00,0x00,0x10,0x7b]
          vpmldsabflydq xmm2, xmm3, xmmword ptr [esp + 8*esi + 268435456], 123

// CHECK: vpmldsabflydq xmm2, xmm3, xmmword ptr [edi + 4*eax + 291], 123
// CHECK: encoding: [0x62,0xf3,0xe5,0x08,0xdc,0x94,0x87,0x23,0x01,0x00,0x00,0x7b]
          vpmldsabflydq xmm2, xmm3, xmmword ptr [edi + 4*eax + 291], 123

// CHECK: vpmldsabflydq xmm2, xmm3, xmmword ptr [eax], 123
// CHECK: encoding: [0x62,0xf3,0xe5,0x08,0xdc,0x10,0x7b]
          vpmldsabflydq xmm2, xmm3, xmmword ptr [eax], 123

// CHECK: vpmldsabflydq xmm2, xmm3, xmmword ptr [2*ebp - 512], 123
// CHECK: encoding: [0x62,0xf3,0xe5,0x08,0xdc,0x14,0x6d,0x00,0xfe,0xff,0xff,0x7b]
          vpmldsabflydq xmm2, xmm3, xmmword ptr [2*ebp - 512], 123

// CHECK: vpmldsabflydq xmm2, xmm3, xmmword ptr [ecx + 2032], 123
// CHECK: encoding: [0x62,0xf3,0xe5,0x08,0xdc,0x51,0x7f,0x7b]
          vpmldsabflydq xmm2, xmm3, xmmword ptr [ecx + 2032], 123

// CHECK: vpmldsabflydq xmm2, xmm3, xmmword ptr [edx - 2048], 123
// CHECK: encoding: [0x62,0xf3,0xe5,0x08,0xdc,0x52,0x80,0x7b]
          vpmldsabflydq xmm2, xmm3, xmmword ptr [edx - 2048], 123

// CHECK: vpmldsabflydq ymm2, ymm3, ymmword ptr [esp + 8*esi + 268435456], 123
// CHECK: encoding: [0x62,0xf3,0xe5,0x28,0xdc,0x94,0xf4,0x00,0x00,0x00,0x10,0x7b]
          vpmldsabflydq ymm2, ymm3, ymmword ptr [esp + 8*esi + 268435456], 123

// CHECK: vpmldsabflydq ymm2, ymm3, ymmword ptr [edi + 4*eax + 291], 123
// CHECK: encoding: [0x62,0xf3,0xe5,0x28,0xdc,0x94,0x87,0x23,0x01,0x00,0x00,0x7b]
          vpmldsabflydq ymm2, ymm3, ymmword ptr [edi + 4*eax + 291], 123

// CHECK: vpmldsabflydq ymm2, ymm3, ymmword ptr [eax], 123
// CHECK: encoding: [0x62,0xf3,0xe5,0x28,0xdc,0x10,0x7b]
          vpmldsabflydq ymm2, ymm3, ymmword ptr [eax], 123

// CHECK: vpmldsabflydq ymm2, ymm3, ymmword ptr [2*ebp - 1024], 123
// CHECK: encoding: [0x62,0xf3,0xe5,0x28,0xdc,0x14,0x6d,0x00,0xfc,0xff,0xff,0x7b]
          vpmldsabflydq ymm2, ymm3, ymmword ptr [2*ebp - 1024], 123

// CHECK: vpmldsabflydq ymm2, ymm3, ymmword ptr [ecx + 4064], 123
// CHECK: encoding: [0x62,0xf3,0xe5,0x28,0xdc,0x51,0x7f,0x7b]
          vpmldsabflydq ymm2, ymm3, ymmword ptr [ecx + 4064], 123

// CHECK: vpmldsabflydq ymm2, ymm3, ymmword ptr [edx - 4096], 123
// CHECK: encoding: [0x62,0xf3,0xe5,0x28,0xdc,0x52,0x80,0x7b]
          vpmldsabflydq ymm2, ymm3, ymmword ptr [edx - 4096], 123

// CHECK: vpmldsabflydq zmm2, zmm3, zmmword ptr [esp + 8*esi + 268435456], 123
// CHECK: encoding: [0x62,0xf3,0xe5,0x48,0xdc,0x94,0xf4,0x00,0x00,0x00,0x10,0x7b]
          vpmldsabflydq zmm2, zmm3, zmmword ptr [esp + 8*esi + 268435456], 123

// CHECK: vpmldsabflydq zmm2, zmm3, zmmword ptr [edi + 4*eax + 291], 123
// CHECK: encoding: [0x62,0xf3,0xe5,0x48,0xdc,0x94,0x87,0x23,0x01,0x00,0x00,0x7b]
          vpmldsabflydq zmm2, zmm3, zmmword ptr [edi + 4*eax + 291], 123

// CHECK: vpmldsabflydq zmm2, zmm3, zmmword ptr [eax], 123
// CHECK: encoding: [0x62,0xf3,0xe5,0x48,0xdc,0x10,0x7b]
          vpmldsabflydq zmm2, zmm3, zmmword ptr [eax], 123

// CHECK: vpmldsabflydq zmm2, zmm3, zmmword ptr [2*ebp - 2048], 123
// CHECK: encoding: [0x62,0xf3,0xe5,0x48,0xdc,0x14,0x6d,0x00,0xf8,0xff,0xff,0x7b]
          vpmldsabflydq zmm2, zmm3, zmmword ptr [2*ebp - 2048], 123

// CHECK: vpmldsabflydq zmm2, zmm3, zmmword ptr [ecx + 8128], 123
// CHECK: encoding: [0x62,0xf3,0xe5,0x48,0xdc,0x51,0x7f,0x7b]
          vpmldsabflydq zmm2, zmm3, zmmword ptr [ecx + 8128], 123

// CHECK: vpmldsabflydq zmm2, zmm3, zmmword ptr [edx - 8192], 123
// CHECK: encoding: [0x62,0xf3,0xe5,0x48,0xdc,0x52,0x80,0x7b]
          vpmldsabflydq zmm2, zmm3, zmmword ptr [edx - 8192], 123
