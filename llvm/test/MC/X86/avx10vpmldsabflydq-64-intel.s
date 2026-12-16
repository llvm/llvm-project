// RUN: llvm-mc -triple x86_64 -x86-asm-syntax=intel -output-asm-variant=1 --show-encoding %s | FileCheck %s

// CHECK: vpmldsabflydq xmm22, xmm23, xmm24, 123
// CHECK: encoding: [0x62,0x83,0xc5,0x00,0xdc,0xf0,0x7b]
          vpmldsabflydq xmm22, xmm23, xmm24, 123

// CHECK: vpmldsabflydq ymm22, ymm23, ymm24, 123
// CHECK: encoding: [0x62,0x83,0xc5,0x20,0xdc,0xf0,0x7b]
          vpmldsabflydq ymm22, ymm23, ymm24, 123

// CHECK: vpmldsabflydq zmm22, zmm23, zmm24, 123
// CHECK: encoding: [0x62,0x83,0xc5,0x40,0xdc,0xf0,0x7b]
          vpmldsabflydq zmm22, zmm23, zmm24, 123

// CHECK: vpmldsabflydq xmm22, xmm23, xmmword ptr [rbp + 8*r14 + 268435456], 123
// CHECK: encoding: [0x62,0xa3,0xc5,0x00,0xdc,0xb4,0xf5,0x00,0x00,0x00,0x10,0x7b]
          vpmldsabflydq xmm22, xmm23, xmmword ptr [rbp + 8*r14 + 268435456], 123

// CHECK: vpmldsabflydq xmm22, xmm23, xmmword ptr [r8 + 4*rax + 291], 123
// CHECK: encoding: [0x62,0xc3,0xc5,0x00,0xdc,0xb4,0x80,0x23,0x01,0x00,0x00,0x7b]
          vpmldsabflydq xmm22, xmm23, xmmword ptr [r8 + 4*rax + 291], 123

// CHECK: vpmldsabflydq xmm22, xmm23, xmmword ptr [rip], 123
// CHECK: encoding: [0x62,0xe3,0xc5,0x00,0xdc,0x35,0x00,0x00,0x00,0x00,0x7b]
          vpmldsabflydq xmm22, xmm23, xmmword ptr [rip], 123

// CHECK: vpmldsabflydq xmm22, xmm23, xmmword ptr [2*rbp - 512], 123
// CHECK: encoding: [0x62,0xe3,0xc5,0x00,0xdc,0x34,0x6d,0x00,0xfe,0xff,0xff,0x7b]
          vpmldsabflydq xmm22, xmm23, xmmword ptr [2*rbp - 512], 123

// CHECK: vpmldsabflydq xmm22, xmm23, xmmword ptr [rcx + 2032], 123
// CHECK: encoding: [0x62,0xe3,0xc5,0x00,0xdc,0x71,0x7f,0x7b]
          vpmldsabflydq xmm22, xmm23, xmmword ptr [rcx + 2032], 123

// CHECK: vpmldsabflydq xmm22, xmm23, xmmword ptr [rdx - 2048], 123
// CHECK: encoding: [0x62,0xe3,0xc5,0x00,0xdc,0x72,0x80,0x7b]
          vpmldsabflydq xmm22, xmm23, xmmword ptr [rdx - 2048], 123

// CHECK: vpmldsabflydq ymm22, ymm23, ymmword ptr [rbp + 8*r14 + 268435456], 123
// CHECK: encoding: [0x62,0xa3,0xc5,0x20,0xdc,0xb4,0xf5,0x00,0x00,0x00,0x10,0x7b]
          vpmldsabflydq ymm22, ymm23, ymmword ptr [rbp + 8*r14 + 268435456], 123

// CHECK: vpmldsabflydq ymm22, ymm23, ymmword ptr [r8 + 4*rax + 291], 123
// CHECK: encoding: [0x62,0xc3,0xc5,0x20,0xdc,0xb4,0x80,0x23,0x01,0x00,0x00,0x7b]
          vpmldsabflydq ymm22, ymm23, ymmword ptr [r8 + 4*rax + 291], 123

// CHECK: vpmldsabflydq ymm22, ymm23, ymmword ptr [rip], 123
// CHECK: encoding: [0x62,0xe3,0xc5,0x20,0xdc,0x35,0x00,0x00,0x00,0x00,0x7b]
          vpmldsabflydq ymm22, ymm23, ymmword ptr [rip], 123

// CHECK: vpmldsabflydq ymm22, ymm23, ymmword ptr [2*rbp - 1024], 123
// CHECK: encoding: [0x62,0xe3,0xc5,0x20,0xdc,0x34,0x6d,0x00,0xfc,0xff,0xff,0x7b]
          vpmldsabflydq ymm22, ymm23, ymmword ptr [2*rbp - 1024], 123

// CHECK: vpmldsabflydq ymm22, ymm23, ymmword ptr [rcx + 4064], 123
// CHECK: encoding: [0x62,0xe3,0xc5,0x20,0xdc,0x71,0x7f,0x7b]
          vpmldsabflydq ymm22, ymm23, ymmword ptr [rcx + 4064], 123

// CHECK: vpmldsabflydq ymm22, ymm23, ymmword ptr [rdx - 4096], 123
// CHECK: encoding: [0x62,0xe3,0xc5,0x20,0xdc,0x72,0x80,0x7b]
          vpmldsabflydq ymm22, ymm23, ymmword ptr [rdx - 4096], 123

// CHECK: vpmldsabflydq zmm22, zmm23, zmmword ptr [rbp + 8*r14 + 268435456], 123
// CHECK: encoding: [0x62,0xa3,0xc5,0x40,0xdc,0xb4,0xf5,0x00,0x00,0x00,0x10,0x7b]
          vpmldsabflydq zmm22, zmm23, zmmword ptr [rbp + 8*r14 + 268435456], 123

// CHECK: vpmldsabflydq zmm22, zmm23, zmmword ptr [r8 + 4*rax + 291], 123
// CHECK: encoding: [0x62,0xc3,0xc5,0x40,0xdc,0xb4,0x80,0x23,0x01,0x00,0x00,0x7b]
          vpmldsabflydq zmm22, zmm23, zmmword ptr [r8 + 4*rax + 291], 123

// CHECK: vpmldsabflydq zmm22, zmm23, zmmword ptr [rip], 123
// CHECK: encoding: [0x62,0xe3,0xc5,0x40,0xdc,0x35,0x00,0x00,0x00,0x00,0x7b]
          vpmldsabflydq zmm22, zmm23, zmmword ptr [rip], 123

// CHECK: vpmldsabflydq zmm22, zmm23, zmmword ptr [2*rbp - 2048], 123
// CHECK: encoding: [0x62,0xe3,0xc5,0x40,0xdc,0x34,0x6d,0x00,0xf8,0xff,0xff,0x7b]
          vpmldsabflydq zmm22, zmm23, zmmword ptr [2*rbp - 2048], 123

// CHECK: vpmldsabflydq zmm22, zmm23, zmmword ptr [rcx + 8128], 123
// CHECK: encoding: [0x62,0xe3,0xc5,0x40,0xdc,0x71,0x7f,0x7b]
          vpmldsabflydq zmm22, zmm23, zmmword ptr [rcx + 8128], 123

// CHECK: vpmldsabflydq zmm22, zmm23, zmmword ptr [rdx - 8192], 123
// CHECK: encoding: [0x62,0xe3,0xc5,0x40,0xdc,0x72,0x80,0x7b]
          vpmldsabflydq zmm22, zmm23, zmmword ptr [rdx - 8192], 123
