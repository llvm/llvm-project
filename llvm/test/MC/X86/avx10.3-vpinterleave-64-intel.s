// RUN: llvm-mc -triple x86_64 -x86-asm-syntax=intel -output-asm-variant=1 --show-encoding %s | FileCheck %s

// CHECK: vpinterleavehb xmm30, xmm29, xmm28
// CHECK: encoding: [0x62,0x06,0x15,0x00,0x68,0xf4]
          vpinterleavehb xmm30, xmm29, xmm28

// CHECK: vpinterleavehb ymm30, ymm29, ymm28
// CHECK: encoding: [0x62,0x06,0x15,0x20,0x68,0xf4]
          vpinterleavehb ymm30, ymm29, ymm28

// CHECK: vpinterleavehb zmm30, zmm29, zmm28
// CHECK: encoding: [0x62,0x06,0x15,0x40,0x68,0xf4]
          vpinterleavehb zmm30, zmm29, zmm28

// CHECK: vpinterleavehb xmm30 {k7}, xmm29, xmmword ptr [rbp + 8*r14 + 268435456]
// CHECK: encoding: [0x62,0x26,0x15,0x07,0x68,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vpinterleavehb xmm30 {k7}, xmm29, xmmword ptr [rbp + 8*r14 + 268435456]

// CHECK: vpinterleavehb xmm30, xmm29, xmmword ptr [r9]
// CHECK: encoding: [0x62,0x46,0x15,0x00,0x68,0x31]
          vpinterleavehb xmm30, xmm29, xmmword ptr [r9]

// CHECK: vpinterleavehb xmm30, xmm29, xmmword ptr [rcx + 2032]
// CHECK: encoding: [0x62,0x66,0x15,0x00,0x68,0x71,0x7f]
          vpinterleavehb xmm30, xmm29, xmmword ptr [rcx + 2032]

// CHECK: vpinterleavehb xmm30 {k7} {z}, xmm29, xmmword ptr [rdx - 2048]
// CHECK: encoding: [0x62,0x66,0x15,0x87,0x68,0x72,0x80]
          vpinterleavehb xmm30 {k7} {z}, xmm29, xmmword ptr [rdx - 2048]

// CHECK: vpinterleavehb ymm30 {k7}, ymm29, ymmword ptr [rbp + 8*r14 + 268435456]
// CHECK: encoding: [0x62,0x26,0x15,0x27,0x68,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vpinterleavehb ymm30 {k7}, ymm29, ymmword ptr [rbp + 8*r14 + 268435456]

// CHECK: vpinterleavehb ymm30, ymm29, ymmword ptr [r9]
// CHECK: encoding: [0x62,0x46,0x15,0x20,0x68,0x31]
          vpinterleavehb ymm30, ymm29, ymmword ptr [r9]

// CHECK: vpinterleavehb ymm30, ymm29, ymmword ptr [rcx + 4064]
// CHECK: encoding: [0x62,0x66,0x15,0x20,0x68,0x71,0x7f]
          vpinterleavehb ymm30, ymm29, ymmword ptr [rcx + 4064]

// CHECK: vpinterleavehb ymm30 {k7} {z}, ymm29, ymmword ptr [rdx - 4096]
// CHECK: encoding: [0x62,0x66,0x15,0xa7,0x68,0x72,0x80]
          vpinterleavehb ymm30 {k7} {z}, ymm29, ymmword ptr [rdx - 4096]

// CHECK: vpinterleavehb zmm30 {k7}, zmm29, zmmword ptr [rbp + 8*r14 + 268435456]
// CHECK: encoding: [0x62,0x26,0x15,0x47,0x68,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vpinterleavehb zmm30 {k7}, zmm29, zmmword ptr [rbp + 8*r14 + 268435456]

// CHECK: vpinterleavehb zmm30, zmm29, zmmword ptr [r9]
// CHECK: encoding: [0x62,0x46,0x15,0x40,0x68,0x31]
          vpinterleavehb zmm30, zmm29, zmmword ptr [r9]

// CHECK: vpinterleavehb zmm30, zmm29, zmmword ptr [rcx + 8128]
// CHECK: encoding: [0x62,0x66,0x15,0x40,0x68,0x71,0x7f]
          vpinterleavehb zmm30, zmm29, zmmword ptr [rcx + 8128]

// CHECK: vpinterleavehb zmm30 {k7} {z}, zmm29, zmmword ptr [rdx - 8192]
// CHECK: encoding: [0x62,0x66,0x15,0xc7,0x68,0x72,0x80]
          vpinterleavehb zmm30 {k7} {z}, zmm29, zmmword ptr [rdx - 8192]

// CHECK: vpinterleavelb xmm30, xmm29, xmm28
// CHECK: encoding: [0x62,0x06,0x15,0x00,0x60,0xf4]
          vpinterleavelb xmm30, xmm29, xmm28

// CHECK: vpinterleavelb ymm30, ymm29, ymm28
// CHECK: encoding: [0x62,0x06,0x15,0x20,0x60,0xf4]
          vpinterleavelb ymm30, ymm29, ymm28

// CHECK: vpinterleavelb zmm30, zmm29, zmm28
// CHECK: encoding: [0x62,0x06,0x15,0x40,0x60,0xf4]
          vpinterleavelb zmm30, zmm29, zmm28

// CHECK: vpinterleavelb xmm30 {k7}, xmm29, xmmword ptr [rbp + 8*r14 + 268435456]
// CHECK: encoding: [0x62,0x26,0x15,0x07,0x60,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vpinterleavelb xmm30 {k7}, xmm29, xmmword ptr [rbp + 8*r14 + 268435456]

// CHECK: vpinterleavelb xmm30, xmm29, xmmword ptr [r9]
// CHECK: encoding: [0x62,0x46,0x15,0x00,0x60,0x31]
          vpinterleavelb xmm30, xmm29, xmmword ptr [r9]

// CHECK: vpinterleavelb xmm30, xmm29, xmmword ptr [rcx + 2032]
// CHECK: encoding: [0x62,0x66,0x15,0x00,0x60,0x71,0x7f]
          vpinterleavelb xmm30, xmm29, xmmword ptr [rcx + 2032]

// CHECK: vpinterleavelb xmm30 {k7} {z}, xmm29, xmmword ptr [rdx - 2048]
// CHECK: encoding: [0x62,0x66,0x15,0x87,0x60,0x72,0x80]
          vpinterleavelb xmm30 {k7} {z}, xmm29, xmmword ptr [rdx - 2048]

// CHECK: vpinterleavelb ymm30 {k7}, ymm29, ymmword ptr [rbp + 8*r14 + 268435456]
// CHECK: encoding: [0x62,0x26,0x15,0x27,0x60,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vpinterleavelb ymm30 {k7}, ymm29, ymmword ptr [rbp + 8*r14 + 268435456]

// CHECK: vpinterleavelb ymm30, ymm29, ymmword ptr [r9]
// CHECK: encoding: [0x62,0x46,0x15,0x20,0x60,0x31]
          vpinterleavelb ymm30, ymm29, ymmword ptr [r9]

// CHECK: vpinterleavelb ymm30, ymm29, ymmword ptr [rcx + 4064]
// CHECK: encoding: [0x62,0x66,0x15,0x20,0x60,0x71,0x7f]
          vpinterleavelb ymm30, ymm29, ymmword ptr [rcx + 4064]

// CHECK: vpinterleavelb ymm30 {k7} {z}, ymm29, ymmword ptr [rdx - 4096]
// CHECK: encoding: [0x62,0x66,0x15,0xa7,0x60,0x72,0x80]
          vpinterleavelb ymm30 {k7} {z}, ymm29, ymmword ptr [rdx - 4096]

// CHECK: vpinterleavelb zmm30 {k7}, zmm29, zmmword ptr [rbp + 8*r14 + 268435456]
// CHECK: encoding: [0x62,0x26,0x15,0x47,0x60,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vpinterleavelb zmm30 {k7}, zmm29, zmmword ptr [rbp + 8*r14 + 268435456]

// CHECK: vpinterleavelb zmm30, zmm29, zmmword ptr [r9]
// CHECK: encoding: [0x62,0x46,0x15,0x40,0x60,0x31]
          vpinterleavelb zmm30, zmm29, zmmword ptr [r9]

// CHECK: vpinterleavelb zmm30, zmm29, zmmword ptr [rcx + 8128]
// CHECK: encoding: [0x62,0x66,0x15,0x40,0x60,0x71,0x7f]
          vpinterleavelb zmm30, zmm29, zmmword ptr [rcx + 8128]

// CHECK: vpinterleavelb zmm30 {k7} {z}, zmm29, zmmword ptr [rdx - 8192]
// CHECK: encoding: [0x62,0x66,0x15,0xc7,0x60,0x72,0x80]
          vpinterleavelb zmm30 {k7} {z}, zmm29, zmmword ptr [rdx - 8192]

// CHECK: vpinterleavehw xmm30, xmm29, xmm28
// CHECK: encoding: [0x62,0x06,0x15,0x00,0x69,0xf4]
          vpinterleavehw xmm30, xmm29, xmm28

// CHECK: vpinterleavehw ymm30, ymm29, ymm28
// CHECK: encoding: [0x62,0x06,0x15,0x20,0x69,0xf4]
          vpinterleavehw ymm30, ymm29, ymm28

// CHECK: vpinterleavehw zmm30, zmm29, zmm28
// CHECK: encoding: [0x62,0x06,0x15,0x40,0x69,0xf4]
          vpinterleavehw zmm30, zmm29, zmm28

// CHECK: vpinterleavehw xmm30 {k7}, xmm29, xmmword ptr [rbp + 8*r14 + 268435456]
// CHECK: encoding: [0x62,0x26,0x15,0x07,0x69,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vpinterleavehw xmm30 {k7}, xmm29, xmmword ptr [rbp + 8*r14 + 268435456]

// CHECK: vpinterleavehw xmm30, xmm29, xmmword ptr [r9]
// CHECK: encoding: [0x62,0x46,0x15,0x00,0x69,0x31]
          vpinterleavehw xmm30, xmm29, xmmword ptr [r9]

// CHECK: vpinterleavehw xmm30, xmm29, xmmword ptr [rcx + 2032]
// CHECK: encoding: [0x62,0x66,0x15,0x00,0x69,0x71,0x7f]
          vpinterleavehw xmm30, xmm29, xmmword ptr [rcx + 2032]

// CHECK: vpinterleavehw xmm30 {k7} {z}, xmm29, xmmword ptr [rdx - 2048]
// CHECK: encoding: [0x62,0x66,0x15,0x87,0x69,0x72,0x80]
          vpinterleavehw xmm30 {k7} {z}, xmm29, xmmword ptr [rdx - 2048]

// CHECK: vpinterleavehw ymm30 {k7}, ymm29, ymmword ptr [rbp + 8*r14 + 268435456]
// CHECK: encoding: [0x62,0x26,0x15,0x27,0x69,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vpinterleavehw ymm30 {k7}, ymm29, ymmword ptr [rbp + 8*r14 + 268435456]

// CHECK: vpinterleavehw ymm30, ymm29, ymmword ptr [r9]
// CHECK: encoding: [0x62,0x46,0x15,0x20,0x69,0x31]
          vpinterleavehw ymm30, ymm29, ymmword ptr [r9]

// CHECK: vpinterleavehw ymm30, ymm29, ymmword ptr [rcx + 4064]
// CHECK: encoding: [0x62,0x66,0x15,0x20,0x69,0x71,0x7f]
          vpinterleavehw ymm30, ymm29, ymmword ptr [rcx + 4064]

// CHECK: vpinterleavehw ymm30 {k7} {z}, ymm29, ymmword ptr [rdx - 4096]
// CHECK: encoding: [0x62,0x66,0x15,0xa7,0x69,0x72,0x80]
          vpinterleavehw ymm30 {k7} {z}, ymm29, ymmword ptr [rdx - 4096]

// CHECK: vpinterleavehw zmm30 {k7}, zmm29, zmmword ptr [rbp + 8*r14 + 268435456]
// CHECK: encoding: [0x62,0x26,0x15,0x47,0x69,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vpinterleavehw zmm30 {k7}, zmm29, zmmword ptr [rbp + 8*r14 + 268435456]

// CHECK: vpinterleavehw zmm30, zmm29, zmmword ptr [r9]
// CHECK: encoding: [0x62,0x46,0x15,0x40,0x69,0x31]
          vpinterleavehw zmm30, zmm29, zmmword ptr [r9]

// CHECK: vpinterleavehw zmm30, zmm29, zmmword ptr [rcx + 8128]
// CHECK: encoding: [0x62,0x66,0x15,0x40,0x69,0x71,0x7f]
          vpinterleavehw zmm30, zmm29, zmmword ptr [rcx + 8128]

// CHECK: vpinterleavehw zmm30 {k7} {z}, zmm29, zmmword ptr [rdx - 8192]
// CHECK: encoding: [0x62,0x66,0x15,0xc7,0x69,0x72,0x80]
          vpinterleavehw zmm30 {k7} {z}, zmm29, zmmword ptr [rdx - 8192]

// CHECK: vpinterleavelw xmm30, xmm29, xmm28
// CHECK: encoding: [0x62,0x06,0x15,0x00,0x61,0xf4]
          vpinterleavelw xmm30, xmm29, xmm28

// CHECK: vpinterleavelw ymm30, ymm29, ymm28
// CHECK: encoding: [0x62,0x06,0x15,0x20,0x61,0xf4]
          vpinterleavelw ymm30, ymm29, ymm28

// CHECK: vpinterleavelw zmm30, zmm29, zmm28
// CHECK: encoding: [0x62,0x06,0x15,0x40,0x61,0xf4]
          vpinterleavelw zmm30, zmm29, zmm28

// CHECK: vpinterleavelw xmm30 {k7}, xmm29, xmmword ptr [rbp + 8*r14 + 268435456]
// CHECK: encoding: [0x62,0x26,0x15,0x07,0x61,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vpinterleavelw xmm30 {k7}, xmm29, xmmword ptr [rbp + 8*r14 + 268435456]

// CHECK: vpinterleavelw xmm30, xmm29, xmmword ptr [r9]
// CHECK: encoding: [0x62,0x46,0x15,0x00,0x61,0x31]
          vpinterleavelw xmm30, xmm29, xmmword ptr [r9]

// CHECK: vpinterleavelw xmm30, xmm29, xmmword ptr [rcx + 2032]
// CHECK: encoding: [0x62,0x66,0x15,0x00,0x61,0x71,0x7f]
          vpinterleavelw xmm30, xmm29, xmmword ptr [rcx + 2032]

// CHECK: vpinterleavelw xmm30 {k7} {z}, xmm29, xmmword ptr [rdx - 2048]
// CHECK: encoding: [0x62,0x66,0x15,0x87,0x61,0x72,0x80]
          vpinterleavelw xmm30 {k7} {z}, xmm29, xmmword ptr [rdx - 2048]

// CHECK: vpinterleavelw ymm30 {k7}, ymm29, ymmword ptr [rbp + 8*r14 + 268435456]
// CHECK: encoding: [0x62,0x26,0x15,0x27,0x61,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vpinterleavelw ymm30 {k7}, ymm29, ymmword ptr [rbp + 8*r14 + 268435456]

// CHECK: vpinterleavelw ymm30, ymm29, ymmword ptr [r9]
// CHECK: encoding: [0x62,0x46,0x15,0x20,0x61,0x31]
          vpinterleavelw ymm30, ymm29, ymmword ptr [r9]

// CHECK: vpinterleavelw ymm30, ymm29, ymmword ptr [rcx + 4064]
// CHECK: encoding: [0x62,0x66,0x15,0x20,0x61,0x71,0x7f]
          vpinterleavelw ymm30, ymm29, ymmword ptr [rcx + 4064]

// CHECK: vpinterleavelw ymm30 {k7} {z}, ymm29, ymmword ptr [rdx - 4096]
// CHECK: encoding: [0x62,0x66,0x15,0xa7,0x61,0x72,0x80]
          vpinterleavelw ymm30 {k7} {z}, ymm29, ymmword ptr [rdx - 4096]

// CHECK: vpinterleavelw zmm30 {k7}, zmm29, zmmword ptr [rbp + 8*r14 + 268435456]
// CHECK: encoding: [0x62,0x26,0x15,0x47,0x61,0xb4,0xf5,0x00,0x00,0x00,0x10]
          vpinterleavelw zmm30 {k7}, zmm29, zmmword ptr [rbp + 8*r14 + 268435456]

// CHECK: vpinterleavelw zmm30, zmm29, zmmword ptr [r9]
// CHECK: encoding: [0x62,0x46,0x15,0x40,0x61,0x31]
          vpinterleavelw zmm30, zmm29, zmmword ptr [r9]

// CHECK: vpinterleavelw zmm30, zmm29, zmmword ptr [rcx + 8128]
// CHECK: encoding: [0x62,0x66,0x15,0x40,0x61,0x71,0x7f]
          vpinterleavelw zmm30, zmm29, zmmword ptr [rcx + 8128]

// CHECK: vpinterleavelw zmm30 {k7} {z}, zmm29, zmmword ptr [rdx - 8192]
// CHECK: encoding: [0x62,0x66,0x15,0xc7,0x61,0x72,0x80]
          vpinterleavelw zmm30 {k7} {z}, zmm29, zmmword ptr [rdx - 8192]
