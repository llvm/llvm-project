// RUN: llvm-mc -triple i386 -x86-asm-syntax=intel -output-asm-variant=1 --show-encoding %s | FileCheck %s

// CHECK: vpinterleavehb xmm6, xmm5, xmm4
// CHECK: encoding: [0x62,0xf6,0x55,0x08,0x68,0xf4]
          vpinterleavehb xmm6, xmm5, xmm4

// CHECK: vpinterleavehb ymm6, ymm5, ymm4
// CHECK: encoding: [0x62,0xf6,0x55,0x28,0x68,0xf4]
          vpinterleavehb ymm6, ymm5, ymm4

// CHECK: vpinterleavehb zmm6, zmm5, zmm4
// CHECK: encoding: [0x62,0xf6,0x55,0x48,0x68,0xf4]
          vpinterleavehb zmm6, zmm5, zmm4

// CHECK: vpinterleavehb xmm6 {k7}, xmm5, xmmword ptr [esp + 8*esi + 268435456]
// CHECK: encoding: [0x62,0xf6,0x55,0x0f,0x68,0xb4,0xf4,0x00,0x00,0x00,0x10]
          vpinterleavehb xmm6 {k7}, xmm5, xmmword ptr [esp + 8*esi + 268435456]

// CHECK: vpinterleavehb xmm6, xmm5, xmmword ptr [ecx]
// CHECK: encoding: [0x62,0xf6,0x55,0x08,0x68,0x31]
          vpinterleavehb xmm6, xmm5, xmmword ptr [ecx]

// CHECK: vpinterleavehb xmm6, xmm5, xmmword ptr [ecx + 2032]
// CHECK: encoding: [0x62,0xf6,0x55,0x08,0x68,0x71,0x7f]
          vpinterleavehb xmm6, xmm5, xmmword ptr [ecx + 2032]

// CHECK: vpinterleavehb xmm6 {k7} {z}, xmm5, xmmword ptr [edx - 2048]
// CHECK: encoding: [0x62,0xf6,0x55,0x8f,0x68,0x72,0x80]
          vpinterleavehb xmm6 {k7} {z}, xmm5, xmmword ptr [edx - 2048]

// CHECK: vpinterleavehb ymm6 {k7}, ymm5, ymmword ptr [esp + 8*esi + 268435456]
// CHECK: encoding: [0x62,0xf6,0x55,0x2f,0x68,0xb4,0xf4,0x00,0x00,0x00,0x10]
          vpinterleavehb ymm6 {k7}, ymm5, ymmword ptr [esp + 8*esi + 268435456]

// CHECK: vpinterleavehb ymm6, ymm5, ymmword ptr [ecx]
// CHECK: encoding: [0x62,0xf6,0x55,0x28,0x68,0x31]
          vpinterleavehb ymm6, ymm5, ymmword ptr [ecx]

// CHECK: vpinterleavehb ymm6, ymm5, ymmword ptr [ecx + 4064]
// CHECK: encoding: [0x62,0xf6,0x55,0x28,0x68,0x71,0x7f]
          vpinterleavehb ymm6, ymm5, ymmword ptr [ecx + 4064]

// CHECK: vpinterleavehb ymm6 {k7} {z}, ymm5, ymmword ptr [edx - 4096]
// CHECK: encoding: [0x62,0xf6,0x55,0xaf,0x68,0x72,0x80]
          vpinterleavehb ymm6 {k7} {z}, ymm5, ymmword ptr [edx - 4096]

// CHECK: vpinterleavehb zmm6 {k7}, zmm5, zmmword ptr [esp + 8*esi + 268435456]
// CHECK: encoding: [0x62,0xf6,0x55,0x4f,0x68,0xb4,0xf4,0x00,0x00,0x00,0x10]
          vpinterleavehb zmm6 {k7}, zmm5, zmmword ptr [esp + 8*esi + 268435456]

// CHECK: vpinterleavehb zmm6, zmm5, zmmword ptr [ecx]
// CHECK: encoding: [0x62,0xf6,0x55,0x48,0x68,0x31]
          vpinterleavehb zmm6, zmm5, zmmword ptr [ecx]

// CHECK: vpinterleavehb zmm6, zmm5, zmmword ptr [ecx + 8128]
// CHECK: encoding: [0x62,0xf6,0x55,0x48,0x68,0x71,0x7f]
          vpinterleavehb zmm6, zmm5, zmmword ptr [ecx + 8128]

// CHECK: vpinterleavehb zmm6 {k7} {z}, zmm5, zmmword ptr [edx - 8192]
// CHECK: encoding: [0x62,0xf6,0x55,0xcf,0x68,0x72,0x80]
          vpinterleavehb zmm6 {k7} {z}, zmm5, zmmword ptr [edx - 8192]

// CHECK: vpinterleavelb xmm6, xmm5, xmm4
// CHECK: encoding: [0x62,0xf6,0x55,0x08,0x60,0xf4]
          vpinterleavelb xmm6, xmm5, xmm4

// CHECK: vpinterleavelb ymm6, ymm5, ymm4
// CHECK: encoding: [0x62,0xf6,0x55,0x28,0x60,0xf4]
          vpinterleavelb ymm6, ymm5, ymm4

// CHECK: vpinterleavelb zmm6, zmm5, zmm4
// CHECK: encoding: [0x62,0xf6,0x55,0x48,0x60,0xf4]
          vpinterleavelb zmm6, zmm5, zmm4

// CHECK: vpinterleavelb xmm6 {k7}, xmm5, xmmword ptr [esp + 8*esi + 268435456]
// CHECK: encoding: [0x62,0xf6,0x55,0x0f,0x60,0xb4,0xf4,0x00,0x00,0x00,0x10]
          vpinterleavelb xmm6 {k7}, xmm5, xmmword ptr [esp + 8*esi + 268435456]

// CHECK: vpinterleavelb xmm6, xmm5, xmmword ptr [ecx]
// CHECK: encoding: [0x62,0xf6,0x55,0x08,0x60,0x31]
          vpinterleavelb xmm6, xmm5, xmmword ptr [ecx]

// CHECK: vpinterleavelb xmm6, xmm5, xmmword ptr [ecx + 2032]
// CHECK: encoding: [0x62,0xf6,0x55,0x08,0x60,0x71,0x7f]
          vpinterleavelb xmm6, xmm5, xmmword ptr [ecx + 2032]

// CHECK: vpinterleavelb xmm6 {k7} {z}, xmm5, xmmword ptr [edx - 2048]
// CHECK: encoding: [0x62,0xf6,0x55,0x8f,0x60,0x72,0x80]
          vpinterleavelb xmm6 {k7} {z}, xmm5, xmmword ptr [edx - 2048]

// CHECK: vpinterleavelb ymm6 {k7}, ymm5, ymmword ptr [esp + 8*esi + 268435456]
// CHECK: encoding: [0x62,0xf6,0x55,0x2f,0x60,0xb4,0xf4,0x00,0x00,0x00,0x10]
          vpinterleavelb ymm6 {k7}, ymm5, ymmword ptr [esp + 8*esi + 268435456]

// CHECK: vpinterleavelb ymm6, ymm5, ymmword ptr [ecx]
// CHECK: encoding: [0x62,0xf6,0x55,0x28,0x60,0x31]
          vpinterleavelb ymm6, ymm5, ymmword ptr [ecx]

// CHECK: vpinterleavelb ymm6, ymm5, ymmword ptr [ecx + 4064]
// CHECK: encoding: [0x62,0xf6,0x55,0x28,0x60,0x71,0x7f]
          vpinterleavelb ymm6, ymm5, ymmword ptr [ecx + 4064]

// CHECK: vpinterleavelb ymm6 {k7} {z}, ymm5, ymmword ptr [edx - 4096]
// CHECK: encoding: [0x62,0xf6,0x55,0xaf,0x60,0x72,0x80]
          vpinterleavelb ymm6 {k7} {z}, ymm5, ymmword ptr [edx - 4096]

// CHECK: vpinterleavelb zmm6 {k7}, zmm5, zmmword ptr [esp + 8*esi + 268435456]
// CHECK: encoding: [0x62,0xf6,0x55,0x4f,0x60,0xb4,0xf4,0x00,0x00,0x00,0x10]
          vpinterleavelb zmm6 {k7}, zmm5, zmmword ptr [esp + 8*esi + 268435456]

// CHECK: vpinterleavelb zmm6, zmm5, zmmword ptr [ecx]
// CHECK: encoding: [0x62,0xf6,0x55,0x48,0x60,0x31]
          vpinterleavelb zmm6, zmm5, zmmword ptr [ecx]

// CHECK: vpinterleavelb zmm6, zmm5, zmmword ptr [ecx + 8128]
// CHECK: encoding: [0x62,0xf6,0x55,0x48,0x60,0x71,0x7f]
          vpinterleavelb zmm6, zmm5, zmmword ptr [ecx + 8128]

// CHECK: vpinterleavelb zmm6 {k7} {z}, zmm5, zmmword ptr [edx - 8192]
// CHECK: encoding: [0x62,0xf6,0x55,0xcf,0x60,0x72,0x80]
          vpinterleavelb zmm6 {k7} {z}, zmm5, zmmword ptr [edx - 8192]

// CHECK: vpinterleavehw xmm6, xmm5, xmm4
// CHECK: encoding: [0x62,0xf6,0x55,0x08,0x69,0xf4]
          vpinterleavehw xmm6, xmm5, xmm4

// CHECK: vpinterleavehw ymm6, ymm5, ymm4
// CHECK: encoding: [0x62,0xf6,0x55,0x28,0x69,0xf4]
          vpinterleavehw ymm6, ymm5, ymm4

// CHECK: vpinterleavehw zmm6, zmm5, zmm4
// CHECK: encoding: [0x62,0xf6,0x55,0x48,0x69,0xf4]
          vpinterleavehw zmm6, zmm5, zmm4

// CHECK: vpinterleavehw xmm6 {k7}, xmm5, xmmword ptr [esp + 8*esi + 268435456]
// CHECK: encoding: [0x62,0xf6,0x55,0x0f,0x69,0xb4,0xf4,0x00,0x00,0x00,0x10]
          vpinterleavehw xmm6 {k7}, xmm5, xmmword ptr [esp + 8*esi + 268435456]

// CHECK: vpinterleavehw xmm6, xmm5, xmmword ptr [ecx]
// CHECK: encoding: [0x62,0xf6,0x55,0x08,0x69,0x31]
          vpinterleavehw xmm6, xmm5, xmmword ptr [ecx]

// CHECK: vpinterleavehw xmm6, xmm5, xmmword ptr [ecx + 2032]
// CHECK: encoding: [0x62,0xf6,0x55,0x08,0x69,0x71,0x7f]
          vpinterleavehw xmm6, xmm5, xmmword ptr [ecx + 2032]

// CHECK: vpinterleavehw xmm6 {k7} {z}, xmm5, xmmword ptr [edx - 2048]
// CHECK: encoding: [0x62,0xf6,0x55,0x8f,0x69,0x72,0x80]
          vpinterleavehw xmm6 {k7} {z}, xmm5, xmmword ptr [edx - 2048]

// CHECK: vpinterleavehw ymm6 {k7}, ymm5, ymmword ptr [esp + 8*esi + 268435456]
// CHECK: encoding: [0x62,0xf6,0x55,0x2f,0x69,0xb4,0xf4,0x00,0x00,0x00,0x10]
          vpinterleavehw ymm6 {k7}, ymm5, ymmword ptr [esp + 8*esi + 268435456]

// CHECK: vpinterleavehw ymm6, ymm5, ymmword ptr [ecx]
// CHECK: encoding: [0x62,0xf6,0x55,0x28,0x69,0x31]
          vpinterleavehw ymm6, ymm5, ymmword ptr [ecx]

// CHECK: vpinterleavehw ymm6, ymm5, ymmword ptr [ecx + 4064]
// CHECK: encoding: [0x62,0xf6,0x55,0x28,0x69,0x71,0x7f]
          vpinterleavehw ymm6, ymm5, ymmword ptr [ecx + 4064]

// CHECK: vpinterleavehw ymm6 {k7} {z}, ymm5, ymmword ptr [edx - 4096]
// CHECK: encoding: [0x62,0xf6,0x55,0xaf,0x69,0x72,0x80]
          vpinterleavehw ymm6 {k7} {z}, ymm5, ymmword ptr [edx - 4096]

// CHECK: vpinterleavehw zmm6 {k7}, zmm5, zmmword ptr [esp + 8*esi + 268435456]
// CHECK: encoding: [0x62,0xf6,0x55,0x4f,0x69,0xb4,0xf4,0x00,0x00,0x00,0x10]
          vpinterleavehw zmm6 {k7}, zmm5, zmmword ptr [esp + 8*esi + 268435456]

// CHECK: vpinterleavehw zmm6, zmm5, zmmword ptr [ecx]
// CHECK: encoding: [0x62,0xf6,0x55,0x48,0x69,0x31]
          vpinterleavehw zmm6, zmm5, zmmword ptr [ecx]

// CHECK: vpinterleavehw zmm6, zmm5, zmmword ptr [ecx + 8128]
// CHECK: encoding: [0x62,0xf6,0x55,0x48,0x69,0x71,0x7f]
          vpinterleavehw zmm6, zmm5, zmmword ptr [ecx + 8128]

// CHECK: vpinterleavehw zmm6 {k7} {z}, zmm5, zmmword ptr [edx - 8192]
// CHECK: encoding: [0x62,0xf6,0x55,0xcf,0x69,0x72,0x80]
          vpinterleavehw zmm6 {k7} {z}, zmm5, zmmword ptr [edx - 8192]

// CHECK: vpinterleavelw xmm6, xmm5, xmm4
// CHECK: encoding: [0x62,0xf6,0x55,0x08,0x61,0xf4]
          vpinterleavelw xmm6, xmm5, xmm4

// CHECK: vpinterleavelw ymm6, ymm5, ymm4
// CHECK: encoding: [0x62,0xf6,0x55,0x28,0x61,0xf4]
          vpinterleavelw ymm6, ymm5, ymm4

// CHECK: vpinterleavelw zmm6, zmm5, zmm4
// CHECK: encoding: [0x62,0xf6,0x55,0x48,0x61,0xf4]
          vpinterleavelw zmm6, zmm5, zmm4

// CHECK: vpinterleavelw xmm6 {k7}, xmm5, xmmword ptr [esp + 8*esi + 268435456]
// CHECK: encoding: [0x62,0xf6,0x55,0x0f,0x61,0xb4,0xf4,0x00,0x00,0x00,0x10]
          vpinterleavelw xmm6 {k7}, xmm5, xmmword ptr [esp + 8*esi + 268435456]

// CHECK: vpinterleavelw xmm6, xmm5, xmmword ptr [ecx]
// CHECK: encoding: [0x62,0xf6,0x55,0x08,0x61,0x31]
          vpinterleavelw xmm6, xmm5, xmmword ptr [ecx]

// CHECK: vpinterleavelw xmm6, xmm5, xmmword ptr [ecx + 2032]
// CHECK: encoding: [0x62,0xf6,0x55,0x08,0x61,0x71,0x7f]
          vpinterleavelw xmm6, xmm5, xmmword ptr [ecx + 2032]

// CHECK: vpinterleavelw xmm6 {k7} {z}, xmm5, xmmword ptr [edx - 2048]
// CHECK: encoding: [0x62,0xf6,0x55,0x8f,0x61,0x72,0x80]
          vpinterleavelw xmm6 {k7} {z}, xmm5, xmmword ptr [edx - 2048]

// CHECK: vpinterleavelw ymm6 {k7}, ymm5, ymmword ptr [esp + 8*esi + 268435456]
// CHECK: encoding: [0x62,0xf6,0x55,0x2f,0x61,0xb4,0xf4,0x00,0x00,0x00,0x10]
          vpinterleavelw ymm6 {k7}, ymm5, ymmword ptr [esp + 8*esi + 268435456]

// CHECK: vpinterleavelw ymm6, ymm5, ymmword ptr [ecx]
// CHECK: encoding: [0x62,0xf6,0x55,0x28,0x61,0x31]
          vpinterleavelw ymm6, ymm5, ymmword ptr [ecx]

// CHECK: vpinterleavelw ymm6, ymm5, ymmword ptr [ecx + 4064]
// CHECK: encoding: [0x62,0xf6,0x55,0x28,0x61,0x71,0x7f]
          vpinterleavelw ymm6, ymm5, ymmword ptr [ecx + 4064]

// CHECK: vpinterleavelw ymm6 {k7} {z}, ymm5, ymmword ptr [edx - 4096]
// CHECK: encoding: [0x62,0xf6,0x55,0xaf,0x61,0x72,0x80]
          vpinterleavelw ymm6 {k7} {z}, ymm5, ymmword ptr [edx - 4096]

// CHECK: vpinterleavelw zmm6 {k7}, zmm5, zmmword ptr [esp + 8*esi + 268435456]
// CHECK: encoding: [0x62,0xf6,0x55,0x4f,0x61,0xb4,0xf4,0x00,0x00,0x00,0x10]
          vpinterleavelw zmm6 {k7}, zmm5, zmmword ptr [esp + 8*esi + 268435456]

// CHECK: vpinterleavelw zmm6, zmm5, zmmword ptr [ecx]
// CHECK: encoding: [0x62,0xf6,0x55,0x48,0x61,0x31]
          vpinterleavelw zmm6, zmm5, zmmword ptr [ecx]

// CHECK: vpinterleavelw zmm6, zmm5, zmmword ptr [ecx + 8128]
// CHECK: encoding: [0x62,0xf6,0x55,0x48,0x61,0x71,0x7f]
          vpinterleavelw zmm6, zmm5, zmmword ptr [ecx + 8128]

// CHECK: vpinterleavelw zmm6 {k7} {z}, zmm5, zmmword ptr [edx - 8192]
// CHECK: encoding: [0x62,0xf6,0x55,0xcf,0x61,0x72,0x80]
          vpinterleavelw zmm6 {k7} {z}, zmm5, zmmword ptr [edx - 8192]
