// RUN: llvm-mc -triple i386 --show-encoding %s | FileCheck %s

// CHECK: vpinterleavehb %xmm4, %xmm5, %xmm6
// CHECK: encoding: [0x62,0xf6,0x55,0x08,0x68,0xf4]
          vpinterleavehb %xmm4, %xmm5, %xmm6

// CHECK: vpinterleavehb %ymm4, %ymm5, %ymm6
// CHECK: encoding: [0x62,0xf6,0x55,0x28,0x68,0xf4]
          vpinterleavehb %ymm4, %ymm5, %ymm6

// CHECK: vpinterleavehb %zmm4, %zmm5, %zmm6
// CHECK: encoding: [0x62,0xf6,0x55,0x48,0x68,0xf4]
          vpinterleavehb %zmm4, %zmm5, %zmm6

// CHECK: vpinterleavehb  268435456(%esp,%esi,8), %xmm5, %xmm6 {%k7}
// CHECK: encoding: [0x62,0xf6,0x55,0x0f,0x68,0xb4,0xf4,0x00,0x00,0x00,0x10]
          vpinterleavehb  268435456(%esp,%esi,8), %xmm5, %xmm6 {%k7}

// CHECK: vpinterleavehb  (%ecx), %xmm5, %xmm6
// CHECK: encoding: [0x62,0xf6,0x55,0x08,0x68,0x31]
          vpinterleavehb  (%ecx), %xmm5, %xmm6

// CHECK: vpinterleavehb  2032(%ecx), %xmm5, %xmm6
// CHECK: encoding: [0x62,0xf6,0x55,0x08,0x68,0x71,0x7f]
          vpinterleavehb  2032(%ecx), %xmm5, %xmm6

// CHECK: vpinterleavehb  -2048(%edx), %xmm5, %xmm6 {%k7} {z}
// CHECK: encoding: [0x62,0xf6,0x55,0x8f,0x68,0x72,0x80]
          vpinterleavehb  -2048(%edx), %xmm5, %xmm6 {%k7} {z}

// CHECK: vpinterleavehb  268435456(%esp,%esi,8), %ymm5, %ymm6 {%k7}
// CHECK: encoding: [0x62,0xf6,0x55,0x2f,0x68,0xb4,0xf4,0x00,0x00,0x00,0x10]
          vpinterleavehb  268435456(%esp,%esi,8), %ymm5, %ymm6 {%k7}

// CHECK: vpinterleavehb  (%ecx), %ymm5, %ymm6
// CHECK: encoding: [0x62,0xf6,0x55,0x28,0x68,0x31]
          vpinterleavehb  (%ecx), %ymm5, %ymm6

// CHECK: vpinterleavehb  4064(%ecx), %ymm5, %ymm6
// CHECK: encoding: [0x62,0xf6,0x55,0x28,0x68,0x71,0x7f]
          vpinterleavehb  4064(%ecx), %ymm5, %ymm6

// CHECK: vpinterleavehb  -4096(%edx), %ymm5, %ymm6 {%k7} {z}
// CHECK: encoding: [0x62,0xf6,0x55,0xaf,0x68,0x72,0x80]
          vpinterleavehb  -4096(%edx), %ymm5, %ymm6 {%k7} {z}

// CHECK: vpinterleavehb  268435456(%esp,%esi,8), %zmm5, %zmm6 {%k7}
// CHECK: encoding: [0x62,0xf6,0x55,0x4f,0x68,0xb4,0xf4,0x00,0x00,0x00,0x10]
          vpinterleavehb  268435456(%esp,%esi,8), %zmm5, %zmm6 {%k7}

// CHECK: vpinterleavehb  (%ecx), %zmm5, %zmm6
// CHECK: encoding: [0x62,0xf6,0x55,0x48,0x68,0x31]
          vpinterleavehb  (%ecx), %zmm5, %zmm6

// CHECK: vpinterleavehb  8128(%ecx), %zmm5, %zmm6
// CHECK: encoding: [0x62,0xf6,0x55,0x48,0x68,0x71,0x7f]
          vpinterleavehb  8128(%ecx), %zmm5, %zmm6

// CHECK: vpinterleavehb  -8192(%edx), %zmm5, %zmm6 {%k7} {z}
// CHECK: encoding: [0x62,0xf6,0x55,0xcf,0x68,0x72,0x80]
          vpinterleavehb  -8192(%edx), %zmm5, %zmm6 {%k7} {z}

// CHECK: vpinterleavelb %xmm4, %xmm5, %xmm6
// CHECK: encoding: [0x62,0xf6,0x55,0x08,0x60,0xf4]
          vpinterleavelb %xmm4, %xmm5, %xmm6

// CHECK: vpinterleavelb %ymm4, %ymm5, %ymm6
// CHECK: encoding: [0x62,0xf6,0x55,0x28,0x60,0xf4]
          vpinterleavelb %ymm4, %ymm5, %ymm6

// CHECK: vpinterleavelb %zmm4, %zmm5, %zmm6
// CHECK: encoding: [0x62,0xf6,0x55,0x48,0x60,0xf4]
          vpinterleavelb %zmm4, %zmm5, %zmm6

// CHECK: vpinterleavelb  268435456(%esp,%esi,8), %xmm5, %xmm6 {%k7}
// CHECK: encoding: [0x62,0xf6,0x55,0x0f,0x60,0xb4,0xf4,0x00,0x00,0x00,0x10]
          vpinterleavelb  268435456(%esp,%esi,8), %xmm5, %xmm6 {%k7}

// CHECK: vpinterleavelb  (%ecx), %xmm5, %xmm6
// CHECK: encoding: [0x62,0xf6,0x55,0x08,0x60,0x31]
          vpinterleavelb  (%ecx), %xmm5, %xmm6

// CHECK: vpinterleavelb  2032(%ecx), %xmm5, %xmm6
// CHECK: encoding: [0x62,0xf6,0x55,0x08,0x60,0x71,0x7f]
          vpinterleavelb  2032(%ecx), %xmm5, %xmm6

// CHECK: vpinterleavelb  -2048(%edx), %xmm5, %xmm6 {%k7} {z}
// CHECK: encoding: [0x62,0xf6,0x55,0x8f,0x60,0x72,0x80]
          vpinterleavelb  -2048(%edx), %xmm5, %xmm6 {%k7} {z}

// CHECK: vpinterleavelb  268435456(%esp,%esi,8), %ymm5, %ymm6 {%k7}
// CHECK: encoding: [0x62,0xf6,0x55,0x2f,0x60,0xb4,0xf4,0x00,0x00,0x00,0x10]
          vpinterleavelb  268435456(%esp,%esi,8), %ymm5, %ymm6 {%k7}

// CHECK: vpinterleavelb  (%ecx), %ymm5, %ymm6
// CHECK: encoding: [0x62,0xf6,0x55,0x28,0x60,0x31]
          vpinterleavelb  (%ecx), %ymm5, %ymm6

// CHECK: vpinterleavelb  4064(%ecx), %ymm5, %ymm6
// CHECK: encoding: [0x62,0xf6,0x55,0x28,0x60,0x71,0x7f]
          vpinterleavelb  4064(%ecx), %ymm5, %ymm6

// CHECK: vpinterleavelb  -4096(%edx), %ymm5, %ymm6 {%k7} {z}
// CHECK: encoding: [0x62,0xf6,0x55,0xaf,0x60,0x72,0x80]
          vpinterleavelb  -4096(%edx), %ymm5, %ymm6 {%k7} {z}

// CHECK: vpinterleavelb  268435456(%esp,%esi,8), %zmm5, %zmm6 {%k7}
// CHECK: encoding: [0x62,0xf6,0x55,0x4f,0x60,0xb4,0xf4,0x00,0x00,0x00,0x10]
          vpinterleavelb  268435456(%esp,%esi,8), %zmm5, %zmm6 {%k7}

// CHECK: vpinterleavelb  (%ecx), %zmm5, %zmm6
// CHECK: encoding: [0x62,0xf6,0x55,0x48,0x60,0x31]
          vpinterleavelb  (%ecx), %zmm5, %zmm6

// CHECK: vpinterleavelb  8128(%ecx), %zmm5, %zmm6
// CHECK: encoding: [0x62,0xf6,0x55,0x48,0x60,0x71,0x7f]
          vpinterleavelb  8128(%ecx), %zmm5, %zmm6

// CHECK: vpinterleavelb  -8192(%edx), %zmm5, %zmm6 {%k7} {z}
// CHECK: encoding: [0x62,0xf6,0x55,0xcf,0x60,0x72,0x80]
          vpinterleavelb  -8192(%edx), %zmm5, %zmm6 {%k7} {z}

// CHECK: vpinterleavehw %xmm4, %xmm5, %xmm6
// CHECK: encoding: [0x62,0xf6,0x55,0x08,0x69,0xf4]
          vpinterleavehw %xmm4, %xmm5, %xmm6

// CHECK: vpinterleavehw %ymm4, %ymm5, %ymm6
// CHECK: encoding: [0x62,0xf6,0x55,0x28,0x69,0xf4]
          vpinterleavehw %ymm4, %ymm5, %ymm6

// CHECK: vpinterleavehw %zmm4, %zmm5, %zmm6
// CHECK: encoding: [0x62,0xf6,0x55,0x48,0x69,0xf4]
          vpinterleavehw %zmm4, %zmm5, %zmm6

// CHECK: vpinterleavehw  268435456(%esp,%esi,8), %xmm5, %xmm6 {%k7}
// CHECK: encoding: [0x62,0xf6,0x55,0x0f,0x69,0xb4,0xf4,0x00,0x00,0x00,0x10]
          vpinterleavehw  268435456(%esp,%esi,8), %xmm5, %xmm6 {%k7}

// CHECK: vpinterleavehw  (%ecx), %xmm5, %xmm6
// CHECK: encoding: [0x62,0xf6,0x55,0x08,0x69,0x31]
          vpinterleavehw  (%ecx), %xmm5, %xmm6

// CHECK: vpinterleavehw  2032(%ecx), %xmm5, %xmm6
// CHECK: encoding: [0x62,0xf6,0x55,0x08,0x69,0x71,0x7f]
          vpinterleavehw  2032(%ecx), %xmm5, %xmm6

// CHECK: vpinterleavehw  -2048(%edx), %xmm5, %xmm6 {%k7} {z}
// CHECK: encoding: [0x62,0xf6,0x55,0x8f,0x69,0x72,0x80]
          vpinterleavehw  -2048(%edx), %xmm5, %xmm6 {%k7} {z}

// CHECK: vpinterleavehw  268435456(%esp,%esi,8), %ymm5, %ymm6 {%k7}
// CHECK: encoding: [0x62,0xf6,0x55,0x2f,0x69,0xb4,0xf4,0x00,0x00,0x00,0x10]
          vpinterleavehw  268435456(%esp,%esi,8), %ymm5, %ymm6 {%k7}

// CHECK: vpinterleavehw  (%ecx), %ymm5, %ymm6
// CHECK: encoding: [0x62,0xf6,0x55,0x28,0x69,0x31]
          vpinterleavehw  (%ecx), %ymm5, %ymm6

// CHECK: vpinterleavehw  4064(%ecx), %ymm5, %ymm6
// CHECK: encoding: [0x62,0xf6,0x55,0x28,0x69,0x71,0x7f]
          vpinterleavehw  4064(%ecx), %ymm5, %ymm6

// CHECK: vpinterleavehw  -4096(%edx), %ymm5, %ymm6 {%k7} {z}
// CHECK: encoding: [0x62,0xf6,0x55,0xaf,0x69,0x72,0x80]
          vpinterleavehw  -4096(%edx), %ymm5, %ymm6 {%k7} {z}

// CHECK: vpinterleavehw  268435456(%esp,%esi,8), %zmm5, %zmm6 {%k7}
// CHECK: encoding: [0x62,0xf6,0x55,0x4f,0x69,0xb4,0xf4,0x00,0x00,0x00,0x10]
          vpinterleavehw  268435456(%esp,%esi,8), %zmm5, %zmm6 {%k7}

// CHECK: vpinterleavehw  (%ecx), %zmm5, %zmm6
// CHECK: encoding: [0x62,0xf6,0x55,0x48,0x69,0x31]
          vpinterleavehw  (%ecx), %zmm5, %zmm6

// CHECK: vpinterleavehw  8128(%ecx), %zmm5, %zmm6
// CHECK: encoding: [0x62,0xf6,0x55,0x48,0x69,0x71,0x7f]
          vpinterleavehw  8128(%ecx), %zmm5, %zmm6

// CHECK: vpinterleavehw  -8192(%edx), %zmm5, %zmm6 {%k7} {z}
// CHECK: encoding: [0x62,0xf6,0x55,0xcf,0x69,0x72,0x80]
          vpinterleavehw  -8192(%edx), %zmm5, %zmm6 {%k7} {z}

// CHECK: vpinterleavelw %xmm4, %xmm5, %xmm6
// CHECK: encoding: [0x62,0xf6,0x55,0x08,0x61,0xf4]
          vpinterleavelw %xmm4, %xmm5, %xmm6

// CHECK: vpinterleavelw %ymm4, %ymm5, %ymm6
// CHECK: encoding: [0x62,0xf6,0x55,0x28,0x61,0xf4]
          vpinterleavelw %ymm4, %ymm5, %ymm6

// CHECK: vpinterleavelw %zmm4, %zmm5, %zmm6
// CHECK: encoding: [0x62,0xf6,0x55,0x48,0x61,0xf4]
          vpinterleavelw %zmm4, %zmm5, %zmm6

// CHECK: vpinterleavelw  268435456(%esp,%esi,8), %xmm5, %xmm6 {%k7}
// CHECK: encoding: [0x62,0xf6,0x55,0x0f,0x61,0xb4,0xf4,0x00,0x00,0x00,0x10]
          vpinterleavelw  268435456(%esp,%esi,8), %xmm5, %xmm6 {%k7}

// CHECK: vpinterleavelw  (%ecx), %xmm5, %xmm6
// CHECK: encoding: [0x62,0xf6,0x55,0x08,0x61,0x31]
          vpinterleavelw  (%ecx), %xmm5, %xmm6

// CHECK: vpinterleavelw  2032(%ecx), %xmm5, %xmm6
// CHECK: encoding: [0x62,0xf6,0x55,0x08,0x61,0x71,0x7f]
          vpinterleavelw  2032(%ecx), %xmm5, %xmm6

// CHECK: vpinterleavelw  -2048(%edx), %xmm5, %xmm6 {%k7} {z}
// CHECK: encoding: [0x62,0xf6,0x55,0x8f,0x61,0x72,0x80]
          vpinterleavelw  -2048(%edx), %xmm5, %xmm6 {%k7} {z}

// CHECK: vpinterleavelw  268435456(%esp,%esi,8), %ymm5, %ymm6 {%k7}
// CHECK: encoding: [0x62,0xf6,0x55,0x2f,0x61,0xb4,0xf4,0x00,0x00,0x00,0x10]
          vpinterleavelw  268435456(%esp,%esi,8), %ymm5, %ymm6 {%k7}

// CHECK: vpinterleavelw  (%ecx), %ymm5, %ymm6
// CHECK: encoding: [0x62,0xf6,0x55,0x28,0x61,0x31]
          vpinterleavelw  (%ecx), %ymm5, %ymm6

// CHECK: vpinterleavelw  4064(%ecx), %ymm5, %ymm6
// CHECK: encoding: [0x62,0xf6,0x55,0x28,0x61,0x71,0x7f]
          vpinterleavelw  4064(%ecx), %ymm5, %ymm6

// CHECK: vpinterleavelw  -4096(%edx), %ymm5, %ymm6 {%k7} {z}
// CHECK: encoding: [0x62,0xf6,0x55,0xaf,0x61,0x72,0x80]
          vpinterleavelw  -4096(%edx), %ymm5, %ymm6 {%k7} {z}

// CHECK: vpinterleavelw  268435456(%esp,%esi,8), %zmm5, %zmm6 {%k7}
// CHECK: encoding: [0x62,0xf6,0x55,0x4f,0x61,0xb4,0xf4,0x00,0x00,0x00,0x10]
          vpinterleavelw  268435456(%esp,%esi,8), %zmm5, %zmm6 {%k7}

// CHECK: vpinterleavelw  (%ecx), %zmm5, %zmm6
// CHECK: encoding: [0x62,0xf6,0x55,0x48,0x61,0x31]
          vpinterleavelw  (%ecx), %zmm5, %zmm6

// CHECK: vpinterleavelw  8128(%ecx), %zmm5, %zmm6
// CHECK: encoding: [0x62,0xf6,0x55,0x48,0x61,0x71,0x7f]
          vpinterleavelw  8128(%ecx), %zmm5, %zmm6

// CHECK: vpinterleavelw  -8192(%edx), %zmm5, %zmm6 {%k7} {z}
// CHECK: encoding: [0x62,0xf6,0x55,0xcf,0x61,0x72,0x80]
          vpinterleavelw  -8192(%edx), %zmm5, %zmm6 {%k7} {z}
